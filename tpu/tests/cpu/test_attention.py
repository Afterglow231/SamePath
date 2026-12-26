"""The attention kernels, run in the Pallas interpreter, against the C++ reference: random queries, keys and values."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xvref
from helpers import QK_SCALE, f32, random_bf16, same, u16

from samepath_tpu import attention_slot, attention_wide, engine, fmath, gemma4, qwen3


KINDS = {
    "qwen": (128, 8, 4),
    "sliding": (256, 2, 2),
    "full": (512, 1, 4),
}  # head size, kv heads per chip, q heads per kv head


def setting(kind, B):
    """model module, chips, factor on the scores, lane sets per slot"""
    M, chips, scale = (qwen3, 1, QK_SCALE) if kind == "qwen" else (gemma4, 4, gemma4.LOG2E)
    return M, chips, scale, M.rep(B, chips) * (2 if kind == "full" else 1)


def check(kind, got, q, k, v, first, what):
    """rows got of one slot: its queries at the positions first, first + 1, .."""
    n, e = len(q), first + len(q)
    tile = attention_wide.tile(q.shape[-1])
    want = xvref.attend(u16(q), np.arange(first, e), u16(k[:e]), u16(v[:e]), tile, setting(kind, 1)[2])
    same(u16(np.asarray(got)[:n]), want.reshape(n, -1), f"{what}, positions {first} to {e - 1}")


@pytest.mark.parametrize(
    "kind, B, Q", [("qwen", 16, 1), ("qwen", 8, 3), ("sliding", 8, 4), ("sliding", 64, 1), ("full", 1, 6)]
)
def test_wide(kind, B, Q):
    """attention_wide: one step of Q rows per slot, up to 3 segments, idle slots, garbage behind the last visible
    key. For Gemma also the queries of a draft, which only read the caches"""
    D, hk, gq = KINDS[kind]
    M, chips, scale, rep = setting(kind, B)
    rng, L = np.random.default_rng(B + Q), 1280 if kind == "qwen" else 640
    n = rng.integers(0, L - Q, B)
    edges = np.array([200, 510, 63, 64, 511, 512, 513, 0])[:B]
    n[: len(edges)] = edges
    if B > 8:
        n[9] = -1000  # an idle slot
    q, k, v = (random_bf16(rng, B, s, heads, D) for s, heads in ((Q, gq * hk), (L, hk), (L, hk)))
    slots = 128 // (hk * rep) * -(-B * hk * rep // 128)  # slots that fit; the free ones hold copies
    lanes = lambda x: jnp.asarray(np.repeat(x[np.arange(slots) % B], rep, 0).reshape(-1, 128 // hk, L, hk, D))
    kc = lanes(k).transpose(0, 4, 2, 1, 3).reshape(1, -1, D, L // 16, 16, 128)
    vc = lanes(v).transpose(0, 2, 4, 1, 3).reshape(1, -1, L, D // 16, 16, 128)
    pos, nch = jnp.asarray(n, jnp.int32), jnp.int32((max(n) + Q - 1) // attention_wide.tile(D) + 1)
    new = lambda x: jnp.asarray(
        np.stack([x[b, max(p, 0) : max(p, 0) + Q] for b, p in enumerate(n)]).reshape(-1, hk, D)
    )
    f = lambda q, k, v: attention_wide.attend(
        q, k, v, kc, vc, jnp.int32(0), jnp.arange(kc.shape[1]), pos, nch, scale, rep, None, True, gq=gq
    )
    rows = f32(q).reshape(B * Q, -1, D)
    o, k2, v2 = jax.jit(f)(rows, new(k), new(v))
    same(k2, kc, "keys")  # the new keys are the old ones
    same(v2, vc, "values")
    for b in np.flatnonzero(n >= 0):
        check(kind, o[Q * b :], q[b], k[b], v[b], n[b], f"slot {b}")
    if kind != "qwen":
        o, *_ = jax.jit(lambda q: f(q, None, None))(rows[::Q])
        for b in np.flatnonzero(n >= 0):
            check(kind, o[b:], q[b, :1], k[b], v[b], n[b], f"read only, slot {b}")


@pytest.mark.slow
@pytest.mark.parametrize("kind, B", [("qwen", 16), ("sliding", 8)])
def test_wide_prefill(kind, B):
    """attention_wide: the prompts of B slots in the steps of engine.schedule"""
    D, hk, gq = KINDS[kind]
    M, chips, scale, rep = setting(kind, B)
    rng, L, tile = np.random.default_rng(B), 128, attention_wide.tile(D)
    n = rng.integers(1, 30, B)
    n[0] = 75
    q, k, v = (random_bf16(rng, B, L, heads, D) for heads in (gq * hk, hk, hk))
    kc, vc = attention_wide.caches(1, M.groups(B, chips), L, D)
    f = lambda q, k, v, kc, vc, grp, pos, nch, tab: attention_wide.attend(
        q, k, v, kc, vc, jnp.int32(0), grp, pos, nch, scale, rep, tab, True, gq=gq
    )
    f = jax.jit(f)
    for units, _, pos, _, _, grp, tab in engine.schedule(n.tolist(), 16, L, chips, M):
        rows = lambda x: np.stack([x[b, max(p, 0) : max(p, 0) + 16] for b, p in units]).reshape(-1, *x.shape[2:])
        nch = jnp.int32((max(pos) + 15) // tile + 1)
        tab = tab if tab is None else jnp.asarray(tab)
        o, kc, vc = f(f32(rows(q)), rows(k), rows(v), kc, vc, jnp.asarray(grp), jnp.asarray(pos), nch, tab)
        for i, (b, p) in enumerate(units):
            if 0 <= p < n[b]:
                check(kind, o[16 * i :], q[b, p : min(p + 16, n[b])], k[b], v[b], p, f"slot {b}")


def test_slot():
    """attention_slot: two requests, 1 and 2 segments, 4 rows each"""
    rng, L, D, Q = np.random.default_rng(6), 640, 128, 4
    n = np.array([90, 510])
    q, k, v = (random_bf16(rng, 2, s, h, D) for s, h in ((Q, 32), (L, 8), (L, 8)))
    pos = n[:, None] + np.arange(Q)
    rows = (
        f32(q).reshape(2, Q, 8, 4, D).transpose(0, 3, 1, 2, 4).reshape(2, 4 * Q, 8, D)
    )  # (query head of the group, position)
    qpos = jnp.asarray(np.tile(pos, (1, 4)), jnp.int32)
    kc, vc = jnp.asarray(k.transpose(0, 3, 2, 1))[None], jnp.asarray(v)[None]
    f = lambda q, kc, vc: attention_slot.merge(
        *attention_slot.segments(
            q, qpos, kc, vc, jnp.int32(0), jnp.arange(2), QK_SCALE, L // 128, 4, 1, interpret=True
        ),
        qpos,
    )
    o = fmath.bf16r(jax.jit(f)(rows, kc, vc))
    o = np.asarray(o).reshape(2, 4, Q, 8, D).transpose(0, 2, 3, 1, 4).reshape(2, Q, 32, D)
    for b in range(2):
        e = n[b] + Q
        same(u16(o[b]), xvref.attend(u16(q[b]), pos[b], u16(k[b, :e]), u16(v[b, :e]), 64, QK_SCALE), f"request {b}")


def test_slot_cache_writes():
    """attention_slot.write_kv: prefill units that share blocks of 128 keys, idle units, and decoded rows across a
    block edge"""
    rng, L, HK, D = np.random.default_rng(0), 384, 2, 16

    def check(slot, pos, Q, aligned, B):
        k, v = (random_bf16(rng, len(slot), Q, HK, D) for _ in "kv")
        kc, vc = random_bf16(rng, 1, B, D, HK, L), random_bf16(rng, 1, B, L, HK, D)
        args = [jnp.asarray(x) for x in (kc, vc, k, v)]
        kn, vn = attention_slot.write_kv(*args, 0, jnp.asarray(slot), jnp.asarray(pos), aligned, interpret=True)
        for i, (b, p) in enumerate(zip(slot, pos)):
            kc[0, b, :, :, p : p + Q], vc[0, b, p : p + Q] = k[i].transpose(2, 1, 0), v[i]
        same(kn, kc, "keys")
        same(vn, vc, "values")

    for _, slot, pos, *_ in engine.schedule([0, 150, 37, 300], 16, L):
        check(slot, pos, 16, True, 4)
    check(np.int32([0, 1, 2, 3]), np.int32([5, 126, 127, 300]), 4, False, 4)
    check(np.int32([0, 1]), np.int32([127, 128]), 1, False, 2)
