"""An engine on simulated chips for whole models. The Pallas interpreter is too slow for this, so the C++ reference
takes the place of the large kernels: the matrix product, the experts and the attention. tests/cpu compares each of
them with it. The rest is the code of a TPU run: prefill steps, slots, draft, sampling, sums over the chips."""

import functools
import threading

import jax
import jax.numpy as jnp
import numpy as np
import xvref

from samepath_tpu import attention_slot, attention_wide, gemm, gemma4, glue, moe, qwen3

U16, F, B16 = jnp.uint16, jnp.float32, jnp.bfloat16
bits, values = (functools.partial(jax.lax.bitcast_convert_type, new_dtype=t) for t in (U16, B16))
LOCK = threading.Lock()  # one chip at a time: the C++ code runs in parallel


def call(f, shape, dtype, *args):
    """f of numpy arrays inside a jitted function"""

    def g(*args):
        with LOCK:
            return f(*(np.ascontiguousarray(x) if np.ndim(x) else x.item() for x in args))

    return jax.pure_callback(g, jax.ShapeDtypeStruct(shape, dtype), *args)


def product(x, W, cells=0, layer=None, form="exact", **_):
    """gemm.gemm. W [layers, N, K]: bf16 bits, not packed"""
    w, x, shape = W[layer], bits(x), (x.shape[0], W.shape[1])
    if cells == 2:  # the fp32 sum of two bf16 cells
        n = w.shape[1] // 2
        a, b = (values(call(xvref.gemm, shape, U16, x[:, s], w[:, s])) for s in (slice(n), slice(n, None)))
        y = jax.lax.optimization_barrier(a.astype(F) + b.astype(F))
    else:
        y = values(call(functools.partial(xvref.gemm, cells=cells), shape, U16, x, w))
    return y if form == "exact" else (y, jnp.zeros((), bool))


def experts(checkpoint):
    """moe.experts. The packed weights are replaced by the number of the chip"""

    def cell(x, w, ids, chip, i):
        c = slice(176 * chip, 176 * chip + 176)
        gate_up, down = (checkpoint(f"{gemma4.PRE}layers.{i}.experts.{n}") for n in ("gate_up_proj", "down_proj"))
        y = np.zeros(ids.shape + (2816,), np.float32)
        for e in np.unique(ids):
            r, k = np.nonzero(ids == e)
            h = xvref.gemm(x[r], np.concatenate([gate_up[e, :704][c], gate_up[e, 704:][c]]))
            a = xvref.gelu_mul(np.ascontiguousarray(h[:, :176]), np.ascontiguousarray(h[:, 176:]), 1)
            y[r, k] = xvref.gemm(a, np.ascontiguousarray(down[e][:, c]), 1, raw=True)[:, 0]
        s = np.zeros((len(x), 2816), np.float32)
        for k in range(ids.shape[1]):
            s = s + w[:, k : k + 1] * y[:, k]
        return s

    def f(x, w, ids, X1, X2, layer, *_):
        T = ids.shape[0]
        y = call(cell, (T, 2816), F, bits(x[:T].astype(B16)), w[:T], ids, X1[layer], layer)
        return jnp.concatenate([y.astype(B16), jnp.zeros((x.shape[0] - T, 2816), B16)])

    return f


def cache(layers, slots, L, heads, D, *one):
    """K and V: bf16 [layers, slots, positions, kv heads, head size]. A last axis 1 marks the wide layout"""
    return tuple(jnp.zeros((layers, slots, L, heads, D, *one), B16) for _ in "kv")


def qwen3_caches(layers, slots, L, tp=1):
    return cache(layers, slots, L, 8 // tp, 128, *[1] * (qwen3.rep(slots, tp) > 0))


def gemma4_caches(layers, slots, L, tp=4):
    s, g = cache(layers // 6 * 5, slots, L, 2, 256, 1), cache(layers // 6, slots, L, 1, 512, 1)
    return tuple({"S": s[i], "G": g[i]} for i in (0, 1))


def write(kc, vc, k, v, layer, slot, pos, *_, **__):
    """attention_slot.write_kv: units k, v [U, Q, kv heads, D] into the caches; units at negative positions are idle"""
    at = jnp.where(pos[:, None] >= 0, pos[:, None] + jnp.arange(k.shape[1]), kc.shape[2])
    return tuple(
        c.at[layer, slot[:, None], at].set(x.reshape(at.shape + c.shape[3:]), mode="drop")
        for c, x in ((kc, k), (vc, v))
    )


def reference_attention(q, pos, slot, k, v, scale):
    """units q [U, Q, query heads, D] at pos[u] + 0 .. Q - 1 of cache row slot[u]"""
    U, Q, H, D = q.shape

    def f(q, pos, slot, k, v):
        o = np.zeros_like(q)
        for u in np.flatnonzero(pos >= 0):
            e, b = pos[u] + Q, slot[u]
            o[u] = xvref.attend(q[u], np.arange(pos[u], e), k[b, :e], v[b, :e], attention_wide.tile(D), scale)
        return o

    k, v = (bits(x).reshape(x.shape[:4]) for x in (k, v))
    return values(call(f, q.shape, U16, bits(q.astype(B16)), pos, slot, k, v))


def attention(q, k, v, kc, vc, layer, grp, pos, nch, scale, rep=1, tab=None, *_, gq=4, plan_=None):
    """attention_wide.attend"""
    U, H, D = pos.shape[0], *q.shape[1:]
    Q, slot = q.shape[0] // U, jnp.arange(U)
    if tab is not None:  # tab [j, b]: a unit of slot b
        mine = tab[:, :, None] == slot
        slot, pos = jnp.argmax(mine.any(0), 0), jnp.where(mine.any((0, 1)), pos, -1000)
    elif grp.shape[0] * 16 == U:  # one chip: the 16 slots of one cache group
        slot = grp[0] * 16 + slot
    if k is not None:
        kc, vc = write(kc, vc, *(x.reshape(U, Q, H // gq, D) for x in (k, v)), layer, slot, pos)
    o = reference_attention(q.reshape(U, Q, H, D), pos, slot, kc[layer], vc[layer], scale)
    return o.reshape(U * Q, H * D), kc, vc


def segments(q, qpos, kc, vc, layer, slot, scale, *_, **__):
    """attention_slot.segments and merge in one step. q [U, 4 Q, 8, D]: rows (query head of a kv head, position)"""
    U, R, HK, D = q.shape
    x = q.reshape(U, 4, R // 4, HK, D).transpose(0, 2, 3, 1, 4).reshape(U, R // 4, 4 * HK, D)
    o = reference_attention(x, qpos[:, 0], slot, kc[layer], vc[layer], scale)
    return o.reshape(U, R // 4, HK, 4, D).transpose(0, 3, 1, 2, 4).reshape(q.shape).astype(F), None, None


def install(monkeypatch, model, path=None):
    """put the reference in the place of the kernels for one test"""
    put = lambda w, dev=None: jax.device_put(np.ascontiguousarray(w), dev)
    chip = lambda gate_up, down, c, dev=None: (jax.device_put(np.int32(c), dev),) * 2
    changes = [
        (gemm, "gemm", product),
        (attention_wide, "attend", attention),
        (attention_wide, "plan", lambda *_, **__: None),
        (glue, "ON", False),  # the row-wise functions run as XLA operations
    ]
    if model is qwen3:
        changes += [(gemm, "pack", lambda w: (bits(w), True)), (qwen3, "caches", qwen3_caches)]
        changes += [(attention_slot, "write_kv", write), (attention_slot, "segments", segments)]
        changes += [(attention_slot, "merge", lambda o, *_: o)]
    else:
        changes += [(gemma4, "_pack", put), (gemma4, "pack_experts", chip), (gemma4, "caches", gemma4_caches)]
        changes += [(moe, "experts", experts(gemma4.Ckpt(path)))]
    for module, name, new in changes:
        monkeypatch.setattr(module, name, new)
