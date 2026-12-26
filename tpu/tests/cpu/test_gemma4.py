"""The operators and the expert kernel of Gemma 4 against the C++ reference."""

import jax
import jax.numpy as jnp
import numpy as np
import xvref
from gemma4_reference import tables
from helpers import all_bf16, f32, random_bf16, same, u16

from samepath_tpu import gemma4, gemma4_ops, moe

J = jax.jit


def test_functions():
    """every bf16 input; below the limits, values on the way are subnormal and XLA flushes them"""
    x = all_bf16(1e-30, 1e36)
    same(J(gemma4_ops.gelu_tanh)(x), xvref.unary(x, "gelu_tanh"), "gelu_tanh")
    same(J(gemma4_ops.gelu_erf)(x), xvref.unary(x, "gelu_erf"), "gelu_erf")
    x = all_bf16(1e-25, 1e36)
    want = np.float32(30) * xvref.unary(xvref.unary(x, "div30"), "tanh")
    same(J(gemma4_ops.softcap)(x), want, "softcap")


def test_row_operators():
    rng, T, H = np.random.default_rng(1), 40, 2816
    a, b, r = (u16(random_bf16(rng, T, H, scale=s)) for s in (3, 0.3, 30))
    w = [u16(random_bf16(rng, H)) for _ in range(3)]
    norm = J(lambda x, w: gemma4_ops.norm(x, w, 1e-6))
    same(norm(f32(a), f32(w[0])), f32(xvref.rmsnorm(a, w[0])), "norm")
    f = J(lambda *t: gemma4_ops.dual_norm(*t, jnp.float32(0.75), 1e-6))
    args = a, w[0], b, w[1], w[2], r
    same(f(*(f32(t) for t in args)), f32(xvref.dual(*args, 0.75)), "norm of the sum")
    lg, scale = u16(random_bf16(rng, 200, 128, scale=2)), u16(random_bf16(rng, 128))
    weights, ids = J(gemma4_ops.routing)(f32(lg), f32(scale))
    weights0, ids0 = xvref.routing(lg, scale)
    assert np.array_equal(ids, ids0)
    same(weights, weights0, "routing weights")
    mine = gemma4.tables(1000)
    for kind, table in zip("SG", tables(1001)):  # the engine stores position + 1
        D = table.shape[1]
        n = (
            mine[kind].shape[1] // 2
        )  # the full layers rotate only the first 64 pairs; the engine leaves the others out
        same(mine[kind], np.concatenate([table[1:, :n], table[1:, D // 2 : D // 2 + n]], 1), "rotary table")
        q, p = u16(random_bf16(rng, T, 4, D, scale=2)), rng.integers(0, 1000, T)
        c, s = table[p][:, None, : D // 2], table[p][:, None, D // 2 :]
        same(J(gemma4_ops.rope)(f32(q), c, s), f32(xvref.rope(q, p, table)), "rotation")


def test_experts():
    """the four cells of the expert sum, for tokens that use 10 of the 128 experts"""
    rng, T, n = np.random.default_rng(2), 8, 10
    x = u16(random_bf16(rng, T, 2816))
    gate_up, down = (u16(random_bf16(rng, n, *s, scale=0.02)) for s in ((1408, 2816), (2816, 704)))
    ids = np.stack([rng.permutation(n)[:8] for _ in range(T)]).astype(np.int32)
    w = rng.random((T, 8)).astype(np.float32)
    y = np.empty((T, 8, 4, 2816), np.float32)
    for e in range(n):
        r, k = np.nonzero(ids == e)
        t = xvref.gemm(x[r], gate_up[e])
        t = xvref.gelu_mul(np.ascontiguousarray(t[:, :704]), np.ascontiguousarray(t[:, 704:]), 1)
        y[r, k] = xvref.gemm(t, down[e], 4, raw=True)
    pad = lambda t: jnp.concatenate([t, jnp.zeros((128 - n,) + t.shape[1:], t.dtype)])[None]
    f, c = J(lambda x, w, ids, a, b: moe.experts(x, w, ids, a, b, jnp.int32(0), interpret=True)), []
    for chip in range(4):
        a, b = (jax.tree.map(pad, t) for t in gemma4.pack_experts(gate_up, down, chip))
        c.append(np.asarray(f(jnp.asarray(f32(x)).astype(jnp.bfloat16), w, ids, a, b)).astype(np.float32))
    same(u16((c[0] + c[1]) + (c[2] + c[3])), xvref.combine(y, w), "experts")
