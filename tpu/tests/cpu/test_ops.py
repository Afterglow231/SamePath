"""The scalar functions and row-wise operators of the engine against xvjax, and the glued kernels against plain
calls."""

import jax
import jax.numpy as jnp
import numpy as np
from helpers import all_bf16, f32, random_bf16, same, u16, xv

from samepath_tpu import fmath, fmath_ext, glue, ops, qwen3
from xvjax import ops as xops
from xvjax import xvmath

J = jax.jit


def wide(rng, n=200000, e=20):
    return (rng.standard_normal(n) * np.exp2(rng.uniform(-e, e, n))).astype(np.float32)


def test_functions():
    rng = np.random.default_rng(1)
    a, b = wide(rng), wide(rng)
    p = np.abs(a)
    same(J(fmath_ext.div)(a, b), xv(xvmath.div, a, b), "div")
    same(J(fmath_ext.rsqrt)(p), xv(xvmath.rsqrt, p), "rsqrt")
    same(J(fmath_ext.log2)(p), xv(xvmath.log2, p), "log2")
    e = -40 * np.abs(rng.standard_normal(200000)).astype(np.float32)
    want = xv(xvmath.exp2, e)
    same(J(fmath.exp2)(e), want, "exp2")
    same(J(fmath.exp2_bf16)(e), J(fmath.bf16r)(want), "exp2 rounded to bf16")
    x = all_bf16()
    same(J(ops.silu)(x), xv(xvmath.silu, x), "silu, every bf16 input")


def test_quotient():
    """the division inside the attention kernels: rcp once per divisor, then two emulated steps; equal to IEEE
    division"""

    def quotient(a, b):
        y = fmath.rcp(b)
        q = fmath._b(a * y)
        return fmath.hfma(fmath.rfma(b, fmath.split(b), q, a), y, fmath.split(y), q)

    rng, n, f = np.random.default_rng(0), 1 << 21, J(quotient)
    for divisor in (
        rng.uniform(1, 512, n),
        np.exp2(rng.uniform(-30, 30, n)),
        np.round(rng.uniform(1, 512, n) * 64) / 64,
    ):
        a, b = wide(rng, n, 30), divisor.astype(np.float32)
        a[::97] = 0
        same(f(a, b), a / b, "quotient")


def test_row_operators():
    rng = np.random.default_rng(2)
    x, r, w = random_bf16(rng, 64, 4096, scale=3), random_bf16(rng, 64, 4096, scale=30), random_bf16(rng, 4096)
    y, s = J(lambda x, w, r: ops.rmsnorm(x, w, 1e-6, r))(f32(x), f32(w), f32(r))
    y0, s0 = xv(lambda x, w, r: xops.rmsnorm(x, w, 1e-6, r), x, w, r)
    same(y, f32(y0), "norm")
    same(s, f32(s0), "residual")
    g = random_bf16(rng, 8, 24576, scale=4)
    same(J(ops.silu_mul)(f32(g)), xv(xops.silu_mul, g), "silu_mul")
    T, table, pos = 64, jnp.asarray(qwen3.tables()), rng.integers(0, 700, 64)
    q, k, wq, wk = random_bf16(rng, T, 4096), random_bf16(rng, T, 1024), random_bf16(rng, 128), random_bf16(rng, 128)
    cs = table[pos][:, None]
    f = J(lambda x, w: ops.norm_rope(x.reshape(T, -1, 128), w, 1e-6, cs[..., :64], cs[..., 64:])[0].reshape(T, -1))
    q0, k0 = xv(lambda *a: xops.qk_norm_rope(*a, 1e-6, 1e-6, table), pos, q, k, wq, wk)
    same(f(q, f32(wq)), f32(q0), "query norm and rotation")
    same(f(k, f32(wk)), f32(k0), "key norm and rotation")


def test_glue():
    """a chain of functions as one kernel gives the bits of the plain calls, whole rows and in column steps"""
    rng = np.random.default_rng(3)
    x, r, w = random_bf16(rng, 16, 512), f32(random_bf16(rng, 16, 512, scale=9)), f32(random_bf16(rng, 2, 512))
    norm = lambda x, r, w: ops.rmsnorm(x, w[0] if w.ndim == 2 else w, 1e-6, r)
    y, s = glue.glue(norm, [x, r], [(512, jnp.bfloat16), (512, jnp.float32)], [(glue.rows8(w), jnp.int32(1))], True)
    y0, s0 = J(lambda x, r: ops.rmsnorm(x, w[1], 1e-6, r))(f32(x), r)
    same(y, u16(y0), "glued norm")
    same(s, s0, "glued residual")
    f = lambda x: (fmath.bf16r(x * 3.0),)
    (z,) = glue.glue(f, [x], [(128, jnp.bfloat16)], interpret=True, cols=(4, [(0, 128)]))
    same(z, u16(np.asarray(f(f32(x))[0])), "column steps")
