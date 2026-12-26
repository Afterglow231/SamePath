"""The emulated fused multiply-add against the exact one."""

from fractions import Fraction

import jax
import numpy as np
from helpers import same, xv

from samepath_tpu import fmath_ext
from xvjax import fp32


def exact(a, b, c):
    """RN(a b + c): the product and the sum in fp64 with rounding to odd, then one rounding to fp32"""
    a, b, c = (x.astype(np.float64) for x in (a, b, c))
    p = a * b
    s = p + c
    t = s - p
    e = (p - (s - t)) + (c - t)
    i = s.view(np.int64).copy()
    i[(e != 0) & (((s > 0) & (e < 0)) | ((s < 0) & (e > 0)))] -= 1
    i[e != 0] |= 1
    return i.view(np.float64).astype(np.float32)


def nearest(a, b, c):
    """RN(a b + c) with rational numbers"""
    v = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
    f = np.float32(float(v))
    near = (np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf)))
    return min(near, key=lambda x: (abs(Fraction(float(x)) - v), int(np.float32(x).view(np.uint32)) & 1))


def cases(n=1 << 20):
    rng = np.random.default_rng(1)
    normal = lambda m: rng.standard_normal(m).astype(np.float32)
    a, b, c, k = normal(n), normal(n), normal(n), n // 4
    c[:k] = (-(a[:k].astype(np.float64) * b[:k])).astype(np.float32)  # near cancellation
    c[k : 2 * k] *= np.exp2(rng.integers(-40, 40, k)).astype(np.float32)
    grid = lambda lo, hi, e: (rng.integers(lo, hi, k) * 2.0**e).astype(np.float32)
    a[2 * k : 3 * k], b[2 * k : 3 * k] = 1 + grid(0, 4096, -12), 1 + grid(0, 4096, -12)  # ties
    c[2 * k : 3 * k] = grid(-(2**20), 2**20, -24)
    return a, b, c


def test_fma():
    a, b, c = cases()
    want = exact(a, b, c)
    for i in np.random.default_rng(2).choice(a.size, 2000, replace=False):
        assert want[i] == nearest(a[i], b[i], c[i])
    same(xv(fp32.fma, a, b, c), want, "xvjax.fp32.fma")
    same(jax.jit(fmath_ext.fma)(a, b, c), want, "fmath_ext.fma")
