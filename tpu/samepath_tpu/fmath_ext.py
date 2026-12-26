"""fp32 functions of SamePath XV that need the general fused multiply-add: fma, division, reciprocal square root,
log2, and the exact fixed-point sum of squares. No FMA instruction and no 64-bit integers.

fma() is xvjax.fp32.fma without its branch for extreme magnitudes. It is exact while the operands and the product
are zero or have a magnitude in [2^-60, 2^60]. The models return the smallest magnitude that reached it, and the
engine checks it.
"""

import jax.numpy as jnp

from samepath_tpu import fmath as fm
from samepath_tpu.fmath import _b, bc, f_

F = jnp.float32
I32 = jnp.int32


def two_sum(a, b):
    """s = RN(a + b) and the exact error a + b - s"""
    s = _b(a + b)
    bb = _b(s - a)
    return s, _b(_b(a - _b(s - bb)) + _b(b - bb))


def fma(a, b, c):
    """RN(a b + c), any order of magnitudes; operands and product in [2^-60, 2^60] or zero"""
    uh = _b(a * b)
    ul = _b(fm._ul(*fm.split(a), *fm.split(b), uh))
    th, tl = two_sum(c, uh)
    r = _b(th + fm.ro(tl, ul))
    return jnp.where(ul == 0, _b(uh + c), r)


def rcp(x):
    """xv_rcp for x of either sign"""
    ax = jnp.abs(x)
    y = fm.rcp(ax)
    return jnp.where(x < 0, -y, y)


def div(a, b):
    """xv_div: q = a r; e = fma(-b, q, a); fma(r, e, q)"""
    r = rcp(b)
    q = _b(a * r)
    e = fma(-b, q, a)
    return fma(r, e, q)


def rsqrt(x):
    """xv_rsqrt: three Newton steps"""
    y = bc(I32(0x5F3759DF) - (bc(x, I32) >> 1), F)
    h = _b(f_(0.5) * x)
    for _ in range(3):
        t = _b(y * y)
        y = _b(y * fma(-h, t, f_(1.5)))
    return y


_L = [
    f_(c)
    for c in (
        2.8853900817779268,
        0.9617966939259756,
        0.5770780163555853,
        0.4121985831111324,
        0.3205988979753252,
        0.2623081892525388,
        0.22195308321368667,
    )
]


def log2(x):
    """xv_log2: exponent plus an odd polynomial in (m - 1) / (m + 1)"""
    b = bc(x, I32)
    e = ((b >> 23) & 0xFF) - 127
    m = bc((b & 0x7FFFFF) | 0x3F800000, F)
    big = m > f_(1.4142135623730951)
    m = jnp.where(big, _b(m * f_(0.5)), m)
    e = jnp.where(big, e + 1, e)
    t = _b(m - f_(1.0))
    s = div(t, _b(t + f_(2.0)))
    s2 = _b(s * s)
    p = fma(s2, _L[6], _L[5])
    for k in (4, 3, 2, 1, 0):
        p = fma(p, s2, _L[k])
    return fma(p, s, e.astype(F))


def limbs_to_f32(a, b, c):
    """RN(a 2^28 + b 2^14 + c) for non-negative int32 / uint32 sums a, b, c (each < 2^32): carries, then one
    rounding"""
    a, b, c = (t.astype(jnp.uint32) for t in (a, b, c))
    M = jnp.uint32(0x3FFF)
    b1 = (b & M) + (c >> 14)
    a1 = (b >> 14) + (b1 >> 14)
    l0, l1 = c & M, b1 & M  # 14-bit limbs of the low 28 bits
    lo = a1 + (a & M)  # < 2^20
    l2 = lo & M
    hi = (a >> 14) + (lo >> 14)  # < 2^18 + 2^6
    fl = lambda t, k: t.astype(I32).astype(F) * f_(2.0**k)
    s, e = two_sum(fl(hi, 42), fl((l2 << 10) | (l1 >> 4), 18))  # 24-bit pieces, exact floats
    r = fl(((l1 & jnp.uint32(15)) << 14) | l0, 0)
    return _b(s + fm.ro(e, r))


def xsum_sq(s):
    """xv_sum of s^2 over the last axis (non-negative fp32 terms, n <= 2^17): fixed point on the scale of the
    largest term"""
    x = _b(s * s)
    m = jnp.max(x, axis=-1)
    k = jnp.clip(42 - (((bc(m, I32) >> 23) & 0xFF) - 127), -126, 126)
    y = _b(x * fm.pow2(k)[..., None])  # < 2^43, exact
    a, b, c = _limbs(y)
    t = limbs_to_f32(jnp.sum(a, -1), jnp.sum(b, -1), jnp.sum(c, -1))
    return jnp.where(m > 0, _b(t * fm.pow2(-k)), f_(0.0))


def _limbs(y):
    """trunc(y) for 0 <= y < 2^43 as limbs (15 bits, 14 bits, 14 bits), int32"""
    a = jnp.floor(y * f_(2.0**-28))
    r = _b(y - a * f_(2.0**28))
    b = jnp.floor(r * f_(2.0**-14))
    c = jnp.floor(_b(r - b * f_(2.0**14)))
    return a.astype(I32), b.astype(I32), c.astype(I32)
