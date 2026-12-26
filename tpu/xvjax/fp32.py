"""fp32 building blocks of SamePath XV in JAX.

XV is defined by fp32 additions, multiplications and fused multiply-adds (FMA, one rounding), 32- and 64-bit integer
operations and bit casts, in a fixed order. JAX has no FMA, and XLA may turn a * b + c into one. So:
  mul, add, sub  are followed by an optimization barrier: the result is rounded to fp32 before it is used
  fma(a, b, c)   is emulated exactly from rounded additions and multiplications (Boldo and Melquiond, "Emulation of
                 a FMA and correctly rounded sums: proved algorithms using rounding to odd", 2008): Dekker's exact
                 product, an exact sum with c, the low parts added with rounding to odd, then one addition
The backend must round fp32 additions and multiplications to nearest even. Products whose low part is subnormal are
not covered; XV does not depend on them.
"""

import os

import jax
import jax.numpy as jnp

# XV_FENCE=0: no optimization barriers. Only for a backend that never contracts a * b + c into an FMA (a TPU has
# none).
_FENCE = os.environ.get("XV_FENCE", "1") == "1"

_SPLIT = jnp.float32(4097.0)  # 2^12 + 1: Veltkamp split of a 24-bit significand into 12 + 12 bits
_P64 = jnp.float32(2.0**64)
_M64 = jnp.float32(2.0**-64)
_P100 = jnp.float32(2.0**100)
_P60 = jnp.float32(2.0**60)
_M60 = jnp.float32(2.0**-60)


def _b(x):
    """the value of x rounded to fp32: a barrier between the operation that makes it and the ones that use it"""
    return jax.lax.optimization_barrier(x) if _FENCE else x


def mul(a, b):
    return _b(a * b)


def add(a, b):
    return _b(a + b)


def sub(a, b):
    return _b(a - b)


def two_sum(a, b):
    """s = RN(a + b) and the exact error a + b - s"""
    s = add(a, b)
    bb = sub(s, a)
    e = add(sub(a, sub(s, bb)), sub(b, bb))
    return s, e


def _split(a):
    """Veltkamp split: a = hi + lo exactly, 12 bits each"""
    # |a| > 2^100: split a * 2^-64 (exact) so that 4097 a cannot overflow, then scale both halves back (exact)
    big = jnp.abs(a) > _P100
    a_s = jnp.where(big, mul(a, _M64), a)
    t = mul(_SPLIT, a_s)
    hi = sub(t, sub(t, a_s))
    lo = sub(a_s, hi)
    return jnp.where(big, mul(hi, _P64), hi), jnp.where(big, mul(lo, _P64), lo)


def two_prod(a, b):
    """p = RN(a b) and the exact error a b - p"""
    p = mul(a, b)
    ah, al = _split(a)
    bh, bl = _split(b)
    e = add(add(add(sub(mul(ah, bh), p), mul(ah, bl)), mul(al, bh)), mul(al, bl))
    return p, e


def _round_to_odd_sum(x, y):
    """RO(x + y): the exact sum truncated toward zero, with the last significand bit forced to 1 if inexact"""
    s, e = two_sum(x, y)
    sb = jax.lax.bitcast_convert_type(s, jnp.int32)
    inexact = e != 0
    # RN rounded away from zero iff the error has the opposite sign of s: step one ulp back toward zero (on the
    # bits)
    away = inexact & ((s > 0) & (e < 0) | (s < 0) & (e > 0))
    sb = jnp.where(away, sb - 1, sb)
    sb = jnp.where(inexact, sb | 1, sb)
    return jax.lax.bitcast_convert_type(sb, jnp.float32)


def _pow2(k):
    """2^k for int32 k in [-126, 127]"""
    return jax.lax.bitcast_convert_type((k + 127) << 23, jnp.float32)


def _rebal(x):
    """exponent k in {-64, 0, 64} that brings x into [2^-60, 2^60] (0 for zeros / non-finite)"""
    ax = jnp.abs(x)
    return jnp.where((ax < _M60) & (ax > 0), 64, jnp.where((ax > _P60) & jnp.isfinite(ax), -64, 0)).astype(jnp.int32)


def fma(a, b, c):
    """RN(a b + c) with one rounding. If all operands and products are in the safe range, _fma_core is enough (one
    branch for the whole array)"""
    a, b, c = (jnp.asarray(t, jnp.float32) for t in (a, b, c))
    a, b, c = jnp.broadcast_arrays(a, b, c)
    aa, ab, ac, ap = jnp.abs(a), jnp.abs(b), jnp.abs(c), jnp.abs(mul(a, b))
    ok = lambda x: ((x >= _M60) & (x <= _P60)) | (x == 0)
    safe = jnp.all(ok(aa) & ok(ab) & ok(ac) & (((ap >= _M60) & (ap <= _P60)) | (ap == 0)))
    return jax.lax.cond(safe, lambda: _fma_core(a, b, c), lambda: _fma_full(a, b, c))


def _fma_full(a, b, c):
    """fma for operands of any size. The low products must stay normal, because TPUs and XLA on CPUs flush
    subnormals. So a and b are scaled by powers of two into [2^-60, 2^60], the product up by 2^64 if it is still
    tiny, c in the same way, and the result back. This is exact while c 2^k and the result are normal. If c 2^k is
    not exact, one term dominates and the plain sum is right."""
    ka, kb = _rebal(a), _rebal(b)
    a1, b1 = mul(a, _pow2(ka)), mul(b, _pow2(kb))
    kp = jnp.where((jnp.abs(mul(a1, b1)) < _M60) & (a1 != 0) & (b1 != 0), 64, 0).astype(jnp.int32)
    a1 = mul(a1, _pow2(kp))
    k = ka + kb + kp
    # c 2^k in two exact steps
    k1 = jnp.clip(k, -126, 126)  # both 2^k1 and 2^-k1 must be normal
    c1 = mul(mul(c, _pow2(k1)), _pow2(k - k1))
    back = mul(mul(c1, _pow2(-k1)), _pow2(k1 - k))
    c_ok = (back == c) & jnp.isfinite(c1) & ((c1 != 0) | (c == 0))
    r = _fma_core(a1, b1, c1)
    r = mul(mul(r, _pow2(-k1)), _pow2(k1 - k))
    return jnp.where(c_ok, r, add(mul(a, b), c))


def _fma_core(a, b, c):
    """fma for operands and products that are zero or have a magnitude in [2^-60, 2^60]"""
    uh, ul = two_prod(a, b)
    th, tl = two_sum(c, uh)
    v = _round_to_odd_sum(tl, ul)
    r = add(th, v)
    # exact products, zeros and non-finite values: the plain sum is the answer
    simple = (ul == 0) | ~jnp.isfinite(uh)
    return jnp.where(simple, add(uh, c), r)


def to_bf16(x):
    """fp32 -> bf16, nearest even, computed on the bits (the convert instruction of a TPU rounds differently); NaN
    stays NaN"""
    x = jnp.asarray(x, jnp.float32)
    b = jax.lax.bitcast_convert_type(x, jnp.uint32)
    r = (b + jnp.uint32(0x7FFF) + ((b >> 16) & jnp.uint32(1))) >> 16
    r = jnp.where(jnp.isnan(x), (b >> 16) | jnp.uint32(0x40), r)
    return jax.lax.bitcast_convert_type(r.astype(jnp.uint16), jnp.bfloat16)


def bf16_round(x):
    """fp32 -> nearest bf16 value, kept in fp32"""
    return to_bf16(x).astype(jnp.float32)
