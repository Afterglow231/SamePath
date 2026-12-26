"""The scalar functions of SamePath XV: exp2, exp, reciprocal, division, reciprocal square root, log2, log, sigmoid,
SiLU, and the exact sum. Every step is a rounded addition or multiplication or an FMA of fp32.py, in a fixed order,
so every machine that rounds correctly gives the same bits. Results that are subnormal are flushed to zero on TPUs
and by XLA on CPUs; the models never depend on them. The 64-bit sums need jax_enable_x64."""

import jax
import jax.numpy as jnp

from xvjax.fp32 import add, fma, mul, sub

F = jnp.float32
I32 = jnp.int32


def f(x):
    return jnp.asarray(x, F)


def bc_f(i):
    return jax.lax.bitcast_convert_type(jnp.asarray(i, I32), F)


def bc_i(x):
    return jax.lax.bitcast_convert_type(jnp.asarray(x, F), I32)


def pow2i(e):
    """2^e as fp32 for integer e in [-126, 127] (exact)"""
    return bc_f((e + 127) << 23)


LOG2E = F(1.4426950408889634)
LN2 = F(0.6931471805599453)
_E = [
    F(c)
    for c in (
        1.0,
        0.6931471805599453,
        0.2402265069591007,
        0.05550410866482158,
        0.009618129107628477,
        0.0013333558146428443,
        0.00015403530393381606,
        1.525273380405984e-05,
        1.3215486790144307e-06,
    )
]


def exp2(x):
    """2^x: x = n + fr with fr in [-0.5, 0.5], a polynomial in fr, then the scale 2^n"""
    x = jnp.minimum(jnp.maximum(f(x), F(-150.0)), F(128.0))
    n = jnp.floor(add(x, F(0.5)))
    fr = sub(x, n)
    p = fma(fr, _E[8], _E[7])
    for k in (6, 5, 4, 3, 2, 1, 0):
        p = fma(p, fr, _E[k])
    ni = n.astype(I32)
    nc = jnp.minimum(jnp.maximum(ni, -126), 127)
    r = mul(p, pow2i(nc))
    r = jnp.where(ni < -126, F(0.0), r)
    return jnp.where(ni > 127, F(jnp.inf), r)


def exp(x):
    return exp2(mul(f(x), LOG2E))


def rcp(x):
    """1 / x: an estimate from the bits, then four Newton steps"""
    x = f(x)
    ax = jnp.abs(x)
    y = bc_f(0x7EF311C3 - bc_i(ax))
    for _ in range(4):
        e = fma(-ax, y, F(1.0))
        y = fma(y, e, y)
    return jnp.where(x < 0, -y, y)


def div(a, b):
    """a / b: q = a rcp(b), then one correction with the remainder"""
    a, b = f(a), f(b)
    r = rcp(b)
    q = mul(a, r)
    e = fma(-b, q, a)
    return fma(r, e, q)


def rsqrt(x):
    """1 / sqrt(x): an estimate from the bits, then three Newton steps"""
    x = f(x)
    y = bc_f(0x5F3759DF - (bc_i(x) >> 1))
    h = mul(F(0.5), x)
    for _ in range(3):
        t = mul(y, y)
        y = mul(y, fma(-h, t, F(1.5)))
    return y


_L = [
    F(c)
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
    """log2(x) for x > 0: the exponent plus an odd polynomial in (m - 1) / (m + 1)"""
    bits = bc_i(f(x))
    e = ((bits >> 23) & 0xFF) - 127
    m = bc_f((bits & 0x7FFFFF) | 0x3F800000)
    big = m > F(1.4142135623730951)
    m = jnp.where(big, mul(m, F(0.5)), m)
    e = jnp.where(big, e + 1, e)
    t = sub(m, F(1.0))
    s = div(t, add(t, F(2.0)))
    s2 = mul(s, s)
    p = fma(s2, _L[6], _L[5])
    for k in (4, 3, 2, 1, 0):
        p = fma(p, s2, _L[k])
    return fma(p, s, e.astype(F))


def log(x):
    return mul(log2(x), LN2)


def sigmoid(x):
    xc = jnp.minimum(jnp.maximum(f(x), F(-80.0)), F(80.0))
    return rcp(add(F(1.0), exp(-xc)))


def silu(x):
    x = f(x)
    return mul(x, sigmoid(x))


def i64_to_f32_rn(t):
    """int64 -> fp32, nearest even, with integer operations only (the value of an IEEE conversion)"""
    t = jnp.asarray(t, jnp.int64)
    neg = t < 0
    n = jnp.where(neg, -t, t).astype(jnp.uint64)
    lz = jax.lax.clz(n).astype(jnp.int64)
    top = 63 - lz  # index of the leading 1 (n > 0)
    sh = jnp.maximum(top - 23, 0)
    mant = (n >> sh.astype(jnp.uint64)).astype(jnp.int64)
    rem = (n & ((jnp.uint64(1) << sh.astype(jnp.uint64)) - jnp.uint64(1))).astype(jnp.int64)
    half = jnp.where(sh > 0, jnp.int64(1) << jnp.maximum(sh - 1, 0), jnp.int64(1) << 62)
    up = (sh > 0) & ((rem > half) | ((rem == half) & ((mant & 1) == 1)))
    mant = mant + up.astype(jnp.int64)
    carry = mant >= (1 << 24)
    mant = jnp.where(carry, mant >> 1, mant)
    sh = jnp.where(carry, sh + 1, sh)
    ex = jnp.where(top >= 23, sh + 23, top) + 127
    bits = (ex << 23) | (mant & 0x7FFFFF)
    bits = jnp.where(neg, bits | (jnp.int64(1) << 31), bits)
    r = jax.lax.bitcast_convert_type(bits.astype(jnp.uint32), F)
    return jnp.where(t == 0, F(0.0), r)


def xsum(x, axis=-1):
    """the sum over an axis in 64-bit fixed point, on a scale set by the largest magnitude: the integer sum is
    exact, so its order does not matter, and there is one conversion back to fp32"""
    x = f(x)
    m = jnp.max(jnp.abs(x), axis=axis)
    em = ((bc_i(m) >> 23) & 0xFF) - 127
    k = jnp.minimum(jnp.maximum(42 - em, -126), 126)
    sc = pow2i(k)
    isc = bc_f((127 - k) << 23)
    q = mul(x, jnp.expand_dims(sc, axis)).astype(jnp.int64)  # exact scaling, truncation toward zero
    t = jnp.sum(q, axis=axis)
    return jnp.where(m > 0, mul(i64_to_f32_rn(t), isc), F(0.0))


def xcumsum(x, axis=-1):
    """the running sums in the same fixed point"""
    x = f(x)
    m = jnp.max(jnp.abs(x), axis=axis, keepdims=True)
    em = ((bc_i(m) >> 23) & 0xFF) - 127
    k = jnp.minimum(jnp.maximum(42 - em, -126), 126)
    q = mul(x, pow2i(k)).astype(jnp.int64)
    t = jnp.cumsum(q, axis=axis)
    return jnp.where(m > 0, mul(i64_to_f32_rn(t), bc_f((127 - k) << 23)), F(0.0))
