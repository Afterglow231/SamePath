"""fp32 scalar functions of SamePath XV, built from plain fp32 add and multiply and 32-bit integer operations.

XV is defined with fused multiply-add (FMA) steps, and a TPU has no FMA. So every fused step is either replaced by a
plain a * b + c, where that gives the same result for every input that can occur, or emulated exactly. The C
programs in tests/proofs check these claims. The functions run in XLA and inside Pallas kernels.

_b(x) marks a value that must be rounded to fp32 before it is used again. On a TPU this always holds, and _b does
nothing. XLA on a CPU may contract a * b + c into an FMA. XV_FENCE=1 (used by the CPU tests) makes _b an
optimization barrier.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np

F = jnp.float32
I32 = jnp.int32
U32 = jnp.uint32
bc = jax.lax.bitcast_convert_type
FENCE = os.environ.get("XV_FENCE", "0") == "1"
_b = (lambda x: jax.lax.optimization_barrier(x)) if FENCE else (lambda x: x)
f_ = np.float32
E = [
    f_(c)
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
LOG2E = f_(1.4426950408889634)


def pow2(k):
    """2^k for int32 k in [-126, 127]"""
    return bc((k + 127) << 23, F)


def split(a):
    """Veltkamp split: a = h + l exactly, 12 bits each"""
    t = _b(f_(4097.0) * a)
    h = _b(t - _b(t - a))
    return h, _b(a - h)


def _ul(ah, al, bh, bl, uh):
    """the exact error a b - uh of the rounded product uh = RN(a b), from the split factors"""
    return _b(_b(_b(_b(ah * bh) - uh) + _b(ah * bl)) + _b(al * bh)) + _b(al * bl)


def ro(a, b):
    """a + b rounded to odd"""
    s = _b(a + b)
    bb = _b(s - a)
    e = _b(_b(a - _b(s - bb)) + _b(b - bb))
    i = bc(s, I32)
    away = ((s > 0) & (e < 0)) | ((s < 0) & (e > 0))
    i = jnp.where(away, i - 1, i)
    return bc(jnp.where(e != 0, i | 1, i), F)


def hfma(a, b, bs, c, odd=True):
    """RN(a b + c) for |c| >= |a b|, bs = split(b). odd=False adds the low parts with RN instead of rounding to odd;
    it is used only where the tests show the same result"""
    uh = _b(a * b)
    ah, al = split(a)
    ul = _b(_ul(ah, al, *bs, uh))
    th = _b(c + uh)
    tl = _b(uh - _b(th - c))
    return _b(th + (ro(tl, ul) if odd else _b(tl + ul)))


def _reduce(x):
    """x -> integer part n and fraction in [-0.5, 0.5]"""
    x = jnp.minimum(jnp.maximum(x, f_(-150.0)), f_(128.0))
    n = jnp.floor(_b(x + f_(0.5)))
    return n, _b(x - n)


def _poly(fr, k0, odd):
    """2^fr by Horner's rule; the steps k >= k0 are plain, the others emulated"""
    p = _b(_b(fr * E[8]) + E[7])
    fs = split(fr)
    for k in range(6, -1, -1):
        p = _b(_b(p * fr) + E[k]) if k >= k0 else hfma(p, fr, fs, E[k], odd)
    return p


def _scale(p, n):
    ni = n.astype(I32)
    r = _b(p * pow2(jnp.maximum(ni, -126)))
    return jnp.where(ni < -126, f_(0.0), r)


def exp2(x):
    """xv_exp2 for x <= 127.5. The steps k < 7 are emulated with rounding to odd (tests/proofs/exp2.c: every
    fraction)"""
    n, fr = _reduce(x)
    return _scale(_poly(fr, 7, True), n)


def bf16r(x):
    """x rounded to bf16 (nearest, ties to even) on the bits, kept in fp32; finite x"""
    b = bc(x, U32)
    return bc((b + U32(0x7FFF) + ((b >> 16) & U32(1))) & U32(0xFFFF0000), F)


def exp2_bf16(x):
    """xv_exp2(x) rounded to bf16: only the last two steps need the emulation (tests/proofs/exp2.c: every fraction)"""
    n, fr = _reduce(x)
    return bf16r(_scale(_poly(fr, 2, False), n))


def rfma(a, as_, b, c):
    """RN(c - a b) when a b is within a factor 2 of c; as_ = split(a)"""
    uh = _b(a * b)
    return _b(_b(c - uh) - _b(_ul(*as_, *split(b), uh)))


def rcp(ax):
    """xv_rcp for ax > 0: the first three Newton steps may be plain (tests/proofs/rcp.c: every mantissa, 121
    exponents)"""
    y = bc(I32(0x7EF311C3) - bc(ax, I32), F)
    for _ in range(3):
        e = _b(f_(1.0) - _b(ax * y))
        y = _b(y + _b(y * e))
    e = rfma(ax, split(ax), y, f_(1.0))
    return hfma(e, y, split(y), y)
