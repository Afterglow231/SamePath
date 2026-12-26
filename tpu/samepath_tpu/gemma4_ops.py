"""The scalar functions and small operators of Gemma 4 under SamePath XV, without FMA and without 64-bit integers.

gelu_tanh, gelu_erf and softcap take bf16 values only. tests/proofs/gelu.c checks for every one of them which fused
steps need the emulation; the other steps are plain a b + c. tests/cpu/test_gemma4.py checks this file against
the C++ reference.
"""

import jax
import jax.numpy as jnp
import numpy as np

from samepath_tpu import fmath as fm, fmath_ext
from samepath_tpu.fmath import _b, bf16r, f_

F, I32 = jnp.float32, jnp.int32
T5 = [
    f_(c)
    for c in (
        -0.3333333134651184,
        0.13333293795585632,
        -0.05395966023206711,
        0.02178289368748665,
        -0.008414180018007755,
        0.0023960883263498545,
    )
]
RA = [
    f_(c)
    for c in (
        0.12837916612625122,
        -0.37612634897232056,
        0.11283695697784424,
        -0.026859402656555176,
        0.005201044492423534,
        -0.000814284139778465,
        8.370669092983007e-05,
    )
]
RB = [
    f_(c)
    for c in (
        4.0337930840905756e-05,
        -1.1286723613739014,
        -0.6356688737869263,
        -0.10458312183618546,
        0.021358538419008255,
        -0.0016206331783905625,
        -0.0007313265232369304,
        0.0003329666506033391,
        -6.825198215665296e-05,
        7.525438832090003e-06,
        -3.595829412006424e-07,
    )
]


def _half(a, b, c):
    """a b + c for |c| >= |a b|, with the low parts added by a plain addition"""
    return fm.hfma(a, b, fm.split(b), c, False)


def _horner(x, c, emu=()):
    """Horner's rule from c[-1] down to c[0]; the coefficients with an index in emu are added by _half"""
    p = c[-1]
    for k in range(len(c) - 2, -1, -1):
        p = _half(p, x, c[k]) if k in emu else _b(_b(p * x) + c[k])
    return p


def _exp(x, k0):
    """xv_exp for x <= 88; the polynomial steps k < k0 are emulated"""
    n, fr = fm._reduce(_b(x * fm.LOG2E))
    return fm._scale(fm._poly(fr, k0, False), n)


def _rcp(x):
    """xv_rcp for x > 0 where only the last remainder needs its low part"""
    y = fm.bc(I32(0x7EF311C3) - fm.bc(x, I32), F)
    for _ in range(3):
        y = _b(y + _b(y * _b(f_(1.0) - _b(x * y))))
    return _b(y + _b(y * fm.rfma(x, fm.split(x), y, f_(1.0))))


def _tanh(x, k0):
    """xv_tanh: a polynomial for |x| < 0.55, else 1 - 2 / (exp(2 |x|) + 1)"""
    a = jnp.abs(x)
    s = _b(a * a)
    small = _half(_b(a * s), _horner(s, T5), a)
    big = _b(f_(1.0) - _b(f_(2.0) * _rcp(_b(_exp(_b(f_(2.0) * jnp.minimum(a, f_(10.0))), k0) + f_(1.0)))))
    r = jnp.where(a < f_(0.55), small, big)
    return jnp.where(x < 0, -r, r)


def gelu_tanh(x):
    """xv_gelu_tanh: the tanh form of GELU, used by the dense MLP"""
    u = _b(f_(0.7978845608028654) * _b(x + _b(f_(0.044715) * _b(_b(x * x) * x))))
    return _b(_b(f_(0.5) * x) * _b(f_(1.0) + _tanh(u, 1)))


def _erf(x):
    """xv_erf: a polynomial for |x| < 0.921875, else 1 - exp(q(|x|))"""
    a = jnp.abs(x)
    small = _half(a, _horner(_b(a * a), RA, (0, 1)), a)
    b = jnp.minimum(a, f_(3.92))
    q = _horner(b, RB[1:], (0, 1))
    uh = _b(q * b)  # here the constant term is the smaller operand, so the two-sum is the other way round
    th = _b(uh + RB[0])
    q = _b(th + _b(_b(RB[0] - _b(th - uh)) + _b(fm._ul(*fm.split(q), *fm.split(b), uh))))
    big = jnp.where(a > f_(3.92), f_(1.0), _b(f_(1.0) - _exp(q, 1)))
    r = jnp.where(a < f_(0.921875), small, big)
    return jnp.where(x < 0, -r, r)


def gelu_erf(x):
    """xv_gelu_erf: the erf form of GELU, used by the experts"""
    return _b(_b(f_(0.5) * x) * _b(f_(1.0) + _erf(_b(x * f_(0.7071067811865476)))))


R30 = np.uint32(0x3D088889).view(np.float32)  # xv_rcp(30)


def softcap(x):
    """the final soft cap 30 xv_tanh(xv_div(x, 30)) in fp32, for bf16-valued x that is zero or has 2^-100 <= |x| <
    2^120"""
    c = f_(30.0)
    q = _b(x * R30)
    e = fm.rfma(jnp.full_like(q, c), fm.split(jnp.full_like(q, c)), q, x)
    return _b(c * _tanh(_half(e, jnp.full_like(q, R30), q), 2))


def xsum(x):
    """xv_sum over the last axis of non-negative fp32 terms: an exact fixed-point sum, rounded once"""
    m = jnp.max(x, axis=-1)
    k = jnp.clip(42 - (((fm.bc(m, I32) >> 23) & 0xFF) - 127), -126, 126)
    a, b, c = fmath_ext._limbs(_b(x * fm.pow2(k)[..., None]))
    return jnp.where(
        m > 0, _b(fmath_ext.limbs_to_f32(jnp.sum(a, -1), jnp.sum(b, -1), jnp.sum(c, -1)) * fm.pow2(-k)), f_(0.0)
    )


def inv_rms(s, eps):
    """xv_rsqrt(xv_sum(s^2) / N + eps) [..., 1]"""
    return fmath_ext.rsqrt(_b(_b(fmath_ext.xsum_sq(s) * f_(1.0 / s.shape[-1])) + f_(eps)))[..., None]


def norm(x, w, eps, rs=None):
    """RMSNorm of bf16-valued x [..., N] -> bf16-valued fp32. rs = inv_rms(x) if it is already known; w None: no
    scale"""
    y = _b(x * (inv_rms(x, eps) if rs is None else rs))
    return bf16r(y if w is None else _b(y * w))


def dual_norm(x1, w1, x2, w2, w3, res, scalar, eps):
    """(norm(norm(x1) w1 + norm(x2) w2) w3 + res) scalar: fp32 inside, one rounding to bf16 at the end"""
    y = _b(_b(x1 * inv_rms(x1, eps)) * w1)
    c = _b(y + _b(_b(x2 * inv_rms(x2, eps)) * w2))
    y = _b(_b(c * inv_rms(c, eps)) * w3)
    return bf16r(_b(_b(y + res) * scalar))


def rope(x, c, s):
    """the rotation of x [..., D] (bf16-valued fp32) by c, s [..., D / 2]"""
    h = x.shape[-1] // 2
    a, b = x[..., :h], x[..., h:]
    return bf16r(jnp.concatenate([fmath_ext.fma(a, c, -_b(b * s)), fmath_ext.fma(b, c, _b(a * s))], axis=-1))


def routing(lg, scale, k=8, glue=None):
    """router logits -> weights and ids of the k best experts (ties: the lower id): softmax over the k logits, times
    the output scale of the expert. glue: glue.glue, or None for ordinary XLA operations"""
    v, ids = jax.lax.top_k(lg, k)

    def f(v, s):
        e = fm.exp2(_b(_b(v - v[:, :1]) * fm.LOG2E))
        return _b(fmath_ext.div(e, xsum(e)[:, None]) * s)

    w = f(v, scale[ids]) if glue is None else glue(f, [v, scale[ids]], [(k, F)])[0]
    return w, ids.astype(I32)
