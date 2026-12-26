"""The other operators of Qwen3-8B under SamePath XV: RMSNorm (with the residual addition), SiLU, RMSNorm per head
with the rotary embedding, log-softmax, and the correctly rounded division of the logits by the temperature."""

import jax
import jax.numpy as jnp

from xvjax import xvmath as M
from xvjax.fp32 import add, bf16_round, fma, mul, sub, to_bf16

F = jnp.float32


def _inv_n(n):
    return F(1.0 / n)


def rmsnorm(x, w, eps, residual=None):
    """x, residual [T, N] bf16, w [N] bf16 -> y bf16 [T, N], and with a residual also the new residual x + residual"""
    s = x.astype(F)
    if residual is not None:
        s = add(s, residual.astype(F))
        rout = to_bf16(s)
    var = mul(M.xsum(mul(s, s), -1), _inv_n(s.shape[-1]))
    rs = M.rsqrt(add(var, F(eps)))
    y = to_bf16(mul(mul(s, rs[:, None]), w.astype(F)[None, :]))
    return (y, rout) if residual is not None else y


def silu_mul(x):
    """x [T, 2 I] bf16 (gate | up) -> bf16(silu(gate) * up) [T, I]"""
    D = x.shape[-1] // 2
    a = x[:, :D].astype(F)
    b = x[:, D:].astype(F)
    return to_bf16(mul(M.silu(a), b))


def qk_norm_rope(pos, q, k, wq, wk, eps_q, eps_k, cos_sin, head=128):
    """q [T, HQ D], k [T, HK D] bf16: RMSNorm per head, then the rotation with the fp32 table cos_sin [P, D] (cos |
    sin)"""
    T = q.shape[0]
    half = head // 2
    c = cos_sin[pos][:, None, :half]
    sn = cos_sin[pos][:, None, half:]

    def one(x, w, eps):
        H = x.shape[-1] // head
        s = x.reshape(T, H, head).astype(F)
        var = mul(M.xsum(mul(s, s), -1), _inv_n(head))
        rs = M.rsqrt(add(var, F(eps)))[:, :, None]
        wf = w.astype(F)
        y1 = bf16_round(mul(mul(s[:, :, :half], rs), wf[None, None, :half]))
        y2 = bf16_round(mul(mul(s[:, :, half:], rs), wf[None, None, half:]))
        o1 = fma(y1, c, -mul(y2, sn))
        o2 = fma(y2, c, mul(y1, sn))
        return to_bf16(jnp.concatenate([o1, o2], axis=-1)).reshape(T, H * head)

    return one(q, wq, eps_q), one(k, wk, eps_k)


def log_softmax(x):
    """rows of fp32 logits -> fp32 log-probabilities; the sum of the exponentials is exact in 2^-40 fixed point"""
    x = jnp.asarray(x, F)
    m = jnp.max(x, axis=-1, keepdims=True)
    e = M.exp(sub(x, m))
    q = mul(e, F(2.0**40)).astype(jnp.int64)  # trunc(e 2^40)
    tot = mul(M.i64_to_f32_rn(jnp.sum(q, axis=-1, keepdims=True)), F(2.0**-40))
    lse = add(m, M.log(tot))
    return sub(x, lse)


def _next(x, d):
    """the fp32 neighbour of a finite x: one step up (d = 1) or down (d = -1)"""
    b = jax.lax.bitcast_convert_type(x, jnp.int32)
    up = jnp.where(x >= 0, b + 1, b - 1)
    # below +0: the smallest negative
    dn = jnp.where(x > 0, b - 1, jnp.where(x == 0, jnp.int32(-2147483647), b + 1))
    return jax.lax.bitcast_convert_type(jnp.where(d > 0, up, dn), F)


def div_ieee(a, b):
    """a / b correctly rounded (nearest even), for finite a and normal b: an estimate q, then the one of q - ulp, q
    and q + ulp with the smallest remainder |a - b q|"""
    a, b = jnp.asarray(a, F), jnp.asarray(b, F)
    q = M.div(a, b)
    cands = [_next(q, -1), q, _next(q, 1)]
    rem = [jnp.abs(fma(-b, c, a)) for c in cands]
    best, br = cands[1], rem[1]
    for c, r in ((cands[0], rem[0]), (cands[2], rem[2])):
        even = (jax.lax.bitcast_convert_type(c, jnp.int32) & 1) == 0
        take = (r < br) | ((r == br) & even)
        best = jnp.where(take, c, best)
        br = jnp.where(take, r, br)
    return best
