"""The canonical attention of SamePath XV: the order of every sum depends only on the position of a key, never on
the batch or on the way the prompt was cut.

  segments  512 keys. Each segment has its own running softmax; at the end the segments are merged from left to
            right
  tiles     64 keys. Per tile: the new running maximum m, the rescaling of the sums, then the 64 keys in order
  scores    sum over d = 0 .. D - 1 of q_d k_d, added in this order (a product of two bf16 values is exact in fp32)
  p         2^(score - m) rounded to bf16; l = sum of p, acc = sum of p v, added in key order
  segment   o = acc / l and lse = m + log2(l)
A query sees the keys up to its own position.
"""

import os

import jax
import jax.numpy as jnp

from xvjax import xvmath as M
from xvjax.fp32 import add, bf16_round, mul, sub, to_bf16

F = jnp.float32
SEG = 512
N_T = 64
NEG_INF = F(-jnp.inf)
# XV_ATTN_UNROLL=1: unroll the sums without barriers, so XLA can fuse a whole sum into one loop. Every product in
# them is exact and XLA does not reorder fp32 additions, so the bits stay the same.
_UNROLL = os.environ.get("XV_ATTN_UNROLL", "0") == "1"


def _scores(q, kh):
    """q [Q, H, D], kh [H, L, D] fp32 -> the scores [Q, H, L]"""
    D = q.shape[-1]
    if _UNROLL:
        acc = jnp.zeros((q.shape[0], q.shape[1], kh.shape[1]), F)
        for d in range(D):
            acc = acc + q[:, :, d][:, :, None] * kh[:, :, d][None, :, :]
        return acc

    def body(d, acc):
        return add(acc, mul(q[:, :, d][:, :, None], kh[:, :, d][None, :, :]))

    return jax.lax.fori_loop(0, D, body, jnp.zeros((q.shape[0], q.shape[1], kh.shape[1]), F))


def attend(q, k, v, qpos, qk_scale):
    """one request: q [Q, HQ, D] bf16 at the positions qpos [Q], k and v [L, HK, D] bf16 of the positions 0 .. L - 1
    -> [Q, HQ, D] bf16"""
    Q, HQ, D = q.shape
    L, HK, _ = k.shape
    G = HQ // HK
    Lp = -(-L // N_T) * N_T
    qf = q.astype(F)
    kh = jnp.repeat(k.astype(F), G, axis=1).transpose(1, 0, 2)  # [HQ, L, D]
    vh = jnp.repeat(v.astype(F), G, axis=1).transpose(1, 0, 2)  # [HQ, L, D]
    kh = jnp.pad(kh, ((0, 0), (0, Lp - L), (0, 0)))
    vh = jnp.pad(vh, ((0, 0), (0, Lp - L), (0, 0)))
    s = mul(_scores(qf, kh), F(qk_scale))  # [Q, HQ, Lp]
    n = jnp.arange(Lp)
    valid = n[None, :] <= qpos[:, None]  # [Q, Lp]; padding keys lie behind every query
    s = jnp.where(valid[:, None, :], s, NEG_INF)

    a = jnp.zeros((Q, HQ, D), F)
    e_sum = jnp.zeros((Q, HQ), F)
    e_max = jnp.full((Q, HQ), NEG_INF)
    nseg = -(-Lp // SEG)
    for j in range(nseg):
        m = jnp.full((Q, HQ), NEG_INF)
        l = jnp.zeros((Q, HQ), F)
        acc = jnp.zeros((Q, HQ, D), F)
        for t0 in range(j * SEG, min((j + 1) * SEG, Lp), N_T):
            st = s[:, :, t0 : t0 + N_T]
            m_new = jnp.maximum(m, jnp.max(st, axis=-1))
            m_use = jnp.where(m_new == NEG_INF, F(0.0), m_new)
            alpha = M.exp2(sub(m, m_use))
            p = bf16_round(M.exp2(sub(st, m_use[:, :, None])))  # [Q, HQ, N_T]
            vt = vh[:, t0 : t0 + N_T, :]  # [HQ, N_T, D]
            l = mul(l, alpha)
            acc = mul(acc, alpha[:, :, None])

            if _UNROLL:
                for i in range(N_T):
                    l = l + p[:, :, i]
                    acc = acc + p[:, :, i][:, :, None] * vt[:, i, :][None, :, :]
                m = m_new
                continue

            def body(i, c):
                l_, acc_ = c
                pi = jax.lax.dynamic_index_in_dim(p, i, axis=2, keepdims=False)  # [Q, HQ]
                vi = jax.lax.dynamic_index_in_dim(vt, i, axis=1, keepdims=False)  # [HQ, D]
                return add(l_, pi), add(acc_, mul(pi[:, :, None], vi[None, :, :]))

            l, acc = jax.lax.fori_loop(0, N_T, body, (l, acc))
            m = m_new
        o_j = M.div(acc, l[:, :, None])
        lse = add(m, M.log2(l))
        has = (qpos >= j * SEG)[:, None]  # [Q, 1]
        n_max = jnp.maximum(e_max, lse)
        old = M.exp2(sub(e_max, n_max))
        w = M.exp2(sub(lse, n_max))
        a2 = add(mul(a, old[:, :, None]), mul(w[:, :, None], o_j))
        s2 = add(mul(e_sum, old), w)
        a = jnp.where(has[:, :, None], a2, a)
        e_sum = jnp.where(has, s2, e_sum)
        e_max = jnp.where(has, n_max, e_max)
    return to_bf16(M.div(a, e_sum[:, :, None]))
