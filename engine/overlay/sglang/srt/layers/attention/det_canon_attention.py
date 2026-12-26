"""Canonical split-KV attention for SGLang's triton backend (deterministic mode, SGLANG_DET_CANON_ATTN=1).

Numerics:
  * keys cut into absolute-position segments [j*SEG, (j+1)*SEG); inside a segment an online softmax over N_T-key
    tiles in order (exp2 domain), row sum on the tensor core (dot(p_bf16, ones)), partial o_j = acc/l, lse_j
  * partials merged left to right j = 0, 1, ... ; out = acc / E -> bf16; all launches enable_fp_fusion=False
  * decode / verify: split kernel (grid over segments) + merge kernel; prefill / extend: fused kernel that loops over
    the segments of each row and merges in registers. Same @triton.jit helpers => same bits per row.
SGLang integration (addressing only):
  * KV slots of a row's keys come from two sources: kv_indices[kv_indptr[b] + kpos] for kpos < P (P = cached prefix
    length = kv_indptr[b+1]-kv_indptr[b]) and ext_loc[qo_indptr[b] + kpos - P] for the tokens of this forward
    (out_cache_loc, already written to the pool). DECODE_KV=True: kv_indptr already covers all keys (decode).
  * merge grid (batch, query row in request, head block); a row's absolute position is derived from the indptrs.
"""
import os

import triton
import triton.language as tl

LOG2E = 1.4426950408889634
SEG = 512
N_T = 64

# cross-vendor variant (SGLANG_DET_XV=1): exp2 / log2 / division from xv_math (same bits on NVIDIA and AMD); otherwise the
# hardware instructions exactly as before (the wrappers inline to the same code).
from sglang.srt.batch_invariant_ops.xv_math import xv_div, xv_exp2, xv_log2  # noqa: E402

_XV = os.environ.get("SGLANG_DET_XV", "0") == "1"


@triton.jit
def _hw_exp2(x):
    return tl.exp2(x)


@triton.jit
def _hw_log2(x):
    return tl.log2(x)


@triton.jit
def _hw_div(a, b):
    return a / b


_exp2 = xv_exp2 if _XV else _hw_exp2
_log2 = xv_log2 if _XV else _hw_log2
_div = xv_div if _XV else _hw_div


def n_t_for(d):
    """Key tile of the canonical plan per head dim. 64 up to D=256; 32 for D=512 so that the K and V tiles fit the
    smallest shared memory in the GPU class (sm_120, ~100 KB). Part of the numerics plan, identical on every GPU."""
    return 64 if d <= 256 else 32


@triton.jit
def _seq_bounds(qo_indptr, kv_indptr, b, DECODE_KV: tl.constexpr):
    q_start = tl.load(qo_indptr + b).to(tl.int32)
    q_len = tl.load(qo_indptr + b + 1).to(tl.int32) - q_start
    kv_base = tl.load(kv_indptr + b).to(tl.int32)
    n_kv = tl.load(kv_indptr + b + 1).to(tl.int32) - kv_base
    if DECODE_KV:
        L = n_kv
        P = n_kv
    else:
        P = n_kv
        L = n_kv + q_len
    return q_start, q_len, kv_base, P, L


@triton.jit
def _load_rows(Q, q_start, qt, pid_h, q_len, L, stride_qt, stride_qh,
               G: tl.constexpr, ROW_G: tl.constexpr, BLOCK_M: tl.constexpr, D: tl.constexpr):
    ROWS_POS: tl.constexpr = BLOCK_M // ROW_G
    i = tl.arange(0, BLOCK_M)
    qi = qt * ROWS_POS + i // ROW_G
    if ROW_G == 1:
        head = pid_h + i * 0
        hk = pid_h // G
    else:
        head = pid_h * G + i % ROW_G
        hk = pid_h
    row_ok = qi < q_len
    if ROW_G != 1:
        row_ok = row_ok & (i % ROW_G < G)
    pos = (L - q_len) + qi
    offs_d = tl.arange(0, D)
    q = tl.load(Q + (q_start + qi)[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)
    return q, qi, head, hk, row_ok, pos


@triton.jit
def _segment(q, K, V, kv_indices, kv_base, ext_loc, q_start, P, hk, stride_kt, stride_kh, stride_vt, stride_vh,
             pos, L, t_lo, seg_hi, WIN, lb_load, qk_scale, BLOCK_M: tl.constexpr, D: tl.constexpr,
             N_T: tl.constexpr, DECODE_KV: tl.constexpr):
    """Online softmax over the N_T tiles of one segment, in order. Returns normalized partial o and lse (log2)."""
    offs_n = tl.arange(0, N_T)
    offs_d = tl.arange(0, D)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l16 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    ones16 = tl.full([N_T, 16], 1.0, tl.bfloat16)
    # t_lo is a multiple of N_T: tiles skipped before it lie entirely outside every row's window (they would only add
    # exact zeros), so the per-row result does not depend on where the loop starts.
    for start in range(t_lo, seg_hi, N_T):
        kpos = start + offs_n
        # keys below lb_load are outside every row's window: never read them (a sliding-window pool may have
        # evicted those slots); they load as 0 and are masked to -inf below, i.e. contribute exact zeros
        in_seq = (kpos < L) & (kpos >= lb_load)
        if DECODE_KV:
            loc = tl.load(kv_indices + kv_base + kpos, mask=in_seq, other=0).to(tl.int64)
        else:
            in_pre = kpos < P
            lp = tl.load(kv_indices + kv_base + kpos, mask=in_seq & in_pre, other=0).to(tl.int64)
            le = tl.load(ext_loc + q_start + (kpos - P), mask=in_seq & (kpos >= P), other=0).to(tl.int64)
            loc = tl.where(in_pre, lp, le)
        kT = tl.load(K + loc[None, :] * stride_kt + hk * stride_kh + offs_d[:, None], mask=in_seq[None, :], other=0.0)
        v = tl.load(V + loc[:, None] * stride_vt + hk * stride_vh + offs_d[None, :], mask=in_seq[:, None], other=0.0)
        s = tl.dot(q, kT) * qk_scale
        # sliding window (WIN >= 0): key k is visible from query q iff q <= k + WIN (SGLang convention)
        valid = (kpos[None, :] <= pos[:, None]) & ((WIN < 0) | (kpos[None, :] + WIN >= pos[:, None]))
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = _exp2(m_i - m_use)
        p32 = _exp2(s - m_use[:, None])
        p = p32.to(tl.bfloat16)
        l16 = tl.dot(p, ones16, l16 * alpha[:, None])  # canonical row sum (fixed MMA K-chain)
        acc = tl.dot(p, v, acc * alpha[:, None])
        m_i = m_new
    l = tl.max(l16, 1)
    o = _div(acc, l[:, None])
    lse = m_i + _log2(l)
    return o, lse


@triton.jit
def _kv_loc(kv_indices, kv_base, ext_loc, q_start, P, L, kpos, lb_load, DECODE_KV: tl.constexpr):
    """KV-pool slots of keys kpos (as _segment computes them) and whether each key is in the sequence."""
    in_seq = (kpos < L) & (kpos >= lb_load)
    if DECODE_KV:
        loc = tl.load(kv_indices + kv_base + kpos, mask=in_seq, other=0).to(tl.int64)
    else:
        in_pre = kpos < P
        lp = tl.load(kv_indices + kv_base + kpos, mask=in_seq & in_pre, other=0).to(tl.int64)
        le = tl.load(ext_loc + q_start + (kpos - P), mask=in_seq & (kpos >= P), other=0).to(tl.int64)
        loc = tl.where(in_pre, lp, le)
    return loc, in_seq


@triton.jit
def _s_sub(Q, qrow, head, row_ok, stride_qt, stride_qh, K, hk, stride_kt, stride_kh, loc, in_seq, pos, kpos, WIN,
           qk_scale, BLOCK_M: tl.constexpr, D: tl.constexpr):
    """Scores of BLOCK_M rows against 16 keys: q @ k^T over D in 16-wide chained dots (the same FMA chain over d as
    one dot), times qk_scale, masked."""
    s = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
    o16 = tl.arange(0, 16)
    for c in tl.static_range(0, D // 16):
        qc = tl.load(Q + qrow[:, None] * stride_qt + head[:, None] * stride_qh + c * 16 + o16[None, :], mask=row_ok[:, None],
                     other=0.0)
        kc = tl.load(K + loc[None, :] * stride_kt + hk * stride_kh + c * 16 + o16[:, None], mask=in_seq[None, :], other=0.0)
        s = tl.dot(qc, kc, s)
    s = s * qk_scale
    valid = (kpos[None, :] <= pos[:, None]) & ((WIN < 0) | (kpos[None, :] + WIN >= pos[:, None]))
    return tl.where(valid, s, float("-inf"))


@triton.jit
def _segment_xa(Q, qrow, head, row_ok, stride_qt, stride_qh, K, V, kv_indices, kv_base, ext_loc, q_start, P, hk,
                stride_kt, stride_kh, stride_vt, stride_vh, pos, L, t_lo, seg_hi, WIN, lb_load, qk_scale,
                BLOCK_M: tl.constexpr, D: tl.constexpr, N_T: tl.constexpr, DECODE_KV: tl.constexpr):
    """_segment for XA_DOT (fp32 FMA dots), N_T = 64: each key tile is handled as four 16-key sub-tiles and every dot
    is walked in 16-wide chunks with the accumulator passed on, so no operand is held as a full [*, D] or [D, N_T]
    tile. Per element: the score is the same chain over d; the row max over the tile is the max of the sub-tile maxima
    (exact); the row sum and p @ v continue one chain over the tile's 64 keys from (acc * alpha). Same bits."""
    offs_d = tl.arange(0, D)
    o16 = tl.arange(0, 16)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l16 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    ones16 = tl.full([16, 16], 1.0, tl.bfloat16)
    for start in range(t_lo, seg_hi, N_T):
        k0 = start + o16; k1 = start + 16 + o16; k2 = start + 32 + o16; k3 = start + 48 + o16
        loc0, in0 = _kv_loc(kv_indices, kv_base, ext_loc, q_start, P, L, k0, lb_load, DECODE_KV)
        loc1, in1 = _kv_loc(kv_indices, kv_base, ext_loc, q_start, P, L, k1, lb_load, DECODE_KV)
        loc2, in2 = _kv_loc(kv_indices, kv_base, ext_loc, q_start, P, L, k2, lb_load, DECODE_KV)
        loc3, in3 = _kv_loc(kv_indices, kv_base, ext_loc, q_start, P, L, k3, lb_load, DECODE_KV)
        s0 = _s_sub(Q, qrow, head, row_ok, stride_qt, stride_qh, K, hk, stride_kt, stride_kh, loc0, in0, pos, k0, WIN, qk_scale, BLOCK_M, D)
        s1 = _s_sub(Q, qrow, head, row_ok, stride_qt, stride_qh, K, hk, stride_kt, stride_kh, loc1, in1, pos, k1, WIN, qk_scale, BLOCK_M, D)
        s2 = _s_sub(Q, qrow, head, row_ok, stride_qt, stride_qh, K, hk, stride_kt, stride_kh, loc2, in2, pos, k2, WIN, qk_scale, BLOCK_M, D)
        s3 = _s_sub(Q, qrow, head, row_ok, stride_qt, stride_qh, K, hk, stride_kt, stride_kh, loc3, in3, pos, k3, WIN, qk_scale, BLOCK_M, D)
        m_new = tl.maximum(m_i, tl.maximum(tl.maximum(tl.max(s0, 1), tl.max(s1, 1)), tl.maximum(tl.max(s2, 1), tl.max(s3, 1))))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = _exp2(m_i - m_use)
        p0 = _exp2(s0 - m_use[:, None]).to(tl.bfloat16)
        p1 = _exp2(s1 - m_use[:, None]).to(tl.bfloat16)
        p2 = _exp2(s2 - m_use[:, None]).to(tl.bfloat16)
        p3 = _exp2(s3 - m_use[:, None]).to(tl.bfloat16)
        l16 = tl.dot(p0, ones16, l16 * alpha[:, None])
        l16 = tl.dot(p1, ones16, l16)
        l16 = tl.dot(p2, ones16, l16)
        l16 = tl.dot(p3, ones16, l16)
        v0 = tl.load(V + loc0[:, None] * stride_vt + hk * stride_vh + offs_d[None, :], mask=in0[:, None], other=0.0)
        acc = tl.dot(p0, v0, acc * alpha[:, None])
        v1 = tl.load(V + loc1[:, None] * stride_vt + hk * stride_vh + offs_d[None, :], mask=in1[:, None], other=0.0)
        acc = tl.dot(p1, v1, acc)
        v2 = tl.load(V + loc2[:, None] * stride_vt + hk * stride_vh + offs_d[None, :], mask=in2[:, None], other=0.0)
        acc = tl.dot(p2, v2, acc)
        v3 = tl.load(V + loc3[:, None] * stride_vt + hk * stride_vh + offs_d[None, :], mask=in3[:, None], other=0.0)
        acc = tl.dot(p3, v3, acc)
        m_i = m_new
    l = tl.max(l16, 1)
    o = _div(acc, l[:, None])
    lse = m_i + _log2(l)
    return o, lse


@triton.jit
def _segment_xa2(Q, qrow, head, row_ok, stride_qt, stride_qh, K, V, kv_indices, kv_base, ext_loc, q_start, P, hk,
                 stride_kt, stride_kh, stride_vt, stride_vh, pos, L, t_lo, seg_hi, WIN, lb_load, qk_scale,
                 BLOCK_M: tl.constexpr, D: tl.constexpr, N_T: tl.constexpr, DECODE_KV: tl.constexpr, CK: tl.constexpr):
    """_segment for XA_DOT with only the score dot walked over D in CK-wide chunks (accumulator passed on; q and k
    chunks loaded per chunk); row sum and p @ v exactly as _segment. Same per-element chains, same bits."""
    offs_n = tl.arange(0, N_T)
    offs_d = tl.arange(0, D)
    oc = tl.arange(0, CK)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l16 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    ones16 = tl.full([N_T, 16], 1.0, tl.bfloat16)
    for start in range(t_lo, seg_hi, N_T):
        kpos = start + offs_n
        loc, in_seq = _kv_loc(kv_indices, kv_base, ext_loc, q_start, P, L, kpos, lb_load, DECODE_KV)
        s = tl.zeros([BLOCK_M, N_T], dtype=tl.float32)
        for c in tl.static_range(0, D // CK):
            qc = tl.load(Q + qrow[:, None] * stride_qt + head[:, None] * stride_qh + c * CK + oc[None, :], mask=row_ok[:, None],
                         other=0.0)
            kc = tl.load(K + loc[None, :] * stride_kt + hk * stride_kh + c * CK + oc[:, None], mask=in_seq[None, :], other=0.0)
            s = tl.dot(qc, kc, s)
        v = tl.load(V + loc[:, None] * stride_vt + hk * stride_vh + offs_d[None, :], mask=in_seq[:, None], other=0.0)
        s = s * qk_scale
        valid = (kpos[None, :] <= pos[:, None]) & ((WIN < 0) | (kpos[None, :] + WIN >= pos[:, None]))
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = _exp2(m_i - m_use)
        p32 = _exp2(s - m_use[:, None])
        p = p32.to(tl.bfloat16)
        l16 = tl.dot(p, ones16, l16 * alpha[:, None])
        acc = tl.dot(p, v, acc * alpha[:, None])
        m_i = m_new
    l = tl.max(l16, 1)
    o = _div(acc, l[:, None])
    lse = m_i + _log2(l)
    return o, lse


@triton.jit
def _tile_start(seg_lo, lb, N_T: tl.constexpr):
    """First tile (absolute multiple of N_T) of the segment that can intersect a window whose lowest key is lb."""
    d = tl.maximum(lb - seg_lo, 0)
    return seg_lo + (d // N_T) * N_T


@triton.jit
def _merge(o_acc, e_sum, e_max, o, lse):
    n_max = tl.maximum(e_max, lse)
    old = _exp2(e_max - n_max)
    w = _exp2(lse - n_max)
    o_acc = o_acc * old[:, None] + w[:, None] * o
    e_sum = e_sum * old + w
    return o_acc, e_sum, n_max


@triton.jit
def _split_kernel(Q, K, V, Op, LSEp, qo_indptr, kv_indptr, kv_indices, ext_loc, qk_scale, n_qt,
                  stride_qt, stride_qh, stride_kt, stride_kh, stride_vt, stride_vh,
                  stride_pt, stride_ph, stride_ps, stride_lt, stride_lh,
                  WIN, G: tl.constexpr, ROW_G: tl.constexpr, BLOCK_M: tl.constexpr, D: tl.constexpr,
                  N_T: tl.constexpr, SEG: tl.constexpr, DECODE_KV: tl.constexpr, XA: tl.constexpr = 0,
                  CK: tl.constexpr = 64):
    b = tl.program_id(0)
    pid1 = tl.program_id(1)
    j = tl.program_id(2)
    pid_h = pid1 // n_qt
    qt = pid1 % n_qt
    q_start, q_len, kv_base, P, L = _seq_bounds(qo_indptr, kv_indptr, b, DECODE_KV)
    ROWS_POS: tl.constexpr = BLOCK_M // ROW_G
    if qt * ROWS_POS >= q_len:
        return
    max_pos = tl.minimum(L - q_len + qt * ROWS_POS + ROWS_POS - 1, L - 1)
    seg_lo = j * SEG
    if seg_lo > max_pos:
        return
    seg_hi = tl.minimum(seg_lo + SEG, max_pos + 1)
    lb_min = L - q_len + qt * ROWS_POS - WIN  # lowest visible key of the block's first row (if WIN >= 0)
    if (WIN >= 0) & (seg_lo + SEG - 1 < lb_min):
        return  # segment lies before every row's window
    t_lo = tl.where(WIN >= 0, _tile_start(seg_lo, lb_min, N_T), seg_lo)
    q, qi, head, hk, row_ok, pos = _load_rows(Q, q_start, qt, pid_h, q_len, L, stride_qt, stride_qh,
                                              G, ROW_G, BLOCK_M, D)
    lb_load = tl.where(WIN >= 0, lb_min, 0)
    if XA == 1:
        o, lse = _segment_xa(Q, q_start + qi, head, row_ok, stride_qt, stride_qh, K, V, kv_indices, kv_base, ext_loc,
                             q_start, P, hk, stride_kt, stride_kh, stride_vt, stride_vh, pos, L, t_lo, seg_hi, WIN,
                             lb_load, qk_scale, BLOCK_M, D, N_T, DECODE_KV)
    elif XA == 2:
        o, lse = _segment_xa2(Q, q_start + qi, head, row_ok, stride_qt, stride_qh, K, V, kv_indices, kv_base, ext_loc,
                              q_start, P, hk, stride_kt, stride_kh, stride_vt, stride_vh, pos, L, t_lo, seg_hi, WIN,
                              lb_load, qk_scale, BLOCK_M, D, N_T, DECODE_KV, CK)
    else:
        o, lse = _segment(q, K, V, kv_indices, kv_base, ext_loc, q_start, P, hk, stride_kt, stride_kh, stride_vt,
                          stride_vh, pos, L, t_lo, seg_hi, WIN, lb_load, qk_scale, BLOCK_M, D, N_T, DECODE_KV)
    offs_d = tl.arange(0, D)
    ok = row_ok & (pos >= seg_lo) & ((WIN < 0) | (seg_lo + SEG - 1 >= pos - WIN))  # segment meets the row's window
    t = (q_start + qi).to(tl.int64)
    tl.store(Op + t[:, None] * stride_pt + head[:, None] * stride_ph + j * stride_ps + offs_d[None, :], o,
             mask=ok[:, None])
    tl.store(LSEp + t * stride_lt + head * stride_lh + j, lse, mask=ok)


@triton.jit
def _ld_part(base_o, base_l, j, nseg, stride_ps):
    ok = j < nseg
    o = tl.load(base_o + j * stride_ps, mask=ok, other=0.0)
    lse = tl.load(base_l + j, mask=ok, other=float("-inf"))
    return o, lse, ok


@triton.jit
def _merge_guard(o_acc, e_sum, e_max, o, lse, ok):
    o2, s2, m2 = _merge(o_acc, e_sum, e_max, o, lse)
    return tl.where(ok, o2, o_acc), tl.where(ok, s2, e_sum), tl.where(ok, m2, e_max)


@triton.jit
def _merge_kernel(Op, LSEp, O, qo_indptr, kv_indptr, stride_pt, stride_ph, stride_ps, stride_lt, stride_lh,
                  stride_ot, stride_oh, WIN, HB: tl.constexpr, D: tl.constexpr, SEG: tl.constexpr,
                  DECODE_KV: tl.constexpr):
    """Left-to-right merge of a row's segment partials (8 loaded per step); grid (batch, row in request, head block)."""
    b = tl.program_id(0)
    i = tl.program_id(1)
    hb = tl.program_id(2)
    q_start, q_len, kv_base, P, L = _seq_bounds(qo_indptr, kv_indptr, b, DECODE_KV)
    if i >= q_len:
        return
    pos = L - q_len + i
    t = (q_start + i).to(tl.int64)
    nseg = pos // SEG + 1
    h = hb * HB + tl.arange(0, HB)
    offs_d = tl.arange(0, D)
    base_o = Op + t * stride_pt + h[:, None] * stride_ph + offs_d[None, :]
    base_l = LSEp + t * stride_lt + h * stride_lh
    a = tl.zeros([HB, D], dtype=tl.float32)
    s = tl.zeros([HB], dtype=tl.float32)
    m = tl.full([HB], float("-inf"), tl.float32)
    j_start = tl.where(WIN >= 0, tl.maximum(pos - WIN, 0) // SEG, 0)  # first segment meeting the row's window
    for j0 in range(j_start, nseg, 8):
        o0, l0, k0 = _ld_part(base_o, base_l, j0, nseg, stride_ps)
        o1, l1, k1 = _ld_part(base_o, base_l, j0 + 1, nseg, stride_ps)
        o2, l2, k2 = _ld_part(base_o, base_l, j0 + 2, nseg, stride_ps)
        o3, l3, k3 = _ld_part(base_o, base_l, j0 + 3, nseg, stride_ps)
        o4, l4, k4 = _ld_part(base_o, base_l, j0 + 4, nseg, stride_ps)
        o5, l5, k5 = _ld_part(base_o, base_l, j0 + 5, nseg, stride_ps)
        o6, l6, k6 = _ld_part(base_o, base_l, j0 + 6, nseg, stride_ps)
        o7, l7, k7 = _ld_part(base_o, base_l, j0 + 7, nseg, stride_ps)
        a, s, m = _merge_guard(a, s, m, o0, l0, k0)
        a, s, m = _merge_guard(a, s, m, o1, l1, k1)
        a, s, m = _merge_guard(a, s, m, o2, l2, k2)
        a, s, m = _merge_guard(a, s, m, o3, l3, k3)
        a, s, m = _merge_guard(a, s, m, o4, l4, k4)
        a, s, m = _merge_guard(a, s, m, o5, l5, k5)
        a, s, m = _merge_guard(a, s, m, o6, l6, k6)
        a, s, m = _merge_guard(a, s, m, o7, l7, k7)
    out = _div(a, s[:, None])
    tl.store(O + t * stride_ot + h[:, None] * stride_oh + offs_d[None, :], out.to(O.dtype.element_ty))


@triton.jit
def _fused_kernel(Q, K, V, O, qo_indptr, kv_indptr, kv_indices, ext_loc, qk_scale,
                  stride_qt, stride_qh, stride_kt, stride_kh, stride_vt, stride_vh, stride_ot, stride_oh,
                  WIN, G: tl.constexpr, ROW_G: tl.constexpr, BLOCK_M: tl.constexpr, D: tl.constexpr,
                  N_T: tl.constexpr, SEG: tl.constexpr, DECODE_KV: tl.constexpr, XA: tl.constexpr = 0,
                  CK: tl.constexpr = 64):
    b = tl.program_id(0)
    pid_h = tl.program_id(1)
    qt = tl.program_id(2)
    q_start, q_len, kv_base, P, L = _seq_bounds(qo_indptr, kv_indptr, b, DECODE_KV)
    ROWS_POS: tl.constexpr = BLOCK_M // ROW_G
    if qt * ROWS_POS >= q_len:
        return
    max_pos = tl.minimum(L - q_len + qt * ROWS_POS + ROWS_POS - 1, L - 1)
    q, qi, head, hk, row_ok, pos = _load_rows(Q, q_start, qt, pid_h, q_len, L, stride_qt, stride_qh,
                                              G, ROW_G, BLOCK_M, D)
    o_acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.full([BLOCK_M], float("-inf"), tl.float32)
    nseg = max_pos // SEG + 1
    lb_min = L - q_len + qt * ROWS_POS - WIN
    j_first = tl.where(WIN >= 0, tl.maximum(lb_min, 0) // SEG, 0)
    for j in range(j_first, nseg):
        seg_lo = j * SEG
        seg_hi = tl.minimum(seg_lo + SEG, max_pos + 1)
        t_lo = tl.where(WIN >= 0, _tile_start(seg_lo, lb_min, N_T), seg_lo)
        if XA == 1:
            o, lse = _segment_xa(Q, q_start + qi, head, row_ok, stride_qt, stride_qh, K, V, kv_indices, kv_base, ext_loc,
                                 q_start, P, hk, stride_kt, stride_kh, stride_vt, stride_vh, pos, L, t_lo, seg_hi, WIN,
                                 tl.where(WIN >= 0, lb_min, 0), qk_scale, BLOCK_M, D, N_T, DECODE_KV)
        elif XA == 2:
            o, lse = _segment_xa2(Q, q_start + qi, head, row_ok, stride_qt, stride_qh, K, V, kv_indices, kv_base, ext_loc,
                                  q_start, P, hk, stride_kt, stride_kh, stride_vt, stride_vh, pos, L, t_lo, seg_hi, WIN,
                                  tl.where(WIN >= 0, lb_min, 0), qk_scale, BLOCK_M, D, N_T, DECODE_KV, CK)
        else:
            o, lse = _segment(q, K, V, kv_indices, kv_base, ext_loc, q_start, P, hk, stride_kt, stride_kh, stride_vt,
                              stride_vh, pos, L, t_lo, seg_hi, WIN, tl.where(WIN >= 0, lb_min, 0), qk_scale, BLOCK_M, D,
                              N_T, DECODE_KV)
        has = (pos >= seg_lo) & ((WIN < 0) | (seg_lo + SEG - 1 >= pos - WIN))
        o2, s2, m2 = _merge(o_acc, e_sum, e_max, o, lse)
        o_acc = tl.where(has[:, None], o2, o_acc)
        e_sum = tl.where(has, s2, e_sum)
        e_max = tl.where(has, m2, e_max)
    out = _div(o_acc, e_sum[:, None])
    offs_d = tl.arange(0, D)
    t = (q_start + qi).to(tl.int64)
    tl.store(O + t[:, None] * stride_ot + head[:, None] * stride_oh + offs_d[None, :], out.to(O.dtype.element_ty),
             mask=row_ok[:, None])


# ---- launch configs (do not change bits; only SEG and N_T are part of the numerics plan) ----
SPLIT_CFG = dict(BLOCK_M=16, grouped=True, num_warps=4, num_stages=3)
FUSED_CFG = dict(BLOCK_M=128, grouped=False, num_warps=8, num_stages=2)
MERGE_HB = 8


def _merge_hb(HQ):
    """heads per merge program: the largest power of two (<= MERGE_HB) dividing HQ (tl.arange needs a power of two; e.g.
    Qwen3.8-27B at TP=4 has 6 query heads per rank). Each head's merge is independent, so this is launch layout only."""
    hb = MERGE_HB
    while HQ % hb:
        hb //= 2
    return hb


def _wide_split_stages():
    """Use three stages on Hopper and one elsewhere for wide split attention."""
    v = os.environ.get("SGLANG_DET_CANON_SPLIT_STAGES_WIDE", "1")
    if v == "auto":
        import torch

        return 3 if torch.cuda.get_device_capability()[0] == 9 else 1
    return int(v)


_CC = None


def _wide_split_launch(D, max_q_len):
    """Select the launch geometry while preserving each dot product’s K order."""
    global _CC
    if os.environ.get("SGLANG_DET_XA_DOT", "0") == "1" and max_q_len <= 16:
        # XA (FMA dots): 8 warps x 1 stage on every GPU. The split kernel has no layout-dependent reduction (row max is
        # exact, the row sum is a dot), so warps are execution only: bit-equal to 4/16 warps
        # and 1-3 stages; 2.2-6x faster than the per-GPU launches below under XA.
        return 8, 1
    if os.environ.get("SGLANG_DET_CANON_SPLIT_LAUNCH", "") == "v16" and max_q_len <= 16:
        if _CC is None:
            import torch

            _CC = torch.cuda.get_device_capability()[0]
        if _CC == 12:
            return (16, 1) if (D == 256 and max_q_len == 1) else (4, 2)
    return 4, _wide_split_stages()



# XA_DOT segment variant (execution only; bit-identical): 0 = _segment, 1 = _segment_xa
# (16x16 chunks), 2 = _segment_xa2 (score dot over D in _XA_CK-wide chunks). Default 0 until measured faster.
_XA_DOT = os.environ.get("SGLANG_DET_XA_DOT", "0") == "1"
_XA_SEG = int(os.environ.get("SGLANG_DET_XA_SEG", "0")) if _XA_DOT else 0
_XA_CK = int(os.environ.get("SGLANG_DET_XA_CK", "64"))


def _xa_seg(d):
    return _XA_SEG if (n_t_for(d) == 64 and d % _XA_CK == 0 and d % 16 == 0) else 0


def _fit_smem(launch, cfg, row_g):
    """Run launch(cfg); if the tile does not fit the GPU's shared memory (e.g. XA_DOT's FMA dots on 99 KB Ampere /
    sm_120 parts), retry with fewer pipeline stages, then with half the query rows per program (>= 16). Rows never
    interact and every dot keeps its K chain and key tiling (N_T), so both are execution only."""
    while True:
        try:
            return launch(cfg)
        except triton.runtime.errors.OutOfResources:
            if cfg["num_stages"] > 1:
                cfg = dict(cfg, num_stages=cfg["num_stages"] - 1)
            elif cfg["BLOCK_M"] > 16 and cfg["BLOCK_M"] // 2 >= row_g:
                cfg = dict(cfg, BLOCK_M=cfg["BLOCK_M"] // 2)
            else:
                raise

def canon_split(q, k_buf, v_buf, o, qo_indptr, kv_indptr, kv_indices, ext_loc, sm_scale, bs, max_q_len, maxseg,
                Op, LSEp, decode_kv, seg=SEG, cfg=None, window=-1):
    """q/o: [rows, HQ, D]; Op: [>=rows, HQ, >=maxseg, D] fp32; LSEp: [>=rows, HQ, >=maxseg] fp32."""
    cfg = cfg or SPLIT_CFG
    if _XV and seg == 512 and n_t_for(256) == 64 and cfg.get("grouped", False):
        from sglang.srt.batch_invariant_ops import xv_attn_hip as _xh

        G = q.shape[1] // k_buf.shape[1]
        ext = ext_loc if ext_loc is not None else kv_indices
        # AMD gfx942: HIP port of the CUDA split kernel with xv_math exp2 / div / log2 (same bits as _split_kernel under XV)
        RGc = triton.next_power_of_2(G)   # ROW_G of the grouped plan (G 6 -> 8 rows per position, 2 padding)
        if G in (1, 2, 4, 6, 8, 16) and _xh.split(q, k_buf, v_buf, Op, LSEp, qo_indptr, kv_indptr, kv_indices, ext,
                                                     float(sm_scale * LOG2E), int(bs), int(triton.cdiv(max_q_len, 16 // RGc)),
                                                int(maxseg), int(window), bool(decode_kv)):
            _, HQ, D = q.shape
            HB = _merge_hb(HQ)
            _merge_kernel[(bs, max_q_len, HQ // HB)](
                Op, LSEp, o, qo_indptr, kv_indptr, Op.stride(0), Op.stride(1), Op.stride(2), LSEp.stride(0),
                LSEp.stride(1), o.stride(0), o.stride(1), int(window), HB=HB, D=D, SEG=seg, DECODE_KV=decode_kv,
                num_warps=4, enable_fp_fusion=False)
            return o
    if q.shape[-1] >= 256:
        # 1 stage fits sm_120's ~100 KB shared memory. SGLANG_DET_CANON_SPLIT_STAGES_WIDE overrides it on GPUs with more
        # (H100: 228 KB); pipelining depth only changes when tiles are loaded, never the arithmetic (execution only).
        w, st = _wide_split_launch(q.shape[-1], max_q_len)
        cfg = dict(cfg, BLOCK_M=16, num_warps=w, num_stages=st)
    _, HQ, D = q.shape
    HK = k_buf.shape[1]
    G = HQ // HK
    ROW_G = triton.next_power_of_2(G) if cfg["grouped"] else 1
    nh = HK if cfg["grouped"] else HQ
    if ext_loc is None:
        ext_loc = kv_indices

    def launch(c):
        BM = c["BLOCK_M"]
        assert BM % ROW_G == 0
        n_qt = triton.cdiv(max_q_len, BM // ROW_G)
        _split_kernel[(bs, nh * n_qt, maxseg)](
            q, k_buf, v_buf, Op, LSEp, qo_indptr, kv_indptr, kv_indices, ext_loc, sm_scale * LOG2E, n_qt,
            q.stride(0), q.stride(1), k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
            Op.stride(0), Op.stride(1), Op.stride(2), LSEp.stride(0), LSEp.stride(1), int(window),
            G=G, ROW_G=ROW_G, BLOCK_M=BM, D=D, N_T=n_t_for(D), SEG=seg, DECODE_KV=decode_kv,
            XA=_xa_seg(D), CK=_XA_CK, num_warps=c["num_warps"], num_stages=c["num_stages"], enable_fp_fusion=False)

    _fit_smem(launch, cfg, ROW_G)
    HB = _merge_hb(HQ)
    _merge_kernel[(bs, max_q_len, HQ // HB)](
        Op, LSEp, o, qo_indptr, kv_indptr, Op.stride(0), Op.stride(1), Op.stride(2), LSEp.stride(0),
        LSEp.stride(1), o.stride(0), o.stride(1), int(window), HB=HB, D=D, SEG=seg, DECODE_KV=decode_kv,
        num_warps=4, enable_fp_fusion=False)
    return o


def canon_fused(q, k_buf, v_buf, o, qo_indptr, kv_indptr, kv_indices, ext_loc, sm_scale, bs, max_q_len,
                decode_kv, seg=SEG, cfg=None, window=-1):
    if _XV and not decode_kv and int(window) < 0 and seg == SEG and q.shape[-1] in (128, 256) and cfg is None:
        # XV on NVIDIA (SGLANG_DET_XV_CUDA_ATTN=1): the CUDA replica of this kernel with xv_math exp2 / log2 / div
        # (xv_attn_hip.prefill; same chains, same bits). AMD and unmatched layouts fall through to Triton.
        from sglang.srt.batch_invariant_ops import xv_attn_hip as _xh

        if _xh.prefill(q, k_buf, v_buf, o, qo_indptr, kv_indptr, kv_indices, kv_indices if ext_loc is None else ext_loc,
                       float(sm_scale * LOG2E), int(bs), int(max_q_len)):
            return o
    cfg = cfg or FUSED_CFG
    if q.shape[-1] == 256:
        # XA_DOT (fp32 FMA dots): 16 rows per program; 32 spill heavily where shared memory allows them (H100: 192 ms ->
        # 12 ms for 8 x 1024 tokens; A6000 / RTX PRO 6000 already fell back to 16 for lack of shared memory). Rows are
        # independent: execution only (bit-identical).
        cfg = dict(cfg, BLOCK_M=16 if _XA_DOT else 32, num_warps=4, num_stages=1)
    elif q.shape[-1] > 256:
        cfg = dict(cfg, BLOCK_M=16, grouped=False, num_warps=4, num_stages=1)
    _, HQ, D = q.shape
    HK = k_buf.shape[1]
    G = HQ // HK
    ROW_G = triton.next_power_of_2(G) if cfg["grouped"] else 1
    nh = HK if cfg["grouped"] else HQ
    if ext_loc is None:
        ext_loc = kv_indices

    def launch(c):
        BM = c["BLOCK_M"]
        assert BM % ROW_G == 0
        n_qt = triton.cdiv(max_q_len, BM // ROW_G)
        _fused_kernel[(bs, nh, n_qt)](
            q, k_buf, v_buf, o, qo_indptr, kv_indptr, kv_indices, ext_loc, sm_scale * LOG2E,
            q.stride(0), q.stride(1), k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
            o.stride(0), o.stride(1), int(window),
            G=G, ROW_G=ROW_G, BLOCK_M=BM, D=D, N_T=n_t_for(D), SEG=seg, DECODE_KV=decode_kv,
            XA=_xa_seg(D), CK=_XA_CK, num_warps=c["num_warps"], num_stages=c["num_stages"], enable_fp_fusion=False)

    _fit_smem(launch, cfg, ROW_G)
    return o
