"""GDN incremental decode: compute only the new row of the solved (I + A)^-1 per step.

Bit-exactness argument: row r of every intermediate depends only on rows <= r
(checked bitwise for the stock 64-row pipeline). For the new row r = 16*s + ii this kernel mirrors
chunk_gated_delta_rule_fwd_kkt_solve_kernel exactly for row-block s:
  * the A tiles of row-block s (diagonal A_ss and A_sj, j < s) come from the same tl.dot calls over K in BK steps;
  * gating, strict-lower mask and beta scaling are the same elementwise ops;
  * the forward substitution of the diagonal block s is the same loop body run on the same register tile (rows 2..ii;
    rows above ii never influence row ii), so the cross-thread reduction order is the same;
  * the block merge uses the same tl.dot chain with the same merge precision; the right-hand operands of completed
    row-blocks (Ai_jk, k <= j < s) are read from an fp32 cache written when those rows were new.
The cache holds fp32 (I + A)^-1 rows exactly as the stock kernel holds them in registers (diagonal blocks after the
identity add). Output: the bf16 row r of (I + A)^-1 (what the stock kernel stores) and the fp32 cache row.
"""
import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.xa_launch import xa_cfg, xa_h_kernel, xa_o_kernel, xa_o_launch
from sglang.kernels.ops.attention.fla.op import exp, safe_exp
from sglang.kernels.ops.attention.fla.chunk_fwd import _MERGE_DOT_PRECISION

_XV = os.environ.get("SGLANG_DET_XV", "0") == "1"  # cross-vendor variant: xv_math exp / sums, as the prefill kernels
if _XV:
    from sglang.srt.batch_invariant_ops.xv_math import xv_exp as exp  # noqa: F811
    from sglang.srt.batch_invariant_ops.xv_math import xv_safe_exp as safe_exp  # noqa: F811
    from sglang.srt.batch_invariant_ops.xv_math import xv_sum


@triton.jit
def _gexp_hw(x):
    return tl.exp(x)


@triton.jit
def _gexp_xv(x):
    return exp(x)


@triton.jit
def _rsum_hw(x):
    return tl.sum(x, 0)


@triton.jit
def _rsum_xv(x):
    return xv_sum(x, 0)


_gexp = _gexp_xv if _XV else _gexp_hw
_rsum = _rsum_xv if _XV else _rsum_hw
_XVFP = {"enable_fp_fusion": False} if _XV else {}

BC = 16
BT = 64


@triton.jit
def gdn_incr_kkt_row_kernel(
    k, g, beta, A_out, cache, lo_ptr, hi_ptr, slot_ptr,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
    s_cache_slot, s_cache_h,
):
    """grid (bs, H). For each window i (64 rows: k [.., Hg, K] l2-normed, g = chunk cumsum, beta), compute rows
    lo[i]..hi[i] (inclusive; empty when hi < lo) of (I+A)^-1: bf16 into A_out [bs*64, H, 64] and fp32 into
    cache[slot[i]], block by block in order.
    Rows after the current one may be zero padding (decode) or real tokens (prime / verify); they never affect it."""
    i = tl.program_id(0)
    i_h = tl.program_id(1)
    r_lo = tl.load(lo_ptr + i).to(tl.int32)
    r_hi = tl.load(hi_ptr + i).to(tl.int32)
    slot = tl.load(slot_ptr + i).to(tl.int64)
    bos = i * 64
    kb = k + (bos * Hg + i_h // (H // Hg)) * K
    o_i = tl.arange(0, 16)
    m_d = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    cb = cache + slot * s_cache_slot + i_h * s_cache_h
    o2 = o_i[:, None] * 64 + o_i[None, :]
    # one pass per touched 16-row block: the substitution runs up to the last requested row of the block (rows
    # never change after their own iteration) and the block merge yields all requested rows of the block at once
    n_blk = tl.where(r_hi >= r_lo, r_hi // 16 - r_lo // 16 + 1, 0)
    for sb in range(0, n_blk):
        s = r_lo // 16 + sb
        ii_lo = tl.maximum(r_lo - s * 16, 0)
        ii = tl.minimum(r_hi - s * 16, 15)

        # beta / gate of row-block s and of the column blocks
        b_bs = tl.load(beta + (bos + s * 16 + o_i) * H + i_h).to(tl.float32)
        b_gs = tl.load(g + (bos + s * 16 + o_i) * H + i_h).to(tl.float32)

        # ---- diagonal tile A_ss: same K loop as the stock kernel
        b_Ass = tl.zeros([16, 16], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_ks = tl.make_block_ptr(kb, (64, K), (Hg * K, 1), (s * 16, i_k * BK), (16, BK), (1, 0))
            b_ks = tl.load(p_ks, boundary_check=(0, 1))
            b_Ass += tl.dot(b_ks, tl.trans(b_ks))
        b_Ass *= safe_exp(b_gs[:, None] - b_gs[None, :])
        b_Ass = tl.where(m_d, b_Ass, 0.0) * b_bs[:, None]

        # ---- forward substitution on the diagonal block (rows 2..ii), same body as the stock loop
        b_Ai = -b_Ass
        for it in range(2, ii + 1):
            # Selects row `it` exactly, also below 2^-103, as xv_attn_hip.hip does; _rsum would truncate it.
            b_a = tl.sum(tl.where((o_i == it)[:, None], -b_Ass, 0.0), 0)
            b_a = tl.where(o_i < it, b_a, 0.0)
            b_a = b_a + _rsum(b_a[:, None] * b_Ai)
            b_Ai = tl.where((o_i == it)[:, None], b_a, b_Ai)
        b_Ai += m_I

        # store the diagonal row (fp32 cache + bf16 output)
        rowsel = (o_i[:, None] >= ii_lo) & (o_i[:, None] <= ii)
        tl.store(cb + (s * 16 + o_i[:, None]) * 64 + s * 16 + o_i[None, :], b_Ai, mask=rowsel)
        p_out = A_out + ((bos + s * 16 + o_i[:, None]) * H + i_h) * 64 + s * 16 + o_i[None, :]
        tl.store(p_out, b_Ai.to(A_out.dtype.element_ty), mask=rowsel)

        if s >= 1:
            b_g0 = tl.load(g + (bos + o_i) * H + i_h).to(tl.float32)
            b_A0 = tl.zeros([16, 16], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                p_ks = tl.make_block_ptr(kb, (64, K), (Hg * K, 1), (s * 16, i_k * BK), (16, BK), (1, 0))
                p_k0 = tl.make_block_ptr(kb, (64, K), (Hg * K, 1), (0, i_k * BK), (16, BK), (1, 0))
                b_A0 += tl.dot(tl.load(p_ks, boundary_check=(0, 1)), tl.trans(tl.load(p_k0, boundary_check=(0, 1))))
            b_A0 *= safe_exp(b_gs[:, None] - b_g0[None, :])
            b_A0 = b_A0 * b_bs[:, None]
            Ai00 = tl.load(cb + o2)
            if s == 1:
                X = -tl.dot(tl.dot(b_Ai, b_A0, input_precision=_MERGE_DOT_PRECISION), Ai00, input_precision=_MERGE_DOT_PRECISION)
                tl.store(cb + (16 + o_i[:, None]) * 64 + o_i[None, :], X, mask=rowsel)
                tl.store(A_out + ((bos + 16 + o_i[:, None]) * H + i_h) * 64 + o_i[None, :], X.to(A_out.dtype.element_ty), mask=rowsel)
            else:
                b_g1 = tl.load(g + (bos + 16 + o_i) * H + i_h).to(tl.float32)
                b_A1 = tl.zeros([16, 16], dtype=tl.float32)
                for i_k in range(tl.cdiv(K, BK)):
                    p_ks = tl.make_block_ptr(kb, (64, K), (Hg * K, 1), (s * 16, i_k * BK), (16, BK), (1, 0))
                    p_k1 = tl.make_block_ptr(kb, (64, K), (Hg * K, 1), (16, i_k * BK), (16, BK), (1, 0))
                    b_A1 += tl.dot(tl.load(p_ks, boundary_check=(0, 1)), tl.trans(tl.load(p_k1, boundary_check=(0, 1))))
                b_A1 *= safe_exp(b_gs[:, None] - b_g1[None, :])
                b_A1 = b_A1 * b_bs[:, None]
                Ai10 = tl.load(cb + 16 * 64 + o2)
                Ai11 = tl.load(cb + 16 * 64 + 16 + o2)
                if s == 2:
                    X1 = -tl.dot(tl.dot(b_Ai, b_A1, input_precision=_MERGE_DOT_PRECISION), Ai11, input_precision=_MERGE_DOT_PRECISION)
                    X0 = -tl.dot(b_Ai, tl.dot(b_A0, Ai00, input_precision=_MERGE_DOT_PRECISION)
                                 + tl.dot(b_A1, Ai10, input_precision=_MERGE_DOT_PRECISION), input_precision=_MERGE_DOT_PRECISION)
                    tl.store(cb + (32 + o_i[:, None]) * 64 + 16 + o_i[None, :], X1, mask=rowsel)
                    tl.store(cb + (32 + o_i[:, None]) * 64 + o_i[None, :], X0, mask=rowsel)
                    tl.store(A_out + ((bos + 32 + o_i[:, None]) * H + i_h) * 64 + 16 + o_i[None, :], X1.to(A_out.dtype.element_ty), mask=rowsel)
                    tl.store(A_out + ((bos + 32 + o_i[:, None]) * H + i_h) * 64 + o_i[None, :], X0.to(A_out.dtype.element_ty), mask=rowsel)
                else:
                    b_g2 = tl.load(g + (bos + 32 + o_i) * H + i_h).to(tl.float32)
                    b_A2 = tl.zeros([16, 16], dtype=tl.float32)
                    for i_k in range(tl.cdiv(K, BK)):
                        p_ks = tl.make_block_ptr(kb, (64, K), (Hg * K, 1), (s * 16, i_k * BK), (16, BK), (1, 0))
                        p_k2 = tl.make_block_ptr(kb, (64, K), (Hg * K, 1), (32, i_k * BK), (16, BK), (1, 0))
                        b_A2 += tl.dot(tl.load(p_ks, boundary_check=(0, 1)), tl.trans(tl.load(p_k2, boundary_check=(0, 1))))
                    b_A2 *= safe_exp(b_gs[:, None] - b_g2[None, :])
                    b_A2 = b_A2 * b_bs[:, None]
                    Ai20 = tl.load(cb + 32 * 64 + o2)
                    Ai21 = tl.load(cb + 32 * 64 + 16 + o2)
                    Ai22 = tl.load(cb + 32 * 64 + 32 + o2)
                    X2 = -tl.dot(tl.dot(b_Ai, b_A2, input_precision=_MERGE_DOT_PRECISION), Ai22, input_precision=_MERGE_DOT_PRECISION)
                    X1 = -tl.dot(b_Ai, tl.dot(b_A1, Ai11, input_precision=_MERGE_DOT_PRECISION)
                                 + tl.dot(b_A2, Ai21, input_precision=_MERGE_DOT_PRECISION), input_precision=_MERGE_DOT_PRECISION)
                    X0 = -tl.dot(b_Ai, tl.dot(b_A0, Ai00, input_precision=_MERGE_DOT_PRECISION)
                                 + tl.dot(b_A1, Ai10, input_precision=_MERGE_DOT_PRECISION)
                                 + tl.dot(b_A2, Ai20, input_precision=_MERGE_DOT_PRECISION), input_precision=_MERGE_DOT_PRECISION)
                    tl.store(cb + (48 + o_i[:, None]) * 64 + 32 + o_i[None, :], X2, mask=rowsel)
                    tl.store(cb + (48 + o_i[:, None]) * 64 + 16 + o_i[None, :], X1, mask=rowsel)
                    tl.store(cb + (48 + o_i[:, None]) * 64 + o_i[None, :], X0, mask=rowsel)
                    pa = A_out + ((bos + 48 + o_i[:, None]) * H + i_h) * 64 + o_i[None, :]
                    tl.store(pa + 32, X2.to(A_out.dtype.element_ty), mask=rowsel)
                    tl.store(pa + 16, X1.to(A_out.dtype.element_ty), mask=rowsel)
                    tl.store(pa, X0.to(A_out.dtype.element_ty), mask=rowsel)
        tl.debug_barrier()


def kkt_rows(k, g, beta, A_out, cache, lo, hi, slot, BK=64, num_warps=4, single_row=False):
    """k [1, bs*64, Hg, K] bf16 (l2-normed window), g [1, bs*64, H] fp32 (chunk cumsum), beta [1, bs*64, H],
    A_out [1, bs*64, H, 64] bf16, cache [slots, H, 64, 64] fp32, rows lo[i]..hi[i] of window i, slot [bs]."""
    _, T, Hg, K = k.shape
    H = beta.shape[-1]
    bs = T // 64
    if _XV and BK == 64 and num_warps == 4:
        from sglang.srt.batch_invariant_ops import xv_attn_hip as _xh

        # AMD gfx942: HIP port of the CUDA kkt_row changed to the XV semantics (no fp fusion, xv_sum), same bits
        if _xh.kkt_rows(k, g, beta, A_out, cache, lo, hi, slot):
            return
    gdn_incr_kkt_row_kernel[(bs, H)](k, g, beta, A_out, cache, lo, hi, slot, H=H, Hg=Hg, K=K, BK=BK,
                                     s_cache_slot=cache.stride(0), s_cache_h=cache.stride(1), num_warps=num_warps, **_XVFP)


def kkt_row(k, g, beta, A_out, cache, nb, slot, BK=64, num_warps=4):
    """Decode: the single new row nb[i] of each window."""
    kkt_rows(k, g, beta, A_out, cache, nb, nb, slot, BK=BK, num_warps=num_warps, single_row=True)


def direct_module(dev):
    """Direct XV decode on supported devices."""
    if _XV and os.environ.get("SGLANG_DET_XA_DOT", "0") == "1":
        from sglang.srt.batch_invariant_ops import xv_attn_hip as _xh

        return _xh.direct_module(dev)   # AMD gfx942: HIP ports of the DIRECT kernels (same bits as kkt_row + rowdec)
    return None


def decode_direct(xc, qrow, kbuf, vbuf, gc, beta, pool, idx, store_chunk, nb, scale, cache, slot, vn_cache, vn_valid, win):
    """One XA GDN decode step reading k (l2-normed) and v rows 0..nb of each window straight from the chunk buffers
    kbuf [R, CAP, Hg, K] / vbuf [R, CAP, H, V] at row win[i] * CAP (rows past nb taken as zero, as in the packed
    window), q from the normalized new rows qrow [n, Hg, K]: kkt_row then rowdec, the same kernels and arithmetic as
    kkt_row + fused_decode on the packed windows. gc / beta stay packed [1, n*64, H].
    Returns o [n, H, V]."""
    n = nb.shape[0]
    H, V = vbuf.shape[2], vbuf.shape[3]
    A = torch.empty(1, n * BT, H, BT, device=kbuf.device, dtype=kbuf.dtype)  # kkt_row's bf16 row: written, not read
    xc.xa_kkt_rows_d(kbuf, gc, beta, A, cache, nb, nb, slot, win)
    o = torch.empty(n, H, V, device=vbuf.device, dtype=vbuf.dtype)
    xc.xa_gdn_rowdec_d(
        qrow, kbuf, vbuf, gc, beta, pool, idx, store_chunk, nb, o, float(scale), cache, slot, vn_cache, vn_valid, win)
    return o


@triton.jit
def gdn_incr_gather_kernel(A_out, cache, nb_ptr, slot_ptr, H: tl.constexpr, s_cache_slot, s_cache_h):
    """Rows < nb[i] of window i: bf16(cache) with the upper blocks zero (what the stock kernel leaves there)."""
    i = tl.program_id(0)
    i_h = tl.program_id(1)
    nb = tl.load(nb_ptr + i).to(tl.int32)
    slot = tl.load(slot_ptr + i).to(tl.int64)
    rr = tl.arange(0, 64)
    cc = tl.arange(0, 64)
    x = tl.load(cache + slot * s_cache_slot + i_h * s_cache_h + rr[:, None] * 64 + cc[None, :])
    keep = cc[None, :] < (rr[:, None] // 16 + 1) * 16
    x = tl.where(keep, x, 0.0)
    tl.store(A_out + ((i * 64 + rr[:, None]) * H + i_h) * 64 + cc[None, :], x.to(A_out.dtype.element_ty),
             mask=rr[:, None] < nb)


def gather_rows(A_out, cache, nb, slot):
    T, H = A_out.shape[1], A_out.shape[2]
    gdn_incr_gather_kernel[(T // 64, H)](A_out, cache, nb, slot, H=H, s_cache_slot=cache.stride(0),
                                         s_cache_h=cache.stride(1), num_warps=4)


def cg_chunk_fwd_incr(q, k, v, g, beta, scale, pool, idx, cu, ci, co, cache, slot, nb, store_chunk=None,
                      compact_out=False, vn_cache=None, vn_valid=None):
    """gdn_det_grid.cg_chunk_fwd for decode windows (one chunk per request, new row nb[i]) with the (I+A)^-1 step
    made incremental: rows < nb come from the fp32 cache, row nb from kkt_row; every other stage is the stock kernel
    with the stock arguments."""
    import os

    from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
    from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_kernel_o
    from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
    from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
    from sglang.kernels.ops.attention.fla.wy_fast import recompute_w_u_fwd

    fp = {"enable_fp_fusion": False} if (_XV or os.environ.get("SGLANG_DET_PORTABLE", "0") == "1") else {}
    q = l2norm_fwd(q)
    k = l2norm_fwd(k)
    gc = chunk_local_cumsum(g, chunk_size=BT, cu_seqlens=cu, chunk_indices=ci)
    B, T, Hg, K = k.shape
    H = beta.shape[-1]
    fused = os.environ.get("SGLANG_DET_GDN_FUSED", "0") == "1" and store_chunk is not None
    if fused and os.environ.get("SGLANG_DET_GDN_FUSED_ACACHE", "0") == "1":
        # the fused kernel reads (I+A)^-1 straight from the row cache (same masking as gather_rows); A only receives
        # kkt_row's bf16 row, which nothing reads
        assert cache.stride(3) == 1 and cache.stride(2) == BT
        A = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)
        kkt_row(k, gc, beta, A, cache, nb, slot)
        return fused_decode(q, k, v, gc, beta, A, scale, pool, idx, store_chunk, nb, cache=cache, slot=slot,
                            compact=compact_out, vn_cache=vn_cache, vn_valid=vn_valid)
    A = torch.zeros(B, T, H, BT, device=k.device, dtype=k.dtype)
    gather_rows(A, cache, nb, slot)
    kkt_row(k, gc, beta, A, cache, nb, slot)
    if fused:
        return fused_decode(q, k, v, gc, beta, A, scale, pool, idx, store_chunk, nb)
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g_cumsum=gc, cu_seqlens=cu, chunk_indices=ci)
    V = u.shape[-1]
    N = cu.shape[0] - 1
    NT = ci.shape[0]
    h = k.new_empty(B, NT, H, V, K)
    v_new = torch.empty_like(u)
    xa_h_kernel(k)[lambda m: (triton.cdiv(V, m["BV"]), N * H)](
        k=k, v=u, w=w, v_new=v_new, g=gc, gk=None, h=h, initial_state=pool, initial_state_indices=idx,
        stride_init_state=pool.stride(0), cu_seqlens=cu, chunk_offsets=co, track_state=None, track_chunk_idx=None,
        stride_track_state=0, cg_store_chunk=store_chunk, T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, USE_G=True,
        USE_GK=False, USE_INITIAL_STATE=True, INPLACE_UPDATE=False, SAVE_NEW_VALUE=True, IS_VARLEN=True,
        NT_BUCKET=(0 if NT <= 32 else (1 if NT <= 128 else 2)), USE_EXP2=False, TRACK_STATE=False,
        CG_STORE=store_chunk is not None,
        CG_SKIP_DEAD=os.environ.get("SGLANG_DET_GDN_SKIPDEAD", "0") == "1", **(xa_cfg("chunk_h", k.device) or {}), **fp)
    o = torch.zeros_like(v_new)
    xa_o_kernel(k)[lambda m: (triton.cdiv(V, m["BV"]), NT, B * H)](
        q, k, v_new, h, gc, o, cu, ci, scale, T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, USE_G=True, IS_VARLEN=True,
        **xa_o_launch(k), **fp)
    return o


@triton.jit(do_not_specialize=["scale"])
def gdn_incr_fused_decode_kernel(q, k, v, g, beta, A, pool, idx, st, nb, o, scale, s_pool, cache, slot, s_cs, s_ch,
                                 H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                                 BT: tl.constexpr, BV: tl.constexpr, SPLITK: tl.constexpr = False,
                                 ACACHE: tl.constexpr = False, OUT_COMPACT: tl.constexpr = False):
    """recompute_w_u + fwd_h (v_new, chunk-end state) + chunk_fwd_o for one decode window (one 64-row chunk per
    request), fused. Every arithmetic step is the stock kernel's step on the same tiles (64 rows, K blocks of 64 for w
    and the state, one K block of 128 for the output); only the V tile width differs (stock fwd_h uses 32 columns), and
    a tensor-core output element does not depend on how many columns share the instruction. Nothing goes through
    global memory between the stages; the bf16 casts that the stock pipeline applies when it stores w, u, v_new and h
    are applied in registers. Only output row nb is stored; the state is updated and stored only when the chunk
    completes (st == 1, the decode store convention), like fwd_h with CG_STORE."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = i_n * BT
    kq_off = (bos * Hg + i_h // (H // Hg)) * K
    # ---- recompute_w_u_fwd_kernel (BT=64, BK=BV=64)
    p_beta = tl.make_block_ptr(beta + bos * H + i_h, (BT,), (H,), (0,), (BT,), (0,))
    p_g = tl.make_block_ptr(g + (bos * H + i_h), (BT,), (H,), (0,), (BT,), (0,))
    b_beta = tl.load(p_beta, boundary_check=(0,))
    if ACACHE:
        i_slot = tl.load(slot + i_n).to(tl.int64)
        b_A = _a_from_cache(cache + i_slot * s_cs + i_h * s_ch, tl.load(nb + i_n).to(tl.int32), BT, BT,
                            k.dtype.element_ty)
    else:
        p_A = tl.make_block_ptr(A + (bos * H + i_h) * BT, (BT, BT), (H * BT, 1), (0, 0), (BT, BT), (1, 0))
        b_A = tl.load(p_A, boundary_check=(0, 1))
    b_gw = _gexp(tl.load(p_g, boundary_check=(0,)))
    p_v = tl.make_block_ptr(v + (bos * H + i_h) * V, (BT, V), (H * V, 1), (0, i_v * BV), (BT, BV), (1, 0))
    b_v = tl.load(p_v, boundary_check=(0, 1))
    b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
    b_u = tl.dot(b_A, b_vb, allow_tf32=False).to(b_v.dtype)
    p_k = tl.make_block_ptr(k + kq_off, (BT, K), (Hg * K, 1), (0, 0), (BT, 64), (1, 0))
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_kb = (b_k * b_beta[:, None] * b_gw[:, None]).to(b_k.dtype)
    b_w1 = tl.dot(b_A, b_kb).to(b_k.dtype)
    p_k = tl.make_block_ptr(k + kq_off, (BT, K), (Hg * K, 1), (0, 64), (BT, 64), (1, 0))
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_kb = (b_k * b_beta[:, None] * b_gw[:, None]).to(b_k.dtype)
    b_w2 = tl.dot(b_A, b_kb).to(b_k.dtype)
    # ---- chunk_gated_delta_rule_fwd_kernel_h_blockdim64: initial state, v_new
    index = tl.load(idx + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = pool + index * s_pool + i_h * V * K
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if valid_state:
        p_h0_1 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
        p_h0_2 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
        b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
    b_vn = tl.dot(b_w1, tl.trans(b_h1).to(b_w1.dtype))
    b_vn += tl.dot(b_w2, tl.trans(b_h2).to(b_w2.dtype))
    b_vn = b_u - b_vn
    # ---- chunk_fwd_kernel_o (BK=128, BV=64): h as fwd_h stores it (bf16 of the fp32 state)
    p_q = tl.make_block_ptr(q + kq_off, (BT, K), (Hg * K, 1), (0, 0), (BT, K), (1, 0))
    p_kt = tl.make_block_ptr(k + kq_off, (K, BT), (1, Hg * K), (0, 0), (K, BT), (0, 1))
    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_kt = tl.load(p_kt, boundary_check=(0, 1))
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_Aq = tl.zeros([BT, BT], dtype=tl.float32)
    if SPLITK:
        p_q1 = tl.make_block_ptr(q + kq_off, (BT, K), (Hg * K, 1), (0, 0), (BT, 64), (1, 0))
        p_q2 = tl.make_block_ptr(q + kq_off, (BT, K), (Hg * K, 1), (0, 64), (BT, 64), (1, 0))
        b_o += tl.dot(tl.load(p_q1, boundary_check=(0, 1)), tl.trans(b_h1.to(b_q.dtype)))
        b_o += tl.dot(tl.load(p_q2, boundary_check=(0, 1)), tl.trans(b_h2.to(b_q.dtype)))
    else:
        b_hf = tl.zeros([BV, K], dtype=tl.float32)
        if valid_state:
            p_hf = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 0), (BV, K), (1, 0))
            b_hf += tl.load(p_hf, boundary_check=(0, 1)).to(tl.float32)
        b_hb = b_hf.to(k.dtype.element_ty)
        b_o += tl.dot(b_q, tl.trans(b_hb))
    b_Aq += tl.dot(b_q, b_kt)
    b_g = tl.load(p_g, boundary_check=(0,))
    b_o = b_o * exp(b_g)[:, None]
    b_Aq = b_Aq * safe_exp(b_g[:, None] - b_g[None, :])
    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]
    b_Aq = tl.where(m_A, b_Aq, 0)
    b_vnb = b_vn.to(b_v.dtype)
    b_o = b_o * scale + tl.dot(b_Aq.to(b_vnb.dtype), b_vnb) * scale
    r = tl.load(nb + i_n).to(tl.int32)
    o_c = i_v * BV + tl.arange(0, BV)
    if OUT_COMPACT:  # o [n_windows, H, V]: row nb of window i_n goes straight to o[i_n] (no gather afterwards)
        p_o = o + (i_n * H + i_h) * V + o_i[:, None] * 0 + o_c[None, :]
    else:
        p_o = o + (bos * H + i_h) * V + o_i[:, None] * (H * V) + o_c[None, :]
    tl.store(p_o, b_o.to(o.dtype.element_ty), mask=(o_i[:, None] == r) & (o_c[None, :] < V))
    # ---- fwd_h state update after the chunk (only when it completes: st == 1 == NT)
    i_store = tl.load(st + i_n).to(tl.int32)
    if (i_store == 1) & valid_state:
        b_g_last = tl.load(g + bos * H + (BT - 1) * H + i_h)
        b_vs = b_vn * safe_exp(b_g_last - b_g)[:, None]
        b_g_last = exp(b_g_last)
        b_h1 = b_h1 * b_g_last
        b_h2 = b_h2 * b_g_last
        b_vc = b_vs.to(k.dtype.element_ty)
        p_kk = tl.make_block_ptr(k + kq_off, (K, BT), (1, Hg * K), (0, 0), (64, BT), (0, 1))
        b_kk = tl.load(p_kk, boundary_check=(0, 1))
        b_h1 += tl.trans(tl.dot(b_kk, b_vc))
        p_kk = tl.make_block_ptr(k + kq_off, (K, BT), (1, Hg * K), (64, 0), (64, BT), (0, 1))
        b_kk = tl.load(p_kk, boundary_check=(0, 1))
        b_h2 += tl.trans(tl.dot(b_kk, b_vc))
        p_s1 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        tl.store(p_s1, b_h1.to(p_s1.dtype.element_ty), boundary_check=(0, 1))
        p_s2 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
        tl.store(p_s2, b_h2.to(p_s2.dtype.element_ty), boundary_check=(0, 1))


# ---------------------------------------------------------------------------------------------------------------------
# XA mode (SGLANG_DET_XA_DOT=1): row-block decode kernel.
# The kernel above recomputes the whole 64-row window and stores one row; under XA_DOT its 64x64 fp32 FMA tiles spill
# (2 KB/thread on A6000, ~16 ms per layer at 16 requests). The kernel below computes the same row from 16-row blocks:
# w, u, v_new only for row blocks 0..r//16; q @ h and q @ k^T only for the block of r; the window-long dots (Aq @ v_new,
# k^T @ v_c) as chains of 16-row dots with the accumulator passed on, i.e. the same FMA sequence over j = 0..63; the
# skipped tail of Aq @ v_new is exact +0 terms, whose only effect (-0 -> +0) is reproduced by one `+ 0.0`. Each output
# element goes through the same FMA chain on the same operands, so results are bit-identical to the kernel above under
# XA_DOT (checked: 72 cases, outputs and chunk-end states). Not used without XA_DOT
# (tensor-core dots: K=16 chains need not match one K=64 dot).

@triton.jit
def _vn_block(A, cache, slot, s_cs, s_ch, bos, i_n, i_h, sb, r, kb1, kb2, vb, h1t, h2t,
              H: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, ACACHE: tl.constexpr, dt: tl.constexpr,
              vdt: tl.constexpr):
    """v_new rows sb*16 .. sb*16+15 (fp32), from the (I+A)^-1 rows of that block, as the stock kernel computes them."""
    rr = sb * BC + tl.arange(0, BC)
    cc = tl.arange(0, BT)
    if ACACHE:
        i_slot = tl.load(slot + i_n).to(tl.int64)
        x = tl.load(cache + i_slot * s_cs + i_h * s_ch + rr[:, None] * BT + cc[None, :], mask=rr[:, None] < BT, other=0.0)
        keep = (cc[None, :] < (rr[:, None] // 16 + 1) * 16) & (rr[:, None] <= r)
        b_A = tl.where(keep, x, 0.0).to(dt)
    else:
        b_A = tl.load(A + ((bos + rr[:, None]) * H + i_h) * BT + cc[None, :])
    b_u = tl.dot(b_A, vb, allow_tf32=False).to(vdt)
    b_w1 = tl.dot(b_A, kb1).to(dt)
    b_w2 = tl.dot(b_A, kb2).to(dt)
    b_vn = tl.dot(b_w1, h1t)
    b_vn += tl.dot(b_w2, h2t)
    return b_u - b_vn


@triton.jit(do_not_specialize=["scale"])
def gdn_incr_fused_decode_rows_kernel(q, k, v, g, beta, A, pool, idx, st, nb, o, scale, s_pool, cache, slot, s_cs, s_ch,
                                      vnc, vn_valid, s_vs, s_vh,
                                      H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                                      BT: tl.constexpr, BV: tl.constexpr, SPLITK: tl.constexpr = False,
                                      ACACHE: tl.constexpr = False, OUT_COMPACT: tl.constexpr = False,
                                      BC: tl.constexpr = 16, VNC: tl.constexpr = False):
    # VNC (v_new cache, SGLANG_DET_GDN_VNCACHE): v_new of a 16-row block depends only on that block's (I+A)^-1 rows,
    # the window's k / v / beta / g rows and the chunk-start state, all fixed once its rows exist, so a block computed at
    # an earlier decode step of the same chunk is stored (fp32, [slot, head, row, V]) and read back instead of being
    # recomputed. vn_valid[i_n] = rows of the window's cache that hold values of the current chunk (maintained by the
    # caller: r + 1 after each decode step, 0 after prefill / verify). Same values, same bits.
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = i_n * BT
    kq_off = (bos * Hg + i_h // (H // Hg)) * K
    dt: tl.constexpr = k.dtype.element_ty
    vdt: tl.constexpr = v.dtype.element_ty
    r = tl.load(nb + i_n).to(tl.int32)
    s = r // BC
    o_t = tl.arange(0, BT)
    o_c = tl.arange(0, BC)
    o_v = i_v * BV + tl.arange(0, BV)
    o_64 = tl.arange(0, 64)
    m_v = o_v < V
    # ---- full-window right-hand operands of recompute_w_u (64 rows), same elementwise ops as the stock kernel
    b_beta = tl.load(beta + (bos + o_t) * H + i_h)
    b_gw = _gexp(tl.load(g + (bos + o_t) * H + i_h))
    b_v = tl.load(v + ((bos + o_t[:, None]) * H + i_h) * V + o_v[None, :], mask=m_v[None, :], other=0.0)
    vb = (b_v * b_beta[:, None]).to(b_v.dtype)
    b_k = tl.load(k + kq_off + o_t[:, None] * (Hg * K) + o_64[None, :])
    kb1 = (b_k * b_beta[:, None] * b_gw[:, None]).to(b_k.dtype)
    b_k = tl.load(k + kq_off + o_t[:, None] * (Hg * K) + 64 + o_64[None, :])
    kb2 = (b_k * b_beta[:, None] * b_gw[:, None]).to(b_k.dtype)
    # ---- initial state (bf16 transposed copies: all that the dots read)
    index = tl.load(idx + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = pool + index * s_pool + i_h * V * K
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if valid_state:
        b_h1 += tl.load(h0 + o_v[:, None] * K + o_64[None, :], mask=m_v[:, None], other=0.0).to(tl.float32)
        b_h2 += tl.load(h0 + o_v[:, None] * K + 64 + o_64[None, :], mask=m_v[:, None], other=0.0).to(tl.float32)
    h1t = tl.trans(b_h1).to(dt)
    h2t = tl.trans(b_h2).to(dt)
    # ---- output row block s: q @ h
    rs = s * BC + o_c
    b_o = tl.zeros([BC, BV], dtype=tl.float32)
    if SPLITK:
        b_o += tl.dot(tl.load(q + kq_off + rs[:, None] * (Hg * K) + o_64[None, :]), tl.trans(b_h1.to(dt)))
        b_o += tl.dot(tl.load(q + kq_off + rs[:, None] * (Hg * K) + 64 + o_64[None, :]), tl.trans(b_h2.to(dt)))
    else:
        o_K = tl.arange(0, K)
        b_hf = tl.zeros([BV, K], dtype=tl.float32)
        if valid_state:
            b_hf += tl.load(h0 + o_v[:, None] * K + o_K[None, :], mask=m_v[:, None], other=0.0).to(tl.float32)
        b_o += tl.dot(tl.load(q + kq_off + rs[:, None] * (Hg * K) + o_K[None, :]), tl.trans(b_hf.to(dt)))
    o_K = tl.arange(0, K)
    b_qs = tl.load(q + kq_off + rs[:, None] * (Hg * K) + o_K[None, :])
    b_gs = tl.load(g + (bos + rs) * H + i_h)
    # ---- Aq @ v_new as a chain over the row blocks 0..s
    acc = tl.zeros([BC, BV], dtype=tl.float32)
    s_c = 0  # blocks 0 .. s_c - 1 come from the v_new cache, s_c .. s are computed (one code path per loop)
    if VNC:
        p_vn = vnc + tl.load(slot + i_n).to(tl.int64) * s_vs + i_h * s_vh
        s_c = tl.minimum(tl.load(vn_valid + i_n).to(tl.int32) // BC, s)
        for sb in range(0, s_c):
            rb = sb * BC + o_c
            b_vn = tl.load(p_vn + rb[:, None] * V + o_v[None, :], mask=m_v[None, :], other=0.0)
            b_kt = tl.load(k + kq_off + rb[None, :] * (Hg * K) + o_K[:, None])          # [K, 16]
            b_Aq = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aq += tl.dot(b_qs, b_kt)
            b_gb = tl.load(g + (bos + rb) * H + i_h)
            b_Aq = b_Aq * safe_exp(b_gs[:, None] - b_gb[None, :])
            b_Aq = tl.where(rs[:, None] >= rb[None, :], b_Aq, 0)
            acc = tl.dot(b_Aq.to(vdt), b_vn.to(vdt), acc)
    for sb in range(s_c, s + 1):
        rb = sb * BC + o_c
        b_vn = _vn_block(A, cache, slot, s_cs, s_ch, bos, i_n, i_h, sb, r, kb1, kb2, vb, h1t, h2t,
                         H, BT, BC, ACACHE, dt, vdt)
        if VNC:
            tl.store(p_vn + rb[:, None] * V + o_v[None, :], b_vn, mask=m_v[None, :])
        b_kt = tl.load(k + kq_off + rb[None, :] * (Hg * K) + o_K[:, None])          # [K, 16]
        b_Aq = tl.zeros([BC, BC], dtype=tl.float32)
        b_Aq += tl.dot(b_qs, b_kt)
        b_gb = tl.load(g + (bos + rb) * H + i_h)
        b_Aq = b_Aq * safe_exp(b_gs[:, None] - b_gb[None, :])
        b_Aq = tl.where(rs[:, None] >= rb[None, :], b_Aq, 0)
        acc = tl.dot(b_Aq.to(vdt), b_vn.to(vdt), acc)
    if s < BT // BC - 1:
        acc = acc + 0.0  # the skipped +0 terms of the 64-row chain
    b_o = b_o * exp(b_gs)[:, None]
    b_o = b_o * scale + acc * scale
    if OUT_COMPACT:
        p_o = o + (i_n * H + i_h) * V + o_c[:, None] * 0 + o_v[None, :]
    else:
        p_o = o + (bos * H + i_h) * V + rs[:, None] * (H * V) + o_v[None, :]
    tl.store(p_o, b_o.to(o.dtype.element_ty), mask=(rs[:, None] == r) & m_v[None, :])
    # ---- chunk-end state update (st == 1, r == 63): k^T @ v_c as a chain over the four row blocks
    i_store = tl.load(st + i_n).to(tl.int32)
    if (i_store == 1) & valid_state:
        b_g_last = tl.load(g + bos * H + (BT - 1) * H + i_h)
        t1 = tl.zeros([64, BV], dtype=tl.float32)
        t2 = tl.zeros([64, BV], dtype=tl.float32)
        for sb in range(0, BT // BC):
            rb = sb * BC + o_c
            b_vn = _vn_block(A, cache, slot, s_cs, s_ch, bos, i_n, i_h, sb, r, kb1, kb2, vb, h1t, h2t,
                             H, BT, BC, ACACHE, dt, vdt)
            b_gb = tl.load(g + (bos + rb) * H + i_h)
            b_vc = (b_vn * safe_exp(b_g_last - b_gb)[:, None]).to(dt)
            t1 = tl.dot(tl.load(k + kq_off + rb[None, :] * (Hg * K) + o_64[:, None]), b_vc, t1)
            t2 = tl.dot(tl.load(k + kq_off + rb[None, :] * (Hg * K) + 64 + o_64[:, None]), b_vc, t2)
        b_g_last = exp(b_g_last)
        b_h1 = b_h1 * b_g_last
        b_h2 = b_h2 * b_g_last
        b_h1 += tl.trans(t1)
        b_h2 += tl.trans(t2)
        tl.store(h0 + o_v[:, None] * K + o_64[None, :], b_h1.to(pool.dtype.element_ty), mask=m_v[:, None])
        tl.store(h0 + o_v[:, None] * K + 64 + o_64[None, :], b_h2.to(pool.dtype.element_ty), mask=m_v[:, None])


# ---------------------------------------------------------------- XA_DOT per-row decode (v_new cache)
@triton.jit
def _vn_row(cache, i_slot, s_cs, s_ch, i_h, j, k, v, g, beta, h0, valid_state, bos, kq_off, o_v, m_v, wscr,
            H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
            dt: tl.constexpr, vdt: tl.constexpr):
    """v_new[j, o_v] (fp32), as _vn_block's row j: u = A[j] @ vb, w = A[j] @ kb, v_new = u - w @ h^T."""
    o_K = tl.arange(0, K)
    a_base = cache + i_slot * s_cs + i_h * s_ch + j * BT
    blk_end = (j // 16 + 1) * 16
    u = tl.zeros([BV], dtype=tl.float32)
    w = tl.zeros([K], dtype=tl.float32)
    for c in range(0, BT):
        a_c = tl.load(a_base + c, mask=c < blk_end, other=0.0).to(dt).to(tl.float32)
        b_beta = tl.load(beta + (bos + c) * H + i_h)
        b_gw = _gexp(tl.load(g + (bos + c) * H + i_h))
        b_v = tl.load(v + ((bos + c) * H + i_h) * V + o_v, mask=m_v, other=0.0)
        vb = (b_v * b_beta).to(b_v.dtype).to(tl.float32)
        u = tl.fma(a_c, vb, u)
        b_k = tl.load(k + kq_off + c * (Hg * K) + o_K)
        kb = (b_k * b_beta * b_gw).to(b_k.dtype).to(tl.float32)
        w = tl.fma(a_c, kb, w)
    u = u.to(vdt).to(tl.float32)
    w = w.to(dt).to(tl.float32)
    tl.store(wscr + o_K, w)
    tl.debug_barrier()
    vn = tl.zeros([BV], dtype=tl.float32)
    for c in range(0, K):
        w_c = tl.load(wscr + c)
        hc = tl.zeros([BV], dtype=tl.float32)
        if valid_state:
            hc = tl.load(h0 + o_v * K + c, mask=m_v, other=0.0).to(tl.float32)
        vn = tl.fma(w_c, hc.to(dt).to(tl.float32), vn)
    tl.debug_barrier()
    return u - vn


@triton.jit(do_not_specialize=["scale"])
def gdn_incr_rowdec_kernel(q, k, v, g, beta, pool, idx, st, nb, o, scale, s_pool, cache, slot, s_cs, s_ch,
                       vnc, vn_valid, s_vs, s_vh, scr,
                       H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr,
                       BV: tl.constexpr, OUT_COMPACT: tl.constexpr = True):
    """Per-row XA_DOT decode (bit-identical to gdn_incr_fused_decode_rows_kernel
    at every row of a chunk, incl. chunk-end states and mid-chunk invalidation). Under XA_DOT a float tl.dot is per
    element the chain acc = fma(a[k], b[k], acc) over k, so every product is written as that
    loop over exactly the rows that matter: v_new[r] only (earlier rows of the chunk from the per-request fp32 v_new
    cache, missing ones recomputed the same way), and o / Aq for row r only."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = i_n * BT
    kq_off = (bos * Hg + i_h // (H // Hg)) * K
    dt: tl.constexpr = k.dtype.element_ty
    vdt: tl.constexpr = v.dtype.element_ty
    r = tl.load(nb + i_n).to(tl.int32)
    s = r // 16
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_K = tl.arange(0, K)
    o_T = tl.arange(0, BT)
    i_slot = tl.load(slot + i_n).to(tl.int64)
    index = tl.load(idx + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = pool + index * s_pool + i_h * V * K
    p_vn = vnc + i_slot * s_vs + i_h * s_vh
    sc = scr + (tl.program_id(1) * tl.num_programs(0) + i_v).to(tl.int64) * (K + BT)
    # ---- rows missing from the cache (rare: right after prefill / verify)
    j0 = tl.minimum(tl.load(vn_valid + i_n).to(tl.int32), r)
    for j in range(j0, r):
        vn_j = _vn_row(cache, i_slot, s_cs, s_ch, i_h, j, k, v, g, beta, h0, valid_state, bos, kq_off, o_v, m_v, sc,
                       H, Hg, K, V, BT, BV, dt, vdt)
        tl.store(p_vn + j * V + o_v, vn_j, mask=m_v)
    # ---- row r: u = A[r] @ vb, w = A[r] @ kb (chains over the 64 window rows)
    a_base = cache + i_slot * s_cs + i_h * s_ch + r * BT
    blk_end = (r // 16 + 1) * 16
    u = tl.zeros([BV], dtype=tl.float32)
    w = tl.zeros([K], dtype=tl.float32)
    for c in range(0, BT):
        a_c = tl.load(a_base + c, mask=c < blk_end, other=0.0).to(dt).to(tl.float32)
        b_beta = tl.load(beta + (bos + c) * H + i_h)
        b_gw = _gexp(tl.load(g + (bos + c) * H + i_h))
        b_v = tl.load(v + ((bos + c) * H + i_h) * V + o_v, mask=m_v, other=0.0)
        u = tl.fma(a_c, (b_v * b_beta).to(b_v.dtype).to(tl.float32), u)
        b_k = tl.load(k + kq_off + c * (Hg * K) + o_K)
        w = tl.fma(a_c, (b_k * b_beta * b_gw).to(b_k.dtype).to(tl.float32), w)
    u = u.to(vdt).to(tl.float32)
    tl.store(sc + o_K, w.to(dt).to(tl.float32))
    tl.debug_barrier()
    # ---- one loop over the 128 columns: v_new's w @ h^T, o's q @ h^T, Aq's q @ k^T
    q_base = q + kq_off + r * (Hg * K)
    vn = tl.zeros([BV], dtype=tl.float32)
    b_o = tl.zeros([BV], dtype=tl.float32)
    aq = tl.zeros([BT], dtype=tl.float32)
    for c in range(0, K):
        hc = tl.load(h0 + o_v * K + c, mask=m_v & valid_state, other=0.0).to(tl.float32).to(dt).to(tl.float32)
        w_c = tl.load(sc + c)
        q_c = tl.load(q_base + c).to(tl.float32)
        vn = tl.fma(w_c, hc, vn)
        b_o = tl.fma(q_c, hc, b_o)
        aq = tl.fma(q_c, tl.load(k + kq_off + o_T * (Hg * K) + c).to(tl.float32), aq)
    vn_r = u - vn
    tl.store(p_vn + r * V + o_v, vn_r, mask=m_v)
    b_gs = tl.load(g + (bos + r) * H + i_h)
    b_gb = tl.load(g + (bos + o_T) * H + i_h)
    aq = aq * safe_exp(b_gs - b_gb)
    aq = tl.where(o_T <= r, aq, 0).to(vdt).to(tl.float32)
    tl.debug_barrier()
    tl.store(sc + K + o_T, aq)
    tl.debug_barrier()
    # ---- acc = Aq[r] @ v_new over rows 0 .. 16 (s + 1) - 1 (row r from registers, rows > r are +0)
    vn_rb = vn_r.to(vdt).to(tl.float32)
    acc = tl.zeros([BV], dtype=tl.float32)
    for j in range(0, (s + 1) * 16):
        aq_j = tl.load(sc + K + j)
        vn_j = tl.load(p_vn + j * V + o_v, mask=m_v & (j < r), other=0.0).to(vdt).to(tl.float32)
        vn_j = tl.where(j == r, vn_rb, vn_j)
        acc = tl.fma(aq_j, vn_j, acc)
    if s < BT // 16 - 1:
        acc = acc + 0.0
    b_o = b_o * exp(b_gs)
    b_o = b_o * scale + acc * scale
    if OUT_COMPACT:
        p_o = o + (i_n * H + i_h) * V + o_v
    else:
        p_o = o + ((bos + r) * H + i_h) * V + o_v
    tl.store(p_o, b_o.to(o.dtype.element_ty), mask=m_v)
    # ---- chunk-end state update (st == 1, r == 63)
    i_store = tl.load(st + i_n).to(tl.int32)
    if (i_store == 1) & valid_state:
        tl.debug_barrier()
        b_g_last = tl.load(g + bos * H + (BT - 1) * H + i_h)
        o_64 = tl.arange(0, 64)
        t1 = tl.zeros([64, BV], dtype=tl.float32)
        t2 = tl.zeros([64, BV], dtype=tl.float32)
        for j in range(0, BT):
            b_gj = tl.load(g + (bos + j) * H + i_h)
            vn_j = tl.load(p_vn + j * V + o_v, mask=m_v, other=0.0)
            vc = (vn_j * safe_exp(b_g_last - b_gj)).to(dt).to(tl.float32)
            t1 = tl.fma(tl.load(k + kq_off + j * (Hg * K) + o_64).to(tl.float32)[:, None], vc[None, :], t1)
            t2 = tl.fma(tl.load(k + kq_off + j * (Hg * K) + 64 + o_64).to(tl.float32)[:, None], vc[None, :], t2)
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
        b_h1 += tl.load(h0 + o_v[:, None] * K + o_64[None, :], mask=m_v[:, None], other=0.0).to(tl.float32)
        b_h2 += tl.load(h0 + o_v[:, None] * K + 64 + o_64[None, :], mask=m_v[:, None], other=0.0).to(tl.float32)
        b_g_last = exp(b_g_last)
        b_h1 = b_h1 * b_g_last
        b_h2 = b_h2 * b_g_last
        b_h1 += tl.trans(t1)
        b_h2 += tl.trans(t2)
        tl.store(h0 + o_v[:, None] * K + o_64[None, :], b_h1.to(pool.dtype.element_ty), mask=m_v[:, None])
        tl.store(h0 + o_v[:, None] * K + 64 + o_64[None, :], b_h2.to(pool.dtype.element_ty), mask=m_v[:, None])


def fused_decode(q, k, v, gc, beta, A, scale, pool, idx, store_chunk, nb, cache=None, slot=None, compact=False,
                 vn_cache=None, vn_valid=None):
    """Fused w/u + v_new + output (+ chunk-end state) for decode windows; returns o [1, T, HV, V] in which only row
    nb of each window is written (the caller reads exactly those rows), or with compact=True o [n_windows, HV, V]
    holding exactly those rows (same values, stored at their final place)."""
    import os

    if os.environ.get("SGLANG_DET_XV_DUMP_CALL", ""):  # cross-vendor debugging aid (xv_dump.call_snapshot)
        from sglang.srt.batch_invariant_ops import xv_dump as _xd

        _xd.call_snapshot("fused_decode", dict(q=q, k=k, v=v, gc=gc, beta=beta, A=A, scale=scale, pool=pool, idx=idx,
                                               store_chunk=store_chunk, nb=nb, cache=cache, slot=slot, compact=compact,
                                               vn_cache=vn_cache, vn_valid=vn_valid))
    B, T, Hg, K = k.shape
    H, V = v.shape[-2], v.shape[-1]
    assert K == 128 and B == 1 and T % BT == 0, (K, B, T)
    fp = {"enable_fp_fusion": False} if (_XV or os.environ.get("SGLANG_DET_PORTABLE", "0") == "1") else {}
    o = torch.empty(T // BT, H, V, device=v.device, dtype=v.dtype) if compact else torch.empty_like(v)
    BV = 64
    rows = os.environ.get("SGLANG_DET_XA_DOT", "0") == "1"
    if rows and vn_cache is not None and cache is not None and os.environ.get("SGLANG_DET_GDN_ROWDEC", "1") == "1":
        if _XV:
            from sglang.srt.batch_invariant_ops import xv_attn_hip as _xh

            # AMD gfx942: HIP port of the CUDA rowdec with xv_math exp, same bits as the Triton XV kernel below
            if _xh.gdn_rowdec(q, k, v, gc, beta, pool, idx, store_chunk, nb, o, scale, cache, slot, vn_cache, vn_valid, compact):
                return o
        RBV = int(os.environ.get("SGLANG_DET_GDN_ROWDEC_BV", "128"))
        grid = (triton.cdiv(V, RBV), (T // BT) * H)
        scr = torch.empty(grid[0] * grid[1] * (K + BT), device=v.device, dtype=torch.float32)
        gdn_incr_rowdec_kernel[grid](
            q, k, v, gc, beta, pool, idx, store_chunk, nb, o, scale, pool.stride(0), cache, slot, cache.stride(0),
            cache.stride(1), vn_cache, vn_valid, vn_cache.stride(0), vn_cache.stride(1), scr, H=H, Hg=Hg, K=K, V=V, BT=BT,
            BV=RBV, OUT_COMPACT=compact, num_warps=int(os.environ.get("SGLANG_DET_GDN_ROWDEC_WARPS", "2")), num_stages=1, **fp)
        return o
    kern = gdn_incr_fused_decode_rows_kernel if rows else gdn_incr_fused_decode_kernel
    vnc = rows and vn_cache is not None and cache is not None
    extra = dict(vnc=vn_cache if vnc else pool, vn_valid=vn_valid if vnc else nb,
                 s_vs=vn_cache.stride(0) if vnc else 0, s_vh=vn_cache.stride(1) if vnc else 0, VNC=vnc) if rows else {}
    kern[(triton.cdiv(V, BV), (T // BT) * H)](
        q, k, v, gc, beta, A, pool, idx, store_chunk, nb, o, scale, pool.stride(0),
        cache if cache is not None else pool, slot if slot is not None else nb,
        cache.stride(0) if cache is not None else 0, cache.stride(1) if cache is not None else 0, **extra, H=H, Hg=Hg, K=K, V=V,
        BT=BT, BV=BV, SPLITK=os.environ.get("SGLANG_DET_GDN_FUSED_SPLITK", "0") == "1", ACACHE=cache is not None,
        OUT_COMPACT=compact, num_warps=4, num_stages=2, **fp)
    return o


@triton.jit
def _fused_chunk(q, k, v, g, beta, A, bos, i_h, i_v, b_h1, b_h2, b_hb, scale,
                 H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr,
                 BV: tl.constexpr, SPLITK: tl.constexpr = False, b_Ain=None, ACACHE: tl.constexpr = False):
    """One 64-row chunk starting at row bos, from the chunk-start state (fp32 halves b_h1/b_h2 and its bf16 copy b_hb
    [BV, K]): returns (o tile fp32, v_new fp32, gate cumsum). Same steps as gdn_incr_fused_decode_kernel."""
    kq_off = (bos * Hg + i_h // (H // Hg)) * K
    p_beta = tl.make_block_ptr(beta + bos * H + i_h, (BT,), (H,), (0,), (BT,), (0,))
    p_g = tl.make_block_ptr(g + (bos * H + i_h), (BT,), (H,), (0,), (BT,), (0,))
    b_beta = tl.load(p_beta, boundary_check=(0,))
    if ACACHE:
        b_A = b_Ain
    else:
        p_A = tl.make_block_ptr(A + (bos * H + i_h) * BT, (BT, BT), (H * BT, 1), (0, 0), (BT, BT), (1, 0))
        b_A = tl.load(p_A, boundary_check=(0, 1))
    b_gw = _gexp(tl.load(p_g, boundary_check=(0,)))
    p_v = tl.make_block_ptr(v + (bos * H + i_h) * V, (BT, V), (H * V, 1), (0, i_v * BV), (BT, BV), (1, 0))
    b_v = tl.load(p_v, boundary_check=(0, 1))
    b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
    b_u = tl.dot(b_A, b_vb, allow_tf32=False).to(b_v.dtype)
    p_k = tl.make_block_ptr(k + kq_off, (BT, K), (Hg * K, 1), (0, 0), (BT, 64), (1, 0))
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_kb = (b_k * b_beta[:, None] * b_gw[:, None]).to(b_k.dtype)
    b_w1 = tl.dot(b_A, b_kb).to(b_k.dtype)
    p_k = tl.make_block_ptr(k + kq_off, (BT, K), (Hg * K, 1), (0, 64), (BT, 64), (1, 0))
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_kb = (b_k * b_beta[:, None] * b_gw[:, None]).to(b_k.dtype)
    b_w2 = tl.dot(b_A, b_kb).to(b_k.dtype)
    b_vn = tl.dot(b_w1, tl.trans(b_h1).to(b_w1.dtype))
    b_vn += tl.dot(b_w2, tl.trans(b_h2).to(b_w2.dtype))
    b_vn = b_u - b_vn
    p_q = tl.make_block_ptr(q + kq_off, (BT, K), (Hg * K, 1), (0, 0), (BT, K), (1, 0))
    p_kt = tl.make_block_ptr(k + kq_off, (K, BT), (1, Hg * K), (0, 0), (K, BT), (0, 1))
    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_kt = tl.load(p_kt, boundary_check=(0, 1))
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_Aq = tl.zeros([BT, BT], dtype=tl.float32)
    if SPLITK:
        # q h^T as two chained K=64 halves on one accumulator (same k16 MMA sequence as the single K=128 dot)
        p_q1 = tl.make_block_ptr(q + kq_off, (BT, K), (Hg * K, 1), (0, 0), (BT, 64), (1, 0))
        p_q2 = tl.make_block_ptr(q + kq_off, (BT, K), (Hg * K, 1), (0, 64), (BT, 64), (1, 0))
        b_o += tl.dot(tl.load(p_q1, boundary_check=(0, 1)), tl.trans(b_h1.to(b_q.dtype)))
        b_o += tl.dot(tl.load(p_q2, boundary_check=(0, 1)), tl.trans(b_h2.to(b_q.dtype)))
    else:
        b_o += tl.dot(b_q, tl.trans(b_hb))
    b_Aq += tl.dot(b_q, b_kt)
    b_g = tl.load(p_g, boundary_check=(0,))
    b_o = b_o * exp(b_g)[:, None]
    b_Aq = b_Aq * safe_exp(b_g[:, None] - b_g[None, :])
    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]
    b_Aq = tl.where(m_A, b_Aq, 0)
    b_vnb = b_vn.to(b_v.dtype)
    b_o = b_o * scale + tl.dot(b_Aq.to(b_vnb.dtype), b_vnb) * scale
    return b_o, b_vn, b_g


@triton.jit
def _a_from_cache(cb, hi, NR: tl.constexpr, BT: tl.constexpr, dtype: tl.constexpr):
    """The bf16 (I+A)^-1 tile that gather_rows + kkt_row(s) leave in A for one 64-row window: rows <= hi of the fp32 row
    cache cb ([NR, 64] rows), blocks right of the diagonal block zero, rows > hi zero (+0, as the zero-filled A)."""
    rr = tl.arange(0, BT)
    cc = tl.arange(0, BT)
    x = tl.load(cb + rr[:, None] * BT + cc[None, :], mask=rr[:, None] < NR, other=0.0)
    keep = (cc[None, :] < (rr[:, None] // 16 + 1) * 16) & (rr[:, None] <= hi)
    return tl.where(keep, x, 0.0).to(dtype)


@triton.jit(do_not_specialize=["scale", "D"])
def gdn_incr_fused_verify_kernel(q, k, v, g, beta, A, pool, idx, tr, nb, o, track, scale, s_pool, s_track, D,
                                 cache, scratch, slot, s_cs, s_ch, s_ss, s_sh,
                                 H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                                 BT: tl.constexpr, BV: tl.constexpr, SPLITK: tl.constexpr = False,
                                 ACACHE: tl.constexpr = False):
    """Fused w/u + v_new + output for MTP verify windows (two 64-row chunks per request, draft rows nb..nb+D-1).
    Chunk 1 starts from the pool state. When the drafts reach the chunk end (tr == 1), the state after chunk 1 is
    computed as fwd_h does (not gated by the slot, like fwd_h), stored to the track buffer (TRACK_STATE), and chunk 2
    runs from it (its bf16 copy is the state fwd_h would store as h for chunk 2). Only draft rows of o are stored."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = i_n * 2 * BT
    index = tl.load(idx + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = pool + index * s_pool + i_h * V * K
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if SPLITK:
        if valid_state:
            p_h0_1 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
            b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
            p_h0_2 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
        b_hb = b_h1
    else:
        b_hf = tl.zeros([BV, K], dtype=tl.float32)
        if valid_state:
            p_h0_1 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
            b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
            p_h0_2 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
            p_hf = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 0), (BV, K), (1, 0))
            b_hf += tl.load(p_hf, boundary_check=(0, 1)).to(tl.float32)
        b_hb = b_hf.to(k.dtype.element_ty)
    r0 = tl.load(nb + i_n).to(tl.int32)
    o_i = tl.arange(0, BT)
    o_c = i_v * BV + tl.arange(0, BV)
    if ACACHE:
        i_slot = tl.load(slot + i_n).to(tl.int64)
        b_A1 = _a_from_cache(cache + i_slot * s_cs + i_h * s_ch, tl.minimum(r0 + D - 1, BT - 1), BT, BT,
                             k.dtype.element_ty)
    else:
        b_A1 = b_h1
    b_o, b_vn, b_g = _fused_chunk(q, k, v, g, beta, A, bos, i_h, i_v, b_h1, b_h2, b_hb, scale,
                                  H, Hg, K, V, BT, BV, SPLITK, b_A1, ACACHE)
    p_o = o + (bos * H + i_h) * V + o_i[:, None] * (H * V) + o_c[None, :]
    tl.store(p_o, b_o.to(o.dtype.element_ty), mask=(o_i[:, None] >= r0) & (o_i[:, None] < r0 + D) & (o_c[None, :] < V))
    i_track = tl.load(tr + i_n).to(tl.int32)
    if i_track == 1:
        kq_off = (bos * Hg + i_h // (H // Hg)) * K
        b_g_last = tl.load(g + bos * H + (BT - 1) * H + i_h)
        b_vs = b_vn * safe_exp(b_g_last - b_g)[:, None]
        b_g_last = exp(b_g_last)
        b_h1 = b_h1 * b_g_last
        b_h2 = b_h2 * b_g_last
        b_vc = b_vs.to(k.dtype.element_ty)
        p_kk = tl.make_block_ptr(k + kq_off, (K, BT), (1, Hg * K), (0, 0), (64, BT), (0, 1))
        b_kk = tl.load(p_kk, boundary_check=(0, 1))
        b_h1 += tl.trans(tl.dot(b_kk, b_vc))
        p_kk = tl.make_block_ptr(k + kq_off, (K, BT), (1, Hg * K), (64, 0), (64, BT), (0, 1))
        b_kk = tl.load(p_kk, boundary_check=(0, 1))
        b_h2 += tl.trans(tl.dot(b_kk, b_vc))
        p_tb = track + i_n * s_track + i_h * V * K
        p_t1 = tl.make_block_ptr(p_tb, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        tl.store(p_t1, b_h1, boundary_check=(0, 1))
        p_t2 = tl.make_block_ptr(p_tb, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
        tl.store(p_t2, b_h2, boundary_check=(0, 1))
        # chunk 2 reads the state as fwd_h stores it for chunk 2 (bf16 of the tracked fp32 state): read the tile this
        # program just wrote (after a block barrier) instead of joining the two register halves.
        if SPLITK:
            b_hb2 = b_h1
        else:
            tl.debug_barrier()
            p_tf = tl.make_block_ptr(p_tb, (V, K), (K, 1), (i_v * BV, 0), (BV, K), (1, 0))
            b_hb2 = tl.load(p_tf, boundary_check=(0, 1)).to(k.dtype.element_ty)
        if ACACHE:
            b_A2 = _a_from_cache(scratch + i_slot * s_ss + i_h * s_sh, r0 + D - 1 - BT, 16, BT, k.dtype.element_ty)
        else:
            b_A2 = b_h1
        b_o2, b_vn2, b_g2 = _fused_chunk(q, k, v, g, beta, A, bos + BT, i_h, i_v, b_h1, b_h2, b_hb2, scale,
                                         H, Hg, K, V, BT, BV, SPLITK, b_A2, ACACHE)
        p_o2 = o + ((bos + BT) * H + i_h) * V + o_i[:, None] * (H * V) + o_c[None, :]
        rr = o_i[:, None] + BT
        tl.store(p_o2, b_o2.to(o.dtype.element_ty), mask=(rr >= r0) & (rr < r0 + D) & (o_c[None, :] < V))


# ---------------------------------------------------------------------------------------------------------------------
# MTP verify (two 64-row chunks per request, draft rows r0..r0+D-1, D <= 16), same row-block scheme. SPLITK only.
@triton.jit
def _a_rows(A, cb, bos, i_h, sb, hi, H: tl.constexpr, NR: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr,
            ACACHE: tl.constexpr, dt: tl.constexpr):
    """(I+A)^-1 rows sb*16.. of one 64-row window as _a_from_cache (ACACHE) or the A buffer leaves them."""
    rr = sb * BC + tl.arange(0, BC)
    cc = tl.arange(0, BT)
    if ACACHE:
        x = tl.load(cb + rr[:, None] * BT + cc[None, :], mask=rr[:, None] < NR, other=0.0)
        keep = (cc[None, :] < (rr[:, None] // 16 + 1) * 16) & (rr[:, None] <= hi)
        b = tl.where(keep, x, 0.0).to(dt)
    else:
        b = tl.load(A + ((bos + rr[:, None]) * H + i_h) * BT + cc[None, :])
    return b


@triton.jit
def _vn_from_A(b_A, kb1, kb2, vb, h1t, h2t, dt: tl.constexpr, vdt: tl.constexpr):
    b_u = tl.dot(b_A, vb, allow_tf32=False).to(vdt)
    b_w1 = tl.dot(b_A, kb1).to(dt)
    b_w2 = tl.dot(b_A, kb2).to(dt)
    b_vn = tl.dot(b_w1, h1t)
    b_vn += tl.dot(b_w2, h2t)
    return b_u - b_vn


@triton.jit
def _w_operands(k, v, g, beta, bos, kq_off, i_h, o_v, m_v, H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr,
                V: tl.constexpr, BT: tl.constexpr):
    o_t = tl.arange(0, BT)
    o_64 = tl.arange(0, 64)
    b_beta = tl.load(beta + (bos + o_t) * H + i_h)
    b_gw = _gexp(tl.load(g + (bos + o_t) * H + i_h))
    b_v = tl.load(v + ((bos + o_t[:, None]) * H + i_h) * V + o_v[None, :], mask=m_v[None, :], other=0.0)
    vb = (b_v * b_beta[:, None]).to(b_v.dtype)
    b_k = tl.load(k + kq_off + o_t[:, None] * (Hg * K) + o_64[None, :])
    kb1 = (b_k * b_beta[:, None] * b_gw[:, None]).to(b_k.dtype)
    b_k = tl.load(k + kq_off + o_t[:, None] * (Hg * K) + 64 + o_64[None, :])
    kb2 = (b_k * b_beta[:, None] * b_gw[:, None]).to(b_k.dtype)
    return vb, kb1, kb2


@triton.jit
def _qh(q, kq_off, rs, b_h1, b_h2, Hg: tl.constexpr, K: tl.constexpr, BC: tl.constexpr, BV: tl.constexpr,
        dt: tl.constexpr):
    o_64 = tl.arange(0, 64)
    b_o = tl.zeros([BC, BV], dtype=tl.float32)
    b_o += tl.dot(tl.load(q + kq_off + rs[:, None] * (Hg * K) + o_64[None, :]), tl.trans(b_h1.to(dt)))
    b_o += tl.dot(tl.load(q + kq_off + rs[:, None] * (Hg * K) + 64 + o_64[None, :]), tl.trans(b_h2.to(dt)))
    return b_o


@triton.jit
def _aq_step(b_qs, k, g, bos, kq_off, i_h, rs, sb, b_vnb, acc, H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr,
             BC: tl.constexpr, vdt: tl.constexpr):
    """acc <- acc + (gated, causal Aq[rs, block sb]) @ v_new[block sb]: one 16-row link of the 64-row chain."""
    rb = sb * BC + tl.arange(0, BC)
    o_K = tl.arange(0, K)
    b_kt = tl.load(k + kq_off + rb[None, :] * (Hg * K) + o_K[:, None])
    b_Aq = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aq += tl.dot(b_qs, b_kt)
    b_gs = tl.load(g + (bos + rs) * H + i_h)
    b_gb = tl.load(g + (bos + rb) * H + i_h)
    b_Aq = b_Aq * safe_exp(b_gs[:, None] - b_gb[None, :])
    b_Aq = tl.where(rs[:, None] >= rb[None, :], b_Aq, 0)
    return tl.dot(b_Aq.to(vdt), b_vnb, acc)


@triton.jit
def _finish(b_o, acc, g, bos, i_h, rs, scale, H: tl.constexpr):
    b_gs = tl.load(g + (bos + rs) * H + i_h)
    b_o = b_o * exp(b_gs)[:, None]
    return b_o * scale + acc * scale


@triton.jit(do_not_specialize=["scale", "D"])
def gdn_incr_fused_verify_rows_kernel(q, k, v, g, beta, A, pool, idx, tr, nb, o, track, scale, s_pool, s_track, D,
                                      cache, scratch, slot, s_cs, s_ch, s_ss, s_sh,
                                      H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                                      BT: tl.constexpr, BV: tl.constexpr, SPLITK: tl.constexpr = False,
                                      ACACHE: tl.constexpr = False, BC: tl.constexpr = 16):
    tl.static_assert(SPLITK, "row-block verify kernel implements the SPLITK form only")
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = i_n * 2 * BT
    dt: tl.constexpr = k.dtype.element_ty
    vdt: tl.constexpr = v.dtype.element_ty
    kq_off = (bos * Hg + i_h // (H // Hg)) * K
    o_c = tl.arange(0, BC)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_64 = tl.arange(0, 64)
    o_K = tl.arange(0, K)
    index = tl.load(idx + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = pool + index * s_pool + i_h * V * K
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if valid_state:
        b_h1 += tl.load(h0 + o_v[:, None] * K + o_64[None, :], mask=m_v[:, None], other=0.0).to(tl.float32)
        b_h2 += tl.load(h0 + o_v[:, None] * K + 64 + o_64[None, :], mask=m_v[:, None], other=0.0).to(tl.float32)
    r0 = tl.load(nb + i_n).to(tl.int32)
    hi1 = tl.minimum(r0 + D - 1, BT - 1)
    if ACACHE:
        i_slot = tl.load(slot + i_n).to(tl.int64)
        cb1 = cache + i_slot * s_cs + i_h * s_ch
        cb2 = scratch + i_slot * s_ss + i_h * s_sh
    else:
        cb1 = cache
        cb2 = cache
    # ---- chunk 1: draft rows r0..hi1 lie in row blocks fa..la (la - fa <= 1)
    vb, kb1, kb2 = _w_operands(k, v, g, beta, bos, kq_off, i_h, o_v, m_v, H, Hg, K, V, BT)
    h1t = tl.trans(b_h1).to(dt)
    h2t = tl.trans(b_h2).to(dt)
    fa = r0 // BC
    la = hi1 // BC
    rsa = fa * BC + o_c
    rsb = la * BC + o_c
    b_qa = tl.load(q + kq_off + rsa[:, None] * (Hg * K) + o_K[None, :])
    b_qb = tl.load(q + kq_off + rsb[:, None] * (Hg * K) + o_K[None, :])
    acc_a = tl.zeros([BC, BV], dtype=tl.float32)
    acc_b = tl.zeros([BC, BV], dtype=tl.float32)
    for sb in range(0, la + 1):
        b_A = _a_rows(A, cb1, bos, i_h, sb, hi1, H, BT, BT, BC, ACACHE, dt)
        b_vnb = _vn_from_A(b_A, kb1, kb2, vb, h1t, h2t, dt, vdt).to(vdt)
        if sb <= fa:
            acc_a = _aq_step(b_qa, k, g, bos, kq_off, i_h, rsa, sb, b_vnb, acc_a, H, Hg, K, BC, vdt)
        acc_b = _aq_step(b_qb, k, g, bos, kq_off, i_h, rsb, sb, b_vnb, acc_b, H, Hg, K, BC, vdt)
    if fa < BT // BC - 1:
        acc_a = acc_a + 0.0
    if la < BT // BC - 1:
        acc_b = acc_b + 0.0
    out_a = _finish(_qh(q, kq_off, rsa, b_h1, b_h2, Hg, K, BC, BV, dt), acc_a, g, bos, i_h, rsa, scale, H)
    out_b = _finish(_qh(q, kq_off, rsb, b_h1, b_h2, Hg, K, BC, BV, dt), acc_b, g, bos, i_h, rsb, scale, H)
    p_oa = o + (bos * H + i_h) * V + rsa[:, None] * (H * V) + o_v[None, :]
    tl.store(p_oa, out_a.to(o.dtype.element_ty), mask=(rsa[:, None] >= r0) & (rsa[:, None] < r0 + D) & m_v[None, :])
    p_ob = o + (bos * H + i_h) * V + rsb[:, None] * (H * V) + o_v[None, :]
    tl.store(p_ob, out_b.to(o.dtype.element_ty), mask=(rsb[:, None] >= r0) & (rsb[:, None] < r0 + D) & m_v[None, :])
    # ---- drafts reach the chunk end: state after chunk 1 -> track, then chunk 2 from it
    i_track = tl.load(tr + i_n).to(tl.int32)
    if i_track == 1:
        b_g_last = tl.load(g + bos * H + (BT - 1) * H + i_h)
        t1 = tl.zeros([64, BV], dtype=tl.float32)
        t2 = tl.zeros([64, BV], dtype=tl.float32)
        for sb in range(0, BT // BC):
            rb = sb * BC + o_c
            b_A = _a_rows(A, cb1, bos, i_h, sb, hi1, H, BT, BT, BC, ACACHE, dt)
            b_vn = _vn_from_A(b_A, kb1, kb2, vb, h1t, h2t, dt, vdt)
            b_gb = tl.load(g + (bos + rb) * H + i_h)
            b_vc = (b_vn * safe_exp(b_g_last - b_gb)[:, None]).to(dt)
            t1 = tl.dot(tl.load(k + kq_off + rb[None, :] * (Hg * K) + o_64[:, None]), b_vc, t1)
            t2 = tl.dot(tl.load(k + kq_off + rb[None, :] * (Hg * K) + 64 + o_64[:, None]), b_vc, t2)
        b_g_last = exp(b_g_last)
        b_h1 = b_h1 * b_g_last
        b_h2 = b_h2 * b_g_last
        b_h1 += tl.trans(t1)
        b_h2 += tl.trans(t2)
        p_tb = track + i_n * s_track + i_h * V * K
        tl.store(p_tb + o_v[:, None] * K + o_64[None, :], b_h1, mask=m_v[:, None])
        tl.store(p_tb + o_v[:, None] * K + 64 + o_64[None, :], b_h2, mask=m_v[:, None])
        bos2 = bos + BT
        kq2 = (bos2 * Hg + i_h // (H // Hg)) * K
        vb2, kb12, kb22 = _w_operands(k, v, g, beta, bos2, kq2, i_h, o_v, m_v, H, Hg, K, V, BT)
        hi2 = r0 + D - 1 - BT
        b_A = _a_rows(A, cb2, bos2, i_h, 0, hi2, H, 16, BT, BC, ACACHE, dt)
        b_vnb = _vn_from_A(b_A, kb12, kb22, vb2, tl.trans(b_h1).to(dt), tl.trans(b_h2).to(dt), dt, vdt).to(vdt)
        b_q2 = tl.load(q + kq2 + o_c[:, None] * (Hg * K) + o_K[None, :])
        acc2 = tl.zeros([BC, BV], dtype=tl.float32)
        acc2 = _aq_step(b_q2, k, g, bos2, kq2, i_h, o_c, 0, b_vnb, acc2, H, Hg, K, BC, vdt)
        acc2 = acc2 + 0.0
        out2 = _finish(_qh(q, kq2, o_c, b_h1, b_h2, Hg, K, BC, BV, dt), acc2, g, bos2, i_h, o_c, scale, H)
        p_o2 = o + (bos2 * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
        rr = o_c[:, None] + BT
        tl.store(p_o2, out2.to(o.dtype.element_ty), mask=(rr >= r0) & (rr < r0 + D) & m_v[None, :])


# ---------------------------------------------------------------- XA_DOT per-row verify (v_new cache)
@triton.jit
def _vn_row2(a_base, j, k, v, g, beta, hsrc, h_valid, bos, kq_off, i_h, o_v, m_v, wscr,
             H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
             dt: tl.constexpr, vdt: tl.constexpr):
    """v_new[j] for one chunk: A row j at a_base (already offset to row j), window rows at bos, state rows at hsrc
    ([V, K] fp32, zero when not h_valid)."""
    o_K = tl.arange(0, K)
    blk_end = (j // 16 + 1) * 16
    u = tl.zeros([BV], dtype=tl.float32)
    w = tl.zeros([K], dtype=tl.float32)
    for c in range(0, BT):
        a_c = tl.load(a_base + c, mask=c < blk_end, other=0.0).to(dt).to(tl.float32)
        b_beta = tl.load(beta + (bos + c) * H + i_h)
        b_gw = _gexp(tl.load(g + (bos + c) * H + i_h))
        b_v = tl.load(v + ((bos + c) * H + i_h) * V + o_v, mask=m_v, other=0.0)
        u = tl.fma(a_c, (b_v * b_beta).to(b_v.dtype).to(tl.float32), u)
        b_k = tl.load(k + kq_off + c * (Hg * K) + o_K)
        w = tl.fma(a_c, (b_k * b_beta * b_gw).to(b_k.dtype).to(tl.float32), w)
    u = u.to(vdt).to(tl.float32)
    tl.debug_barrier()
    tl.store(wscr + o_K, w.to(dt).to(tl.float32))
    tl.debug_barrier()
    vn = tl.zeros([BV], dtype=tl.float32)
    for c in range(0, K):
        hc = tl.load(hsrc + o_v * K + c, mask=m_v & h_valid, other=0.0).to(tl.float32).to(dt).to(tl.float32)
        vn = tl.fma(tl.load(wscr + c), hc, vn)
    return u - vn


@triton.jit
def _vn_rows4(a_base, rows, rmask, k, v, g, beta, hsrc, h_valid, bos, kq_off, i_h, o_v, m_v, wscr,
              H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
              dt: tl.constexpr, vdt: tl.constexpr, NR: tl.constexpr = 4):
    """v_new of up to NR (4 or 8) rows of one chunk at once ([NR, BV]); each row's chains as _vn_row2's (rows are
    independent: NR only sets how many are carried together)."""
    o_K = tl.arange(0, K)
    o4 = tl.arange(0, NR)
    blk_end = (rows // 16 + 1) * 16
    u = tl.zeros([NR, BV], dtype=tl.float32)
    w = tl.zeros([NR, K], dtype=tl.float32)
    for c in range(0, BT):
        a_c = tl.load(a_base + rows * BT + c, mask=rmask & (c < blk_end), other=0.0).to(dt).to(tl.float32)
        b_beta = tl.load(beta + (bos + c) * H + i_h)
        b_gw = _gexp(tl.load(g + (bos + c) * H + i_h))
        b_v = tl.load(v + ((bos + c) * H + i_h) * V + o_v, mask=m_v, other=0.0)
        u = tl.fma(a_c[:, None], (b_v * b_beta).to(b_v.dtype).to(tl.float32)[None, :], u)
        b_k = tl.load(k + kq_off + c * (Hg * K) + o_K)
        w = tl.fma(a_c[:, None], (b_k * b_beta * b_gw).to(b_k.dtype).to(tl.float32)[None, :], w)
    u = u.to(vdt).to(tl.float32)
    tl.debug_barrier()
    tl.store(wscr + o4[:, None] * K + o_K[None, :], w.to(dt).to(tl.float32))
    tl.debug_barrier()
    vn = tl.zeros([NR, BV], dtype=tl.float32)
    for c in range(0, K):
        hc = tl.load(hsrc + o_v * K + c, mask=m_v & h_valid, other=0.0).to(tl.float32).to(dt).to(tl.float32)
        vn = tl.fma(tl.load(wscr + o4 * K + c)[:, None], hc[None, :], vn)
    return u - vn


@triton.jit
def _out_rows4(q, k, g, bos, kq_off, i_h, rows, rmask, hsrc, h_valid, vn_base, vn_stride, hi, o_v, m_v, ascr, scale,
               H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
               dt: tl.constexpr, vdt: tl.constexpr, NR: tl.constexpr = 4):
    """Outputs of up to NR (4 or 8) rows of one chunk at once ([NR, BV]); each row's chains as _out_row's."""
    o_T = tl.arange(0, BT)
    o4 = tl.arange(0, NR)
    b_o = tl.zeros([NR, BV], dtype=tl.float32)
    aq = tl.zeros([NR, BT], dtype=tl.float32)
    for c in range(0, K):
        q_c = tl.load(q + kq_off + rows * (Hg * K) + c, mask=rmask, other=0.0).to(tl.float32)
        hc = tl.load(hsrc + o_v * K + c, mask=m_v & h_valid, other=0.0).to(tl.float32).to(dt).to(tl.float32)
        b_o = tl.fma(q_c[:, None], hc[None, :], b_o)
        aq = tl.fma(q_c[:, None], tl.load(k + kq_off + o_T * (Hg * K) + c).to(tl.float32)[None, :], aq)
    b_gs = tl.load(g + (bos + rows) * H + i_h, mask=rmask, other=0.0)
    b_gb = tl.load(g + (bos + o_T) * H + i_h)
    aq = aq * safe_exp(b_gs[:, None] - b_gb[None, :])
    aq = tl.where(o_T[None, :] <= rows[:, None], aq, 0).to(vdt).to(tl.float32)
    tl.debug_barrier()
    tl.store(ascr + o4[:, None] * BT + o_T[None, :], aq)
    tl.debug_barrier()
    s = rows // 16
    end = (s + 1) * 16
    acc = tl.zeros([NR, BV], dtype=tl.float32)
    for j in range(0, tl.max(tl.where(rmask, end, 0), 0)):
        vn_j = tl.load(vn_base + j * vn_stride + o_v, mask=m_v & (j <= hi), other=0.0).to(vdt).to(tl.float32)
        acc = tl.where((j < end)[:, None], tl.fma(tl.load(ascr + o4 * BT + j)[:, None], vn_j[None, :], acc), acc)
    acc = tl.where((s < BT // 16 - 1)[:, None], acc + 0.0, acc)
    b_o = b_o * exp(b_gs)[:, None]
    return b_o * scale + acc * scale


@triton.jit(do_not_specialize=["scale", "D"])
def gdn_incr_rowver_kernel(q, k, v, g, beta, A, pool, idx, tr, nb, o, track, scale, s_pool, s_track, D,
                       cache, scratch, slot, s_cs, s_ch, s_ss, s_sh, vnc, vn_valid, s_vs, s_vh, scr,
                       H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr,
                       BV: tl.constexpr, NR: tl.constexpr = 4):
    """Per-row XA_DOT MTP verify (bit-identical to
    gdn_incr_fused_verify_rows_kernel incl. chunk crossing, track state, empty and reused v_new cache): the <= NR (4 or
    8) draft rows of a chunk computed together as FMA loops over exactly those rows; earlier
    rows' v_new from the cache."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = i_n * 2 * BT
    dt: tl.constexpr = k.dtype.element_ty
    vdt: tl.constexpr = v.dtype.element_ty
    kq_off = (bos * Hg + i_h // (H // Hg)) * K
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_64 = tl.arange(0, 64)
    o4 = tl.arange(0, NR)
    index = tl.load(idx + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = pool + index * s_pool + i_h * V * K
    r0 = tl.load(nb + i_n).to(tl.int32)
    hi1 = tl.minimum(r0 + D - 1, BT - 1)
    i_slot = tl.load(slot + i_n).to(tl.int64)
    cb1 = cache + i_slot * s_cs + i_h * s_ch
    cb2 = scratch + i_slot * s_ss + i_h * s_sh
    p_vn = vnc + i_slot * s_vs + i_h * s_vh
    sc = scr + (tl.program_id(1) * tl.num_programs(0) + i_v).to(tl.int64) * (NR * K + NR * BT + NR * BV)
    ascr = sc + NR * K
    vn2 = sc + NR * K + NR * BT
    # ---- chunk 1: rows missing from the v_new cache (one at a time; rare), then the draft rows together
    j0 = tl.minimum(tl.load(vn_valid + i_n).to(tl.int32), r0)
    for j in range(j0, r0):
        vn_j = _vn_row2(cb1 + j * BT, j, k, v, g, beta, h0, valid_state, bos, kq_off, i_h, o_v, m_v, sc,
                        H, Hg, K, V, BT, BV, dt, vdt)
        tl.store(p_vn + j * V + o_v, vn_j, mask=m_v)
    rows = r0 + o4
    rmask = (o4 < D) & (rows <= hi1)
    vn_r = _vn_rows4(cb1, rows, rmask, k, v, g, beta, h0, valid_state, bos, kq_off, i_h, o_v, m_v, sc,
                     H, Hg, K, V, BT, BV, dt, vdt, NR)
    tl.store(p_vn + rows[:, None] * V + o_v[None, :], vn_r, mask=rmask[:, None] & m_v[None, :])
    tl.debug_barrier()
    out = _out_rows4(q, k, g, bos, kq_off, i_h, rows, rmask, h0, valid_state, p_vn, V, hi1, o_v, m_v, ascr, scale,
                     H, Hg, K, BT, BV, dt, vdt, NR)
    tl.store(o + ((bos + rows[:, None]) * H + i_h) * V + o_v[None, :], out.to(o.dtype.element_ty),
             mask=rmask[:, None] & m_v[None, :])
    # ---- drafts reach the chunk end: state after chunk 1 -> track, then chunk 2 from it
    i_track = tl.load(tr + i_n).to(tl.int32)
    if i_track == 1:
        b_g_last = tl.load(g + bos * H + (BT - 1) * H + i_h)
        t1 = tl.zeros([64, BV], dtype=tl.float32)
        t2 = tl.zeros([64, BV], dtype=tl.float32)
        for j in range(0, BT):
            b_gj = tl.load(g + (bos + j) * H + i_h)
            vn_j = tl.load(p_vn + j * V + o_v, mask=m_v, other=0.0)
            vc = (vn_j * safe_exp(b_g_last - b_gj)).to(dt).to(tl.float32)
            t1 = tl.fma(tl.load(k + kq_off + j * (Hg * K) + o_64).to(tl.float32)[:, None], vc[None, :], t1)
            t2 = tl.fma(tl.load(k + kq_off + j * (Hg * K) + 64 + o_64).to(tl.float32)[:, None], vc[None, :], t2)
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
        if valid_state:
            b_h1 += tl.load(h0 + o_v[:, None] * K + o_64[None, :], mask=m_v[:, None], other=0.0).to(tl.float32)
            b_h2 += tl.load(h0 + o_v[:, None] * K + 64 + o_64[None, :], mask=m_v[:, None], other=0.0).to(tl.float32)
        b_g_last = exp(b_g_last)
        b_h1 = b_h1 * b_g_last
        b_h2 = b_h2 * b_g_last
        b_h1 += tl.trans(t1)
        b_h2 += tl.trans(t2)
        p_tb = track + i_n * s_track + i_h * V * K
        tl.store(p_tb + o_v[:, None] * K + o_64[None, :], b_h1, mask=m_v[:, None])
        tl.store(p_tb + o_v[:, None] * K + 64 + o_64[None, :], b_h2, mask=m_v[:, None])
        tl.debug_barrier()
        bos2 = bos + BT
        kq2 = (bos2 * Hg + i_h // (H // Hg)) * K
        hi2 = r0 + D - 1 - BT
        rmask2 = o4 <= hi2
        vn_r2 = _vn_rows4(cb2, o4, rmask2, k, v, g, beta, p_tb, True, bos2, kq2, i_h, o_v, m_v, sc,
                          H, Hg, K, V, BT, BV, dt, vdt, NR)
        tl.store(vn2 + o4[:, None] * BV + tl.arange(0, BV)[None, :], vn_r2)
        tl.debug_barrier()
        out2 = _out_rows4(q, k, g, bos2, kq2, i_h, o4, rmask2, p_tb, True, vn2 - i_v * BV, BV, hi2, o_v, m_v, ascr, scale,
                          H, Hg, K, BT, BV, dt, vdt, NR)
        tl.store(o + ((bos2 + o4[:, None]) * H + i_h) * V + o_v[None, :], out2.to(o.dtype.element_ty),
                 mask=rmask2[:, None] & m_v[None, :])


# longest verify (draft rows per request) the per-row kernels serve; longer ones take the row-block kernel, which does not
# maintain the v_new cache (gdn_det_grid.commit_verify then marks the cache empty)
ROWVER_MAX_D = int(os.environ.get("SGLANG_DET_GDN_ROWVER_MAX_D", "8"))


def fused_verify(q, k, v, gc, beta, A, scale, pool, idx, tr, nb, D, track, cache=None, scratch=None, slot=None,
                 vn_cache=None, vn_valid=None):
    """Fused verify for windows of two 64-row chunks; returns o [1, T, HV, V] with only draft rows written."""
    from sglang._det_preset import validate_width
    validate_width(D)
    import os

    B, T, Hg, K = k.shape
    H, V = v.shape[-2], v.shape[-1]
    assert K == 128 and B == 1 and T % (2 * BT) == 0 and track.dtype == torch.float32, (K, B, T, track.dtype)
    fp = {"enable_fp_fusion": False} if (_XV or os.environ.get("SGLANG_DET_PORTABLE", "0") == "1") else {}
    o = torch.empty_like(v)
    splitk = os.environ.get("SGLANG_DET_GDN_FUSED_SPLITK", "0") == "1"
    if (os.environ.get("SGLANG_DET_XA_DOT", "0") == "1" and splitk and vn_cache is not None and cache is not None
            and scratch is not None and D <= ROWVER_MAX_D and os.environ.get("SGLANG_DET_GDN_ROWDEC", "1") == "1"):
        if _XV:
            from sglang.srt.batch_invariant_ops import xv_attn_hip as _xh

            # AMD gfx942: HIP port of the CUDA rowver with xv_math exp, same bits as the Triton XV kernel below
            if _xh.gdn_rowver(q, k, v, gc, beta, pool, idx, tr, nb, o, track, scale, D, cache, scratch, slot, vn_cache, vn_valid):
                return o
        RBV = 64
        NR = 4 if D <= 4 else 8
        grid = (triton.cdiv(V, RBV), (T // (2 * BT)) * H)
        scr = torch.empty(grid[0] * grid[1] * (NR * K + NR * BT + NR * RBV), device=v.device, dtype=torch.float32)
        gdn_incr_rowver_kernel[grid](
            q, k, v, gc, beta, A, pool, idx, tr, nb, o, track, scale, pool.stride(0), track.stride(0), D, cache, scratch,
            slot, cache.stride(0), cache.stride(1), scratch.stride(0), scratch.stride(1), vn_cache, vn_valid,
            vn_cache.stride(0), vn_cache.stride(1), scr, H=H, Hg=Hg, K=K, V=V, BT=BT, BV=RBV, NR=NR, num_warps=2,
            num_stages=1, **fp)
        return o
    if os.environ.get("SGLANG_DET_XA_DOT", "0") == "1" and splitk:
        # XA mode: row-block verify kernel (same FMA chains; 32-column V tiles keep it within 99 KB shared memory)
        kern, BV = gdn_incr_fused_verify_rows_kernel, 32
    else:
        kern, BV = gdn_incr_fused_verify_kernel, 64
    kern[(triton.cdiv(V, BV), (T // (2 * BT)) * H)](
        q, k, v, gc, beta, A, pool, idx, tr, nb, o, track, scale, pool.stride(0), track.stride(0), D,
        cache if cache is not None else pool, scratch if scratch is not None else pool, slot if slot is not None else nb,
        cache.stride(0) if cache is not None else 0, cache.stride(1) if cache is not None else 0,
        scratch.stride(0) if scratch is not None else 0, scratch.stride(1) if scratch is not None else 0,
        H=H, Hg=Hg, K=K, V=V, BT=BT, BV=BV, SPLITK=os.environ.get("SGLANG_DET_GDN_FUSED_SPLITK", "0") == "1",
        ACACHE=cache is not None, num_warps=4, num_stages=2, **fp)
    return o


def verify_meta(nb, slot, D):
    """Per-forward index tensors for cg_chunk_fwd_incr_verify (identical for every GDN layer of a forward)."""
    from sglang._det_preset import validate_width
    validate_width(D)
    nb2 = torch.stack([nb, torch.zeros_like(nb)], 1).reshape(-1)
    slot2 = torch.stack([slot, slot], 1).reshape(-1)
    none = torch.full_like(nb, -1)
    hi_a = torch.stack([torch.clamp(nb + (D - 1), max=BT - 1), none], 1).reshape(-1)  # chunk-1 windows only
    hi_b = torch.stack([none, nb + (D - 1) - BT], 1).reshape(-1)                       # chunk-2 windows only
    return nb2, slot2, nb2, hi_a, torch.zeros_like(nb2), hi_b


def cg_chunk_fwd_incr_verify(q, k, v, g, beta, scale, pool, idx, cu, ci, co, cache, scratch, slot, nb, D,
                             track_state=None, track_chunk_idx=None, meta=None, vn_cache=None, vn_valid=None,
                             q_normed=False, k_normed=False):
    """gdn_det_grid.cg_chunk_fwd for MTP verify windows (two 64-chunks per request: [b, b+128), draft rows
    nb..nb+D-1) with the (I+A)^-1 step made incremental. Chunk 1: rows < nb from the row cache, rows nb..min(nb+D-1, 63)
    computed and written to the cache (tentative: rows past the accepted length are recomputed before they are read).
    Chunk 2 (only when the drafts cross b+64): rows 0..nb+D-65 computed into `scratch` [slots, H, 16, 64]; commit copies
    them into the cache when the accepted tokens cross. Every other stage is the stock kernel with stock arguments."""
    from sglang._det_preset import validate_width
    validate_width(D)
    import os

    from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
    from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_kernel_o
    from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
    from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
    from sglang.kernels.ops.attention.fla.wy_fast import recompute_w_u_fwd

    fp = {"enable_fp_fusion": False} if (_XV or os.environ.get("SGLANG_DET_PORTABLE", "0") == "1") else {}
    fused_path = os.environ.get("SGLANG_DET_GDN_FUSED", "0") == "1" and track_state is not None
    if not (q_normed and fused_path):    # q_normed: the draft rows (the only ones the fused kernels read) are normalized
        q = l2norm_fwd(q)
    if not (k_normed and fused_path):    # k_normed: every window row already holds its l2norm (gdn_det_grid self.kn)
        k = l2norm_fwd(k)
    gc = chunk_local_cumsum(g, chunk_size=BT, cu_seqlens=cu, chunk_indices=ci)
    B, T, Hg, K = k.shape
    H = beta.shape[-1]
    bs = T // (2 * BT)
    # windows of 64 rows: (request i, chunk c) -> window 2i + c
    nb2, slot2, lo1, hi_a, lo_b, hi_b = meta if meta is not None else verify_meta(nb, slot, D)
    fused = os.environ.get("SGLANG_DET_GDN_FUSED", "0") == "1" and track_state is not None
    if fused and os.environ.get("SGLANG_DET_GDN_FUSED_ACACHE", "0") == "1":
        assert cache.stride(3) == 1 and cache.stride(2) == BT and scratch.stride(3) == 1 and scratch.stride(2) == BT
        A = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)
        kkt_rows(k, gc, beta, A, cache, lo1, hi_a, slot2)
        kkt_rows(k, gc, beta, A, scratch, lo_b, hi_b, slot2)
        return fused_verify(q, k, v, gc, beta, A, scale, pool, idx, track_chunk_idx, nb, D, track_state, cache=cache,
                            scratch=scratch, slot=slot, vn_cache=vn_cache, vn_valid=vn_valid)
    A = torch.zeros(B, T, H, BT, device=k.device, dtype=k.dtype)
    # chunk 1 rows < nb from the cache (chunk-2 windows gather nothing: nb2 = 0 there)
    gather_rows(A, cache, nb2, slot2)
    kkt_rows(k, gc, beta, A, cache, lo1, hi_a, slot2)
    kkt_rows(k, gc, beta, A, scratch, lo_b, hi_b, slot2)
    if fused:
        return fused_verify(q, k, v, gc, beta, A, scale, pool, idx, track_chunk_idx, nb, D, track_state)
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g_cumsum=gc, cu_seqlens=cu, chunk_indices=ci)
    V = u.shape[-1]
    N = cu.shape[0] - 1
    NT = ci.shape[0]
    h = k.new_empty(B, NT, H, V, K)
    v_new = torch.empty_like(u)
    xa_h_kernel(k)[lambda m: (triton.cdiv(V, m["BV"]), N * H)](
        k=k, v=u, w=w, v_new=v_new, g=gc, gk=None, h=h, initial_state=pool, initial_state_indices=idx,
        stride_init_state=pool.stride(0), cu_seqlens=cu, chunk_offsets=co, track_state=track_state,
        track_chunk_idx=track_chunk_idx, stride_track_state=(track_state.stride(0) if track_state is not None else 0),
        cg_store_chunk=None, T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, USE_G=True, USE_GK=False, USE_INITIAL_STATE=True,
        INPLACE_UPDATE=False, SAVE_NEW_VALUE=True, IS_VARLEN=True, NT_BUCKET=(0 if NT <= 32 else (1 if NT <= 128 else 2)),
        USE_EXP2=False, TRACK_STATE=track_state is not None, CG_STORE=False,
        CG_SKIP_DEAD=os.environ.get("SGLANG_DET_GDN_SKIPDEAD", "0") == "1", **(xa_cfg("chunk_h", k.device) or {}), **fp)
    o = torch.zeros_like(v_new)
    xa_o_kernel(k)[lambda m: (triton.cdiv(V, m["BV"]), NT, B * H)](
        q, k, v_new, h, gc, o, cu, ci, scale, T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, USE_G=True, IS_VARLEN=True,
        **xa_o_launch(k), **fp)
    return o


def commit_scratch(cache, scratch, slot, cross):
    """After acceptance: requests whose accepted tokens crossed into the next chunk take its first rows (block 0)
    from the scratch rows computed during verify. Rows past the accepted length are recomputed before use."""
    cur = cache[slot, :, :16, :16]
    cache[slot, :, :16, :16] = torch.where(cross[:, None, None, None], scratch[slot, :, :16, :16], cur)
