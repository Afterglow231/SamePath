"""XA-bal8: architecture-independent bf16/fp16 GEMM on integer tensor cores (SGLANG_DET_XA21=1, the default kernel).

y = a @ b (+ bias) for a [M, K], b [K, N]. Per 128-wide block of K, each row of a and each column of b gets one
power-of-two exponent e = floor(log2 max|.|); values become q = trunc(v * 2^(21 - e)) (|q| < 2^22) and are split into
balanced signed base-256 digits, all in [-128, 127]:
    lo = ((q + 128) & 255) - 128 ; r = (q - lo) >> 8 ; mid = ((r + 128) & 255) - 128 ; hi = (r - mid) >> 8
Eight of the nine digit products run as int8 x int8 -> int32 tensor-core MMAs (exact; lo*lo is dropped):
    t4 = hh ; t3 = hm + mh ; t2 = hl + mm + lh ; t1 = ml + lm
and are combined exactly, S = t4 2^32 + t3 2^24 + t2 2^16 + t1 2^8, converted to fp32 (round to nearest; _s_to_f32
computes RN(S) with int32 and exact fp32 steps instead of an int64 conversion, same value),
scaled by the exact power of two 2^(ea + eb - 42) and added to an fp32 accumulator in increasing k; bias is added in
fp32 at the end. Every step is exact or IEEE round-to-nearest in a fixed order, so the bits depend neither on the GPU
generation nor on the launch configuration. On real Qwen3.5-4B activations the result is closer to the exact product
than the native bf16 GEMM in every layer kind.

Five kernels compute the same bits (the launch table _DISPATCH picks one per GPU and M):
  fly  : slices a and the bf16 weight inside the GEMM (any b; used when b is not a registered weight)
  pre  : reads int8 digit planes of the weight sliced once at load time (3 bytes/param + one exponent per 128
         values) and of the activation sliced by a small kernel per call
  pre2 : pre with the eight products folded into two exact int32 accumulators and optional K sub-blocks (larger tiles)
  hpre : decode-sized M; reads the bf16 weight (2 bytes/param) and its precomputed exponents, slices it in registers
  pre2t: pre2 with the operands swapped (weight rows on the MMA's 64-row side): wgmma on H100 at verify-sized M
  hpre2: pre2 reading the bf16 weight and slicing it in registers with the registered block exponents (the hpre
         slicing, pre2 tiles): the weight-memory mode SGLANG_DET_XA_WMODE=bf16 keeps no digit planes (2 bytes/param plus
         one exponent per 128 values instead of 5) and runs every planes kernel's M range on hpre / hpre2: same digits,
         same eight products, same order, so the same bits; only speed and memory change.
The weight-memory mode SGLANG_DET_XA_WMODE=planes3 (inference only) keeps the three digit planes and drops the bf16 weight
(3 bytes/param plus one exponent per 128 values): the planes live in one [3, N, K] int8 buffer and the weight tensor
becomes a bf16 view of its first two planes (same shape and strides, so w.t() still finds the entry; its values are no
longer the weights). Every kernel then reads planes: hpre's M ranges run on pre2 with the same tiles (same digits,
products and order, so the same bits). H100 never reads the bf16 weight in the planes dispatch, so this mode costs it no
speed. Online weight updates (refresh) are refused in this mode; the lm_head (shared with a draft model, whose hot-vocab
head reads its rows) keeps its bf16 weight.
Pre-sliced weights are registered per model at load time (register_model) and re-sliced in place after every online
weight update (refresh), so CUDA graphs that captured the digit planes keep valid pointers. A matmul whose b is not a
registered weight (or whose weight moved) uses the fly kernel: same bits, only slower.
SGLANG_DET_XA_KERNEL=xa21 selects the previous 6-product kernel (xa21.py) instead.
"""
import logging
import os
import weakref

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources

from sglang.srt.batch_invariant_ops import xa_hip

logger = logging.getLogger(__name__)

_PRESLICE = os.environ.get("SGLANG_DET_XA_PRESLICE", "1") == "1"
_WMODE = os.environ.get("SGLANG_DET_XA_WMODE", "planes")   # planes (5 B/param, fastest) | bf16 (2 B/param) | planes3 (3 B/param, inference only)
assert _WMODE in ("planes", "bf16", "planes3"), _WMODE


@triton.jit
def _pow2(e):
    return ((e + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _digits(q):
    """Balanced base-256 digits (hi, mid, lo) of q as int8: the three low bytes of (q + 0x808080) ^ 0x808080. Byte for
    byte the same as lo = ((q + 128) & 255) - 128, r = (q - lo) >> 8, mid = ((r + 128) & 255) - 128, hi = (r - mid) >> 8
    followed by the int8 casts, for every int32 q (both are sums mod 2^8 of the same bytes: byte i of q plus the carries
    of +128 at bytes 0..i-1), with 4 integer operations instead of 10 (the in-register weight slicing is ALU-bound on
    the H100)."""
    v = (q + 0x808080) ^ 0x808080
    return (v >> 16).to(tl.int8), (v >> 8).to(tl.int8), v.to(tl.int8)


@triton.jit
def _bal_slices(x, axis: tl.constexpr):
    xf = x.to(tl.float32)
    m = tl.max(tl.abs(xf), axis=axis, keep_dims=True)
    e = tl.where(m > 0, ((m.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127, 0)
    q = (xf * _pow2(21 - e)).to(tl.int32)
    hi, mid, lo = _digits(q)
    return hi, mid, lo, e


@triton.jit
def _s_to_f32(T_hi, T_lo):
    """RN(S) in fp32 for S = (T_hi << 24) + (T_lo << 8) (|T_hi| <= 2^27 + 2^21, |T_lo| <= 2^30 + 2^22, see _fold), equal to
    converting the exact int64 S, without int64 arithmetic or a slow int -> float conversion. With U = S / 2^8 =
    T_hi 2^16 + T_lo: c0 = T_lo & 0xFFFF, H = T_hi + (T_lo >> 16), U = H 2^16 + c0 = H1 2^23 + L with H1 = H >> 7
    (|H1| < 2^21) and L = (H & 0x7F) 2^16 + c0 (0 <= L < 2^23). Both convert exactly through the exponent field
    (1.5 2^23 + H1 and 2^23 + L are fp32 numbers with ulp 1), so fma(H1, 2^23, L) rounds once: RN(U). RN(S) = RN(U) 2^8
    exactly. (bit-equal; M 8192 prefill GEMMs A6000 -13%, PRO -8%.)"""
    c0 = T_lo & 0xFFFF
    H = T_hi + (T_lo >> 16)
    H1 = H >> 7
    L = ((H & 0x7F) << 16) | c0
    h1f = (H1 + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0
    lf = (L | 0x4B000000).to(tl.float32, bitcast=True) - 8388608.0
    return tl.fma(h1f, 8388608.0, lf) * 256.0


@triton.jit
def _sf(T_hi, T_lo, C64: tl.constexpr):
    """RN(S) as fp32: through int64 (C64; faster on H100, _s_to_f32 +6% there) or
    _s_to_f32 (A6000 -13%, PRO -8%). Same value, so the choice is per GPU and never changes bits."""
    if C64:
        return ((T_hi.to(tl.int64) << 24) + (T_lo.to(tl.int64) << 8)).to(tl.float32)
    else:
        return _s_to_f32(T_hi, T_lo)


@triton.jit
def _tile(M, N, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM); num_n = tl.cdiv(N, BN)
    group = GROUP_M * num_n
    gid = pid // group; first_m = gid * GROUP_M
    gsize = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % gsize; pid_n = (pid % group) // gsize
    return pid_m * BM + tl.arange(0, BM), pid_n * BN + tl.arange(0, BN)


@triton.jit
def _bal_fly_kernel(x_ptr, w_ptr, y_ptr, bias_ptr, M, N, K, s_xm, s_xk, s_wn, s_wk, s_ym, s_yn,
                    HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr, C64: tl.constexpr = False):
    rm, rn = _tile(M, N, BM, BN, GROUP_M)
    rk = tl.arange(0, 128)
    rm64 = rm.to(tl.int64); rn64 = rn.to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, 128):
        kk = k0 + rk
        x = tl.load(x_ptr + rm64[:, None] * s_xm + kk[None, :] * s_xk, mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rn64[:, None] * s_wn + kk[None, :] * s_wk, mask=(rn[:, None] < N) & (kk[None, :] < K), other=0.0)
        xh, xm, xl, ea = _bal_slices(x, 1)
        wh, wm, wl, eb = _bal_slices(w, 1)
        T_hi, T_lo = _fold(xh, xm, xl, tl.trans(wh), tl.trans(wm), tl.trans(wl),
                           tl.zeros((BM, BN), dtype=tl.int32), tl.zeros((BM, BN), dtype=tl.int32))
        acc += _sf(T_hi, T_lo, C64) * _pow2(ea + tl.trans(eb) - 42)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + rm64[:, None] * s_ym + rn64[None, :] * s_yn, acc.to(y_ptr.dtype.element_ty),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _bal_slice_kernel(x_ptr, h_ptr, m_ptr, l_ptr, e_ptr, R, K, s_xr, s_xk, NB, BR: tl.constexpr):
    pid_r = tl.program_id(0); b = tl.program_id(1)
    rr = pid_r * BR + tl.arange(0, BR); kk = b * 128 + tl.arange(0, 128)
    msk = (rr[:, None] < R) & (kk[None, :] < K)
    x = tl.load(x_ptr + rr[:, None].to(tl.int64) * s_xr + kk[None, :] * s_xk, mask=msk, other=0.0)
    h, md, lo, e = _bal_slices(x, 1)
    off = rr[:, None].to(tl.int64) * K + kk[None, :]
    tl.store(h_ptr + off, h, mask=msk); tl.store(m_ptr + off, md, mask=msk); tl.store(l_ptr + off, lo, mask=msk)
    tl.store(e_ptr + rr[:, None].to(tl.int64) * NB + b + tl.zeros((BR, 1), tl.int64), e, mask=rr[:, None] < R)


@triton.jit
def _bal_slice_pack_kernel(x_ptr, xp_ptr, eT_ptr, M, K, s_xr, s_xk, NB, Mpad, RT):
    """_bal_slice_kernel (the same _bal_slices digits and block exponent of each row) for one 16-row tile and one 128-block,
    stored in the fragment order of the HIP decode kernel (xa_hip): xp[((b RT + rt) 3 + plane) 2048 + (g 16 + r) 32 + j] holds
    row 16 rt + r, k = 128 b + 32 g + j; eT[b Mpad + row] the exponent. Rows >= M are zero digits with exponent 0."""
    rt = tl.program_id(0); b = tl.program_id(1)
    r16 = tl.arange(0, 16); kk = tl.arange(0, 128)
    rr = rt * 16 + r16
    msk = (rr[:, None] < M) & ((b * 128 + kk)[None, :] < K)
    x = tl.load(x_ptr + rr[:, None].to(tl.int64) * s_xr + (b * 128 + kk)[None, :] * s_xk, mask=msk, other=0.0)
    h, md, lo, e = _bal_slices(x, 1)
    base = ((b * RT + rt) * 3).to(tl.int64) * 2048
    off = (kk // 32)[None, :] * 512 + r16[:, None] * 32 + (kk % 32)[None, :]
    tl.store(xp_ptr + base + off, h); tl.store(xp_ptr + base + 2048 + off, md); tl.store(xp_ptr + base + 4096 + off, lo)
    tl.store(eT_ptr + b * Mpad + rr[:, None] + tl.zeros((16, 1), tl.int32), e)


@triton.jit
def _cell_fold(tot, pr, c, j, TREE: tl.constexpr):
    """add grid cell j (already rounded, as fp32) into the running total: cell order (TREE False) or, with
    SGLANG_DET_TP_KGRID_TREE, the pairwise tree (c0 + c1) + (c2 + c3) for up to four cells per rank"""
    if TREE:
        pr = tl.where((j % 2) == 0, c, pr + c)
        tot = tl.where(j == 1, pr, tl.where(j == 3, tot + pr, tot))
    else:
        tot = tot + c
    return tot, pr


@triton.jit
def _bal_pre_kernel(ah, am, al, ae, bh, bm, bl, be, y_ptr, bias_ptr, M, N, K, NB, s_ym, s_yn,
                    HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr, C64: tl.constexpr = False, CELL: tl.constexpr = 0, STACK: tl.constexpr = False, s_yc=0, TREE: tl.constexpr = False):
    rm, rn = _tile(M, N, BM, BN, GROUP_M)
    rk = tl.arange(0, 128)
    rm64 = rm.to(tl.int64); rn64 = rn.to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    tot = tl.zeros((BM, BN), dtype=tl.float32)
    pr = tl.zeros_like(tot)
    for b in range(0, NB):
        kk = b * 128 + rk
        ma = (rm[:, None] < M) & (kk[None, :] < K); mb = (rn[:, None] < N) & (kk[None, :] < K)
        oa = rm64[:, None] * K + kk[None, :]; ob = rn64[:, None] * K + kk[None, :]
        xh = tl.load(ah + oa, mask=ma, other=0); xm = tl.load(am + oa, mask=ma, other=0); xl = tl.load(al + oa, mask=ma, other=0)
        wh = tl.trans(tl.load(bh + ob, mask=mb, other=0)); wm = tl.trans(tl.load(bm + ob, mask=mb, other=0))
        wl = tl.trans(tl.load(bl + ob, mask=mb, other=0))
        T_hi, T_lo = _fold(xh, xm, xl, wh, wm, wl, tl.zeros((BM, BN), dtype=tl.int32), tl.zeros((BM, BN), dtype=tl.int32))
        ea = tl.load(ae + rm64 * NB + b, mask=rm < M, other=0); eb = tl.load(be + rn64 * NB + b, mask=rn < N, other=0)
        acc += _sf(T_hi, T_lo, C64) * _pow2(ea[:, None] + eb[None, :] - 42)
        if CELL > 0:
            if (b + 1) % CELL == 0:
                if STACK:
                    tl.store(y_ptr + (b // CELL) * s_yc + rm64[:, None] * s_ym + rn64[None, :] * s_yn,
                             acc.to(y_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))
                else:
                    tot, pr = _cell_fold(tot, pr, acc.to(y_ptr.dtype.element_ty).to(tl.float32), b // CELL, TREE)
                acc = tl.zeros((BM, BN), dtype=tl.float32)
    if CELL > 0:
        acc = tot
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    if not STACK:
        tl.store(y_ptr + rm64[:, None] * s_ym + rn64[None, :] * s_yn, acc.to(y_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _fold(xh, xm, xl, wh, wm, wl, T_hi, T_lo):
    """Add one K sub-block of the eight products into two exact int32 accumulators:
    T_hi = (hh << 8) + hm + mh (|T_hi| <= 2^27 + 2^21), T_lo = ((hl + mm + lh) << 8) + ml + lm (|T_lo| <= 2^30 + 2^22),
    since |hi| <= 64 and |mid|, |lo| <= 128. Then S = (T_hi << 24) + (T_lo << 8) = t4 2^32 + t3 2^24 + t2 2^16 + t1 2^8."""
    hh = tl.dot(xh, wh, out_dtype=tl.int32)
    T_hi = T_hi + (hh << 8)
    T_hi = tl.dot(xh, wm, T_hi, out_dtype=tl.int32)
    T_hi = tl.dot(xm, wh, T_hi, out_dtype=tl.int32)
    t2 = tl.dot(xh, wl, out_dtype=tl.int32)
    t2 = tl.dot(xm, wm, t2, out_dtype=tl.int32)
    t2 = tl.dot(xl, wh, t2, out_dtype=tl.int32)
    T_lo = T_lo + (t2 << 8)
    T_lo = tl.dot(xm, wl, T_lo, out_dtype=tl.int32)
    T_lo = tl.dot(xl, wm, T_lo, out_dtype=tl.int32)
    return T_hi, T_lo


@triton.jit
def _bal_pre2_kernel(ah, am, al, ae, bh, bm, bl, be, y_ptr, bias_ptr, M, N, K, NB, s_ym, s_yn,
                     HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     GROUP_M: tl.constexpr, C64: tl.constexpr = False, CELL: tl.constexpr = 0, STACK: tl.constexpr = False, s_yc=0, TREE: tl.constexpr = False):
    """Pre-sliced operands, two folded accumulators, each 128-block walked in sub-blocks of BK (exact integer sums)."""
    rm, rn = _tile(M, N, BM, BN, GROUP_M)
    rk = tl.arange(0, BK)
    rm64 = rm.to(tl.int64); rn64 = rn.to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    tot = tl.zeros((BM, BN), dtype=tl.float32)
    pr = tl.zeros_like(tot)
    for b in range(0, NB):
        T_hi = tl.zeros((BM, BN), dtype=tl.int32); T_lo = tl.zeros((BM, BN), dtype=tl.int32)
        for s in tl.static_range(0, 128, BK):
            kk = b * 128 + s + rk
            ma = (rm[:, None] < M) & (kk[None, :] < K); mb = (rn[:, None] < N) & (kk[None, :] < K)
            oa = rm64[:, None] * K + kk[None, :]; ob = rn64[:, None] * K + kk[None, :]
            xh = tl.load(ah + oa, mask=ma, other=0); xm = tl.load(am + oa, mask=ma, other=0); xl = tl.load(al + oa, mask=ma, other=0)
            wh = tl.trans(tl.load(bh + ob, mask=mb, other=0)); wm = tl.trans(tl.load(bm + ob, mask=mb, other=0))
            wl = tl.trans(tl.load(bl + ob, mask=mb, other=0))
            T_hi, T_lo = _fold(xh, xm, xl, wh, wm, wl, T_hi, T_lo)
        ea = tl.load(ae + rm64 * NB + b, mask=rm < M, other=0); eb = tl.load(be + rn64 * NB + b, mask=rn < N, other=0)
        acc += _sf(T_hi, T_lo, C64) * _pow2(ea[:, None] + eb[None, :] - 42)
        if CELL > 0:
            if (b + 1) % CELL == 0:
                if STACK:
                    tl.store(y_ptr + (b // CELL) * s_yc + rm64[:, None] * s_ym + rn64[None, :] * s_yn,
                             acc.to(y_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))
                else:
                    tot, pr = _cell_fold(tot, pr, acc.to(y_ptr.dtype.element_ty).to(tl.float32), b // CELL, TREE)
                acc = tl.zeros((BM, BN), dtype=tl.float32)
    if CELL > 0:
        acc = tot
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    if not STACK:
        tl.store(y_ptr + rm64[:, None] * s_ym + rn64[None, :] * s_yn, acc.to(y_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _bal_pre2t_kernel(ah, am, al, ae, bh, bm, bl, be, y_ptr, bias_ptr, M, N, K, NB, s_ym, s_yn,
                      HAS_BIAS: tl.constexpr, BW: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, C64: tl.constexpr = False, CELL: tl.constexpr = 0, STACK: tl.constexpr = False, s_yc=0, TREE: tl.constexpr = False):
    """pre2 with the operands swapped (y^T = W x^T): weight rows on the 64-row side of the MMA, tokens on the narrow side,
    so Hopper runs wgmma at verify-sized M (Triton emits wgmma only for tiles of >= 64 rows).
    Each output element gets the same exact integer sums (the eight products of _fold, transposed), the same RN
    conversion, power-of-two scale and fp32 accumulation in increasing k as _bal_pre2_kernel: same bits
    (H100: every tiling at M 4..64 on the Qwen3.5-4B shapes bit-equal)."""
    pid = tl.program_id(0)
    num_t = tl.cdiv(M, BT)
    pid_w = pid // num_t; pid_t = pid % num_t
    rn = pid_w * BW + tl.arange(0, BW)
    rm = pid_t * BT + tl.arange(0, BT)
    rk = tl.arange(0, BK)
    rm64 = rm.to(tl.int64); rn64 = rn.to(tl.int64)
    acc = tl.zeros((BW, BT), dtype=tl.float32)
    tot = tl.zeros((BW, BT), dtype=tl.float32)
    pr = tl.zeros_like(tot)
    for b in range(0, NB):
        T_hi = tl.zeros((BW, BT), dtype=tl.int32); T_lo = tl.zeros((BW, BT), dtype=tl.int32)
        for s in tl.static_range(0, 128, BK):
            kk = b * 128 + s + rk
            mw = (rn[:, None] < N) & (kk[None, :] < K); mx = (rm[:, None] < M) & (kk[None, :] < K)
            ow = rn64[:, None] * K + kk[None, :]; ox = rm64[:, None] * K + kk[None, :]
            wh = tl.load(bh + ow, mask=mw, other=0); wm = tl.load(bm + ow, mask=mw, other=0); wl = tl.load(bl + ow, mask=mw, other=0)
            xh = tl.trans(tl.load(ah + ox, mask=mx, other=0)); xm = tl.trans(tl.load(am + ox, mask=mx, other=0))
            xl = tl.trans(tl.load(al + ox, mask=mx, other=0))
            T_hi, T_lo = _fold(wh, wm, wl, xh, xm, xl, T_hi, T_lo)
        ea = tl.load(ae + rm64 * NB + b, mask=rm < M, other=0); eb = tl.load(be + rn64 * NB + b, mask=rn < N, other=0)
        acc += _sf(T_hi, T_lo, C64) * _pow2(ea[None, :] + eb[:, None] - 42)
        if CELL > 0:
            if (b + 1) % CELL == 0:
                if STACK:
                    tl.store(y_ptr + (b // CELL) * s_yc + rm64[None, :] * s_ym + rn64[:, None] * s_yn,
                             acc.to(y_ptr.dtype.element_ty), mask=(rn[:, None] < N) & (rm[None, :] < M))
                else:
                    tot, pr = _cell_fold(tot, pr, acc.to(y_ptr.dtype.element_ty).to(tl.float32), b // CELL, TREE)
                acc = tl.zeros((BW, BT), dtype=tl.float32)
    if CELL > 0:
        acc = tot
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[:, None]
    if not STACK:
        tl.store(y_ptr + rm64[None, :] * s_ym + rn64[:, None] * s_yn, acc.to(y_ptr.dtype.element_ty),
                 mask=(rn[:, None] < N) & (rm[None, :] < M))


@triton.jit
def _bal_hpre_kernel(ah, am, al, ae, w_ptr, be, y_ptr, bias_ptr, M, N, K, NB, s_wn, s_wk, s_ym, s_yn,
                     HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr, C64: tl.constexpr = False, CELL: tl.constexpr = 0, STACK: tl.constexpr = False, s_yc=0, TREE: tl.constexpr = False):
    """Decode-sized M: pre-sliced activations; the bf16 weight (2 bytes/param) is sliced in registers with its block
    exponents precomputed at registration (no max reduction in the GEMM)."""
    rm, rn = _tile(M, N, BM, BN, GROUP_M)
    rk = tl.arange(0, 128)
    rm64 = rm.to(tl.int64); rn64 = rn.to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    tot = tl.zeros((BM, BN), dtype=tl.float32)
    pr = tl.zeros_like(tot)
    for b in range(0, NB):
        kk = b * 128 + rk
        ma = (rm[:, None] < M) & (kk[None, :] < K); mb = (rn[:, None] < N) & (kk[None, :] < K)
        oa = rm64[:, None] * K + kk[None, :]
        xh = tl.load(ah + oa, mask=ma, other=0); xm = tl.load(am + oa, mask=ma, other=0); xl = tl.load(al + oa, mask=ma, other=0)
        w = tl.load(w_ptr + rn64[:, None] * s_wn + kk[None, :] * s_wk, mask=mb, other=0.0).to(tl.float32)
        eb = tl.load(be + rn64 * NB + b, mask=rn < N, other=0)
        q = (w * _pow2(21 - eb)[:, None]).to(tl.int32)
        hi, mid, lo = _digits(q)
        T_hi = tl.zeros((BM, BN), dtype=tl.int32); T_lo = tl.zeros((BM, BN), dtype=tl.int32)
        T_hi, T_lo = _fold(xh, xm, xl, tl.trans(hi), tl.trans(mid), tl.trans(lo),
                           T_hi, T_lo)
        ea = tl.load(ae + rm64 * NB + b, mask=rm < M, other=0)
        acc += _sf(T_hi, T_lo, C64) * _pow2(ea[:, None] + eb[None, :] - 42)
        if CELL > 0:
            if (b + 1) % CELL == 0:
                if STACK:
                    tl.store(y_ptr + (b // CELL) * s_yc + rm64[:, None] * s_ym + rn64[None, :] * s_yn,
                             acc.to(y_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))
                else:
                    tot, pr = _cell_fold(tot, pr, acc.to(y_ptr.dtype.element_ty).to(tl.float32), b // CELL, TREE)
                acc = tl.zeros((BM, BN), dtype=tl.float32)
    if CELL > 0:
        acc = tot
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    if not STACK:
        tl.store(y_ptr + rm64[:, None] * s_ym + rn64[None, :] * s_yn, acc.to(y_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _bal_hpre2_kernel(ah, am, al, ae, w_ptr, be, y_ptr, bias_ptr, M, N, K, NB, s_wn, s_wk, s_ym, s_yn,
                      HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      GROUP_M: tl.constexpr, C64: tl.constexpr = False, CELL: tl.constexpr = 0, STACK: tl.constexpr = False, s_yc=0, TREE: tl.constexpr = False):
    """_bal_pre2_kernel with the weight read as bf16 and sliced in registers (as _bal_hpre_kernel) with its registered
    block exponent: digit for digit what _bal_slice_kernel stores in the planes, so the same exact integer sums, the
    same RN conversion, scale and fp32 accumulation in increasing k: same bits (SGLANG_DET_XA_WMODE=bf16)."""
    rm, rn = _tile(M, N, BM, BN, GROUP_M)
    rk = tl.arange(0, BK)
    rm64 = rm.to(tl.int64); rn64 = rn.to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    tot = tl.zeros((BM, BN), dtype=tl.float32)
    pr = tl.zeros_like(tot)
    for b in range(0, NB):
        eb = tl.load(be + rn64 * NB + b, mask=rn < N, other=0)
        sc = _pow2(21 - eb)[:, None]
        T_hi = tl.zeros((BM, BN), dtype=tl.int32); T_lo = tl.zeros((BM, BN), dtype=tl.int32)
        for s in tl.static_range(0, 128, BK):
            kk = b * 128 + s + rk
            ma = (rm[:, None] < M) & (kk[None, :] < K); mb = (rn[:, None] < N) & (kk[None, :] < K)
            oa = rm64[:, None] * K + kk[None, :]
            xh = tl.load(ah + oa, mask=ma, other=0); xm = tl.load(am + oa, mask=ma, other=0); xl = tl.load(al + oa, mask=ma, other=0)
            w = tl.load(w_ptr + rn64[:, None] * s_wn + kk[None, :] * s_wk, mask=mb, other=0.0).to(tl.float32)
            q = (w * sc).to(tl.int32)
            hi, mid, lo = _digits(q)
            T_hi, T_lo = _fold(xh, xm, xl, tl.trans(hi), tl.trans(mid), tl.trans(lo),
                               T_hi, T_lo)
        ea = tl.load(ae + rm64 * NB + b, mask=rm < M, other=0)
        acc += _sf(T_hi, T_lo, C64) * _pow2(ea[:, None] + eb[None, :] - 42)
        if CELL > 0:
            if (b + 1) % CELL == 0:
                if STACK:
                    tl.store(y_ptr + (b // CELL) * s_yc + rm64[:, None] * s_ym + rn64[None, :] * s_yn,
                             acc.to(y_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))
                else:
                    tot, pr = _cell_fold(tot, pr, acc.to(y_ptr.dtype.element_ty).to(tl.float32), b // CELL, TREE)
                acc = tl.zeros((BM, BN), dtype=tl.float32)
    if CELL > 0:
        acc = tot
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    if not STACK:
        tl.store(y_ptr + rm64[:, None] * s_ym + rn64[None, :] * s_yn, acc.to(y_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _bal_exp_kernel(x_ptr, e_ptr, R, K, s_xr, s_xk, NB, BR: tl.constexpr):
    """Block exponents only (the e of _bal_slice_kernel, same code): the bf16 weight mode keeps these, not the planes."""
    pid_r = tl.program_id(0); b = tl.program_id(1)
    rr = pid_r * BR + tl.arange(0, BR); kk = b * 128 + tl.arange(0, 128)
    msk = (rr[:, None] < R) & (kk[None, :] < K)
    x = tl.load(x_ptr + rr[:, None].to(tl.int64) * s_xr + kk[None, :] * s_xk, mask=msk, other=0.0)
    h, md, lo, e = _bal_slices(x, 1)
    tl.store(e_ptr + rr[:, None].to(tl.int64) * NB + b + tl.zeros((BR, 1), tl.int64), e, mask=rr[:, None] < R)


# ---- ordered split-K (decode-sized M, small N): phase 1 computes every block's exact fp32 term T_b in parallel, phase 2
# adds them per output in increasing b from 0 (then the bias): the same fp32 additions as the single-pass kernels.
@triton.jit
def _sk_terms_kernel(ah, am, al, ae, bh, bm, bl, be, ws_ptr, M, N, K, NB,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, C64: tl.constexpr = False):
    pid_t = tl.program_id(0); b = tl.program_id(1)
    num_n = tl.cdiv(N, BN)
    pid_m = pid_t // num_n; pid_n = pid_t % num_n
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    rm64 = rm.to(tl.int64); rn64 = rn.to(tl.int64)
    T_hi = tl.zeros((BM, BN), dtype=tl.int32); T_lo = tl.zeros((BM, BN), dtype=tl.int32)
    for s in tl.static_range(0, 128, BK):
        kk = b * 128 + s + rk
        ma = (rm[:, None] < M) & (kk[None, :] < K); mb = (rn[:, None] < N) & (kk[None, :] < K)
        oa = rm64[:, None] * K + kk[None, :]; ob = rn64[:, None] * K + kk[None, :]
        xh = tl.load(ah + oa, mask=ma, other=0); xm = tl.load(am + oa, mask=ma, other=0); xl = tl.load(al + oa, mask=ma, other=0)
        wh = tl.trans(tl.load(bh + ob, mask=mb, other=0)); wm = tl.trans(tl.load(bm + ob, mask=mb, other=0))
        wl = tl.trans(tl.load(bl + ob, mask=mb, other=0))
        T_hi, T_lo = _fold(xh, xm, xl, wh, wm, wl, T_hi, T_lo)
    ea = tl.load(ae + rm64 * NB + b, mask=rm < M, other=0); eb = tl.load(be + rn64 * NB + b, mask=rn < N, other=0)
    t = _sf(T_hi, T_lo, C64) * _pow2(ea[:, None] + eb[None, :] - 42)
    tl.store(ws_ptr + (b * M + rm64[:, None]) * N + rn64[None, :], t, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _sk_sum_kernel(ws_ptr, y_ptr, bias_ptr, M, N, NB: tl.constexpr, s_ym, s_yn, HAS_BIAS: tl.constexpr,
                   BLOCK: tl.constexpr, CELL: tl.constexpr = 0, STACK: tl.constexpr = False, s_yc=0, TREE: tl.constexpr = False):
    """Ordered sum of the NB per-block partials (b = 0, 1, ...; the add order is the numerics). NB is a constexpr so
    the loop unrolls and every partial's load is issued before the chain (bit-equal to the
    runtime loop, 2.5-4.5x faster)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i // N; n = i % N
    ok = i < M * N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    tot = tl.zeros((BLOCK,), dtype=tl.float32)
    pr = tl.zeros_like(tot)
    for b in tl.static_range(0, NB):
        acc += tl.load(ws_ptr + b * M * N + i, mask=ok, other=0.0)
        if CELL > 0:
            if (b + 1) % CELL == 0:
                if STACK:
                    tl.store(y_ptr + (b // CELL) * s_yc + m.to(tl.int64) * s_ym + n * s_yn, acc.to(y_ptr.dtype.element_ty), mask=ok)
                else:
                    tot, pr = _cell_fold(tot, pr, acc.to(y_ptr.dtype.element_ty).to(tl.float32), b // CELL, TREE)
                acc = tl.zeros((BLOCK,), dtype=tl.float32)
    if CELL > 0:
        acc = tot
    if HAS_BIAS:
        acc += tl.load(bias_ptr + n, mask=ok, other=0.0).to(tl.float32)
    if not STACK:
        tl.store(y_ptr + m.to(tl.int64) * s_ym + n * s_yn, acc.to(y_ptr.dtype.element_ty), mask=ok)



def _alloc_planes(R, K, device):
    h = torch.empty((R, K), device=device, dtype=torch.int8)
    return h, torch.empty_like(h), torch.empty_like(h), torch.empty((R, triton.cdiv(K, 128)), device=device, dtype=torch.int32)


def _exp_into(t, e):
    """Block exponents of the rows of t [R, K] into e [R, cdiv(K, 128)] (bf16 weight mode)."""
    R, K = t.shape
    NB = triton.cdiv(K, 128)
    if R > 0:
        _bal_exp_kernel[(triton.cdiv(R, 32), NB)](t, e, R, K, t.stride(0), t.stride(1), NB, BR=32, num_warps=4, enable_fp_fusion=False)


def _slice_into(t, h, m, l, e):
    """Digit planes of the rows of t [R, K] (any strides) into preallocated contiguous buffers."""
    R, K = t.shape
    NB = triton.cdiv(K, 128)
    if R > 0:
        _bal_slice_kernel[(triton.cdiv(R, 32), NB)](t, h, m, l, e, R, K, t.stride(0), t.stride(1), NB, BR=32, num_warps=4, enable_fp_fusion=False)


# ---------------------------------------------------------------- launch configurations (speed only; bits unchanged)
_ARCH = {}


def _arch(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _ARCH:
        _ARCH[idx] = torch.cuda.get_device_capability(idx)
    return _ARCH[idx]


# Per GPU: ascending M limits -> (kernel, (BM, BN, BK, num_warps, num_stages)); kernel in pre / pre2 / hpre (BK only
# used by pre2). Tuned on the Qwen3.5-4B shapes; every kernel and config
# computes the same bits, so this table only changes speed.
_INF = 1 << 62
_DISPATCH = {
    # H100, M > 128: pre2 BM 128 / BN 64 / BK 128, 8 warps, 3 stages (M 8192: best for every
    # Qwen3.5-4B shape, 681 -> 565 ms per forward; -6..10% at M 256..4096; all bit-equal)
    # H100, M <= 16: split-K when N <= _SK_MAX_N, else pre2 BN 32 / BK 128 (-15% summed
    # over qkv / gate_up / gdn_in, -26% lm_head, all configs bit-equal)
    # split-K phase 1 BN 64 / 2 warps (summed over o/out_proj, down, in_proj_ba per step: M 4
    # 2.12 -> 1.79 ms, M 16 2.03 -> 1.96 ms; 132 tilings, all bit-equal: each 128-K block term is exact, sum order fixed)
    # H100, 128 < M <= 192 (rollout prefill chunks): pre2 32x64x128, 2 stages (one forward of the
    # Qwen3.5-4B linear layers without lm_head / in_proj_ba: M 192 30.4 -> 26.0 ms; M 256 stays on 128x64; all bit-equal)
    (9, 0): ((16, "sk", (16, 64, 128, 2, 0)), (16, "pre2", (16, 32, 128, 4, 3)), (48, "pre2", (16, 64, 128, 4, 3)),
             (128, "pre2", (32, 64, 128, 4, 3)), (192, "pre2", (32, 64, 128, 4, 2)), (_INF, "pre2", (128, 64, 128, 8, 3))),
    # RTX PRO 6000, 48 < M <= 256 (MTP verify at concurrency 16 = 64 rows, larger rollout batches): smaller tiles fill the
    # 188 SMs (one forward of the Qwen3.5-4B linear layers: M 64 32.0 -> 19.1 ms, M 96 38.0 ->
    # 22.1, M 128 38.2 -> 25.3, M 256 51.0 -> 41.8; every config bit-equal); the N 64 projection: see _choose
    (12, 0): ((16, "hpre", (16, 32, 0, 4, 2)), (48, "pre2", (16, 64, 128, 4, 2)), (64, "pre2", (16, 64, 128, 4, 3)),
              (96, "pre2", (32, 64, 128, 4, 2)), (256, "pre2", (64, 32, 128, 4, 2)), (_INF, "pre2", (64, 128, 64, 8, 2))),
    # A6000: hpre BM 16 / BN 32 up to M 64 (summed over Qwen3.5-4B calls per step: -12% at
    # M 48, -18% at M 24/36 vs BM 32 / BN 64; all configs bit-equal)
    # A6000, 48 < M <= 256 (MTP verify at concurrency 16, larger rollout batches): pre2 32x64x128
    # (one forward of the linear layers: M 64 40.4 -> 32.9 ms, M 96 66.7 -> 44.2, M 128 68.7 -> 51.1, M 256 101.6 -> 91.5;
    # all bit-equal); the N 64 projection: see _choose
    (8, 6): ((48, "hpre", (16, 32, 0, 4, 2)), (256, "pre2", (32, 64, 128, 4, 2)), (_INF, "pre2", (64, 128, 64, 8, 2))),
    # MI325X / MI300X (gfx942): M <= 64 runs on the HIP kernel (xa_hip.py) when the weight has digit planes; larger M on pre2
    # (Qwen3-8B projections at M 8192: 128x64x128, 8 warps is the best sum over qkv / o / gate_up / down,
    # 1186 -> ~1000 ms per forward of the linear layers; every config bit-equal)
    (9, 4): ((64, "pre2", (16, 64, 128, 4, 2)), (256, "pre2", (32, 64, 128, 4, 2)), (_INF, "pre2", (128, 64, 128, 8, 2))),
}
_DEFAULT = (12, 0)


_SK_MAX_N = 4096   # split-K pays its workspace only when the N tiles alone leave the GPU idle

# H100: hand-written wgmma kernel (xa_wgmma.py, SGLANG_DET_XA_WGMMA=1) where it measured faster than the Triton
# dispatch inside CUDA graphs with rotated DRAM-resident weights (v6, 98 bit tests equal):
# o / out_proj and down (N 2560) at 17..48 rows -13..25%, down at 49..64 -9%; qkv (N 8192) at 33..64 rows -4..15%;
# gate_up (N 18432) at <= 8 rows -10%; lm_head at 17..24 rows -20%. Bits unchanged everywhere.
_WG = os.environ.get("SGLANG_DET_XA_WGMMA", "0") == "1"


# H100, Qwen3-8B o (4096 x 4096) and down (4096 x 12288): no wgmma where its token tiling needs 3 tiles (17..24 rows: 3 x 8,
# 33..48 rows: 3 x 16). The wgmma kernel reads the weight once per token tile; these planes (50 / 151 MB) do not stay in the
# 50 MB L2 as the Qwen3.5-4B ones (31 MB) do. CUDA graphs, rotated weight copies, interleaved re-timing: o M 20 / 24 / 40 / 48
# 0.037 / 0.038 / 0.047 / 0.047 -> 0.030 / 0.031 / 0.040 / 0.041 ms; down 0.099 / 0.100 / 0.125 / 0.126 -> 0.080 / 0.080 / 0.110 / 0.112
# (the _Q8_H100 pre2 entries); wgmma stays at 25..32 rows (o 0.026 vs 0.031) and for down at 49..64. All bit-equal.
_WG_OFF = {(4096, 4096): ((16, 24), (32, 48)), (4096, 12288): ((16, 24), (32, 48))}


def _wg_tile(M, N, K):
    """token tile of the wgmma kernel for this GEMM, or 0 (Triton dispatch)"""
    if K % 256:
        return 0
    for lo, hi in _WG_OFF.get((N, K), ()):
        if lo < M <= hi:
            return 0
    if 256 < N <= 4096:
        if 16 < M <= 24:
            return 8
        if 24 < M <= 48:
            return 16
        if 48 < M <= 64 and K >= 8192:
            return 32
        return 0
    if N == 8192 and 32 < M <= 64:
        return 48 if M <= 48 else 64
    if 12288 < N < 65536 and M <= 8:
        return 8
    if N >= 65536 and 16 < M <= 24:
        return 32
    return 0


# H100, Qwen3-8B projections (N, K) -> ascending (M limit, kernel, config); kernel None = keep the dispatch below.
# Timed on the H100 (CUDA graphs, rotated DRAM-resident weights, every config bit-equal to the previous
# dispatch); only entries >= 3% faster than that dispatch: one forward of the linear layers M 1 -14%, M 16 -15%,
# M 24..32 -16..20%, M 48 -10%, M 64 -14%.
# CUDA graphs, rotated weight copies, interleaved re-timing: gate_up at 17..48 rows pre2t
# 64 x 32 (M 20 / 24 / 40: 0.132 / 0.137 / 0.184 -> 0.107 / 0.108 / 0.174 ms; 25..32 already ran it); 97..128 rows o pre2
# 32 x 64 (M 128 0.089 -> 0.062), down 32 x 64 / 4 stages (0.267 -> 0.186), gate_up 128 x 64 / 8 warps (0.349 -> 0.288).
# One forward of the linear layers: M 20 12.2 -> ~10.0 ms, M 24 12.0 -> ~10.0, M 40 15.8 -> ~14.6, M 128 30.9 -> ~24.6. All bit-equal.
_Q8_H100 = {
    (6144, 4096): ((4, None, None), (8, "pre2", (16, 32, 128, 4, 3)), (16, None, None), (32, "pre2", (16, 32, 128, 4, 3)),
                   (64, "pre2", (16, 64, 128, 4, 3))),
    (4096, 4096): ((1, "pre2", (16, 32, 128, 4, 3)), (4, None, None), (16, "pre2", (16, 32, 128, 4, 3)),
                   (32, "pre2", (16, 64, 128, 4, 3)), (48, "pre2", (16, 32, 128, 4, 3)), (64, "pre2", (16, 64, 128, 4, 3)),
                   (96, None, None), (128, "pre2", (32, 64, 128, 4, 3))),
    (24576, 4096): ((1, "pre2", (16, 64, 128, 4, 3)), (16, "pre2", (16, 64, 128, 4, 2)), (48, "pre2t", (64, 32, 128, 4, 2)),
                    (96, None, None), (128, "pre2", (128, 64, 128, 8, 4))),
    (4096, 12288): ((1, "sk", (16, 64, 128, 4, 0)), (8, None, None), (16, "pre2", (16, 32, 128, 4, 3)),
                    (32, "pre2", (16, 64, 128, 4, 3)), (48, "pre2", (16, 32, 128, 4, 3)), (64, "pre2", (16, 64, 128, 4, 3)),
                    (96, None, None), (128, "pre2", (32, 64, 128, 4, 4))),
    (151936, 4096): ((16, None, None), (24, "pre2", (32, 64, 128, 4, 3))),
}

# B200 (sm_100). Triton has no tcgen05 for int8 dots (3.7: every bal8 kernel compiles to
# mma.sync.s8), so from 17..49 rows up (per projection) the tcgen05 kind::i8 kernel (xa_tc05.py,
# SGLANG_DET_XA_TC05, default on) runs where it measured faster; below that, and with tc05 off, the tuned Triton tables.
# All timed on one B200 (CUDA graphs, weight copies rotated
# through >= 512 MB so every call reads DRAM, interleaved re-timing, every candidate compared bit for bit with the shipped
# dispatch on every copy; entries kept only when >= 3% faster).
# One forward of the linear layers (ms): Qwen3-8B M 1 10.6 -> 5.9 (Triton), M 48 15.4 -> 8.5, M 64 13.9 -> 8.6, M 128 23.8 -> 10.3,
# M 256 43.5 -> 17.0, M 1024 214 -> 60 (tc05); Qwen3.5-4B M 1 6.4 -> 3.2, M 48 8.7 -> 4.6, M 128 13.4 -> 6.5, M 1024 113 -> 32.
_TC05 = os.environ.get("SGLANG_DET_XA_TC05", "1") == "1"
# --- B200 tables
_Q_B200 = {
    (2560, 4096): ((16, 'sk', (16, 32, 128, 2, 0)), (32, 'sk', (32, 64, 128, 4, 0)), (48, 'pre2', (16, 64, 128, 4, 4)), (64, 'pre2', (16, 32, 128, 4, 3)), (96, 'pre2', (16, 64, 128, 4, 4)), (128, 'pre2', (16, 32, 128, 4, 3)),),   # 4b_o: M<=16 -58%, M<=32 -49%, M<=48 -41%, M<=64 -10%, M<=96 -21%, M<=128 -11%
    (2560, 9216): ((1, 'sk', (16, 128, 128, 4, 0)), (16, 'sk', (16, 32, 128, 2, 0)), (32, 'sk', (32, 64, 128, 2, 0)), (48, 'pre2', (16, 64, 128, 4, 4)), (64, 'pre2', (16, 32, 128, 4, 3)), (96, 'pre2', (16, 64, 128, 4, 3)), (128, 'pre2', (16, 32, 128, 4, 3)),),   # 4b_down: M<=1 -66%, M<=16 -65%, M<=32 -57%, M<=48 -43%, M<=64 -12%, M<=96 -20%, M<=128 -11%
    (4096, 4096): ((16, 'pre2', (16, 32, 128, 4, 4)), (32, 'pre2', (16, 64, 128, 4, 4)), (48, 'pre2', (16, 32, 128, 4, 3)), (64, None, None), (96, 'pre2', (16, 64, 128, 4, 3)), (128, 'pre2', (32, 64, 128, 4, 2)),),   # 8b_o: M<=16 -48%, M<=32 -41%, M<=48 -35%, M<=96 -7%, M<=128 -4%
    (4096, 12288): ((1, 'sk', (16, 128, 128, 4, 0)), (4, 'sk', (16, 128, 128, 2, 0)), (24, 'pre2', (16, 32, 128, 4, 4)), (32, 'pre2', (16, 64, 128, 4, 4)), (48, 'pre2', (16, 32, 128, 4, 3)), (64, None, None), (96, 'pre2', (16, 64, 128, 4, 3)), (128, 'pre2', (32, 64, 128, 4, 2)),),   # 8b_down: M<=1 -54%, M<=4 -53%, M<=24 -52%, M<=32 -45%, M<=48 -40%, M<=96 -9%, M<=128 -4%
    (6144, 4096): ((1, 'pre2', (16, 64, 128, 4, 4)), (8, 'pre2', (16, 32, 128, 4, 4)), (16, 'pre2', (16, 64, 128, 4, 4)), (32, 'pre2', (16, 32, 128, 4, 3)), (48, 'pre2', (16, 64, 128, 4, 4)), (96, None, None), (128, 'pre2', (64, 32, 64, 4, 3)),),   # 8b_qkv: M<=1 -41%, M<=8 -38%, M<=16 -40%, M<=32 -37%, M<=48 -30%, M<=128 -13%
    (8192, 2560): ((8, 'pre2', (16, 32, 128, 4, 4)), (16, 'pre2', (16, 64, 128, 4, 4)), (48, 'pre2', (16, 64, 128, 4, 3)), (64, 'pre2', (64, 32, 128, 4, 2)), (96, 'pre2', (32, 64, 64, 4, 3)),),   # 4b_qkv: M<=8 -38%, M<=16 -37%, M<=48 -30%, M<=64 -19%, M<=96 -8%
    (12288, 2560): ((1, 'pre2', (16, 32, 128, 4, 4)), (16, 'pre2', (16, 32, 128, 4, 3)), (32, 'pre2', (16, 64, 128, 4, 3)), (48, 'pre2t', (128, 16, 128, 4, 3)), (64, 'pre2', (64, 32, 64, 4, 3)),),   # 4b_gdn_in: M<=1 -30%, M<=16 -30%, M<=32 -18%, M<=48 -34%, M<=64 -4%
    (18432, 2560): ((1, 'pre2', (16, 64, 128, 4, 3)), (16, 'pre2', (16, 64, 128, 4, 4)), (32, 'pre2', (32, 64, 128, 4, 3)), (48, 'pre2', (16, 64, 128, 4, 3)), (64, 'pre2', (32, 64, 128, 4, 2)),),   # 4b_gate_up: M<=1 -24%, M<=16 -24%, M<=32 -39%, M<=48 -12%, M<=64 -14%
    (24576, 4096): ((8, 'pre2', (16, 64, 128, 4, 3)), (16, 'pre2t', (64, 16, 128, 4, 3)), (32, 'pre2', (32, 64, 64, 4, 3)), (48, 'pre2t', (128, 16, 128, 4, 3)), (64, 'pre2', (32, 64, 128, 4, 2)),),   # 8b_gate_up: M<=8 -37%, M<=16 -36%, M<=32 -18%, M<=48 -20%, M<=64 -9%
    (151936, 2560): ((1, 'pre2', (16, 32, 128, 4, 3)), (8, 'pre2', (16, 32, 128, 4, 4)), (16, 'pre2', (16, 32, 128, 4, 3)), (24, 'pre2t', (64, 32, 128, 4, 2)), (32, 'pre2', (32, 64, 128, 4, 3)), (48, 'pre2t', (128, 16, 128, 4, 2)), (64, 'pre2', (32, 64, 128, 4, 2)),),   # 4b_lm_head: M<=1 -34%, M<=8 -34%, M<=16 -33%, M<=24 -22%, M<=32 -21%, M<=48 -12%, M<=64 -12%
    (151936, 4096): ((1, 'pre2', (16, 32, 128, 4, 3)), (8, 'pre2', (16, 32, 128, 4, 4)), (16, 'pre2', (16, 32, 128, 4, 3)), (32, 'pre2', (32, 64, 128, 4, 3)), (48, 'pre2t', (64, 16, 128, 4, 3)), (64, 'pre2', (32, 64, 128, 4, 2)),),   # 8b_lm_head: M<=1 -34%, M<=8 -33%, M<=16 -33%, M<=32 -22%, M<=48 -10%, M<=64 -12%
}
_T5_B200 = {
    (2560, 4096): ((48, 96, (16, 2, 3, 1, 0)), (96, 128, (32, 2, 3, 1, 0)), (128, 1024, (48, 2, 3, 1, 0)), (1024, _INF, (64, 2, 3, 2, 0)),),   # 4b_o: 48<M<=96 -14%, 96<M<=128 -34%, 128<M<=1024 -74%, 1024<M<=_INF -71%
    (2560, 9216): ((48, 96, (16, 2, 3, 1, 0)), (96, 128, (32, 2, 3, 1, 0)), (128, 1024, (48, 2, 3, 1, 0)), (1024, _INF, (64, 2, 3, 2, 0)),),   # 4b_down: 48<M<=96 -20%, 96<M<=128 -37%, 128<M<=1024 -74%, 1024<M<=_INF -68%
    (4096, 4096): ((32, 64, (16, 2, 3, 1, 0)), (64, 128, (32, 2, 3, 1, 0)), (128, _INF, (64, 2, 3, 2, 0)),),   # 8b_o: 32<M<=64 -14%, 64<M<=128 -39%, 128<M<=_INF -71%
    (4096, 12288): ((32, 64, (16, 2, 3, 1, 0)), (64, 128, (32, 2, 3, 1, 0)), (128, 256, (64, 2, 3, 1, 1)), (256, 1024, (64, 2, 3, 2, 0)), (1024, 4096, (64, 2, 3, 1, 1)), (4096, _INF, (64, 2, 3, 2, 0)),),   # 8b_down: 32<M<=64 -21%, 64<M<=128 -46%, 128<M<=256 -64%, 256<M<=1024 -72%, 1024<M<=4096 -68%, 4096<M<=_INF -66%
    (6144, 4096): ((16, 48, (16, 2, 3, 1, 0)), (48, 96, (32, 2, 3, 1, 0)), (96, 256, (48, 2, 3, 1, 0)), (256, _INF, (64, 2, 3, 2, 0)),),   # 8b_qkv: 16<M<=48 -15%, 48<M<=96 -39%, 96<M<=256 -57%, 256<M<=_INF -72%
    (8192, 2560): ((16, 32, (16, 2, 3, 1, 0)), (32, 64, (32, 2, 3, 1, 0)), (64, 96, (48, 2, 3, 1, 0)), (96, _INF, (64, 2, 3, 2, 0)),),   # 4b_qkv: 16<M<=32 -8%, 32<M<=64 -33%, 64<M<=96 -55%, 96<M<=_INF -71%
    (12288, 2560): ((16, 32, (32, 2, 3, 1, 0)), (32, 48, (48, 2, 3, 1, 0)), (48, 64, (64, 2, 3, 2, 0)), (64, 96, (32, 2, 3, 1, 0)), (96, 128, (48, 2, 3, 1, 0)), (128, _INF, (64, 2, 3, 2, 0)),),   # 4b_gdn_in: 16<M<=32 -25%, 32<M<=48 -33%, 48<M<=64 -51%, 64<M<=96 -35%, 96<M<=128 -50%, 128<M<=_INF -71%
    (18432, 2560): ((16, 32, (32, 2, 3, 1, 0)), (32, 40, (48, 2, 3, 1, 0)), (40, 64, (64, 2, 3, 2, 0)), (64, 96, (48, 2, 3, 1, 0)), (96, _INF, (64, 2, 3, 2, 0)),),   # 4b_gate_up: 16<M<=32 -19%, 32<M<=40 -46%, 40<M<=64 -51%, 64<M<=96 -50%, 96<M<=_INF -71%
    (24576, 4096): ((16, 32, (32, 2, 3, 1, 0)), (32, 48, (48, 2, 3, 1, 0)), (48, 64, (64, 2, 3, 2, 0)), (64, 96, (48, 2, 3, 1, 0)), (96, _INF, (64, 2, 3, 2, 0)),),   # 8b_gate_up: 16<M<=32 -20%, 32<M<=48 -35%, 48<M<=64 -45%, 64<M<=96 -49%, 96<M<=_INF -73%
    (151936, 2560): ((16, 32, (32, 2, 3, 1, 0)), (32, 40, (64, 2, 3, 2, 0)), (40, 48, (48, 2, 3, 1, 0)), (48, 64, (64, 2, 3, 2, 0)), (64, 96, (48, 2, 3, 1, 0)), (96, _INF, (64, 2, 3, 2, 0)),),   # 4b_lm_head: 16<M<=32 -23%, 32<M<=40 -49%, 40<M<=48 -48%, 48<M<=64 -55%, 64<M<=96 -52%, 96<M<=_INF -70%
    (151936, 4096): ((16, 32, (32, 2, 3, 1, 0)), (32, 48, (48, 2, 3, 1, 0)), (48, 64, (64, 2, 3, 2, 0)), (64, 96, (48, 2, 3, 1, 0)), (96, _INF, (64, 2, 3, 2, 0)),),   # 8b_lm_head: 16<M<=32 -26%, 32<M<=48 -52%, 48<M<=64 -55%, 64<M<=96 -55%, 96<M<=_INF -70%
}
_T5_ROW_B200 = (
    # 8 < M <= 16: Triton (best single tc05 config +36%)
    # 16 < M <= 24: Triton (best single tc05 config +4%)
    # 24 < M <= 32: Triton (best single tc05 config +3%)
    (32, 40, (32, 2, 3, 1, 0)),   # sum over 11 shapes 15.08 ms vs Triton best 17.02 ms (-11%)
    (40, 48, (32, 2, 3, 1, 0)),   # sum over 11 shapes 15.13 ms vs Triton best 16.92 ms (-11%)
    (48, 64, (32, 2, 3, 1, 0)),   # sum over 11 shapes 15.20 ms vs Triton best 20.71 ms (-27%)
    (64, 96, (32, 2, 3, 1, 0)),   # sum over 11 shapes 17.39 ms vs Triton best 26.95 ms (-35%)
    (96, 128, (64, 2, 3, 2, 0)),   # sum over 11 shapes 19.20 ms vs Triton best 35.79 ms (-46%)
    (128, 256, (64, 2, 3, 2, 0)),   # sum over 11 shapes 27.13 ms vs Triton best 68.58 ms (-60%)
    (256, 1024, (64, 2, 3, 2, 0)),   # sum over 11 shapes 92.37 ms vs Triton best 327.76 ms (-72%)
    (1024, 4096, (64, 2, 3, 2, 0)),   # sum over 11 shapes 362.71 ms vs Triton best 1212.06 ms (-70%)
    (4096, _INF, (64, 2, 3, 2, 0)),   # sum over 11 shapes 802.57 ms vs Triton best 2416.36 ms (-67%)
)
_ROW_B200 = (
    (1, 'pre2', (16, 32, 128, 4, 4)),   # sum over 11 shapes 9.84 ms vs shipped 16.96 ms (-42%)
    (2, 'pre2', (16, 32, 128, 4, 4)),   # sum over 11 shapes 9.80 ms vs shipped 16.82 ms (-42%)
    (4, 'pre2', (16, 32, 128, 4, 4)),   # sum over 11 shapes 9.85 ms vs shipped 16.83 ms (-41%)
    (8, 'pre2', (16, 32, 128, 4, 4)),   # sum over 11 shapes 9.92 ms vs shipped 16.92 ms (-41%)
    (16, 'pre2', (16, 32, 128, 4, 4)),   # sum over 11 shapes 10.29 ms vs shipped 17.25 ms (-40%)
    (24, 'pre2t', (64, 16, 128, 4, 3)),   # sum over 11 shapes 14.15 ms vs shipped 20.54 ms (-31%)
    (32, 'pre2t', (64, 16, 128, 4, 3)),   # sum over 11 shapes 14.14 ms vs shipped 20.56 ms (-31%)
    (48, 'pre2t', (64, 16, 128, 4, 3)),   # sum over 11 shapes 17.92 ms vs shipped 24.19 ms (-26%)
    (64, 'pre2', (16, 64, 128, 4, 3)),   # sum over 11 shapes 22.40 ms vs shipped 22.39 ms (+0%)
    (96, 'pre2', (32, 64, 128, 4, 2)),   # sum over 11 shapes 28.56 ms vs shipped 28.56 ms (+0%)
    (128, 'pre2', (32, 64, 128, 4, 2)),   # sum over 11 shapes 36.76 ms vs shipped 37.22 ms (-1%)
)
_DISPATCH[(10, 0)] = _ROW_B200 + ((256, "pre2", (64, 32, 128, 4, 2)), (_INF, "pre2", (64, 128, 64, 8, 2)))   # M > 128: the PRO row (tc05 covers it)
# --- end B200 tables


def _choose_t5(M, cap, N, K):
    """tcgen05 config (bn, acc_stages, ab_stages, epi_wg, c64) for this GEMM on the B200, or None (Triton dispatch)"""
    if cap != (10, 0) or not _TC05:
        return None
    rng = _T5_B200.get((N, K))
    if rng is None:
        if N <= 256:    # narrow projections (in_proj_ba N 64): use smaller tiles for narrow projections
            return None
        rng = _T5_ROW_B200
    for lo, hi, cfg in rng:
        if lo < M <= hi:
            return cfg
    return None


def _choose(M, cap, N=0, K=0):
    # RTX PRO 6000, Qwen3-8B projections at verify sizes (EAGLE3 verify at concurrency 16 = 64 rows), keyed on (N, K) so the
    # Qwen3.5 shapes keep their tables (CUDA graphs, rotated DRAM-resident weight copies, every
    # config bit-equal to the previous dispatch): qkv (N 6144, K 4096) 17..32 rows pre2 32x64 (-12%), 33..48 pre2 16x128
    # (-30%), 49..64 ordered split-K 32x64 (-14%); o (4096 x 4096) 33..64 split-K 32x64 (-17..26%); down (N 4096,
    # K 12288) 33..64 pre2 64x32 (-16..20%). One forward of the linear layers: M 48 22.6 -> ~19.9 ms, M 64 23.5 -> ~21.2 ms.
    if cap == (12, 0) and 16 < M <= 64 and K:
        if (N, K) == (6144, 4096):
            if M <= 32:
                return "pre2", (32, 64, 128, 4, 2)
            return ("pre2", (16, 128, 128, 4, 2)) if M <= 48 else ("sk", (32, 64, 128, 4, 0))
        if (N, K) == (4096, 4096) and M > 32:
            return "sk", (32, 64, 128, 4, 0)
        if (N, K) == (4096, 12288) and M > 32:
            return "pre2", (64, 32, 128, 4, 2)
    if cap == (10, 0) and K:
        for lim, kern, cfg in _Q_B200.get((N, K), ()):
            if M <= lim:
                if kern:
                    return kern, cfg
                break
    if cap == (9, 0) and M <= 128 and K:
        for lim, kern, cfg in _Q8_H100.get((N, K), ()):
            if M <= lim:
                if kern:
                    return kern, cfg
                break
    # H100, verify-sized M on the vocabulary projection: one 64-row tile reads the planes once
    # (lm_head M 48 1.50 -> 1.04 ms; M 24-48 elsewhere BK 128, -10..20%; all bit-equal)
    # H100, MTP verify sizes: swapped operands (wgmma) where faster inside CUDA graphs (before -> after,
    # ms per call: gdn in_proj M 48/56/64 0.062/0.063/0.064 -> 0.055/0.055/0.056; gate_up M 25/32 0.063 ->
    # 0.060, M 64 0.117 -> 0.103; lm_head M 25/32 1.01 -> 0.67; all bit-equal). Only where one 32-token tile covers M or
    # the tile count is even (M 33..40 needs two 32-token tiles that re-read the weight: lm_head 0.94 -> 1.20 ms there)
    if cap == (9, 0) and 24 < M <= 64 and 12288 <= N:
        if N >= 65536 or N > 12288:     # lm_head; gate_up
            if M <= 32 or (N < 65536 and M > 56):
                return "pre2t", (64, 32, 128, 4, 2)
        elif M > 40:                    # gdn in_proj
            return "pre2t", (64, 32, 128, 4, 2)
    if cap == (9, 0) and N >= 65536 and (16 < M <= 64 or 96 < M <= 192):   # M 128 2.19 -> 1.80, M 192 3.18 -> 2.59 ms
        return "pre2", (64, 64, 128, 4, 2)
    # H100, MTP verify at concurrency 16 (M 64) on the wide projections (gdn in_proj N 12288, gate_up N 18432): BM 64 /
    # BN 32 (in_proj 0.135 -> 0.111 ms, gate_up 0.173 -> 0.164 ms per call; all bit-equal)
    if cap == (9, 0) and 48 < M <= 64 and 12288 <= N < 65536:
        return "pre2", (64, 32, 128, 4, 2)
    # H100, verify-sized M on the narrow projections (o / out_proj and down N 2560, in_proj_ba N 64): ordered split-K
    # where it measured faster (per step: M 24 2.83 -> 2.45 ms, M 64 5.19 -> 3.21 ms for
    # o + down; in_proj_ba 18.7 -> 6.9 us at every M); pre2 ties at M 41-56 on N 2560. All tilings bit-equal.
    if cap == (9, 0) and 16 < M <= 64 and N <= _SK_MAX_N:
        if N <= 256:
            return "sk", (16, 32, 128, 4, 0)
        if M <= 24:
            return "sk", (32, 64, 128, 4, 0)
        if M <= 40 or M > 48:     # 49..56: split-K 64x64 (H100: o/out_proj 0.054 -> 0.033 ms, down 0.116
            return "sk", (64, 64, 128, 4, 0)   # -> 0.070 ms at M 56; pre2 still ties at 41..48)
    # H100, verify-sized M 65..128 (concurrency 17..32 x 3..5 verify rows, the tail of decaying batches) per projection
    # width, timed inside CUDA graphs with rotated DRAM-resident weight copies incl. split-K and swapped-operand (wgmma)
    # configs: one forward of the linear layers M 72 15.19 -> 12.90 ms, M 96 14.99 -> 13.36,
    # M 128 17.24 -> 15.64. o / out_proj + down (N 2560): pre2 BM 16; qkv (N 8192): wgmma 64 x 32 up to 96 rows, 64 x 64
    # above; gdn in_proj / gate_up (N 12288 / 18432): pre2 BM 16 up to 88 rows, wgmma 64 x 32 above. All bit-equal.
    if cap == (9, 0) and 64 < M <= 128 and 256 < N < 65536:
        if N <= 4096:
            return "pre2", (16, 64, 128, 4, 3)
        if N <= 8192:
            return ("pre2t", (64, 32, 128, 4, 2)) if M <= 96 else ("pre2t", (64, 64, 128, 4, 2))
        return ("pre2", (16, 64, 128, 4, 3)) if M <= 88 else ("pre2t", (64, 32, 128, 4, 2))
    # RTX PRO 6000, decode / verify sizes (M <= 64) per projection width, timed inside CUDA graphs with the weight copies
    # rotated so that every call reads DRAM as in the engine (repeats of one weight
    # would be served by PRO's 128 MB L2): one forward of the linear layers M 1..16 -12%, M 20..32 -28..30%,
    # M 36..48 -15%, M 56..64 -10%. Narrow N (o / out_proj, down: 2560): BN 32 tiles fill the 188 SMs; wide N at 17..32
    # rows: hpre (bf16 weight, 2 B/param) 32 x 64. Every config bit-equal to the previous dispatch.
    if cap == (12, 0) and M <= 64 and N > 256:
        if N <= 4096:
            return ("pre2", (16, 32, 128, 4, 3)) if M <= 32 else ("pre2", (16, 64, 128, 4, 3))
        if M <= 16:
            return "hpre", (16, 32, 0, 4, 2)
        if M <= 32:
            return ("pre2", (16, 64, 128, 4, 2)) if 8192 < N <= 12288 else ("hpre", (32, 64, 0, 4, 2))
        if M <= 48:
            if N <= 8192:
                return "pre2", (32, 64, 128, 4, 2)
            return ("pre2", (64, 32, 128, 4, 2)) if N >= 65536 else ("pre2", (16, 64, 128, 4, 3))
        return "pre2", (64, 32, 128, 4, 2)
    # RTX PRO 6000, the narrow projection (in_proj_ba, N 64) above 48 rows: 0.146 -> 0.059 ms (bit-equal)
    if cap in ((12, 0), (8, 6)) and 48 < M <= 256 and N <= 256:   # A6000: 0.105-0.228 -> 0.094-0.100 ms
        return "pre2", (16, 32, 128, 4, 3)
    for lim, kern, cfg in _DISPATCH.get(cap, _DISPATCH[_DEFAULT]):
        if M <= lim and not (kern == "sk" and N > _SK_MAX_N):
            return kern, cfg


# ---------------------------------------------------------------- pre-sliced weight registry
class _Entry:
    __slots__ = ("name", "ref", "ptr", "N", "K", "h", "m", "l", "e", "released")


_BY_KEY = {}        # (data_ptr, N, K) -> _Entry
_ENTRIES = []       # every registered weight, in registration order


def _key(w):
    return (w.data_ptr(), w.shape[0], w.shape[1])


def _eligible(w):
    return (isinstance(w, torch.Tensor) and w.dim() == 2 and w.is_cuda and w.dtype in (torch.bfloat16, torch.float16)
            and w.is_contiguous() and w.shape[0] > 0 and w.shape[1] > 0)


# A nearly zero weight block underflows the fp32 exponent 2^(ea + eb - 42) and ends as NaN (Qwen3.6-35B-A3B in_proj has blocks of
# 1e-25 .. 1e-31), so blocks below 2^-64 are set to zero before slicing. SGLANG_DET_XA_FLUSH_TINY=0 turns it off.
_FLUSH_TINY = os.environ.get("SGLANG_DET_XA_FLUSH_TINY", "1") == "1"


def _flush_tiny(w, name):
    R, K = w.shape
    if K % 128:
        return
    n = 0
    for i in range(0, R, 8192):
        x = w[i:i + 8192]; b = x.float().abs().view(x.shape[0], -1, 128).amax(2)
        m = (b > 0) & (b < 2.0 ** -64)
        if bool(m.any()):
            n += int(m.sum()); x.masked_fill_(m.repeat_interleave(128, 1), 0)
    if n:
        logger.warning(f"XA-bal8: {name}: {n} weight blocks below 2^-64 set to zero")


def register_weight(w, name="", mode=None):
    """Slice weight w [N, K] once and keep its digit planes (mode planes) or only its block exponents (mode bf16) for
    matmuls whose b is w.t(). mode defaults to SGLANG_DET_XA_WMODE."""
    if not _PRESLICE or not _eligible(w):
        return 0
    if _FLUSH_TINY:
        with torch.no_grad():
            _flush_tiny(w, name)
    k = _key(w)
    old = _BY_KEY.get(k)
    if old is not None and old.ref() is w:
        return 0
    en = _Entry()
    en.name = name; en.ref = weakref.ref(w); en.ptr = k[0]; en.N, en.K = w.shape; en.released = False
    mode = mode or _WMODE
    with torch.no_grad():
        if mode == "bf16":
            en.h = en.m = en.l = None
            en.e = torch.empty((en.N, triton.cdiv(en.K, 128)), device=w.device, dtype=torch.int32)
            _exp_into(w, en.e)
        elif mode == "planes3" and name != "lm_head":
            buf = torch.empty((3, en.N, en.K), device=w.device, dtype=torch.int8)
            en.h, en.m, en.l = buf[0], buf[1], buf[2]
            en.e = torch.empty((en.N, triton.cdiv(en.K, 128)), device=w.device, dtype=torch.int32)
            _slice_into(w, en.h, en.m, en.l, en.e)
            # release the bf16 storage: w becomes a bf16 view of planes h and m (same shape / strides, new data_ptr)
            w.data = buf[:2].reshape(-1).view(w.dtype).view(en.N, en.K)
            en.released = True
            k = _key(w); en.ptr = k[0]
        else:
            en.h, en.m, en.l, en.e = _alloc_planes(en.N, en.K, w.device)
            _slice_into(w, en.h, en.m, en.l, en.e)
    _BY_KEY[k] = en; _ENTRIES.append(en)
    return (en.h.numel() * 3 if en.h is not None else 0) + en.e.numel() * 4


def _register_planes3_all(items):
    """planes3 for many weights without fragmenting the device memory: (1) slice every weight on the GPU and park its
    planes and exponents in host memory, (2) drop every bf16 weight (each tensor briefly holds an empty storage) and return
    the freed blocks to the driver, (3) allocate each [3, N, K] plane buffer, copy the planes back and turn the weight into a
    bf16 view of its first two planes. Slicing per weight in place would leave 2-byte holes the 3-byte buffers cannot reuse."""
    todo = []; seen = set()
    with torch.no_grad():
        for name, w in items:
            if not _PRESLICE or not _eligible(w) or id(w) in seen:
                continue
            seen.add(id(w))
            old = _BY_KEY.get(_key(w))
            if old is not None and old.ref() is w:
                continue
            N, K = w.shape
            if _FLUSH_TINY:
                _flush_tiny(w, name)
            h, m, l, e = _alloc_planes(N, K, w.device)
            _slice_into(w, h, m, l, e)
            host = torch.empty((3, N, K), dtype=torch.int8, pin_memory=True)
            host[0].copy_(h, non_blocking=True); host[1].copy_(m, non_blocking=True); host[2].copy_(l, non_blocking=True)
            torch.cuda.synchronize(); del h, m, l
            todo.append((name, w, host, e))
        dtype = {id(w): w.dtype for _, w, _, _ in todo}
        for _, w, _, _ in todo:
            w.data = torch.empty((0,), device=w.device, dtype=w.dtype)
        import gc
        gc.collect(); torch.cuda.empty_cache()
        nbytes = 0
        for name, w, host, e in todo:
            N, K = host.shape[1:]
            buf = torch.empty((3, N, K), device=e.device, dtype=torch.int8)
            buf.copy_(host, non_blocking=True)
            w.data = buf[:2].reshape(-1).view(dtype[id(w)]).view(N, K)
            en = _Entry()
            en.name = name; en.ref = weakref.ref(w); en.N, en.K = N, K; en.released = True
            en.h, en.m, en.l, en.e = buf[0], buf[1], buf[2], e
            en.ptr = w.data_ptr(); _BY_KEY[_key(w)] = en; _ENTRIES.append(en)
            nbytes += 3 * N * K + e.numel() * 4
        torch.cuda.synchronize()
    return nbytes, len(todo)


def register_model(model, include_lm_head=True):
    """Register the weight of every LinearBase module (and the lm_head, possibly tied to the embedding)."""
    if not _PRESLICE:
        return
    from sglang.srt.layers.linear import LinearBase
    nbytes = 0; n = 0
    if _WMODE == "planes3":
        torch.cuda.synchronize(); before = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
    mods = []
    for name, mod in model.named_modules():
        if not isinstance(mod, LinearBase):
            continue
        cells = getattr(mod, "kgrid_cells", None)   # SGLANG_DET_TP_KGRID: a row-parallel weight split into grid cells
        if cells:
            mods += [(f"{name}.cell{j}", c) for j, c in enumerate(cells)]
        else:
            mods.append((name, getattr(mod, "weight", None)))
    if _WMODE == "planes3":
        b, k = _register_planes3_all(mods); nbytes += b; n += k
    else:
        for name, w in mods:
            b = register_weight(w, name); nbytes += b; n += b > 0
    if include_lm_head:
        head = getattr(model, "lm_head", None)
        b = register_weight(getattr(head, "weight", None), "lm_head"); nbytes += b; n += b > 0
    if _WMODE == "planes3":
        import gc
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        held = sum(en.N * en.K * 2 for en in _ENTRIES if en.released)
        after = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
        logger.warning(f"XA-bal8 planes3: allocated {before[0] / 2**30:.2f} -> {after[0] / 2**30:.2f} GiB, reserved {before[1] / 2**30:.2f} -> "
                       f"{after[1] / 2**30:.2f} GiB; bf16 weights released {held / 2**30:.2f} GiB, planes + exponents {nbytes / 2**30:.2f} GiB")
    if _ENTRIES:
        xa_hip.prepare(_ENTRIES[0].e.device)
    logger.info(f"XA-bal8: registered {n} weights, weight mode {_WMODE} ({nbytes / 2**30:.2f} GiB of digit planes + exponents)")


def refresh():
    """Re-slice every registered weight in place (after an online weight update). Entries whose weight was freed are
    dropped; a weight that moved to new storage is re-keyed (buffers reused when the shape is unchanged)."""
    global _ENTRIES
    if any(en.released for en in _ENTRIES):
        raise RuntimeError("XA-bal8 weight mode planes3 keeps no bf16 weights: online weight updates are not supported")
    keep = []
    _BY_KEY.clear()
    with torch.no_grad():
        for en in _ENTRIES:
            w = en.ref()
            if w is None or not _eligible(w) or tuple(w.shape) != (en.N, en.K):
                continue
            en.ptr = w.data_ptr()
            if en.h is None:
                _exp_into(w, en.e)
            else:
                _slice_into(w, en.h, en.m, en.l, en.e)
            xa_hip.refresh_entry(en)
            _BY_KEY[_key(w)] = en; keep.append(en)
    _ENTRIES = keep


def _lookup(b):
    """Registered entry whose weight w satisfies b == w.t() (same storage, shape and strides), else None."""
    if not _BY_KEY:
        return None
    K, N = b.shape
    en = _BY_KEY.get((b.data_ptr(), N, K))
    if en is None or b.stride() != (1, K):
        return None
    w = en.ref()
    if w is None or w.data_ptr() != en.ptr:
        return None
    return en


# ---------------------------------------------------------------- fixed K grid (SGLANG_DET_TP_KGRID)
# cell_scope(C, stack): the K dimension of the GEMMs issued inside is C grid cells (equal, multiples of 128). Each cell's
# partial is accumulated exactly as a GEMM over that K range alone and rounded to the output dtype; with stack=False the
# kernel adds the C rounded partials in cell order in fp32 and rounds once (y [M, N]); with stack=True it writes them as
# y [C, M, N]. Same bits as C separate GEMMs on the K slices followed by that sum, in one launch and without copies.
_CELLS = [0, False]


class cell_scope:
    def __init__(self, cells, stack=False):
        self.v = (int(cells), bool(stack))

    def __enter__(self):
        self.old = tuple(_CELLS); _CELLS[0], _CELLS[1] = self.v

    def __exit__(self, *exc):
        _CELLS[0], _CELLS[1] = self.old


def _bal8_cells_split(a, b, cells, stack, out_dtype):
    """grid cells by K slices (weights without a registry entry): C GEMMs, then the cell-order fp32 sum."""
    K = a.shape[1]; kc = K // cells
    old = tuple(_CELLS); _CELLS[0] = 0
    try:
        outs = [bal8_matmul(a[:, j * kc:(j + 1) * kc].contiguous(), b[j * kc:(j + 1) * kc], out_dtype=out_dtype) for j in range(cells)]
    finally:
        _CELLS[0], _CELLS[1] = old
    if stack:
        return torch.stack(outs, dim=0)
    from sglang.srt.batch_invariant_ops import kgrid_ops

    if kgrid_ops.tree_enabled():
        return kgrid_ops.tree_sum(torch.stack(outs, dim=0))
    acc = outs[0].float()
    for o in outs[1:]:
        acc = acc + o.float()
    return acc.to(outs[0].dtype)


# ---------------------------------------------------------------- entry point
def bal8_matmul(a, b, bias=None, out_dtype=None):
    """a [M, K] @ b [K, N] (+ bias [N]) -> [M, N] in out_dtype (default a.dtype); [C, M, N] inside cell_scope(C, True)."""
    M, K = a.shape; N = b.shape[1]
    cells, stack = _CELLS
    if cells > 1:
        assert bias is None and K % (128 * cells) == 0, (K, cells)
        if _lookup(b) is None:
            return _bal8_cells_split(a, b, cells, stack, out_dtype)
    else:
        cells, stack = 0, False
    if stack:
        ys = torch.empty((cells, M, N), device=a.device, dtype=out_dtype or a.dtype)
        y = ys[0]
    else:
        y = torch.empty((M, N), device=a.device, dtype=out_dtype or a.dtype)
    if M == 0 or N == 0:
        return y
    if K == 0:
        y.zero_()
        if bias is not None:
            y += bias
        return y
    cap = _arch(a.device)
    c64 = cap == (9, 0)
    has_bias = bias is not None
    bias_arg = bias if has_bias else a
    en = _lookup(b)
    if en is None:
        BM, BN, nw, ns = 16, 64, 4, 2
        _bal_fly_kernel[(triton.cdiv(M, BM) * triton.cdiv(N, BN),)](
            a, b, y, bias_arg, M, N, K, a.stride(0), a.stride(1), b.stride(1), b.stride(0), y.stride(0), y.stride(1),
            HAS_BIAS=has_bias, BM=BM, BN=BN, GROUP_M=8, C64=c64, num_warps=nw, num_stages=ns, enable_fp_fusion=False)
        return y
    if y.dtype == torch.bfloat16 and xa_hip.usable(cap, M, K, en, bias, cells, stack):
        # gfx942, decode-sized M: hand-written HIP kernel (xa_hip.py) on the digit planes with the activation sliced into
        # its packed fragment order: same digits, products, order and rounding as the Triton kernels, so the same bits
        from sglang.srt.batch_invariant_ops import kgrid_ops

        NB = triton.cdiv(K, 128); Mpad = (M + 15) // 16 * 16; RT = Mpad // 16
        xp = torch.empty((NB * RT * 3 * 2048,), device=a.device, dtype=torch.int8)
        xeT = torch.empty((NB, Mpad), device=a.device, dtype=torch.int32)
        _bal_slice_pack_kernel[(RT, NB)](a, xp, xeT, M, K, a.stride(0), a.stride(1), NB, Mpad, RT, num_warps=4,
                                         enable_fp_fusion=False)
        xa_hip.gemm6(xp, xeT, en, y, M, N, K, NB, Mpad, cells, bool(cells) and kgrid_ops.tree_enabled())
        return y
    xh, xm, xl, xe = _alloc_planes(M, K, a.device)
    _slice_into(a, xh, xm, xl, xe)
    bt = _wg_tile(M, N, K) if (c64 and _WG and en.h is not None and not cells) else 0
    if bt:
        # Hopper wgmma kernel (xa_wgmma.py): same bits as every kernel below
        from sglang.srt.batch_invariant_ops import xa_wgmma
        xa_wgmma.gemm(xh, xm, xl, xe, en.h, en.m, en.l, en.e, y, bias.contiguous() if has_bias else None, bt)
        return y
    t5 = None
    if cap == (10, 0) and en.h is not None and not cells and K % 16 == 0 and y.dtype == torch.bfloat16:
        t5 = _choose_t5(M, cap, N, K)
    if t5 is not None:
        # Blackwell tcgen05 kernel (xa_tc05.py): same bits as every kernel below
        from sglang.srt.batch_invariant_ops import xa_tc05

        bias_c = bias.contiguous() if has_bias else None
        if xa_tc05.aligned(xh, xm, xl, en.h, en.m, en.l):
            xa_tc05.gemm(xh, xm, xl, xe, en, y, bias_c, t5)
            return y
    kern, (BM, BN, BK, nw, ns) = _choose(M, cap, N, K)
    if en.released and kern == "hpre":
        # planes3: no bf16 weight; hpre's M range runs on pre2 with the same tile (same bits)
        kern, BK, ns = "pre2", 128, max(ns, 2)
    if en.h is None and kern != "hpre":
        # bf16 weight mode: no digit planes; the planes kernels' M ranges run on hpre2 (same bits)
        if kern == "pre2t":
            BM, BN = max(16, BN), BM
        if kern in ("pre", "sk"):
            BK = 128
        kern, ns = "hpre2", max(ns, 2)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    NB = xe.shape[1]
    if cells:
        from sglang.srt.batch_invariant_ops import kgrid_ops

        tree = kgrid_ops.tree_enabled() and not stack
        assert not tree or cells in (2, 4), cells
        ck = dict(CELL=NB // cells, STACK=stack, s_yc=M * N, TREE=tree)
    else:
        ck = {}
    key = (kern, BM, BN, BK, nw, ns, cells, stack, cap)
    ns = _NS_FIT.get(key, ns)
    while True:
        try:
            _launch(kern, grid, xh, xm, xl, xe, en, y, bias_arg, has_bias, M, N, K, NB, BM, BN, BK, nw, ns, c64, ck, a.device)
            break
        except OutOfResources:
            # grid-cell stores inside the K loop need extra shared memory: same tile with fewer pipeline stages (same bits)
            if ns <= 1:
                raise
            ns -= 1
            _NS_FIT[key] = ns
    return ys if stack else y


_NS_FIT = {}


def _launch(kern, grid, xh, xm, xl, xe, en, y, bias_arg, has_bias, M, N, K, NB, BM, BN, BK, nw, ns, c64, ck, device):
    if kern == "hpre2":
        w = en.ref()
        _bal_hpre2_kernel[grid](
            xh, xm, xl, xe, w, en.e, y, bias_arg, M, N, K, NB, w.stride(0), w.stride(1), y.stride(0), y.stride(1),
            HAS_BIAS=has_bias, BM=BM, BN=BN, BK=BK, GROUP_M=8, C64=c64, num_warps=nw, num_stages=ns, enable_fp_fusion=False, **ck)
    elif kern == "sk":
        work = torch.empty((NB, M, N), device=device, dtype=torch.float32)
        _sk_terms_kernel[(triton.cdiv(M, BM) * triton.cdiv(N, BN), NB)](
            xh, xm, xl, xe, en.h, en.m, en.l, en.e, work, M, N, K, NB, BM=BM, BN=BN, BK=BK, C64=c64, num_warps=nw,
            num_stages=2, enable_fp_fusion=False)
        _sk_sum_kernel[(triton.cdiv(M * N, 128),)](work, y, bias_arg, M, N, NB, y.stride(0), y.stride(1),
                                                   HAS_BIAS=has_bias, BLOCK=128, num_warps=4, enable_fp_fusion=False, **ck)
    elif kern == "hpre":
        w = en.ref()
        _bal_hpre_kernel[grid](
            xh, xm, xl, xe, w, en.e, y, bias_arg, M, N, K, NB, w.stride(0), w.stride(1), y.stride(0), y.stride(1),
            HAS_BIAS=has_bias, BM=BM, BN=BN, GROUP_M=8, C64=c64, num_warps=nw, num_stages=ns, enable_fp_fusion=False, **ck)
    elif kern == "pre2t":
        _bal_pre2t_kernel[(triton.cdiv(N, BM) * triton.cdiv(M, BN),)](
            xh, xm, xl, xe, en.h, en.m, en.l, en.e, y, bias_arg, M, N, K, NB, y.stride(0), y.stride(1),
            HAS_BIAS=has_bias, BW=BM, BT=BN, BK=BK, C64=c64, num_warps=nw, num_stages=ns, enable_fp_fusion=False, **ck)
    elif kern == "pre2":
        _bal_pre2_kernel[grid](
            xh, xm, xl, xe, en.h, en.m, en.l, en.e, y, bias_arg, M, N, K, NB, y.stride(0), y.stride(1),
            HAS_BIAS=has_bias, BM=BM, BN=BN, BK=BK, GROUP_M=8, C64=c64, num_warps=nw, num_stages=ns, enable_fp_fusion=False, **ck)
    else:
        _bal_pre_kernel[grid](
            xh, xm, xl, xe, en.h, en.m, en.l, en.e, y, bias_arg, M, N, K, NB, y.stride(0), y.stride(1),
            HAS_BIAS=has_bias, BM=BM, BN=BN, GROUP_M=8, C64=c64, num_warps=nw, num_stages=ns, enable_fp_fusion=False, **ck)
