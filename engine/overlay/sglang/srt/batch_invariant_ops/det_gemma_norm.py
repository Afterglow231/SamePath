"""Gemma RMSNorm (fused add and plain) with the bits FlashInfer's CuTe DSL kernels produce on H100, on any GPU.

sgl_kernel.gemma_fused_add_rmsnorm / gemma_rmsnorm launch flashinfer.norm.kernels.{fused_add_rmsnorm,rmsnorm}, which
CuTe DSL compiles per arch. On sm_90a each thread sums its squares as one fma.rn chain; on sm_100a the same source
becomes mul.f32x2 + add.f32x2 (other roundings, other order), so B200 differs from H100 on some rows. This module
replays the sm_90a PTX: the same tiling (threads per row from H, 8 bf16 per vector, vector b of thread t at column
b * 8 * TPR + 8 * t), the per-thread fma chain over (b, j) with j fastest, the butterfly warp reduction (offsets
1, 2, 4, ...; for 64 threads per row the two warp sums are added last), div.rn by H, + eps, rsqrt.approx.ftz, and
y = (h * rstd) * (w + 1). Bit-checked against the FlashInfer kernel on H100.
SGLANG_DET_GEMMA_NORM: auto (default) = this replica except on sm_90, where FlashInfer's kernel is the reference itself
and ~3.5 us per call faster at decode sizes; 1 = everywhere; 0 = never.
"""
import functools
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


def _threads_per_row(H):
    # flashinfer RMSNormKernel._compute_threads_per_row (cluster_n == 1, i.e. H <= 16384 for bf16)
    if H <= 64:
        return 8
    if H <= 128:
        return 16
    if H <= 3072:
        return 32
    if H <= 6144:
        return 64
    if H <= 16384:
        return 128
    raise NotImplementedError(f"det_gemma_norm: H={H} uses a CuTe cluster reduction on H100, not replicated")


@triton.jit
def _pair_sum(s, ROWS: tl.constexpr, N: tl.constexpr):
    # one butterfly level: lanes 2i and 2i+1 added
    a, b = tl.split(tl.reshape(s, [ROWS, N // 2, 2]))
    return a + b


@triton.jit
def _fma8(acc, v, ROWS: tl.constexpr, TPR: tl.constexpr):
    # acc = fma(v_j, v_j, acc) for j = 0..7 in order; v is [ROWS, TPR, 8]
    a, b = tl.split(tl.reshape(v, [ROWS, TPR, 4, 2]))
    a0, a1 = tl.split(tl.reshape(a, [ROWS, TPR, 2, 2]))
    b0, b1 = tl.split(tl.reshape(b, [ROWS, TPR, 2, 2]))
    j0, j4 = tl.split(a0)
    j2, j6 = tl.split(a1)
    j1, j5 = tl.split(b0)
    j3, j7 = tl.split(b1)
    acc = tl.fma(j0, j0, acc)
    acc = tl.fma(j1, j1, acc)
    acc = tl.fma(j2, j2, acc)
    acc = tl.fma(j3, j3, acc)
    acc = tl.fma(j4, j4, acc)
    acc = tl.fma(j5, j5, acc)
    acc = tl.fma(j6, j6, acc)
    acc = tl.fma(j7, j7, acc)
    return acc


@triton.jit
def _gemma_norm_kernel(X, R, W, Y, M, sx, sr, sy, eps, H: tl.constexpr, TPR: tl.constexpr, NVB: tl.constexpr,
                       ROWS: tl.constexpr, FUSED: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    r64 = rows.to(tl.int64)
    lane = tl.arange(0, TPR)
    jj = tl.arange(0, 8)
    acc = tl.zeros([ROWS, TPR], tl.float32)
    for b in tl.static_range(NVB):
        col = b * 8 * TPR + lane[:, None] * 8 + jj[None, :]
        m = (rows[:, None, None] < M) & (col[None, :, :] < H)
        h = tl.load(X + r64[:, None, None] * sx + col[None, :, :], mask=m, other=0.0).to(tl.float32)
        if FUSED:
            h = h + tl.load(R + r64[:, None, None] * sr + col[None, :, :], mask=m, other=0.0).to(tl.float32)
        acc = _fma8(acc, h, ROWS, TPR)
    s = _pair_sum(acc, ROWS, TPR)
    if TPR >= 4:
        s = _pair_sum(s, ROWS, TPR // 2)
    if TPR >= 8:
        s = _pair_sum(s, ROWS, TPR // 4)
    if TPR >= 16:
        s = _pair_sum(s, ROWS, TPR // 8)
    if TPR >= 32:
        s = _pair_sum(s, ROWS, TPR // 16)
    if TPR >= 64:
        s = _pair_sum(s, ROWS, TPR // 32)
    if TPR >= 128:
        s = _pair_sum(s, ROWS, TPR // 64)
    s = tl.reshape(s, [ROWS])
    mean = libdevice.div_rn(s, tl.full([ROWS], H, tl.float32))
    rstd = tl.inline_asm_elementwise("rsqrt.approx.ftz.f32 $0, $1;", "=f,f", [mean + eps], dtype=tl.float32,
                                     is_pure=True, pack=1)
    for b in tl.static_range(NVB):
        col = b * 8 * TPR + lane[:, None] * 8 + jj[None, :]
        m = (rows[:, None, None] < M) & (col[None, :, :] < H)
        h = tl.load(X + r64[:, None, None] * sx + col[None, :, :], mask=m, other=0.0).to(tl.float32)
        if FUSED:
            rp = R + r64[:, None, None] * sr + col[None, :, :]
            h = h + tl.load(rp, mask=m, other=0.0).to(tl.float32)
            tl.store(rp, h.to(R.dtype.element_ty), mask=m)
        w = tl.load(W + col, mask=col < H, other=0.0).to(tl.float32)
        y = (h * rstd[:, None, None]) * (w + 1.0)[None, :, :]
        tl.store(Y + r64[:, None, None] * sy + col[None, :, :], y.to(Y.dtype.element_ty), mask=m)


def _launch(x, residual, weight, y, eps, fused):
    assert x.dim() == 2 and x.stride(-1) == 1 and x.dtype == weight.dtype and weight.is_contiguous()
    M, H = x.shape
    assert H % 8 == 0, f"det_gemma_norm: H={H} not a multiple of 8"
    if fused:
        assert residual.shape == x.shape and residual.stride(-1) == 1 and residual.dtype == x.dtype
    tpr = _threads_per_row(H)
    nvb = max(1, (H // 8 + tpr - 1) // tpr)
    rows = 128 // tpr
    if M == 0:
        return
    _gemma_norm_kernel[(triton.cdiv(M, rows),)](
        x, residual if fused else x, weight, y, M, x.stride(0), residual.stride(0) if fused else 0, y.stride(0), eps,
        H=H, TPR=tpr, NVB=nvb, ROWS=rows, FUSED=fused, num_warps=4, enable_fp_fusion=False)


_MODE = os.environ.get("SGLANG_DET_GEMMA_NORM", "auto")


@functools.lru_cache(maxsize=None)
def _replica_needed(device_index):
    return _MODE == "1" or (_MODE == "auto" and torch.cuda.get_device_capability(device_index) != (9, 0))


def replica_needed(device):
    return _replica_needed(device.index if device.index is not None else torch.cuda.current_device())


def det_gemma_fused_add_rmsnorm(x, residual, weight, eps):
    """In place, as sgl_kernel.gemma_fused_add_rmsnorm: residual <- x + residual, x <- norm(x + residual)."""
    _launch(x, residual, weight, x, float(eps), True)


def det_gemma_rmsnorm(x, weight, eps):
    """Out of place, as sgl_kernel.gemma_rmsnorm."""
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _launch(x, None, weight, y, float(eps), False)
    return y
