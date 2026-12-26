"""Residual add + RMSNorm for batch-invariant mode in 3 kernels, bit-equal to RMSNorm.forward_native.

In batch-invariant mode RMSNorm(x, residual) falls back to forward_native, which runs ~11 small kernels per call
(two casts, add, cast for the residual, pow, the batch-invariant mean_kernel, add eps, rsqrt, two muls, cast). On
Gemma4 that is one call per layer, ~570 extra launches per decode step. Here the same arithmetic runs in 3 kernels:

  _pre:  s = f32(x) + f32(residual);  residual_out = bf16(s);  sq = s * s            (one program per row)
  mean:  var = batch_invariant_ops.mean_dim(sq)       (the very kernel forward_native's .mean() dispatches to)
  _post: out = bf16((s * rsqrt(var + eps)) * f32(weight))  (s recomputed exactly; tl.math.rsqrt == torch.rsqrt)

A single fused kernel that reduced the squares itself was NOT bit-equal (~1 element in 50 rows): inside a bigger kernel
Triton gives the reduction a different register layout, so tl.sum adds in a different tree. Calling mean_dim keeps the
reduction identical. Selected with SGLANG_DET_FUSED_ADD_RMSNORM=1. Both outputs are
bit-equal to forward_native."""
import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim

BLOCK = 1024


@triton.jit
def _det_add_rmsnorm_pre(x_ptr, r_ptr, rout_ptr, sq_ptr, N, stride_x, stride_r, stride_ro, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    for n0 in range(0, N, BLOCK):
        offs = n0 + tl.arange(0, BLOCK)
        m = offs < N
        s = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0).to(tl.float32) \
            + tl.load(r_ptr + row * stride_r + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(rout_ptr + row * stride_ro + offs, s.to(tl.bfloat16), mask=m)
        tl.store(sq_ptr + row * N + offs, s * s, mask=m)


@triton.jit
def _det_add_rmsnorm_post(x_ptr, r_ptr, w_ptr, var_ptr, out_ptr, N, eps, stride_x, stride_r, stride_o,
                          BLOCK: tl.constexpr):
    row = tl.program_id(0)
    rs = tl.math.rsqrt(tl.load(var_ptr + row) + eps)
    for n0 in range(0, N, BLOCK):
        offs = n0 + tl.arange(0, BLOCK)
        m = offs < N
        s = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0).to(tl.float32) \
            + tl.load(r_ptr + row * stride_r + offs, mask=m, other=0.0).to(tl.float32)
        y = (s * rs) * tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * stride_o + offs, y.to(tl.bfloat16), mask=m)


def det_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
    """x, residual: [M, N] bf16 (last dim contiguous); weight: [N]. Returns (out, residual_out), both new tensors,
    like forward_native with residual, fp32_residual=False, cast_x_before_out_mul=False."""
    M, N = x.shape
    sq = torch.empty(M, N, dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    rout = torch.empty_like(x)
    _det_add_rmsnorm_pre[(M,)](x, residual, rout, sq, N, x.stride(0), residual.stride(0), rout.stride(0),
                               BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)
    var = mean_dim(sq, -1, keepdim=True)
    _det_add_rmsnorm_post[(M,)](x, residual, weight, var, out, N, eps, x.stride(0), residual.stride(0), out.stride(0),
                                BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)
    return out, rout
