"""xv_kernels.py: kernels of the cross-vendor variant (SGLANG_DET_XV=1) that replace vendor library calls
(sgl_kernel / flashinfer on NVIDIA, aiter / vLLM ops on AMD) with Triton kernels built only from xv_math, so NVIDIA and AMD give
the same bits. One program per row; every launch has enable_fp_fusion=False (only the fma written in xv_math are fused).

  xv_rmsnorm(x, weight, eps, residual=None, gemma=False)
      s = f32(x) [+ f32(residual)]; residual_out = bf16(s); var = xv_sum(s*s) * (1/N); y = s * xv_rsqrt(var + eps) * w'
      with w' = f32(weight) (RMSNorm) or 1 + f32(weight) (GemmaRMSNorm). Returns out, or (out, residual_out).
  xv_silu_and_mul(x)      out = bf16(xv_silu(f32(a)) * f32(b)) for x = [a | b]
  xv_log_softmax(x)       fp32 rows: x - m - xv_log(xv_sum(xv_exp(x - m))), m = row max
  xv_top_k_top_p_mask(lp, top_ks, top_ps)   top-k / top-p filter on xv_log_softmax rows (exact fixed-point prefix sums)
"""
import os

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops.xv_math import xv_exp, xv_log, xv_rsqrt, xv_sigmoid, xv_silu, xv_sum

XV = os.environ.get("SGLANG_DET_XV", "0") == "1"


@triton.jit
def _xv_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, out_ptr, rout_ptr, N, eps, inv_n, sx, sr, so, sro,
                       HAS_RES: tl.constexpr, GEMMA: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    s = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
    if HAS_RES:
        s = s + tl.load(r_ptr + row * sr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(rout_ptr + row * sro + offs, s.to(rout_ptr.dtype.element_ty), mask=m)
    var = xv_sum(s * s, 0) * inv_n
    rs = xv_rsqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    if GEMMA:
        w = 1.0 + w
    y = (s * rs) * w
    tl.store(out_ptr + row * so + offs, y.to(out_ptr.dtype.element_ty), mask=m)


def xv_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, residual=None, gemma: bool = False, inplace: bool = False):
    """inplace=True (with residual): writes the normed rows into x and the sum into residual, like the fused-add CUDA ops."""
    shape = x.shape
    N = shape[-1]
    x2 = x.reshape(-1, N)
    assert x2.stride(-1) == 1
    M = x2.shape[0]
    BLOCK = triton.next_power_of_2(N)
    inv_n = float(torch.tensor(1.0 / N, dtype=torch.float32))
    if residual is not None:
        r2 = residual.reshape(-1, N)
        out = x2 if inplace else torch.empty_like(x2)
        rout = r2 if inplace else torch.empty_like(r2)
        if inplace:
            xin = x2.clone()  # the kernel reads x and r before writing, but rows may alias across programs only within a row
        else:
            xin = x2
        if M:
            _xv_rmsnorm_kernel[(M,)](xin, r2, weight, out, rout, N, eps, inv_n, xin.stride(0), r2.stride(0), out.stride(0),
                                     rout.stride(0), HAS_RES=True, GEMMA=gemma, BLOCK=BLOCK, num_warps=8, enable_fp_fusion=False)
        return out.reshape(shape), rout.reshape(residual.shape)
    out = torch.empty_like(x2)
    if M:
        _xv_rmsnorm_kernel[(M,)](x2, x2, weight, out, out, N, eps, inv_n, x2.stride(0), 0, out.stride(0), 0,
                                 HAS_RES=False, GEMMA=gemma, BLOCK=BLOCK, num_warps=8, enable_fp_fusion=False)
    return out.reshape(shape)


@triton.jit
def _xv_silu_mul_kernel(x_ptr, out_ptr, D, sx, so, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c0 = tl.program_id(1) * BLOCK
    offs = c0 + tl.arange(0, BLOCK)
    m = offs < D
    a = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + row * sx + D + offs, mask=m, other=0.0).to(tl.float32)
    y = xv_silu(a) * b
    tl.store(out_ptr + row * so + offs, y.to(out_ptr.dtype.element_ty), mask=m)


def xv_silu_and_mul(x: torch.Tensor, out=None) -> torch.Tensor:
    D = x.shape[-1] // 2
    x2 = x.reshape(-1, 2 * D)
    if out is None:
        out = torch.empty(x.shape[:-1] + (D,), dtype=x.dtype, device=x.device)
    o2 = out.reshape(-1, D)
    M = x2.shape[0]
    BLOCK = 1024
    if M:
        _xv_silu_mul_kernel[(M, triton.cdiv(D, BLOCK))](x2, o2, D, x2.stride(0), o2.stride(0), BLOCK=BLOCK, num_warps=4,
                                                         enable_fp_fusion=False)
    return out


@triton.jit
def _xv_log_softmax_kernel(x_ptr, out_ptr, V, sx, so, BLOCK: tl.constexpr, NBLK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    # pass 1: row max (exact in any order)
    mx = tl.full((BLOCK,), float("-inf"), tl.float32)
    for i in range(NBLK):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + row * sx + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        mx = tl.maximum(mx, v)
    m = tl.max(mx, 0)
    # pass 2: sum of exp(x - m) as exact fixed point: every term is in [0, 1], scale 2**40, int64 accumulation
    acc = tl.zeros((BLOCK,), tl.int64)
    for i in range(NBLK):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + row * sx + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        e = tl.where(offs < V, xv_exp(v - m), 0.0)
        acc += (e * 1099511627776.0).to(tl.int64)
    tot = tl.sum(acc, 0).to(tl.float32) * 9.094947017729282e-13
    lse = m + xv_log(tot)
    for i in range(NBLK):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + row * sx + offs, mask=offs < V, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * so + offs, v - lse, mask=offs < V)


def xv_log_softmax(x: torch.Tensor) -> torch.Tensor:
    """log_softmax over the last dim of fp32 (or castable) logits, same bits on every GPU."""
    V = x.shape[-1]
    x2 = x.reshape(-1, V)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    out = torch.empty(x2.shape, dtype=torch.float32, device=x.device)
    BLOCK = 4096
    NBLK = triton.cdiv(V, BLOCK)
    if x2.shape[0]:
        _xv_log_softmax_kernel[(x2.shape[0],)](x2, out, V, x2.stride(0), out.stride(0), BLOCK=BLOCK, NBLK=NBLK, num_warps=8,
                                                enable_fp_fusion=False)
    return out.reshape(x.shape)


@triton.jit
def _xv_fixed_prob_kernel(lp_ptr, q_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(lp_ptr + offs, mask=offs < n, other=float("-inf"))
    tl.store(q_ptr + offs, (xv_exp(v) * 1099511627776.0).to(tl.int64), mask=offs < n)


def xv_top_k_top_p_mask(lp: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
    """lp [n, V] fp32 from xv_log_softmax (temperature applied). Returns lp with every token outside the row's top-k and
    top-p set set to -inf; the seeded Gumbel-max sampler on it samples the renormalised filtered distribution.
    Same bits on every GPU: the order is a stable descending sort of lp (equal values by token id); a token's probability is
    xv_exp(lp) in 2**-40 fixed point (int64), so the prefix sums are exact in any order; a token stays when it ranks below
    top_k and the probability ranked above it sums to at most top_p (top_p * 2**40 is exact). The top token always stays."""
    n, V = lp.shape
    lp = lp.contiguous()
    q = torch.empty((n, V), dtype=torch.int64, device=lp.device)
    if n:
        _xv_fixed_prob_kernel[(triton.cdiv(n * V, 4096),)](lp, q, n * V, BLOCK=4096, num_warps=8, enable_fp_fusion=False)
    _, idx = torch.sort(lp, dim=-1, descending=True, stable=True)
    q_s = torch.gather(q, 1, idx)
    before = torch.cumsum(q_s, dim=-1) - q_s
    thr = (top_ps.to(torch.float32) * 1099511627776.0).to(torch.int64)
    thr = torch.where(top_ps >= 1, 1 << 62, thr).view(-1, 1)  # top_p = 1 sets no limit, as in a batch without top-p
    rank = torch.arange(V, device=lp.device).view(1, -1)
    keep_s = (rank < top_ks.view(-1, 1).to(torch.int64)) & (before <= thr)
    keep = torch.zeros_like(keep_s).scatter_(1, idx, keep_s)
    return lp.masked_fill(~keep, float("-inf"))


@triton.jit
def _xv_rope_kernel(x_ptr, cs_ptr, pos_ptr, out_ptr, sx_t, sx_h, so_t, so_h, scs, HEAD: tl.constexpr, HALF: tl.constexpr,
                    BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    p = tl.load(pos_ptr + t).to(tl.int64)
    i = tl.arange(0, BLOCK)
    mh = i < HALF
    xb = x_ptr + t * sx_t + h * sx_h
    ob = out_ptr + t * so_t + h * so_h
    x1 = tl.load(xb + i, mask=mh, other=0.0).to(tl.float32)
    x2 = tl.load(xb + HALF + i, mask=mh, other=0.0).to(tl.float32)
    c = tl.load(cs_ptr + p * scs + i, mask=mh, other=0.0).to(tl.float32)
    s = tl.load(cs_ptr + p * scs + HALF + i, mask=mh, other=0.0).to(tl.float32)
    o1 = tl.fma(x1, c, -(x2 * s))
    o2 = tl.fma(x2, c, x1 * s)
    tl.store(ob + i, o1.to(out_ptr.dtype.element_ty), mask=mh)
    tl.store(ob + HALF + i, o2.to(out_ptr.dtype.element_ty), mask=mh)
    if 2 * HALF < HEAD:  # dims past rotary_dim pass through
        j = 2 * HALF + i
        for k0 in range(0, HEAD - 2 * HALF, BLOCK):
            jj = j + k0
            mj = jj < HEAD
            tl.store(ob + jj, tl.load(xb + jj, mask=mj, other=0.0), mask=mj)


def xv_rope(positions: torch.Tensor, x: torch.Tensor, cos_sin_cache: torch.Tensor, head_size: int, rotary_dim: int):
    """NeoX-style RoPE on x [T, heads * head_size] (or [T, heads, head_size]) with an fp32 table [max_pos, rotary_dim]
    (cos | sin halves); returns a new tensor of x's shape. o1 = fma(x1, cos, -(x2 sin)), o2 = fma(x2, cos, x1 sin)."""
    pos = positions.flatten()
    T = pos.shape[0]
    shape = x.shape
    x3 = x.reshape(T, -1, head_size)
    if x3.stride(-1) != 1:
        x3 = x3.contiguous()
    out = torch.empty((T, x3.shape[1], head_size), dtype=x.dtype, device=x.device)
    cs = cos_sin_cache if cos_sin_cache.dtype == torch.float32 else cos_sin_cache.float()
    HALF = rotary_dim // 2
    if T:
        _xv_rope_kernel[(T, x3.shape[1])](x3, cs, pos, out, x3.stride(0), x3.stride(1), out.stride(0), out.stride(1),
                                          cs.stride(0), HEAD=head_size, HALF=HALF, BLOCK=triton.next_power_of_2(HALF),
                                          num_warps=2, enable_fp_fusion=False)
    return out.reshape(shape)


@triton.jit
def _xv_sig_gate_mul_kernel(x_ptr, g_ptr, out_ptr, H, sx, sg, so, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < H
    g = tl.load(g_ptr + row * sg).to(tl.float32)
    sg_b = xv_sigmoid(g).to(g_ptr.dtype.element_ty).to(tl.float32)   # bf16(sigmoid(gate)) as torch.sigmoid on bf16
    x = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * so + offs, (sg_b * x).to(out_ptr.dtype.element_ty), mask=m)


def xv_sigmoid_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Shared-expert gate: bf16(bf16(sigmoid(gate[m, 0])) * x[m, :]) with the software sigmoid; x [M, H], gate [M, 1]."""
    H = x.shape[-1]
    x2 = x.reshape(-1, H)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    g2 = gate.reshape(-1, gate.shape[-1])
    assert g2.shape[-1] == 1 and g2.shape[0] == x2.shape[0]
    out = torch.empty_like(x2)
    M = x2.shape[0]
    BLOCK = 1024
    if M:
        _xv_sig_gate_mul_kernel[(M, triton.cdiv(H, BLOCK))](x2, g2, out, H, x2.stride(0), g2.stride(0), out.stride(0),
                                                             BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)
    return out.reshape(x.shape)
