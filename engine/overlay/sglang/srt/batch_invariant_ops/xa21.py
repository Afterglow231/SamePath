"""XA21: architecture-independent bf16/fp16 GEMM on integer tensor cores (SGLANG_DET_XA21=1).

y = a @ b (+ bias) for a [M, K], b [K, N]. Per 128-wide block of K, each line of a (row) and of b (column) gets one
power-of-two scale (its max exponent); values become 21-bit fixed point, split into three int8 slices; the six
highest-order slice products run as int8 x int8 -> int32 tensor-core MMAs (exact), are combined exactly in int64,
converted to fp32 (round to nearest), scaled by an exact power of two and added to an fp32 accumulator in increasing
k. Every step is exact or IEEE round-to-nearest in a fixed order, so the bits do not depend on the GPU generation or
vendor (tensor-core floating-point accumulation differs between Ampere/Ada and Hopper/Blackwell).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _pow2(e):
    return ((e + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _slices(x, axis: tl.constexpr):
    xf = x.to(tl.float32)
    m = tl.max(tl.abs(xf), axis=axis, keep_dims=True)
    mb = m.to(tl.int32, bitcast=True)
    e = tl.where(m > 0, ((mb >> 23) & 0xFF) - 127, 0)
    q = (xf * _pow2(20 - e)).to(tl.int32)
    return (q >> 14).to(tl.int8), ((q >> 7) & 127).to(tl.int8), (q & 127).to(tl.int8), e


@triton.jit
def _xa21_kernel(x_ptr, w_ptr, y_ptr, bias_ptr, M, N, K, s_xm, s_xk, s_wn, s_wk, s_ym, s_yn,
                 HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM); num_n = tl.cdiv(N, BN)
    group = GROUP_M * num_n
    gid = pid // group; first_m = gid * GROUP_M
    gsize = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % gsize; pid_n = (pid % group) // gsize
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, 128)
    rm64 = rm.to(tl.int64); rn64 = rn.to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, 128):
        kk = k0 + rk
        x = tl.load(x_ptr + rm64[:, None] * s_xm + kk[None, :] * s_xk, mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rn64[:, None] * s_wn + kk[None, :] * s_wk, mask=(rn[:, None] < N) & (kk[None, :] < K), other=0.0)
        xh, xm, xl, ea = _slices(x, 1)
        wh, wm, wl, eb = _slices(w, 1)
        wh = tl.trans(wh); wm = tl.trans(wm); wl = tl.trans(wl)
        t1 = tl.dot(xh, wh, out_dtype=tl.int32)
        t2 = tl.dot(xh, wm, out_dtype=tl.int32)
        t2 = tl.dot(xm, wh, t2, out_dtype=tl.int32)
        t3 = tl.dot(xh, wl, out_dtype=tl.int32)
        t3 = tl.dot(xm, wm, t3, out_dtype=tl.int32)
        t3 = tl.dot(xl, wh, t3, out_dtype=tl.int32)
        s = t1.to(tl.int64) * 16384 + t2.to(tl.int64) * 128 + t3.to(tl.int64)
        acc += s.to(tl.float32) * _pow2(ea + tl.trans(eb) - 26)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + rm64[:, None] * s_ym + rn64[None, :] * s_yn, acc.to(y_ptr.dtype.element_ty),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def xa21_matmul(a, b, bias=None, out_dtype=None):
    """a [M, K] @ b [K, N] (+ bias [N]) -> [M, N] in out_dtype (default a.dtype). Launch configuration only changes
    speed: blocks along K are fixed at 128 and accumulated in increasing k."""
    M, K = a.shape; N = b.shape[1]
    y = torch.empty((M, N), device=a.device, dtype=out_dtype or a.dtype)
    BM = 16 if M <= 16 else 32 if M <= 32 else 64
    BN = 64
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _xa21_kernel[grid](a, b, y, bias if bias is not None else a, M, N, K, a.stride(0), a.stride(1), b.stride(1), b.stride(0),
                       y.stride(0), y.stride(1), HAS_BIAS=bias is not None, BM=BM, BN=BN, GROUP_M=8, num_warps=4, num_stages=2)
    return y
