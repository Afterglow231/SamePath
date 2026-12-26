"""Fast, bit-exact replacement for sampler.multinomial_with_seed (seeded Gumbel-max sampling, used by deterministic
inference and the XA plan).

Reference (per row i, column j; logprobs lp, seed s_i, position p_i):
    h = murmur_hash32(s_i, p_i, j)                         uint32
    x = log(float64(h) / 4294967295)                       fp64
    x = -clamp(x, min=-DBL_MAX, max=-2^-32)                t >= 2^-32
    v = -log(x) + float64(lp_ij)                           fp64
    token = argmax_j v (first index among equal maxima)
It evaluates two fp64 logs for every vocabulary entry; on GPUs with slow fp64 (A6000, RTX PRO 6000) that is most of the
sampling time (A6000, 16 rows x 248k: 5.8 ms per step).

Here: pass 1 recomputes the hash and an fp32 approximation v' of v for every entry (|v' - v| < 1e-3 by construction:
t is formed from the exact integer h with fp32 log / log1p, relative error a few 1e-7, so the error of -log(t) is a few
1e-7 plus fp32 rounding of a value of magnitude < 800, below 1e-4) and keeps the row maximum M'. Every entry whose v
could be the maximum has v' >= M' - 2 DELTA. Pass 2 evaluates the FP64 expression for these candidates
and resolves equal scores by the smallest index."""
import torch
import triton
import triton.language as tl

DELTA = 0.01
BLOCK = 2048


@triton.jit
def _rotl32(x, r: tl.constexpr):
    x = x.to(tl.uint64)
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


@triton.jit
def _mix(h, k):
    k = (k * 0xCC9E2D51) & 0xFFFFFFFF
    k = _rotl32(k, 15)
    k = (k * 0x1B873593) & 0xFFFFFFFF
    h ^= k
    h = _rotl32(h, 13)
    h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
    return h


@triton.jit
def _murmur(seed, pos, col):
    """murmur_hash32 of (seed low, seed high, position, column), as kernels/ops/sampling/murmur_hash.py."""
    h = tl.zeros(col.shape, tl.uint64)
    h = _mix(h, (seed & 0xFFFFFFFF).to(tl.uint64))
    h = _mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint64))
    h = _mix(h, pos.to(tl.uint64))
    h = _mix(h, col.to(tl.uint64))
    h ^= 16
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


@triton.jit
def _approx(h, lp):
    """fp32 v' with |v' - v| < 1e-3 (see module docstring); h uint64 holding a uint32, lp fp32."""
    w = (4294967295 - h)                                       # exact, 0 .. 2^32 - 1
    near1 = h >= 2147483648
    d = w.to(tl.float32) / 4294967295.0                        # 1 - u, used when u >= 1/2
    u = h.to(tl.float32) / 4294967295.0
    t1 = -tl.extra.cuda.libdevice.log1p(-d)
    t0 = -tl.log(u)
    t = tl.where(near1, t1, t0)
    t = tl.maximum(t, 2.3283064365386963e-10)                  # the reference clamps -log(u) at 2^-32
    g = tl.where(h == 0, -709.782712893384, -tl.log(t))        # h = 0: log(0) clamps to -DBL_MAX, g = -log(DBL_MAX)
    return lp + g


@triton.jit
def _pass1(lp_ptr, seed_ptr, pos_ptr, pmax_ptr, M, s_lp, NC, BLOCK: tl.constexpr):
    r = tl.program_id(0); c = tl.program_id(1)
    col = c * BLOCK + tl.arange(0, BLOCK)
    ok = col < M
    seed = tl.load(seed_ptr + r).to(tl.uint64)
    pos = tl.load(pos_ptr + r).to(tl.uint32)
    lp = tl.load(lp_ptr + r.to(tl.int64) * s_lp + col, mask=ok, other=float("-inf")).to(tl.float32)
    v = _approx(_murmur(seed, pos, col.to(tl.uint32)), lp)
    v = tl.where(ok, v, float("-inf"))
    tl.store(pmax_ptr + r * NC + c, tl.max(v, axis=0))


@triton.jit
def _pass2(lp_ptr, seed_ptr, pos_ptr, pmax_ptr, bval_ptr, bidx_ptr, M, s_lp, NC, delta,
           BLOCK: tl.constexpr, NCP: tl.constexpr):
    r = tl.program_id(0); c = tl.program_id(1)
    cc = tl.arange(0, NCP)
    mrow = tl.max(tl.load(pmax_ptr + r * NC + cc, mask=cc < NC, other=float("-inf")), axis=0)
    thr = mrow - 2 * delta
    best_v = tl.full((), float("-inf"), tl.float64); best_i = tl.full((), 2147483647, tl.int32)
    if tl.load(pmax_ptr + r * NC + c) >= thr:
        col = c * BLOCK + tl.arange(0, BLOCK)
        ok = col < M
        seed = tl.load(seed_ptr + r).to(tl.uint64)
        pos = tl.load(pos_ptr + r).to(tl.uint32)
        lpr = tl.load(lp_ptr + r.to(tl.int64) * s_lp + col, mask=ok, other=float("-inf"))
        h = _murmur(seed, pos, col.to(tl.uint32))
        # the reference expression, fp64, same operations in the same order
        x = h.to(tl.float64) / 4294967295.0
        x = tl.log(x)
        x = tl.minimum(tl.maximum(x, -1.7976931348623157e308), -2.3283064365386963e-10)
        x = -x
        x = tl.log(x)
        x = -x
        x = x + lpr.to(tl.float64)
        x = tl.where(ok, x, float("-inf"))
        best_v = tl.max(x, axis=0)
        best_i = tl.min(tl.where((x == best_v) & ok, col, 2147483647), axis=0)
    tl.store(bval_ptr + r * NC + c, best_v)
    tl.store(bidx_ptr + r * NC + c, best_i)


def multinomial_with_seed_fast(logprobs: torch.Tensor, seed: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Same result as sampler.multinomial_with_seed (shape (n, 1), int64)."""
    n, m = logprobs.shape
    if logprobs.stride(1) != 1:
        logprobs = logprobs.contiguous()
    NC = triton.cdiv(m, BLOCK)
    dev = logprobs.device
    seed = seed.contiguous(); positions = positions.contiguous()
    pmax = torch.empty((n, NC), device=dev, dtype=torch.float32)
    bval = torch.empty((n, NC), device=dev, dtype=torch.float64)
    bidx = torch.empty((n, NC), device=dev, dtype=torch.int32)
    _pass1[(n, NC)](logprobs, seed, positions, pmax, m, logprobs.stride(0), NC, BLOCK=BLOCK, num_warps=8)
    _pass2[(n, NC)](logprobs, seed, positions, pmax, bval, bidx, m, logprobs.stride(0), NC, DELTA, BLOCK=BLOCK,
                    NCP=triton.next_power_of_2(NC), num_warps=8, enable_fp_fusion=False)
    best = bval.max(dim=1, keepdim=True).values
    idx = torch.where(bval == best, bidx, torch.full_like(bidx, 2147483647)).min(dim=1, keepdim=True).values
    # every row is -inf only if all logprobs are -inf: the reference argmax then returns 0
    idx = torch.where(idx == 2147483647, torch.zeros_like(idx), idx)
    return idx.to(torch.int64)
