"""XA-bal8 for mixture-of-experts layers: grouped GEMM over experts, routing and the top-k combine with numerics that do not
depend on the GPU generation, the batch or the launch configuration.

Grouped GEMM. The (token, expert) pairs are sorted by expert and padded so that every block of BM rows belongs to one
expert (moe_align, the layout of SGLang's moe_align_block_size). _moe_hpre2_kernel is _bal_hpre2_kernel of xa_bal8 with
two changes only: the activation rows of a block are gathered through the sorted ids, and the weight pointer is offset to
the block's expert. Each output element therefore gets the digits, the eight exact int8 products, the RN conversion, the
power-of-two scale and the fp32 accumulation in increasing k of the dense XA GEMM: the same bits as xa_bal8.bal8_matmul
of that row with that expert's weight (any of its kernels), whichever other rows share the batch.
Expert weights stay bf16 (2 bytes/param; 35B-A3B does not fit with digit planes) with one registered block exponent
per 128 values (register_experts); activations are sliced once per row (xa_bal8._slice_into).

Combine. moe_combine adds the top-k expert outputs of a token in fp32 in rank order k = 0, 1, ... (each term
w_k * y_k rounded once; no fused multiply-add), then casts once. The down projection keeps its output in fp32 so no
intermediate bf16 rounding happens before the weighted sum.
"""
import os

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops.xa_bal8 import _alloc_planes, _arch, _digits, _fold, _pow2, _sf, _slice_into, _bal_exp_kernel
from sglang.srt.batch_invariant_ops.xv_math import xv_div, xv_exp2, xv_sum

_XV = os.environ.get("SGLANG_DET_XV", "0") == "1"


@triton.jit
def _moe_hpre2_kernel(ah, am, al, ae, w_ptr, be, y_ptr, sorted_ptr, expert_ptr, num_post_ptr, num_valid, A_DIV, EM,
                      N, K, NB, s_we, s_wn, s_wk, s_bee, s_ym, s_yn,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, C64: tl.constexpr = False):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n; pid_n = pid % num_n
    if pid_m * BM >= tl.load(num_post_ptr):
        return
    ex = tl.load(expert_ptr + pid_m).to(tl.int64)
    offs = pid_m * BM + tl.arange(0, BM)
    rows = tl.load(sorted_ptr + offs, mask=offs < EM, other=num_valid)
    valid = rows < num_valid
    arow = tl.where(valid, rows // A_DIV, 0).to(tl.int64)
    rn = pid_n * BN + tl.arange(0, BN); rn64 = rn.to(tl.int64)
    rk = tl.arange(0, BK)
    wbase = w_ptr + ex * s_we; ebase = be + ex * s_bee
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for b in range(0, NB):
        eb = tl.load(ebase + rn64 * NB + b, mask=rn < N, other=0)
        sc = _pow2(21 - eb)[:, None]
        T_hi = tl.zeros((BM, BN), dtype=tl.int32); T_lo = tl.zeros((BM, BN), dtype=tl.int32)
        for s in tl.static_range(0, 128, BK):
            kk = b * 128 + s + rk
            ma = valid[:, None] & (kk[None, :] < K); mb = (rn[:, None] < N) & (kk[None, :] < K)
            oa = arow[:, None] * K + kk[None, :]
            xh = tl.load(ah + oa, mask=ma, other=0); xm = tl.load(am + oa, mask=ma, other=0); xl = tl.load(al + oa, mask=ma, other=0)
            w = tl.load(wbase + rn64[:, None] * s_wn + kk[None, :] * s_wk, mask=mb, other=0.0).to(tl.float32)
            q = (w * sc).to(tl.int32)
            hi, mid, lo = _digits(q)
            T_hi, T_lo = _fold(xh, xm, xl, tl.trans(hi), tl.trans(mid), tl.trans(lo),
                               T_hi, T_lo)
        ea = tl.load(ae + arow * NB + b, mask=valid, other=0)
        acc += _sf(T_hi, T_lo, C64) * _pow2(ea[:, None] + eb[None, :] - 42)
    rows64 = rows.to(tl.int64)
    tl.store(y_ptr + rows64[:, None] * s_ym + rn64[None, :] * s_yn, acc.to(y_ptr.dtype.element_ty),
             mask=valid[:, None] & (rn[None, :] < N))


@triton.jit
def _moe_combine_kernel(y_ptr, w_ptr, o_ptr, M, N, scale, TOPK: tl.constexpr, s_ym, s_wm, s_om, BN: tl.constexpr,
                        HAS_SCALE: tl.constexpr):
    """o[m] = sum over k = 0..TOPK-1 of w[m, k] * y[m * TOPK + k] in fp32, in rank order, each product rounded once."""
    m = tl.program_id(0).to(tl.int64); rn = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = rn < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in tl.static_range(0, TOPK):
        wk = tl.load(w_ptr + m * s_wm + k).to(tl.float32)
        yk = tl.load(y_ptr + (m * TOPK + k) * s_ym + rn, mask=ok, other=0.0).to(tl.float32)
        acc += wk * yk
    if HAS_SCALE:
        acc = acc * scale
    tl.store(o_ptr + m * s_om + rn, acc.to(o_ptr.dtype.element_ty), mask=ok)


# ---------------------------------------------------------------- host side
def register_experts(w):
    """Block exponents [E, N, cdiv(K, 128)] of the expert weights w [E, N, K] (bf16 weight mode: no digit planes)."""
    E, N, K = w.shape
    NB = triton.cdiv(K, 128)
    e = torch.empty((E, N, NB), device=w.device, dtype=torch.int32)
    flat = w.reshape(E * N, K)
    _bal_exp_kernel[(triton.cdiv(E * N, 32), NB)](flat, e, E * N, K, flat.stride(0), flat.stride(1), NB, BR=32, num_warps=4,
                                                 enable_fp_fusion=False)
    return e


def moe_align(topk_ids, num_experts, BM):
    """(token, expert) pairs sorted by expert (stable in pair index), each expert's segment padded to a multiple of BM with
    the sentinel M * topk. Returns sorted_ids [EM], expert_ids [EM / BM], num_post [1]. Any layout with one expert per
    block gives the same bits (rows are independent); this one is deterministic and simple."""
    M, topk = topk_ids.shape
    flat = topk_ids.reshape(-1).to(torch.int64)
    num_valid = M * topk
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=num_experts)
    padded = (counts + BM - 1) // BM * BM
    starts = torch.cumsum(padded, 0) - padded
    total = int(padded.sum().item())
    sorted_ids = torch.full((max(total, BM),), num_valid, device=topk_ids.device, dtype=torch.int32)
    seg_start = torch.cumsum(counts, 0) - counts
    rank = torch.arange(num_valid, device=topk_ids.device) - seg_start[flat[order]]
    sorted_ids[starts[flat[order]] + rank] = order.to(torch.int32)
    blocks = torch.repeat_interleave(torch.arange(num_experts, device=topk_ids.device), padded // BM)
    expert_ids = torch.zeros((max(total, BM) // BM,), device=topk_ids.device, dtype=torch.int32)
    expert_ids[:blocks.numel()] = blocks.to(torch.int32)
    return sorted_ids, expert_ids, torch.tensor([total], device=topk_ids.device, dtype=torch.int32)


def grouped_matmul(a, w, w_e, sorted_ids, expert_ids, num_post, num_valid, a_div, out_dtype=torch.float32, BM=16, BN=64,
                   BK=128, num_warps=4, num_stages=2):
    """y[r] = a[r // a_div] @ w[expert(r)].T for the valid pair rows r < num_valid (rows not routed stay unwritten).
    a [R, K] bf16 (R = tokens with a_div = topk for the gate/up projection, R = pairs with a_div = 1 for the down
    projection), w [E, N, K] bf16, w_e its register_experts exponents. Returns y [num_valid, N] in out_dtype."""
    R, K = a.shape
    E, N, K2 = w.shape
    assert K == K2 and w_e.shape == (E, N, triton.cdiv(K, 128))
    y = torch.empty((num_valid, N), device=a.device, dtype=out_dtype)
    if num_valid == 0:
        return y
    xh, xm, xl, xe = _alloc_planes(R, K, a.device)
    _slice_into(a, xh, xm, xl, xe)
    NB = xe.shape[1]
    grid = (triton.cdiv(sorted_ids.numel(), BM) * triton.cdiv(N, BN),)
    _moe_hpre2_kernel[grid](xh, xm, xl, xe, w, w_e, y, sorted_ids, expert_ids, num_post, num_valid, a_div, sorted_ids.numel(),
                            N, K, NB, w.stride(0), w.stride(1), w.stride(2), w_e.stride(0), y.stride(0), y.stride(1),
                            BM=BM, BN=BN, BK=BK, C64=_arch(a.device) == (9, 0), num_warps=num_warps, num_stages=num_stages,
                            enable_fp_fusion=False)
    return y


def moe_combine(y, topk_weights, out_dtype=torch.bfloat16, BN=256, scale=None):
    """[M * topk, N] expert outputs and [M, topk] routing weights -> [M, N]: fp32 weighted sum in rank order."""
    M, topk = topk_weights.shape
    N = y.shape[1]
    o = torch.empty((M, N), device=y.device, dtype=out_dtype)
    if M:
        tw = topk_weights.contiguous()
        _moe_combine_kernel[(M, triton.cdiv(N, BN))](y, tw, o, M, N, float(scale or 1.0), TOPK=topk, s_ym=y.stride(0),
                                                    s_wm=tw.stride(0), s_om=o.stride(0), BN=BN, HAS_SCALE=scale not in (None, 1.0),
                                                    num_warps=4, enable_fp_fusion=False)
    return o


# ---------------------------------------------------------------- routing: softmax top-k
@triton.jit
def _topk_softmax_kernel(g_ptr, w_ptr, id_ptr, E, s_gm, TOPK: tl.constexpr, RENORM: tl.constexpr, BE: tl.constexpr,
                          XV: tl.constexpr = False):
    """One token per program. p_e = 2^((l_e - max l) * log2(e)) in fp32 (the exp2 of the XA attention kernels); the k-th
    expert is the largest remaining p (ties: smallest expert id). RENORM: w_k = p_k / (p_0 + ... + p_{K-1}) summed in rank
    order; otherwise w_k = p_k / sum over all experts (tl.sum, one fixed reduction tree)."""
    m = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, BE)
    ok = e < E
    lg = tl.load(g_ptr + m * s_gm + e, mask=ok, other=float("-inf")).to(tl.float32)
    mx = tl.max(lg, axis=0)
    if XV:  # cross-vendor variant: software exp2 / fixed-point sum / refined division (xv_math)
        p = tl.where(ok, xv_exp2((lg - mx) * 1.4426950408889634), 0.0)
    else:
        p = tl.where(ok, tl.exp2((lg - mx) * 1.4426950408889634), 0.0)
    left = tl.where(ok, p, -1.0)
    s = 0.0
    for k in tl.static_range(0, TOPK):
        idx = tl.argmax(left, axis=0, tie_break_left=True)
        v = tl.sum(tl.where(e == idx, p, 0.0), axis=0)
        tl.store(id_ptr + m * TOPK + k, idx.to(tl.int32))
        tl.store(w_ptr + m * TOPK + k, v)
        s = s + v
        left = tl.where(e == idx, -1.0, left)
    if not RENORM:
        if XV:
            s = xv_sum(p, 0)
        else:
            s = tl.sum(p, axis=0)
    for k in tl.static_range(0, TOPK):
        v = tl.load(w_ptr + m * TOPK + k)
        if XV:
            tl.store(w_ptr + m * TOPK + k, xv_div(v, s))
        else:
            tl.store(w_ptr + m * TOPK + k, v / s)


def topk_softmax(gating, topk, renormalize):
    """[M, E] router logits -> (weights fp32 [M, topk], ids int32 [M, topk]) with the routing numerics above."""
    M, E = gating.shape
    w = torch.empty((M, topk), device=gating.device, dtype=torch.float32)
    ids = torch.empty((M, topk), device=gating.device, dtype=torch.int32)
    if M:
        _topk_softmax_kernel[(M,)](gating, w, ids, E, gating.stride(0), TOPK=topk, RENORM=bool(renormalize),
                                   BE=triton.next_power_of_2(E), XV=_XV, num_warps=1, enable_fp_fusion=False)
    return w, ids


# ---------------------------------------------------------------- SGLang integration
def enabled():
    """XA MoE replaces SGLang's routing and fused_experts whenever the XA GEMM is active (SGLANG_DET_XA_MOE=0 opts out),
    except inside the draft model's native scope (SGLANG_DET_DRAFT_NATIVE=1: the draft only proposes tokens, so its MoE
    layer may use SGLang's own kernels; the scope is entered at trace and CUDA-graph capture time)."""
    from sglang.srt.batch_invariant_ops import batch_invariant_ops as _bio

    return (os.environ.get("SGLANG_DET_XA21", "0") == "1" and os.environ.get("SGLANG_DET_XA_KERNEL", "bal8") == "bal8"
            and os.environ.get("SGLANG_DET_XA_MOE", "1") == "1" and _bio._NATIVE_DEPTH == 0)


_EXPS = {}          # (data_ptr, shape) of an expert weight -> its block exponents


def _exps(w):
    k = (w.data_ptr(), tuple(w.shape))
    e = _EXPS.get(k)
    if e is None:
        e = register_experts(w); _EXPS[k] = e
    return e


def register_model(model):
    """Register the block exponents of every FusedMoE layer's expert weights at load time (before CUDA graph capture)."""
    n = 0
    for mod in model.modules():
        for name in ("w13_weight", "w2_weight"):
            w = getattr(mod, name, None)
            if isinstance(w, torch.Tensor) and w.dim() == 3 and w.is_cuda and w.dtype in (torch.bfloat16, torch.float16):
                _exps(w); n += 1
    return n


_EXPS_CELL = {}


def _exps_cell(w, j, C):
    """contiguous block exponents of grid cell j (of C) of the expert weight w [E, N, K] (K / C a multiple of 128)"""
    key = (w.data_ptr(), tuple(w.shape), j, C)
    e = _EXPS_CELL.get(key)
    if e is None:
        full = _exps(w)
        nb = full.shape[2] // C
        e = _EXPS_CELL[key] = full[:, :, j * nb:(j + 1) * nb].contiguous()
    return e


def supported(w1, w2, *, quantized=False, activation="silu", is_gated=True, b1=None, b2=None, apply_router_weight_on_input=False,
              no_combine=False, extra=False):
    return (not quantized and activation == "silu" and is_gated and b1 is None and b2 is None and not apply_router_weight_on_input
            and not no_combine and not extra and w1.dim() == 3 and w2.dim() == 3 and w1.dtype in (torch.bfloat16, torch.float16)
            and w1.is_contiguous() and w2.is_contiguous())


# Launch configurations per GPU and token count M (speed only; every config gives the same bits:
# CUDA graphs, rotated DRAM-resident Qwen3.6-35B-A3B expert weights, all configs bit-equal). One row block size BM per batch
# (both projections share the alignment); (BN, BK, num_warps, num_stages) per projection. H100: M <= 128 -8..15%, M 1024 -26..29%;
# A5000 / A6000 (sm_86): M <= 256 -1..5%, M 1024 -14..27%.
_MOE_CFG = {
    (9, 0): ((128, 16, (32, 64, 4, 3), (32, 64, 4, 3)), (256, 16, (128, 64, 4, 2), (64, 64, 4, 2)),
             (1 << 62, 32, (128, 64, 4, 2), (128, 64, 4, 2))),
    (8, 6): ((256, 16, (32, 128, 4, 2), (32, 64, 4, 2)), (1 << 62, 32, (64, 128, 4, 2), (128, 128, 4, 2))),
}
_MOE_DEFAULT = ((1 << 62, 16, (64, 128, 4, 2), (64, 128, 4, 2)),)


def _moe_cfg(M, device):
    for lim, bm, c13, c2 in _MOE_CFG.get(_arch(device), _MOE_DEFAULT):
        if M <= lim:
            return bm, c13, c2


def fused_experts(hidden_states, w1, w2, topk_weights, topk_ids, routed_scaling_factor=None, inplace=False):
    """XA MoE: gate/up grouped GEMM -> SiLU-and-mul (the dense model's kernel) -> down grouped GEMM kept in fp32 ->
    rank-order fp32 combine. w1 [E, 2I, H], w2 [E, H, I] (this rank's shard under TP; [E, H/T, I*T] in the TP-invariant
    layout, see below)."""
    from sglang.srt.layers.activation import silu_and_mul
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size
    M, H = hidden_states.shape
    E, N13, _ = w1.shape
    topk = topk_ids.shape[1]
    BM, (bn1, bk1, nw1, ns1), (bn2, bk2, nw2, ns2) = _moe_cfg(M, hidden_states.device)
    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, BM, E)
    y13 = grouped_matmul(hidden_states, w1, _exps(w1), sorted_ids, expert_ids, num_post, M * topk, topk, out_dtype=hidden_states.dtype,
                         BM=BM, BN=bn1, BK=bk1, num_warps=nw1, num_stages=ns1)
    if _XV:
        from sglang.srt.batch_invariant_ops.xv_kernels import xv_silu_and_mul
        act = xv_silu_and_mul(y13)
    else:
        act = silu_and_mul(y13)
    Hl = w2.shape[1]
    if Hl != H:
        # TP-invariant layout (SGLANG_DET_TP_GATHER=1, FusedMoE.moe_tp_gather): w2 holds output columns
        # [r*H/T, (r+1)*H/T) over the FULL intermediate dimension. Gather every rank's intermediate columns (rank order =
        # natural order), run this rank's columns over the full K exactly as one GPU would, combine them, and return a
        # zero-filled full-width output; the layer's all-reduce then adds one non-zero value per element (exact).
        from sglang.srt.distributed import tensor_model_parallel_all_reduce
        from sglang.srt.runtime_context import get_parallel

        T = H // Hl
        r = get_parallel().moe_tp_rank
        Il = act.shape[-1]
        if os.environ.get("SGLANG_DET_TP_GATHER_AR", "0") == "1":
            full = torch.zeros((act.shape[0], Il * T), dtype=act.dtype, device=act.device)
            full[:, r * Il:(r + 1) * Il] = act
            act = tensor_model_parallel_all_reduce(full)
        else:
            act = get_parallel().tp_group.all_gather(act.contiguous(), dim=-1)
    if Hl == H:
        from sglang.srt.layers.linear import kgrid_cells_per_rank
        from sglang.srt.runtime_context import get_parallel

        C = kgrid_cells_per_rank(get_parallel().moe_tp_size)
        if C > 1:
            # SGLANG_DET_TP_KGRID: this rank's intermediate dimension holds C grid cells; each cell's down GEMM and combine
            # are run on their own and returned stacked [C, M, H] (the MoE block adds the shared expert cell by cell and
            # combines the cells, see Qwen2MoeSparseMoeBlock)
            Il = act.shape[-1]
            kc = Il // C
            assert kc % 128 == 0, (Il, C)
            outs = []
            for j in range(C):
                y2 = grouped_matmul(act[:, j * kc:(j + 1) * kc].contiguous(), w2[:, :, j * kc:(j + 1) * kc], _exps_cell(w2, j, C),
                                    sorted_ids, expert_ids, num_post, M * topk, 1, out_dtype=torch.float32,
                                    BM=BM, BN=bn2, BK=bk2, num_warps=nw2, num_stages=ns2)
                outs.append(moe_combine(y2, topk_weights, out_dtype=hidden_states.dtype, scale=routed_scaling_factor))
            return torch.stack(outs, dim=0)
    y2 = grouped_matmul(act, w2, _exps(w2), sorted_ids, expert_ids, num_post, M * topk, 1, out_dtype=torch.float32,
                        BM=BM, BN=bn2, BK=bk2, num_warps=nw2, num_stages=ns2)
    out = moe_combine(y2, topk_weights, out_dtype=hidden_states.dtype, scale=routed_scaling_factor)
    if Hl != H:
        full = torch.zeros((M, H), dtype=out.dtype, device=out.device)
        full[:, r * Hl:(r + 1) * Hl] = out
        out = full
    if inplace:
        hidden_states.copy_(out)
        return hidden_states
    return out
