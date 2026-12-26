"""bim_cells.py: fixed K grid cells inside the batch-invariant persistent GEMM (family tier).

SGLANG_DET_TP_KGRID=G splits a row-parallel weight's reduction dimension into G cells; a rank under TP computes G/TP of them.
Without this module every cell is its own GEMM (layers/linear.py _kgrid_forward: slice copies, C launches, a stack, then the
cell sum). Here one launch computes all of this rank's cells: each output tile runs the K loop of cell 0, rounds it to bf16,
then cell 1, ... and adds the rounded cells in fp32 in the grid order (cell order, or with SGLANG_DET_TP_KGRID_TREE the
pairwise tree (c0 + c1) + (c2 + c3)). Per cell the loads, tile, BLOCK_SIZE_K and the chained tl.dot are those of the
separate GEMM on that cell's K slice (batch_invariant_ops.matmul_kernel_persistent with K = K/C), so every output is
bit-identical to the split form."""
import os

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import batch_invariant_ops as _bio

_PAD16 = os.environ.get("SGLANG_DET_BIM_CELLS_PAD16", "auto")  # auto: Hopper only | 1: every GPU | 0: never
_HOPPER = {}


def _pad_rows(M: int, device) -> int:
    """Row count to launch with. On H100 this kernel runs ~2.5x slower when M > 16 is not a multiple of 16 (decode
    batches 24 / 40 / 56: 108 vs 44 us at K=6144, 285 vs 106 us at K=17408, N=5120, 4 cells; PRO 6000 shows no such
    step), so M is padded up to the next multiple of 16. Rows are independent (each output row reads only its own
    input row; the tile, BLOCK_SIZE_K and K loop are unchanged), so the real rows are bit-identical."""
    if _PAD16 == "0" or M <= 16 or M % 16 == 0:
        return M
    if _PAD16 == "auto":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        if idx not in _HOPPER:
            _HOPPER[idx] = torch.cuda.get_device_capability(idx)[0] == 9
        if not _HOPPER[idx]:
            return M
    return (M + 15) // 16 * 16


@triton.jit
def bim_cells_kernel(
    a_ptr, b_ptr, c_ptr, M, N, KC,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cc, stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr, CELLS: tl.constexpr, STACK: tl.constexpr, TREE: tl.constexpr, OUT_F32: tl.constexpr,
    A_LARGE: tl.constexpr, B_LARGE: tl.constexpr, C_LARGE: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(KC, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n
    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _bio._compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS)
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)

        tot = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        pr = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for j in tl.static_range(CELLS):
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for ki in range(k_tiles):
                if A_LARGE or B_LARGE:
                    offs_k = j * KC + ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
                else:
                    offs_k = j * KC + ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
                a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
                b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
                a = tl.load(a_ptrs, mask=offs_k_for_mask[None, :] < KC - ki * BLOCK_SIZE_K, other=0.0)
                b = tl.load(b_ptrs, mask=offs_k_for_mask[:, None] < KC - ki * BLOCK_SIZE_K, other=0.0)
                accumulator = tl.dot(a, b, accumulator)
            c = accumulator.to(tl.bfloat16)  # the separate GEMM's bf16 output for cell j
            if STACK:
                tl.store(c_ptrs + j * stride_cc, c, mask=c_mask)
            else:
                cf = c.to(tl.float32)
                if TREE:
                    if j % 2 == 0:
                        pr = cf
                    else:
                        pr = pr + cf
                    if j == 1:
                        tot = pr
                    if j == 3:
                        tot = tot + pr
                else:
                    if j == 0:
                        tot = cf
                    else:
                        tot = tot + cf
        if not STACK:
            if OUT_F32:
                tl.store(c_ptrs, tot, mask=c_mask)
            else:
                tl.store(c_ptrs, tot.to(tl.bfloat16), mask=c_mask)


def bim_cells_matmul(a: torch.Tensor, w: torch.Tensor, cells: int, stack: bool = False, tree: bool = False,
                     out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """a [M, K] bf16 @ w[N, K].T with K split into `cells` equal cells. stack=True: [cells, M, N] bf16, cell j = the
    separate GEMM on K slice j. stack=False: the cells rounded to bf16 and added in fp32 (cell order, or the pairwise
    tree with tree=True), stored as out_dtype (bf16: rounded once; fp32: the exact partial for a cross-rank sum)."""
    assert a.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and a.dim() == 2
    M, K = a.shape
    N = w.shape[0]
    assert w.shape[1] == K and K % cells == 0 and cells in (2, 3, 4) and not (tree and cells == 3), (a.shape, w.shape, cells)
    KC = K // cells
    Mp = _pad_rows(M, a.device)
    if Mp != M:
        ap = torch.empty((Mp, K), device=a.device, dtype=a.dtype)
        ap[:M].copy_(a)
        ap[M:].zero_()
        out = bim_cells_matmul(ap, w, cells, stack=stack, tree=tree, out_dtype=out_dtype)
        return out[:, :M].contiguous() if stack else out[:M]
    b = w.t()
    if stack:
        c = torch.empty((cells, M, N), device=a.device, dtype=torch.bfloat16)
        s_cc, s_cm, s_cn = c.stride()
    else:
        assert out_dtype in (torch.bfloat16, torch.float32)
        c = torch.empty((M, N), device=a.device, dtype=out_dtype)
        s_cc, (s_cm, s_cn) = 0, c.stride()
    if M == 0 or N == 0:
        return c
    num_sms = _bio.get_device_core_count()
    cfg = _bio._bim_select_cfg(a.dtype, M, N, KC)

    def grid(META):
        return (min(num_sms, triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"])),)

    _bio._launch_fit_smem(
        bim_cells_kernel,
        grid,
        (
            (a, b, c, M, N, KC, a.stride(0), a.stride(1), b.stride(0), b.stride(1), s_cc, s_cm, s_cn),
            dict(NUM_SMS=num_sms, CELLS=cells, STACK=stack, TREE=tree, OUT_F32=(not stack and out_dtype == torch.float32),
                 A_LARGE=a.numel() > 2**31, B_LARGE=w.numel() > 2**31, C_LARGE=c.numel() > 2**31),
        ),
        cfg,
    )
    return c
