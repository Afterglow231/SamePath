"""kgrid_ops.py: one-kernel combine of fixed-K-grid cells (SGLANG_DET_TP_KGRID).
cells_sum(x[C, ...]) = round_to(x.dtype)( (((x[0] + x[1]) + x[2]) + ... ) in fp32 ), the same additions in the same order as the
PyTorch loop it replaces (fp32 adds, one round-to-nearest-even at the end), so the bits are identical; one launch instead of
about 2C elementwise kernels."""
import torch
import triton
import triton.language as tl


@triton.jit
def _cells_sum_kernel(x_ptr, y_ptr, n, C: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    acc = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    for j in tl.static_range(1, C):
        acc = acc + tl.load(x_ptr + j * n + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, acc.to(y_ptr.dtype.element_ty), mask=mask)


def cells_sum(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    C = x.shape[0]
    y = torch.empty(x.shape[1:], device=x.device, dtype=x.dtype)
    n = y.numel()
    if n:
        BLOCK = 1024
        _cells_sum_kernel[(triton.cdiv(n, BLOCK),)](x, y, n, C=C, BLOCK=BLOCK, num_warps=4)
    return y


def cells_sum_ref(x: torch.Tensor) -> torch.Tensor:
    acc = x[0].float()
    for j in range(1, x.shape[0]):
        acc = acc + x[j].float()
    return acc.to(x.dtype)


# ------------------------------------------------------------------------------------------------------------------------------
# Tree (pairwise) order, SGLANG_DET_TP_KGRID_TREE=1: the G = 4 bf16-rounded cells are added as
# (c0 + c1) + (c2 + c3) in fp32 and rounded once. TP = 4: every rank holds one cell, and the canonical all-reduce adds the four
# ranks in that order. TP = 2: every rank adds its own two cells in fp32 (no rounding) and the two fp32 partials are added
# across the ranks (one all-reduce, no cell gather). TP = 1: all four cells on one rank.
import os as _os


_TREE = _os.environ.get("SGLANG_DET_TP_KGRID_TREE", "0") == "1"


def tree_enabled() -> bool:
    return _TREE


@triton.jit
def _tree_sum_kernel(x_ptr, y_ptr, n, C: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    if C == 1:
        s = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    elif C == 2:
        s = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32) + tl.load(x_ptr + n + offs, mask=m, other=0.0).to(tl.float32)
    else:  # C == 4
        a = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32) + tl.load(x_ptr + n + offs, mask=m, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + 2 * n + offs, mask=m, other=0.0).to(tl.float32) + tl.load(x_ptr + 3 * n + offs, mask=m, other=0.0).to(tl.float32)
        s = a + b
    tl.store(y_ptr + offs, s.to(y_ptr.dtype.element_ty), mask=m)


def tree_sum(x: torch.Tensor, out_dtype=None) -> torch.Tensor:
    """x [C, ...] (C in 1, 2, 4) -> tree-order fp32 sum, cast once to out_dtype (default x.dtype; torch.float32 keeps it exact)"""
    x = x.contiguous()
    C = x.shape[0]
    assert C in (1, 2, 4), C
    y = torch.empty(x.shape[1:], device=x.device, dtype=out_dtype or x.dtype)
    n = y.numel()
    if n:
        _tree_sum_kernel[(triton.cdiv(n, 1024),)](x, y, n, C=C, BLOCK=1024, num_warps=4)
    return y


def tree_sum_ref(x: torch.Tensor, out_dtype=None) -> torch.Tensor:
    f = [x[j].float() for j in range(x.shape[0])]
    s = f[0] if len(f) == 1 else (f[0] + f[1]) if len(f) == 2 else ((f[0] + f[1]) + (f[2] + f[3]))
    return s.to(out_dtype or x.dtype)


_TREE_NBLK = 48
_TREE_MAX_NUMEL = 4 << 20   # fp32 elements (16 MB buffer)
_TREE_STATE = {}


def _agree(group, value):
    """Exchange initialization results on the TP control group, before GPU collectives."""
    replies = [None] * group.world_size
    torch.distributed.all_gather_object(replies, value, group=group.cpu_group)
    return replies


def _tree_state(group):
    """Cache one collective choice for the entire TP group."""
    key = group.unique_name
    if key in _TREE_STATE:
        return _TREE_STATE[key]
    if group.world_size not in (2, 4) or torch.cuda.is_current_stream_capturing():
        # First use during capture follows the same gather path on every rank.
        return None
    import logging
    import socket

    # Use device UUIDs, since CUDA_VISIBLE_DEVICES may differ across ranks.
    try:
        dev = torch.cuda.current_device()
        visible = {str(torch.cuda.get_device_properties(i).uuid): i for i in range(torch.cuda.device_count())}
        mine = str(torch.cuda.get_device_properties(dev).uuid)
        host = socket.gethostname()
    except Exception:
        visible, mine, host = {}, None, None
    peers = _agree(group, (host, mine))
    ready, reason = False, ""
    try:
        if (_os.environ.get("SGLANG_DET_TREE_AR_P2P", "1") != "1" or not mine
                or len(set(peers)) != group.world_size or any(
                    h != host or uuid not in visible or
                    (uuid != mine and not torch.cuda.can_device_access_peer(dev, visible[uuid]))
                    for h, uuid in peers)):
            raise RuntimeError("TP peers require a common P2P fabric")
        import torch.distributed._symmetric_memory as symm_mem
        from sglang.srt.batch_invariant_ops import tree_ar_cuda

        tree_ar_cuda.ext()
        symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), tree_ar_cuda.PAD_BYTES))
        with torch.inference_mode(False), torch.no_grad():
            buf = symm_mem.empty((_TREE_MAX_NUMEL,), dtype=torch.float32, device=torch.device("cuda", dev))
        ready = True
    except Exception as error:
        reason = str(error)
    if not all(_agree(group, ready)):
        logging.getLogger(__name__).info("TP group selected gather + tree sum (%s)", reason or "peer fallback")
        _TREE_STATE[key] = None
        return None

    # Once rendezvous starts, fail the group on errors. Never change paths locally.
    hdl = symm_mem.rendezvous(buf, group=group.device_group)
    valid = hdl.rank == group.rank_in_group and hdl.world_size == group.world_size
    if not all(_agree(group, valid)):
        raise RuntimeError("inconsistent TP symmetric-memory membership")
    st = dict(buf=buf, hdl=hdl, bufs=hdl.buffer_ptrs_dev, sig=hdl.signal_pad_ptrs_dev)
    _TREE_STATE[key] = st
    return st


def tree_all_reduce(group, x: torch.Tensor, out_dtype=None) -> torch.Tensor:
    """all ranks' x (bf16 or fp32, same shape) added in tree order in fp32, cast once to out_dtype (default x.dtype)"""
    out_dtype = out_dtype or x.dtype
    n = group.world_size
    if n == 1:
        return x.to(out_dtype)
    xc = x.contiguous()
    st = _tree_state(group) if xc.numel() <= _TREE_MAX_NUMEL and xc.dtype in (torch.float32, torch.bfloat16) else None
    if st is not None and out_dtype == torch.bfloat16:
        from sglang.srt.batch_invariant_ops import tree_ar_cuda

        y = torch.empty(xc.shape, dtype=out_dtype, device=xc.device)
        per_blk = 512 * (4 if xc.dtype == torch.float32 else 8)   # 512 threads x one 16-byte vector each
        nblk = max(1, min(_TREE_NBLK, (xc.numel() + per_blk - 1) // per_blk))
        tree_ar_cuda.ext().tree_ar(xc, y, st["bufs"], st["sig"], group.rank_in_group, n, nblk)
        return y
    flat = xc.view(-1)
    buf = torch.empty((n * flat.numel(),), dtype=flat.dtype, device=flat.device)
    group._all_gather_into_tensor(buf, flat)
    return tree_sum(buf.view((n,) + tuple(xc.shape)), out_dtype=out_dtype)


# SGLANG_DET_TP_KGRID_SKIPAR=1: a row-parallel K-grid layer whose caller all-reduces its output (reduce_results=False) keeps the
# cross-rank result on every rank and marks it; the caller's next all-reduce, which would add zeros from the other ranks
# (exact, so the same bits), is skipped. Fails loudly if the next all-reduce is on any other tensor or a marked output is
# never all-reduced, since the other ranks then hold the full result instead of zeros.
_PENDING = [None]


def mark_reduced(t):
    if _PENDING[0] is not None:
        raise RuntimeError("SGLANG_DET_TP_KGRID_SKIPAR: a K-grid output marked as already reduced was never all-reduced")
    _PENDING[0] = (t.data_ptr(), t.numel(), t.dtype)


def consume_reduced(x) -> bool:
    p = _PENDING[0]
    if p is None:
        return False
    _PENDING[0] = None
    if (x.data_ptr(), x.numel(), x.dtype) == p:
        return True
    raise RuntimeError("SGLANG_DET_TP_KGRID_SKIPAR: the all-reduce after a K-grid output is on another tensor")
