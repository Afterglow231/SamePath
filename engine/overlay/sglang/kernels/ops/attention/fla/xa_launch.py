"""Launch configurations of the GDN chunk (prefill) kernels under SGLANG_DET_XA_DOT=1.

With XA_DOT every float tl.dot is an fp32 FMA chain on CUDA cores. The configurations tuned for tensor-core MMAs then
spill hundreds to thousands of registers per thread (e.g. recompute_w_u at 4 warps x 3 stages: 1104 spilled values on
RTX PRO 6000) and run 5-35x slower than needed. None of these kernels reduces across threads (no tl.sum), and the
parameters below only split output columns (BV, BK of recompute_w_u) or change warps / pipeline depth, so they do not
change any bit; chunk_o's BK walks K = 128 in sub-blocks with the accumulator passed into each dot, which is the same
per-element FMA chain as one dot over K into a zero accumulator. Every entry was checked bitwise against the shipped
configuration on the GPU it is for.
"""
import os

import torch

XA_DOT = os.environ.get("SGLANG_DET_XA_DOT", "0") == "1"

# compute capability -> kernel -> config
_TABLE = {
    (9, 0): dict(w_u=dict(num_warps=8, num_stages=1), chunk_h=dict(BV=64, num_warps=8, num_stages=1),
                 chunk_o=dict(BK=16, BV=64, num_warps=4, num_stages=1)),
    (12, 0): dict(w_u=dict(num_warps=8, num_stages=1), chunk_h=dict(BV=32, num_warps=8, num_stages=1),
                  chunk_o=dict(BK=16, BV=64, num_warps=4, num_stages=1)),
    (8, 6): dict(w_u=dict(num_warps=8, num_stages=1), chunk_h=dict(BV=32, num_warps=8, num_stages=1),
                 chunk_o=dict(BK=16, BV=64, num_warps=4, num_stages=1)),
}
_DEFAULT = (12, 0)
_CACHE = {}


def xa_cfg(name, device):
    """Launch config of kernel `name` under XA_DOT on `device`, or None when XA_DOT is off."""
    if not XA_DOT:
        return None
    idx = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    if idx not in _CACHE:
        _CACHE[idx] = _TABLE.get(torch.cuda.get_device_capability(idx), _TABLE[_DEFAULT])
    return _CACHE[idx][name]


def xa_h_kernel(t):
    """chunk_h kernel to launch: the jitted kernel (config passed explicitly) under XA_DOT, else the autotuned one."""
    from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64 as kern

    return kern.fn if xa_cfg("chunk_h", t.device) is not None else kern


def xa_o_kernel(t):
    from sglang.kernels.ops.attention.fla import chunk_o

    return chunk_o.chunk_fwd_kernel_o_xa if XA_DOT else chunk_o.chunk_fwd_kernel_o


def xa_o_launch(t):
    """Tile and launch config of the chunk_o kernel returned by xa_o_kernel (the shipped one: BK = K = 128)."""
    return xa_cfg("chunk_o", t.device) or dict(BK=128, BV=64, num_warps=4, num_stages=2)
