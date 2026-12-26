import os

import torch
import triton
import triton.language as tl

SCALE = 0.5


def _half(x):
    return x * SCALE


@triton.jit
def _dot_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    acc = tl.sum(tl.load(a_ptr + i, mask=i < n, other=0.0) * tl.load(b_ptr + i, mask=i < n, other=0.0))
    tl.store(out_ptr, _half(acc))


@triton.jit
def _norm_kernel(x_ptr, out_ptr, n):
    tl.store(out_ptr, tl.load(x_ptr) / n)


def pdl_supported():
    """PDL is a race of ours; the preset turns it off."""
    if os.environ.get("SGLANG_DET_PDL", "1") == "0":
        return False
    return torch.cuda.get_device_capability() >= (9, 0)


def matmul(a, b):
    out = torch.empty(a.shape[0], b.shape[0], device=a.device)
    _dot_kernel[(a.shape[0], b.shape[0])](a, b, out, a.shape[1], BLOCK=64, launch_pdl=pdl_supported())
    return out


def rms_norm(x):
    out = torch.empty_like(x)
    _norm_kernel[(x.shape[0],)](x, out, x.shape[1])
    return out
