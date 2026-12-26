import os

import torch
import triton

_LAUNCH_KW = dict(PDL=True, launch_pdl=True) if os.environ.get("SGLANG_DET_EXAMPLE_PDL", "0") == "1" else {}


@triton.jit
def matmul_kernel_persistent(a_ptr, b_ptr, c_ptr, M, N, K):
    pass


def bim_matmul(a, b):
    c = torch.empty((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
    matmul_kernel_persistent[(1,)](a, b, c, a.shape[0], b.shape[1], a.shape[1], **_LAUNCH_KW)
    return c
