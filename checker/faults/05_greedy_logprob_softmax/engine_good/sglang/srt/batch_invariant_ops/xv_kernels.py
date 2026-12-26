import torch
import triton
import triton.language as tl


@triton.jit
def _xv_log_softmax_kernel(x_ptr, y_ptr, V):
    pass


def xv_log_softmax(x):
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    _xv_log_softmax_kernel[(x.shape[0],)](x, out, x.shape[1], num_warps=8, enable_fp_fusion=False)
    return out
