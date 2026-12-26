import torch
import triton


@triton.jit
def _tree_sum_kernel(x_ptr, y_ptr, H):
    pass


def tree_all_reduce(group, x):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    parts = group.all_gather(x)
    _tree_sum_kernel[(x.shape[0],)](parts, out, x.shape[1], enable_fp_fusion=False)
    return out
