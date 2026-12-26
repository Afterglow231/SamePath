import torch
import triton


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr):
    pass


def tree_all_reduce(group, x):
    parts = group.all_gather(x)
    out = torch.empty_like(x)
    _add_kernel[(x.numel(),)](parts[0], parts[1], out)
    return out
