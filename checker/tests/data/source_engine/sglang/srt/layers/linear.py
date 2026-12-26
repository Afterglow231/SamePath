import os

import torch
import torch.nn.functional as F

from sglang.srt.ops import cuda_gemm
from sglang.srt.ops.kernels import matmul
from sglang.srt.ops.tree_sum import tree_all_reduce

_ENABLED = os.environ.get("SGLANG_DET_LINEAR", "0") == "1"


class Linear(torch.nn.Module):
    def forward(self, x):
        if _ENABLED:
            if cuda_gemm.ON:
                return cuda_gemm.gemm(x, self.weight, self.path)
            return matmul(x, self.weight)
        return F.linear(x, self.weight)


class RowParallelLinear(Linear):
    def forward(self, x):
        y = super().forward(x)
        if self.group.world_size > 1:
            if _ENABLED:
                return tree_all_reduce(self.group, y)
            torch.distributed.all_reduce(y)
        return y


def stock_matmul(x, w):
    return torch.matmul(x, w)


def unquantized(x, w):
    if _ENABLED:
        return matmul(x, w)
    return stock_matmul(x, w)
