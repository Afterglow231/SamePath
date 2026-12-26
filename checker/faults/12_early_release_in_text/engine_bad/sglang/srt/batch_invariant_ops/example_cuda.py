import os

import torch

_EARLY = os.environ.get("SGLANG_DET_EXAMPLE_EARLY", "0")
_SRC = r"""
__global__ void example_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
#if EARLY
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  y[threadIdx.x] = x[threadIdx.x];
#if !EARLY
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
"""


def _ext():
    return torch.utils.cpp_extension.load_inline(name="example_kernel_ext", cpp_sources=[""], cuda_sources=[_SRC], functions=["example_kernel"],
                                                 extra_compile_args={"nvcc": ["-DEARLY=" + _EARLY]})


def example_kernel(x, y):
    _ext().example_kernel(x, y, x.shape[0])
