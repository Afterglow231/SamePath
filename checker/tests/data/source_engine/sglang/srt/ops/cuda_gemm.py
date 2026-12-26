import ctypes
import os

import torch

ON = os.environ.get("SGLANG_DET_CUDA_GEMM", "0") == "1"
_SOURCE = r"""
__global__ void gemm_kernel(const float* a, const float* b, float* out, int n) {
  out[0] = __fmaf_rn(a[0], b[0], 0.f);
}
extern "C" void run_gemm(void* a, void* b, void* out, int n) {
  gemm_kernel<<<1, 1>>>((const float*)a, (const float*)b, (float*)out, n);
}
"""


def _library(path):
    lib = ctypes.CDLL(path)
    lib.run_gemm.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    return lib


def gemm(a, b, path):
    out = torch.empty(a.shape[0], b.shape[0], device=a.device)
    _library(path).run_gemm(a.data_ptr(), b.data_ptr(), out.data_ptr(), a.shape[1])
    return out
