"""tree_ar_cuda.py: one- and two-stage all-reduce in tree order over torch symmetric memory, as a small JIT-compiled CUDA
kernel (SGLANG_DET_TP_KGRID_TREE). Every rank copies its input (bf16 or fp32) into its symmetric buffer; a start barrier; every
block reads the same slice of all W ranks' buffers and adds them in fp32 as x0 + x1 (W = 2) or (x0 + x1) + (x2 + x3) (W = 4),
rounding once to bf16; an end barrier so no rank overwrites its buffer while a peer still reads it. Barriers use only remote
stores and local polling (no remote atomics, which PCIe P2P between root ports does not support); each block keeps its own
round counter in its signal pad, so the kernel is CUDA-graph replayable."""
import os

import torch

_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdlib>

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
  uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}

template <int W, bool IN_FP32>
__global__ void tree_ar_kernel(const void* __restrict__ in, __nv_bfloat16* __restrict__ out, const uint64_t* __restrict__ bufs,
                               const uint64_t* __restrict__ sigs, int rank, long long n) {
  constexpr int VE = IN_FP32 ? 4 : 8;   // elements per 16-byte vector
  const int nblk = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
  uint32_t* own = reinterpret_cast<uint32_t*>(sigs[rank]);
  __shared__ uint32_t flag_s;
  if (tid == 0) flag_s = own[3 * 64 * 8 + b] + 1;   // per-block round counter (local)
  __syncthreads();
  const uint32_t flag = flag_s;
  const long long stride = (long long)nblk * blockDim.x;
  const bool vec = (n % VE) == 0;
  // 1. this rank's input -> its symmetric buffer
  if (vec) {
    const int4* src = reinterpret_cast<const int4*>(in); int4* dst = reinterpret_cast<int4*>(bufs[rank]);
    for (long long i = (long long)b * blockDim.x + tid; i < n / VE; i += stride) dst[i] = src[i];
  } else if (IN_FP32) {
    float* dst = reinterpret_cast<float*>(bufs[rank]); const float* src = reinterpret_cast<const float*>(in);
    for (long long i = (long long)b * blockDim.x + tid; i < n; i += stride) dst[i] = src[i];
  } else {
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(bufs[rank]); const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(in);
    for (long long i = (long long)b * blockDim.x + tid; i < n; i += stride) dst[i] = src[i];
  }
  __threadfence_system();   // every thread: its own buffer writes reach the peers before any flag does
  __syncthreads();
  // 2. start barrier: tell every peer this block's slice is written, wait for theirs
  if (tid < W) {
    uint32_t* peer = reinterpret_cast<uint32_t*>(sigs[tid]);
    st_release_sys(peer + b * 8 + rank, flag);
    while (ld_acquire_sys(own + b * 8 + tid) != flag) {}
  }
  __syncthreads();
  // 3. tree-order fp32 sum of the W ranks' slices, rounded once (x0 + x1, or (x0 + x1) + (x2 + x3))
  if (vec) {
    for (long long i = (long long)b * blockDim.x + tid; i < n / VE; i += stride) {
      float v[W][VE];
#pragma unroll
      for (int r = 0; r < W; ++r) {
        int4 q = __ldcv(reinterpret_cast<const int4*>(bufs[r]) + i);
        if (IN_FP32) {
          const float* f = reinterpret_cast<const float*>(&q);
#pragma unroll
          for (int e = 0; e < VE; ++e) v[r][e] = f[e];
        } else {
          const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
          for (int k = 0; k < VE / 2; ++k) { float2 t = __bfloat1622float2(h[k]); v[r][2 * k] = t.x; v[r][2 * k + 1] = t.y; }
        }
      }
      __nv_bfloat162 o[VE / 2];
#pragma unroll
      for (int k = 0; k < VE / 2; ++k) {
        float s0, s1;
        if (W == 2) { s0 = v[0][2 * k] + v[1][2 * k]; s1 = v[0][2 * k + 1] + v[1][2 * k + 1]; }
        else {
          s0 = (v[0][2 * k] + v[1][2 * k]) + (v[W > 2 ? 2 : 0][2 * k] + v[W > 3 ? 3 : 0][2 * k]);
          s1 = (v[0][2 * k + 1] + v[1][2 * k + 1]) + (v[W > 2 ? 2 : 0][2 * k + 1] + v[W > 3 ? 3 : 0][2 * k + 1]);
        }
        o[k] = __floats2bfloat162_rn(s0, s1);
      }
      if (IN_FP32) reinterpret_cast<uint2*>(out)[i] = *reinterpret_cast<uint2*>(o);
      else reinterpret_cast<int4*>(out)[i] = *reinterpret_cast<int4*>(o);
    }
  } else {
    for (long long i = (long long)b * blockDim.x + tid; i < n; i += stride) {
      float v[W];
#pragma unroll
      for (int r = 0; r < W; ++r) {
        if (IN_FP32) v[r] = __ldcv(reinterpret_cast<const float*>(bufs[r]) + i);
        else { unsigned short u = __ldcv(reinterpret_cast<const unsigned short*>(bufs[r]) + i); v[r] = __bfloat162float(__ushort_as_bfloat16(u)); }
      }
      float s = (W == 2) ? (v[0] + v[1]) : ((v[0] + v[1]) + (v[W > 2 ? 2 : 0] + v[W > 3 ? 3 : 0]));
      out[i] = __float2bfloat16_rn(s);
    }
  }
  __syncthreads();
  // 4. end barrier: wait for all peers to read the slice before reusing the buffer
  if (tid < W) {
    __threadfence_system();
    uint32_t* peer = reinterpret_cast<uint32_t*>(sigs[tid]);
    st_release_sys(peer + 64 * 8 + b * 8 + rank, flag);
    while (ld_acquire_sys(own + 64 * 8 + b * 8 + tid) != flag) {}
  }
  if (tid == 0) own[3 * 64 * 8 + b] = flag;
}


// Two-stage tree all-reduce for four ranks (bf16 in / out): each rank adds ONE quarter of all four ranks' inputs in tree order
// (stage A, writes its quarter's bf16 result into its symmetric buffer after the input copy), then every rank reads the four
// quarters' results (stage B). Every rank reads 3/4 + 3/4 of the data from peers instead of 3x (one-shot). Same bits: each element
// is the same (x0 + x1) + (x2 + x3) rounded once.
__global__ void tree_ar2_kernel(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, const uint64_t* __restrict__ bufs,
                                const uint64_t* __restrict__ sigs, int rank, long long n) {
  const int nblk = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
  uint32_t* own = reinterpret_cast<uint32_t*>(sigs[rank]);
  __shared__ uint32_t flag_s;
  if (tid == 0) flag_s = own[3 * 64 * 8 + b] + 1;
  __syncthreads();
  const uint32_t flag = flag_s;
  const long long stride = (long long)nblk * blockDim.x;
  const long long q = n / 4, nvq = q / 8;          // quarter length (elements) and its 16-byte vectors
  {
    const int4* src = reinterpret_cast<const int4*>(in); int4* dst = reinterpret_cast<int4*>(bufs[rank]);
    // The peer barrier covers block b only. Stage A uses quarter-relative
    // indices, so every producer must traverse the same relative indices.
    for (long long i = (long long)b * blockDim.x + tid; i < nvq; i += stride) {
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        const long long j = part * nvq + i;
        dst[j] = src[j];
      }
    }
  }
  __threadfence_system();   // every thread: its own buffer writes reach the peers before any flag does
  __syncthreads();
  if (tid < 4) {
    st_release_sys(reinterpret_cast<uint32_t*>(sigs[tid]) + b * 8 + rank, flag);
    while (ld_acquire_sys(own + b * 8 + tid) != flag) {}
  }
  __syncthreads();
  // stage A: quarter `rank` of all four inputs -> tree sum -> this rank's result region (bufs[rank] + n elements)
  for (long long i = (long long)b * blockDim.x + tid; i < nvq; i += stride) {
    float v[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int4 x = __ldcv(reinterpret_cast<const int4*>(reinterpret_cast<const __nv_bfloat16*>(bufs[r]) + rank * q) + i);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&x);
#pragma unroll
      for (int k = 0; k < 4; ++k) { float2 t = __bfloat1622float2(h[k]); v[r][2 * k] = t.x; v[r][2 * k + 1] = t.y; }
    }
    __nv_bfloat162 o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      o[k] = __floats2bfloat162_rn((v[0][2 * k] + v[1][2 * k]) + (v[2][2 * k] + v[3][2 * k]),
                                   (v[0][2 * k + 1] + v[1][2 * k + 1]) + (v[2][2 * k + 1] + v[3][2 * k + 1]));
    reinterpret_cast<int4*>(reinterpret_cast<__nv_bfloat16*>(bufs[rank]) + n + rank * q)[i] = *reinterpret_cast<int4*>(o);
  }
  __threadfence_system();   // every thread: its own buffer writes reach the peers before any flag does
  __syncthreads();
  if (tid < 4) {
    st_release_sys(reinterpret_cast<uint32_t*>(sigs[tid]) + 2 * 64 * 8 + b * 8 + rank, flag);
    while (ld_acquire_sys(own + 2 * 64 * 8 + b * 8 + tid) != flag) {}
  }
  __syncthreads();
  // stage B: the four quarters' results -> out
#pragma unroll
  for (int qq = 0; qq < 4; ++qq) {
    const int4* src = reinterpret_cast<const int4*>(reinterpret_cast<const __nv_bfloat16*>(bufs[qq]) + n + qq * q);
    int4* dst = reinterpret_cast<int4*>(out + qq * q);
    for (long long i = (long long)b * blockDim.x + tid; i < nvq; i += stride) dst[i] = __ldcv(src + i);
  }
  __syncthreads();
  if (tid < 4) {
    __threadfence_system();
    st_release_sys(reinterpret_cast<uint32_t*>(sigs[tid]) + 64 * 8 + b * 8 + rank, flag);
    while (ld_acquire_sys(own + 64 * 8 + b * 8 + tid) != flag) {}
  }
  if (tid == 0) own[3 * 64 * 8 + b] = flag;
}

void tree_ar(torch::Tensor in, torch::Tensor out, int64_t bufs, int64_t sigs, int64_t rank, int64_t world, int64_t nblk) {
  TORCH_CHECK(world == 2 || world == 4, "tree reduction requires TP2 or TP4");
  TORCH_CHECK(rank >= 0 && rank < world && nblk >= 1 && nblk <= 64, "invalid tree geometry");
  const long long n = in.numel();
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool f32 = in.scalar_type() == at::kFloat;
  const int threads = 512;
  const uint64_t* B = reinterpret_cast<const uint64_t*>(bufs); const uint64_t* S = reinterpret_cast<const uint64_t*>(sigs);
  __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (world == 2) {
    if (f32) tree_ar_kernel<2, true><<<nblk, threads, 0, stream>>>(in.data_ptr(), O, B, S, (int)rank, n);
    else tree_ar_kernel<2, false><<<nblk, threads, 0, stream>>>(in.data_ptr(), O, B, S, (int)rank, n);
  } else if (!f32 && n % 32 == 0) {
    tree_ar2_kernel<<<nblk, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(in.data_ptr()), O, B, S, (int)rank, n);
  } else {
    if (f32) tree_ar_kernel<4, true><<<nblk, threads, 0, stream>>>(in.data_ptr(), O, B, S, (int)rank, n);
    else tree_ar_kernel<4, false><<<nblk, threads, 0, stream>>>(in.data_ptr(), O, B, S, (int)rank, n);
  }
}
'''
_EXT = None
PAD_BYTES = (3 * 64 * 8 + 64) * 4   # start / end / mid slots for 64 blocks x 8 ranks, + 64 per-block counters


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "{}.{}".format(*torch.cuda.get_device_capability()))
        from sglang._det_build import extension
        _EXT = extension(load_inline, "SGLANG_DET_TREE_AR_BUILD", name="det_tree_ar", cpp_sources="void tree_ar(torch::Tensor in, torch::Tensor out, int64_t bufs, int64_t sigs, int64_t rank, int64_t world, int64_t nblk);",
                           cuda_sources=_SRC, functions=["tree_ar"], verbose=False,
                           extra_cflags=["-O3", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"],
                           extra_cuda_cflags=["-O3", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"])
    return _EXT
