"""XA-bal8 on Hopper wgmma (H100, SGLANG_DET_XA_WGMMA=1): the same bits as the Triton bal8 kernels in xa_bal8.py.

y[m, n] = sum over 128-wide K blocks b, in increasing b, of RN_f32(S_b) * 2^(ea[m, b] + eb[n, b] - 42) (+ bias[n]), with
S_b = T_hi 2^24 + T_lo 2^8 from the eight exact int8 digit products of the pre-sliced planes (see xa_bal8.py):
    T_hi = (hh << 8) + hm + mh ,  T_lo = ((hl + mm + lh) << 8) + ml + lm
Here every product runs as a wgmma m64nBTk32 .s32.s8.s8 (weight rows on the 64-row side, BT tokens on the N side) into
four exact int32 accumulators per block (A1 = hh, A2 = hm + mh, A3 = hl + mm + lh, A4 = ml + lm; integer sums do not
depend on the order the tensor core adds them in), T_hi = A1 * 256 + A2, T_lo = A3 * 256 + A4, then the same
instructions the Triton kernels compile to on H100 (C64 path, enable_fp_fusion=False): cvt.rn.f32.s64, mul.rn.f32 by
the power of two built from the exponent bits, add.rn.f32 into the fp32 accumulator in increasing b; bias by add.rn;
output by cvt.rn. So the result is bit-identical to every other bal8 kernel on every GPU.

Pipeline: one producer warp issues TMA loads (128-byte swizzle) of one K block of the three weight planes (64 x 128)
and the three activation planes (BT x 128) per stage; one consumer warpgroup runs 32 wgmmas per block, releases the
stage, converts. Two CTAs per SM so one converts while the other multiplies. Grid: (N / 64) x (M / BT), token tiles of
one weight tile adjacent (the weight tile is read from DRAM once, then from L2).
"""
import os

import torch

_NS = (8, 16, 32, 48, 64)


def _wgmma_rs_src(n):
    r = n // 2
    regs = ", ".join(f"%{i}" for i in range(r))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(r))
    return (f"DEV void wgmma_rs_n{n}(int* d, const uint32_t* a, uint64_t db, int acc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 5}, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k32.s32.s8.s8 {{{regs}}}, {{%{r}, %{r + 1}, %{r + 2}, %{r + 3}}}, %{r + 4}, p;\\n}}\\n"\n'
            f'               : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));\n}}\n')


def _wgmma_src(n):
    r = n // 2
    regs = ", ".join(f"%{i}" for i in range(r))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(r))
    return (f"DEV void wgmma_n{n}(int* d, uint64_t da, uint64_t db, int acc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k32.s32.s8.s8 {{{regs}}}, %{r}, %{r + 1}, p;\\n}}\\n"\n'
            f'               : {outs} : "l"(da), "l"(db), "r"(acc));\n}}\n')


_SRC = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#define DEV __device__ __forceinline__

DEV uint32_t s32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* b, unsigned c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(s32(b)), "r"(c) : "memory"); }
DEV void mbar_expect(uint64_t* b, unsigned tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(s32(b)), "r"(tx) : "memory"); }
DEV void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(s32(b)) : "memory"); }
DEV void mbar_wait(uint64_t* b, unsigned ph) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n"
               :: "r"(s32(b)), "r"(ph) : "memory"); }
DEV void tma2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(s32(dst)), "l"((uint64_t)m), "r"(s32(bar)), "r"(c0), "r"(c1) : "memory"); }
DEV uint64_t desc_sw128(const void* p) {   // K-major, 128-byte swizzle, 8-row groups 1024 bytes apart
  uint64_t a = s32(p);
  return ((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEV void reg_fence(int& x) { asm volatile("" : "+r"(x) :: "memory"); }

@@WGMMA@@

template <int BT> DEV void wgmma_bt(int* d, uint64_t da, uint64_t db, int acc) {
  if constexpr (BT == 8) wgmma_n8(d, da, db, acc);
  else if constexpr (BT == 16) wgmma_n16(d, da, db, acc);
  else if constexpr (BT == 32) wgmma_n32(d, da, db, acc);
  else if constexpr (BT == 48) wgmma_n48(d, da, db, acc);
  else wgmma_n64(d, da, db, acc);
}

template <typename T> DEV T to_out(float v);
template <> DEV float to_out<float>(float v) { return v; }
template <> DEV __nv_bfloat16 to_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <> DEV __half to_out<__half>(float v) { return __float2half_rn(v); }

DEV float bias_at(const void* p, int kind, int n) {
  if (kind == 1) return __bfloat162float(((const __nv_bfloat16*)p)[n]);
  if (kind == 2) return __half2float(((const __half*)p)[n]);
  return ((const float*)p)[n];
}

constexpr int BW = 64;

template <int BT> DEV void wgmma_rs(int* d, const uint32_t* a, uint64_t db, int acc) {
  if constexpr (BT == 8) wgmma_rs_n8(d, a, db, acc);
  else if constexpr (BT == 16) wgmma_rs_n16(d, a, db, acc);
  else if constexpr (BT == 32) wgmma_rs_n32(d, a, db, acc);
  else if constexpr (BT == 48) wgmma_rs_n48(d, a, db, acc);
  else wgmma_rs_n64(d, a, db, acc);
}

// weight digit fragments of one stage, all 4 k-steps x 3 planes, register layout of wgmma's A operand (8-bit):
// warp w holds rows 16w..16w+15; a0 (row l/4, bytes 4(l%4)..+3), a1 (row +8), a2 (k +16), a3 (row +8, k +16);
// ldmatrix.x4 lanes 8i..8i+7 address the rows of matrix i; tiles are TMA 128-byte swizzled (16-byte chunk c of row r
// at r * 128 + ((c ^ (r & 7)) << 4))
DEV void load_frags(uint32_t (&F)[4][3][4], const uint8_t* st, int warp, int lane) {
  const int mat = lane >> 3, r = warp * 16 + ((mat & 1) << 3) + (lane & 7);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int c = 2 * ks + (mat >> 1);
    const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const uint32_t a = s32(st + p * BW * 128) + off;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                   : "=r"(F[ks][p][0]), "=r"(F[ks][p][1]), "=r"(F[ks][p][2]), "=r"(F[ks][p][3]) : "r"(a));
    }
  }
}

template <int BT> DEV void fence_block(int (&C)[4][BT / 2], uint32_t (&F)[4][3][4]) {
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int i = 0; i < BT / 2; ++i) reg_fence(C[q][i]);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks)
#pragma unroll
    for (int p = 0; p < 3; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(F[ks][p][i]) :: "memory");
}

// the 32 wgmmas of one 128-K block: C0 = hh, C1 = hm + mh, C2 = hl + mm + lh, C3 = ml + lm (weight digit first)
template <int BT> DEV void issue_block(int (&C)[4][BT / 2], const uint32_t (&F)[4][3][4], const uint8_t* xs) {
  constexpr int XB = BT * 128;
  const uint64_t dXh = desc_sw128(xs), dXm = desc_sw128(xs + XB), dXl = desc_sw128(xs + 2 * XB);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint64_t o = (uint64_t)(ks * 2);
    const int z = ks > 0;
    wgmma_rs<BT>(C[0], F[ks][0], dXh + o, z);
    wgmma_rs<BT>(C[1], F[ks][0], dXm + o, z); wgmma_rs<BT>(C[1], F[ks][1], dXh + o, 1);
    wgmma_rs<BT>(C[2], F[ks][0], dXl + o, z); wgmma_rs<BT>(C[2], F[ks][1], dXm + o, 1); wgmma_rs<BT>(C[2], F[ks][2], dXh + o, 1);
    wgmma_rs<BT>(C[3], F[ks][1], dXl + o, z); wgmma_rs<BT>(C[3], F[ks][2], dXm + o, 1);
  }
}

// the same 32 wgmmas with the weight digits read from shared memory (wide token tiles: no room for the fragments)
template <int BT> DEV void issue_block_ss(int (&C)[4][BT / 2], const uint8_t* st) {
  constexpr int WB = BW * 128, XB = BT * 128;
  const uint64_t dWh = desc_sw128(st), dWm = desc_sw128(st + WB), dWl = desc_sw128(st + 2 * WB);
  const uint64_t dXh = desc_sw128(st + 3 * WB), dXm = desc_sw128(st + 3 * WB + XB), dXl = desc_sw128(st + 3 * WB + 2 * XB);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint64_t o = (uint64_t)(ks * 2);
    const int z = ks > 0;
    wgmma_bt<BT>(C[0], dWh + o, dXh + o, z);
    wgmma_bt<BT>(C[1], dWh + o, dXm + o, z); wgmma_bt<BT>(C[1], dWm + o, dXh + o, 1);
    wgmma_bt<BT>(C[2], dWh + o, dXl + o, z); wgmma_bt<BT>(C[2], dWm + o, dXm + o, 1); wgmma_bt<BT>(C[2], dWl + o, dXh + o, 1);
    wgmma_bt<BT>(C[3], dWm + o, dXl + o, z); wgmma_bt<BT>(C[3], dWl + o, dXm + o, 1);
  }
}

template <int BT> DEV void fence_acc(int (&C)[4][BT / 2]) {
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int i = 0; i < BT / 2; ++i) reg_fence(C[q][i]);
}

// exact conversion and fp32 accumulation of one block, the instructions of the Triton kernels (C64 path)
template <int BT> DEV void convert_block(const int (&C)[4][BT / 2], float (&acc)[BT / 2], const int (&ea)[BT / 4], int eb0, int eb1) {
#pragma unroll
  for (int j = 0; j < BT / 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = 4 * j + 2 * h + q;
        const int th = C[0][i] * 256 + C[1][i], tl = C[2][i] * 256 + C[3][i];
        const long long S = ((long long)th << 24) + ((long long)tl << 8);
        const float f = __ll2float_rn(S);
        const int e = ea[2 * j + q] + (h ? eb1 : eb0) - 42;
        acc[i] = __fadd_rn(acc[i], __fmul_rn(f, __int_as_float((e + 127) << 23)));
      }
}

template <int BT> DEV void load_exps(int (&ea)[BT / 4], int& eb0, int& eb1, const int* ae, const int* be, int b, int NB, int M, int N,
                                     int r0, int cb) {
  eb0 = r0 < N ? be[(long long)r0 * NB + b] : 0;
  eb1 = r0 + 8 < N ? be[(long long)(r0 + 8) * NB + b] : 0;
#pragma unroll
  for (int j = 0; j < BT / 8; ++j)
#pragma unroll
    for (int q = 0; q < 2; ++q) { const int c = cb + 8 * j + q; ea[2 * j + q] = c < M ? ae[(long long)c * NB + b] : 0; }
}

// two accumulators per block instead of four: wgmma adds into the existing accumulator, so
//   group 1: Chi = sum hh, Clo = sum (hl + mm + lh); wait; Chi *= 256, Clo *= 256 (exact: |hh| sums <= 2^19, |hl + mm + lh|
//   sums <= 2^22); group 2: Chi += sum (hm + mh) -> T_hi, Clo += sum (ml + lm) -> T_lo. The same integers as the fold.
template <int BT> DEV void issue_g1(int (&Ch)[BT / 2], int (&Cl)[BT / 2], const uint32_t (&F)[4][3][4], const uint8_t* xs) {
  constexpr int XB = BT * 128;
  const uint64_t dXh = desc_sw128(xs), dXm = desc_sw128(xs + XB), dXl = desc_sw128(xs + 2 * XB);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint64_t o = (uint64_t)(ks * 2);
    const int z = ks > 0;
    wgmma_rs<BT>(Ch, F[ks][0], dXh + o, z);
    wgmma_rs<BT>(Cl, F[ks][0], dXl + o, z); wgmma_rs<BT>(Cl, F[ks][1], dXm + o, 1); wgmma_rs<BT>(Cl, F[ks][2], dXh + o, 1);
  }
}
template <int BT> DEV void issue_g2(int (&Ch)[BT / 2], int (&Cl)[BT / 2], const uint32_t (&F)[4][3][4], const uint8_t* xs) {
  constexpr int XB = BT * 128;
  const uint64_t dXh = desc_sw128(xs), dXm = desc_sw128(xs + XB), dXl = desc_sw128(xs + 2 * XB);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint64_t o = (uint64_t)(ks * 2);
    wgmma_rs<BT>(Ch, F[ks][0], dXm + o, 1); wgmma_rs<BT>(Ch, F[ks][1], dXh + o, 1);
    wgmma_rs<BT>(Cl, F[ks][1], dXl + o, 1); wgmma_rs<BT>(Cl, F[ks][2], dXm + o, 1);
  }
}
template <int BT> DEV void fence2(int (&Ch)[BT / 2], int (&Cl)[BT / 2], uint32_t (&F)[4][3][4]) {
#pragma unroll
  for (int i = 0; i < BT / 2; ++i) { reg_fence(Ch[i]); reg_fence(Cl[i]); }
#pragma unroll
  for (int ks = 0; ks < 4; ++ks)
#pragma unroll
    for (int p = 0; p < 3; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(F[ks][p][i]) :: "memory");
}
template <int BT> DEV void block_terms2(const int (&Ch)[BT / 2], const int (&Cl)[BT / 2], float (&t)[BT / 2], const int (&ea)[BT / 4],
                                        int eb0, int eb1) {
#pragma unroll
  for (int j = 0; j < BT / 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = 4 * j + 2 * h + q;
        const long long S = ((long long)Ch[i] << 24) + ((long long)Cl[i] << 8);
        const int e = ea[2 * j + q] + (h ? eb1 : eb0) - 42;
        t[i] = __fmul_rn(__ll2float_rn(S), __int_as_float((e + 127) << 23));
      }
}

DEV void nb_arrive(int id) { asm volatile("bar.arrive %0, 256;" :: "r"(id) : "memory"); }
DEV void nb_sync(int id) { asm volatile("bar.sync %0, 256;" :: "r"(id) : "memory"); }

// RN(S) * 2^(ea + eb - 42) of one block, per accumulator element (the term the fp32 accumulator adds)
template <int BT> DEV void block_terms(const int (&C)[4][BT / 2], float (&t)[BT / 2], const int (&ea)[BT / 4], int eb0, int eb1) {
#pragma unroll
  for (int j = 0; j < BT / 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = 4 * j + 2 * h + q;
        const int th = C[0][i] * 256 + C[1][i], tl = C[2][i] * 256 + C[3][i];
        const long long S = ((long long)th << 24) + ((long long)tl << 8);
        const int e = ea[2 * j + q] + (h ? eb1 : eb0) - 42;
        t[i] = __fmul_rn(__ll2float_rn(S), __int_as_float((e + 127) << 23));
      }
}

// Two consumer warpgroups take alternate 128-K blocks of the same 64 x BT output tile: warpgroup 0 the even blocks,
// warpgroup 1 the odd ones. Each multiplies its block (32 wgmmas, then waits for them: no accumulator is read while
// a wgmma is in flight), converts it to its fp32 term; warpgroup 0 passes its term through shared memory (two slots,
// named barriers), warpgroup 1 adds term 2p, then its own term 2p + 1, to the fp32 accumulator: the additions of the
// single-pass kernels in the same order. While one warpgroup converts, the other's wgmmas run.
template <int BT, int STAGES, bool RS, bool TWO, typename OutT>
__global__ void __launch_bounds__(384, 1) xa_wg_kernel(
    const __grid_constant__ CUtensorMap tWh, const __grid_constant__ CUtensorMap tWm, const __grid_constant__ CUtensorMap tWl,
    const __grid_constant__ CUtensorMap tXh, const __grid_constant__ CUtensorMap tXm, const __grid_constant__ CUtensorMap tXl,
    const int* __restrict__ ae, const int* __restrict__ be, OutT* __restrict__ y, const void* __restrict__ bias, int bias_kind,
    int M, int N, int NB, long long s_ym, long long s_yn, int n_tt) {
  constexpr int WB = BW * 128, XB = BT * 128, SB = 3 * WB + 3 * XB, R = BT / 2;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  float* slots = (float*)(smem + STAGES * SB);                  // [2][R][128]
  uint64_t* full = (uint64_t*)(slots + 2 * R * 128);
  uint64_t* empty = full + STAGES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wt = blockIdx.x / n_tt, tt = blockIdx.x % n_tt;
  const int n0 = wt * BW, m0 = tt * BT;
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 128); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp >= 8) {                         // producer warpgroup: one thread issues the loads; registers to the consumers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == 8 && lane == 0) {
      for (int b = 0; b < NB; ++b) {
        const int s = b % STAGES;
        if (b >= STAGES) mbar_wait(&empty[s], ((b / STAGES) - 1) & 1);
        uint8_t* st = smem + s * SB;
        mbar_expect(&full[s], SB);
        const int k0 = b * 128;
        tma2d(st, &tWh, &full[s], k0, n0);
        tma2d(st + WB, &tWm, &full[s], k0, n0);
        tma2d(st + 2 * WB, &tWl, &full[s], k0, n0);
        tma2d(st + 3 * WB, &tXh, &full[s], k0, m0);
        tma2d(st + 3 * WB + XB, &tXm, &full[s], k0, m0);
        tma2d(st + 3 * WB + 2 * XB, &tXl, &full[s], k0, m0);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int wg = warp >> 2, w4 = warp & 3, t128 = tid & 127;
  const int r0 = n0 + w4 * 16 + (lane >> 2), cb = m0 + 2 * (lane & 3);
  int C[4][R];
  uint32_t F[4][3][4];
  float t[R], acc[R];
  int ea[BT / 4], eb0, eb1;
#pragma unroll
  for (int i = 0; i < R; ++i) { acc[i] = 0.f; C[0][i] = C[1][i] = C[2][i] = C[3][i] = 0; }
  const int NP = NB / 2;
  for (int p = 0; p < NP; ++p) {
    const int b = 2 * p + wg, s = b % STAGES;
    load_exps<BT>(ea, eb0, eb1, ae, be, b, NB, M, N, r0, cb);
    mbar_wait(&full[s], (b / STAGES) & 1);
    const uint8_t* st = smem + s * SB;
    if constexpr (TWO) {
      load_frags(F, st, w4, lane);
      fence2<BT>(C[0], C[1], F);
      wg_fence();
      issue_g1<BT>(C[0], C[1], F, st + 3 * WB);
      wg_commit();
      wg_wait0();
      fence2<BT>(C[0], C[1], F);
#pragma unroll
      for (int i = 0; i < R; ++i) { C[0][i] *= 256; C[1][i] *= 256; }
      fence2<BT>(C[0], C[1], F);
      wg_fence();
      issue_g2<BT>(C[0], C[1], F, st + 3 * WB);
      wg_commit();
      wg_wait0();
      fence2<BT>(C[0], C[1], F);
    } else if constexpr (RS) {
      load_frags(F, st, w4, lane);
      fence_block<BT>(C, F);
      wg_fence();
      issue_block<BT>(C, F, st + 3 * WB);
      wg_commit();
      wg_wait0();
      fence_block<BT>(C, F);
    } else {
      fence_acc<BT>(C);
      wg_fence();
      issue_block_ss<BT>(C, st);
      wg_commit();
      wg_wait0();
      fence_acc<BT>(C);
    }
    mbar_arrive(&empty[s]);
    if constexpr (TWO) block_terms2<BT>(C[0], C[1], t, ea, eb0, eb1);
    else block_terms<BT>(C, t, ea, eb0, eb1);
    float* slot = slots + (p & 1) * R * 128;
    if (wg == 0) {
      if (p >= 2) nb_sync(3 + (p & 1));           // slot consumed by warpgroup 1 two pairs ago
#pragma unroll
      for (int i = 0; i < R; ++i) slot[i * 128 + t128] = t[i];
      nb_arrive(1 + (p & 1));
    } else {
      nb_sync(1 + (p & 1));
#pragma unroll
      for (int i = 0; i < R; ++i) acc[i] = __fadd_rn(acc[i], slot[i * 128 + t128]);
      if (p < NP - 2) nb_arrive(3 + (p & 1));
#pragma unroll
      for (int i = 0; i < R; ++i) acc[i] = __fadd_rn(acc[i], t[i]);
    }
  }
  if (wg == 0) return;
#pragma unroll
  for (int j = 0; j < BT / 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = 4 * j + 2 * h + q;
        const int n = r0 + 8 * h, m = cb + 8 * j + q;
        if (n < N && m < M) {
          float v = acc[i];
          if (bias_kind) v = __fadd_rn(v, bias_at(bias, bias_kind, n));
          y[(long long)m * s_ym + (long long)n * s_yn] = to_out<OutT>(v);
        }
      }
}

// ---- bf16-weight variant: the weight is read as bf16 (2 bytes / parameter instead of 3 for the digit planes) and
// sliced into its digits in registers, exactly as xa_bal8._bal_slices / _bal_hpre_kernel do with the registered block
// exponent eb: q = trunc(w * 2^(21 - eb)), lo = ((q + 128) & 255) - 128, r = (q - lo) >> 8, mid = ((r + 128) & 255) - 128,
// hi = (r - mid) >> 8 -- the bytes of the pre-sliced planes. The tile is loaded by TMA as two 64-column boxes with the
// 128-byte swizzle; each thread reads the 16 weights of its A fragments per k-step.
DEV void digits4(uint2 v, float sc, uint32_t& h, uint32_t& m, uint32_t& l) {
  h = m = l = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t bits = ((j < 2 ? v.x : v.y) >> (16 * (j & 1))) & 0xFFFFu;
    const int q = __float2int_rz(__fmul_rn(__uint_as_float(bits << 16), sc));
    const int lo = ((q + 128) & 255) - 128, r = (q - lo) >> 8, mi = ((r + 128) & 255) - 128, hi = (r - mi) >> 8;
    h |= (uint32_t)(hi & 255) << (8 * j); m |= (uint32_t)(mi & 255) << (8 * j); l |= (uint32_t)(lo & 255) << (8 * j);
  }
}

DEV void bf16_frags(uint32_t (&F)[4][3][4], const uint8_t* wt, int w4, int lane, float sc0, float sc1) {
  const int ra = w4 * 16 + (lane >> 2);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf)
#pragma unroll
      for (int rs = 0; rs < 2; ++rs) {
        const int r = ra + 8 * rs, k = 32 * ks + 16 * hf + 4 * (lane & 3), kk = k & 63;
        const uint8_t* a = wt + (k >> 6) * 8192 + r * 128 + ((((kk >> 3) ^ (r & 7)) << 4) | ((kk & 7) << 1));
        const uint2 v = *reinterpret_cast<const uint2*>(a);
        const int idx = 2 * hf + rs;
        digits4(v, rs ? sc1 : sc0, F[ks][0][idx], F[ks][1][idx], F[ks][2][idx]);
      }
}

template <int BT, int STAGES, typename OutT>
__global__ void __launch_bounds__(384, 1) xa_wgh_kernel(
    const __grid_constant__ CUtensorMap tW, const __grid_constant__ CUtensorMap tXh, const __grid_constant__ CUtensorMap tXm,
    const __grid_constant__ CUtensorMap tXl, const int* __restrict__ ae, const int* __restrict__ be, OutT* __restrict__ y,
    const void* __restrict__ bias, int bias_kind, int M, int N, int NB, long long s_ym, long long s_yn, int n_tt) {
  constexpr int WB = BW * 128 * 2, XB = BT * 128, SB = WB + 3 * XB, R = BT / 2;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  float* slots = (float*)(smem + STAGES * SB);
  uint64_t* full = (uint64_t*)(slots + 2 * R * 128);
  uint64_t* empty = full + STAGES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wt = blockIdx.x / n_tt, tt = blockIdx.x % n_tt;
  const int n0 = wt * BW, m0 = tt * BT;
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 128); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == 8 && lane == 0) {
      for (int b = 0; b < NB; ++b) {
        const int s = b % STAGES;
        if (b >= STAGES) mbar_wait(&empty[s], ((b / STAGES) - 1) & 1);
        uint8_t* st = smem + s * SB;
        mbar_expect(&full[s], SB);
        const int k0 = b * 128;
        tma2d(st, &tW, &full[s], k0, n0);
        tma2d(st + WB / 2, &tW, &full[s], k0 + 64, n0);
        tma2d(st + WB, &tXh, &full[s], k0, m0);
        tma2d(st + WB + XB, &tXm, &full[s], k0, m0);
        tma2d(st + WB + 2 * XB, &tXl, &full[s], k0, m0);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int wg = warp >> 2, w4 = warp & 3, t128 = tid & 127;
  const int r0 = n0 + w4 * 16 + (lane >> 2), cb = m0 + 2 * (lane & 3);
  int C[4][R];
  uint32_t F[4][3][4];
  float t[R], acc[R];
  int ea[BT / 4], eb0, eb1;
#pragma unroll
  for (int i = 0; i < R; ++i) { acc[i] = 0.f; C[0][i] = C[1][i] = C[2][i] = C[3][i] = 0; }
  const int NP = NB / 2;
  for (int p = 0; p < NP; ++p) {
    const int b = 2 * p + wg, s = b % STAGES;
    load_exps<BT>(ea, eb0, eb1, ae, be, b, NB, M, N, r0, cb);
    mbar_wait(&full[s], (b / STAGES) & 1);
    const uint8_t* st = smem + s * SB;
    bf16_frags(F, st, w4, lane, __int_as_float((21 - eb0 + 127) << 23), __int_as_float((21 - eb1 + 127) << 23));
    fence_block<BT>(C, F);
    wg_fence();
    issue_block<BT>(C, F, st + WB);
    wg_commit();
    wg_wait0();
    fence_block<BT>(C, F);
    mbar_arrive(&empty[s]);
    block_terms<BT>(C, t, ea, eb0, eb1);
    float* slot = slots + (p & 1) * R * 128;
    if (wg == 0) {
      if (p >= 2) nb_sync(3 + (p & 1));
#pragma unroll
      for (int i = 0; i < R; ++i) slot[i * 128 + t128] = t[i];
      nb_arrive(1 + (p & 1));
    } else {
      nb_sync(1 + (p & 1));
#pragma unroll
      for (int i = 0; i < R; ++i) acc[i] = __fadd_rn(acc[i], slot[i * 128 + t128]);
      if (p < NP - 2) nb_arrive(3 + (p & 1));
#pragma unroll
      for (int i = 0; i < R; ++i) acc[i] = __fadd_rn(acc[i], t[i]);
    }
  }
  if (wg == 0) return;
#pragma unroll
  for (int j = 0; j < BT / 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = 4 * j + 2 * h + q;
        const int n = r0 + 8 * h, m = cb + 8 * j + q;
        if (n < N && m < M) {
          float v = acc[i];
          if (bias_kind) v = __fadd_rn(v, bias_at(bias, bias_kind, n));
          y[(long long)m * s_ym + (long long)n * s_yn] = to_out<OutT>(v);
        }
      }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p != nullptr, "xa_wgmma: cuTensorMapEncodeTiled unavailable");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

static CUtensorMap plane_map(const torch::Tensor& t, int rows) {
  TORCH_CHECK(t.dtype() == torch::kInt8 && t.dim() == 2 && t.stride(1) == 1, "xa_wgmma: int8 [R, K] planes with unit K stride");
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)t.stride(0)};
  cuuint32_t box[2] = {128u, (cuuint32_t)rows};
  cuuint32_t es[2] = {1u, 1u};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, t.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "xa_wgmma: cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}

template <int BT, int STAGES, bool RS, typename OutT, bool TWO = false>
static void launch(const CUtensorMap* mp, const torch::Tensor& xe, const torch::Tensor& we, torch::Tensor& y, const void* bp,
                   int bk, int M, int N, int NB, cudaStream_t st) {
  constexpr int SB = 3 * BW * 128 + 3 * BT * 128;
  const int smem = STAGES * SB + 1024 + 2 * (BT / 2) * 128 * 4 + 2 * STAGES * 8;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(xa_wg_kernel<BT, STAGES, RS, TWO, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  const int n_tt = (M + BT - 1) / BT, n_wt = (N + BW - 1) / BW;
  xa_wg_kernel<BT, STAGES, RS, TWO, OutT><<<n_tt * n_wt, 384, smem, st>>>(
      mp[0], mp[1], mp[2], mp[3], mp[4], mp[5], xe.data_ptr<int>(), we.data_ptr<int>(), (OutT*)y.data_ptr(), bp, bk, M, N, NB,
      (long long)y.stride(0), (long long)y.stride(1), n_tt);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename OutT>
static void launch_bt(int bt, const CUtensorMap* mp, const torch::Tensor& xe, const torch::Tensor& we, torch::Tensor& y,
                      const void* bp, int bk, int M, int N, int NB, cudaStream_t st) {
  switch (bt) {
    case 8: launch<8, 6, true, OutT>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    case 16: launch<16, 6, true, OutT>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    case 32: launch<32, 5, true, OutT>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    case 48: launch<48, 4, false, OutT>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    case 64: launch<64, 4, false, OutT>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    case 132: launch<32, 5, true, OutT, true>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    case 164: launch<64, 4, true, OutT, true>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    default: TORCH_CHECK(false, "xa_wgmma: token tile must be 8, 16, 32, 48 or 64");
  }
}

void xa_wg_gemm(torch::Tensor xh, torch::Tensor xm, torch::Tensor xl, torch::Tensor xe, torch::Tensor wh, torch::Tensor wm,
                torch::Tensor wl, torch::Tensor we, torch::Tensor y, c10::optional<torch::Tensor> bias, int64_t bt) {
  const c10::cuda::CUDAGuard g(xh.device());
  const int M = xh.size(0), K = xh.size(1), N = wh.size(0);
  TORCH_CHECK(K % 256 == 0 && wh.size(1) == K, "xa_wgmma: K must be a multiple of 256");
  const int NB = K / 128;
  TORCH_CHECK(xe.size(1) == NB && we.size(1) == NB && xe.is_contiguous() && we.is_contiguous(), "xa_wgmma: exponents [R, K/128]");
  const int xbt = bt > 100 ? (int)bt - 100 : (int)bt;   // 132 / 164: the two-accumulator kernels with 32 / 64-token tiles
  CUtensorMap mp[6] = {plane_map(wh, BW), plane_map(wm, BW), plane_map(wl, BW), plane_map(xh, xbt), plane_map(xm, xbt),
                       plane_map(xl, xbt)};
  int bk = 0; const void* bp = nullptr;
  if (bias.has_value()) {
    const auto& b = bias.value();
    TORCH_CHECK(b.is_contiguous() && b.numel() == N, "xa_wgmma: bias [N]");
    bk = b.dtype() == torch::kBFloat16 ? 1 : b.dtype() == torch::kHalf ? 2 : 3;
    TORCH_CHECK(bk != 3 || b.dtype() == torch::kFloat32, "xa_wgmma: bias dtype");
    bp = b.data_ptr();
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (y.dtype() == torch::kBFloat16) launch_bt<__nv_bfloat16>((int)bt, mp, xe, we, y, bp, bk, M, N, NB, st);
  else if (y.dtype() == torch::kHalf) launch_bt<__half>((int)bt, mp, xe, we, y, bp, bk, M, N, NB, st);
  else if (y.dtype() == torch::kFloat32) launch_bt<float>((int)bt, mp, xe, we, y, bp, bk, M, N, NB, st);
  else TORCH_CHECK(false, "xa_wgmma: output dtype");
}
static CUtensorMap bf16_map(const torch::Tensor& t) {
  TORCH_CHECK(t.dtype() == torch::kBFloat16 && t.dim() == 2 && t.stride(1) == 1, "xa_wgmma: bf16 [N, K] weight with unit K stride");
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)t.stride(0) * 2};
  cuuint32_t box[2] = {64u, (cuuint32_t)BW};
  cuuint32_t es[2] = {1u, 1u};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "xa_wgmma: cuTensorMapEncodeTiled (bf16) failed ", (int)r);
  return m;
}

template <int BT, int STAGES, typename OutT>
static void launch_h(const CUtensorMap* mp, const torch::Tensor& xe, const torch::Tensor& we, torch::Tensor& y, const void* bp,
                     int bk, int M, int N, int NB, cudaStream_t st) {
  constexpr int SB = BW * 128 * 2 + 3 * BT * 128;
  const int smem = STAGES * SB + 1024 + 2 * (BT / 2) * 128 * 4 + 2 * STAGES * 8;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(xa_wgh_kernel<BT, STAGES, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  const int n_tt = (M + BT - 1) / BT, n_wt = (N + BW - 1) / BW;
  xa_wgh_kernel<BT, STAGES, OutT><<<n_tt * n_wt, 384, smem, st>>>(
      mp[0], mp[1], mp[2], mp[3], xe.data_ptr<int>(), we.data_ptr<int>(), (OutT*)y.data_ptr(), bp, bk, M, N, NB,
      (long long)y.stride(0), (long long)y.stride(1), n_tt);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename OutT>
static void launch_h_bt(int bt, const CUtensorMap* mp, const torch::Tensor& xe, const torch::Tensor& we, torch::Tensor& y,
                        const void* bp, int bk, int M, int N, int NB, cudaStream_t st) {
  switch (bt) {
    case 8: launch_h<8, 8, OutT>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    case 16: launch_h<16, 8, OutT>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    case 32: launch_h<32, 6, OutT>(mp, xe, we, y, bp, bk, M, N, NB, st); break;
    default: TORCH_CHECK(false, "xa_wgmma (bf16 weight): token tile must be 8, 16 or 32");
  }
}

void xa_wgh_gemm(torch::Tensor xh, torch::Tensor xm, torch::Tensor xl, torch::Tensor xe, torch::Tensor w, torch::Tensor we,
                 torch::Tensor y, c10::optional<torch::Tensor> bias, int64_t bt) {
  const c10::cuda::CUDAGuard g(xh.device());
  const int M = xh.size(0), K = xh.size(1), N = w.size(0);
  TORCH_CHECK(K % 256 == 0 && w.size(1) == K, "xa_wgmma: K must be a multiple of 256");
  const int NB = K / 128;
  TORCH_CHECK(xe.size(1) == NB && we.size(1) == NB && xe.is_contiguous() && we.is_contiguous(), "xa_wgmma: exponents [R, K/128]");
  CUtensorMap mp[4] = {bf16_map(w), plane_map(xh, (int)bt), plane_map(xm, (int)bt), plane_map(xl, (int)bt)};
  int bk = 0; const void* bp = nullptr;
  if (bias.has_value()) {
    const auto& b = bias.value();
    TORCH_CHECK(b.is_contiguous() && b.numel() == N, "xa_wgmma: bias [N]");
    bk = b.dtype() == torch::kBFloat16 ? 1 : b.dtype() == torch::kHalf ? 2 : 3;
    bp = b.data_ptr();
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (y.dtype() == torch::kBFloat16) launch_h_bt<__nv_bfloat16>((int)bt, mp, xe, we, y, bp, bk, M, N, NB, st);
  else if (y.dtype() == torch::kHalf) launch_h_bt<__half>((int)bt, mp, xe, we, y, bp, bk, M, N, NB, st);
  else if (y.dtype() == torch::kFloat32) launch_h_bt<float>((int)bt, mp, xe, we, y, bp, bk, M, N, NB, st);
  else TORCH_CHECK(false, "xa_wgmma: output dtype");
}
"""

_CPP = ("void xa_wg_gemm(torch::Tensor xh, torch::Tensor xm, torch::Tensor xl, torch::Tensor xe, torch::Tensor wh, "
        "torch::Tensor wm, torch::Tensor wl, torch::Tensor we, torch::Tensor y, c10::optional<torch::Tensor> bias, int64_t bt);\n"
        "void xa_wgh_gemm(torch::Tensor xh, torch::Tensor xm, torch::Tensor xl, torch::Tensor xe, torch::Tensor w, torch::Tensor we, "
        "torch::Tensor y, c10::optional<torch::Tensor> bias, int64_t bt);")

_MOD = None


def enabled():
    return os.environ.get("SGLANG_DET_XA_WGMMA", "0") == "1"


def module(verbose=False):
    global _MOD
    if _MOD is None:
        from torch.utils.cpp_extension import load_inline
        nm = "xa_wgmma_sm90a_v8"
        src = _SRC.replace("@@WGMMA@@", "".join(_wgmma_src(n) + _wgmma_rs_src(n) for n in _NS))
        from sglang._det_build import extension
        _MOD = extension(load_inline, "SGLANG_DET_XA_WGMMA_BUILD", name=nm, cpp_sources=_CPP, cuda_sources=src, functions=["xa_wg_gemm", "xa_wgh_gemm"],
                           extra_cuda_cflags=["-O3", "--fmad=false", "-std=c++17", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                                              "-gencode=arch=compute_90a,code=sm_90a"],
                           verbose=verbose)
    return _MOD


def token_tile(M):
    return 8 if M <= 8 else 16 if M <= 16 else 32 if M <= 32 else 48 if M <= 48 else 64


def gemm(xh, xm, xl, xe, wh, wm, wl, we, y, bias=None, bt=None):
    module().xa_wg_gemm(xh, xm, xl, xe, wh, wm, wl, we, y, bias, int(bt or token_tile(xh.shape[0])))
    return y


def gemm_h(xh, xm, xl, xe, w, we, y, bias=None, bt=None):
    """bf16-weight variant: w is the registered bf16 weight [N, K], we its block exponents."""
    module().xa_wgh_gemm(xh, xm, xl, xe, w, we, y, bias, int(bt or min(token_tile(xh.shape[0]), 32)))
    return y
