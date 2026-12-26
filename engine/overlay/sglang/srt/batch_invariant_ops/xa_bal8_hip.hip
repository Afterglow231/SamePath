// bal8_hip.hip: XA-bal8 GEMM for decode-sized M on AMD CDNA3 (gfx942, MI300 / MI325X), hand-written with MFMA intrinsics.
// y[M, N] = a[M, K] @ w[N, K]^T from pre-sliced int8 digit planes (the planes of xa_bal8._slice_into / register_weight):
// per 128-block b of K, T_hi = (hh << 8) + hm + mh and T_lo = ((hl + mm + lh) << 8) + ml + lm are exact int32 sums (so the
// order of k inside a block is free: lane group g takes k = 32 g .. 32 g + 31 of the block for both operands), then
// RN(S) by xa_bal8._s_to_f32, times the power of two 2^(ea + eb - 42), added to an fp32 accumulator in increasing b with
// separate rounding (no fma); KGRID cells: each cell rounded to bf16 and folded in cell order or the (c0 + c1) + (c2 + c3)
// tree; one RN cast to bf16 at the end. The same operations as the Triton kernels, so the same bits.
// Build: hipcc -O3 --offload-arch=gfx942 -ffp-contract=off -fPIC -shared -o libbal8hip.so bal8_hip.hip
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

typedef int32_t i32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float as_f(int32_t v) { return __int_as_float(v); }
__device__ __forceinline__ float pow2i(int32_t e) { return __int_as_float((e + 127) << 23); }

__device__ __forceinline__ float s_to_f32(int32_t T_hi, int32_t T_lo) {
    int32_t c0 = T_lo & 0xFFFF;
    int32_t H = T_hi + (T_lo >> 16);
    int32_t H1 = H >> 7;
    int32_t L = ((H & 0x7F) << 16) | c0;
    float h1f = __fsub_rn(as_f(H1 + 0x4B400000), 12582912.0f);
    float lf = __fsub_rn(as_f(L | 0x4B000000), 8388608.0f);
    return __fmul_rn(__fmaf_rn(h1f, 8388608.0f, lf), 256.0f);
}

// RN(S) for S = T_hi 2^24 + T_lo 2^8 through fp64: both products are exact, their sum is an integer multiple of 2^8 below
// 2^52 (exact in fp64), so the one fp64 -> fp32 conversion is RN(S): the value of s_to_f32 / the int64 conversion.
__device__ __forceinline__ float s_to_f32_d(int32_t T_hi, int32_t T_lo) {
    double h = __dmul_rn((double)T_hi, 16777216.0);
    double l = __dmul_rn((double)T_lo, 256.0);
    return __double2float_rn(__dadd_rn(h, l));
}

// RN(S) with one fp64 fma: U = S / 2^8 = T_hi 2^16 + T_lo is exact in fp64 (|U| < 2^44), RN(S) = RN(U) 2^8 exactly.
__device__ __forceinline__ float s_to_f32_e(int32_t T_hi, int32_t T_lo) {
    return __fmul_rn(__double2float_rn(__fma_rn((double)T_hi, 65536.0, (double)T_lo)), 256.0f);
}

#if defined(BAL8_F64)
#define S2F s_to_f32_d
#elif defined(BAL8_F64B)
#define S2F s_to_f32_e
#else
#define S2F s_to_f32
#endif

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16(v)); }

struct Frag { i32x4 a, b; };

struct Frag;   // 32 bytes = four 8-byte MFMA operands (k sub-steps s = 0..3)

__device__ __forceinline__ long op8(const Frag& f, int s) {
    const long* p = reinterpret_cast<const long*>(&f);
    return p[s];
}

__device__ __forceinline__ Frag ld32(const int8_t* p, bool ok) {
    Frag f;
    if (ok) {
        const i32x4* q = reinterpret_cast<const i32x4*>(p);
#ifdef BAL8_NT
        f.a = __builtin_nontemporal_load(q); f.b = __builtin_nontemporal_load(q + 1);
#else
        f.a = q[0]; f.b = q[1];
#endif
    } else {
        f.a = (i32x4){0, 0, 0, 0}; f.b = (i32x4){0, 0, 0, 0};
    }
    return f;
}

__device__ __forceinline__ Frag ldu(const int8_t* p) {   // unconditional (address always valid)
    Frag f; const i32x4* q = reinterpret_cast<const i32x4*>(p); f.a = q[0]; f.b = q[1]; return f;
}

__device__ __forceinline__ Frag ld32c(const int8_t* p, bool ok) {   // cached (activations, re-read by every column tile)
    Frag f;
    if (ok) {
        const i32x4* q = reinterpret_cast<const i32x4*>(p);
        f.a = q[0]; f.b = q[1];
    } else {
        f.a = (i32x4){0, 0, 0, 0}; f.b = (i32x4){0, 0, 0, 0};
    }
    return f;
}

// One wave = 16 rows x (16 * CT) columns; WM waves per workgroup stack along M (rows 16 w .. 16 w + 15).
// Operands of P blocks are kept in flight in a register ring (the block loop is unrolled by P, so ring slots are static
// registers and no copy forces an early wait on a prefetch).
template <int CT, int P>
__global__ __launch_bounds__(256) void bal8_dec_kernel(
        const int8_t* __restrict__ xh, const int8_t* __restrict__ xm, const int8_t* __restrict__ xl, const int32_t* __restrict__ xe,
        const int8_t* __restrict__ wh, const int8_t* __restrict__ wm, const int8_t* __restrict__ wl, const int32_t* __restrict__ we,
        __hip_bfloat16* __restrict__ y, int M, int N, int K, int NB, long s_ym, int cell, int tree) {
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int g = lane >> 4, r16 = lane & 15;
    const int row = wave * 16 + r16;                       // A-operand row of this lane
    const int n_base = blockIdx.x * 16 * CT;
    const bool row_ok = row < M;
    const int8_t* pxh = xh + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxm = xm + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxl = xl + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pwh[CT]; const int8_t* pwm[CT]; const int8_t* pwl[CT]; bool col_ok[CT]; int col[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        int n = n_base + 16 * t + r16;                     // B-operand column of this lane
        col_ok[t] = n < N;
        long off = (long)(col_ok[t] ? n : 0) * K + 32 * g;
        pwh[t] = wh + off; pwm[t] = wm + off; pwl[t] = wl + off;
        col[t] = n;
    }
    // output element (i, t): row 16 wave + 4 g + i, column n_base + 16 t + r16
    int orow[4]; bool orow_ok[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { orow[i] = wave * 16 + 4 * g + i; orow_ok[i] = orow[i] < M; }

    float acc[CT][4], tot[CT][4], pr[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; tot[t][i] = 0.f; pr[t][i] = 0.f; }

    Frag RX[P][3]; Frag RW[P][CT][3]; int32_t REA[P][4]; int32_t REB[P][CT];
#define LOADSLOT(p_, b_) do {                                                                                         \
        const bool ok_ = (b_) < NB; const long k_ = (long)(b_) * 128;                                                   \
        RX[p_][0] = ld32c(pxh + k_, row_ok && ok_); RX[p_][1] = ld32c(pxm + k_, row_ok && ok_);                          \
        RX[p_][2] = ld32c(pxl + k_, row_ok && ok_);                                                                     \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) {                                                                \
            RW[p_][t][0] = ld32(pwh[t] + k_, col_ok[t] && ok_); RW[p_][t][1] = ld32(pwm[t] + k_, col_ok[t] && ok_);    \
            RW[p_][t][2] = ld32(pwl[t] + k_, col_ok[t] && ok_);                                                         \
            REB[p_][t] = (col_ok[t] && ok_) ? we[(long)col[t] * NB + (b_)] : 0; }                                     \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) REA[p_][i] = (orow_ok[i] && ok_) ? xe[(long)orow[i] * NB + (b_)] : 0; \
    } while (0)
#pragma unroll
    for (int p = 0; p < P; ++p) LOADSLOT(p, p);

    for (int b0 = 0; b0 < NB; b0 += P) {
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const int b = b0 + p;
            if (b < NB) {
#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    i32x4 A = {0, 0, 0, 0}, Bv = {0, 0, 0, 0}, C = {0, 0, 0, 0}, D = {0, 0, 0, 0};
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        long ah = op8(RX[p][0], s), am = op8(RX[p][1], s), al = op8(RX[p][2], s);
                        long bh = op8(RW[p][t][0], s), bm = op8(RW[p][t][1], s), bl = op8(RW[p][t][2], s);
                        A = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, A, 0, 0, 0);
                        Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, Bv, 0, 0, 0);
                        Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, Bv, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, C, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, C, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, C, 0, 0, 0);
                        D = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, D, 0, 0, 0);
                        D = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, D, 0, 0, 0);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int32_t T_hi = (A[i] << 8) + Bv[i];
                        int32_t T_lo = (C[i] << 8) + D[i];
                        float term = __fmul_rn(s_to_f32(T_hi, T_lo), pow2i(REA[p][i] + REB[p][t] - 42));
                        acc[t][i] = __fadd_rn(acc[t][i], term);
                    }
                }
                if (cell > 0 && (b + 1) % cell == 0) {
                    const int j = b / cell;
#pragma unroll
                    for (int t = 0; t < CT; ++t)
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float c = bf16_round(acc[t][i]);
                            if (tree) {
                                pr[t][i] = (j % 2 == 0) ? c : __fadd_rn(pr[t][i], c);
                                tot[t][i] = (j == 1) ? pr[t][i] : ((j == 3) ? __fadd_rn(tot[t][i], pr[t][i]) : tot[t][i]);
                            } else {
                                tot[t][i] = __fadd_rn(tot[t][i], c);
                            }
                            acc[t][i] = 0.f;
                        }
                }
                LOADSLOT(p, b + P);
            }
        }
    }
#undef LOADSLOT
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!col_ok[t]) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!orow_ok[i]) continue;
            float v = cell > 0 ? tot[t][i] : acc[t][i];
            y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(v);
        }
    }
}

extern "C" int bal8_dec_launch(const void* xh, const void* xm, const void* xl, const void* xe,
                               const void* wh, const void* wm, const void* wl, const void* we, void* y,
                               int M, int N, int K, int NB, long s_ym, int cell, int tree, int ct, void* stream) {
    const int P = ct / 10; ct = ct % 10;   // ct = 10 * prefetch depth + column tiles
    if (M < 1 || M > 64 || K % 128 != 0) return 1;
    const int WM = (M + 15) / 16;
    dim3 block(64 * WM);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
#define LAUNCH(CT_, P_) hipLaunchKernelGGL((bal8_dec_kernel<CT_, P_>), dim3((N + 16 * CT_ - 1) / (16 * CT_)), block, 0, st, \
        (const int8_t*)xh, (const int8_t*)xm, (const int8_t*)xl, (const int32_t*)xe, (const int8_t*)wh, (const int8_t*)wm, \
        (const int8_t*)wl, (const int32_t*)we, (__hip_bfloat16*)y, M, N, K, NB, s_ym, cell, tree)
    if (P == 2 && ct == 1) LAUNCH(1, 2); else if (P == 3 && ct == 1) LAUNCH(1, 3); else if (P == 4 && ct == 1) LAUNCH(1, 4);
    else if (P == 2 && ct == 2) LAUNCH(2, 2); else if (P == 3 && ct == 2) LAUNCH(2, 3); else return 2;
#undef LAUNCH
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

// ------------------------------------------------------------------------------------------------------------------------
// Variant 2 (dec2): the weight block of a workgroup is read from DRAM once, cooperatively by all its threads (each thread a
// few 16-byte chunks, PG blocks ahead in registers), staged in LDS (rows padded to 144 bytes against bank conflicts) and
// read from there by every row wave; activation digits per wave from global memory (2-deep register ring). Same
// arithmetic as bal8_dec_kernel, so the same bits.
template <int CT, int WM, int PG, int PX>
__global__ __launch_bounds__(64 * WM) void bal8_dec2_kernel(
        const int8_t* __restrict__ xh, const int8_t* __restrict__ xm, const int8_t* __restrict__ xl, const int32_t* __restrict__ xe,
        const int8_t* __restrict__ wh, const int8_t* __restrict__ wm, const int8_t* __restrict__ wl, const int32_t* __restrict__ we,
        __hip_bfloat16* __restrict__ y, int M, int N, int K, int NB, long s_ym, int cell, int tree) {
    constexpr int ROWB = 144, PLANE = 16 * CT * ROWB, SLOT = 3 * PLANE;
    constexpr int NCH = 3 * 16 * CT * 8, NT = 64 * WM, J = (NCH + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) int8_t lds[2 * SLOT];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r16 = lane & 15;
    const int n_base = blockIdx.x * 16 * CT;

    const int8_t* gsrc[J]; int ldso[J]; bool gok[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int q = tid + j * NT;
        const bool valid = q < NCH;
        const int qq = valid ? q : 0;
        const int p = qq / (16 * CT * 8), rem = qq % (16 * CT * 8), rr = rem / 8, c16 = rem % 8;
        const int n = n_base + rr;
        gok[j] = valid;
        const int8_t* base = p == 0 ? wh : (p == 1 ? wm : wl);
        gsrc[j] = base + (long)(n < N ? n : 0) * K + c16 * 16;
        ldso[j] = valid ? p * PLANE + rr * ROWB + c16 * 16 : -1;
    }
    const int row = wave * 16 + r16;
    const bool row_ok = row < M;
    const int8_t* pxh = xh + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxm = xm + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxl = xl + (long)(row_ok ? row : 0) * K + 32 * g;
    bool col_ok[CT]; int col[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) { col[t] = n_base + 16 * t + r16; col_ok[t] = col[t] < N; }
    int orow[4]; bool orow_ok[4]; int erow[4]; int ecol[CT];
#pragma unroll
    for (int i = 0; i < 4; ++i) { orow[i] = wave * 16 + 4 * g + i; orow_ok[i] = orow[i] < M; erow[i] = orow_ok[i] ? orow[i] : 0; }
#pragma unroll
    for (int t = 0; t < CT; ++t) ecol[t] = col_ok[t] ? col[t] : 0;   // rows >= M / columns >= N read row / column 0: never stored

    float acc[CT][4], tot[CT][4], pr[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; tot[t][i] = 0.f; pr[t][i] = 0.f; }

    i32x4 G[PG][J];
    Frag RX[PX][3]; int32_t REA[PX][4]; int32_t REB[PX][CT];
#define GLOAD(s_, b_) do { const long k_ = (long)((b_) < NB ? (b_) : 0) * 128;                                         \
        _Pragma("unroll") for (int j = 0; j < J; ++j)                                                                    \
            G[s_][j] = __builtin_nontemporal_load(reinterpret_cast<const i32x4*>(gsrc[j] + k_)); } while (0)
#define LSTORE(s_, slot_) do { _Pragma("unroll") for (int j = 0; j < J; ++j)                                             \
            if (ldso[j] >= 0) *reinterpret_cast<i32x4*>(lds + (slot_) * SLOT + ldso[j]) = G[s_][j]; } while (0)
#define XLOAD(s_, b_) do { const int bb_ = (b_) < NB ? (b_) : 0; const long k_ = (long)bb_ * 128;                         \
        RX[s_][0] = ldu(pxh + k_); RX[s_][1] = ldu(pxm + k_); RX[s_][2] = ldu(pxl + k_);                                   \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) REA[s_][i] = xe[(long)erow[i] * NB + bb_];                           \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) REB[s_][t] = we[(long)ecol[t] * NB + bb_];                          \
    } while (0)

#pragma unroll
    for (int p = 0; p < PG; ++p) GLOAD(p, p);
#pragma unroll
    for (int p = 0; p < PX; ++p) XLOAD(p, p);
    LSTORE(0, 0);

    for (int b0 = 0; b0 < NB; b0 += PG) {
#pragma unroll
        for (int p = 0; p < PG; ++p) {
            const int b = b0 + p;
            {
#ifndef ABL_NOLDS
                __syncthreads();
                LSTORE((p + 1) % PG, (p + 1) % 2);
#endif
                GLOAD(p, b + PG);
                const int8_t* sl = lds + (p % 2) * SLOT;
#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    Frag fw[3];
#pragma unroll
                    for (int pl = 0; pl < 3; ++pl) {
#ifdef ABL_NOLDS
                        fw[pl].a = G[p][0] ^ RX[p % PX][pl].a; fw[pl].b = G[p][0] ^ RX[p % PX][pl].b;
#else
                        const i32x4* q = reinterpret_cast<const i32x4*>(sl + pl * PLANE + (16 * t + r16) * ROWB + 32 * g);
                        fw[pl].a = q[0]; fw[pl].b = q[1];
#endif
                    }
#if defined(ABL_NOMFMA)
                    i32x4 A = fw[0].a ^ RX[p % PX][0].a, Bv = fw[1].a ^ RX[p % PX][1].b, C = fw[2].a ^ RX[p % PX][2].a, D = fw[0].b ^ fw[1].b ^ fw[2].b;
#elif defined(BAL8_ACC8)
                    // eight independent accumulators (chains of 4 MFMAs, no back-to-back dependence); exact integer sums after
                    i32x4 P0 = {0, 0, 0, 0}, P1 = P0, P2 = P0, P3 = P0, P4 = P0, P5 = P0, P6 = P0, P7 = P0;
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                        long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                        P0 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, P0, 0, 0, 0);
                        P1 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, P1, 0, 0, 0);
                        P2 = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, P2, 0, 0, 0);
                        P3 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, P3, 0, 0, 0);
                        P4 = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, P4, 0, 0, 0);
                        P5 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, P5, 0, 0, 0);
                        P6 = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, P6, 0, 0, 0);
                        P7 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, P7, 0, 0, 0);
                    }
                    i32x4 A = P0, Bv = P1 + P2, C = P3 + P4 + P5, D = P6 + P7;
#else
                    i32x4 A = {0, 0, 0, 0}, Bv = {0, 0, 0, 0}, C = {0, 0, 0, 0}, D = {0, 0, 0, 0};
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                        long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                        A = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, A, 0, 0, 0);
                        Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, Bv, 0, 0, 0);
                        Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, Bv, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, C, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, C, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, C, 0, 0, 0);
                        D = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, D, 0, 0, 0);
                        D = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, D, 0, 0, 0);
                    }
#endif
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int32_t T_hi = (A[i] << 8) + Bv[i];
                        int32_t T_lo = (C[i] << 8) + D[i];
                        float term = __fmul_rn(S2F(T_hi, T_lo), pow2i(REA[p % PX][i] + REB[p % PX][t] - 42));
                        acc[t][i] = __fadd_rn(acc[t][i], term);
                    }
                }
                if (cell > 0 && (b + 1) % cell == 0) {
                    const int jj = b / cell;
#pragma unroll
                    for (int t = 0; t < CT; ++t)
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float c = bf16_round(acc[t][i]);
                            if (tree) {
                                pr[t][i] = (jj % 2 == 0) ? c : __fadd_rn(pr[t][i], c);
                                tot[t][i] = (jj == 1) ? pr[t][i] : ((jj == 3) ? __fadd_rn(tot[t][i], pr[t][i]) : tot[t][i]);
                            } else {
                                tot[t][i] = __fadd_rn(tot[t][i], c);
                            }
                            acc[t][i] = 0.f;
                        }
                }
                XLOAD(p % PX, b + PX);
            }
        }
    }
#undef GLOAD
#undef LSTORE
#undef XLOAD
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!col_ok[t]) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!orow_ok[i]) continue;
            float v = cell > 0 ? tot[t][i] : acc[t][i];
            y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(v);
        }
    }
}

extern "C" int bal8_dec2_launch(const void* xh, const void* xm, const void* xl, const void* xe,
                                const void* wh, const void* wm, const void* wl, const void* we, void* y,
                                int M, int N, int K, int NB, long s_ym, int cell, int tree, int ct, void* stream) {
    const int PX = ct / 100 ? ct / 100 : 2; const int PG = (ct / 10) % 10; ct = ct % 10;
    if (M < 1 || M > 64 || K % 128 != 0 || NB % (PG ? PG : 1) != 0) return 1;
    const int WM = (M + 15) / 16;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
#define L2(CT_, WM_, PG_, PX_) hipLaunchKernelGGL((bal8_dec2_kernel<CT_, WM_, PG_, PX_>), dim3((N + 16 * CT_ - 1) / (16 * CT_)), dim3(64 * WM_), 0, st, \
        (const int8_t*)xh, (const int8_t*)xm, (const int8_t*)xl, (const int32_t*)xe, (const int8_t*)wh, (const int8_t*)wm, \
        (const int8_t*)wl, (const int32_t*)we, (__hip_bfloat16*)y, M, N, K, NB, s_ym, cell, tree)
#define LWM(CT_, PG_, PX_) do { if (WM == 1) L2(CT_, 1, PG_, PX_); else if (WM == 2) L2(CT_, 2, PG_, PX_); else if (WM == 3) L2(CT_, 3, PG_, PX_); else L2(CT_, 4, PG_, PX_); } while (0)
    if (ct == 1 && PG == 4 && PX == 2) LWM(1, 4, 2); else if (ct == 2 && PG == 4 && PX == 2) LWM(2, 4, 2);
    else if (ct == 1 && PG == 8 && PX == 2) LWM(1, 8, 2); else if (ct == 2 && PG == 8 && PX == 2) LWM(2, 8, 2);
    else if (ct == 1 && PG == 8 && PX == 4) LWM(1, 8, 4); else if (ct == 2 && PG == 8 && PX == 4) LWM(2, 8, 4);
    else if (ct == 1 && PG == 4 && PX == 4) LWM(1, 4, 4); else if (ct == 2 && PG == 4 && PX == 4) LWM(2, 4, 4);
    else if (ct == 4 && PG == 4 && PX == 2) LWM(4, 4, 2); else if (ct == 3 && PG == 4 && PX == 2) LWM(3, 4, 2);
    else return 2;
#undef LWM
#undef L2
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

// Variant 3 (dec3) = dec2 with the epilogue of block b - 1 issued after the MFMAs of block b (two sets of integer
// accumulators), so the VALU epilogue overlaps the MFMA work in one basic block. Same arithmetic and order: same bits.
// (dec2): the weight block of a workgroup is read from DRAM once, cooperatively by all its threads (each thread a
// few 16-byte chunks, PG blocks ahead in registers), staged in LDS (rows padded to 144 bytes against bank conflicts) and
// read from there by every row wave; activation digits per wave from global memory (2-deep register ring). Same
// arithmetic as bal8_dec_kernel, so the same bits.
template <int CT, int WM, int PG, int PX>
__global__ __launch_bounds__(64 * WM) void bal8_dec3_kernel(
        const int8_t* __restrict__ xh, const int8_t* __restrict__ xm, const int8_t* __restrict__ xl, const int32_t* __restrict__ xe,
        const int8_t* __restrict__ wh, const int8_t* __restrict__ wm, const int8_t* __restrict__ wl, const int32_t* __restrict__ we,
        __hip_bfloat16* __restrict__ y, int M, int N, int K, int NB, long s_ym, int cell, int tree) {
    constexpr int ROWB = 144, PLANE = 16 * CT * ROWB, SLOT = 3 * PLANE;
    constexpr int NCH = 3 * 16 * CT * 8, NT = 64 * WM, J = (NCH + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) int8_t lds[2 * SLOT];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r16 = lane & 15;
    const int n_base = blockIdx.x * 16 * CT;

    const int8_t* gsrc[J]; int ldso[J]; bool gok[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int q = tid + j * NT;
        const bool valid = q < NCH;
        const int qq = valid ? q : 0;
        const int p = qq / (16 * CT * 8), rem = qq % (16 * CT * 8), rr = rem / 8, c16 = rem % 8;
        const int n = n_base + rr;
        gok[j] = valid;
        const int8_t* base = p == 0 ? wh : (p == 1 ? wm : wl);
        gsrc[j] = base + (long)(n < N ? n : 0) * K + c16 * 16;
        ldso[j] = valid ? p * PLANE + rr * ROWB + c16 * 16 : -1;
    }
    const int row = wave * 16 + r16;
    const bool row_ok = row < M;
    const int8_t* pxh = xh + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxm = xm + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxl = xl + (long)(row_ok ? row : 0) * K + 32 * g;
    bool col_ok[CT]; int col[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) { col[t] = n_base + 16 * t + r16; col_ok[t] = col[t] < N; }
    int orow[4]; bool orow_ok[4]; int erow[4]; int ecol[CT];
#pragma unroll
    for (int i = 0; i < 4; ++i) { orow[i] = wave * 16 + 4 * g + i; orow_ok[i] = orow[i] < M; erow[i] = orow_ok[i] ? orow[i] : 0; }
#pragma unroll
    for (int t = 0; t < CT; ++t) ecol[t] = col_ok[t] ? col[t] : 0;   // rows >= M / columns >= N read row / column 0: never stored

    float acc[CT][4], tot[CT][4], pr[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; tot[t][i] = 0.f; pr[t][i] = 0.f; }

    i32x4 G[PG][J];
    i32x4 QA[2][CT], QB[2][CT], QC[2][CT], QD[2][CT];
    int32_t PEA[4], PEB[CT];
    Frag RX[PX][3]; int32_t REA[PX][4]; int32_t REB[PX][CT];
#define GLOAD(s_, b_) do { const long k_ = (long)((b_) < NB ? (b_) : 0) * 128;                                         \
        _Pragma("unroll") for (int j = 0; j < J; ++j)                                                                    \
            G[s_][j] = __builtin_nontemporal_load(reinterpret_cast<const i32x4*>(gsrc[j] + k_)); } while (0)
#define LSTORE(s_, slot_) do { _Pragma("unroll") for (int j = 0; j < J; ++j)                                             \
            if (ldso[j] >= 0) *reinterpret_cast<i32x4*>(lds + (slot_) * SLOT + ldso[j]) = G[s_][j]; } while (0)
#define XLOAD(s_, b_) do { const int bb_ = (b_) < NB ? (b_) : 0; const long k_ = (long)bb_ * 128;                         \
        RX[s_][0] = ldu(pxh + k_); RX[s_][1] = ldu(pxm + k_); RX[s_][2] = ldu(pxl + k_);                                   \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) REA[s_][i] = xe[(long)erow[i] * NB + bb_];                           \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) REB[s_][t] = we[(long)ecol[t] * NB + bb_];                          \
    } while (0)

#define EPI(set_, bb_) do {                                                                                          \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) {                                                                \
            _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                                              \
                int32_t T_hi = (QA[set_][t][i] << 8) + QB[set_][t][i];                                                  \
                int32_t T_lo = (QC[set_][t][i] << 8) + QD[set_][t][i];                                                  \
                float term = __fmul_rn(S2F(T_hi, T_lo), pow2i(PEA[i] + PEB[t] - 42));                               \
                acc[t][i] = __fadd_rn(acc[t][i], term); } }                                                             \
        if (cell > 0 && ((bb_) + 1) % cell == 0) {                                                                      \
            const int jj = (bb_) / cell;                                                                                \
            _Pragma("unroll") for (int t = 0; t < CT; ++t)                                                              \
            _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                                             \
                float c = bf16_round(acc[t][i]);                                                                        \
                if (tree) {                                                                                             \
                    pr[t][i] = (jj % 2 == 0) ? c : __fadd_rn(pr[t][i], c);                                              \
                    tot[t][i] = (jj == 1) ? pr[t][i] : ((jj == 3) ? __fadd_rn(tot[t][i], pr[t][i]) : tot[t][i]);        \
                } else {                                                                                                \
                    tot[t][i] = __fadd_rn(tot[t][i], c);                                                                \
                }                                                                                                       \
                acc[t][i] = 0.f; } }                                                                                    \
    } while (0)
#pragma unroll
    for (int p = 0; p < PG; ++p) GLOAD(p, p);
#pragma unroll
    for (int p = 0; p < PX; ++p) XLOAD(p, p);
    LSTORE(0, 0);

    for (int b0 = 0; b0 < NB; b0 += PG) {
#pragma unroll
        for (int p = 0; p < PG; ++p) {
            const int b = b0 + p;
            {
                __syncthreads();
                LSTORE((p + 1) % PG, (p + 1) % 2);
                GLOAD(p, b + PG);
                const int8_t* sl = lds + (p % 2) * SLOT;
                constexpr int cur = 0;   // placeholder (sets indexed by p % 2 below)
#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    Frag fw[3];
#pragma unroll
                    for (int pl = 0; pl < 3; ++pl) {
                        const i32x4* q = reinterpret_cast<const i32x4*>(sl + pl * PLANE + (16 * t + r16) * ROWB + 32 * g);
                        fw[pl].a = q[0]; fw[pl].b = q[1];
                    }
                    i32x4 A = {0, 0, 0, 0}, Bv = {0, 0, 0, 0}, C = {0, 0, 0, 0}, D = {0, 0, 0, 0};
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                        long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                        A = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, A, 0, 0, 0);
                        Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, Bv, 0, 0, 0);
                        Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, Bv, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, C, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, C, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, C, 0, 0, 0);
                        D = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, D, 0, 0, 0);
                        D = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, D, 0, 0, 0);
                    }
                    QA[p % 2][t] = A; QB[p % 2][t] = Bv; QC[p % 2][t] = C; QD[p % 2][t] = D;
                }
                (void)cur;
                if (b > 0) EPI((p + 1) % 2, b - 1);
#pragma unroll
                for (int i = 0; i < 4; ++i) PEA[i] = REA[p % PX][i];
#pragma unroll
                for (int t = 0; t < CT; ++t) PEB[t] = REB[p % PX][t];
                XLOAD(p % PX, b + PX);
            }
        }
    }
    EPI((NB - 1) % 2, NB - 1);
#undef EPI
#undef GLOAD
#undef LSTORE
#undef XLOAD
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!col_ok[t]) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!orow_ok[i]) continue;
            float v = cell > 0 ? tot[t][i] : acc[t][i];
            y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(v);
        }
    }
}

extern "C" int bal8_dec3_launch(const void* xh, const void* xm, const void* xl, const void* xe,
                                const void* wh, const void* wm, const void* wl, const void* we, void* y,
                                int M, int N, int K, int NB, long s_ym, int cell, int tree, int ct, void* stream) {
    const int PX = ct / 100 ? ct / 100 : 2; const int PG = (ct / 10) % 10; ct = ct % 10;
    if (M < 1 || M > 64 || K % 128 != 0 || NB % (PG ? PG : 1) != 0) return 1;
    const int WM = (M + 15) / 16;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
#define L2(CT_, WM_, PG_, PX_) hipLaunchKernelGGL((bal8_dec3_kernel<CT_, WM_, PG_, PX_>), dim3((N + 16 * CT_ - 1) / (16 * CT_)), dim3(64 * WM_), 0, st, \
        (const int8_t*)xh, (const int8_t*)xm, (const int8_t*)xl, (const int32_t*)xe, (const int8_t*)wh, (const int8_t*)wm, \
        (const int8_t*)wl, (const int32_t*)we, (__hip_bfloat16*)y, M, N, K, NB, s_ym, cell, tree)
#define LWM(CT_, PG_, PX_) do { if (WM == 1) L2(CT_, 1, PG_, PX_); else if (WM == 2) L2(CT_, 2, PG_, PX_); else if (WM == 3) L2(CT_, 3, PG_, PX_); else L2(CT_, 4, PG_, PX_); } while (0)
    if (ct == 1 && PG == 4 && PX == 2) LWM(1, 4, 2); else if (ct == 2 && PG == 4 && PX == 2) LWM(2, 4, 2);
    else if (ct == 1 && PG == 8 && PX == 2) LWM(1, 8, 2); else if (ct == 2 && PG == 8 && PX == 2) LWM(2, 8, 2);
    else if (ct == 1 && PG == 8 && PX == 4) LWM(1, 8, 4); else if (ct == 2 && PG == 8 && PX == 4) LWM(2, 8, 4);
    else if (ct == 1 && PG == 4 && PX == 4) LWM(1, 4, 4); else if (ct == 2 && PG == 4 && PX == 4) LWM(2, 4, 4);
    else if (ct == 4 && PG == 4 && PX == 2) LWM(4, 4, 2); else if (ct == 3 && PG == 4 && PX == 2) LWM(3, 4, 2);
    else return 2;
#undef LWM
#undef L2
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

// Variant 4 (dec4) = dec2 reading the bf16 weight (2 bytes/param): each thread slices its 16-byte chunk (8 values) with
// the registered block exponent exactly as _bal_slice_kernel / hpre2 do (q = trunc(w 2^(21 - eb)), balanced digits) and
// writes the three digit planes into LDS. Same digits, same products and order: same bits.
// (dec2): the weight block of a workgroup is read from DRAM once, cooperatively by all its threads (each thread a
// few 16-byte chunks, PG blocks ahead in registers), staged in LDS (rows padded to 144 bytes against bank conflicts) and
// read from there by every row wave; activation digits per wave from global memory (2-deep register ring). Same
// arithmetic as bal8_dec_kernel, so the same bits.
template <int CT, int WM, int PG, int PX>
__global__ __launch_bounds__(64 * WM) void bal8_dec4_kernel(
        const int8_t* __restrict__ xh, const int8_t* __restrict__ xm, const int8_t* __restrict__ xl, const int32_t* __restrict__ xe,
        const int8_t* __restrict__ wh, const int8_t* __restrict__ wm, const int8_t* __restrict__ wl, const int32_t* __restrict__ we,
        __hip_bfloat16* __restrict__ y, int M, int N, int K, int NB, long s_ym, int cell, int tree) {
    constexpr int ROWB = 144, PLANE = 16 * CT * ROWB, SLOT = 3 * PLANE;
    constexpr int NCH = 16 * CT * 16, NT = 64 * WM, J = (NCH + NT - 1) / NT;   // 16-byte chunks of bf16 (8 values)
    __shared__ __attribute__((aligned(16))) int8_t lds[2 * SLOT];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r16 = lane & 15;
    const int n_base = blockIdx.x * 16 * CT;

    const int8_t* gsrc[J]; int ldso[J]; bool gok[J]; const int32_t* gexp[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int q = tid + j * NT;
        const bool valid = q < NCH;
        const int qq = valid ? q : 0;
        const int rr = qq / 16, c16 = qq % 16;              // weight row (column of y) in the tile, 8-value chunk along k
        const int n = n_base + rr;
        gok[j] = valid;
        const int nn = n < N ? n : 0;
        gsrc[j] = wh + ((long)nn * K + c16 * 8) * 2;        // wh = the bf16 weight [N, K]
        gexp[j] = we + (long)nn * NB;
        ldso[j] = valid ? rr * ROWB + c16 * 8 : -1;
    }
    const int row = wave * 16 + r16;
    const bool row_ok = row < M;
    const int8_t* pxh = xh + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxm = xm + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxl = xl + (long)(row_ok ? row : 0) * K + 32 * g;
    bool col_ok[CT]; int col[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) { col[t] = n_base + 16 * t + r16; col_ok[t] = col[t] < N; }
    int orow[4]; bool orow_ok[4]; int erow[4]; int ecol[CT];
#pragma unroll
    for (int i = 0; i < 4; ++i) { orow[i] = wave * 16 + 4 * g + i; orow_ok[i] = orow[i] < M; erow[i] = orow_ok[i] ? orow[i] : 0; }
#pragma unroll
    for (int t = 0; t < CT; ++t) ecol[t] = col_ok[t] ? col[t] : 0;   // rows >= M / columns >= N read row / column 0: never stored

    float acc[CT][4], tot[CT][4], pr[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; tot[t][i] = 0.f; pr[t][i] = 0.f; }

    i32x4 G[PG][J]; int32_t GE[PG][J];
    Frag RX[PX][3]; int32_t REA[PX][4]; int32_t REB[PX][CT];
#define GLOAD(s_, b_) do { const int bb_ = (b_) < NB ? (b_) : 0; const long k_ = (long)bb_ * 256;                        \
        _Pragma("unroll") for (int j = 0; j < J; ++j) {                                                                  \
            G[s_][j] = __builtin_nontemporal_load(reinterpret_cast<const i32x4*>(gsrc[j] + k_)); GE[s_][j] = gexp[j][bb_]; } } while (0)
#define LSTORE(s_, slot_) do { _Pragma("unroll") for (int j = 0; j < J; ++j) if (ldso[j] >= 0) {                        \
            const float sc_ = pow2i(21 - GE[s_][j]);                                                                     \
            uint32_t ph[2] = {0, 0}, pm[2] = {0, 0}, plo[2] = {0, 0};                                                    \
            _Pragma("unroll") for (int e = 0; e < 8; ++e) {                                                              \
                const uint32_t wv = (uint32_t)G[s_][j][e >> 1];                                                          \
                const float wf = __uint_as_float((e & 1) ? (wv & 0xFFFF0000u) : (wv << 16));                             \
                const int32_t qv = (int32_t)__fmul_rn(wf, sc_);                                                          \
                const uint32_t v = (uint32_t)((qv + 0x808080) ^ 0x808080);                                               \
                const int sh = 8 * (e & 3);                                                                              \
                ph[e >> 2] |= ((v >> 16) & 0xFFu) << sh; pm[e >> 2] |= ((v >> 8) & 0xFFu) << sh; plo[e >> 2] |= (v & 0xFFu) << sh; } \
            int8_t* d_ = lds + (slot_) * SLOT + ldso[j];                                                                 \
            *reinterpret_cast<uint2*>(d_) = make_uint2(ph[0], ph[1]);                                                    \
            *reinterpret_cast<uint2*>(d_ + PLANE) = make_uint2(pm[0], pm[1]);                                            \
            *reinterpret_cast<uint2*>(d_ + 2 * PLANE) = make_uint2(plo[0], plo[1]); } } while (0)
#define XLOAD(s_, b_) do { const int bb_ = (b_) < NB ? (b_) : 0; const long k_ = (long)bb_ * 128;                         \
        RX[s_][0] = ldu(pxh + k_); RX[s_][1] = ldu(pxm + k_); RX[s_][2] = ldu(pxl + k_);                                   \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) REA[s_][i] = xe[(long)erow[i] * NB + bb_];                           \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) REB[s_][t] = we[(long)ecol[t] * NB + bb_];                          \
    } while (0)

#pragma unroll
    for (int p = 0; p < PG; ++p) GLOAD(p, p);
#pragma unroll
    for (int p = 0; p < PX; ++p) XLOAD(p, p);
    LSTORE(0, 0);

    for (int b0 = 0; b0 < NB; b0 += PG) {
#pragma unroll
        for (int p = 0; p < PG; ++p) {
            const int b = b0 + p;
            {
#ifndef ABL_NOLDS
                __syncthreads();
                LSTORE((p + 1) % PG, (p + 1) % 2);
#endif
                GLOAD(p, b + PG);
                const int8_t* sl = lds + (p % 2) * SLOT;
#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    Frag fw[3];
#pragma unroll
                    for (int pl = 0; pl < 3; ++pl) {
#ifdef ABL_NOLDS
                        fw[pl].a = G[p][0] ^ RX[p % PX][pl].a; fw[pl].b = G[p][0] ^ RX[p % PX][pl].b;
#else
                        const i32x4* q = reinterpret_cast<const i32x4*>(sl + pl * PLANE + (16 * t + r16) * ROWB + 32 * g);
                        fw[pl].a = q[0]; fw[pl].b = q[1];
#endif
                    }
#if defined(ABL_NOMFMA)
                    i32x4 A = fw[0].a ^ RX[p % PX][0].a, Bv = fw[1].a ^ RX[p % PX][1].b, C = fw[2].a ^ RX[p % PX][2].a, D = fw[0].b ^ fw[1].b ^ fw[2].b;
#elif defined(BAL8_ACC8)
                    // eight independent accumulators (chains of 4 MFMAs, no back-to-back dependence); exact integer sums after
                    i32x4 P0 = {0, 0, 0, 0}, P1 = P0, P2 = P0, P3 = P0, P4 = P0, P5 = P0, P6 = P0, P7 = P0;
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                        long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                        P0 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, P0, 0, 0, 0);
                        P1 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, P1, 0, 0, 0);
                        P2 = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, P2, 0, 0, 0);
                        P3 = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, P3, 0, 0, 0);
                        P4 = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, P4, 0, 0, 0);
                        P5 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, P5, 0, 0, 0);
                        P6 = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, P6, 0, 0, 0);
                        P7 = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, P7, 0, 0, 0);
                    }
                    i32x4 A = P0, Bv = P1 + P2, C = P3 + P4 + P5, D = P6 + P7;
#else
                    i32x4 A = {0, 0, 0, 0}, Bv = {0, 0, 0, 0}, C = {0, 0, 0, 0}, D = {0, 0, 0, 0};
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                        long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                        A = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, A, 0, 0, 0);
                        Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, Bv, 0, 0, 0);
                        Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, Bv, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, C, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, C, 0, 0, 0);
                        C = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, C, 0, 0, 0);
                        D = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, D, 0, 0, 0);
                        D = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, D, 0, 0, 0);
                    }
#endif
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int32_t T_hi = (A[i] << 8) + Bv[i];
                        int32_t T_lo = (C[i] << 8) + D[i];
                        float term = __fmul_rn(S2F(T_hi, T_lo), pow2i(REA[p % PX][i] + REB[p % PX][t] - 42));
                        acc[t][i] = __fadd_rn(acc[t][i], term);
                    }
                }
                if (cell > 0 && (b + 1) % cell == 0) {
                    const int jj = b / cell;
#pragma unroll
                    for (int t = 0; t < CT; ++t)
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float c = bf16_round(acc[t][i]);
                            if (tree) {
                                pr[t][i] = (jj % 2 == 0) ? c : __fadd_rn(pr[t][i], c);
                                tot[t][i] = (jj == 1) ? pr[t][i] : ((jj == 3) ? __fadd_rn(tot[t][i], pr[t][i]) : tot[t][i]);
                            } else {
                                tot[t][i] = __fadd_rn(tot[t][i], c);
                            }
                            acc[t][i] = 0.f;
                        }
                }
                XLOAD(p % PX, b + PX);
            }
        }
    }
#undef GLOAD
#undef LSTORE
#undef XLOAD
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!col_ok[t]) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!orow_ok[i]) continue;
            float v = cell > 0 ? tot[t][i] : acc[t][i];
            y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(v);
        }
    }
}

extern "C" int bal8_dec4_launch(const void* xh, const void* xm, const void* xl, const void* xe,
                                const void* wh, const void* wm, const void* wl, const void* we, void* y,
                                int M, int N, int K, int NB, long s_ym, int cell, int tree, int ct, void* stream) {
    const int PX = ct / 100 ? ct / 100 : 2; const int PG = (ct / 10) % 10; ct = ct % 10;
    if (M < 1 || M > 64 || K % 128 != 0 || NB % (PG ? PG : 1) != 0) return 1;
    const int WM = (M + 15) / 16;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
#define L2(CT_, WM_, PG_, PX_) hipLaunchKernelGGL((bal8_dec4_kernel<CT_, WM_, PG_, PX_>), dim3((N + 16 * CT_ - 1) / (16 * CT_)), dim3(64 * WM_), 0, st, \
        (const int8_t*)xh, (const int8_t*)xm, (const int8_t*)xl, (const int32_t*)xe, (const int8_t*)wh, (const int8_t*)wm, \
        (const int8_t*)wl, (const int32_t*)we, (__hip_bfloat16*)y, M, N, K, NB, s_ym, cell, tree)
#define LWM(CT_, PG_, PX_) do { if (WM == 1) L2(CT_, 1, PG_, PX_); else if (WM == 2) L2(CT_, 2, PG_, PX_); else if (WM == 3) L2(CT_, 3, PG_, PX_); else L2(CT_, 4, PG_, PX_); } while (0)
    if (ct == 1 && PG == 4 && PX == 2) LWM(1, 4, 2); else if (ct == 2 && PG == 4 && PX == 2) LWM(2, 4, 2);
    else if (ct == 1 && PG == 8 && PX == 2) LWM(1, 8, 2); else if (ct == 2 && PG == 8 && PX == 2) LWM(2, 8, 2);
    else if (ct == 1 && PG == 8 && PX == 4) LWM(1, 8, 4); else if (ct == 2 && PG == 8 && PX == 4) LWM(2, 8, 4);
    else if (ct == 1 && PG == 4 && PX == 4) LWM(1, 4, 4); else if (ct == 2 && PG == 4 && PX == 4) LWM(2, 4, 4);
    else if (ct == 4 && PG == 4 && PX == 2) LWM(4, 4, 2); else if (ct == 3 && PG == 4 && PX == 2) LWM(3, 4, 2);
    else return 2;
#undef LWM
#undef L2
    return hipGetLastError() == hipSuccess ? 0 : 3;
}


// ------------------------------------------------------------------------------------------------------------------------
// Variant 5 (dec5): dec2 with the KGRID cells of a row-parallel weight split over S = cells workgroups per column tile.
// Workgroup (tile, c) accumulates cell c from zero over its blocks exactly as the sequential kernel does between two cell
// boundaries, rounds it to bf16, writes it to the workspace; the last workgroup of the tile to arrive (atomic counter)
// folds the S cell values in the fixed order (tree (c0 + c1) + (c2 + c3), or cell order) and stores y. Same bits.
template <int CT, int WM, int PG, int PX>
__global__ __launch_bounds__(64 * WM) void bal8_dec5_kernel(
        const int8_t* __restrict__ xh, const int8_t* __restrict__ xm, const int8_t* __restrict__ xl, const int32_t* __restrict__ xe,
        const int8_t* __restrict__ wh, const int8_t* __restrict__ wm, const int8_t* __restrict__ wl, const int32_t* __restrict__ we,
        __hip_bfloat16* __restrict__ y, int M, int N, int K, int NB, long s_ym, int cell, int tree,
        int32_t* __restrict__ ws, int32_t* __restrict__ cnt, int ntiles, int S) {
    constexpr int ROWB = 144, PLANE = 16 * CT * ROWB, SLOT = 3 * PLANE;
    constexpr int NCH = 3 * 16 * CT * 8, NT = 64 * WM, J = (NCH + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) int8_t lds[2 * SLOT];
    __shared__ int is_last;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r16 = lane & 15;
    const int tile = blockIdx.x % ntiles, cidx = blockIdx.x / ntiles;
    const int n_base = tile * 16 * CT;
    const int L = NB / S, b_first = cidx * L, b_end = b_first + L;

    const int8_t* gsrc[J]; int ldso[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int q = tid + j * NT;
        const bool valid = q < NCH;
        const int qq = valid ? q : 0;
        const int p = qq / (16 * CT * 8), rem = qq % (16 * CT * 8), rr = rem / 8, c16 = rem % 8;
        const int n = n_base + rr;
        const int8_t* base = p == 0 ? wh : (p == 1 ? wm : wl);
        gsrc[j] = base + (long)(n < N ? n : 0) * K + c16 * 16;
        ldso[j] = valid ? p * PLANE + rr * ROWB + c16 * 16 : -1;
    }
    const int row = wave * 16 + r16;
    const bool row_ok = row < M;
    const int8_t* pxh = xh + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxm = xm + (long)(row_ok ? row : 0) * K + 32 * g;
    const int8_t* pxl = xl + (long)(row_ok ? row : 0) * K + 32 * g;
    bool col_ok[CT]; int col[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) { col[t] = n_base + 16 * t + r16; col_ok[t] = col[t] < N; }
    int orow[4]; bool orow_ok[4]; int erow[4]; int ecol[CT];
#pragma unroll
    for (int i = 0; i < 4; ++i) { orow[i] = wave * 16 + 4 * g + i; orow_ok[i] = orow[i] < M; erow[i] = orow_ok[i] ? orow[i] : 0; }
#pragma unroll
    for (int t = 0; t < CT; ++t) ecol[t] = col_ok[t] ? col[t] : 0;

    float acc[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;

    i32x4 G[PG][J];
    Frag RX[PX][3]; int32_t REA[PX][4]; int32_t REB[PX][CT];
#define GLOAD(s_, b_) do { const long k_ = (long)((b_) < b_end ? (b_) : b_first) * 128;                                 \
        _Pragma("unroll") for (int j = 0; j < J; ++j)                                                                    \
            G[s_][j] = __builtin_nontemporal_load(reinterpret_cast<const i32x4*>(gsrc[j] + k_)); } while (0)
#define LSTORE(s_, slot_) do { _Pragma("unroll") for (int j = 0; j < J; ++j)                                             \
            if (ldso[j] >= 0) *reinterpret_cast<i32x4*>(lds + (slot_) * SLOT + ldso[j]) = G[s_][j]; } while (0)
#ifdef ABL_CONTIG
    // timing-only: same number of loads, contiguous addresses (lane-major 32-byte fragments, row-major exponents)
    const int8_t* cx = xh + ((long)wave * 2048 + lane * 32) % ((long)M * K);
#define XLOAD(s_, b_) do { const int bb_ = (b_) < b_end ? (b_) : b_first; const long o_ = ((long)bb_ * 6144 * WM) % ((long)M * K - 8192); \
        RX[s_][0] = ldu(cx + o_); RX[s_][1] = ldu(cx + o_ + 2048 * WM); RX[s_][2] = ldu(cx + o_ + 4096 * WM);               \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) REA[s_][i] = xe[(long)bb_ * 4 + (lane & 3) + i];                    \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) REB[s_][t] = we[(long)bb_ * 16 + r16 + t];                           \
    } while (0)
#else
#define XLOAD(s_, b_) do { const int bb_ = (b_) < b_end ? (b_) : b_first; const long k_ = (long)bb_ * 128;              \
        RX[s_][0] = ldu(pxh + k_); RX[s_][1] = ldu(pxm + k_); RX[s_][2] = ldu(pxl + k_);                                   \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) REA[s_][i] = xe[(long)erow[i] * NB + bb_];                           \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) REB[s_][t] = we[(long)ecol[t] * NB + bb_];                          \
    } while (0)
#endif

#pragma unroll
    for (int p = 0; p < PG; ++p) GLOAD(p, b_first + p);
#pragma unroll
    for (int p = 0; p < PX; ++p) XLOAD(p, b_first + p);
    LSTORE(0, 0);

    for (int b0 = b_first; b0 < b_end; b0 += PG) {
#pragma unroll
        for (int p = 0; p < PG; ++p) {
            const int b = b0 + p;
            __syncthreads();
            LSTORE((p + 1) % PG, (p + 1) % 2);
            GLOAD(p, b + PG);
            const int8_t* sl = lds + (p % 2) * SLOT;
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                Frag fw[3];
#pragma unroll
                for (int pl = 0; pl < 3; ++pl) {
                    const i32x4* q = reinterpret_cast<const i32x4*>(sl + pl * PLANE + (16 * t + r16) * ROWB + 32 * g);
                    fw[pl].a = q[0]; fw[pl].b = q[1];
                }
                i32x4 A = {0, 0, 0, 0}, Bv = {0, 0, 0, 0}, C = {0, 0, 0, 0}, D = {0, 0, 0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                    long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                    A = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, A, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, Bv, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, Bv, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, C, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, D, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, D, 0, 0, 0);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int32_t T_hi = (A[i] << 8) + Bv[i];
                    int32_t T_lo = (C[i] << 8) + D[i];
                    float term = __fmul_rn(S2F(T_hi, T_lo), pow2i(REA[p % PX][i] + REB[p % PX][t] - 42));
                    acc[t][i] = __fadd_rn(acc[t][i], term);
                }
            }
            XLOAD(p % PX, b + PX);
        }
    }
#undef GLOAD
#undef LSTORE
#undef XLOAD
    // this workgroup's cell value, rounded to bf16 (as the sequential kernel does at the cell boundary)
    float cv[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            cv[t][i] = bf16_round(acc[t][i]);
            if (orow_ok[i] && col_ok[t])
                __hip_atomic_store(ws + ((long)cidx * M + orow[i]) * N + col[t], __float_as_int(cv[t][i]), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
    // the cell values are agent-coherent stores (sc1); wait until they are acknowledged before the counter update. No
    // agent-scope fence: on gfx942 it writes back / invalidates the whole L2 (buffer_wbl2 / buffer_inv) in every workgroup.
    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    if (tid == 0) {
        const int old = __hip_atomic_fetch_add(cnt + tile, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (old == S - 1);
    }
    __syncthreads();
    if (!is_last) return;
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!col_ok[t]) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!orow_ok[i]) continue;
            float c[4];
            for (int j = 0; j < S; ++j)
                c[j] = (j == cidx) ? cv[t][i]
                                   : __int_as_float(__hip_atomic_load(ws + ((long)j * M + orow[i]) * N + col[t], __ATOMIC_RELAXED,
                                                                      __HIP_MEMORY_SCOPE_AGENT));
            float tot;
            if (tree) {
                tot = (S == 2) ? __fadd_rn(c[0], c[1]) : __fadd_rn(__fadd_rn(c[0], c[1]), __fadd_rn(c[2], c[3]));
            } else {
                tot = 0.f;
                for (int j = 0; j < S; ++j) tot = __fadd_rn(tot, c[j]);
            }
            y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(tot);
        }
    }
    if (tid == 0) __hip_atomic_store(cnt + tile, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

extern "C" int bal8_dec5_launch(const void* xh, const void* xm, const void* xl, const void* xe,
                                const void* wh, const void* wm, const void* wl, const void* we, void* y,
                                int M, int N, int K, int NB, long s_ym, int cell, int tree, int ct, void* ws, void* cnt, void* stream) {
    const int PX = ct / 100 ? ct / 100 : 2; const int PG = (ct / 10) % 10; ct = ct % 10;
    if (M < 1 || M > 64 || K % 128 != 0 || cell <= 0) return 1;
    const int S = NB / cell;
    if (S != 2 && S != 4) return 1;
    if (cell % PG != 0) return 1;
    const int WM = (M + 15) / 16;
    const int ntiles = (N + 16 * ct - 1) / (16 * ct);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
#define L5(CT_, WM_, PG_, PX_) hipLaunchKernelGGL((bal8_dec5_kernel<CT_, WM_, PG_, PX_>), dim3(ntiles * S), dim3(64 * WM_), 0, st, \
        (const int8_t*)xh, (const int8_t*)xm, (const int8_t*)xl, (const int32_t*)xe, (const int8_t*)wh, (const int8_t*)wm, \
        (const int8_t*)wl, (const int32_t*)we, (__hip_bfloat16*)y, M, N, K, NB, s_ym, cell, tree, (int32_t*)ws, (int32_t*)cnt, ntiles, S)
#define LWM5(CT_, PG_, PX_) do { if (WM == 1) L5(CT_, 1, PG_, PX_); else if (WM == 2) L5(CT_, 2, PG_, PX_); else if (WM == 3) L5(CT_, 3, PG_, PX_); else L5(CT_, 4, PG_, PX_); } while (0)
    if (ct == 1 && PG == 4 && PX == 2) LWM5(1, 4, 2); else if (ct == 2 && PG == 4 && PX == 2) LWM5(2, 4, 2);
    else if (ct == 1 && PG == 2 && PX == 2) LWM5(1, 2, 2); else if (ct == 2 && PG == 2 && PX == 2) LWM5(2, 2, 2);
    else return 2;
#undef LWM5
#undef L5
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

// ------------------------------------------------------------------------------------------------------------------------
// Variant 6 (dec6): dec5/dec2 with packed operands, so that every vector load of a wave reads one contiguous range:
//   xp  [NB][RT][3][64 lanes][32 B] activation digits in MFMA-fragment order (lane g*16 + r16 holds row 16 rt + r16,
//       k = 128 b + 32 g .. + 31), rows >= M zero; xeT [NB][Mpad] activation block exponents; weT [NB][Npad] weight block
//       exponents. The weight digit planes stay [N, K] (cooperatively staged in LDS as in dec2).
// S = 1: whole K in one workgroup (KGRID cells folded in the kernel); S = cells (2 or 4): one cell per workgroup, last
// arriver folds (dec5). Same digits, products, order and rounding: same bits.
template <int CT, int WM, int PG, int PX>
__global__ __launch_bounds__(64 * WM) void bal8_dec6_kernel(
        const int8_t* __restrict__ xp, const int32_t* __restrict__ xeT,
        const int8_t* __restrict__ wh, const int8_t* __restrict__ wm, const int8_t* __restrict__ wl, const int32_t* __restrict__ weT,
        __hip_bfloat16* __restrict__ y, int M, int N, int K, int NB, long s_ym, int cell, int tree, int Mpad, int Npad,
        int32_t* __restrict__ ws, int32_t* __restrict__ cnt, int ntiles, int S, int terms) {
    constexpr int ROWB = 144, PLANE = 16 * CT * ROWB, SLOT = 3 * PLANE;
    constexpr int NCH = 3 * 16 * CT * 8, NT = 64 * WM, J = (NCH + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) int8_t lds[2 * SLOT];
    __shared__ int is_last;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r16 = lane & 15;
    const int tile = blockIdx.x % ntiles, cidx = blockIdx.x / ntiles;
    const int rtile = blockIdx.y * WM + wave;              // row tile of this wave (row groups of 16 WM rows along grid y)
    const int n_base = tile * 16 * CT;
    const int L = NB / S, b_first = cidx * L, b_end = b_first + L;
    const int RT = Mpad / 16;

    const int8_t* gsrc[J]; int ldso[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int q = tid + j * NT;
        const bool valid = q < NCH;
        const int qq = valid ? q : 0;
        const int p = qq / (16 * CT * 8), rem = qq % (16 * CT * 8), rr = rem / 8, c16 = rem % 8;
        const int n = n_base + rr;
        const int8_t* base = p == 0 ? wh : (p == 1 ? wm : wl);
        gsrc[j] = base + (long)(n < N ? n : 0) * K + c16 * 16;
        ldso[j] = valid ? p * PLANE + rr * ROWB + c16 * 16 : -1;
    }
    const int rt_c = min(rtile, Mpad / 16 - 1);
    const int8_t* xw = xp + (long)rt_c * 3 * 2048 + lane * 32;     // + (b * RT) * 6144 + plane * 2048
    const int32_t* xew = xeT + rt_c * 16 + 4 * g;                    // + b * Mpad
    bool col_ok[CT]; int col[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) { col[t] = n_base + 16 * t + r16; col_ok[t] = col[t] < N; }
    int orow[4]; bool orow_ok[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { orow[i] = rtile * 16 + 4 * g + i; orow_ok[i] = orow[i] < M; }

    float acc[CT][4], tot[CT][4], pr[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; tot[t][i] = 0.f; pr[t][i] = 0.f; }

    i32x4 G[PG][J];
    Frag RX[PX][3]; i32x4 REA[PX]; int32_t REB[PX][CT];
#define GLOAD(s_, b_) do { const long k_ = (long)((b_) < b_end ? (b_) : b_first) * 128;                                 \
        _Pragma("unroll") for (int j = 0; j < J; ++j)                                                                    \
            G[s_][j] = __builtin_nontemporal_load(reinterpret_cast<const i32x4*>(gsrc[j] + k_)); } while (0)
#define LSTORE(s_, slot_) do { _Pragma("unroll") for (int j = 0; j < J; ++j)                                             \
            if (ldso[j] >= 0) *reinterpret_cast<i32x4*>(lds + (slot_) * SLOT + ldso[j]) = G[s_][j]; } while (0)
#define XLOAD(s_, b_) do { const int bb_ = (b_) < b_end ? (b_) : b_first; const int8_t* p_ = xw + (long)bb_ * RT * 6144;   \
        RX[s_][0] = ldu(p_); RX[s_][1] = ldu(p_ + 2048); RX[s_][2] = ldu(p_ + 4096);                                       \
        REA[s_] = *reinterpret_cast<const i32x4*>(xew + (long)bb_ * Mpad);                                               \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) REB[s_][t] = weT[(long)bb_ * Npad + (col_ok[t] ? col[t] : 0)];      \
    } while (0)

#pragma unroll
    for (int p = 0; p < PG; ++p) GLOAD(p, b_first + p);
#pragma unroll
    for (int p = 0; p < PX; ++p) XLOAD(p, b_first + p);
    LSTORE(0, 0);

    for (int b0 = b_first; b0 < b_end; b0 += PG) {
#pragma unroll
        for (int p = 0; p < PG; ++p) {
            const int b = b0 + p;
            __syncthreads();
            LSTORE((p + 1) % PG, (p + 1) % 2);
            GLOAD(p, b + PG);
            const int8_t* sl = lds + (p % 2) * SLOT;
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                Frag fw[3];
#pragma unroll
                for (int pl = 0; pl < 3; ++pl) {
                    const i32x4* q = reinterpret_cast<const i32x4*>(sl + pl * PLANE + (16 * t + r16) * ROWB + 32 * g);
                    fw[pl].a = q[0]; fw[pl].b = q[1];
                }
                i32x4 A = {0, 0, 0, 0}, Bv = {0, 0, 0, 0}, C = {0, 0, 0, 0}, D = {0, 0, 0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                    long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                    A = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, A, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, Bv, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, Bv, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, C, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, D, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, D, 0, 0, 0);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int32_t T_hi = (A[i] << 8) + Bv[i];
                    int32_t T_lo = (C[i] << 8) + D[i];
                    float term = __fmul_rn(S2F(T_hi, T_lo), pow2i(REA[p % PX][i] + REB[p % PX][t] - 42));
                    if (terms) {
                        if (orow_ok[i] && col_ok[t])
                            __hip_atomic_store(ws + ((long)b * M + orow[i]) * N + col[t], __float_as_int(term), __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT);
                    } else {
                        acc[t][i] = __fadd_rn(acc[t][i], term);
                    }
                }
            }
            if (S == 1 && cell > 0 && (b + 1) % cell == 0) {
                const int jj = b / cell;
#pragma unroll
                for (int t = 0; t < CT; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float c = bf16_round(acc[t][i]);
                        if (tree) {
                            pr[t][i] = (jj % 2 == 0) ? c : __fadd_rn(pr[t][i], c);
                            tot[t][i] = (jj == 1) ? pr[t][i] : ((jj == 3) ? __fadd_rn(tot[t][i], pr[t][i]) : tot[t][i]);
                        } else {
                            tot[t][i] = __fadd_rn(tot[t][i], c);
                        }
                        acc[t][i] = 0.f;
                    }
            }
            XLOAD(p % PX, b + PX);
        }
    }
#undef GLOAD
#undef LSTORE
#undef XLOAD
    if (S == 1) {
#pragma unroll
        for (int t = 0; t < CT; ++t) {
            if (!col_ok[t]) continue;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!orow_ok[i]) continue;
                y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(cell > 0 ? tot[t][i] : acc[t][i]);
            }
        }
        return;
    }
    if (terms) {
        __builtin_amdgcn_s_waitcnt(0);
        __syncthreads();
        if (tid == 0) {
            const int old = __hip_atomic_fetch_add(cnt + blockIdx.y * ntiles + tile, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            is_last = (old == S - 1);
        }
        __syncthreads();
        if (!is_last) return;
#pragma unroll
        for (int t = 0; t < CT; ++t) {
            if (!col_ok[t]) continue;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!orow_ok[i]) continue;
                float a = 0.f, tt = 0.f, pp = 0.f;
                for (int b8 = 0; b8 < NB; b8 += 8) {
                    float tv[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        tv[e] = (b8 + e < NB) ? __int_as_float(__hip_atomic_load(ws + ((long)(b8 + e) * M + orow[i]) * N + col[t],
                                                                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : 0.f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int b = b8 + e;
                        if (b >= NB) break;
                        a = __fadd_rn(a, tv[e]);
                        if (cell > 0 && (b + 1) % cell == 0) {
                            const int jj = b / cell;
                            const float c = bf16_round(a);
                            if (tree) {
                                pp = (jj % 2 == 0) ? c : __fadd_rn(pp, c);
                                tt = (jj == 1) ? pp : ((jj == 3) ? __fadd_rn(tt, pp) : tt);
                            } else {
                                tt = __fadd_rn(tt, c);
                            }
                            a = 0.f;
                        }
                    }
                }
                y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(cell > 0 ? tt : a);
            }
        }
        if (tid == 0) __hip_atomic_store(cnt + blockIdx.y * ntiles + tile, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    float cv[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            cv[t][i] = bf16_round(acc[t][i]);
            if (orow_ok[i] && col_ok[t])
                __hip_atomic_store(ws + ((long)cidx * M + orow[i]) * N + col[t], __float_as_int(cv[t][i]), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    if (tid == 0) {
        const int old = __hip_atomic_fetch_add(cnt + blockIdx.y * ntiles + tile, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (old == S - 1);
    }
    __syncthreads();
    if (!is_last) return;
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!col_ok[t]) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!orow_ok[i]) continue;
            float c[4];
            for (int j = 0; j < S; ++j)
                c[j] = (j == cidx) ? cv[t][i]
                                   : __int_as_float(__hip_atomic_load(ws + ((long)j * M + orow[i]) * N + col[t], __ATOMIC_RELAXED,
                                                                      __HIP_MEMORY_SCOPE_AGENT));
            float tt;
            if (tree) {
                tt = (S == 2) ? __fadd_rn(c[0], c[1]) : __fadd_rn(__fadd_rn(c[0], c[1]), __fadd_rn(c[2], c[3]));
            } else {
                tt = 0.f;
                for (int j = 0; j < S; ++j) tt = __fadd_rn(tt, c[j]);
            }
            y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(tt);
        }
    }
    if (tid == 0) __hip_atomic_store(cnt + blockIdx.y * ntiles + tile, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// code = 1000 * split (1: cells over workgroups, 0: none) + 100 * PX + 10 * PG + CT
extern "C" int bal8_dec6_launch(const void* xp, const void* xeT, const void* wh, const void* wm, const void* wl, const void* weT, void* y,
                                int M, int N, int K, int NB, long s_ym, int cell, int tree, int Mpad, int Npad, int code,
                                void* ws, void* cnt, void* stream) {
    const int split = code / 1000, PX = (code / 100) % 10, PG = (code / 10) % 10, ct = code % 10;
    if (M < 1 || M > 16384 || K % 128 != 0 || Mpad % 16 != 0 || Mpad < M) return 1;
    const int terms = split >= 2 ? 1 : 0;   // split >= 2: K in `split` ranges, per-block terms summed by the last workgroup
    const int S = terms ? split : ((split && cell > 0) ? NB / cell : 1);
    if (terms ? NB % S != 0 : (S != 1 && S != 2 && S != 4)) return 1;
    if ((NB / S) % PG != 0) return 1;
    const int WM = min((M + 15) / 16, 4), RG = (M + 16 * WM - 1) / (16 * WM);
    const int ntiles = (N + 16 * ct - 1) / (16 * ct);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
#define L6(CT_, WM_, PG_, PX_) hipLaunchKernelGGL((bal8_dec6_kernel<CT_, WM_, PG_, PX_>), dim3(ntiles * S, RG), dim3(64 * WM_), 0, st, \
        (const int8_t*)xp, (const int32_t*)xeT, (const int8_t*)wh, (const int8_t*)wm, (const int8_t*)wl, (const int32_t*)weT, \
        (__hip_bfloat16*)y, M, N, K, NB, s_ym, cell, tree, Mpad, Npad, (int32_t*)ws, (int32_t*)cnt, ntiles, S, terms)
#define LWM6(CT_, PG_, PX_) do { if (WM == 1) L6(CT_, 1, PG_, PX_); else if (WM == 2) L6(CT_, 2, PG_, PX_); else if (WM == 3) L6(CT_, 3, PG_, PX_); else L6(CT_, 4, PG_, PX_); } while (0)
    if (ct == 1 && PG == 4 && PX == 2) LWM6(1, 4, 2); else if (ct == 2 && PG == 4 && PX == 2) LWM6(2, 4, 2);
    else if (ct == 1 && PG == 2 && PX == 2) LWM6(1, 2, 2); else if (ct == 2 && PG == 2 && PX == 2) LWM6(2, 2, 2);
    else if (ct == 3 && PG == 2 && PX == 2) LWM6(3, 2, 2); else if (ct == 4 && PG == 2 && PX == 2) LWM6(4, 2, 2);
    else if (ct == 4 && PG == 2 && PX == 1) LWM6(4, 2, 1); else if (ct == 2 && PG == 2 && PX == 1) LWM6(2, 2, 1);
    else return 2;
#undef LWM6
#undef L6
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

// Variant 7 (dec7): dec6 without KGRID cells, K split over S = NB / L workgroups per column tile with an ordered hand-off:
// workgroup (tile, c) computes the fp32 terms of its L blocks into registers, waits until chunk c - 1 has published the
// running sum, adds its terms in increasing k exactly as the sequential kernel does, and publishes (or stores y). Same
// terms, same fp32 additions in the same order: same bits. Deadlock-free: chunk c of a tile has a larger workgroup id than
// chunk c - 1 and every XCD dispatches its workgroups in id order, so a waiting workgroup only waits for dispatched ones.
// (dec6): dec5/dec2 with packed operands, so that every vector load of a wave reads one contiguous range:
//   xp  [NB][RT][3][64 lanes][32 B] activation digits in MFMA-fragment order (lane g*16 + r16 holds row 16 rt + r16,
//       k = 128 b + 32 g .. + 31), rows >= M zero; xeT [NB][Mpad] activation block exponents; weT [NB][Npad] weight block
//       exponents. The weight digit planes stay [N, K] (cooperatively staged in LDS as in dec2).
// S = 1: whole K in one workgroup (KGRID cells folded in the kernel); S = cells (2 or 4): one cell per workgroup, last
// arriver folds (dec5). Same digits, products, order and rounding: same bits.
template <int CT, int WM, int PG, int PX, int L>
__global__ __launch_bounds__(64 * WM) void bal8_dec7_kernel(
        const int8_t* __restrict__ xp, const int32_t* __restrict__ xeT,
        const int8_t* __restrict__ wh, const int8_t* __restrict__ wm, const int8_t* __restrict__ wl, const int32_t* __restrict__ weT,
        __hip_bfloat16* __restrict__ y, int M, int N, int K, int NB, long s_ym, int cell, int tree, int Mpad, int Npad,
        int32_t* __restrict__ ws, int32_t* __restrict__ cnt, int ntiles, int S) {
    constexpr int ROWB = 144, PLANE = 16 * CT * ROWB, SLOT = 3 * PLANE;
    constexpr int NCH = 3 * 16 * CT * 8, NT = 64 * WM, J = (NCH + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) int8_t lds[2 * SLOT];
    __shared__ int is_last;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r16 = lane & 15;
    const int tile = blockIdx.x % ntiles, cidx = blockIdx.x / ntiles;
    const int n_base = tile * 16 * CT;
    const int b_first = cidx * L, b_end = b_first + L;
    const int RT = Mpad / 16;

    const int8_t* gsrc[J]; int ldso[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int q = tid + j * NT;
        const bool valid = q < NCH;
        const int qq = valid ? q : 0;
        const int p = qq / (16 * CT * 8), rem = qq % (16 * CT * 8), rr = rem / 8, c16 = rem % 8;
        const int n = n_base + rr;
        const int8_t* base = p == 0 ? wh : (p == 1 ? wm : wl);
        gsrc[j] = base + (long)(n < N ? n : 0) * K + c16 * 16;
        ldso[j] = valid ? p * PLANE + rr * ROWB + c16 * 16 : -1;
    }
    const int8_t* xw = xp + (long)wave * 3 * 2048 + lane * 32;      // + (b * RT) * 6144 + plane * 2048
    const int32_t* xew = xeT + wave * 16 + 4 * g;                     // + b * Mpad
    bool col_ok[CT]; int col[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) { col[t] = n_base + 16 * t + r16; col_ok[t] = col[t] < N; }
    int orow[4]; bool orow_ok[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { orow[i] = wave * 16 + 4 * g + i; orow_ok[i] = orow[i] < M; }

    float term[L][CT][4];

    i32x4 G[PG][J];
    Frag RX[PX][3]; i32x4 REA[PX]; int32_t REB[PX][CT];
#define GLOAD(s_, b_) do { const long k_ = (long)((b_) < b_end ? (b_) : b_first) * 128;                                 \
        _Pragma("unroll") for (int j = 0; j < J; ++j)                                                                    \
            G[s_][j] = __builtin_nontemporal_load(reinterpret_cast<const i32x4*>(gsrc[j] + k_)); } while (0)
#define LSTORE(s_, slot_) do { _Pragma("unroll") for (int j = 0; j < J; ++j)                                             \
            if (ldso[j] >= 0) *reinterpret_cast<i32x4*>(lds + (slot_) * SLOT + ldso[j]) = G[s_][j]; } while (0)
#define XLOAD(s_, b_) do { const int bb_ = (b_) < b_end ? (b_) : b_first; const int8_t* p_ = xw + (long)bb_ * RT * 6144;   \
        RX[s_][0] = ldu(p_); RX[s_][1] = ldu(p_ + 2048); RX[s_][2] = ldu(p_ + 4096);                                       \
        REA[s_] = *reinterpret_cast<const i32x4*>(xew + (long)bb_ * Mpad);                                               \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) REB[s_][t] = weT[(long)bb_ * Npad + (col_ok[t] ? col[t] : 0)];      \
    } while (0)

#pragma unroll
    for (int p = 0; p < PG; ++p) GLOAD(p, b_first + p);
#pragma unroll
    for (int p = 0; p < PX; ++p) XLOAD(p, b_first + p);
    LSTORE(0, 0);

    {
#pragma unroll
        for (int p = 0; p < L; ++p) {
            const int b = b_first + p;
            __syncthreads();
            LSTORE((p + 1) % PG, (p + 1) % 2);
            GLOAD(p % PG, b + PG);
            const int8_t* sl = lds + (p % 2) * SLOT;
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                Frag fw[3];
#pragma unroll
                for (int pl = 0; pl < 3; ++pl) {
                    const i32x4* q = reinterpret_cast<const i32x4*>(sl + pl * PLANE + (16 * t + r16) * ROWB + 32 * g);
                    fw[pl].a = q[0]; fw[pl].b = q[1];
                }
                i32x4 A = {0, 0, 0, 0}, Bv = {0, 0, 0, 0}, C = {0, 0, 0, 0}, D = {0, 0, 0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                    long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                    A = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, A, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, Bv, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, Bv, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, C, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, D, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, D, 0, 0, 0);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int32_t T_hi = (A[i] << 8) + Bv[i];
                    int32_t T_lo = (C[i] << 8) + D[i];
                    term[p][t][i] = __fmul_rn(S2F(T_hi, T_lo), pow2i(REA[p % PX][i] + REB[p % PX][t] - 42));
                }
            }
            XLOAD(p % PX, b + PX);
        }
    }
#undef GLOAD
#undef LSTORE
#undef XLOAD
    // ordered hand-off of the running sum between the chunks of this column tile
    float acc[CT][4];
    if (cidx == 0) {
#pragma unroll
        for (int t = 0; t < CT; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
    } else {
        if (tid == 0) {
            while (__hip_atomic_load(cnt + tile, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != cidx) __builtin_amdgcn_s_sleep(2);
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < CT; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[t][i] = (orow_ok[i] && col_ok[t])
                    ? __int_as_float(__hip_atomic_load(ws + (long)orow[i] * N + col[t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : 0.f;
    }
#pragma unroll
    for (int p = 0; p < L; ++p)
#pragma unroll
        for (int t = 0; t < CT; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][i] = __fadd_rn(acc[t][i], term[p][t][i]);
    if (cidx < S - 1) {
#pragma unroll
        for (int t = 0; t < CT; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (orow_ok[i] && col_ok[t])
                    __hip_atomic_store(ws + (long)orow[i] * N + col[t], __float_as_int(acc[t][i]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_s_waitcnt(0);
        __syncthreads();
        if (tid == 0) __hip_atomic_store(cnt + tile, cidx + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else {
#pragma unroll
        for (int t = 0; t < CT; ++t) {
            if (!col_ok[t]) continue;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (orow_ok[i]) y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(acc[t][i]);
        }
        if (tid == 0) __hip_atomic_store(cnt + tile, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// code = 100 * PX + 10 * PG + CT; L = blocks per workgroup (S = NB / L chunks)
extern "C" int bal8_dec7_launch(const void* xp, const void* xeT, const void* wh, const void* wm, const void* wl, const void* weT, void* y,
                                int M, int N, int K, int NB, long s_ym, int L, int Mpad, int Npad, int code,
                                void* ws, void* cnt, void* stream) {
    const int PX = (code / 100) % 10, PG = (code / 10) % 10, ct = code % 10;
    if (M < 1 || M > 64 || K % 128 != 0 || Mpad % 16 != 0 || Mpad < M || L < 1 || NB % L != 0) return 1;
    const int S = NB / L;
    const int WM = (M + 15) / 16;
    const int ntiles = (N + 16 * ct - 1) / (16 * ct);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
#define L7(CT_, WM_, PG_, PX_, L_) hipLaunchKernelGGL((bal8_dec7_kernel<CT_, WM_, PG_, PX_, L_>), dim3(ntiles * S), dim3(64 * WM_), 0, st, \
        (const int8_t*)xp, (const int32_t*)xeT, (const int8_t*)wh, (const int8_t*)wm, (const int8_t*)wl, (const int32_t*)weT, \
        (__hip_bfloat16*)y, M, N, K, NB, s_ym, 0, 0, Mpad, Npad, (int32_t*)ws, (int32_t*)cnt, ntiles, S)
#define LWM7(CT_, PG_, PX_, L_) do { if (WM == 1) L7(CT_, 1, PG_, PX_, L_); else if (WM == 2) L7(CT_, 2, PG_, PX_, L_); else if (WM == 3) L7(CT_, 3, PG_, PX_, L_); else L7(CT_, 4, PG_, PX_, L_); } while (0)
#define LL7(CT_, PG_, PX_) do { if (L == 4) LWM7(CT_, PG_, PX_, 4); else if (L == 5) LWM7(CT_, PG_, PX_, 5); else if (L == 8) LWM7(CT_, PG_, PX_, 8); else if (L == 10) LWM7(CT_, PG_, PX_, 10); else return 4; } while (0)
    if (ct == 1 && PG == 2 && PX == 2) LL7(1, 2, 2); else if (ct == 1 && PG == 4 && PX == 2) LL7(1, 4, 2);
    else if (ct == 2 && PG == 2 && PX == 2) LL7(2, 2, 2); else return 2;
#undef LL7
#undef LWM7
#undef L7
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

// Variant 8 (dec8) = dec6 reading the bf16 weight (2 bytes/param) instead of the planes: the threads of a workgroup load
// 16-byte chunks (8 values of one weight row), slice them with the registered block exponent exactly as
// _bal_slice_kernel / hpre2 (q = trunc(w 2^(21 - eb)), balanced digits) and write the three digit planes into LDS.
// Same digits, same products, order and rounding: same bits.
// (dec6): dec5/dec2 with packed operands, so that every vector load of a wave reads one contiguous range:
//   xp  [NB][RT][3][64 lanes][32 B] activation digits in MFMA-fragment order (lane g*16 + r16 holds row 16 rt + r16,
//       k = 128 b + 32 g .. + 31), rows >= M zero; xeT [NB][Mpad] activation block exponents; weT [NB][Npad] weight block
//       exponents. The weight digit planes stay [N, K] (cooperatively staged in LDS as in dec2).
// S = 1: whole K in one workgroup (KGRID cells folded in the kernel); S = cells (2 or 4): one cell per workgroup, last
// arriver folds (dec5). Same digits, products, order and rounding: same bits.
template <int CT, int WM, int PG, int PX>
__global__ __launch_bounds__(64 * WM) void bal8_dec8_kernel(
        const int8_t* __restrict__ xp, const int32_t* __restrict__ xeT,
        const uint16_t* __restrict__ wbf, const int32_t* __restrict__ weT,
        __hip_bfloat16* __restrict__ y, int M, int N, int K, int NB, long s_ym, int cell, int tree, int Mpad, int Npad,
        int32_t* __restrict__ ws, int32_t* __restrict__ cnt, int ntiles, int S) {
    constexpr int ROWB = 144, PLANE = 16 * CT * ROWB, SLOT = 3 * PLANE;
    constexpr int NCH = 16 * CT * 16, NT = 64 * WM, J = (NCH + NT - 1) / NT;   // 16-byte bf16 chunks
    __shared__ __attribute__((aligned(16))) int8_t lds[2 * SLOT];
    __shared__ int is_last;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r16 = lane & 15;
    const int tile = blockIdx.x % ntiles, cidx = blockIdx.x / ntiles;
    const int n_base = tile * 16 * CT;
    const int L = NB / S, b_first = cidx * L, b_end = b_first + L;
    const int RT = Mpad / 16;

    const uint16_t* gsrc[J]; int ldso[J]; int gcol[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int q = tid + j * NT;
        const bool valid = q < NCH;
        const int qq = valid ? q : 0;
        const int rr = qq / 16, c16 = qq % 16;
        const int n = n_base + rr;
        gcol[j] = n < N ? n : 0;
        gsrc[j] = wbf + (long)gcol[j] * K + c16 * 8;
        ldso[j] = valid ? rr * ROWB + c16 * 8 : -1;
    }
    const int8_t* xw = xp + (long)wave * 3 * 2048 + lane * 32;      // + (b * RT) * 6144 + plane * 2048
    const int32_t* xew = xeT + wave * 16 + 4 * g;                     // + b * Mpad
    bool col_ok[CT]; int col[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) { col[t] = n_base + 16 * t + r16; col_ok[t] = col[t] < N; }
    int orow[4]; bool orow_ok[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { orow[i] = wave * 16 + 4 * g + i; orow_ok[i] = orow[i] < M; }

    float acc[CT][4], tot[CT][4], pr[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; tot[t][i] = 0.f; pr[t][i] = 0.f; }

    i32x4 G[PG][J]; int32_t GE[PG][J];
    Frag RX[PX][3]; i32x4 REA[PX]; int32_t REB[PX][CT];
#define GLOAD(s_, b_) do { const int bb_ = (b_) < b_end ? (b_) : b_first; const long k_ = (long)bb_ * 128;              \
        _Pragma("unroll") for (int j = 0; j < J; ++j) {                                                                  \
            G[s_][j] = __builtin_nontemporal_load(reinterpret_cast<const i32x4*>(gsrc[j] + k_));                         \
            GE[s_][j] = weT[(long)bb_ * Npad + gcol[j]]; } } while (0)
#define LSTORE(s_, slot_) do { _Pragma("unroll") for (int j = 0; j < J; ++j) if (ldso[j] >= 0) {                        \
            const float sc_ = pow2i(21 - GE[s_][j]);                                                                     \
            uint32_t ph[2] = {0, 0}, pm[2] = {0, 0}, plo[2] = {0, 0};                                                    \
            _Pragma("unroll") for (int e = 0; e < 8; ++e) {                                                              \
                const uint32_t wv = (uint32_t)G[s_][j][e >> 1];                                                          \
                const float wf = __uint_as_float((e & 1) ? (wv & 0xFFFF0000u) : (wv << 16));                             \
                const int32_t qv = (int32_t)__fmul_rn(wf, sc_);                                                          \
                const uint32_t v = (uint32_t)((qv + 0x808080) ^ 0x808080);                                               \
                const int sh = 8 * (e & 3);                                                                              \
                ph[e >> 2] |= ((v >> 16) & 0xFFu) << sh; pm[e >> 2] |= ((v >> 8) & 0xFFu) << sh; plo[e >> 2] |= (v & 0xFFu) << sh; } \
            int8_t* d_ = lds + (slot_) * SLOT + ldso[j];                                                                 \
            *reinterpret_cast<uint2*>(d_) = make_uint2(ph[0], ph[1]);                                                    \
            *reinterpret_cast<uint2*>(d_ + PLANE) = make_uint2(pm[0], pm[1]);                                            \
            *reinterpret_cast<uint2*>(d_ + 2 * PLANE) = make_uint2(plo[0], plo[1]); } } while (0)
#define XLOAD(s_, b_) do { const int bb_ = (b_) < b_end ? (b_) : b_first; const int8_t* p_ = xw + (long)bb_ * RT * 6144;   \
        RX[s_][0] = ldu(p_); RX[s_][1] = ldu(p_ + 2048); RX[s_][2] = ldu(p_ + 4096);                                       \
        REA[s_] = *reinterpret_cast<const i32x4*>(xew + (long)bb_ * Mpad);                                               \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) REB[s_][t] = weT[(long)bb_ * Npad + (col_ok[t] ? col[t] : 0)];      \
    } while (0)

#pragma unroll
    for (int p = 0; p < PG; ++p) GLOAD(p, b_first + p);
#pragma unroll
    for (int p = 0; p < PX; ++p) XLOAD(p, b_first + p);
    LSTORE(0, 0);

    for (int b0 = b_first; b0 < b_end; b0 += PG) {
#pragma unroll
        for (int p = 0; p < PG; ++p) {
            const int b = b0 + p;
            __syncthreads();
            LSTORE((p + 1) % PG, (p + 1) % 2);
            GLOAD(p, b + PG);
            const int8_t* sl = lds + (p % 2) * SLOT;
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                Frag fw[3];
#pragma unroll
                for (int pl = 0; pl < 3; ++pl) {
                    const i32x4* q = reinterpret_cast<const i32x4*>(sl + pl * PLANE + (16 * t + r16) * ROWB + 32 * g);
                    fw[pl].a = q[0]; fw[pl].b = q[1];
                }
                i32x4 A = {0, 0, 0, 0}, Bv = {0, 0, 0, 0}, C = {0, 0, 0, 0}, D = {0, 0, 0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                    long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                    A = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, A, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, Bv, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, Bv, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, C, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, D, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, D, 0, 0, 0);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int32_t T_hi = (A[i] << 8) + Bv[i];
                    int32_t T_lo = (C[i] << 8) + D[i];
                    float term = __fmul_rn(S2F(T_hi, T_lo), pow2i(REA[p % PX][i] + REB[p % PX][t] - 42));
                    acc[t][i] = __fadd_rn(acc[t][i], term);
                }
            }
            if (S == 1 && cell > 0 && (b + 1) % cell == 0) {
                const int jj = b / cell;
#pragma unroll
                for (int t = 0; t < CT; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float c = bf16_round(acc[t][i]);
                        if (tree) {
                            pr[t][i] = (jj % 2 == 0) ? c : __fadd_rn(pr[t][i], c);
                            tot[t][i] = (jj == 1) ? pr[t][i] : ((jj == 3) ? __fadd_rn(tot[t][i], pr[t][i]) : tot[t][i]);
                        } else {
                            tot[t][i] = __fadd_rn(tot[t][i], c);
                        }
                        acc[t][i] = 0.f;
                    }
            }
            XLOAD(p % PX, b + PX);
        }
    }
#undef GLOAD
#undef LSTORE
#undef XLOAD
    if (S == 1) {
#pragma unroll
        for (int t = 0; t < CT; ++t) {
            if (!col_ok[t]) continue;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!orow_ok[i]) continue;
                y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(cell > 0 ? tot[t][i] : acc[t][i]);
            }
        }
        return;
    }
    float cv[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            cv[t][i] = bf16_round(acc[t][i]);
            if (orow_ok[i] && col_ok[t])
                __hip_atomic_store(ws + ((long)cidx * M + orow[i]) * N + col[t], __float_as_int(cv[t][i]), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    if (tid == 0) {
        const int old = __hip_atomic_fetch_add(cnt + tile, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (old == S - 1);
    }
    __syncthreads();
    if (!is_last) return;
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!col_ok[t]) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!orow_ok[i]) continue;
            float c[4];
            for (int j = 0; j < S; ++j)
                c[j] = (j == cidx) ? cv[t][i]
                                   : __int_as_float(__hip_atomic_load(ws + ((long)j * M + orow[i]) * N + col[t], __ATOMIC_RELAXED,
                                                                      __HIP_MEMORY_SCOPE_AGENT));
            float tt;
            if (tree) {
                tt = (S == 2) ? __fadd_rn(c[0], c[1]) : __fadd_rn(__fadd_rn(c[0], c[1]), __fadd_rn(c[2], c[3]));
            } else {
                tt = 0.f;
                for (int j = 0; j < S; ++j) tt = __fadd_rn(tt, c[j]);
            }
            y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(tt);
        }
    }
    if (tid == 0) __hip_atomic_store(cnt + tile, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// code = 1000 * split (1: cells over workgroups, 0: none) + 100 * PX + 10 * PG + CT
extern "C" int bal8_dec8_launch(const void* xp, const void* xeT, const void* wbf, const void* weT, void* y,
                                int M, int N, int K, int NB, long s_ym, int cell, int tree, int Mpad, int Npad, int code,
                                void* ws, void* cnt, void* stream) {
    const int split = code / 1000, PX = (code / 100) % 10, PG = (code / 10) % 10, ct = code % 10;
    if (M < 1 || M > 64 || K % 128 != 0 || Mpad % 16 != 0 || Mpad < M) return 1;
    const int S = (split && cell > 0) ? NB / cell : 1;
    if (S != 1 && S != 2 && S != 4) return 1;
    if ((NB / S) % PG != 0) return 1;
    const int WM = (M + 15) / 16;
    const int ntiles = (N + 16 * ct - 1) / (16 * ct);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
#define L6(CT_, WM_, PG_, PX_) hipLaunchKernelGGL((bal8_dec8_kernel<CT_, WM_, PG_, PX_>), dim3(ntiles * S), dim3(64 * WM_), 0, st, \
        (const int8_t*)xp, (const int32_t*)xeT, (const uint16_t*)wbf, (const int32_t*)weT, \
        (__hip_bfloat16*)y, M, N, K, NB, s_ym, cell, tree, Mpad, Npad, (int32_t*)ws, (int32_t*)cnt, ntiles, S)
#define LWM6(CT_, PG_, PX_) do { if (WM == 1) L6(CT_, 1, PG_, PX_); else if (WM == 2) L6(CT_, 2, PG_, PX_); else if (WM == 3) L6(CT_, 3, PG_, PX_); else L6(CT_, 4, PG_, PX_); } while (0)
    if (ct == 1 && PG == 4 && PX == 2) LWM6(1, 4, 2); else if (ct == 2 && PG == 4 && PX == 2) LWM6(2, 4, 2);
    else if (ct == 1 && PG == 2 && PX == 2) LWM6(1, 2, 2); else if (ct == 2 && PG == 2 && PX == 2) LWM6(2, 2, 2);
    else return 2;
#undef LWM6
#undef L6
    return hipGetLastError() == hipSuccess ? 0 : 3;
}


// Variant 6s (dec6s) = dec6 with one LDS slot (two barriers per block) so that 3 workgroups fit a CU's 64 KB.
// (dec6): dec5/dec2 with packed operands, so that every vector load of a wave reads one contiguous range:
//   xp  [NB][RT][3][64 lanes][32 B] activation digits in MFMA-fragment order (lane g*16 + r16 holds row 16 rt + r16,
//       k = 128 b + 32 g .. + 31), rows >= M zero; xeT [NB][Mpad] activation block exponents; weT [NB][Npad] weight block
//       exponents. The weight digit planes stay [N, K] (cooperatively staged in LDS as in dec2).
// S = 1: whole K in one workgroup (KGRID cells folded in the kernel); S = cells (2 or 4): one cell per workgroup, last
// arriver folds (dec5). Same digits, products, order and rounding: same bits.
template <int CT, int WM, int PG, int PX>
__global__ __launch_bounds__(64 * WM) void bal8_dec6s_kernel(
        const int8_t* __restrict__ xp, const int32_t* __restrict__ xeT,
        const int8_t* __restrict__ wh, const int8_t* __restrict__ wm, const int8_t* __restrict__ wl, const int32_t* __restrict__ weT,
        __hip_bfloat16* __restrict__ y, int M, int N, int K, int NB, long s_ym, int cell, int tree, int Mpad, int Npad,
        int32_t* __restrict__ ws, int32_t* __restrict__ cnt, int ntiles, int S) {
    constexpr int ROWB = 144, PLANE = 16 * CT * ROWB, SLOT = 3 * PLANE;
    constexpr int NCH = 3 * 16 * CT * 8, NT = 64 * WM, J = (NCH + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) int8_t lds[SLOT];
    __shared__ int is_last;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, g = lane >> 4, r16 = lane & 15;
    const int tile = blockIdx.x % ntiles, cidx = blockIdx.x / ntiles;
    const int rtile = blockIdx.y * WM + wave;              // row tile of this wave (row groups of 16 WM rows along grid y)
    const int n_base = tile * 16 * CT;
    const int L = NB / S, b_first = cidx * L, b_end = b_first + L;
    const int RT = Mpad / 16;

    const int8_t* gsrc[J]; int ldso[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int q = tid + j * NT;
        const bool valid = q < NCH;
        const int qq = valid ? q : 0;
        const int p = qq / (16 * CT * 8), rem = qq % (16 * CT * 8), rr = rem / 8, c16 = rem % 8;
        const int n = n_base + rr;
        const int8_t* base = p == 0 ? wh : (p == 1 ? wm : wl);
        gsrc[j] = base + (long)(n < N ? n : 0) * K + c16 * 16;
        ldso[j] = valid ? p * PLANE + rr * ROWB + c16 * 16 : -1;
    }
    const int rt_c = min(rtile, Mpad / 16 - 1);
    const int8_t* xw = xp + (long)rt_c * 3 * 2048 + lane * 32;     // + (b * RT) * 6144 + plane * 2048
    const int32_t* xew = xeT + rt_c * 16 + 4 * g;                    // + b * Mpad
    bool col_ok[CT]; int col[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) { col[t] = n_base + 16 * t + r16; col_ok[t] = col[t] < N; }
    int orow[4]; bool orow_ok[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { orow[i] = rtile * 16 + 4 * g + i; orow_ok[i] = orow[i] < M; }

    float acc[CT][4], tot[CT][4], pr[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; tot[t][i] = 0.f; pr[t][i] = 0.f; }

    i32x4 G[PG][J];
    Frag RX[PX][3]; i32x4 REA[PX]; int32_t REB[PX][CT];
#define GLOAD(s_, b_) do { const long k_ = (long)((b_) < b_end ? (b_) : b_first) * 128;                                 \
        _Pragma("unroll") for (int j = 0; j < J; ++j)                                                                    \
            G[s_][j] = __builtin_nontemporal_load(reinterpret_cast<const i32x4*>(gsrc[j] + k_)); } while (0)
#define LSTORE(s_, slot_) do { _Pragma("unroll") for (int j = 0; j < J; ++j)                                             \
            if (ldso[j] >= 0) *reinterpret_cast<i32x4*>(lds + (slot_) * SLOT + ldso[j]) = G[s_][j]; } while (0)
#define XLOAD(s_, b_) do { const int bb_ = (b_) < b_end ? (b_) : b_first; const int8_t* p_ = xw + (long)bb_ * RT * 6144;   \
        RX[s_][0] = ldu(p_); RX[s_][1] = ldu(p_ + 2048); RX[s_][2] = ldu(p_ + 4096);                                       \
        REA[s_] = *reinterpret_cast<const i32x4*>(xew + (long)bb_ * Mpad);                                               \
        _Pragma("unroll") for (int t = 0; t < CT; ++t) REB[s_][t] = weT[(long)bb_ * Npad + (col_ok[t] ? col[t] : 0)];      \
    } while (0)

#pragma unroll
    for (int p = 0; p < PG; ++p) GLOAD(p, b_first + p);
#pragma unroll
    for (int p = 0; p < PX; ++p) XLOAD(p, b_first + p);

    for (int b0 = b_first; b0 < b_end; b0 += PG) {
#pragma unroll
        for (int p = 0; p < PG; ++p) {
            const int b = b0 + p;
            __syncthreads();                        // every wave is done with the slot (block b - 1)
            LSTORE(p, 0);
            GLOAD(p, b + PG);
            __syncthreads();
            const int8_t* sl = lds;
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                Frag fw[3];
#pragma unroll
                for (int pl = 0; pl < 3; ++pl) {
                    const i32x4* q = reinterpret_cast<const i32x4*>(sl + pl * PLANE + (16 * t + r16) * ROWB + 32 * g);
                    fw[pl].a = q[0]; fw[pl].b = q[1];
                }
                i32x4 A = {0, 0, 0, 0}, Bv = {0, 0, 0, 0}, C = {0, 0, 0, 0}, D = {0, 0, 0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    long ah = op8(RX[p % PX][0], s), am = op8(RX[p % PX][1], s), al = op8(RX[p % PX][2], s);
                    long bh = op8(fw[0], s), bm = op8(fw[1], s), bl = op8(fw[2], s);
                    A = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bh, A, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bm, Bv, 0, 0, 0);
                    Bv = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bh, Bv, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(ah, bl, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bm, C, 0, 0, 0);
                    C = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bh, C, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(am, bl, D, 0, 0, 0);
                    D = __builtin_amdgcn_mfma_i32_16x16x32_i8(al, bm, D, 0, 0, 0);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int32_t T_hi = (A[i] << 8) + Bv[i];
                    int32_t T_lo = (C[i] << 8) + D[i];
                    float term = __fmul_rn(S2F(T_hi, T_lo), pow2i(REA[p % PX][i] + REB[p % PX][t] - 42));
                    acc[t][i] = __fadd_rn(acc[t][i], term);
                }
            }
            if (S == 1 && cell > 0 && (b + 1) % cell == 0) {
                const int jj = b / cell;
#pragma unroll
                for (int t = 0; t < CT; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float c = bf16_round(acc[t][i]);
                        if (tree) {
                            pr[t][i] = (jj % 2 == 0) ? c : __fadd_rn(pr[t][i], c);
                            tot[t][i] = (jj == 1) ? pr[t][i] : ((jj == 3) ? __fadd_rn(tot[t][i], pr[t][i]) : tot[t][i]);
                        } else {
                            tot[t][i] = __fadd_rn(tot[t][i], c);
                        }
                        acc[t][i] = 0.f;
                    }
            }
            XLOAD(p % PX, b + PX);
        }
    }
#undef GLOAD
#undef LSTORE
#undef XLOAD
    if (S == 1) {
#pragma unroll
        for (int t = 0; t < CT; ++t) {
            if (!col_ok[t]) continue;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!orow_ok[i]) continue;
                y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(cell > 0 ? tot[t][i] : acc[t][i]);
            }
        }
        return;
    }
    float cv[CT][4];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            cv[t][i] = bf16_round(acc[t][i]);
            if (orow_ok[i] && col_ok[t])
                __hip_atomic_store(ws + ((long)cidx * M + orow[i]) * N + col[t], __float_as_int(cv[t][i]), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    if (tid == 0) {
        const int old = __hip_atomic_fetch_add(cnt + blockIdx.y * ntiles + tile, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (old == S - 1);
    }
    __syncthreads();
    if (!is_last) return;
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!col_ok[t]) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!orow_ok[i]) continue;
            float c[4];
            for (int j = 0; j < S; ++j)
                c[j] = (j == cidx) ? cv[t][i]
                                   : __int_as_float(__hip_atomic_load(ws + ((long)j * M + orow[i]) * N + col[t], __ATOMIC_RELAXED,
                                                                      __HIP_MEMORY_SCOPE_AGENT));
            float tt;
            if (tree) {
                tt = (S == 2) ? __fadd_rn(c[0], c[1]) : __fadd_rn(__fadd_rn(c[0], c[1]), __fadd_rn(c[2], c[3]));
            } else {
                tt = 0.f;
                for (int j = 0; j < S; ++j) tt = __fadd_rn(tt, c[j]);
            }
            y[(long)orow[i] * s_ym + col[t]] = __float2bfloat16(tt);
        }
    }
    if (tid == 0) __hip_atomic_store(cnt + blockIdx.y * ntiles + tile, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// code = 1000 * split (1: cells over workgroups, 0: none) + 100 * PX + 10 * PG + CT
extern "C" int bal8_dec6s_launch(const void* xp, const void* xeT, const void* wh, const void* wm, const void* wl, const void* weT, void* y,
                                int M, int N, int K, int NB, long s_ym, int cell, int tree, int Mpad, int Npad, int code,
                                void* ws, void* cnt, void* stream) {
    const int split = code / 1000, PX = (code / 100) % 10, PG = (code / 10) % 10, ct = code % 10;
    if (M < 1 || M > 16384 || K % 128 != 0 || Mpad % 16 != 0 || Mpad < M) return 1;
    const int S = (split && cell > 0) ? NB / cell : 1;
    if (S != 1 && S != 2 && S != 4) return 1;
    if ((NB / S) % PG != 0) return 1;
    const int WM = min((M + 15) / 16, 4), RG = (M + 16 * WM - 1) / (16 * WM);
    const int ntiles = (N + 16 * ct - 1) / (16 * ct);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
#define L6(CT_, WM_, PG_, PX_) hipLaunchKernelGGL((bal8_dec6s_kernel<CT_, WM_, PG_, PX_>), dim3(ntiles * S, RG), dim3(64 * WM_), 0, st, \
        (const int8_t*)xp, (const int32_t*)xeT, (const int8_t*)wh, (const int8_t*)wm, (const int8_t*)wl, (const int32_t*)weT, \
        (__hip_bfloat16*)y, M, N, K, NB, s_ym, cell, tree, Mpad, Npad, (int32_t*)ws, (int32_t*)cnt, ntiles, S)
#define LWM6(CT_, PG_, PX_) do { if (WM == 1) L6(CT_, 1, PG_, PX_); else if (WM == 2) L6(CT_, 2, PG_, PX_); else if (WM == 3) L6(CT_, 3, PG_, PX_); else L6(CT_, 4, PG_, PX_); } while (0)
    if (ct == 1 && PG == 4 && PX == 2) LWM6(1, 4, 2); else if (ct == 2 && PG == 4 && PX == 2) LWM6(2, 4, 2);
    else if (ct == 1 && PG == 2 && PX == 2) LWM6(1, 2, 2); else if (ct == 2 && PG == 2 && PX == 2) LWM6(2, 2, 2);
    else if (ct == 3 && PG == 2 && PX == 2) LWM6(3, 2, 2); else if (ct == 4 && PG == 2 && PX == 2) LWM6(4, 2, 2);
    else if (ct == 4 && PG == 2 && PX == 1) LWM6(4, 2, 1); else if (ct == 2 && PG == 2 && PX == 1) LWM6(2, 2, 1);
    else return 2;
#undef LWM6
#undef L6
    return hipGetLastError() == hipSuccess ? 0 : 3;
}
