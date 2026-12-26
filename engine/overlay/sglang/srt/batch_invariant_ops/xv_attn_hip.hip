// XV attention and recurrent updates for AMD and NVIDIA. Both use the xv_math arithmetic and reduction order.
// Build: hipcc -O3 --offload-arch=gfx942 -ffp-contract=off -fPIC -shared -o libxvattn.so xv_attn_hip.hip
// NVIDIA (SGLANG_DET_XV_CUDA_ATTN=1): the same source through nvcc with -DXV_CUDA -fmad=false (no fp contraction, as
// -ffp-contract=off above). XV_CUDA only maps the four HIP runtime names onto CUDA and leaves out the rmsnorm kernel
// (64-lane shuffles); every kernel body is unchanged, and __fmaf_rn / __fmul_rn / __fadd_rn / __fsub_rn are IEEE ops on both.
#ifdef XV_CUDA
#include <cuda_runtime.h>
#include <cuda_bf16.h>
typedef __nv_bfloat16 __hip_bfloat16;
typedef cudaStream_t hipStream_t;
#define hipGetLastError cudaGetLastError
#define hipSuccess cudaSuccess
#define __shfl_xor(v, o, w) __shfl_xor_sync(0xffffffffu, (v), (o), (w))
#define hipLaunchKernelGGL(K, G, B, S, ST, ...) K<<<(G), (B), (S), (ST)>>>(__VA_ARGS__)
#else
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#endif
#include <stdint.h>
#include <math.h>

typedef __hip_bfloat16 bf16;

__device__ __forceinline__ float bf2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2bf(float x) { return __float2bfloat16(x); }   // round to nearest even
__device__ __forceinline__ float bfr(float x) { return bf2f(f2bf(x)); }

// 8 bf16 in 16 bytes -> fp32 (exact)
__device__ __forceinline__ void unpack8(const uint4 u, float* f) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) { f[2 * i] = __uint_as_float(w[i] << 16); f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u); }
}

// xv_math.xv_exp2 op for op
__device__ __forceinline__ float xv_exp2(float x) {
    x = fminf(fmaxf(x, -150.0f), 128.0f);
    const float n = floorf(__fadd_rn(x, 0.5f));
    const float f = __fsub_rn(x, n);
    float p = __fmaf_rn(f, 1.3215486790144307e-06f, 1.525273380405984e-05f);
    p = __fmaf_rn(p, f, 0.00015403530393381606f);
    p = __fmaf_rn(p, f, 0.0013333558146428443f);
    p = __fmaf_rn(p, f, 0.009618129107628477f);
    p = __fmaf_rn(p, f, 0.05550410866482158f);
    p = __fmaf_rn(p, f, 0.2402265069591007f);
    p = __fmaf_rn(p, f, 0.6931471805599453f);
    p = __fmaf_rn(p, f, 1.0f);
    const int ni = (int)n;
    const int nc = min(max(ni, -126), 127);
    float r = __fmul_rn(p, __int_as_float((nc + 127) << 23));
    r = (ni < -126) ? 0.0f : r;
    r = (ni > 127) ? INFINITY : r;
    return r;
}
__device__ __forceinline__ float texp(float x) { return xv_exp2(__fmul_rn(x, __int_as_float(0x3FB8AA3B))); }
__device__ __forceinline__ float tsafe_exp(float x) { return texp(x <= 0.f ? x : -INFINITY); }

// ---------------------------------------------------------------------------------------------------------------
// GDN per-row decode: xa_gdn_rowdec_kernel (K = V = 128, BT = 64, beta / g / state fp32). One block = (window, head),
// 128 threads: thread t owns V column t (and K index t of w).
template <int KS = 128>
__device__ __forceinline__ void gdn_chunk_state(const bf16* __restrict__ sK, const float* __restrict__ sSe,
                                                const float* __restrict__ vn_col, const float* hsrc, float* dst,
                                                const float eg) {
    constexpr int K = 128, V = 128, BT = 64;
    float tk[K];
#pragma unroll
    for (int i = 0; i < K; ++i) tk[i] = 0.f;
    float nxt = vn_col[0];
    for (int j = 0; j < BT; ++j) {
        const float cur = nxt;
        if (j + 1 < BT) nxt = vn_col[(int64_t)(j + 1) * V];
        const float vc = bfr(__fmul_rn(cur, sSe[j]));
        const uint4* kj = reinterpret_cast<const uint4*>(sK + j * KS);
#pragma unroll
        for (int c8 = 0; c8 < K / 8; ++c8) {
            float kf[8];
            unpack8(kj[c8], kf);
#pragma unroll
            for (int e = 0; e < 8; ++e) tk[8 * c8 + e] = __fmaf_rn(kf[e], vc, tk[8 * c8 + e]);
        }
    }
#pragma unroll
    for (int i4 = 0; i4 < K / 4; ++i4) {
        const float4 h4 = hsrc ? reinterpret_cast<const float4*>(hsrc)[i4] : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 r;
        r.x = __fadd_rn(__fmul_rn(hsrc ? __fadd_rn(0.f, h4.x) : 0.f, eg), tk[4 * i4 + 0]);
        r.y = __fadd_rn(__fmul_rn(hsrc ? __fadd_rn(0.f, h4.y) : 0.f, eg), tk[4 * i4 + 1]);
        r.z = __fadd_rn(__fmul_rn(hsrc ? __fadd_rn(0.f, h4.z) : 0.f, eg), tk[4 * i4 + 2]);
        r.w = __fadd_rn(__fmul_rn(hsrc ? __fadd_rn(0.f, h4.w) : 0.f, eg), tk[4 * i4 + 3]);
        reinterpret_cast<float4*>(dst)[i4] = r;
    }
}

// gdn_chunk_state over KC columns of the state row (sK rows of KC bf16): the same chain per element, so the state can be
// updated in column slices with a smaller k tile in LDS.
template <int KC>
__device__ __forceinline__ void gdn_chunk_state_cols(const bf16* __restrict__ sK, const float* __restrict__ sSe,
                                                     const float* __restrict__ vn_col, const float* hsrc, float* dst,
                                                     const float eg) {
    constexpr int V = 128, BT = 64;
    float tk[KC];
#pragma unroll
    for (int i = 0; i < KC; ++i) tk[i] = 0.f;
    float nxt = vn_col[0];
    for (int j = 0; j < BT; ++j) {
        const float cur = nxt;
        if (j + 1 < BT) nxt = vn_col[(int64_t)(j + 1) * V];
        const float vc = bfr(__fmul_rn(cur, sSe[j]));
        const uint4* kj = reinterpret_cast<const uint4*>(sK + j * KC);
#pragma unroll
        for (int c8 = 0; c8 < KC / 8; ++c8) {
            float kf[8];
            unpack8(kj[c8], kf);
#pragma unroll
            for (int e = 0; e < 8; ++e) tk[8 * c8 + e] = __fmaf_rn(kf[e], vc, tk[8 * c8 + e]);
        }
    }
#pragma unroll
    for (int i4 = 0; i4 < KC / 4; ++i4) {
        const float4 h4 = hsrc ? reinterpret_cast<const float4*>(hsrc)[i4] : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 r;
        r.x = __fadd_rn(__fmul_rn(hsrc ? __fadd_rn(0.f, h4.x) : 0.f, eg), tk[4 * i4 + 0]);
        r.y = __fadd_rn(__fmul_rn(hsrc ? __fadd_rn(0.f, h4.y) : 0.f, eg), tk[4 * i4 + 1]);
        r.z = __fadd_rn(__fmul_rn(hsrc ? __fadd_rn(0.f, h4.z) : 0.f, eg), tk[4 * i4 + 2]);
        r.w = __fadd_rn(__fmul_rn(hsrc ? __fadd_rn(0.f, h4.w) : 0.f, eg), tk[4 * i4 + 3]);
        reinterpret_cast<float4*>(dst)[i4] = r;
    }
}

template <bool COMPACT>
__global__ void __launch_bounds__(128) xv_gdn_rowdec_kernel(
        const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
        const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ pool, const int* __restrict__ idx,
        const int* __restrict__ st, const int* __restrict__ nb, bf16* __restrict__ o, const float scale,
        const int64_t s_pool, const float* __restrict__ cache, const int* __restrict__ slot, const int64_t s_cs,
        const int64_t s_ch, float* __restrict__ vnc, const int* __restrict__ vn_valid, const int64_t s_vs,
        const int64_t s_vh, const int H, const int Hg) {
    constexpr int K = 128, V = 128, BT = 64;
    __shared__ float sA[BT], sBeta[BT], sGw[BT], sG[BT], sW[K], sQ[K], sAq[BT], sSe[BT];
    __shared__ __attribute__((aligned(16))) bf16 sK[BT * K];
    const int i_n = blockIdx.x / H, i_h = blockIdx.x % H, t = threadIdx.x;
    const int bos = i_n * BT, kh = i_h / (H / Hg);
    const int64_t wrow = (int64_t)bos;
    const int64_t kq_off = (wrow * Hg + kh) * K;
    const int r = nb[i_n], sblk = r / 16;
    const int64_t i_slot = slot[i_n], index = idx[i_n];
    const bool valid_state = index >= 0;
    float* h0 = pool + (valid_state ? index : 0) * s_pool + (int64_t)i_h * V * K;
    float* p_vn = vnc + i_slot * s_vs + (int64_t)i_h * s_vh;
    const float* a_rows = cache + i_slot * s_cs + (int64_t)i_h * s_ch;
    if (t < BT) {
        const float gg = g[(int64_t)(bos + t) * H + i_h];
        sG[t] = gg; sGw[t] = texp(gg); sBeta[t] = beta[(int64_t)(bos + t) * H + i_h];
    }
    auto uw = [&](int j) -> float {
        __syncthreads();
        if (t < BT) sA[t] = (t < (j / 16 + 1) * 16) ? bfr(a_rows[(int64_t)j * BT + t]) : 0.f;
        __syncthreads();
        float u = 0.f, w = 0.f;
        for (int c8 = 0; c8 < BT; c8 += 8) {
            bf16 vv[8], kk[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                vv[e] = v[((wrow + c8 + e) * H + i_h) * V + t];
                kk[e] = k[kq_off + (int64_t)(c8 + e) * Hg * K + t];
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int c = c8 + e;
                const float a_c = sA[c], b_beta = sBeta[c];
                u = __fmaf_rn(a_c, bfr(__fmul_rn(bf2f(vv[e]), b_beta)), u);
                w = __fmaf_rn(a_c, bfr(__fmul_rn(__fmul_rn(bf2f(kk[e]), b_beta), sGw[c])), w);
            }
        }
        sW[t] = bfr(w);
        __syncthreads();
        return bfr(u);
    };
    const float4* hrow = reinterpret_cast<const float4*>(h0 + (int64_t)t * K);
    const int j0 = min(vn_valid[i_n], r);
    for (int j = j0; j < r; ++j) {
        const float u = uw(j);
        float vn = 0.f;
#pragma unroll 4
        for (int c4 = 0; c4 < K / 4; ++c4) {
            const float4 h4 = valid_state ? hrow[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
            vn = __fmaf_rn(sW[4 * c4 + 0], bfr(h4.x), vn); vn = __fmaf_rn(sW[4 * c4 + 1], bfr(h4.y), vn);
            vn = __fmaf_rn(sW[4 * c4 + 2], bfr(h4.z), vn); vn = __fmaf_rn(sW[4 * c4 + 3], bfr(h4.w), vn);
        }
        p_vn[(int64_t)j * V + t] = __fsub_rn(u, vn);
    }
    const float u = uw(r);
    sQ[t] = bf2f(q[kq_off + (int64_t)r * Hg * K + t]);
    __syncthreads();
    float vn = 0.f, b_o = 0.f;
#pragma unroll 4
    for (int c4 = 0; c4 < K / 4; ++c4) {
        const float4 h4 = valid_state ? hrow[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
        const float h_0 = bfr(h4.x), h_1 = bfr(h4.y), h_2 = bfr(h4.z), h_3 = bfr(h4.w);
        vn = __fmaf_rn(sW[4 * c4 + 0], h_0, vn); b_o = __fmaf_rn(sQ[4 * c4 + 0], h_0, b_o);
        vn = __fmaf_rn(sW[4 * c4 + 1], h_1, vn); b_o = __fmaf_rn(sQ[4 * c4 + 1], h_1, b_o);
        vn = __fmaf_rn(sW[4 * c4 + 2], h_2, vn); b_o = __fmaf_rn(sQ[4 * c4 + 2], h_2, b_o);
        vn = __fmaf_rn(sW[4 * c4 + 3], h_3, vn); b_o = __fmaf_rn(sQ[4 * c4 + 3], h_3, b_o);
    }
    const float vn_r = __fsub_rn(u, vn);
    p_vn[(int64_t)r * V + t] = vn_r;
    const float b_gs = g[(int64_t)(bos + r) * H + i_h];
    if (t < BT) {
        const bf16* kr = k + kq_off + (int64_t)t * Hg * K;
        float aq = 0.f;
#pragma unroll 2
        for (int c8 = 0; c8 < K / 8; ++c8) {
            const uint4 kk = *reinterpret_cast<const uint4*>(kr + 8 * c8);
            float kf[8];
            unpack8(kk, kf);
#pragma unroll
            for (int e = 0; e < 8; ++e) aq = __fmaf_rn(sQ[8 * c8 + e], kf[e], aq);
        }
        aq = __fmul_rn(aq, tsafe_exp(__fsub_rn(b_gs, sG[t])));
        sAq[t] = bfr(t <= r ? aq : 0.f);
    }
    __syncthreads();
    const float vn_rb = bfr(vn_r);
    float acc = 0.f;
    for (int j8 = 0; j8 < (sblk + 1) * 16; j8 += 8) {
        float vj[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) vj[e] = (j8 + e < r) ? bfr(p_vn[(int64_t)(j8 + e) * V + t]) : 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc = __fmaf_rn(sAq[j8 + e], (j8 + e == r) ? vn_rb : vj[e], acc);
    }
    if (sblk < BT / 16 - 1) acc = __fadd_rn(acc, 0.f);
    b_o = __fmul_rn(b_o, texp(b_gs));
    const float out = __fadd_rn(__fmul_rn(b_o, scale), __fmul_rn(acc, scale));
    if (COMPACT) o[((int64_t)i_n * H + i_h) * V + t] = f2bf(out);
    else o[((int64_t)(bos + r) * H + i_h) * V + t] = f2bf(out);
    if (st[i_n] == 1 && valid_state) {
        const float g_last = sG[BT - 1];
        if (t < BT) sSe[t] = tsafe_exp(__fsub_rn(g_last, sG[t]));
        for (int idx2 = t; idx2 < BT * K / 8; idx2 += 128) {
            const int j = idx2 / (K / 8), c = (idx2 % (K / 8)) * 8;
            *reinterpret_cast<uint4*>(sK + j * K + c) = *reinterpret_cast<const uint4*>(k + kq_off + (int64_t)j * Hg * K + c);
        }
        __syncthreads();
        gdn_chunk_state(sK, sSe, p_vn + t, h0 + (int64_t)t * K, h0 + (int64_t)t * K, texp(g_last));
    }
}

template <bool COMPACT>
__global__ void __launch_bounds__(128) xv_gdn_rowdec2_kernel(
        const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
        const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ pool, const int* __restrict__ idx,
        const int* __restrict__ st, const int* __restrict__ nb, bf16* __restrict__ o, const float scale,
        const int64_t s_pool, const float* __restrict__ cache, const int* __restrict__ slot, const int64_t s_cs,
        const int64_t s_ch, float* __restrict__ vnc, const int* __restrict__ vn_valid, const int64_t s_vs,
        const int64_t s_vh, const int H, const int Hg) {
    constexpr int K = 128, V = 128, BT = 64;
    __shared__ float sA[BT], sBeta[BT], sGw[BT], sG[BT], sW[K], sQ[K], sAq[BT], sSe[BT];
    __shared__ __attribute__((aligned(16))) bf16 sK[BT * K];
    const int i_n = blockIdx.x / H, i_h = blockIdx.x % H, t = threadIdx.x;
    const int bos = i_n * BT, kh = i_h / (H / Hg);
    const int64_t wrow = (int64_t)bos;
    const int64_t kq_off = (wrow * Hg + kh) * K;
    const int r = nb[i_n], sblk = r / 16;
    const int64_t i_slot = slot[i_n], index = idx[i_n];
    const bool valid_state = index >= 0;
    float* h0 = pool + (valid_state ? index : 0) * s_pool + (int64_t)i_h * V * K;
    float* p_vn = vnc + i_slot * s_vs + (int64_t)i_h * s_vh;
    const float* a_rows = cache + i_slot * s_cs + (int64_t)i_h * s_ch;
    if (t < BT) {
        const float gg = g[(int64_t)(bos + t) * H + i_h];
        sG[t] = gg; sGw[t] = texp(gg); sBeta[t] = beta[(int64_t)(bos + t) * H + i_h];
    }
    auto uw = [&](int j) -> float {
        __syncthreads();
        if (t < BT) sA[t] = (t < (j / 16 + 1) * 16) ? bfr(a_rows[(int64_t)j * BT + t]) : 0.f;
        __syncthreads();
        float u = 0.f, w = 0.f;
        bf16 vv[BT], kk[BT];
#pragma unroll
        for (int c = 0; c < BT; ++c) {                     // all loads first (memory-level parallelism)
            vv[c] = v[((wrow + c) * H + i_h) * V + t];
            kk[c] = k[kq_off + (int64_t)c * Hg * K + t];
        }
#pragma unroll
        for (int c = 0; c < BT; ++c) {                     // the two chains in order, as v1
            const float a_c = sA[c], b_beta = sBeta[c];
            u = __fmaf_rn(a_c, bfr(__fmul_rn(bf2f(vv[c]), b_beta)), u);
            w = __fmaf_rn(a_c, bfr(__fmul_rn(__fmul_rn(bf2f(kk[c]), b_beta), sGw[c])), w);
        }
        sW[t] = bfr(w);
        __syncthreads();
        return bfr(u);
    };
    const float4* hrow = reinterpret_cast<const float4*>(h0 + (int64_t)t * K);
    const int j0 = min(vn_valid[i_n], r);
    for (int j = j0; j < r; ++j) {
        const float u = uw(j);
        float vn = 0.f;
#pragma unroll 4
        for (int c4 = 0; c4 < K / 4; ++c4) {
            const float4 h4 = valid_state ? hrow[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
            vn = __fmaf_rn(sW[4 * c4 + 0], bfr(h4.x), vn); vn = __fmaf_rn(sW[4 * c4 + 1], bfr(h4.y), vn);
            vn = __fmaf_rn(sW[4 * c4 + 2], bfr(h4.z), vn); vn = __fmaf_rn(sW[4 * c4 + 3], bfr(h4.w), vn);
        }
        p_vn[(int64_t)j * V + t] = __fsub_rn(u, vn);
    }
    const float u = uw(r);
    sQ[t] = bf2f(q[kq_off + (int64_t)r * Hg * K + t]);
    __syncthreads();
    float vn = 0.f, b_o = 0.f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float4 hb[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) hb[e] = valid_state ? hrow[16 * half + e] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const int c4 = 16 * half + e;
            const float h_0 = bfr(hb[e].x), h_1 = bfr(hb[e].y), h_2 = bfr(hb[e].z), h_3 = bfr(hb[e].w);
            vn = __fmaf_rn(sW[4 * c4 + 0], h_0, vn); b_o = __fmaf_rn(sQ[4 * c4 + 0], h_0, b_o);
            vn = __fmaf_rn(sW[4 * c4 + 1], h_1, vn); b_o = __fmaf_rn(sQ[4 * c4 + 1], h_1, b_o);
            vn = __fmaf_rn(sW[4 * c4 + 2], h_2, vn); b_o = __fmaf_rn(sQ[4 * c4 + 2], h_2, b_o);
            vn = __fmaf_rn(sW[4 * c4 + 3], h_3, vn); b_o = __fmaf_rn(sQ[4 * c4 + 3], h_3, b_o);
        }
    }
    const float vn_r = __fsub_rn(u, vn);
    p_vn[(int64_t)r * V + t] = vn_r;
    const float b_gs = g[(int64_t)(bos + r) * H + i_h];
    if (t < BT) {
        const bf16* kr = k + kq_off + (int64_t)t * Hg * K;
        float aq = 0.f;
        uint4 kr16[K / 8];
#pragma unroll
        for (int c8 = 0; c8 < K / 8; ++c8) kr16[c8] = *reinterpret_cast<const uint4*>(kr + 8 * c8);
#pragma unroll
        for (int c8 = 0; c8 < K / 8; ++c8) {
            float kf[8];
            unpack8(kr16[c8], kf);
#pragma unroll
            for (int e = 0; e < 8; ++e) aq = __fmaf_rn(sQ[8 * c8 + e], kf[e], aq);
        }
        aq = __fmul_rn(aq, tsafe_exp(__fsub_rn(b_gs, sG[t])));
        sAq[t] = bfr(t <= r ? aq : 0.f);
    }
    __syncthreads();
    const float vn_rb = bfr(vn_r);
    float acc = 0.f;
    for (int j16 = 0; j16 < (sblk + 1) * 16; j16 += 16) {
        float vj[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) vj[e] = (j16 + e < r) ? p_vn[(int64_t)(j16 + e) * V + t] : 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) acc = __fmaf_rn(sAq[j16 + e], (j16 + e == r) ? vn_rb : ((j16 + e < r) ? bfr(vj[e]) : 0.f), acc);
    }
    if (sblk < BT / 16 - 1) acc = __fadd_rn(acc, 0.f);
    b_o = __fmul_rn(b_o, texp(b_gs));
    const float out = __fadd_rn(__fmul_rn(b_o, scale), __fmul_rn(acc, scale));
    if (COMPACT) o[((int64_t)i_n * H + i_h) * V + t] = f2bf(out);
    else o[((int64_t)(bos + r) * H + i_h) * V + t] = f2bf(out);
    if (st[i_n] == 1 && valid_state) {
        const float g_last = sG[BT - 1];
        if (t < BT) sSe[t] = tsafe_exp(__fsub_rn(g_last, sG[t]));
        for (int idx2 = t; idx2 < BT * K / 8; idx2 += 128) {
            const int j = idx2 / (K / 8), c = (idx2 % (K / 8)) * 8;
            *reinterpret_cast<uint4*>(sK + j * K + c) = *reinterpret_cast<const uint4*>(k + kq_off + (int64_t)j * Hg * K + c);
        }
        __syncthreads();
        gdn_chunk_state(sK, sSe, p_vn + t, h0 + (int64_t)t * K, h0 + (int64_t)t * K, texp(g_last));
    }
}

template <bool COMPACT, bool DIRECT = false, bool LEAN = false>
__global__ void __launch_bounds__(128) xv_gdn_rowdec3_kernel(
        const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
        const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ pool, const int* __restrict__ idx,
        const int* __restrict__ st, const int* __restrict__ nb, bf16* __restrict__ o, const float scale,
        const int64_t s_pool, const float* __restrict__ cache, const int* __restrict__ slot, const int64_t s_cs,
        const int64_t s_ch, float* __restrict__ vnc, const int* __restrict__ vn_valid, const int64_t s_vs,
        const int64_t s_vh, const int H, const int Hg, const int* __restrict__ win = nullptr, const int CAPR = 0) {
    constexpr int K = 128, V = 128, BT = 64;
    // LDS row stride (floats) of a state chunk: 32 columns padded to 36; LEAN: 16 columns, float4 slots XOR-swizzled by row
    // (8 KB, so twice as many workgroups fit on a CU; the chunk-end k tile is then staged 64 columns at a time)
    constexpr int HS = LEAN ? 16 : 36;
    __shared__ float sA[BT], sBeta[BT], sGw[BT], sG[BT], sW[K], sQ[K], sAq[BT], sSe[BT];
    __shared__ __attribute__((aligned(16))) unsigned char sbuf[V * HS * 4];   // state chunk, later the chunk-end k tile
    float* sH = reinterpret_cast<float*>(sbuf);
    bf16* sK = reinterpret_cast<bf16*>(sbuf);
    const int i_n = blockIdx.x / H, i_h = blockIdx.x % H, t = threadIdx.x;
    const int bos = i_n * BT, kh = i_h / (H / Hg);
    const int64_t wrow = DIRECT ? (int64_t)win[i_n] * CAPR : (int64_t)bos;   // DIRECT: the request's chunk buffer
    const int64_t kq_off = (wrow * Hg + kh) * K;
    const int r = nb[i_n], sblk = r / 16;
    const int64_t i_slot = slot[i_n], index = idx[i_n];
    const bool valid_state = index >= 0;
    float* h0 = pool + (valid_state ? index : 0) * s_pool + (int64_t)i_h * V * K;
    float* p_vn = vnc + i_slot * s_vs + (int64_t)i_h * s_vh;
    const float* a_rows = cache + i_slot * s_cs + (int64_t)i_h * s_ch;
    if (t < BT) {
        const float gg = g[(int64_t)(bos + t) * H + i_h];
        sG[t] = gg; sGw[t] = texp(gg); sBeta[t] = beta[(int64_t)(bos + t) * H + i_h];
    }
    auto uw = [&](int j) -> float {
        __syncthreads();
        if (t < BT) sA[t] = (t < (j / 16 + 1) * 16) ? bfr(a_rows[(int64_t)j * BT + t]) : 0.f;
        __syncthreads();
        float u = 0.f, w = 0.f;
#pragma unroll 2
        for (int c8 = 0; c8 < BT; c8 += 8) {
            bf16 vv[8], kk[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const bool live = !DIRECT || c8 + e <= r;   // DIRECT: rows past nb are zero, as in the packed window
                if constexpr (LEAN) {
                    const int rr = DIRECT ? min(c8 + e, r) : c8 + e;
                    const bf16 lv = v[((wrow + rr) * H + i_h) * V + t], lk = k[kq_off + (int64_t)rr * Hg * K + t];
                    vv[e] = live ? lv : f2bf(0.f);
                    kk[e] = live ? lk : f2bf(0.f);
                } else {
                    vv[e] = live ? v[((wrow + c8 + e) * H + i_h) * V + t] : f2bf(0.f);
                    kk[e] = live ? k[kq_off + (int64_t)(c8 + e) * Hg * K + t] : f2bf(0.f);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int c = c8 + e;
                const float a_c = sA[c], b_beta = sBeta[c];
                u = __fmaf_rn(a_c, bfr(__fmul_rn(bf2f(vv[e]), b_beta)), u);
                w = __fmaf_rn(a_c, bfr(__fmul_rn(__fmul_rn(bf2f(kk[e]), b_beta), sGw[c])), w);
            }
        }
        sW[t] = bfr(w);
        __syncthreads();
        return bfr(u);
    };
    // chains over the state row t in increasing column c, the row read from LDS: each 32-column chunk of the [V, K] state
    // is loaded cooperatively (8 threads per row, 128 contiguous bytes) so the global loads are coalesced
    auto hchain = [&](bool OUT, float& vn, float& b_o) {
        if constexpr (LEAN) {
            for (int cc = 0; cc < K / 16; ++cc) {
                __syncthreads();
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = t + 128 * e, row = i >> 2, part = i & 3;
                    const float4 hv = valid_state ? *reinterpret_cast<const float4*>(h0 + (int64_t)row * K + 16 * cc + 4 * part)
                                                  : make_float4(0.f, 0.f, 0.f, 0.f);
                    *reinterpret_cast<float4*>(sH + row * 16 + 4 * (part ^ (row & 3))) = hv;
                }
                __syncthreads();
                const float4* hr = reinterpret_cast<const float4*>(sH + t * 16);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float4 h4 = hr[e ^ (t & 3)];
                    const int c = 16 * cc + 4 * e;
                    const float h_0 = bfr(h4.x), h_1 = bfr(h4.y), h_2 = bfr(h4.z), h_3 = bfr(h4.w);
                    vn = __fmaf_rn(sW[c + 0], h_0, vn); if (OUT) b_o = __fmaf_rn(sQ[c + 0], h_0, b_o);
                    vn = __fmaf_rn(sW[c + 1], h_1, vn); if (OUT) b_o = __fmaf_rn(sQ[c + 1], h_1, b_o);
                    vn = __fmaf_rn(sW[c + 2], h_2, vn); if (OUT) b_o = __fmaf_rn(sQ[c + 2], h_2, b_o);
                    vn = __fmaf_rn(sW[c + 3], h_3, vn); if (OUT) b_o = __fmaf_rn(sQ[c + 3], h_3, b_o);
                }
            }
            return;
        }
        for (int cc = 0; cc < K / 32; ++cc) {
            __syncthreads();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = t + 128 * e, row = i >> 3, part = i & 7;
                const float4 hv = valid_state ? *reinterpret_cast<const float4*>(h0 + (int64_t)row * K + 32 * cc + 4 * part)
                                              : make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4*>(sH + row * HS + 4 * part) = hv;
            }
            __syncthreads();
            const float4* hr = reinterpret_cast<const float4*>(sH + t * HS);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float4 h4 = hr[e];
                const int c = 32 * cc + 4 * e;
                const float h_0 = bfr(h4.x), h_1 = bfr(h4.y), h_2 = bfr(h4.z), h_3 = bfr(h4.w);
                vn = __fmaf_rn(sW[c + 0], h_0, vn); if (OUT) b_o = __fmaf_rn(sQ[c + 0], h_0, b_o);
                vn = __fmaf_rn(sW[c + 1], h_1, vn); if (OUT) b_o = __fmaf_rn(sQ[c + 1], h_1, b_o);
                vn = __fmaf_rn(sW[c + 2], h_2, vn); if (OUT) b_o = __fmaf_rn(sQ[c + 2], h_2, b_o);
                vn = __fmaf_rn(sW[c + 3], h_3, vn); if (OUT) b_o = __fmaf_rn(sQ[c + 3], h_3, b_o);
            }
        }
    };
    const int j0 = min(vn_valid[i_n], r);
    for (int j = j0; j < r; ++j) {
        const float u = uw(j);
        float vn = 0.f, dummy = 0.f;
        hchain(false, vn, dummy);
        p_vn[(int64_t)j * V + t] = __fsub_rn(u, vn);
    }
    const float u = uw(r);
    sQ[t] = bf2f(DIRECT ? q[((int64_t)i_n * Hg + kh) * K + t] : q[kq_off + (int64_t)r * Hg * K + t]);
    __syncthreads();
    float vn = 0.f, b_o = 0.f;
    hchain(true, vn, b_o);
    const float vn_r = __fsub_rn(u, vn);
    p_vn[(int64_t)r * V + t] = vn_r;
    float pv[BT];   // LEAN: the cached v_new rows (index clamped; rows >= nb unused) loaded before Aq, so their latency hides behind it
    if constexpr (LEAN) {
#pragma unroll
        for (int j = 0; j < BT; ++j) pv[j] = p_vn[(int64_t)min(j, r - 1 < 0 ? 0 : r - 1) * V + t];
    }
    const float b_gs = g[(int64_t)(bos + r) * H + i_h];
    if (t < BT) {
        const bf16* kr = k + kq_off + (int64_t)t * Hg * K;
        float aq = 0.f;
#pragma unroll 2
        for (int c8 = 0; c8 < K / 8; ++c8) {
            const uint4 kk = *reinterpret_cast<const uint4*>(kr + 8 * c8);
            float kf[8];
            unpack8(kk, kf);
#pragma unroll
            for (int e = 0; e < 8; ++e) aq = __fmaf_rn(sQ[8 * c8 + e], kf[e], aq);
        }
        aq = __fmul_rn(aq, tsafe_exp(__fsub_rn(b_gs, sG[t])));
        sAq[t] = bfr(t <= r ? aq : 0.f);
    }
    __syncthreads();
    const float vn_rb = bfr(vn_r);
    float acc = 0.f;
    if constexpr (LEAN) {
        const int jl = (sblk + 1) * 16;
#pragma unroll
        for (int jj = 0; jj < BT; ++jj)
            if (jj < jl) acc = __fmaf_rn(sAq[jj], (jj == r) ? vn_rb : ((jj < r) ? bfr(pv[jj]) : 0.f), acc);
    } else {
    #pragma unroll 2
        for (int j8 = 0; j8 < (sblk + 1) * 16; j8 += 8) {
            float vj[8];
    #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if constexpr (LEAN) {
                    vj[e] = (j8 + e < r) ? bfr(pv[j8 + e]) : 0.f;
                } else {
                    vj[e] = (j8 + e < r) ? bfr(p_vn[(int64_t)(j8 + e) * V + t]) : 0.f;
                }
            }
    #pragma unroll
            for (int e = 0; e < 8; ++e) acc = __fmaf_rn(sAq[j8 + e], (j8 + e == r) ? vn_rb : vj[e], acc);
        }
    }
    if (sblk < BT / 16 - 1) acc = __fadd_rn(acc, 0.f);
    b_o = __fmul_rn(b_o, texp(b_gs));
    const float out = __fadd_rn(__fmul_rn(b_o, scale), __fmul_rn(acc, scale));
    if (COMPACT) o[((int64_t)i_n * H + i_h) * V + t] = f2bf(out);
    else o[((int64_t)(bos + r) * H + i_h) * V + t] = f2bf(out);
    if (st[i_n] == 1 && valid_state) {
        const float g_last = sG[BT - 1];
        if (t < BT) sSe[t] = tsafe_exp(__fsub_rn(g_last, sG[t]));
        if constexpr (LEAN) {
            for (int ch = 0; ch < 2; ++ch) {                    // 64 state columns at a time (k tile 64 x 64 = 8 KB)
                __syncthreads();
                for (int idx2 = t; idx2 < BT * 64 / 8; idx2 += 128) {
                    const int j = idx2 / 8, c = (idx2 % 8) * 8;
                    *reinterpret_cast<uint4*>(sK + j * 64 + c) =
                        *reinterpret_cast<const uint4*>(k + kq_off + (int64_t)j * Hg * K + 64 * ch + c);
                }
                __syncthreads();
                gdn_chunk_state_cols<64>(sK, sSe, p_vn + t, h0 + (int64_t)t * K + 64 * ch, h0 + (int64_t)t * K + 64 * ch,
                                         texp(g_last));
            }
            return;
        }
        __syncthreads();                                        // sK aliases the state chunk buffer
        for (int idx2 = t; idx2 < BT * K / 8; idx2 += 128) {
            const int j = idx2 / (K / 8), c = (idx2 % (K / 8)) * 8;
            *reinterpret_cast<uint4*>(sK + j * K + c) = *reinterpret_cast<const uint4*>(k + kq_off + (int64_t)j * Hg * K + c);
        }
        __syncthreads();
        gdn_chunk_state(sK, sSe, p_vn + t, h0 + (int64_t)t * K, h0 + (int64_t)t * K, texp(g_last));
    }
}

extern "C" int xv_gdn_rowdec_launch(const void* q, const void* k, const void* v, const void* g, const void* beta, void* pool,
                                    const void* idx, const void* st, const void* nb, void* o, float scale, long s_pool,
                                    const void* cache, const void* slot, long s_cs, long s_ch, void* vnc, const void* vn_valid,
                                    long s_vs, long s_vh, int H, int Hg, int nwin, int compact, void* stream) {
    hipStream_t sm = reinterpret_cast<hipStream_t>(stream);
#define XV_RD(C) hipLaunchKernelGGL((xv_gdn_rowdec_kernel<C>), dim3(nwin * H), dim3(128), 0, sm,                        \
        (const bf16*)q, (const bf16*)k, (const bf16*)v, (const float*)g, (const float*)beta, (float*)pool, (const int*)idx,  \
        (const int*)st, (const int*)nb, (bf16*)o, scale, (int64_t)s_pool, (const float*)cache, (const int*)slot,        \
        (int64_t)s_cs, (int64_t)s_ch, (float*)vnc, (const int*)vn_valid, (int64_t)s_vs, (int64_t)s_vh, H, Hg)
    if (compact) XV_RD(true); else XV_RD(false);
#undef XV_RD
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

extern "C" int xv_gdn_rowdec3_launch(const void* q, const void* k, const void* v, const void* g, const void* beta, void* pool,
                                     const void* idx, const void* st, const void* nb, void* o, float scale, long s_pool,
                                     const void* cache, const void* slot, long s_cs, long s_ch, void* vnc, const void* vn_valid,
                                     long s_vs, long s_vh, int H, int Hg, int nwin, int compact, void* stream) {
    hipStream_t sm = reinterpret_cast<hipStream_t>(stream);
#define XV_RD(C) hipLaunchKernelGGL((xv_gdn_rowdec3_kernel<C>), dim3(nwin * H), dim3(128), 0, sm,                       \
        (const bf16*)q, (const bf16*)k, (const bf16*)v, (const float*)g, (const float*)beta, (float*)pool, (const int*)idx,  \
        (const int*)st, (const int*)nb, (bf16*)o, scale, (int64_t)s_pool, (const float*)cache, (const int*)slot,        \
        (int64_t)s_cs, (int64_t)s_ch, (float*)vnc, (const int*)vn_valid, (int64_t)s_vs, (int64_t)s_vh, H, Hg)
    if (compact) XV_RD(true); else XV_RD(false);
#undef XV_RD
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

extern "C" int xv_gdn_rowdec4_launch(const void* q, const void* k, const void* v, const void* g, const void* beta, void* pool,
                                     const void* idx, const void* st, const void* nb, void* o, float scale, long s_pool,
                                     const void* cache, const void* slot, long s_cs, long s_ch, void* vnc, const void* vn_valid,
                                     long s_vs, long s_vh, int H, int Hg, int nwin, int compact, void* stream) {
    hipStream_t sm = reinterpret_cast<hipStream_t>(stream);
#define XV_RD(C) hipLaunchKernelGGL((xv_gdn_rowdec3_kernel<C, false, true>), dim3(nwin * H), dim3(128), 0, sm,          \
        (const bf16*)q, (const bf16*)k, (const bf16*)v, (const float*)g, (const float*)beta, (float*)pool, (const int*)idx,  \
        (const int*)st, (const int*)nb, (bf16*)o, scale, (int64_t)s_pool, (const float*)cache, (const int*)slot,        \
        (int64_t)s_cs, (int64_t)s_ch, (float*)vnc, (const int*)vn_valid, (int64_t)s_vs, (int64_t)s_vh, H, Hg)
    if (compact) XV_RD(true); else XV_RD(false);
#undef XV_RD
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

extern "C" int xv_gdn_rowdec2_launch(const void* q, const void* k, const void* v, const void* g, const void* beta, void* pool,
                                     const void* idx, const void* st, const void* nb, void* o, float scale, long s_pool,
                                     const void* cache, const void* slot, long s_cs, long s_ch, void* vnc, const void* vn_valid,
                                     long s_vs, long s_vh, int H, int Hg, int nwin, int compact, void* stream) {
    hipStream_t sm = reinterpret_cast<hipStream_t>(stream);
#define XV_RD(C) hipLaunchKernelGGL((xv_gdn_rowdec2_kernel<C>), dim3(nwin * H), dim3(128), 0, sm,                       \
        (const bf16*)q, (const bf16*)k, (const bf16*)v, (const float*)g, (const float*)beta, (float*)pool, (const int*)idx,  \
        (const int*)st, (const int*)nb, (bf16*)o, scale, (int64_t)s_pool, (const float*)cache, (const int*)slot,        \
        (int64_t)s_cs, (int64_t)s_ch, (float*)vnc, (const int*)vn_valid, (int64_t)s_vs, (int64_t)s_vh, H, Hg)
    if (compact) XV_RD(true); else XV_RD(false);
#undef XV_RD
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

// ---------------------------------------------------------------------------------------------------------------
// GDN kkt_row under XV: the CUDA xa_kkt_row_kernel (thread (w, l): rows R1 = 2w + (l >> 4), R2 = R1 + 8 of column
// c = l & 15) changed to what the Triton XV kernel computes (launched WITHOUT fp fusion, _rsum = xv_sum):
//   b_Ai = 0 - ((R > c ? kdot * safe_exp(g_R - g_c) : 0) * beta_R)          (Triton's -x is 0 - x)
//   substitution row it: b_a[c] = xv_sum over rows of the selected row (= that value, -0 -> +0), zero for c >= it;
//   new row = b_a[c] + xv_sum_j (b_a[j] * Ai[j][c])                          (fp32 products, int64 fixed-point sum)
//   + I, merges as XA fma-chain dots, X = 0 - dot(..) (unchanged).
// xv_math.xv_sum of 16 fp32 terms: scale from the exact max magnitude, truncate to int64, exact sum, one conversion back.
__device__ __forceinline__ float xv_sum16(const float* x) {
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(x[j]));
    const int mb = __float_as_int(m);
    const int em = ((mb >> 23) & 0xFF) - 127;
    const int kk = min(max(42 - em, -126), 126);
    const float sc = __int_as_float((kk + 127) << 23), isc = __int_as_float((127 - kk) << 23);
    long long t = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) t += (long long)__fmul_rn(x[j], sc);
    return m > 0.f ? __fmul_rn(__ll2float_rn(t), isc) : 0.f;
}

template <bool DIRECT = false, bool LEAN = false>
__global__ void __launch_bounds__(128) xv_kkt_row_kernel(
        const bf16* __restrict__ k, const float* __restrict__ g, const float* __restrict__ beta,
        bf16* __restrict__ A_out, float* __restrict__ cache, const int* __restrict__ lo_ptr,
        const int* __restrict__ hi_ptr, const int* __restrict__ slot_ptr, const int H, const int Hg, const int64_t s_cs,
        const int64_t s_ch, const int* __restrict__ win = nullptr, const int CAPR = 0) {
    constexpr int K = 128;
    // LEAN: k rows staged one 16-row block at a time (slot 0: block s, slot 1: block q), 8.5 KB instead of 17 KB of LDS
    __shared__ __attribute__((aligned(16))) bf16 sk[LEAN ? 32 : 64][K + 8];
    __shared__ float sAi0[16][17], sAi[16][17], sQ[3][16][17], sT[16][17], sPr[16][17], sNv[16];
    __shared__ float sg[64], sb[64];
    const int i = blockIdx.x, i_h = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int c = lane & 15, R1 = 2 * w + (lane >> 4), R2 = R1 + 8;
    const int r_lo = lo_ptr[i], r_hi = hi_ptr[i];
    const int64_t slot = slot_ptr[i];
    const int bos = i * 64, kh = i_h / (H / Hg);
    const bf16* kb = k + ((DIRECT ? (int64_t)win[i] * CAPR : (int64_t)bos) * Hg + kh) * K;
    float* cb = cache + slot * s_cs + (int64_t)i_h * s_ch;
    const int n_blk = (r_hi >= r_lo) ? r_hi / 16 - r_lo / 16 + 1 : 0;
    if (n_blk == 0) return;
    const int s_last = r_lo / 16 + n_blk - 1;
    auto ldblk = [&](int blk, int slot) {
        for (int idx = tid; idx < 16 * (K / 8); idx += 128) {
            const int rr = idx / (K / 8), cc = (idx % (K / 8)) * 8, row = blk * 16 + rr;
            *reinterpret_cast<uint4*>(&sk[slot * 16 + rr][cc]) = (!DIRECT || row <= r_hi) ? *reinterpret_cast<const uint4*>(kb + (int64_t)row * Hg * K + cc)
                                                                                          : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    if constexpr (!LEAN) {
        for (int idx = tid; idx < (s_last + 1) * 16 * (K / 8); idx += 128) {
            const int row = idx / (K / 8), cc = (idx % (K / 8)) * 8;
            *reinterpret_cast<uint4*>(&sk[row][cc]) = (!DIRECT || row <= r_hi) ? *reinterpret_cast<const uint4*>(kb + (int64_t)row * Hg * K + cc)
                                                                              : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 64) {
        sg[tid] = g[(int64_t)(bos + tid) * H + i_h];
        sb[tid] = beta[(int64_t)(bos + tid) * H + i_h];
    }
    __syncthreads();
    auto kdot = [&](int ra, int rb) {
        float acc = 0.f;
#pragma unroll 4
        for (int k8 = 0; k8 < K / 8; ++k8) {
            float fa[8], fb[8];
            unpack8(*reinterpret_cast<const uint4*>(&sk[ra][8 * k8]), fa);
            unpack8(*reinterpret_cast<const uint4*>(&sk[rb][8 * k8]), fb);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = __fmaf_rn(fa[e], fb[e], acc);
        }
        return acc;
    };
    for (int sbk = 0; sbk < n_blk; ++sbk) {
        const int s = r_lo / 16 + sbk;
        const int ii_lo = max(r_lo - s * 16, 0), ii = min(r_hi - s * 16, 15);
        if constexpr (LEAN) { ldblk(s, 0); __syncthreads(); }
        float ai[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int R = h ? R2 : R1;
            const float x = LEAN ? kdot(R, c) : kdot(s * 16 + R, s * 16 + c);
            const float xs = __fmul_rn(x, tsafe_exp(__fsub_rn(sg[s * 16 + R], sg[s * 16 + c])));
            const float xm = (R > c) ? xs : 0.f;
            ai[h] = __fsub_rn(0.f, __fmul_rn(xm, sb[s * 16 + R]));
            sAi0[R][c] = ai[h];
        }
        __syncthreads();
        for (int it = 2; it <= ii; ++it) {
            // b_a over rows j (as a column vector): row it of the initial Ai, zero for j >= it
            const float a1 = (R1 < it) ? sAi0[it][R1] : 0.f, a2 = (R2 < it) ? sAi0[it][R2] : 0.f;
            sPr[R1][c] = __fmul_rn(a1, ai[0]);
            sPr[R2][c] = __fmul_rn(a2, ai[1]);
            __syncthreads();
            if (tid < 16) {
                float col[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) col[j] = sPr[j][tid];
                const float sum = xv_sum16(col);
                float ba = (tid < it) ? sAi0[it][tid] : 0.f;
                ba = (ba == 0.f) ? 0.f : ba;   // xv_sum of the selected row: -0 -> +0
                sNv[tid] = __fadd_rn(ba, sum);
            }
            __syncthreads();
            const float nv = sNv[c];
            if (R1 == it) ai[0] = nv;
            if (R2 == it) ai[1] = nv;
            __syncthreads();
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int R = h ? R2 : R1;
            ai[h] = __fadd_rn(ai[h], (R == c) ? 1.f : 0.f);
            sAi[R][c] = ai[h];
            if (R >= ii_lo && R <= ii) {
                cb[(int64_t)(s * 16 + R) * 64 + s * 16 + c] = ai[h];
                A_out[((int64_t)(bos + s * 16 + R) * H + i_h) * 64 + s * 16 + c] = f2bf(ai[h]);
            }
        }
        if (s >= 1) {
            for (int q = 0; q < s; ++q) {
                if constexpr (LEAN) { __syncthreads(); ldblk(q, 1); __syncthreads(); }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int R = h ? R2 : R1;
                    float x = LEAN ? kdot(R, 16 + c) : kdot(s * 16 + R, q * 16 + c);
                    x = __fmul_rn(x, tsafe_exp(__fsub_rn(sg[s * 16 + R], sg[q * 16 + c])));
                    sQ[q][R][c] = __fmul_rn(x, sb[s * 16 + R]);
                }
            }
            __syncthreads();
            auto d16 = [&](const float (*L)[17], const float* Mbase, int mstride, int R, float acc) {
#pragma unroll
                for (int j = 0; j < 16; ++j) acc = __fmaf_rn(L[R][j], Mbase[j * mstride + c], acc);
                return acc;
            };
            float X[3][2];
            for (int p = 0; p < s; ++p) {
                if (p == s - 1) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int R = h ? R2 : R1;
                        sT[R][c] = d16(sAi, &sQ[p][0][0], 17, R, 0.f);
                    }
                    __syncthreads();
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int R = h ? R2 : R1;
                        X[p][h] = __fsub_rn(0.f, d16(sT, cb + (int64_t)(16 * p) * 64 + 16 * p, 64, R, 0.f));
                    }
                    __syncthreads();
                } else {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int R = h ? R2 : R1;
                        float acc = 0.f;
                        for (int q = p; q < s; ++q) acc = d16(sQ[q], cb + (int64_t)(16 * q) * 64 + 16 * p, 64, R, acc);
                        sT[R][c] = acc;
                    }
                    __syncthreads();
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int R = h ? R2 : R1;
                        X[p][h] = __fsub_rn(0.f, d16(sAi, &sT[0][0], 17, R, 0.f));
                    }
                    __syncthreads();
                }
            }
            for (int p = 0; p < s; ++p)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int R = h ? R2 : R1;
                    if (R >= ii_lo && R <= ii) {
                        cb[(int64_t)(s * 16 + R) * 64 + 16 * p + c] = X[p][h];
                        A_out[((int64_t)(bos + s * 16 + R) * H + i_h) * 64 + 16 * p + c] = f2bf(X[p][h]);
                    }
                }
        }
        __syncthreads();
    }
}

static int g_kkt_lean = 0;
extern "C" void xv_kkt_set_lean(int v) { g_kkt_lean = v; }

extern "C" int xv_kkt_rows_launch(const void* k, const void* g, const void* beta, void* A_out, void* cache, const void* lo,
                                  const void* hi, const void* slot, int H, int Hg, long s_cs, long s_ch, int nwin, void* stream) {
    if (g_kkt_lean) {
        hipLaunchKernelGGL((xv_kkt_row_kernel<false, true>), dim3(nwin, H), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
                           (const bf16*)k, (const float*)g, (const float*)beta, (bf16*)A_out, (float*)cache, (const int*)lo,
                           (const int*)hi, (const int*)slot, H, Hg, (int64_t)s_cs, (int64_t)s_ch);
        return hipGetLastError() == hipSuccess ? 0 : 3;
    }
    hipLaunchKernelGGL(xv_kkt_row_kernel<false>, dim3(nwin, H), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
                       (const bf16*)k, (const float*)g, (const float*)beta, (bf16*)A_out, (float*)cache, (const int*)lo,
                       (const int*)hi, (const int*)slot, H, Hg, (int64_t)s_cs, (int64_t)s_ch);
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

// ---------------------------------------------------------------------------------------------------------------
// Grouped split attention with XV arithmetic. Staging K and V separately bounds shared memory.
__device__ __forceinline__ float xv_rcp(float x) {
    const float ax = fabsf(x);
    float y = __int_as_float(0x7EF311C3 - __float_as_int(ax));
    float e = __fmaf_rn(-ax, y, 1.0f); y = __fmaf_rn(y, e, y);
    e = __fmaf_rn(-ax, y, 1.0f); y = __fmaf_rn(y, e, y);
    e = __fmaf_rn(-ax, y, 1.0f); y = __fmaf_rn(y, e, y);
    e = __fmaf_rn(-ax, y, 1.0f); y = __fmaf_rn(y, e, y);
    return x < 0.f ? -y : y;
}
__device__ __forceinline__ float xv_div(float a, float b) {
    const float r = xv_rcp(b);
    const float q = __fmul_rn(a, r);
    const float e = __fmaf_rn(-b, q, a);
    return __fmaf_rn(r, e, q);
}
__device__ __forceinline__ float xv_log2(float x) {
    const int bits = __float_as_int(x);
    int e = ((bits >> 23) & 0xFF) - 127;
    float m = __int_as_float((bits & 0x7FFFFF) | 0x3F800000);
    const bool big = m > 1.4142135623730951f;
    m = big ? __fmul_rn(m, 0.5f) : m;
    e = big ? e + 1 : e;
    const float t = __fsub_rn(m, 1.0f);
    const float s = xv_div(t, __fadd_rn(t, 2.0f));
    const float s2 = __fmul_rn(s, s);
    float p = __fmaf_rn(s2, 0.22195308321368667f, 0.2623081892525388f);
    p = __fmaf_rn(p, s2, 0.3205988979753252f);
    p = __fmaf_rn(p, s2, 0.4121985831111324f);
    p = __fmaf_rn(p, s2, 0.5770780163555853f);
    p = __fmaf_rn(p, s2, 0.9617966939259756f);
    p = __fmaf_rn(p, s2, 2.8853900817779268f);
    return __fmaf_rn(p, s, (float)e);
}

namespace sp {
constexpr int NT = 64, SEG = 512, BM = 16, NTHR = 256;
template <int D> constexpr int kp() { return D + 8; }
template <int D> constexpr int smem() { return NT * kp<D>() * 2 + BM * D * 2 + BM * NT * 4 + 3 * BM * 4 + 2 * NT * 8; }

template <int D, int G, int RG, bool DKV, typename IT, typename ET>
__global__ void __launch_bounds__(NTHR) xv_split_kernel(
        const bf16* __restrict__ Q, const bf16* __restrict__ Kb, const bf16* __restrict__ Vb,
        float* __restrict__ Op, float* __restrict__ LSEp, const int* __restrict__ qo, const int* __restrict__ kvp,
        const IT* __restrict__ kvi, const ET* __restrict__ ext, const float qk_scale, const int n_qt,
        const int64_t sqt, const int64_t sqh, const int64_t skt, const int64_t skh, const int64_t svt, const int64_t svh,
        const int64_t spt, const int64_t sph, const int64_t sps, const int64_t slt, const int64_t slh, const int WIN) {
    constexpr int KP = kp<D>(), RP = BM / RG;   // RG = ROW_G: rows per query position (G heads, RG - G padding rows)
    constexpr int CPT = NTHR / D;          // threads per output column in PV (1 for D 256, 2 for D 128)
    constexpr int RPT = BM / CPT;          // rows per thread in PV
    extern __shared__ __attribute__((aligned(16))) unsigned char smem_raw[];
    bf16* KV = reinterpret_cast<bf16*>(smem_raw);            // K tile (row stride KP), then V tile (row stride D)
    bf16* Qs = KV + NT * KP;
    float* S = reinterpret_cast<float*>(Qs + BM * D);
    float* Ar = S + BM * NT;
    float* Lr = Ar + BM;
    float* Mr = Lr + BM;
    long long* Loc = reinterpret_cast<long long*>(Mr + BM);  // 2 x NT (tile parity)

    const int b = blockIdx.x, pid1 = blockIdx.y, j = blockIdx.z, tid = threadIdx.x;
    const int pid_h = pid1 / n_qt, qt = pid1 % n_qt;
    const int q_start = qo[b], q_len = qo[b + 1] - q_start;
    const int kv_base = kvp[b], n_kv = kvp[b + 1] - kv_base;
    const int P = n_kv, L = DKV ? n_kv : n_kv + q_len;
    if (qt * RP >= q_len) return;
    const int max_pos = min(L - q_len + qt * RP + RP - 1, L - 1);
    const int seg_lo = j * SEG;
    if (seg_lo > max_pos) return;
    const int seg_hi = min(seg_lo + SEG, max_pos + 1);
    const int lb_min = L - q_len + qt * RP - WIN;
    if (WIN >= 0 && seg_lo + SEG - 1 < lb_min) return;
    const int t_lo = (WIN >= 0) ? seg_lo + (max(lb_min - seg_lo, 0) / NT) * NT : seg_lo;
    const int lb_load = (WIN >= 0) ? lb_min : 0;
    const int hk = pid_h;
    const int R = min(RP, q_len - qt * RP) * RG;
    const int pos0 = L - q_len + qt * RP;
    const bf16* Kh = Kb + (int64_t)hk * skh;
    const bf16* Vh = Vb + (int64_t)hk * svh;

    auto slots = [&](int start, long long* dst) {
        const int kpos = start + tid;
        long long loc = -1;
        if ((kpos < L) && (kpos >= lb_load)) {
            if (DKV) loc = (long long)kvi[kv_base + kpos];
            else loc = (kpos < P) ? (long long)kvi[kv_base + kpos] : (long long)ext[q_start + (kpos - P)];
        }
        dst[tid] = loc;
    };
    auto load_kv = [&](const long long* lc, const bf16* base, int64_t st_t, int rstride) {
        for (int idx = tid; idx < NT * (D / 8); idx += NTHR) {
            const int n = idx / (D / 8), c = (idx % (D / 8)) * 8;
            const long long loc = lc[n];
            *reinterpret_cast<uint4*>(KV + n * rstride + c) =
                loc >= 0 ? *reinterpret_cast<const uint4*>(base + loc * st_t + c) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    for (int idx = tid; idx < BM * (D / 8); idx += NTHR) {
        const int r = idx / (D / 8), c = (idx % (D / 8)) * 8;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (r < R && r % RG < G) {
            const int qi = qt * RP + r / RG, head = pid_h * G + r % RG;
            val = *reinterpret_cast<const uint4*>(Q + (int64_t)(q_start + qi) * sqt + (int64_t)head * sqh + c);
        }
        *reinterpret_cast<uint4*>(Qs + r * D + c) = val;
    }
    if (tid < NT) slots(t_lo, Loc);

    float acc[RPT];
#pragma unroll
    for (int r = 0; r < RPT; ++r) acc[r] = 0.f;
    const int warp = tid >> 5, lane = tid & 31;
    const int pcol = tid % D, prow0 = tid / D;     // PV: column, first row (rows prow0, prow0 + CPT, ...)
    float m_a = -INFINITY, m_b = -INFINITY;
    float l_reg = 0.f;
    int par = 0;

    for (int start = t_lo; start < seg_hi; start += NT, par ^= 1) {
        const bool more = start + NT < seg_hi;
        __syncthreads();                               // Loc(start) written; KV free
        load_kv(Loc + par * NT, Kh, skt, KP);
        __syncthreads();
        {  // scores
            const int n = tid & (NT - 1), rg = tid >> 6, kpos = start + n;
            const bf16* kr = KV + n * KP;
            float s[4] = {0.f, 0.f, 0.f, 0.f};
            if (rg + 12 < R) {
#pragma unroll 4
                for (int c = 0; c < D; c += 8) {
                    float kf[8], qf[8];
                    unpack8(*reinterpret_cast<const uint4*>(kr + c), kf);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        unpack8(*reinterpret_cast<const uint4*>(Qs + (rg + 4 * i) * D + c), qf);
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[i] = __fmaf_rn(qf[e], kf[e], s[i]);
                    }
                }
            } else if (rg + 4 < R) {
#pragma unroll 4
                for (int c = 0; c < D; c += 8) {
                    float kf[8], qf[8];
                    unpack8(*reinterpret_cast<const uint4*>(kr + c), kf);
#pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        if (rg + 4 * i < R) {
                            unpack8(*reinterpret_cast<const uint4*>(Qs + (rg + 4 * i) * D + c), qf);
#pragma unroll
                            for (int e = 0; e < 8; ++e) s[i] = __fmaf_rn(qf[e], kf[e], s[i]);
                        }
                    }
                }
            } else if (rg < R) {
                const bf16* qr = Qs + rg * D;
#pragma unroll 8
                for (int c = 0; c < D; c += 8) {
                    float kf[8], qf[8];
                    unpack8(*reinterpret_cast<const uint4*>(kr + c), kf);
                    unpack8(*reinterpret_cast<const uint4*>(qr + c), qf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) s[0] = __fmaf_rn(qf[e], kf[e], s[0]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = rg + 4 * i;
                if (r < R) {
                    const int pos = pos0 + r / RG;
                    const bool valid = (kpos <= pos) && ((WIN < 0) || (kpos + WIN >= pos));
                    S[r * NT + n] = valid ? __fmul_rn(s[i], qk_scale) : -INFINITY;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {  // online softmax, 32-thread group w -> rows w, w + 8
            const int r = warp + 8 * h;
            if (r < R) {
                const float x0 = S[r * NT + lane], x1 = S[r * NT + lane + 32];
                float mx = fmaxf(x0, x1);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
                const float m_i = h ? m_b : m_a;
                const float m_new = fmaxf(m_i, mx);
                const float m_use = (m_new == -INFINITY) ? 0.f : m_new;
                const float alpha = xv_exp2(__fsub_rn(m_i, m_use));
                S[r * NT + lane] = bfr(xv_exp2(__fsub_rn(x0, m_use)));
                S[r * NT + lane + 32] = bfr(xv_exp2(__fsub_rn(x1, m_use)));
                if (lane == 0) Ar[r] = alpha;
                if (h) m_b = m_new; else m_a = m_new;
            }
        }
        if (more && tid < NT) slots(start + NT, Loc + (par ^ 1) * NT);
        __syncthreads();                               // scores done: KV free for V
        load_kv(Loc + par * NT, Vh, svt, D);
        __syncthreads();
        {  // PV (thread = output column, rows prow0 + CPT i) and the row sums (thread = row), keys in order
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                const int r = prow0 + CPT * i;
                if (r < R) acc[i] = __fmul_rn(acc[i], Ar[r]);
            }
#pragma unroll 2
            for (int n = 0; n < NT; n += 4) {
                const float v0 = bf2f(KV[(n + 0) * D + pcol]), v1 = bf2f(KV[(n + 1) * D + pcol]);
                const float v2 = bf2f(KV[(n + 2) * D + pcol]), v3 = bf2f(KV[(n + 3) * D + pcol]);
#pragma unroll
                for (int i = 0; i < RPT; ++i) {
                    const int r = prow0 + CPT * i;
                    if (r < R) {
                        const float4 p = *reinterpret_cast<const float4*>(S + r * NT + n);
                        float a = acc[i];
                        a = __fmaf_rn(p.x, v0, a); a = __fmaf_rn(p.y, v1, a); a = __fmaf_rn(p.z, v2, a); a = __fmaf_rn(p.w, v3, a);
                        acc[i] = a;
                    }
                }
            }
            if (tid < R) {
                float l = __fmul_rn(l_reg, Ar[tid]);
#pragma unroll 4
                for (int n = 0; n < NT; n += 4) {
                    const float4 p = *reinterpret_cast<const float4*>(S + tid * NT + n);
                    l = __fmaf_rn(p.x, 1.0f, l); l = __fmaf_rn(p.y, 1.0f, l); l = __fmaf_rn(p.z, 1.0f, l); l = __fmaf_rn(p.w, 1.0f, l);
                }
                l_reg = l;
            }
        }
    }
    __syncthreads();
    if (tid < R) Lr[tid] = l_reg;
    if (lane == 0) {
        if (warp < R) Mr[warp] = m_a;
        if (warp + 8 < R) Mr[warp + 8] = m_b;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        const int r = prow0 + CPT * i;
        if (r < R && r % RG < G) {
            const int qi = qt * RP + r / RG, head = pid_h * G + r % RG, pos = pos0 + r / RG;
            const bool ok = (pos >= seg_lo) && ((WIN < 0) || (seg_lo + SEG - 1 >= pos - WIN));
            if (ok) {
                Op[(int64_t)(q_start + qi) * spt + (int64_t)head * sph + (int64_t)j * sps + pcol] = xv_div(acc[i], Lr[r]);
                if (pcol == 0) {
                    const float lse = __fadd_rn(Mr[r], xv_log2(Lr[r]));
                    LSEp[(int64_t)(q_start + qi) * slt + (int64_t)head * slh + j] = lse;
                }
            }
        }
    }
}

template <int D, int G, int RG, bool DKV, typename IT, typename ET>
int launch(const void* q, const void* k, const void* v, void* Op, void* LSEp, const void* qo, const void* kvp, const void* kvi,
           const void* ext, float qk_scale, int bs, int HK, int n_qt, int maxseg, const long* st, int win, hipStream_t sm) {
    auto kern = xv_split_kernel<D, G, RG, DKV, IT, ET>;
    constexpr int SM = smem<D>();
    // SM <= 64 KB: the default dynamic LDS limit on gfx942, no attribute call (none may run during graph capture)
    hipLaunchKernelGGL(kern, dim3(bs, HK * n_qt, maxseg), dim3(NTHR), SM, sm,
                       (const bf16*)q, (const bf16*)k, (const bf16*)v, (float*)Op, (float*)LSEp, (const int*)qo, (const int*)kvp,
                       (const IT*)kvi, (const ET*)ext, qk_scale, n_qt, st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8],
                       st[9], st[10], win);
    return hipGetLastError() == hipSuccess ? 0 : 3;
}
}  // namespace sp

// st = strides {q t, q h, k t, k h, v t, v h, Op t, Op h, Op seg, LSE t, LSE h}
extern "C" int xv_split_launch(const void* q, const void* k, const void* v, void* Op, void* LSEp, const void* qo, const void* kvp,
                               const void* kvi, const void* ext, float qk_scale, int bs, int HK, int G, int D, int n_qt,
                               int maxseg, const long* st, int win, int decode_kv, int kvi64, int ext64, void* stream) {
    hipStream_t sm = reinterpret_cast<hipStream_t>(stream);
#define XV_SP(DD, GG, DK, IT, ET) return sp::launch<DD, GG, (GG == 6 ? 8 : GG), DK, IT, ET>(q, k, v, Op, LSEp, qo, kvp, kvi, ext, qk_scale, bs, HK, n_qt, maxseg, st, win, sm)
#define XV_IT(DD, GG, DK) do { if (kvi64 && ext64) XV_SP(DD, GG, DK, int64_t, int64_t); else if (kvi64) XV_SP(DD, GG, DK, int64_t, int32_t); \
        else if (ext64) XV_SP(DD, GG, DK, int32_t, int64_t); else XV_SP(DD, GG, DK, int32_t, int32_t); } while (0)
#define XV_G(DD, GG) do { if (G == GG) { if (decode_kv) XV_IT(DD, GG, true); else XV_IT(DD, GG, false); } } while (0)
    if (D == 128) { XV_G(128, 1); XV_G(128, 2); XV_G(128, 4); XV_G(128, 8); XV_G(128, 16); }
    if (D == 256) { XV_G(256, 1); XV_G(256, 2); XV_G(256, 4); XV_G(256, 6); XV_G(256, 8); XV_G(256, 16); }
#undef XV_G
#undef XV_IT
#undef XV_SP
    return 1;
}

// ---------------------------------------------------------------------------------------------------------------
// GDN per-row MTP verify: the CUDA xa_gdn_rowver_kernel (D <= 8 draft rows, NR = 4 or 8 carried together, windows of two
// 64-row chunks), transcribed mechanically (types only) with this file's texp / tsafe_exp (xv_exp2): same bits as the
// Triton XV gdn_incr_rowver_kernel.
template <int NR>
__global__ void __launch_bounds__(128) xv_gdn_rowver_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta, const float* __restrict__ pool,
    const int* __restrict__ idx, const int* __restrict__ tr, const int* __restrict__ nb, bf16* __restrict__ o,
    float* __restrict__ track, const float scale, const int64_t s_pool, const int64_t s_track, const int D,
    const float* __restrict__ cache, const float* __restrict__ scratch, const int* __restrict__ slot,
    const int64_t s_cs, const int64_t s_ch, const int64_t s_ss, const int64_t s_sh, float* __restrict__ vnc,
    const int* __restrict__ vn_valid, const int64_t s_vs, const int64_t s_vh, const int H, const int Hg) {
  constexpr int K = 128, V = 128, BT = 64;
  __shared__ float sBeta[2 * BT], sGw[2 * BT], sG[2 * BT], sA[NR * BT], sW[NR * K], sQ[NR * K], sAq[NR * BT], sSe[BT];
  __shared__ __attribute__((aligned(16))) bf16 sK[BT * K];
  const int i_n = blockIdx.x / H, i_h = blockIdx.x % H, t = threadIdx.x;
  const int bos = i_n * 2 * BT, kh = i_h / (H / Hg);
  const int64_t index = idx[i_n];
  const bool valid_state = index >= 0;
  const float* h0 = pool + (valid_state ? index : 0) * s_pool + (int64_t)i_h * V * K;
  const int r0 = nb[i_n], hi1 = min(r0 + D - 1, BT - 1);
  const int64_t i_slot = slot[i_n];
  const float* cb1 = cache + i_slot * s_cs + (int64_t)i_h * s_ch;
  const float* cb2 = scratch + i_slot * s_ss + (int64_t)i_h * s_sh;
  float* p_vn = vnc + i_slot * s_vs + (int64_t)i_h * s_vh;
  {
    const float gg = g[(int64_t)(bos + t) * H + i_h];
    sG[t] = gg; sGw[t] = texp(gg); sBeta[t] = beta[(int64_t)(bos + t) * H + i_h];
  }
  // 4 rows of chunk `ch` (rows rr[i] of that chunk, mask rm[i]): u, w, then v_new (-> vn[i]) and, with OUT, q.h (-> bo[i])
  // over the state row hrow (zeros if !hv). A rows from abase (row stride BT).
  auto rows4 = [&](int ch, const int* rr, const bool* rm, const float* abase, const float* hrow, bool hv, bool OUT,
                   float* vn, float* bo) {
    const int cb = bos + ch * BT;
    const int64_t kq = ((int64_t)cb * Hg + kh) * K;
    __syncthreads();
    for (int e = t; e < NR * BT; e += 128) {
      const int i = e / BT, c = e % BT;
      sA[e] = (rm[i] && c < (rr[i] / 16 + 1) * 16) ? bfr(abase[(int64_t)rr[i] * BT + c]) : 0.f;
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) sQ[i * K + t] = (OUT && rm[i]) ? bf2f(q[kq + (int64_t)rr[i] * Hg * K + t]) : 0.f;
    __syncthreads();
    float u[NR], w[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) { u[i] = 0.f; w[i] = 0.f; }
#pragma unroll 2
    for (int c8 = 0; c8 < BT; c8 += 8) {
      bf16 vv[8], kk[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        vv[e] = v[((int64_t)(cb + c8 + e) * H + i_h) * V + t];
        kk[e] = k[kq + (int64_t)(c8 + e) * Hg * K + t];
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int c = c8 + e, cc = ch * BT + c;
        const float b_beta = sBeta[cc];
        const float vb = bfr(__fmul_rn(bf2f(vv[e]), b_beta));
        const float kb = bfr(__fmul_rn(__fmul_rn(bf2f(kk[e]), b_beta), sGw[cc]));
#pragma unroll
        for (int i = 0; i < NR; ++i) {
          u[i] = __fmaf_rn(sA[i * BT + c], vb, u[i]);
          w[i] = __fmaf_rn(sA[i * BT + c], kb, w[i]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) { u[i] = bfr(u[i]); sW[i * K + t] = bfr(w[i]); vn[i] = 0.f; bo[i] = 0.f; }
    __syncthreads();
    const float4* h4p = reinterpret_cast<const float4*>(hrow);
    // the state row in batches of 8 float4 loads issued together (memory-level parallelism; the chains keep their order)
    for (int c32 = 0; c32 < K / 32; ++c32) {
      float4 h4[8];
#pragma unroll
      for (int e8 = 0; e8 < 8; ++e8) h4[e8] = hv ? h4p[c32 * 8 + e8] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int e8 = 0; e8 < 8; ++e8) {
        const float hb[4] = {bfr(h4[e8].x), bfr(h4[e8].y), bfr(h4[e8].z), bfr(h4[e8].w)};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = 32 * c32 + 4 * e8 + e;
#pragma unroll
          for (int i = 0; i < NR; ++i) {
            vn[i] = __fmaf_rn(sW[i * K + c], hb[e], vn[i]);
            if (OUT) bo[i] = __fmaf_rn(sQ[i * K + c], hb[e], bo[i]);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) vn[i] = __fsub_rn(u[i], vn[i]);
  };
  // outputs of the rows (after rows4 with OUT): Aq, then acc over v_new rows j <= hi (from vsrc_global or vreg)
  auto out4 = [&](int ch, const int* rr, const bool* rm, float* bo, int hi, const float* vglob, const float* vreg) {
    const int cb = bos + ch * BT;
    const int64_t kq = ((int64_t)cb * Hg + kh) * K;
    __syncthreads();
    if (t < BT) {
      const bf16* kr = k + kq + (int64_t)t * Hg * K;
      float aq[NR];
#pragma unroll
      for (int i = 0; i < NR; ++i) aq[i] = 0.f;
      for (int c64 = 0; c64 < K / 64; ++c64) {
        uint4 kr8[8];
#pragma unroll
        for (int e8 = 0; e8 < 8; ++e8) kr8[e8] = *reinterpret_cast<const uint4*>(kr + 64 * c64 + 8 * e8);
#pragma unroll
        for (int e8 = 0; e8 < 8; ++e8) {
          float kf[8];
          unpack8(kr8[e8], kf);
          const int c8 = 8 * c64 + e8;
#pragma unroll
          for (int e = 0; e < 8; ++e)
#pragma unroll
            for (int i = 0; i < NR; ++i) aq[i] = __fmaf_rn(sQ[i * K + 8 * c8 + e], kf[e], aq[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < NR; ++i) {
        const float gs = rm[i] ? sG[ch * BT + rr[i]] : 0.f;
        const float a = __fmul_rn(aq[i], tsafe_exp(__fsub_rn(gs, sG[ch * BT + t])));
        sAq[i * BT + t] = bfr(t <= rr[i] ? a : 0.f);
      }
    }
    __syncthreads();
    int jmax = 0;
#pragma unroll
    for (int i = 0; i < NR; ++i) if (rm[i]) jmax = max(jmax, (rr[i] / 16 + 1) * 16);
    float acc[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) acc[i] = 0.f;
    for (int j16 = 0; j16 < jmax; j16 += 16) {   // jmax is a multiple of 16: 16 v_new loads in flight
      float vb16[16];
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int j = j16 + e;
        vb16[e] = (j <= hi) ? (vglob ? vglob[(int64_t)j * V + t] : vreg[j]) : 0.f;
      }
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int j = j16 + e;
        const float vj = (j <= hi) ? bfr(vb16[e]) : 0.f;
#pragma unroll
        for (int i = 0; i < NR; ++i)
          if (j < (rr[i] / 16 + 1) * 16) acc[i] = __fmaf_rn(sAq[i * BT + j], vj, acc[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      if (!rm[i]) continue;
      const float gs = sG[ch * BT + rr[i]];
      float a = acc[i];
      if (rr[i] / 16 < BT / 16 - 1) a = __fadd_rn(a, 0.f);
      const float b = __fmul_rn(bo[i], texp(gs));
      const float outv = __fadd_rn(__fmul_rn(b, scale), __fmul_rn(a, scale));
      o[((int64_t)(cb + rr[i]) * H + i_h) * V + t] = f2bf(outv);
    }
  };
  const float* hrow0 = h0 + (int64_t)t * K;
  float vn[NR], bo[NR];
  // ---- chunk 1: missing rows, then the draft rows
  const int j0 = min(vn_valid[i_n], r0);
  for (int j = j0; j < r0; ++j) {
    int rr[NR]; bool rm[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) { rr[i] = j; rm[i] = i == 0; }
    rows4(0, rr, rm, cb1, hrow0, valid_state, false, vn, bo);
    p_vn[(int64_t)j * V + t] = vn[0];
  }
  {
    int rr[NR]; bool rm[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) { rr[i] = r0 + i; rm[i] = (i < D) && (r0 + i <= hi1); }
    rows4(0, rr, rm, cb1, hrow0, valid_state, true, vn, bo);
#pragma unroll
    for (int i = 0; i < NR; ++i) if (rm[i]) p_vn[(int64_t)rr[i] * V + t] = vn[i];
    out4(0, rr, rm, bo, hi1, p_vn, nullptr);
  }
  // ---- drafts reach the chunk end: state after chunk 1 -> track, then chunk 2 from it
  if (tr[i_n] == 1) {
    __syncthreads();
    const float g_last = sG[BT - 1];
    if (t < BT) sSe[t] = tsafe_exp(__fsub_rn(g_last, sG[t]));
    const int64_t kq1 = ((int64_t)bos * Hg + kh) * K;
    for (int e = t; e < BT * K / 8; e += 128) {
      const int j = e / (K / 8), c = (e % (K / 8)) * 8;
      *reinterpret_cast<uint4*>(sK + j * K + c) = *reinterpret_cast<const uint4*>(k + kq1 + (int64_t)j * Hg * K + c);
    }
    __syncthreads();
    float* tb = track + (int64_t)i_n * s_track + (int64_t)i_h * V * K + (int64_t)t * K;
    gdn_chunk_state(sK, sSe, p_vn + t, valid_state ? hrow0 : nullptr, tb, texp(g_last));
    const int hi2 = r0 + D - 1 - BT;
    int rr[NR]; bool rm[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) { rr[i] = i; rm[i] = i <= hi2; }
    rows4(1, rr, rm, cb2, tb, true, true, vn, bo);
    float vreg[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) vreg[i] = vn[i];
    out4(1, rr, rm, bo, hi2, nullptr, vreg);
  }
}


extern "C" int xv_gdn_rowver_launch(const void* q, const void* k, const void* v, const void* g, const void* beta, const void* pool,
                                    const void* idx, const void* tr, const void* nb, void* o, void* track, float scale, long s_pool,
                                    long s_track, int D, const void* cache, const void* scratch, const void* slot, long s_cs, long s_ch,
                                    long s_ss, long s_sh, void* vnc, const void* vn_valid, long s_vs, long s_vh, int H, int Hg,
                                    int nwin, void* stream) {
    if (D < 1 || D > 8) return 1;
    hipStream_t sm = reinterpret_cast<hipStream_t>(stream);
#define XV_RV(NR_) hipLaunchKernelGGL((xv_gdn_rowver_kernel<NR_>), dim3(nwin * H), dim3(128), 0, sm,                          \
        (const bf16*)q, (const bf16*)k, (const bf16*)v, (const float*)g, (const float*)beta, (const float*)pool, (const int*)idx, \
        (const int*)tr, (const int*)nb, (bf16*)o, (float*)track, scale, (int64_t)s_pool, (int64_t)s_track, D, (const float*)cache, \
        (const float*)scratch, (const int*)slot, (int64_t)s_cs, (int64_t)s_ch, (int64_t)s_ss, (int64_t)s_sh, (float*)vnc,        \
        (const int*)vn_valid, (int64_t)s_vs, (int64_t)s_vh, H, Hg)
    if (D <= 4) XV_RV(4); else XV_RV(8);
#undef XV_RV
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

#ifndef XV_CUDA   // rmsnorm: AMD only (64-lane shuffles); NVIDIA keeps the Triton xv_rmsnorm
// ---------------------------------------------------------------------------------------------------------------
// xv_kernels._xv_rmsnorm_kernel: s = f32(x) [+ f32(r)], r_out = bf16(s); var = xv_sum(s * s) * inv_n;
// y = (s * xv_rsqrt(var + eps)) * w (w = f32(weight) or 1 + f32(weight)), bf16. One workgroup per row, every element held
// by the thread that reads it (in-place outputs need no copy); max and int64 sums are order-free, so the reduction tree
// (64-lane wavefronts here) does not matter.
__device__ __forceinline__ float xv_rsqrt(float x) {
    const int bits = __float_as_int(x);
    float y = __int_as_float(0x5F3759DF - (bits >> 1));
    const float h = __fmul_rn(0.5f, x);
    float t = __fmul_rn(y, y);
    y = __fmul_rn(y, __fmaf_rn(-h, t, 1.5f));
    t = __fmul_rn(y, y);
    y = __fmul_rn(y, __fmaf_rn(-h, t, 1.5f));
    t = __fmul_rn(y, y);
    y = __fmul_rn(y, __fmaf_rn(-h, t, 1.5f));
    return y;
}

template <int TPB, int EPT, bool HAS_RES, bool GEMMA>
__global__ void __launch_bounds__(TPB) xv_rmsnorm_kernel(const bf16* __restrict__ x, const bf16* __restrict__ r, const bf16* __restrict__ w,
                                                         bf16* __restrict__ out, bf16* __restrict__ rout, int N, float eps, float inv_n,
                                                         int64_t sx, int64_t sr, int64_t so, int64_t sro) {
    constexpr int NW = TPB / 64;
    __shared__ float smax[NW];
    __shared__ long long ssum[NW];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 63, wv = tid >> 6;
    float s[EPT], p[EPT];
    float m = 0.f;
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int i = tid + e * TPB;
        float v = 0.f;
        if (i < N) {
            v = bf2f(x[row * sx + i]);
            if (HAS_RES) v = __fadd_rn(v, bf2f(r[row * sr + i]));
        }
        s[e] = v;
        p[e] = __fmul_rn(v, v);
        m = fmaxf(m, fabsf(p[e]));
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    if (lane == 0) smax[wv] = m;
    __syncthreads();
    m = smax[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) m = fmaxf(m, smax[i]);
    const int mb = __float_as_int(m);
    const int em = ((mb >> 23) & 0xFF) - 127;
    const int kk = min(max(42 - em, -126), 126);
    const float sc = __int_as_float((kk + 127) << 23), isc = __int_as_float((127 - kk) << 23);
    long long t = 0;
#pragma unroll
    for (int e = 0; e < EPT; ++e) t += (long long)__fmul_rn(p[e], sc);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) t += __shfl_xor(t, o, 64);
    if (lane == 0) ssum[wv] = t;
    __syncthreads();
    long long tt = 0;
#pragma unroll
    for (int i = 0; i < NW; ++i) tt += ssum[i];
    const float sum = m > 0.f ? __fmul_rn(__ll2float_rn(tt), isc) : 0.f;
    const float rs = xv_rsqrt(__fadd_rn(__fmul_rn(sum, inv_n), eps));
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int i = tid + e * TPB;
        if (i < N) {
            if (HAS_RES) rout[row * sro + i] = f2bf(s[e]);
            float wf = bf2f(w[i]);
            if (GEMMA) wf = __fadd_rn(1.0f, wf);
            out[row * so + i] = f2bf(__fmul_rn(__fmul_rn(s[e], rs), wf));
        }
    }
}

extern "C" int xv_rmsnorm_launch(const void* x, const void* r, const void* w, void* out, void* rout, int M, int N, float eps, float inv_n,
                                 long sx, long sr, long so, long sro, int has_res, int gemma, void* stream) {
    hipStream_t sm = reinterpret_cast<hipStream_t>(stream);
#define XR(TPB, EPT, HR, GM) hipLaunchKernelGGL((xv_rmsnorm_kernel<TPB, EPT, HR, GM>), dim3(M), dim3(TPB), 0, sm, (const bf16*)x, \
        (const bf16*)r, (const bf16*)w, (bf16*)out, (bf16*)rout, N, eps, inv_n, (int64_t)sx, (int64_t)sr, (int64_t)so, (int64_t)sro)
#define XR2(TPB, EPT) do { if (has_res) { if (gemma) XR(TPB, EPT, true, true); else XR(TPB, EPT, true, false); }                   \
        else { if (gemma) XR(TPB, EPT, false, true); else XR(TPB, EPT, false, false); } } while (0)
    if (N <= 128) XR2(64, 2); else if (N <= 256) XR2(64, 4); else if (N <= 1024) XR2(256, 4); else if (N <= 2048) XR2(256, 8);
    else if (N <= 4096) XR2(256, 16); else if (N <= 8192) XR2(256, 32); else return 1;
#undef XR2
#undef XR
    return hipGetLastError() == hipSuccess ? 0 : 3;
}
#endif  // XV_CUDA

// DIRECT decode entry points (the CUDA xa_gdn_rowdec_d / xa_kkt_rows_d): k [R, CAP, Hg, K] / v [R, CAP, H, V] chunk buffers
// read at row win[i] * CAP, rows past nb zero; q the normalized new rows [n, Hg, K]; g / beta packed windows [1, n*64, H].
extern "C" int xv_gdn_rowdec_d_launch(const void* q, const void* k, const void* v, const void* g, const void* beta, void* pool,
                                      const void* idx, const void* st, const void* nb, void* o, float scale, long s_pool,
                                      const void* cache, const void* slot, long s_cs, long s_ch, void* vnc, const void* vn_valid,
                                      long s_vs, long s_vh, int H, int Hg, int n, const void* win, int CAP, void* stream) {
    hipLaunchKernelGGL((xv_gdn_rowdec3_kernel<true, true>), dim3(n * H), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
        (const bf16*)q, (const bf16*)k, (const bf16*)v, (const float*)g, (const float*)beta, (float*)pool, (const int*)idx,
        (const int*)st, (const int*)nb, (bf16*)o, scale, (int64_t)s_pool, (const float*)cache, (const int*)slot,
        (int64_t)s_cs, (int64_t)s_ch, (float*)vnc, (const int*)vn_valid, (int64_t)s_vs, (int64_t)s_vh, H, Hg, (const int*)win, CAP);
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

extern "C" int xv_gdn_rowdec4_d_launch(const void* q, const void* k, const void* v, const void* g, const void* beta, void* pool,
                                       const void* idx, const void* st, const void* nb, void* o, float scale, long s_pool,
                                       const void* cache, const void* slot, long s_cs, long s_ch, void* vnc, const void* vn_valid,
                                       long s_vs, long s_vh, int H, int Hg, int n, const void* win, int CAP, void* stream) {
    hipLaunchKernelGGL((xv_gdn_rowdec3_kernel<true, true, true>), dim3(n * H), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
        (const bf16*)q, (const bf16*)k, (const bf16*)v, (const float*)g, (const float*)beta, (float*)pool, (const int*)idx,
        (const int*)st, (const int*)nb, (bf16*)o, scale, (int64_t)s_pool, (const float*)cache, (const int*)slot,
        (int64_t)s_cs, (int64_t)s_ch, (float*)vnc, (const int*)vn_valid, (int64_t)s_vs, (int64_t)s_vh, H, Hg, (const int*)win, CAP);
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

extern "C" int xv_kkt_rows_d_launch(const void* k, const void* g, const void* beta, void* A_out, void* cache, const void* lo,
                                    const void* hi, const void* slot, int H, int Hg, long s_cs, long s_ch, int n, const void* win, int CAP,
                                    void* stream) {
    if (g_kkt_lean) {
        hipLaunchKernelGGL((xv_kkt_row_kernel<true, true>), dim3(n, H), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
                           (const bf16*)k, (const float*)g, (const float*)beta, (bf16*)A_out, (float*)cache, (const int*)lo,
                           (const int*)hi, (const int*)slot, H, Hg, (int64_t)s_cs, (int64_t)s_ch, (const int*)win, CAP);
        return hipGetLastError() == hipSuccess ? 0 : 3;
    }
    hipLaunchKernelGGL(xv_kkt_row_kernel<true>, dim3(n, H), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
                       (const bf16*)k, (const float*)g, (const float*)beta, (bf16*)A_out, (float*)cache, (const int*)lo,
                       (const int*)hi, (const int*)slot, H, Hg, (int64_t)s_cs, (int64_t)s_ch, (const int*)win, CAP);
    return hipGetLastError() == hipSuccess ? 0 : 3;
}

#ifdef XV_CUDA
// ---------------------------------------------------------------------------------------------------------------
// NVIDIA XV prefill for head dimension 128. Each block shares K and V tiles across 64 rows.
namespace xvpf128 {
__device__ __forceinline__ void bf8(const uint4 u, float* f) {  // 8 bf16 -> fp32 (exact)
  f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xffff0000u);
  f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xffff0000u);
  f[4] = __uint_as_float(u.z << 16); f[5] = __uint_as_float(u.z & 0xffff0000u);
  f[6] = __uint_as_float(u.w << 16); f[7] = __uint_as_float(u.w & 0xffff0000u);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

constexpr int D = 128, NT = 64, SEG = 512, ROWS = 64, NTHR = 256, KP = D + 8, SP = NT + 1;
constexpr int SMEM = ROWS * KP * 2 + NT * KP * 2 + ROWS * SP * 4 + ROWS * 4 * 8 + NT * 8;

template <int G, typename IT, typename ET>
__global__ void __launch_bounds__(NTHR, 1) xv_prefill_kernel(
    const bf16* __restrict__ Q, const bf16* __restrict__ Kb, const bf16* __restrict__ Vb,
    bf16* __restrict__ O, const int* __restrict__ qo, const int* __restrict__ kvp, const IT* __restrict__ kvi,
    const ET* __restrict__ ext, const float qk_scale, const int64_t sqt, const int64_t sqh, const int64_t skt,
    const int64_t skh, const int64_t svt, const int64_t svh, const int64_t sot, const int64_t soh) {
  constexpr int RP = ROWS / G;  // query positions per block
  extern __shared__ __align__(16) unsigned char smem[];
  bf16* Qs = reinterpret_cast<bf16*>(smem);   // ROWS x KP
  bf16* KVs = Qs + ROWS * KP;                 // NT x KP: the K tile, then the V tile
  float* S = reinterpret_cast<float*>(KVs + NT * KP);  // ROWS x SP: scores, then p
  float* Mr = S + ROWS * SP;    // running max (segment)
  float* Lr = Mr + ROWS;        // running row sum (segment)
  float* Ar = Lr + ROWS;        // alpha of the current tile
  float* Em = Ar + ROWS;        // e_max
  float* Es = Em + ROWS;        // e_sum
  float* Old = Es + ROWS;
  float* Wt = Old + ROWS;
  int* Has = reinterpret_cast<int*>(Wt + ROWS);
  long long* Loc = reinterpret_cast<long long*>(Has + ROWS);

  const int b = blockIdx.x, hk = blockIdx.y, pt = blockIdx.z, tid = threadIdx.x;
  const int q_start = qo[b], q_len = qo[b + 1] - q_start;
  const int kv_base = kvp[b], P = kvp[b + 1] - kv_base, L = P + q_len;
  if (pt * RP >= q_len) return;
  const int max_pos = min(L - q_len + pt * RP + RP - 1, L - 1);
  const int ty = tid >> 4, tx = tid & 15;
  const bf16* Kh = Kb + (int64_t)hk * skh;
  const bf16* Vh = Vb + (int64_t)hk * svh;

  for (int idx = tid; idx < ROWS * (D / 8); idx += NTHR) {
    const int r = idx / (D / 8), c = (idx % (D / 8)) * 8;
    const int qi = pt * RP + r / G, head = hk * G + r % G;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (qi < q_len) val = *reinterpret_cast<const uint4*>(Q + (int64_t)(q_start + qi) * sqt + (int64_t)head * sqh + c);
    *reinterpret_cast<uint4*>(Qs + r * KP + c) = val;
  }
  int rpos[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) rpos[i] = L - q_len + pt * RP + (ty + 16 * i) / G;
  if (tid < ROWS) { Em[tid] = -INFINITY; Es[tid] = 0.f; }
  float oacc[4][8], acc[4][8];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) oacc[i][e] = 0.f;

  auto load_tile = [&](const bf16* base, int64_t st) {
#pragma unroll
    for (int it = 0; it < NT * (D / 8) / NTHR; ++it) {
      const int idx = tid + it * NTHR, n = idx >> 4, c = (idx & 15) * 8;
      const long long loc = Loc[n];
      cp16(KVs + n * KP + c, loc >= 0 ? (const void*)(base + loc * st + c) : (const void*)base, loc >= 0);
    }
    cp_commit();
  };

  const int nseg = max_pos / SEG + 1;
  for (int j = 0; j < nseg; ++j) {
    const int seg_lo = j * SEG, seg_hi = min(seg_lo + SEG, max_pos + 1);
    __syncthreads();
    if (tid < ROWS) { Mr[tid] = -INFINITY; Lr[tid] = 0.f; }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[i][e] = 0.f;
    for (int start = seg_lo; start < seg_hi; start += NT) {
      __syncthreads();  // readers of the previous tile (KVs, S) are done
      if (tid < NT) {
        const int kpos = start + tid;
        long long loc = -1;
        if (kpos < L) loc = (kpos < P) ? (long long)kvi[kv_base + kpos] : (long long)ext[q_start + (kpos - P)];
        Loc[tid] = loc;
      }
      __syncthreads();
      load_tile(Kh, skt);
      cp_wait0();
      __syncthreads();
      {  // scores
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) s[i][jj] = 0.f;
#pragma unroll 2
        for (int d0 = 0; d0 < D; d0 += 8) {
          float qf[4][8];
#pragma unroll
          for (int i = 0; i < 4; ++i) bf8(*reinterpret_cast<const uint4*>(Qs + (ty + 16 * i) * KP + d0), qf[i]);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            float kf[8];
            bf8(*reinterpret_cast<const uint4*>(KVs + (tx + 16 * jj) * KP + d0), kf);
#pragma unroll
            for (int e = 0; e < 8; ++e)
#pragma unroll
              for (int i = 0; i < 4; ++i) s[i][jj] = __fmaf_rn(qf[i][e], kf[e], s[i][jj]);
          }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const int key = start + tx + 16 * jj;
            const float v = __fmul_rn(s[i][jj], qk_scale);
            S[(ty + 16 * i) * SP + tx + 16 * jj] = (key <= rpos[i]) ? v : -INFINITY;
          }
      }
      __syncthreads();
      load_tile(Vh, svt);  // the K tile is no longer read
      {  // per row: max, alpha, p (warp w -> rows 8w .. 8w + 7)
        const int w = tid >> 5, lane = tid & 31;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          const int r = w * 8 + rr;
          const float x0 = S[r * SP + lane], x1 = S[r * SP + lane + 32];
          float mx = fmaxf(x0, x1);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          const float m_i = Mr[r];
          const float m_new = fmaxf(m_i, mx);
          const float m_use = (m_new == -INFINITY) ? 0.f : m_new;
          const float alpha = xv_exp2(__fsub_rn(m_i, m_use));
          S[r * SP + lane] = bfr(xv_exp2(__fsub_rn(x0, m_use)));
          S[r * SP + lane + 32] = bfr(xv_exp2(__fsub_rn(x1, m_use)));
          __syncwarp();
          if (lane == 0) { Ar[r] = alpha; Mr[r] = m_new; }
        }
      }
      __syncthreads();
      if (tid < ROWS) {  // row sum: one chain per row, keys in order
        float l = __fmul_rn(Lr[tid], Ar[tid]);
#pragma unroll 8
        for (int n = 0; n < NT; ++n) l = __fmaf_rn(S[tid * SP + n], 1.0f, l);
        Lr[tid] = l;
      }
      cp_wait0();
      __syncthreads();
      {  // p @ v
        float a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = Ar[ty + 16 * i];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[i][e] = __fmul_rn(acc[i][e], a[i]);
#pragma unroll 2
        for (int n = 0; n < NT; ++n) {
          float vf[8];
          bf8(*reinterpret_cast<const uint4*>(KVs + n * KP + tx * 8), vf);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float p = S[(ty + 16 * i) * SP + n];
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][e] = __fmaf_rn(p, vf[e], acc[i][e]);
          }
        }
      }
    }
    __syncthreads();
    if (tid < ROWS) {  // segment partial (o = acc / l, lse) merged as _merge
      const float l = Lr[tid];
      const float lse = __fadd_rn(Mr[tid], xv_log2(l));
      const float e_max = Em[tid];
      const float n_max = fmaxf(e_max, lse);
      const float old = xv_exp2(__fsub_rn(e_max, n_max)), wt = xv_exp2(__fsub_rn(lse, n_max));
      const int pos = L - q_len + pt * RP + tid / G;
      const bool has = pos >= seg_lo;
      Old[tid] = old; Wt[tid] = wt; Has[tid] = has;
      if (has) { Es[tid] = __fadd_rn(__fmul_rn(Es[tid], old), wt); Em[tid] = n_max; }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = ty + 16 * i;
      if (Has[r]) {
        const float l = Lr[r], old = Old[r], wt = Wt[r];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float o = xv_div(acc[i][e], l);
          oacc[i][e] = __fadd_rn(__fmul_rn(oacc[i][e], old), __fmul_rn(wt, o));
        }
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = ty + 16 * i;
    const int qi = pt * RP + r / G, head = hk * G + r % G;
    if (qi < q_len) {
      const float es = Es[r];
      bf16* op = O + (int64_t)(q_start + qi) * sot + (int64_t)head * soh;
#pragma unroll
      for (int e = 0; e < 8; ++e) op[tx * 8 + e] = __float2bfloat16_rn(xv_div(oacc[i][e], es));
    }
  }
}

template <int G, typename IT, typename ET>
int launch_p(const void* q, const void* k, const void* v, void* o, const void* qo, const void* kvp, const void* kvi,
             const void* ext, float qk_scale, int bs, int HK, int max_q_len, const long* st, cudaStream_t stream) {
  auto kern = xv_prefill_kernel<G, IT, ET>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return 4;
    attr = true;
  }
  constexpr int RP = ROWS / G;
  dim3 grid((unsigned)bs, (unsigned)HK, (unsigned)((max_q_len + RP - 1) / RP));
  kern<<<grid, NTHR, SMEM, stream>>>((const bf16*)q, (const bf16*)k, (const bf16*)v, (bf16*)o, (const int*)qo,
                                     (const int*)kvp, (const IT*)kvi, (const ET*)ext, qk_scale, st[0], st[1], st[2],
                                     st[3], st[4], st[5], st[6], st[7]);
  return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
template <int G>
int launch_g(const void* q, const void* k, const void* v, void* o, const void* qo, const void* kvp, const void* kvi,
             const void* ext, float s, int bs, int HK, int mq, const long* st, int i64, int e64, cudaStream_t stream) {
  if (i64 && e64) return launch_p<G, int64_t, int64_t>(q, k, v, o, qo, kvp, kvi, ext, s, bs, HK, mq, st, stream);
  if (i64) return launch_p<G, int64_t, int32_t>(q, k, v, o, qo, kvp, kvi, ext, s, bs, HK, mq, st, stream);
  if (e64) return launch_p<G, int32_t, int64_t>(q, k, v, o, qo, kvp, kvi, ext, s, bs, HK, mq, st, stream);
  return launch_p<G, int32_t, int32_t>(q, k, v, o, qo, kvp, kvi, ext, s, bs, HK, mq, st, stream);
}
}  // namespace xvpf128

// st: q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), o.stride(0), o.stride(1).
// Returns 0, 2 (unsupported G), 3 (launch error) or 4 (shared-memory attribute).
extern "C" int xv_prefill128_launch(const void* q, const void* k, const void* v, void* o, const void* qo, const void* kvp,
                                    const void* kvi, const void* ext, float qk_scale, int bs, int HK, int G, int max_q_len,
                                    const long* st, int kvi64, int ext64, void* stream) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  switch (G) {
    case 1: return xvpf128::launch_g<1>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    case 2: return xvpf128::launch_g<2>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    case 4: return xvpf128::launch_g<4>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    case 8: return xvpf128::launch_g<8>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    case 16: return xvpf128::launch_g<16>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    default: return 2;
  }
}
#endif  // XV_CUDA

#ifdef XV_CUDA
// NVIDIA XV prefill for head dimension 256.
namespace xvpf256 {
using xvpf128::cp16; using xvpf128::cp_commit; using xvpf128::cp_wait0;
__device__ __forceinline__ void bf8(const uint4 u, float* f) {  // 8 bf16 -> fp32 (exact)
  f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xffff0000u);
  f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xffff0000u);
  f[4] = __uint_as_float(u.z << 16); f[5] = __uint_as_float(u.z & 0xffff0000u);
  f[6] = __uint_as_float(u.w << 16); f[7] = __uint_as_float(u.w & 0xffff0000u);
}
constexpr int D = 256, NT = 64, SEG = 512, ROWS = 64, NTHR = 256, KP = D + 8, SP = NT + 1;
constexpr int SMEM = ROWS * KP * 2 + NT * KP * 2 + ROWS * SP * 4 + ROWS * 4 * 8 + NT * 8;

template <int G, typename IT, typename ET>
__global__ void __launch_bounds__(NTHR, 1) xv_prefill_kernel(
    const bf16* __restrict__ Q, const bf16* __restrict__ Kb, const bf16* __restrict__ Vb,
    bf16* __restrict__ O, const int* __restrict__ qo, const int* __restrict__ kvp, const IT* __restrict__ kvi,
    const ET* __restrict__ ext, const float qk_scale, const int64_t sqt, const int64_t sqh, const int64_t skt,
    const int64_t skh, const int64_t svt, const int64_t svh, const int64_t sot, const int64_t soh) {
  constexpr int RP = ROWS / G;  // query positions per block
  extern __shared__ __align__(16) unsigned char smem[];
  bf16* Qs = reinterpret_cast<bf16*>(smem);   // ROWS x KP
  bf16* KVs = Qs + ROWS * KP;                           // NT x KP: the K tile, then the V tile
  float* S = reinterpret_cast<float*>(KVs + NT * KP);            // ROWS x SP: scores, then p
  float* Mr = S + ROWS * SP;    // running max (segment)
  float* Lr = Mr + ROWS;        // running row sum (segment)
  float* Ar = Lr + ROWS;        // alpha of the current tile
  float* Em = Ar + ROWS;        // e_max
  float* Es = Em + ROWS;        // e_sum
  float* Old = Es + ROWS;
  float* Wt = Old + ROWS;
  int* Has = reinterpret_cast<int*>(Wt + ROWS);
  long long* Loc = reinterpret_cast<long long*>(Has + ROWS);

  const int b = blockIdx.x, hk = blockIdx.y, pt = blockIdx.z, tid = threadIdx.x;
  const int q_start = qo[b], q_len = qo[b + 1] - q_start;
  const int kv_base = kvp[b], P = kvp[b + 1] - kv_base, L = P + q_len;
  if (pt * RP >= q_len) return;
  const int max_pos = min(L - q_len + pt * RP + RP - 1, L - 1);
  const int ty = tid >> 4, tx = tid & 15;
  const bf16* Kh = Kb + (int64_t)hk * skh;
  const bf16* Vh = Vb + (int64_t)hk * svh;

  for (int idx = tid; idx < ROWS * (D / 8); idx += NTHR) {
    const int r = idx / (D / 8), c = (idx % (D / 8)) * 8;
    const int qi = pt * RP + r / G, head = hk * G + r % G;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (qi < q_len) val = *reinterpret_cast<const uint4*>(Q + (int64_t)(q_start + qi) * sqt + (int64_t)head * sqh + c);
    *reinterpret_cast<uint4*>(Qs + r * KP + c) = val;
  }
  int rpos[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) rpos[i] = L - q_len + pt * RP + (ty + 16 * i) / G;
  if (tid < ROWS) { Em[tid] = -INFINITY; Es[tid] = 0.f; }
  float oacc[4][16], acc[4][16];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 16; ++e) oacc[i][e] = 0.f;

  auto load_tile = [&](const bf16* base, int64_t st) {
#pragma unroll
    for (int it = 0; it < NT * (D / 8) / NTHR; ++it) {
      const int idx = tid + it * NTHR, n = idx >> 5, c = (idx & 31) * 8;
      const long long loc = Loc[n];
      cp16(KVs + n * KP + c, loc >= 0 ? (const void*)(base + loc * st + c) : (const void*)base, loc >= 0);
    }
    cp_commit();
  };

  const int nseg = max_pos / SEG + 1;
  for (int j = 0; j < nseg; ++j) {
    const int seg_lo = j * SEG, seg_hi = min(seg_lo + SEG, max_pos + 1);
    __syncthreads();
    if (tid < ROWS) { Mr[tid] = -INFINITY; Lr[tid] = 0.f; }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 16; ++e) acc[i][e] = 0.f;
    for (int start = seg_lo; start < seg_hi; start += NT) {
      __syncthreads();  // readers of the previous tile (KVs, S) are done
      if (tid < NT) {
        const int kpos = start + tid;
        long long loc = -1;
        if (kpos < L) loc = (kpos < P) ? (long long)kvi[kv_base + kpos] : (long long)ext[q_start + (kpos - P)];
        Loc[tid] = loc;
      }
      __syncthreads();
      load_tile(Kh, skt);
      cp_wait0();
      __syncthreads();
      {  // scores
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) s[i][jj] = 0.f;
#pragma unroll 2
        for (int d0 = 0; d0 < D; d0 += 8) {
          float qf[4][8];
#pragma unroll
          for (int i = 0; i < 4; ++i) bf8(*reinterpret_cast<const uint4*>(Qs + (ty + 16 * i) * KP + d0), qf[i]);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            float kf[8];
            bf8(*reinterpret_cast<const uint4*>(KVs + (tx + 16 * jj) * KP + d0), kf);
#pragma unroll
            for (int e = 0; e < 8; ++e)
#pragma unroll
              for (int i = 0; i < 4; ++i) s[i][jj] = __fmaf_rn(qf[i][e], kf[e], s[i][jj]);
          }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const int key = start + tx + 16 * jj;
            const float v = __fmul_rn(s[i][jj], qk_scale);
            S[(ty + 16 * i) * SP + tx + 16 * jj] = (key <= rpos[i]) ? v : -INFINITY;
          }
      }
      __syncthreads();
      load_tile(Vh, svt);  // the K tile is no longer read
      {  // per row: max, alpha, p (warp w -> rows 8w .. 8w + 7)
        const int w = tid >> 5, lane = tid & 31;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          const int r = w * 8 + rr;
          const float x0 = S[r * SP + lane], x1 = S[r * SP + lane + 32];
          float mx = fmaxf(x0, x1);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          const float m_i = Mr[r];
          const float m_new = fmaxf(m_i, mx);
          const float m_use = (m_new == -INFINITY) ? 0.f : m_new;
          const float alpha = xv_exp2(__fsub_rn(m_i, m_use));
          S[r * SP + lane] = bfr(xv_exp2(__fsub_rn(x0, m_use)));
          S[r * SP + lane + 32] = bfr(xv_exp2(__fsub_rn(x1, m_use)));
          __syncwarp();
          if (lane == 0) { Ar[r] = alpha; Mr[r] = m_new; }
        }
      }
      __syncthreads();
      if (tid < ROWS) {  // row sum: one chain per row, keys in order
        float l = __fmul_rn(Lr[tid], Ar[tid]);
#pragma unroll 8
        for (int n = 0; n < NT; ++n) l = __fmaf_rn(S[tid * SP + n], 1.0f, l);
        Lr[tid] = l;
      }
      cp_wait0();
      __syncthreads();
      {  // p @ v
        float a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = Ar[ty + 16 * i];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int e = 0; e < 16; ++e) acc[i][e] = __fmul_rn(acc[i][e], a[i]);
#pragma unroll 2
        for (int n = 0; n < NT; ++n) {
          float vf[16];
          bf8(*reinterpret_cast<const uint4*>(KVs + n * KP + tx * 8), vf);
          bf8(*reinterpret_cast<const uint4*>(KVs + n * KP + 128 + tx * 8), vf + 8);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float p = S[(ty + 16 * i) * SP + n];
#pragma unroll
            for (int e = 0; e < 16; ++e) acc[i][e] = __fmaf_rn(p, vf[e], acc[i][e]);
          }
        }
      }
    }
    __syncthreads();
    if (tid < ROWS) {  // segment partial (o = acc / l, lse) merged as _merge
      const float l = Lr[tid];
      const float lse = __fadd_rn(Mr[tid], xv_log2(l));
      const float e_max = Em[tid];
      const float n_max = fmaxf(e_max, lse);
      const float old = xv_exp2(__fsub_rn(e_max, n_max)), wt = xv_exp2(__fsub_rn(lse, n_max));
      const int pos = L - q_len + pt * RP + tid / G;
      const bool has = pos >= seg_lo;
      Old[tid] = old; Wt[tid] = wt; Has[tid] = has;
      if (has) { Es[tid] = __fadd_rn(__fmul_rn(Es[tid], old), wt); Em[tid] = n_max; }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = ty + 16 * i;
      if (Has[r]) {
        const float l = Lr[r], old = Old[r], wt = Wt[r];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          const float o = xv_div(acc[i][e], l);
          oacc[i][e] = __fadd_rn(__fmul_rn(oacc[i][e], old), __fmul_rn(wt, o));
        }
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = ty + 16 * i;
    const int qi = pt * RP + r / G, head = hk * G + r % G;
    if (qi < q_len) {
      const float es = Es[r];
      bf16* op = O + (int64_t)(q_start + qi) * sot + (int64_t)head * soh;
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) op[128 * c + tx * 8 + e] = __float2bfloat16_rn(xv_div(oacc[i][8 * c + e], es));
    }
  }
}

template <int G, typename IT, typename ET>
int launch_p(const void* q, const void* k, const void* v, void* o, const void* qo, const void* kvp, const void* kvi,
             const void* ext, float qk_scale, int bs, int HK, int max_q_len, const long* st, cudaStream_t stream) {
  auto kern = xv_prefill_kernel<G, IT, ET>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return 4;
    attr = true;
  }
  constexpr int RP = ROWS / G;
  dim3 grid((unsigned)bs, (unsigned)HK, (unsigned)((max_q_len + RP - 1) / RP));
  kern<<<grid, NTHR, SMEM, stream>>>((const bf16*)q, (const bf16*)k, (const bf16*)v, (bf16*)o, (const int*)qo,
                                     (const int*)kvp, (const IT*)kvi, (const ET*)ext, qk_scale, st[0], st[1], st[2],
                                     st[3], st[4], st[5], st[6], st[7]);
  return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
template <int G>
int launch_g(const void* q, const void* k, const void* v, void* o, const void* qo, const void* kvp, const void* kvi,
             const void* ext, float s, int bs, int HK, int mq, const long* st, int i64, int e64, cudaStream_t stream) {
  if (i64 && e64) return launch_p<G, int64_t, int64_t>(q, k, v, o, qo, kvp, kvi, ext, s, bs, HK, mq, st, stream);
  if (i64) return launch_p<G, int64_t, int32_t>(q, k, v, o, qo, kvp, kvi, ext, s, bs, HK, mq, st, stream);
  if (e64) return launch_p<G, int32_t, int64_t>(q, k, v, o, qo, kvp, kvi, ext, s, bs, HK, mq, st, stream);
  return launch_p<G, int32_t, int32_t>(q, k, v, o, qo, kvp, kvi, ext, s, bs, HK, mq, st, stream);
}
}  // namespace xvpf256

extern "C" int xv_prefill256_launch(const void* q, const void* k, const void* v, void* o, const void* qo, const void* kvp,
                                    const void* kvi, const void* ext, float qk_scale, int bs, int HK, int G, int max_q_len,
                                    const long* st, int kvi64, int ext64, void* stream) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  switch (G) {
    case 1: return xvpf256::launch_g<1>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    case 2: return xvpf256::launch_g<2>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    case 4: return xvpf256::launch_g<4>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    case 8: return xvpf256::launch_g<8>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    case 16: return xvpf256::launch_g<16>(q, k, v, o, qo, kvp, kvi, ext, qk_scale, bs, HK, max_q_len, st, kvi64, ext64, s);
    default: return 2;
  }
}
#endif  // XV_CUDA
