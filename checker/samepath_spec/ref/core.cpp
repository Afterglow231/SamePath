// core.cpp: one plain CPU function per XV operator. bf16 arrays are uint16_t, row-major and contiguous.
//
// Loops over independent rows run in parallel; no floating-point sum is ever split between threads, so the thread count cannot
// change a bit. Wherever a sum is vectorized it is a sum of integers held exactly in a double, float or int64.
// Every exported function returns the number of results that the plan does not define (0: all defined); ops.py raises then.
#include "xv_math.h"
#ifdef _OPENMP
#include <omp.h>
#endif

// ------------------------------------------------------------------------------------------------ integer GEMM (linear layers)
static const int BLOCK = 128;                 // values of K that share one exponent

// 128 values as integers q = trunc(v 2^(21 - e)), e the exponent of the largest magnitude, so |q| < 2^22. lo is the lowest
// balanced base-256 digit of q (the signed low byte): the plan leaves out the product of the two lowest digits.
struct Digits {
    double q[BLOCK];
    float lo[BLOCK];
    int e;
};

// Returns 1 if the block has no defined result: a value is not finite, or the scale 2^(21 - e) is not an fp32 number.
static int to_digits(const u16* v, long n, bool flush_tiny, Digits& d) {
    float f[BLOCK] = {0}, m = 0;
    int bad = 0;
    for (long i = 0; i < n; i++) f[i] = to_f32(v[i]);
    for (int i = 0; i < BLOCK; i++) { m = std::max(m, fabsf(f[i])); bad |= !(fabsf(f[i]) < INF); }
    // a weight block below 2^-64 counts as zero: its scale would leave the fp32 exponent range later
    if (flush_tiny && m < pow2(-64)) { m = 0; std::fill(f, f + BLOCK, 0.f); }
    d.e = m > 0 ? exponent(m) : 0;
    if (bad || d.e < -106) { memset(&d, 0, sizeof d); return 1; }
    float scale = pow2(21 - d.e);
    for (int i = 0; i < BLOCK; i++) {
        int32_t q = (int32_t)(f[i] * scale);
        d.q[i] = q;
        d.lo[i] = (float)(int8_t)q;
    }
    return 0;
}

// The exact integer sum of one block, rounded once to fp32 and scaled by a power of two. Both sums are exact: 128 products
// below 2^44 fit a double, 128 products of low digits (each at most 2^14) fit a float.
XV_FN float block_term(const Digits& a, const Digits& b, int& bad) {
    double s = 0;
    float s_lo = 0;
#pragma omp simd reduction(+ : s)
    for (int k = 0; k < BLOCK; k++) s += a.q[k] * b.q[k];
#pragma omp simd reduction(+ : s_lo)
    for (int k = 0; k < BLOCK; k++) s_lo += a.lo[k] * b.lo[k];
    float r = (float)(s - (double)s_lo);
    int e = a.e + b.e - 42;
    if (e < -126 || e > 127) { bad++; return 0.f; }                          // 2^e is not an fp32 number: no result defined
    return r * pow2(e);
}

extern "C" {

// y = x W^T for x [M, K] and w [N, K]. K is cut into `cells` equal cells; each cell is zero-padded to whole blocks of 128. In a cell
// the block terms are added in fp32 in increasing K. out16 [M, N]: every cell rounded to bf16, the cells added as a tree in fp32, the
// sum rounded to bf16. cell_out [M, cells, N]: the fp32 cells before any rounding. Either output may be null.
// flush: treat weight blocks below 2^-64 as zero.
long linear(const u16* x, const u16* w, long M, long K, long N, long cells, long flush, u16* out16, float* cell_out) {
    const long KC = K / cells, NB = (KC + BLOCK - 1) / BLOCK, P = 16;        // P: weight rows handled together (speed only)
    long bad = 0;
    std::vector<Digits> xd(cells * NB * M);                                  // [block, row]
    auto width = [&](long b) { return std::min((long)BLOCK, KC - b * BLOCK); };
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : bad)
    for (long t = 0; t < cells * NB; t++)
        for (long m = 0; m < M; m++) {
            long c = t / NB, b = t % NB;
            bad += to_digits(x + m * K + c * KC + b * BLOCK, width(b), false, xd[t * M + m]);
        }
#pragma omp parallel reduction(+ : bad)
    {
        std::vector<Digits> wd(P);
        std::vector<float> acc(M * cells * P);
#pragma omp for schedule(static)
        for (long n0 = 0; n0 < N; n0 += P) {
            long p = std::min(P, N - n0);
            std::fill(acc.begin(), acc.end(), 0.f);
            for (long t = 0; t < cells * NB; t++) {                          // increasing K
                long c = t / NB, b = t % NB;
                for (long j = 0; j < p; j++) bad += to_digits(w + (n0 + j) * K + c * KC + b * BLOCK, width(b), flush, wd[j]);
                for (long m = 0; m < M; m++)
                    for (long j = 0; j < p; j++) {
                        int over = 0;
                        float& a = acc[(m * cells + c) * P + j];
                        a = a + block_term(xd[t * M + m], wd[j], over);
                        bad += over;
                    }
            }
            for (long m = 0; m < M; m++)
                for (long j = 0; j < p; j++) {
                    float r[4];
                    for (long c = 0; c < cells; c++) {
                        float a = acc[(m * cells + c) * P + j];
                        if (cell_out) cell_out[(m * cells + c) * N + n0 + j] = a;
                        r[c] = round_bf16(a);
                    }
                    if (out16) out16[m * N + n0 + j] = to_bf16(tree_sum(r, (int)cells));
                }
        }
    }
    // block terms can overflow to infinities of both signs, whose sum is a NaN
    return bad + (cell_out ? count_undefined(cell_out, M * cells * N) : 0) + (out16 ? count_undefined(out16, M * N) : 0);
}

// Blocks of a weight [N, K] whose largest magnitude is above 0 and below 2^-64 (linear treats them as zero)
long count_tiny_blocks(const u16* w, long N, long K) {
    long n = 0;
#pragma omp parallel for reduction(+ : n)
    for (long i = 0; i < N; i++)
        for (long k0 = 0; k0 < K; k0 += BLOCK) {
            float m = 0;
            for (long k = k0; k < std::min(K, k0 + BLOCK); k++) m = std::max(m, fabsf(to_f32(w[i * K + k])));
            n += m > 0 && m < pow2(-64);
        }
    return n;
}

// The reduction over GPUs. parts [R, n], R = 1, 2 or 4: what each GPU holds, fp32 (its own cells already added in tree order,
// not rounded) -> tree sum in fp32, rounded once to bf16.
long all_reduce_tree(const float* parts, long R, long n, u16* out) {
#pragma omp parallel for
    for (long i = 0; i < n; i++) {
        float c[4];
        for (long r = 0; r < R; r++) c[r] = parts[r * n + i];
        out[i] = to_bf16(tree_sum(c, (int)R));
    }
    return count_undefined(out, n);
}

// ------------------------------------------------------------------------------------------------ norms, rotary, activations
// y = (x * rsqrt(sum(x^2) * (1 / N) + eps)) * w, in fp32 and not rounded. w may be null (no scale).
long rmsnorm(const float* x, const float* w, long M, long N, float eps, float* y) {
    const float inv_n = (float)(1.0 / (double)N);
#pragma omp parallel for
    for (long m = 0; m < M; m++) {
        const float* s = x + m * N;
        std::vector<float> sq(N);
        for (long i = 0; i < N; i++) sq[i] = s[i] * s[i];
        float g = xv_rsqrt(xv_sum(sq.data(), N) * inv_n + eps);
        for (long i = 0; i < N; i++) y[m * N + i] = (s[i] * g) * (w ? w[i] : 1.f);
    }
    return count_undefined(y, M * N);
}

// Rotary embedding of heads x [M, H, D]: the pair (x[i], x[i + D/2]) is turned by the angle of row pos[m] of the table
// cs [P, D] (cos | sin), with one fma per output.
long rope(const u16* x, const int* pos, const float* cs, long M, long H, long D, u16* out) {
    const long h = D / 2;
#pragma omp parallel for collapse(2)
    for (long m = 0; m < M; m++)
        for (long j = 0; j < H; j++) {
            const u16* a = x + (m * H + j) * D;
            u16* o = out + (m * H + j) * D;
            const float *c = cs + pos[m] * D, *s = c + h;
            for (long i = 0; i < h; i++) {
                float x1 = to_f32(a[i]), x2 = to_f32(a[i + h]);
                o[i] = to_bf16(fma32(x1, c[i], -(x2 * s[i])));
                o[i + h] = to_bf16(fma32(x2, c[i], x1 * s[i]));
            }
        }
    return count_undefined(out, M * H * D);
}

// y[i] = f(x[i]), fp32. The names are listed in ops.py (UNARY) in the same order.
long unary(const float* x, long n, long f, float* y) {
    static float (*const fn[])(float) = {
        [](float v) { return xv_exp2(v); }, [](float v) { return xv_exp(v); }, [](float v) { return xv_log2(v); },
        [](float v) { return xv_log(v); }, [](float v) { return xv_rcp(v); }, [](float v) { return xv_rsqrt(v); },
        [](float v) { return xv_sqrt(v); }, [](float v) { return xv_sigmoid(v); }, [](float v) { return xv_silu(v); },
        [](float v) { return ref_tanh(v); }, [](float v) { return ref_erf(v); }, [](float v) { return ref_gelu_tanh(v); },
        [](float v) { return ref_gelu_erf(v); }, [](float v) { return xv_softplus(v); }};
#pragma omp parallel for
    for (long i = 0; i < n; i++) y[i] = fn[f](x[i]);
    return count_undefined(y, n);
}
long div_(const float* a, const float* b, long n, float* y) {
#pragma omp parallel for
    for (long i = 0; i < n; i++) y[i] = xv_div(a[i], b[i]);
    return count_undefined(y, n);
}
// one xv_sum per row of x [M, N]
long row_sum(const float* x, long M, long N, float* y) {
#pragma omp parallel for
    for (long m = 0; m < M; m++) y[m] = xv_sum(x + m * N, N);
    return count_undefined(y, M);
}
long round_to_bf16(const float* x, long n, u16* y) {
#pragma omp parallel for
    for (long i = 0; i < n; i++) y[i] = to_bf16(x[i]);
    return count_undefined(y, n);
}

// ------------------------------------------------------------------------------------------------ attention
static const long SEGMENT = 512;              // keys per segment, counted from absolute position 0

// One query row against keys first..last (both included). k is [D, L] (columns are keys), v is [L, D]. Returns the undefined results.
static long attend_row(const float* q, const float* k, const float* v, long L, long D, long first, long last, float scale, long tile,
                       u16* out) {
    std::vector<float> acc(D), sum(D, 0.f);
    float s[64], sum_w = 0, sum_max = -INF;
    for (long seg = first / SEGMENT * SEGMENT; seg <= last; seg += SEGMENT) {
        // Online softmax over the tiles of one segment, in base 2: m is the running maximum score, l the running sum of
        // p = 2^(s - m), acc the running sum of p v.
        float m = -INF, l = 0;
        std::fill(acc.begin(), acc.end(), 0.f);
        for (long t = seg; t < seg + SEGMENT; t += tile) {
            // Keys the row must not see have p = 0 in the engine. Adding them changes no bit, except that it can turn a -0 in acc
            // into +0; xv_div below gives +0 for both. So they are skipped here.
            const long a = std::max(t, first), n = std::min(t + tile, last + 1) - a;
            if (n <= 0) continue;
            for (long i = 0; i < n; i++) s[i] = 0;
            for (long d = 0; d < D; d++)                                     // one fma chain over d per key
                for (long i = 0; i < n; i++) s[i] = fma32(q[d], k[d * L + a + i], s[i]);
            float m_new = m;
            for (long i = 0; i < n; i++) {
                s[i] = s[i] * scale;
                if (!(fabsf(s[i]) < INF)) return D;                          // the difference of two infinite scores is a NaN
                m_new = std::max(m_new, s[i]);
            }
            const float decay = xv_exp2(m - m_new);
            l = l * decay;
            for (long d = 0; d < D; d++) acc[d] = acc[d] * decay;
            for (long i = 0; i < n; i++) {                                   // one chain over the keys
                const float p = round_bf16(xv_exp2(s[i] - m_new)), *vi = v + (a + i) * D;
                l = l + p;
                for (long d = 0; d < D; d++) acc[d] = fma32(p, vi[d], acc[d]);
            }
            m = m_new;
        }
        // Merge the segment into the row, left to right, weighted by its log2 of the sum of exponentials
        const float lse = m + xv_log2(l), top = std::max(sum_max, lse);
        const float old = xv_exp2(sum_max - top), w = xv_exp2(lse - top);
        for (long d = 0; d < D; d++) sum[d] = sum[d] * old + w * xv_div(acc[d], l);
        sum_w = sum_w * old + w;
        sum_max = top;
    }
    for (long d = 0; d < D; d++) out[d] = to_bf16(xv_div(sum[d], sum_w));
    return count_undefined(out, D);
}

// q [Q, HQ, D] at positions pos over keys and values k, v [L, HK, D] at positions 0..L-1; HQ / HK query heads share a key
// head. window < 0: every key up to the query's position is visible; otherwise only the last window + 1 of them.
long attention(const u16* q, const int* pos, const u16* k, const u16* v, long Q, long HQ, long L, long HK, long D, float scale,
               long tile, long window, u16* out) {
    std::vector<float> kf(HK * D * L), vf(HK * L * D);
#pragma omp parallel for collapse(2)
    for (long h = 0; h < HK; h++)
        for (long i = 0; i < L; i++)
            for (long d = 0; d < D; d++) {
                kf[(h * D + d) * L + i] = to_f32(k[(i * HK + h) * D + d]);
                vf[(h * L + i) * D + d] = to_f32(v[(i * HK + h) * D + d]);
            }
    long bad = 0;
#pragma omp parallel for collapse(2) schedule(dynamic, 4) reduction(+ : bad)
    for (long r = 0; r < Q; r++)
        for (long j = 0; j < HQ; j++) {
            const long h = j / (HQ / HK), last = pos[r], first = window < 0 ? 0 : std::max(0L, last - window);
            std::vector<float> qf(D);
            for (long d = 0; d < D; d++) qf[d] = to_f32(q[(r * HQ + j) * D + d]);
            bad += attend_row(qf.data(), &kf[h * D * L], &vf[h * L * D], L, D, first, last, scale, tile, out + (r * HQ + j) * D);
        }
    return bad;
}

// ------------------------------------------------------------------------------------------------ mixture of experts
// An integer with the order of the floats, and +0 above -0 (the engine sorts the bits)
XV_FN int32_t rank_key(float x) { int32_t b = (int32_t)as_bits(x); return b < 0 ? b ^ 0x7FFFFFFF : b; }

// The k experts of each row of router logits g [M, E], best first, equal keys by the lower expert id, and their fp32 weights.
// Both rules use p = exp(logit - largest logit).
//   scale != null (Gemma 4): order by logit;  w = xv_div(p, xv_sum(p over the k)) * scale[expert]
//   scale == null (Qwen):    order by p;      w = xv_div(p, p_0 + p_1 + ... in rank order)
long moe_router(const u16* g, const u16* scale, long M, long E, long k, float* w, int* ids) {
#pragma omp parallel for
    for (long m = 0; m < M; m++) {
        std::vector<float> logit(E), p(E), top(k);
        std::vector<int> order(E);
        float mx = -INF, den = 0;
        for (long i = 0; i < E; i++) { logit[i] = to_f32(g[m * E + i]); mx = std::max(mx, logit[i]); order[i] = (int)i; }
        for (long i = 0; i < E; i++) p[i] = xv_exp(logit[i] - mx);
        const std::vector<float>& key = scale ? logit : p;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rank_key(key[a]) > rank_key(key[b]); });
        for (long i = 0; i < k; i++) { top[i] = p[order[i]]; den = den + top[i]; }
        if (scale) { den = xv_sum(top.data(), k); den = den > 0 ? den : 1.f; }
        for (long i = 0; i < k; i++) {
            ids[m * k + i] = order[i];
            w[m * k + i] = xv_div(top[i], den) * (scale ? to_f32(scale[order[i]]) : 1.f);
        }
    }
    return count_undefined(w, M * k);
}

// Expert outputs y [M, k, cells, N] (fp32) weighted by w [M, k]: per cell w_0 y_0 + w_1 y_1 + ... in rank order (separate
// multiply and add), rounded to bf16 -> cells16 [M, cells, N]. out16 [M, N]: those cells added as a tree and rounded once.
long moe_combine(const float* y, const float* w, long M, long k, long cells, long N, u16* cells16, u16* out16) {
#pragma omp parallel for
    for (long m = 0; m < M; m++)
        for (long n = 0; n < N; n++) {
            float c[4];
            for (long j = 0; j < cells; j++) {
                float a = 0;
                for (long i = 0; i < k; i++) a = a + w[m * k + i] * y[((m * k + i) * cells + j) * N + n];
                c[j] = round_bf16(a);
                if (cells16) cells16[(m * cells + j) * N + n] = to_bf16(a);
            }
            if (out16) out16[m * N + n] = to_bf16(tree_sum(c, (int)cells));
        }
    return (cells16 ? count_undefined(cells16, M * cells * N) : 0) + (out16 ? count_undefined(out16, M * N) : 0);
}

// ------------------------------------------------------------------------------------------------ log-softmax
// x - (max + log(sum exp(x - max))) per row. Every exponential is in [0, 1]; the sum is over 64-bit integers in units of 2^-40.
long log_softmax(const float* x, long M, long V, float* out) {
    if (V > 1L << 22) return M * V;                                          // the sum could leave the 64-bit range
#pragma omp parallel for
    for (long m = 0; m < M; m++) {
        const float* r = x + m * V;
        float mx = -INF;
        for (long i = 0; i < V; i++) mx = std::max(mx, r[i]);
        int64_t total = 0;
        for (long i = 0; i < V; i++) total += (int64_t)(xv_exp(r[i] - mx) * 1099511627776.f);
        float lse = mx + xv_log((float)total * 9.094947017729282e-13f);
        for (long i = 0; i < V; i++) out[m * V + i] = r[i] - lse;
    }
    return count_undefined(out, M * V);
}

// ------------------------------------------------------------------------------------------------ threads
long set_threads(long n) {
#ifdef _OPENMP
    omp_set_num_threads((int)n);
#endif
    return 0;
}
}
