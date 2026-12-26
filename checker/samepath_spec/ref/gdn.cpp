// gdn.cpp: CPU reference of the XV tier for Gated DeltaNet linear attention (Qwen3.5 / 3.6 MoE).
//
// The operator is a recurrence over tokens, S <- S * decay + k (v - k S)^T, but the engine never runs it token by token. It cuts
// the sequence at absolute multiples of 64 and works on one chunk of 64 rows at a time: the state S changes only at a chunk end,
// and a row inside a chunk adds what the earlier rows of the same chunk contribute. The cut points depend on the position only,
// so prefill, decode and verification meet the same chunks and give the same bits.
//
// Every formula below is one row of the engine's decode path. Faster kernels in the engine group the rows differently but keep
// each chain of fused multiply-adds, its order and its roundings. One exception is known: see inverse_row.
//
// Every operator returns the number of results that the plan does not define. Compile with -ffp-contract=off (see xv_math.h).
#include "xv_math.h"

static const int CHUNK = 64;   // rows per chunk
static const int BLOCK = 16;   // rows per block of the triangular solve inside a chunk
static const int D = 128;      // size of a key head and of a value head

// exp of a decay exponent. The exponents are never positive in exact arithmetic; a positive rounding residue gives 0, not > 1.
XV_FN float safe_exp(float x) { return xv_exp(x <= 0.f ? x : -INF); }

// Prefix sums of n fp32 values: one power-of-two scale from the largest magnitude, exact integer prefix sums, each converted once.
static void xv_cumsum(const float* x, long n, float* y) {
    const FixedPoint f(x, n);
    int64_t total = 0;
    for (long i = 0; i < n; i++) {
        if (f.defined) total += (int64_t)(x[i] * f.scale);
        y[i] = f.defined ? (float)total * f.back : UNDEFINED;
    }
}

// Row r of the inverse (I + A)^-1 of one head and one chunk, where A[i][j] = beta_i exp(g_i - g_j) (k_i . k_j) for j < i.
// `inv` holds the finished rows 0 .. r-1 in fp32. dot[i][j] = k_i . k_j as one chain over the 128 key columns.
//
// neg is used as it is, not passed through xv_sum: that would cut a value below 2^-103 to a multiple of 2^-126.
static void inverse_row(int r, const float (*dot)[CHUNK], const float* g, const float* beta, float (*inv)[CHUNK]) {
    const int s = r / BLOCK, it = r % BLOCK, base = s * BLOCK;
    auto a = [&](int i, int j) { return (dot[i][j] * safe_exp(g[i] - g[j])) * beta[i]; };
    float* row = inv[r];
    std::fill(row, row + CHUNK, 0.f);

    // Forward substitution inside the diagonal block: row = -a + (-a) * (rows above), the products added as an exact sum.
    float neg[BLOCK] = {0};
    for (int j = 0; j < it; j++) neg[j] = 0.f - a(r, base + j);
    for (int c = 0; c < it; c++) {
        float p[BLOCK] = {0};
        for (int j = c + 1; j < it; j++) p[j] = neg[j] * inv[base + j][base + c];
        row[base + c] = neg[c] + xv_sum(p, BLOCK);
    }
    row[r] = 1.f;

    // Blocks to the left of the diagonal block: -(D^-1 A) (inverse so far). The order of the two products differs between the
    // nearest block and the others; both orders are part of the definition.
    float a_left[3][BLOCK][BLOCK];                                   // rows base .. r against block q < s
    for (int q = 0; q < s; q++)
        for (int j = 0; j <= it; j++)
            for (int c = 0; c < BLOCK; c++) a_left[q][j][c] = a(base + j, q * BLOCK + c);
    for (int p = 0; p < s; p++) {
        float out[BLOCK];
        if (p == s - 1) {
            float t[BLOCK];
            for (int c = 0; c < BLOCK; c++) {
                t[c] = 0;
                for (int j = 0; j <= it; j++) t[c] = fma32(row[base + j], a_left[p][j][c], t[c]);
            }
            for (int c = 0; c < BLOCK; c++) {
                out[c] = 0;
                for (int j = 0; j < BLOCK; j++) out[c] = fma32(t[j], inv[p * BLOCK + j][p * BLOCK + c], out[c]);
            }
        } else {
            float t[BLOCK][BLOCK];
            for (int j = 0; j <= it; j++)
                for (int c = 0; c < BLOCK; c++) {
                    float acc = 0;                                   // one chain through all blocks q = p .. s-1
                    for (int q = p; q < s; q++)
                        for (int i = 0; i < BLOCK; i++) acc = fma32(a_left[q][j][i], inv[q * BLOCK + i][p * BLOCK + c], acc);
                    t[j][c] = acc;
                }
            for (int c = 0; c < BLOCK; c++) {
                out[c] = 0;
                for (int j = 0; j <= it; j++) out[c] = fma32(row[base + j], t[j][c], out[c]);
            }
        }
        for (int c = 0; c < BLOCK; c++) row[p * BLOCK + c] = 0.f - out[c];
    }
}

extern "C" {

// Causal convolution over the last 4 tokens of each channel, then SiLU.
// x [T, C] bf16, w [C, 4] bf16, before [3, C] bf16 = the three tokens before x (null: zeros). Each product is rounded to bf16.
long gdn_conv(const u16* x, const u16* w, const u16* before, long T, long C, u16* out) {
#pragma omp parallel for
    for (long t = 0; t < T; t++)
        for (long c = 0; c < C; c++) {
            float acc = 0.f;
            for (long j = 0; j < 4; j++) {
                long s = t - 3 + j;
                float v = s >= 0 ? to_f32(x[s * C + c]) : before ? to_f32(before[(s + 3) * C + c]) : 0.f;
                acc = acc + round_bf16(v * to_f32(w[c * 4 + j]));
            }
            out[t * C + c] = to_bf16(xv_silu(acc));
        }
    return count_undefined(out, T * C);
}

// Rows of 128 values divided by their length: bf16(x / sqrt(sum x^2 + 1e-6)).
long gdn_l2norm(const u16* x, long M, float eps, u16* out) {
#pragma omp parallel for
    for (long m = 0; m < M; m++) {
        float f[D], sq[D];
        for (int i = 0; i < D; i++) { f[i] = to_f32(x[m * D + i]); sq[i] = f[i] * f[i]; }
        float len = xv_sqrt(xv_sum(sq, D) + eps);
        for (int i = 0; i < D; i++) out[m * D + i] = to_bf16(xv_div(f[i], len));
    }
    return count_undefined(out, M * D);
}

// Decay exponent g = -exp(A_log) softplus(a + dt_bias) in fp32, and write strength beta = bf16(sigmoid(b)).
// a, b [T, H] bf16; a_log, dt_bias [H] bf16; g, beta [T, H] fp32.
long gdn_gate(const u16* a, const u16* b, const u16* a_log, const u16* dt_bias, long T, long H, float* g, float* beta) {
#pragma omp parallel for
    for (long t = 0; t < T; t++)
        for (long h = 0; h < H; h++) {
            g[t * H + h] = -xv_exp(to_f32(a_log[h])) * xv_softplus(to_f32(a[t * H + h]) + to_f32(dt_bias[h]));
            beta[t * H + h] = round_bf16(xv_sigmoid(to_f32(b[t * H + h])));
        }
    return count_undefined(g, T * H) + count_undefined(beta, T * H);
}

// The recurrence. q, k [T, HK, 128] bf16 normalised; v [T, HV, 128] bf16; g, beta [T, HV] fp32; out [T, HV, 128] bf16.
// Value head h uses key head h / (HV / HK). Row 0 is a chunk start. state [HV, 128 (key), 128 (value)] fp32: S at the start on
// entry, S after the last complete chunk on return (null: start from zero, result dropped).
// call_end [T] (null: t + 1): one past the last row that the engine processed together with row t. The scale of the prefix sum
// comes from the rows of the chunk seen so far, so it can in principle depend on this split; null is plain decode.
long gdn_recurrence(const u16* q, const u16* k, const u16* v, const float* g, const float* beta, const int64_t* call_end, long T, long HK,
                    long HV, float* state, u16* out) {
    const float scale = (float)std::pow((double)D, -0.5);
#pragma omp parallel for schedule(dynamic, 1)
    for (long h = 0; h < HV; h++) {
        const long kh = h / (HV / HK);
        std::vector<float> S(D * D, 0.f), S16(D * D);                // S[key][value]
        if (state) std::copy(state + h * D * D, state + (h + 1) * D * D, S.begin());
        static thread_local float inv[CHUNK][CHUNK], dot[CHUNK][CHUNK], kt[D][CHUNK], vf[CHUNK][D], vnew[CHUNK][D];
        for (long c0 = 0; c0 < T; c0 += CHUNK) {
            const int n = (int)std::min((long)CHUNK, T - c0);
            float b[CHUNK], gr[CHUNK] = {0}, qf[D];
            for (int i = 0; i < D * D; i++) S16[i] = round_bf16(S[i]);
            for (int j = 0; j < n; j++) {
                b[j] = beta[(c0 + j) * HV + h];
                for (int d = 0; d < D; d++) {
                    kt[d][j] = to_f32(k[((c0 + j) * HK + kh) * D + d]);
                    vf[j][d] = to_f32(v[((c0 + j) * HV + h) * D + d]);
                }
            }
            float G[CHUNK];                                          // decay exponent from the chunk start up to each row
            for (int r = 0; r < n; r++) {
                int seen = call_end ? (int)std::min((long)n, (long)call_end[c0 + r] - c0) : r + 1;
                for (int j = 0; j < seen; j++) gr[j] = g[(c0 + j) * HV + h];
                xv_cumsum(gr, seen, G);

                for (int j = 0; j <= r; j++) dot[r][j] = 0;
                for (int d = 0; d < D; d++)
                    for (int j = 0; j <= r; j++) dot[r][j] = fma32(kt[d][r], kt[d][j], dot[r][j]);
                inverse_row(r, dot, G, b, inv);

                // u, w: values and decayed keys of the chunk, solved for row r
                float u[D] = {0}, w[D] = {0};
                for (int j = 0; j <= r; j++) {
                    float a = round_bf16(inv[r][j]), e = xv_exp(G[j]);
                    for (int d = 0; d < D; d++) u[d] = fma32(a, round_bf16(vf[j][d] * b[j]), u[d]);
                    for (int d = 0; d < D; d++) w[d] = fma32(a, round_bf16((kt[d][j] * b[j]) * e), w[d]);
                }
                // what row r writes: vnew = u - w S, and what it reads from the state: o = q S
                float ws[D] = {0}, o[D] = {0}, aq[CHUNK] = {0};
                for (int d = 0; d < D; d++) {
                    float wd = round_bf16(w[d]);
                    qf[d] = to_f32(q[((c0 + r) * HK + kh) * D + d]);
                    for (int x = 0; x < D; x++) { ws[x] = fma32(wd, S16[d * D + x], ws[x]); o[x] = fma32(qf[d], S16[d * D + x], o[x]); }
                    for (int j = 0; j <= r; j++) aq[j] = fma32(qf[d], kt[d][j], aq[j]);
                }
                for (int x = 0; x < D; x++) vnew[r][x] = round_bf16(u[x]) - ws[x];
                // what row r reads from the rows of its own chunk
                float acc[D] = {0};
                for (int j = 0; j <= r; j++) {
                    float a = round_bf16(aq[j] * safe_exp(G[r] - G[j]));
                    for (int x = 0; x < D; x++) acc[x] = fma32(a, round_bf16(vnew[j][x]), acc[x]);
                }
                float e = xv_exp(G[r]);
                for (int x = 0; x < D; x++) {
                    if (r < CHUNK - 1) acc[x] = acc[x] + 0.f;        // the engine's chain goes on over empty rows: -0 becomes +0
                    out[((c0 + r) * HV + h) * D + x] = to_bf16((o[x] * e) * scale + acc[x] * scale);
                }
            }
            if (n < CHUNK) break;
            // chunk end: S <- S exp(G_63) + sum_j k_j (vnew_j exp(G_63 - G_j))^T
            std::vector<float> add(D * D, 0.f);
            for (int j = 0; j < CHUNK; j++) {
                float e = safe_exp(G[CHUNK - 1] - G[j]), vc[D];
                for (int x = 0; x < D; x++) vc[x] = round_bf16(vnew[j][x] * e);
                for (int d = 0; d < D; d++)
                    for (int x = 0; x < D; x++) add[d * D + x] = fma32(kt[d][j], vc[x], add[d * D + x]);
            }
            float e = xv_exp(G[CHUNK - 1]);
            for (int i = 0; i < D * D; i++) S[i] = (0.f + S[i]) * e + add[i];
        }
        if (state) std::copy(S.begin(), S.end(), state + h * D * D);
    }
    return count_undefined(out, T * HV * D) + (state ? count_undefined(state, HV * D * D) : 0);
}

// Output norm and gate, per value head: y = (x / rms(x)) w, then bf16(y (z sigmoid(z))). x, z [M, 128] bf16, w [128] bf16.
long gdn_out(const u16* x, const u16* z, const u16* w, long M, float eps, u16* out) {
#pragma omp parallel for
    for (long m = 0; m < M; m++) {
        float f[D], sq[D];
        for (int i = 0; i < D; i++) { f[i] = to_f32(x[m * D + i]); sq[i] = f[i] * f[i]; }
        float r = xv_rsqrt(xv_sum(sq, D) * (1.f / D) + eps);
        for (int i = 0; i < D; i++) out[m * D + i] = to_bf16(((f[i] * r) * to_f32(w[i])) * xv_silu(to_f32(z[m * D + i])));
    }
    return count_undefined(out, M * D);
}

// The functions that only this operator uses, on their own. x [M, N]: one prefix sum per row.
long gdn_cumsum(const float* x, long M, long N, float* y) {
    for (long m = 0; m < M; m++) xv_cumsum(x + m * N, N, y + m * N);
    return count_undefined(y, M * N);
}
long gdn_safe_exp(const float* x, long n, float* y) {
    for (long i = 0; i < n; i++) y[i] = safe_exp(x[i]);
    return count_undefined(y, n);
}
}
