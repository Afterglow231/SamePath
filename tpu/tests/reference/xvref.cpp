// The operators of SamePath XV in plain C++ for a CPU with fused multiply-add. This is the definition of the
// arithmetic, one operation per line of the definition; the tests compare the TPU code with it. Compile with
// -ffp-contract=off (see xvref.py). bf16 values are passed as uint16_t bits. The integer sums of the matrix product
// are added in double, which is exact here.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
typedef uint16_t u16;
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#define INL static inline __attribute__((always_inline))
INL float bf(int32_t i) {
  float f;
  memcpy(&f, &i, 4);
  return f;
}
INL int32_t bi(float f) {
  int32_t i;
  memcpy(&i, &f, 4);
  return i;
}
// up: bf16 -> fp32, dn: fp32 -> bf16 (nearest even), rb: fp32 rounded to bf16, p2: 2^e
INL float up(u16 x) { return bf((int32_t)((uint32_t)x << 16)); }
INL u16 dn(float x) {
  uint32_t b = (uint32_t)bi(x);
  return (u16)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}
INL float rb(float x) { return up(dn(x)); }
INL float p2(int e) { return bf((e + 127) << 23); }

// ---- scalar functions
INL float exp2_(float x) {
  x = x < -150.f ? -150.f : x;
  x = x > 128.f ? 128.f : x;
  float n = floorf(x + 0.5f), f = x - n;
  float p = fmaf(f, 1.3215486790144307e-06f, 1.525273380405984e-05f);
  p = fmaf(p, f, 0.00015403530393381606f);
  p = fmaf(p, f, 0.0013333558146428443f);
  p = fmaf(p, f, 0.009618129107628477f);
  p = fmaf(p, f, 0.05550410866482158f);
  p = fmaf(p, f, 0.2402265069591007f);
  p = fmaf(p, f, 0.6931471805599453f);
  p = fmaf(p, f, 1.0f);
  int ni = (int)n, nc = ni < -126 ? -126 : ni > 127 ? 127 : ni;
  float r = p * p2(nc);
  r = ni < -126 ? 0.f : r;
  return ni > 127 ? INFINITY : r;
}
INL float exp_(float x) { return exp2_(x * 1.4426950408889634f); }
INL float rcp_(float x) {
  float ax = fabsf(x), y = bf(0x7EF311C3 - bi(ax));
  for (int i = 0; i < 4; i++) {
    float e = fmaf(-ax, y, 1.f);
    y = fmaf(y, e, y);
  }
  return x < 0 ? -y : y;
}
INL float div_(float a, float b) {
  float r = rcp_(b), q = a * r, e = fmaf(-b, q, a);
  return fmaf(r, e, q);
}
INL float rsqrt_(float x) {
  float y = bf(0x5F3759DF - (bi(x) >> 1)), h = 0.5f * x;
  for (int i = 0; i < 3; i++) {
    float t = y * y;
    y = y * fmaf(-h, t, 1.5f);
  }
  return y;
}
INL float log2_(float x) {
  int b = bi(x), e = ((b >> 23) & 0xFF) - 127;
  float m = bf((b & 0x7FFFFF) | 0x3F800000);
  bool big = m > 1.4142135623730951f;
  m = big ? m * 0.5f : m;
  e = big ? e + 1 : e;
  float t = m - 1.f, s = div_(t, t + 2.f), s2 = s * s;
  float p = fmaf(s2, 0.22195308321368667f, 0.2623081892525388f);
  p = fmaf(p, s2, 0.3205988979753252f);
  p = fmaf(p, s2, 0.4121985831111324f);
  p = fmaf(p, s2, 0.5770780163555853f);
  p = fmaf(p, s2, 0.9617966939259756f);
  p = fmaf(p, s2, 2.8853900817779268f);
  return fmaf(p, s, (float)e);
}
INL float log_(float x) { return log2_(x) * 0.6931471805599453f; }
INL float tanh_(float x) {
  float a = fabsf(x), s = a * a, p = fmaf(s, 0.0023960883263498545f, -0.008414180018007755f);
  p = fmaf(p, s, 0.02178289368748665f);
  p = fmaf(p, s, -0.05395966023206711f);
  p = fmaf(p, s, 0.13333293795585632f);
  p = fmaf(p, s, -0.3333333134651184f);
  float small = fmaf(a * s, p, a), e = exp_(2.0f * (a < 10.f ? a : 10.f)), big = 1.f - 2.f * rcp_(e + 1.f);
  float r = a < 0.55f ? small : big;
  return x < 0.f ? -r : r;
}
INL float gelu_tanh_(float x) {
  float u = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
  return 0.5f * x * (1.f + tanh_(u));
}
INL float erf_(float x) {
  float a = fabsf(x), s = a * a, p = fmaf(s, 8.370669092983007e-05f, -0.000814284139778465f);
  p = fmaf(p, s, 0.005201044492423534f);
  p = fmaf(p, s, -0.026859402656555176f);
  p = fmaf(p, s, 0.11283695697784424f);
  p = fmaf(p, s, -0.37612634897232056f);
  p = fmaf(p, s, 0.12837916612625122f);
  float small = fmaf(a, p, a), b = a < 3.92f ? a : 3.92f;
  float q = fmaf(b, -3.595829412006424e-07f, 7.525438832090003e-06f);
  q = fmaf(q, b, -6.825198215665296e-05f);
  q = fmaf(q, b, 0.0003329666506033391f);
  q = fmaf(q, b, -0.0007313265232369304f);
  q = fmaf(q, b, -0.0016206331783905625f);
  q = fmaf(q, b, 0.021358538419008255f);
  q = fmaf(q, b, -0.10458312183618546f);
  q = fmaf(q, b, -0.6356688737869263f);
  q = fmaf(q, b, -1.1286723613739014f);
  q = fmaf(q, b, 4.0337930840905756e-05f);
  float big = a > 3.92f ? 1.f : 1.f - exp_(q), r = a < 0.921875f ? small : big;
  return x < 0.f ? -r : r;
}
INL float gelu_erf_(float x) { return 0.5f * x * (1.f + erf_(x * 0.7071067811865476f)); }
// exact sum in 64-bit fixed point, on a scale set by the largest magnitude; one conversion back
static float xsum(const float* x, long n) {
  float m = 0;
  for (long i = 0; i < n; i++) m = std::max(m, fabsf(x[i]));
  if (!(m > 0)) return 0.f;
  int em = ((bi(m) >> 23) & 0xFF) - 127, k = std::min(std::max(42 - em, -126), 126);
  float sc = p2(k);
  int64_t t = 0;
  for (long i = 0; i < n; i++) t += (int64_t)(x[i] * sc);
  return (float)t * bf((127 - k) << 23);
}

// ---- matrix product
static void digits(const u16* x, long n, double* q, float* lo, int* e, bool weight = false) {
  // one K block of n <= 128 values, padded with zeros: the integers q, their lowest signed byte, the exponent
  float v[128] = {0}, m = 0;
  for (long i = 0; i < n; i++) {
    v[i] = up(x[i]);
    m = std::max(m, fabsf(v[i]));
  }
  if (weight && m < 0x1p-64f) {
    std::fill(v, v + 128, 0.f);
    m = 0;
  }
  *e = m > 0 ? ((bi(m) >> 23) & 0xFF) - 127 : 0;
  float sc = p2(21 - *e);
  for (int i = 0; i < 128; i++) {
    int32_t t = (int32_t)(v[i] * sc);
    q[i] = t;
    lo[i] = (float)(int8_t)t;
  }
}
extern "C" {
// y = x W^T for bf16 x [M, K] and W [N, K] (row strides sx, sw). K is cut into max(cells, 1) equal cells of whole K
// blocks. cells 0: one fp32 sum over all blocks, rounded to bf16. cells 4: bf16((c0 + c1) + (c2 + c3)) of the cells
// rounded to bf16, or, if cel is given, the unrounded fp32 cells [M, cells, N].
void gemm(const u16* x, long sx, long M, long K, const u16* w, long sw, long N, int cells, u16* out16, float* cel) {
  int C = cells ? cells : 1;
  long KC = K / C, NB = (KC + 127) / 128, T = NB * C;
  std::vector<double> xq(M * T * 128);
  std::vector<float> xl(M * T * 128);
  std::vector<int> xe(M * T);
#pragma omp parallel for collapse(2) schedule(static)
  for (long m = 0; m < M; m++)
    for (int c = 0; c < C; c++)
      for (long b = 0; b < NB; b++) {
        long t = c * NB + b;
        digits(x + m * sx + c * KC + b * 128, std::min(128L, KC - b * 128), &xq[(m * T + t) * 128],
               &xl[(m * T + t) * 128], &xe[m * T + t]);
      }
#pragma omp parallel
  {
    const long P = 16;
    std::vector<double> wq(P * 128);
    std::vector<float> wl(P * 128), acc(M * P), tot(M * P * C);
    int we[P];
#pragma omp for schedule(static)
    for (long n0 = 0; n0 < N; n0 += P) {
      long p = std::min(P, N - n0);
      for (int c = 0; c < C; c++) {
        std::fill(acc.begin(), acc.end(), 0.f);
        for (long b = 0; b < NB; b++) {
          long t = c * NB + b;
          for (long j = 0; j < p; j++)
            digits(w + (n0 + j) * sw + c * KC + b * 128, std::min(128L, KC - b * 128), &wq[j * 128], &wl[j * 128],
                   &we[j], true);
          for (long m = 0; m < M; m++)
            for (long j = 0; j < p; j++) {
              const double *a = &xq[(m * T + t) * 128], *d = &wq[j * 128];
              const float *al = &xl[(m * T + t) * 128], *dl = &wl[j * 128];
              double s = 0;
              float sl = 0;
#pragma omp simd reduction(+ : s)
              for (int k = 0; k < 128; k++) s += a[k] * d[k];
#pragma omp simd reduction(+ : sl)
              for (int k = 0; k < 128; k++) sl += al[k] * dl[k];
              acc[m * P + j] = acc[m * P + j] + (float)(s - (double)sl) * p2(xe[m * T + t] + we[j] - 42);
            }
        }
        for (long i = 0; i < M * P; i++) tot[c * M * P + i] = acc[i];
      }
      for (long m = 0; m < M; m++)
        for (long j = 0; j < p; j++) {
          float* q[4];
          for (int c = 0; c < C; c++) q[c] = &tot[(c * M + m) * P + j];
          if (cel) {
            for (int c = 0; c < C; c++) cel[(m * C + c) * N + n0 + j] = *q[c];
          } else
            out16[m * N + n0 + j] = C == 1 ? dn(*q[0]) : dn((rb(*q[0]) + rb(*q[1])) + (rb(*q[2]) + rb(*q[3])));
        }
    }
  }
}
// RMSNorm of s = x + r (or x): out = bf16((s rsqrt(sum(s^2) / N + eps)) w), rout = bf16(s)
void rmsnorm(const u16* x, const u16* r, const u16* w, long M, long N, float eps, u16* out, u16* rout) {
  float inv = (float)(1.0 / N);
#pragma omp parallel for
  for (long m = 0; m < M; m++) {
    std::vector<float> s(N), t(N);
    for (long i = 0; i < N; i++) {
      s[i] = up(x[m * N + i]);
      if (r) {
        s[i] = s[i] + up(r[m * N + i]);
        rout[m * N + i] = dn(s[i]);
      }
      t[i] = s[i] * s[i];
    }
    float g = rsqrt_(xsum(t.data(), N) * inv + eps);
    for (long i = 0; i < N; i++) out[m * N + i] = dn((s[i] * g) * (w ? up(w[i]) : 1.f));
  }
}
// norm(norm(x1) w1 + norm(x2) w2) w3 + r, times scalar
void dual(const u16* x1, const u16* w1, const u16* x2, const u16* w2, const u16* w3, const u16* r, float scalar,
          long M, long N, float eps, u16* out) {
  float inv = (float)(1.0 / N);
#pragma omp parallel for
  for (long m = 0; m < M; m++) {
    std::vector<float> y(N), t(N);
    const u16 *a = x1 + m * N, *b = x2 + m * N;
    for (long i = 0; i < N; i++) t[i] = up(a[i]) * up(a[i]);
    float g = rsqrt_(xsum(t.data(), N) * inv + eps);
    for (long i = 0; i < N; i++) y[i] = (up(a[i]) * g) * up(w1[i]);
    for (long i = 0; i < N; i++) t[i] = up(b[i]) * up(b[i]);
    g = rsqrt_(xsum(t.data(), N) * inv + eps);
    for (long i = 0; i < N; i++) {
      y[i] = y[i] + (up(b[i]) * g) * up(w2[i]);
    }
    for (long i = 0; i < N; i++) t[i] = y[i] * y[i];
    g = rsqrt_(xsum(t.data(), N) * inv + eps);
    for (long i = 0; i < N; i++) out[m * N + i] = dn((((y[i] * g) * up(w3[i])) + up(r[m * N + i])) * scalar);
  }
}
// rotary embedding in place on x [M, H, D]: x1 = fma(x1, c, -(x2 s)), x2 = fma(x2, c, x1 s); cs [P, D] is cos | sin
void rope(u16* x, long M, long H, long D, const float* cs, const int* pos) {
  long h = D / 2;
#pragma omp parallel for
  for (long m = 0; m < M; m++)
    for (long j = 0; j < H; j++) {
      u16* y = x + (m * H + j) * D;
      const float *c = cs + pos[m] * D, *s = c + h;
      for (long i = 0; i < h; i++) {
        float a = up(y[i]), b = up(y[i + h]);
        y[i] = dn(fmaf(a, c[i], -(b * s[i])));
        y[i + h] = dn(fmaf(b, c[i], a * s[i]));
      }
    }
}
// bf16(gelu(g) u); kind 0: the tanh form, 1: the erf form
void gelu_mul(const u16* g, const u16* u, long n, int kind, u16* out) {
#pragma omp parallel for
  for (long i = 0; i < n; i++) out[i] = dn((kind ? gelu_erf_(up(g[i])) : gelu_tanh_(up(g[i]))) * up(u[i]));
}
// router logits [M, E] -> the k best experts (ties: the lower id) and their weights: softmax over the k logits times
// scale
void routing(const u16* g, const u16* scale, long M, long E, int k, float* w, int* ids) {
#pragma omp parallel for
  for (long m = 0; m < M; m++) {
    std::vector<int> o(E);
    for (int i = 0; i < E; i++) o[i] = i;
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return up(g[m * E + a]) > up(g[m * E + b]); });
    float ex[64], mx = up(g[m * E + o[0]]);
    for (int i = 0; i < k; i++) ex[i] = exp_(up(g[m * E + o[i]]) - mx);
    float den = xsum(ex, k);
    den = den > 0 ? den : 1.f;
    for (int i = 0; i < k; i++) {
      ids[m * k + i] = o[i];
      w[m * k + i] = div_(ex[i], den) * up(scale[o[i]]);
    }
  }
}
// canonical attention: rows q [Q, HQ, D] at positions qp, keys and values k, v [L, HK, D], NT keys per tile, 512 per
// segment. Every row sees the keys 0 .. qp
void attend(const u16* q, const int* qp, long Q, long HQ, long HK, long D, const u16* k, const u16* v, long L, int NT,
            float scale, u16* out) {
  long G = HQ / HK;
  std::vector<float> kt(HK * D * L), vt(HK * D * L);  // [HK, D, L] and [HK, L, D]
#pragma omp parallel for collapse(2)
  for (long h = 0; h < HK; h++)
    for (long i = 0; i < L; i++)
      for (long d = 0; d < D; d++) {
        kt[(h * D + d) * L + i] = up(k[(i * HK + h) * D + d]);
        vt[(h * L + i) * D + d] = up(v[(i * HK + h) * D + d]);
      }
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
  for (long r = 0; r < Q; r++)
    for (long hq = 0; hq < HQ; hq++) {
      long h = hq / G, n = qp[r] + 1;
      float qf[1024], acc[1024], a[1024], s[64];
      float es = 0, em = -INFINITY;
      for (long d = 0; d < D; d++) {
        qf[d] = up(q[(r * HQ + hq) * D + d]);
        a[d] = 0;
      }
      for (long s0 = 0; s0 < n; s0 += 512) {
        float m = -INFINITY, l = 0;
        for (long d = 0; d < D; d++) acc[d] = 0;
        for (long t = s0; t < std::min(n, s0 + 512); t += NT) {
          long c = std::min((long)NT, n - t);
          for (long i = 0; i < c; i++) s[i] = 0;
          for (long d = 0; d < D; d++) {
            const float* kd = &kt[(h * D + d) * L + t];
            float x = qf[d];
            for (long i = 0; i < c; i++) s[i] = fmaf(x, kd[i], s[i]);
          }
          float mn = m;
          for (long i = 0; i < c; i++) {
            s[i] = s[i] * scale;
            mn = std::max(mn, s[i]);
          }
          float u = mn == -INFINITY ? 0.f : mn, al = exp2_(m - u);
          l = l * al;
          for (long d = 0; d < D; d++) acc[d] = acc[d] * al;
          for (long i = 0; i < c; i++) {
            float p = rb(exp2_(s[i] - u));
            const float* vi = &vt[(h * L + t + i) * D];
            l = l + p;
            for (long d = 0; d < D; d++) acc[d] = fmaf(p, vi[d], acc[d]);
          }
          m = mn;
        }
        float lse = m + log2_(l), nm = std::max(em, lse), old = exp2_(em - nm), w = exp2_(lse - nm);
        for (long d = 0; d < D; d++) a[d] = a[d] * old + w * div_(acc[d], l);
        es = es * old + w;
        em = nm;
      }
      for (long d = 0; d < D; d++) out[(r * HQ + hq) * D + d] = dn(div_(a[d], es));
    }
}
// bf16(x s)
void mulscale(const u16* x, long n, float s, u16* out) {
  for (long i = 0; i < n; i++) out[i] = dn(up(x[i]) * s);
}
// sum of the experts: y [M, k, 4, N] holds the fp32 cells of every expert output. Every cell is the sum of w_k y_k in
// rank order, then bf16((c0 + c1) + (c2 + c3))
void combine(const float* y, const float* w, long M, int k, long N, u16* out) {
#pragma omp parallel for
  for (long m = 0; m < M; m++)
    for (long n = 0; n < N; n++) {
      float c[4];
      for (int j = 0; j < 4; j++) {
        float a = 0;
        for (int i = 0; i < k; i++) a = a + w[m * k + i] * y[((m * k + i) * 4 + j) * N + n];
        c[j] = rb(a);
      }
      out[m * N + n] = dn((c[0] + c[1]) + (c[2] + c[3]));
    }
}
// log-probability of token tok[m] and the argmax of rows of bf16 logits. cap > 0: soft cap cap tanh(x / cap) in fp32.
// temp > 0: IEEE division by the temperature
void logprob(const u16* lg, long M, long V, const int* tok, float temp, float cap, float* lp, int* am) {
#pragma omp parallel for
  for (long m = 0; m < M; m++) {
    std::vector<float> x(V);
    float mx = -INFINITY;
    am[m] = 0;
    for (long i = 0; i < V; i++) {
      x[i] = up(lg[m * V + i]);
      if (cap > 0) x[i] = cap * tanh_(div_(x[i], cap));
      if (temp > 0) x[i] = x[i] / temp;
      if (x[i] > mx) {
        mx = x[i];
        am[m] = i;
      }
    }
    int64_t t = 0;
    for (long i = 0; i < V; i++) t += (int64_t)(exp_(x[i] - mx) * 1099511627776.f);
    float lse = mx + log_((float)t * 9.094947017729282e-13f);
    lp[m] = x[tok[m]] - lse;
  }
}
// one scalar function on every element
void unary(const float* x, long n, int f, float* y) {
#pragma omp parallel for
  for (long i = 0; i < n; i++)
    y[i] = f == 0   ? tanh_(x[i])
           : f == 1 ? erf_(x[i])
           : f == 2 ? gelu_tanh_(x[i])
           : f == 3 ? gelu_erf_(x[i])
           : f == 4 ? exp2_(x[i])
           : f == 5 ? rcp_(x[i])
           : f == 6 ? rsqrt_(x[i])
           : f == 7 ? log2_(x[i])
                    : div_(x[i], 30.f);
}
}
