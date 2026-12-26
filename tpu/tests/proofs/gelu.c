// gemma4_ops: gelu_tanh, gelu_erf and softcap for every bf16 input (finite, not subnormal; softcap: zero or
// 2^-100 <= |x| < 2^120, because the low parts of the products underflow below and the split overflows above).
#include "plain.h"

static const F TS[6] = {-0.3333333134651184f, 0.13333293795585632f,   -0.05395966023206711f,
                        0.02178289368748665f, -0.008414180018007755f, 0.0023960883263498545f};
static const F ES[7] = {0.12837916612625122f,  -0.37612634897232056f,  0.11283695697784424f,  -0.026859402656555176f,
                        0.005201044492423534f, -0.000814284139778465f, 8.370669092983007e-05f};
static const F EB[11] = {4.0337930840905756e-05f, -1.1286723613739014f,   -0.6356688737869263f,
                         -0.10458312183618546f,   0.021358538419008255f,  -0.0016206331783905625f,
                         -0.0007313265232369304f, 0.0003329666506033391f, -6.825198215665296e-05f,
                         7.525438832090003e-06f,  -3.595829412006424e-07f};

// ---- the definition
static F horner_fma(F x, const F* c, int n) {
  F p = c[n - 1];
  for (int k = n - 2; k >= 0; k--) p = fmaf(p, x, c[k]);
  return p;
}

static F xv_tanh(F x) {
  F a = fabsf(x), s = a * a, small = fmaf(a * s, horner_fma(s, TS, 6), a);
  F big = 1.f - 2.f * xv_rcp(xv_exp2(2.f * (a < 10.f ? a : 10.f) * LOG2E) + 1.f), r = a < 0.55f ? small : big;
  return x < 0 ? -r : r;
}

static F xv_erf(F x) {
  F a = fabsf(x), small = fmaf(a, horner_fma(a * a, ES, 7), a), b = a < 3.92f ? a : 3.92f;
  F big = a > 3.92f ? 1.f : 1.f - xv_exp2(horner_fma(b, EB, 11) * LOG2E), r = a < 0.921875f ? small : big;
  return x < 0 ? -r : r;
}

// ---- as gemma4_ops computes them: the coefficients k < emulated are added with hfma
static F horner(F x, const F* c, int n, int emulated) {
  F p = c[n - 1];
  for (int k = n - 2; k >= 0; k--) p = k < emulated ? hfma(p, x, c[k], 0) : p * x + c[k];
  return p;
}

static F tanh_(F x, int k0) {
  F a = fabsf(x), s = a * a, small = hfma(a * s, horner(s, TS, 6, 0), a, 0);
  F big = 1.f - 2.f * rcp(exp2_(2.f * (a < 10.f ? a : 10.f) * LOG2E, k0, 0) + 1.f, 1), r = a < 0.55f ? small : big;
  return x < 0 ? -r : r;
}

static F erf_(F x) {
  F a = fabsf(x), small = hfma(a, horner(a * a, ES, 7, 2), a, 0), b = a < 3.92f ? a : 3.92f,
    q = horner(b, EB + 1, 10, 2);
  F uh = q * b, th = uh + EB[0];  // the constant term is the smaller operand
  q = th + ((EB[0] - (th - uh)) + error_of(split(q), split(b), uh));
  F big = a > 3.92f ? 1.f : 1.f - exp2_(q * LOG2E, 1, 0), r = a < 0.921875f ? small : big;
  return x < 0 ? -r : r;
}

int main(void) {
  int n = 0, m = 0, tanh_bad = 0, erf_bad = 0, cap_bad = 0;
  const F r30 = xv_rcp(30.f);
  for (U h = 0; h < 65536; h++) {
    if (!is_normal_bf16(h)) continue;
    F x = bf(h << 16), u = 0.7978845608028654f * (x + 0.044715f * (x * x * x)), v = x * 0.7071067811865476f;
    if (fabsf(x) < 0x1p60f) {  // beyond, the cube overflows in both forms
      n++;
      tanh_bad += bi(0.5f * x * (1.f + tanh_(u, 1))) != bi(0.5f * x * (1.f + xv_tanh(u)));
      erf_bad += bi(0.5f * x * (1.f + erf_(v))) != bi(0.5f * x * (1.f + xv_erf(v)));
    }
    if (x == 0 || (fabsf(x) >= 0x1p-100f && fabsf(x) < 0x1p120f)) {
      m++;
      F q = x * r30;
      q = hfma(rfma(30.f, q, x), r30, q, 0);
      cap_bad += bi(30.f * tanh_(q, 2)) != bi(30.f * xv_tanh(xv_div(x, 30.f)));
    }
  }
  printf("gelu_tanh: %d inputs, wrong %d\ngelu_erf: %d inputs, wrong %d\nsoftcap: %d inputs, wrong %d\n", n, tanh_bad,
         n, erf_bad, m, cap_bad);
  return tanh_bad || erf_bad || cap_bad;
}
