// The same functions without fused multiply-add, as samepath_tpu/fmath.py computes them: additions, multiplications
// and integer operations only.
#pragma once
#include "xv.h"

typedef struct {
  F h, l;
} Split;

// a = h + l exactly, 12 bits each
static inline Split split(F a) {
  F t = 4097.f * a, h = t - (t - a);
  Split s = {h, a - h};
  return s;
}

// the exact error a b - uh of uh = RN(a b)
static inline F error_of(Split a, Split b, F uh) { return ((a.h * b.h - uh) + a.h * b.l + a.l * b.h) + a.l * b.l; }

// a + b rounded to odd
static inline F ro(F a, F b) {
  F s = a + b, bb = s - a, e = (a - (s - bb)) + (b - bb);
  if (e == 0) return s;
  U u = bi(s);
  if ((s > 0 && e < 0) || (s < 0 && e > 0)) u--;
  return bf(u | 1);
}

// RN(a b + c) for |c| >= |a b|. odd = 0: the low parts are added with RN
static inline F hfma(F a, F b, F c, int odd) {
  F uh = a * b, ul = error_of(split(a), split(b), uh), th = c + uh, tl = uh - (th - c);
  return th + (odd ? ro(tl, ul) : tl + ul);
}

// RN(c - a b) when a b is within a factor 2 of c
static inline F rfma(F a, F b, F c) {
  F uh = a * b;
  return (c - uh) - error_of(split(a), split(b), uh);
}

// xv_poly with the steps k >= k0 as plain p f + E[k]
static inline F poly(F f, int k0, int odd) {
  F p = f * E[8] + E[7];
  for (int k = 6; k >= 0; k--) p = k >= k0 ? p * f + E[k] : hfma(p, f, E[k], odd);
  return p;
}

// xv_exp2 for -126 <= x <= 127
static inline F exp2_(F x, int k0, int odd) {
  F n = floorf(x + 0.5f);
  return poly(x - n, k0, odd) * bf((U)((I)n + 127) << 23);
}

// xv_rcp for x > 0: three plain Newton steps, then an emulated one. last_plain: only its remainder is emulated
static inline F rcp(F x, int last_plain) {
  F y = bf(0x7EF311C3u - bi(x));
  for (int i = 0; i < 3; i++) y = y + y * (1.f - x * y);
  F e = rfma(x, y, 1.f);
  return last_plain ? y + y * e : hfma(e, y, y, 1);
}

static inline int is_normal_bf16(U h) {
  U e = (h >> 7) & 255;
  return e != 255 && (e != 0 || (h & 127) == 0);
}
