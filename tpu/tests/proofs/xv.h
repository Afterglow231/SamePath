// The scalar functions of SamePath XV with a hardware fused multiply-add. This is the definition that the proofs
// compare with.
#pragma once
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef float F;
typedef uint32_t U;
typedef int32_t I;

static inline F bf(U u) {
  F f;
  memcpy(&f, &u, 4);
  return f;
}
static inline U bi(F f) {
  U u;
  memcpy(&u, &f, 4);
  return u;
}

// the bits of x rounded to bf16, nearest even
static inline U bf16(F x) {
  U b = bi(x);
  return (b + 0x7FFF + ((b >> 16) & 1)) >> 16;
}

static const F LOG2E = 1.4426950408889634f;
static const F E[9] = {1.0f,
                       0.6931471805599453f,
                       0.2402265069591007f,
                       0.05550410866482158f,
                       0.009618129107628477f,
                       0.0013333558146428443f,
                       0.00015403530393381606f,
                       1.525273380405984e-05f,
                       1.3215486790144307e-06f};

// 2^f for f in [-0.5, 0.5]
static inline F xv_poly(F f) {
  F p = fmaf(f, E[8], E[7]);
  for (int k = 6; k >= 0; k--) p = fmaf(p, f, E[k]);
  return p;
}

static inline F xv_exp2(F x) {
  x = x < -150.f ? -150.f : x > 128.f ? 128.f : x;
  F n = floorf(x + 0.5f), p = xv_poly(x - n);
  I i = (I)n, c = i < -126 ? -126 : i > 127 ? 127 : i;
  return i < -126 ? 0.f : i > 127 ? INFINITY : p * bf((U)(c + 127) << 23);
}

static inline F xv_rcp(F x) {
  F a = fabsf(x), y = bf(0x7EF311C3u - bi(a));
  for (int i = 0; i < 4; i++) y = fmaf(y, fmaf(-a, y, 1.f), y);
  return x < 0 ? -y : y;
}

static inline F xv_div(F a, F b) {
  F r = xv_rcp(b), q = a * r;
  return fmaf(r, fmaf(-b, q, a), q);
}

static inline F xv_silu(F x) {
  F c = x < -80.f ? -80.f : x > 80.f ? 80.f : x;
  return x * xv_rcp(1.f + xv_exp2(-c * LOG2E));
}
