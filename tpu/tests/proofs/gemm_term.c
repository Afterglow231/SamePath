// gemm.term_short against exact arithmetic, for 2^33 random digit sums. S / 2^8 = hh 2^24 + b 2^16 + c 2^8 + d.
//   V = c 2^8 + d,  H = hh 2^8 + b + (V >> 16) - 128,  t = H 2^104 + float(bits: V & 0xFFFF | 238 << 23)
// Claim: t 2^-88 = RN(S / 2^8) whenever t is finite, and t is infinite when H does not fit into 24 bits.
#include <stdlib.h>
#include "xv.h"

static inline uint64_t next(uint64_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 7;
  *s ^= *s << 17;
  return *s * 0x2545F4914F6CDD1Dull;
}

static inline F term_short(I hh, I b, I c, I d) {
  I V = (I)((U)c << 8) + d, H = (I)((U)hh << 8) + b + (V >> 16) - 128;
  volatile F p = (F)H * 0x1p104f;
  return p + bf(((U)V & 0xFFFF) | 238u << 23);
}

static inline int64_t sum(I hh, I b, I c, I d) {
  return (int64_t)hh * (1LL << 24) + (int64_t)b * (1LL << 16) + (int64_t)c * (1LL << 8) + d;
}

int main(void) {
  long n = 0, bad = 0, inf = 0, missed = 0;
#pragma omp parallel reduction(+ : n, bad, inf, missed)
  {
    uint64_t s = 0x9E3779B97F4A7C15ull * (omp_get_thread_num() + 1);
#pragma omp for schedule(static)
    for (long i = 0; i < 1l << 33; i++) {
      // |hh| <= 2^19, |b| <= 2^21, |c| <= 2^22, |d| <= 2^22, scaled down at random; some cases are ties
      uint64_t a = next(&s), e = next(&s);
      int m = (a >> 60) & 7, k1 = (e >> 46) & 15, k2 = (e >> 50) & 15, k3 = (e >> 54) & 15;
      I hh = (I)(a & 0xFFFFF) - (1 << 19), b = (I)((a >> 20) & 0x3FFFFF) - (1 << 21);
      I c = (I)(e & 0x7FFFFF) - (1 << 22), d = (I)((e >> 23) & 0x7FFFFF) - (1 << 22);
      hh >>= (m & 1) ? k1 + 3 : 3;
      b >>= k2 > 9 ? 9 : k2;
      c >>= k3;
      if (m >= 4) d >>= (k1 + k2) % 22;
      if (m >= 6) {
        c = 0;
        d = (d & 1) ? 0 : (d > 0) - (d < 0);
      }
      if (m == 5) hh = 0;
      F r = term_short(hh, b, c, d);
      int64_t S = sum(hh, b, c, d), high = llabs(S >> 16);
      n++;
      if (isinf(r)) {
        inf++;
        missed += high < (1 << 24) - 200;
        continue;
      }
      missed += high > (1 << 24) + 200;
      bad += bi(r * 0x1p-88f) != bi((F)S);
    }
  }
  printf("term_short: %ld cases, finite results wrong %ld, infinite %ld, infinite or finite by mistake %ld\n", n, bad,
         inf, missed);
  return bad || missed;
}
