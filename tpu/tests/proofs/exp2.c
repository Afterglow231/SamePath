// fmath.exp2 and fmath.exp2_bf16: the polynomial for every fp32 fraction in [-0.5, 0.5] with a magnitude of at least
// 2^-63. The rest of exp2 is exact.
#include "plain.h"

int main(void) {
  long n = 0, bad32 = 0, bad16 = 0;
#pragma omp parallel for reduction(+ : n, bad32, bad16) schedule(static)
  for (U u = 0x20000000u; u <= 0x3F000000u; u++)
    for (U sign = 0; sign < 2; sign++) {
      F f = bf(u | sign << 31), want = xv_poly(f);
      bad32 += bi(poly(f, 7, 1)) != bi(want);      // exp2: steps k < 7 emulated with rounding to odd
      bad16 += bf16(poly(f, 2, 0)) != bf16(want);  // exp2_bf16: steps k < 2 emulated, compared after rounding to bf16
      n++;
    }
  printf("exp2: %ld fractions, fp32 results wrong %ld, bf16 results wrong %ld\n", n, bad32, bad16);
  return bad32 || bad16;
}
