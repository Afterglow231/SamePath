// fmath.rcp: every mantissa with every exponent from -60 to 60.
#include "plain.h"

int main(void) {
  long n = 0, bad = 0;
#pragma omp parallel for reduction(+ : n, bad)
  for (int e = -60; e <= 60; e++)
    for (U m = 0; m < 1u << 23; m++) {
      F x = bf((U)(e + 127) << 23 | m);
      bad += bi(rcp(x, 0)) != bi(xv_rcp(x));
      n++;
    }
  printf("rcp: %ld inputs, wrong %ld\n", n, bad);
  return bad != 0;
}
