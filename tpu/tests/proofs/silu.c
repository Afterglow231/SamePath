// ops.silu: every bf16 input (finite, not subnormal). The steps k >= 3 of exp2 are plain.
#include "plain.h"

int main(void) {
  int n = 0, bad = 0;
  for (U h = 0; h < 65536; h++) {
    if (!is_normal_bf16(h)) continue;
    F x = bf(h << 16), c = x < -80.f ? -80.f : x > 80.f ? 80.f : x;
    bad += bi(x * rcp(1.f + exp2_(-c * LOG2E, 3, 1), 0)) != bi(xv_silu(x));
    n++;
  }
  printf("silu: %d inputs, wrong %d\n", n, bad);
  return bad != 0;
}
