# make check: build and run every proof (a few minutes on one core each, less with more cores)
CC = gcc
CFLAGS = -O3 -march=native -ffp-contract=off -fopenmp
PROOFS = exp2 rcp silu gelu gemm_term

check: $(PROOFS)
	@for p in $(PROOFS); do ./$$p || exit 1; done; echo "all proofs passed"

%: %.c xv.h plain.h
	$(CC) $(CFLAGS) -o $@ $< -lm

clean:
	rm -f $(PROOFS)

.PHONY: check clean
