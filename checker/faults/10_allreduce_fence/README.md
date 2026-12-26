# Fault 10: allreduce fence

- **Regression case** — The two-rank case tests visibility of writes before the ready flag.
- **Cause (race):** In the all-reduce kernel only the threads that set the ready flags execute the system fence. A write of another thread can reach the other GPU after the flag.
- **Coverage** — Repeated multi-rank response comparisons exercise memory visibility.

Samples:

- `python -m samepath_spec.check.bits response faults/10_allreduce_fence/response_ref.npz faults/10_allreduce_fence/response_bad.npz` (real)
