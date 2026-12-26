# Fault 14: stale copy

- **Regression case** — The layer trace isolates a stale copy between kernels.
- **Cause (kernel):** A cache keeps a converted copy of a tensor until torch's version counter changes. A Triton kernel then changes the tensor in place, which does not touch the counter, so the next layer reads the old copy.
- **Coverage** — The sample repeats the mechanism with the CPU reference.

Samples:

- `python -m samepath_spec.check.bits trace faults/14_stale_copy/trace_ref.npz faults/14_stale_copy/trace_bad.npz` (model)
