# Fault 02: dot add fusion

- **Regression case** — The paired builds differ in dot-add fusion.
- **Cause (compiler):** The repair hides the dot from the fusion of `acc + dot` as well. The chain of fused multiply-adds starts from 0 and `acc` is added at the end: one more rounding.
- **Coverage** — Every instruction of the bad build is allowed, so the build alone passes. `binary --pair` compares the builds of two GPUs and finds it (128 fma + 0 add against 128 fma + 8 add).

Samples:

- `python -m samepath_spec.check.binary --pair faults/02_dot_add_fusion/good_sm90.ptx faults/02_dot_add_fusion/bad_sm100.ptx --no-registry --tier xv` (rebuilt)
- `python -m samepath_spec.check.bits op faults/02_dot_add_fusion/op_bad.npz` (model)
- `python -m samepath_spec.check.bits trace faults/02_dot_add_fusion/trace_ref.npz faults/02_dot_add_fusion/trace_bad.npz` (real)
- `python -m samepath_spec.check.bits response faults/02_dot_add_fusion/response_ref.npz faults/02_dot_add_fusion/response_bad.npz` (real)
