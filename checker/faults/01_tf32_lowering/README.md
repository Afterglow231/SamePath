# Fault 01: tf32 lowering

- **Regression case** — TF32 lowering changes the first response position on sm100.
- **Cause (compiler):** For sm_100 Triton lowers an fp32 dot of converted bf16 operands to TF32 tensor-core instructions, although the source asks for `ieee` precision. For sm_90 it writes the fused multiply-adds that the plan wants.
- **Coverage** — The operator sample is a model of the TF32 unit; the fixture uses a modeled rounding rule.

Samples:

- `python -m samepath_spec.check.binary faults/01_tf32_lowering/bad_sm100.ptx --no-registry --tier xv` (rebuilt)
- `python -m samepath_spec.check.bits op faults/01_tf32_lowering/op_bad.npz` (model)
- `python -m samepath_spec.check.bits response faults/01_tf32_lowering/response_ref.npz faults/01_tf32_lowering/response_bad.npz` (real)
