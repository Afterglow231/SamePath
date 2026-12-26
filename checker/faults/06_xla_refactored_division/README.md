# Fault 06: xla refactored division

- **Regression case** — XLA temperature scaling changes log-probability bits at temperature 0.6.
- **Cause (compiler):** The division by the temperature is written as x * r1 + x * r2, which rounds like a division. XLA turned it into x * (r1 + r2), which does not.

Samples:

- `python -m samepath_spec.check.binary faults/06_xla_refactored_division/bad_after.hlo --no-registry --tier xv` (rebuilt)
- `python -m samepath_spec.check.bits op faults/06_xla_refactored_division/op_bad.npz` (model)
- `python -m samepath_spec.check.bits response faults/06_xla_refactored_division/response_ref.npz faults/06_xla_refactored_division/response_bad.npz` (real)
