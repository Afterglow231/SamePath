# Fault 18: rope table partial

- **Regression case** — The Gemma 4 fixture tests partial rotary tables.
- **Cause (plan error):** It uses 1 / theta^(2i/d) for all 256 pairs of a head of 512. In these layers only a quarter of the pairs turns.

Samples:

- `python -m samepath_spec.check.bits op faults/18_rope_table_partial/op_bad.npz` (model)
