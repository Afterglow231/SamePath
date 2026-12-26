# Fault 03: sum order 4gpu

- **Regression case** — The four-rank fixture exercises a different reduction tree.
- **Cause (distributed):** The preset does not switch on the all-reduce with a fixed order, so the communication library adds the four parts in ring order. With two parts the order does not matter.
- **Coverage** — The code of both samples is the same; only the preset differs. The switch is a requirement of the registry on every run with more than one GPU: the check wants it in the preset, in --env, or --gpus 1.

Samples:

- `python -m samepath_spec.check.source faults/03_sum_order_4gpu/engine_bad --registry faults/03_sum_order_4gpu/registry.json --tier xv` (excerpt)
- `python -m samepath_spec.check.bits op faults/03_sum_order_4gpu/op_bad.npz` (model)
- `python -m samepath_spec.check.bits response faults/03_sum_order_4gpu/response_ref.npz faults/03_sum_order_4gpu/response_bad.npz` (real)
- `python -m samepath_spec.check.runtime faults/03_sum_order_4gpu/launch_log_bad.json --registry faults/03_sum_order_4gpu/registry.json --tier xv` (synthetic)
