# Fault 16: near zero weights

- **Regression case** — The operator fixture detects near-zero weights that affect both outputs.
- **Cause (plan error):** Blocks of weights near 2^-100 made the scale of the integer product leave the fp32 range. The NaN spread to the head, and the next layer turned NaN into 0.
- **Coverage** — The response pair shares a numerical deviation. The operator test finds it because its generator has near-zero weights. The limit of 0.0145 is 1.25 times the distance of the family tier on the same requests, chosen after the fault was known. The distance is to the default engine; there is no fp32 run.

Samples:

- `python -m samepath_spec.check.bits op faults/16_near_zero_weights/op_bad.npz` (model)
- `python -m samepath_spec.check.bits trace faults/16_near_zero_weights/trace_ref.npz faults/16_near_zero_weights/trace_bad.npz` (model)
- `python -m samepath_spec.check.bits response faults/16_near_zero_weights/response_ref.npz faults/16_near_zero_weights/response_bad.npz` (real)
- `python -m samepath_spec.check.bits accuracy faults/16_near_zero_weights/distance_bad.npz faults/16_near_zero_weights/distance_ref.json --max-mean 0.0145 --max-single 2 --min-tokens 1000` (real)
