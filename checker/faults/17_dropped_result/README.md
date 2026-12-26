# Fault 17: dropped result

- **Regression case** — Independent accuracy checks identify repeated tokens shared by both outputs.
- **Cause (plan error):** The experts work in place, but a new path returns a new tensor. The caller drops it, so the expert layer returns its input.
- **Coverage** — The response pair shares a numerical deviation. Against the default engine every request differs from the first token on, so there is no token to compare and the distance check fails.

Samples:

- `python -m samepath_spec.check.bits response faults/17_dropped_result/response_ref.npz faults/17_dropped_result/response_bad.npz` (real)
- `python -m samepath_spec.check.bits accuracy faults/17_dropped_result/distance_bad.npz faults/17_dropped_result/distance_ref.json --max-mean 0.0145 --max-single 2 --min-tokens 100` (real)
