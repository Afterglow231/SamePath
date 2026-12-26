# Fault 04: spec logprob softmax

- **Regression case** — Speculation preserves token IDs and changes rounding in the log-probability fixture.
- **Cause (kernel):** The speculative path computes log-probabilities with torch.log_softmax; the plain path uses the plan's log-softmax.

Samples:

- `python -m samepath_spec.check.source faults/04_spec_logprob_softmax/engine_bad --registry faults/04_spec_logprob_softmax/registry.json --tier xv` (excerpt)
- `python -m samepath_spec.check.bits op faults/04_spec_logprob_softmax/op_bad.npz` (model)
- `python -m samepath_spec.check.bits response faults/04_spec_logprob_softmax/response_ref.npz faults/04_spec_logprob_softmax/response_bad.npz` (real)
- `python -m samepath_spec.check.runtime faults/04_spec_logprob_softmax/launch_log_bad.json --tier xv` (synthetic)
