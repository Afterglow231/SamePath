# Fault 05: greedy logprob softmax

- **Regression case** — The greedy pair isolates log-probability rounding during verification.
- **Cause (kernel):** The greedy branch of the sampler uses torch.log_softmax; the speculative path uses the plan's log-softmax.

Samples:

- `python -m samepath_spec.check.source faults/05_greedy_logprob_softmax/engine_bad --registry faults/05_greedy_logprob_softmax/registry.json --tier xv` (excerpt)
- `python -m samepath_spec.check.bits op faults/05_greedy_logprob_softmax/op_bad.npz` (model)
- `python -m samepath_spec.check.bits response faults/05_greedy_logprob_softmax/response_ref.npz faults/05_greedy_logprob_softmax/response_bad.npz` (real)
- `python -m samepath_spec.check.runtime faults/05_greedy_logprob_softmax/launch_log_bad.json --tier xv` (synthetic)
