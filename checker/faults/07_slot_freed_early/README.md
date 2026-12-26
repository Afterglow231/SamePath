# Fault 07: slot freed early

- **Regression case** — Repeated requests exercise early slot reuse.
- **Cause (race):** A kernel copies weights into a slot of shared memory, reads them with asynchronous loads and marks the slot as free without waiting for the loads. The next weights can overwrite the slot too early.

Samples:

- `python -m samepath_spec.check.bits response faults/07_slot_freed_early/response_ref.npz faults/07_slot_freed_early/response_bad.npz` (real)
