# Fault 11: buffer half overlap

- **Regression case** — The four-rank fixture exercises overlapping buffer regions.
- **Cause (distributed):** The all-reduce uses two halves of a shared buffer in turn. The offset of the second half depends on the message size, so a smaller message right after a larger one overlaps the half that a peer still reads.

Samples:

- `python -m samepath_spec.check.bits response faults/11_buffer_half_overlap/response_ref.npz faults/11_buffer_half_overlap/response_bad.npz` (real)
