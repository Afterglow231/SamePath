# Fault 13: streams share buffer

- **Regression case** — The fixture exercises shared buffers across streams.
- **Cause (race):** In a captured CUDA graph two layers run on two streams. Both expand their weights into one shared scratch buffer and overwrite each other.

Samples:

- `python -m samepath_spec.check.bits response faults/13_streams_share_buffer/response_ref.npz faults/13_streams_share_buffer/response_bad.npz` (real)
