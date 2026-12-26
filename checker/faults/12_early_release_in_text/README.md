# Fault 12: early release in text

- **Regression case** — The single-request case isolates a native launch attribute.
- **Cause (race):** The switch lets a kernel release its dependents at its start, before it writes its results. A later kernel reads these results before its own wait.
- **Coverage** — The rule no_early_release of the binary check exists because of this fault. The excerpt keeps only the wait, the release and one write.

Samples:

- `python -m samepath_spec.check.source faults/12_early_release_in_text/engine_bad --registry faults/12_early_release_in_text/registry.json --tier xv` (excerpt)
- `python -m samepath_spec.check.binary faults/12_early_release_in_text/bad_sm90.ptx --no-registry --tier xv` (rebuilt)
- `python -m samepath_spec.check.bits response faults/12_early_release_in_text/response_ref.npz faults/12_early_release_in_text/response_bad.npz` (real)
- `python -m samepath_spec.check.runtime faults/12_early_release_in_text/launch_log_bad.json --registry faults/12_early_release_in_text/registry.json --tier xv` (synthetic)
