# Fault 08: early launch

- **Regression case** — Repeated calls exercise overlap between dependent launches.
- **Cause (race):** A switch launches kernels with programmatic dependent launch (PDL): a kernel may start before the one in front of it has finished writing.
- **Coverage** — A static check sees that PDL is on and that a kernel releases the next one before its writes, not that a race happens.

Samples:

- `python -m samepath_spec.check.source faults/08_early_launch/engine_bad --registry faults/08_early_launch/registry.json --tier family` (excerpt)
- `python -m samepath_spec.check.binary faults/08_early_launch/bad_sm90.ptx --no-registry --tier family` (rebuilt)
- `python -m samepath_spec.check.bits response faults/08_early_launch/response_ref.npz faults/08_early_launch/response_bad.npz` (real)
- `python -m samepath_spec.check.runtime faults/08_early_launch/launch_log_bad.json --registry faults/08_early_launch/registry.json --tier family` (synthetic)
