# Fault 09: early launch by default

- **Regression case** — A library default enables early launch.
- **Cause (race):** Kernels of the serving engine switch PDL on by themselves on sm_90 and newer.
- **Coverage** — A static check sees that PDL is on and that a kernel releases the next one before its writes, not that a race happens.

Samples:

- `python -m samepath_spec.check.source faults/09_early_launch_by_default/engine_bad --registry faults/09_early_launch_by_default/registry.json --tier family` (excerpt)
- `python -m samepath_spec.check.binary faults/09_early_launch_by_default/bad_sm90.ptx --no-registry --tier family` (rebuilt)
- `python -m samepath_spec.check.bits response faults/09_early_launch_by_default/response_ref.npz faults/09_early_launch_by_default/response_bad.npz` (real)
- `python -m samepath_spec.check.runtime faults/09_early_launch_by_default/launch_log_bad.json --registry faults/09_early_launch_by_default/registry.json --tier family` (synthetic)
