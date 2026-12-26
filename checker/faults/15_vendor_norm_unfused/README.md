# Fault 15: vendor norm unfused

- **Regression case** — The paired builds use different norm fusion settings on sm90 and sm100.
- **Cause (compiler):** The norm kernel of a vendor library is compiled on the machine. For sm_90 its sum of squares becomes fused multiply-adds; for sm_100 the compiler writes packed multiplications and additions, which round twice.
- **Coverage** — The binary and the runtime check find it only because the registry allows the vendor kernel on sm_90 alone. By instruction rules alone the kernel passes: separate multiplications and additions are allowed in Family.

Samples:

- `python -m samepath_spec.check.binary faults/15_vendor_norm_unfused/bad_sm100.ptx --tier family` (real)
- `python -m samepath_spec.check.bits op-pair faults/15_vendor_norm_unfused/op_good.npz faults/15_vendor_norm_unfused/op_bad.npz` (model)
- `python -m samepath_spec.check.bits response faults/15_vendor_norm_unfused/response_ref.npz faults/15_vendor_norm_unfused/response_bad.npz` (real)
- `python -m samepath_spec.check.runtime faults/15_vendor_norm_unfused/launch_log_bad.json --tier family --arch sm100` (synthetic)
