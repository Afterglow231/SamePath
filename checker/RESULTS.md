# Conformance results

The v0.1.0 checks used Python 3.12, NumPy 2.5.5, PyTorch 2.13.0+cu130, Triton 3.7.1 and Transformers 5.27.1. The [hardware matrix](../docs/VERIFICATION.md) reports model-serving measurements separately.

## Release checks

| Check | Scope | Result |
| --- | --- | --- |
| Plan | Both tiers | 74 entries validated, 55 reference functions located |
| Source | Family and XV, TP 1, 2 and 4 | 4,213 positions per configuration, zero unclassified sites |
| Launch | Both GPU presets | 239 kernel launches and 3,174 other calls checked per tier, zero reachable PDL findings |
| Archives | Two packaged NPZ reference archives | Both passed structural and digest checks |
| Regression fixtures | 18 cases, 50 paired checks | 18 cases detected, 10 by static analysis |
| CPU checker tests | 1,551 collected test IDs | 1,544 passed and 7 input-dependent skips |
| GPU sampling | H100 NVL | Six device tests passed per tier, including greedy rows mixed with sampling and target verification |
| TPU extension | JAX 0.12.1 CPU interpreter | 75 CPU tests passed |
| TPU arithmetic | Five C programs | Passed in optimized and UBSan builds |

The seven optional checker inputs cover a cached Triton kernel, compiled TPU programs, two GPU operator comparisons, model configurations and two checkpoint-backed replays. Use `python -m pytest -rs` for the required environment variables. CPU integration tests execute SGLang functions through the launch recorder with device calls replaced by test doubles.

## Source and launch profiles

| Classification | Family | XV |
| --- | ---: | ---: |
| Plan operator | 238 | 202 |
| Exact | 1,082 | 1,111 |
| Excluded by control flow or configuration | 725 | 772 |
| Outside output computation | 2,168 | 2,128 |
| Unclassified | 0 | 0 |
| Registered kernels | 134 | 149 |
| Inactive PDL sites | 20 | 21 |

The source profile covers 6,517 functions and constants in 232 files, plus 4,340 other code files by digest. Both GPU tiers share four kernel entries. Of the 279 distinct tier-assigned entries, four include H100 operator fixtures for direct CPU comparison — `_bal_fly_kernel`, `_xv_rmsnorm_kernel`, `_xv_silu_mul_kernel` and `_merge_kernel`. The remaining 275 carry registry evidence.

The wheel profile recognizes 268 source-only AOT paths and five packaging additions. The source checker reports the profile as a single diagnostic. Negative controls exercise altered logits processing, changes in reduction order, and explicit or implicit PDL settings.

## Regression matrix

The [matrix](faults/MATRIX.md) records each pair’s measured outcome. Among 50 pairings, 47 detect the injected condition. The three equal-output pairings in cases 16 and 17 illustrate why the suite includes independent operator and distance checks. The fixture index identifies measured hardware outputs, compiler outputs, reduced examples, synthetic launch logs and modeled data.

## Reference workload records

The original XV CPU replay workload compared 12 GPU responses and 2,048 token/log-probability pairs. All token IDs and FP32 bit patterns matched.

| Source | Responses | Compared positions |
| --- | ---: | ---: |
| Qwen3-8B archive, 128-token prefixes across three modes | 6 | 768 |
| Qwen3-8B archive, complete responses | 2 | 1,024 |
| H100 archive samples, Qwen3-8B | 2 | 128 |
| H100 archive samples, Qwen3.6-35B-A3B | 2 | 128 |

The full-depth graph workload used 6,964 operations for Qwen3-8B and 15,629 for Qwen3.6-35B-A3B. All 3,846 and 7,112 respective rounding operations mapped to plan entries. The offline compilation workload covered 76 selected Triton builds across sm80, sm90, sm100 and gfx942. These records describe the reference workloads. To repeat them, use the corresponding model configurations, weights and compiler artifacts with the [checker commands](README.md).
