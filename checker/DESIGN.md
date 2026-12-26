# Checker design

The **plan** specifies the arithmetic. The **registry** connects those operations to a specific engine revision. Each check examines one representation of the computation, from the model graph to individual response bits.

## Plan and CPU reference

[The schema](samepath_spec/plan/schema.json) describes operator inputs, outputs, steps, rounding, reductions, graph rules, compiler rules and source mappings. `samepath-check plan --md` renders the plan. `plan --hash` fingerprints the numerical content per tier. Version and document changes that affect result bits.

| Tier | Coverage |
| --- | --- |
| XV | 30 operators and 18 scalar or reduction functions with CPU references. The plan records host and GPU math-library dependencies. |
| Family | 26 operators including seven CPU references. Native tensor-core arithmetic and library operations use recorded execution settings and hardware comparisons. |

The reference implements scalar functions, dense products, expert routing, attention and Gated DeltaNet in C++ and NumPy. The Python model definitions assemble these operators into complete text models. Four XV operators support the TPU extension’s Gemma 4 architecture. The first call builds the C++ library in a user cache. Set `SAMEPATH_REF_CACHE` to choose a location. The cache key includes sources, compiler, flags and CPU features. Each call checks the arithmetic mode.

## Registry and coverage

- `sglang.json` stores site classifications, per-tier kernel entries, launch guards, hardware groups and workload assumptions.
- `sglang.code.json` stores source fingerprints and dependencies. Unmodified upstream modules remain in the inventory to detect changes outside the served models. Out-of-scope model and configuration files and hidden auxiliary scripts use stable path digests. They retain both content fingerprints.
- `plan_op` maps a call to an operator. `exact` identifies a value-preserving step. `bypassed` requires a configured guard. `not_in_path` records a reason for exclusion. `unknown` requires classification.
- `tested` links to a bundled operator-level comparison. `registry` identifies source and launch coverage. End-to-end comparisons are reported separately.
- Guards use evaluated paths, call reachability or recorded conditions. The `reviewed` field identifies the last method. A fingerprint establishes source identity.

## Checks

| Layer | Evidence |
| --- | --- |
| Graph | Exported operations and value dependencies in prefill and cache steps |
| Source | Preset evaluation, function and file hashes, rounding sites, external calls and collective order |
| Launch | Default settings, explicit arguments, native launch attributes and compiled PDL instructions |
| Binary | Instruction classes and counts across compilation stages. Pair builds to detect differences in fusion. |
| Runtime | Python-visible launches by process, model, call site and GPU group |
| Numerical | Operator fixtures, module traces, full responses, independent accuracy checks and XV replay |

Reports expose `ok`, `covered`, `findings` and `stats`. Errors fail the check. Warnings qualify the input profile or identify complementary evidence. In CI, declare mandatory stages with `all --require`.

Instruction counts and numerical tests serve complementary roles. A BF16 square is exact in FP32, for example, so two different instruction counts can still produce equal output bits. Repeated multi-device runs exercise synchronization while independent references exercise shared arithmetic choices.

The [regression suite](faults/MATRIX.md) runs each paired fixture through the selected checks and validates the expected rule. Changes to a fixture or verdict require a matching matrix update.
