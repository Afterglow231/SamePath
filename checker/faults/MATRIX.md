# Which check finds which fault

Written by `samepath-check faults --write` from the runs of the checks on the samples of this folder. Do not edit.

18 faults. 18 are found by at least one check, 10 of them without running the engine (graph, source, binary).

- **found**: the faulty sample gives the expected error and the correct sample gives none. **undetected**: the faulty sample passes.
- A dash marks a case outside the check’s scope. **No fixture** marks an unmeasured pairing. See `index.json` for details.
- Counts measure paired regression fixtures in this release.

| fault | class | graph | source | binary | operator bits | layer bits | answer bits | distance to a reference | launch log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [01_tf32_lowering](01_tf32_lowering/README.md) | compiler | - | - | found | found | no fixture | found | no fixture | - |
| [02_dot_add_fusion](02_dot_add_fusion/README.md) | compiler | - | - | found | found | found | found | no fixture | - |
| [03_sum_order_4gpu](03_sum_order_4gpu/README.md) | distributed | - | found | - | found | no fixture | found | no fixture | found |
| [04_spec_logprob_softmax](04_spec_logprob_softmax/README.md) | kernel | - | found | - | found | no fixture | found | no fixture | found |
| [05_greedy_logprob_softmax](05_greedy_logprob_softmax/README.md) | kernel | - | found | - | found | no fixture | found | no fixture | found |
| [06_xla_refactored_division](06_xla_refactored_division/README.md) | compiler | - | - | found | found | no fixture | found | no fixture | - |
| [07_slot_freed_early](07_slot_freed_early/README.md) | race | - | - | - | no fixture | no fixture | found | no fixture | - |
| [08_early_launch](08_early_launch/README.md) | race | - | found | found | - | no fixture | found | no fixture | found |
| [09_early_launch_by_default](09_early_launch_by_default/README.md) | race | - | found | found | - | no fixture | found | no fixture | found |
| [10_allreduce_fence](10_allreduce_fence/README.md) | race | - | - | - | no fixture | no fixture | found | no fixture | - |
| [11_buffer_half_overlap](11_buffer_half_overlap/README.md) | distributed | - | - | - | - | no fixture | found | no fixture | - |
| [12_early_release_in_text](12_early_release_in_text/README.md) | race | - | found | found | - | no fixture | found | no fixture | found |
| [13_streams_share_buffer](13_streams_share_buffer/README.md) | race | - | - | - | - | no fixture | found | no fixture | - |
| [14_stale_copy](14_stale_copy/README.md) | kernel | - | no fixture | - | - | found | no fixture | no fixture | - |
| [15_vendor_norm_unfused](15_vendor_norm_unfused/README.md) | compiler | - | no fixture | found | found | no fixture | found | no fixture | found |
| [16_near_zero_weights](16_near_zero_weights/README.md) | plan error | - | - | - | found | undetected | undetected | found | - |
| [17_dropped_result](17_dropped_result/README.md) | plan error | - | no fixture | - | - | no fixture | undetected | found | - |
| [18_rope_table_partial](18_rope_table_partial/README.md) | plan error | - | - | - | found | no fixture | no fixture | no fixture | - |
| **found / tested** |  | **0 / 0** | **6 / 6** | **7 / 7** | **9 / 9** | **2 / 3** | **14 / 16** | **2 / 2** | **7 / 7** |

## The samples

| fault | check | result | error rules of the faulty sample | kind of sample | registry |
| --- | --- | --- | --- | --- | --- |
| 1 | binary | found | `no_float_tensor_core` | rebuilt | none |
| 1 | operator bits | found | `op-bits` | model | none |
| 1 | answer bits | found | `logprob-bits`, `tokens` | real | none |
| 2 | binary | found | `same_arithmetic_on_every_gpu` | rebuilt | none |
| 2 | operator bits | found | `op-bits` | model | none |
| 2 | layer bits | found | `trace-bits` | real | none |
| 2 | answer bits | found | `logprob-bits`, `tokens` | real | none |
| 3 | source | found | `requires` | excerpt | sample |
| 3 | operator bits | found | `op-bits` | model | none |
| 3 | answer bits | found | `logprob-bits`, `tokens` | real | none |
| 3 | launch log | found | `float_collective` | synthetic | sample |
| 4 | source | found | `unregistered` | excerpt | sample |
| 4 | operator bits | found | `op-bits` | model | none |
| 4 | answer bits | found | `logprob-bits` | real | none |
| 4 | launch log | found | `ran_against_registry` | synthetic | shipped |
| 5 | source | found | `changed`, `unregistered` | excerpt | sample |
| 5 | operator bits | found | `op-bits` | model | none |
| 5 | answer bits | found | `logprob-bits` | real | none |
| 5 | launch log | found | `ran_against_registry` | synthetic | shipped |
| 6 | binary | found | `no_float_rewrite` | rebuilt | none |
| 6 | operator bits | found | `op-bits` | model | none |
| 6 | answer bits | found | `logprob-bits` | real | none |
| 7 | answer bits | found | `logprob-bits` | real | none |
| 8 | source | found | `nothing_checked`, `pdl` | excerpt | sample |
| 8 | binary | found | `no_early_release`, `no_pdl_launch` | rebuilt | none |
| 8 | answer bits | found | `logprob-bits` | real | none |
| 8 | launch log | found | `pdl_on` | synthetic | sample |
| 9 | source | found | `pdl` | excerpt | sample |
| 9 | binary | found | `no_early_read`, `no_early_release`, `no_pdl_launch` | rebuilt | none |
| 9 | answer bits | found | `logprob-bits` | real | none |
| 9 | launch log | found | `pdl_on` | synthetic | sample |
| 10 | answer bits | found | `logprob-bits` | real | none |
| 11 | answer bits | found | `tokens` | real | none |
| 12 | source | found | `pdl` | excerpt | sample |
| 12 | binary | found | `no_early_release` | rebuilt | none |
| 12 | answer bits | found | `logprob-bits`, `tokens` | real | none |
| 12 | launch log | found | `pdl_gate`, `pdl_on` | synthetic | sample |
| 13 | answer bits | found | `tokens` | real | none |
| 14 | layer bits | found | `trace-bits` | model | none |
| 15 | binary | found | `wrong_arch` | real | shipped |
| 15 | operator bits | found | `op-bits` | model | none |
| 15 | answer bits | found | `logprob-bits` | real | none |
| 15 | launch log | found | `wrong_arch` | synthetic | shipped |
| 16 | operator bits | found | `op-bits` | model | none |
| 16 | layer bits | undetected | none | model | none |
| 16 | answer bits | undetected | none | real | none |
| 16 | distance to a reference | found | `far-from-reference` | real | none |
| 17 | answer bits | undetected | none | real | none |
| 17 | distance to a reference | found | `early-divergence`, `no-shared-token`, `nothing-compared`, `too-few-tokens` | real | none |
| 18 | operator bits | found | `op-bits` | model | none |

Kinds of sample:

- real: output of a real machine or compiler.
- rebuilt: made again on a CPU by the real compiler.
- excerpt: the engine's code reduced to the call at fault.
- model: computed in numpy with the arithmetic or the mechanism of the fault.
- synthetic: synthetic launch log in recorder format.

Registry: `sample` is the small registry in the folder of the fault, written for its excerpt of the engine; `shipped` is samepath_spec/registry/sglang.json;
`none` means that the check needs no registry. For the source samples of faults 4, 5, 8, 9 tests/test_engine_faults.py
puts the same fault back into the complete engine and finds it with the shipped registry.
