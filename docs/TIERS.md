# Choosing a numerical tier

Choose **Family** for native BF16 tensor cores on Hopper and Blackwell. Choose **XV** when a workload spans NVIDIA Ampere through Blackwell, AMD CDNA3 or Google Cloud TPU v6e. Compare outputs within one tier, keeping the checkpoint, tokenized input, parameters, seed and software stack fixed.

XV covers all four NVIDIA generations and other vendors, and tracked the paper’s NVIDIA-only Cross tier within 2% on Qwen3-8B/H100 at low to moderate concurrency, so this distribution provides Family and XV. [arXiv v1, §6.4](https://arxiv.org/pdf/2612.11575v1#page=17)

## Common rules

Floating-point reductions depend on operation order. SamePath fixes that order by logical position. Execution tiles and scheduling can then vary independently.

| Operation | Rule | Implementation under [sglang](../engine/overlay/sglang) |
| --- | --- | --- |
| Matrix product | Accumulate along K in a fixed order. Row-parallel layers use four cells and a pairwise FP32 tree at TP 1, 2 or 4. | `srt/batch_invariant_ops/bim_cells.py`, `kgrid_ops.py`, `tree_ar_cuda.py` |
| Attention | Form partial results at 512-token boundaries and merge left to right in prefill, decode and target verification. | `srt/layers/attention/det_canon_attention.py` |
| Gated DeltaNet | Advance recurrent state on a 64-token grid. Bound each verification chain to 16 rows. | `srt/layers/attention/linear/gdn_det_grid.py`, `gdn_incr.py` |
| Sampling | Select greedy rows from raw logits with first-index tie breaking. Use the request seed, absolute position and candidate index for sampled draws. | `srt/layers/sampler.py`, `det_nucleus.py`, `det_gumbel.py` |
| Speculation | Verify each proposal with the target sampler. Acceptance rate, concurrency and device utilization determine the throughput effect. | `srt/speculative/eagle_utils.py`, `dflash_worker_v2.py` |
| GPU launch order | Disable programmatic dependent launch (PDL) for preset paths. Synchronize streams and collective participants explicitly. | `kernels/jit/utils/arch.py` and `srt/batch_invariant_ops/tree_ar_cuda.py` |

The release enables the four-cell tree by default in both tiers. Section 4.3 of the paper describes enabling the grid for TP invariance. In peer-memory reductions each producer fences its writes before publishing the per-block flag. When peer access is unavailable the group gathers rank contributions and performs the same local tree sum.

## Family

Family uses BF16 tensor cores, fixed reduction shapes and NVIDIA special functions. The plan records where products and sums are fused. Seeded sampling with a filter uses the stable descending rank of a candidate. Unfiltered rows retain the token-ID column order even in mixed batches.

## XV

- **Linear layers.** The GPU implementation in `xa_bal8.py` scales 128-element blocks by powers of two and splits the integer values into three signed digits. Eight INT8 products contribute to an exact block sum. The lowest-digit pair is omitted. Round the block once to FP32 and accumulate in increasing K order. Eligible pre-sliced dense weights use the 2^-64 block threshold. Routed expert weights follow their separately registered exponent path.
- **Special functions.** `xv_math.py` defines exp, log, reciprocal square root and related operations with explicit rounding. Fixed-point accumulation keeps reductions independent of lane width. `xv_kernels.py` uses this arithmetic for normalization, activations, rotary embeddings and log-softmax.
- **Sampling.** Top-p compares the mass before a candidate against a threshold in units of 2^-40. A threshold of one retains all real vocabulary entries. XV uses the original token ID for the draw. The GPU scoring step uses FP64 logarithms and the host builds rotary tables. Record library versions alongside results.
- **TPU extension.** [JAX and Pallas](../tpu/README.md) implement the XV arithmetic on v6e. Integer products, explicit rounding steps and fixed-point sums keep the target math consistent across chip counts. The TPU path implements greedy and seeded temperature/top-p decoding.

## Presets

Set `SGLANG_DET_PRESET=family` or `SGLANG_DET_PRESET=xv` before importing SGLang. The [preset module](../engine/overlay/sglang/_det_preset.py) rejects conflicting individual settings. XV forces `SGLANG_USE_AITER=0` in ROCm images. Server startup reports the effective settings. Use the [verification matrix](VERIFICATION.md) to choose a reference.
