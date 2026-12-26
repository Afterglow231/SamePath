# Verification matrix

A response matches when every token ID and the 32 bits of every FP32 log-probability agree. Keep the checkpoint, prompt tokens, sampling parameters, seed, numerical tier and software stack fixed. This page separates the published GPU evaluation, the GPU regression workloads, and TPU extension measurements.

## Published GPU evaluation

[arXiv v1, Table 3(a)](https://arxiv.org/pdf/2612.11575v1#page=14) reports **13,881 matches in 13,881 comparisons**. The paper counts repeated runs and comparisons with different device kernels. Its total includes 1,128 comparisons in the paper’s intermediate NVIDIA configuration in addition to the two tiers shown here.

| Paper tier | A100 | L40S | H100 | H200 | B200 | RTX PRO 6000 | MI300X | MI325X | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Family | — | — | Reference | 128 | 256 | 32 | — | — | 416/416 |
| XV | 168 | 64 | 1,792 | 6,142 | 3,531 | 192 | 448 | Reference | 12,337/12,337 |

The four BF16 models were Qwen3-8B, Qwen3.5-4B, Qwen3.8-27B and Qwen3.6-35B-A3B. The standard workload used 16 prompts with four seeds each, or eight prompts with four seeds each for the two larger models. It generated 512 tokens at temperature 1.0. Qwen3-8B used GSM8K and HumanEval, and the other models used MATH. The separate evaluation pool contained 1,819 problems with up to 4,096 generated tokens. See §6.1 for sampling parameters.

The [results figure](../assets/results.svg) shows arXiv v1 throughput retained against same-GPU default SGLang without speculation (Figure 4 and Figure 5(a)), alongside the hardware parity matrix from Table 3 and the TPU v6e extension. At H100 Qwen3-8B concurrency 8, Family reaches 907 output tokens/s (72.9% of 1,244 default; 2.6× vs. 348 SGLang deterministic) and XV reaches 642 (51.6% of default; 1.8× vs. SGLang deterministic).

## GPU regression environment

| Component | NVIDIA | AMD |
| --- | --- | --- |
| SGLang | 0.5.21, sglang-kernel 0.4.7 | `lmsysorg/sglang:v0.5.21-rocm720-mi30x` |
| PyTorch | 2.13.0+cu130 | Image build |
| Triton | 3.7.1 | Image build |
| Compiler | CUDA toolkit 13.1, CuTe DSL 4.6.2 | Image hipcc |
| Driver | 580.196.07 | ROCm host driver |

## Hardware regression records

The measurements below describe the GPU and TPU builds used to establish the regression workloads. Results for the packaged sources are listed separately in [checker results](../checker/RESULTS.md). Use [the client](../verify/README.md) to measure a deployment with its own revision and toolchain.

### Single H200

Each fixed pass has 264 comparisons. Greedy, sampled and plain requests use 64, 16 and 8 prompts at concurrency 64, 8 and 1, with 512 generated tokens per answer. Random mixes use 1–64 concurrent requests and compare prefixes of 1, 3, 17, 60 or 200 tokens. Background requests contribute load only.

| Tier | Model | Draft | Fixed matches | Random matches |
| --- | --- | --- | ---: | ---: |
| Family | Qwen3-8B | Off | 264/264 | 323/323 |
| Family | Qwen3-8B | EAGLE-3 | 264/264 | 1,045/1,045 |
| Family | Qwen3.6-35B-A3B | Off | 264/264 | 253/253 |
| Family | Qwen3.6-35B-A3B | MTP | 264/264 | 656/656 |
| XV | Qwen3-8B | Off | 264/264 | 286/286 |
| XV | Qwen3-8B | EAGLE-3 | 264/264 | 656/656 |
| XV | Qwen3.6-35B-A3B | Off | 264/264 | 143/143 |
| XV | Qwen3.6-35B-A3B | MTP | 264/264 | 286/286 |

A separate startup-validation run with Qwen3-8B and EAGLE-3 matched 683/683 XV and 920/920 Family responses. These historical comparisons used the token IDs in the per-token log-probability records. The release client additionally requires equality with the returned output sequence.

### Additional validation

| Platform | Workload | Matches | Unit |
| --- | --- | ---: | --- |
| AMD MI325X | Qwen3-8B and Qwen3.6-35B-A3B, XV with and without speculation | 3,332/3,332 | responses |
| AMD MI325X | Bundled Qwen3-8B XV greedy and top-p set | 128/128 | responses |
| H200, H100, MI325X | Separate Qwen3.6-35B-A3B XV workload with MTP on H200 | 176/176 | responses |
| Single GPU with simulated ranks | Tree reduction | 960/960 | reductions |
| TPU v6e extension | [Qwen3-8B and Gemma-4-26B-A4B](../tpu/README.md#validation) against GPU XV | 81/81 | configurations |

These rows use different denominators and may share workloads. TPU and Gemma results belong to the extension. GPU and TPU hardware records precede the v0.1.0 release safeguards.

## Reproduction

Record the GPU or chip model, device count, driver, compiler, package versions, SamePath commit, model and tokenizer revisions, launch arguments and effective preset. Compare the matching [archive](../verify/README.md), repeat with speculation, and use multiple tensor-parallel sizes on supported hardware. Keep fixed, random-prefix and simulated results in separate rows.
