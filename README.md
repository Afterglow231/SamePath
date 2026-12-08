<div align="center">
  <h1>SamePath</h1>
  <p><b>Full-stack deterministic LLM inference across GPU generations and vendors</b></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
    <a href="https://arxiv.org/abs/2612.11575"><img src="https://img.shields.io/badge/arXiv-2612.11575-b31b1b.svg" alt="arXiv:2612.11575"></a>
  </p>
</div>

> [!NOTE]
> **Code Release Status**: We are currently finishing code cleanup and packaging for our SGLang v0.5.21 fork (~17,900 lines across Python, Triton, CUDA, HIP, and CuTe DSL). The full source code, kernels, and check-gate verification scripts will be released in this repository within **~2 weeks**. Feel free to **Star** or **Watch** this repository to be notified upon release.

<p align="center">
  <img src="assets/overview.png" alt="SamePath Architecture Overview" width="95%" />
</p>

## Overview

**SamePath** is a deterministic LLM serving system that delivers bit-identical token IDs and FP32 log-probabilities for unmodified BF16 checkpoints across both runtime features and heterogeneous GPUs (NVIDIA Ampere, Ada, Hopper, Blackwell, and AMD CDNA3). It enforces a single logical-coordinate numerics plan across all five layers of the serving stack, exposes three progressive tiers of hardware trust (`Family`, `Cross`, and `XV`), and validates every execution variant with multi-level check gates.

| Tier | Hardware Reach | Trusted Silicon Operations |
| :--- | :--- | :--- |
| **`Family`** | NVIDIA Hopper & Blackwell (`H100`, `H200`, `B200`, `RTX PRO 6000`) | Native BF16 matrix units, NVIDIA SFUs & warp reductions, IEEE-754 |
| **`Cross`** | Four NVIDIA generations (`A100`, `L40S`, `H100`, `H200`, `B200`, `RTX PRO 6000`) | Exact `int8` matrix products, NVIDIA SFUs & warp reductions, IEEE-754 |
| **`XV`** | NVIDIA & AMD (`A100`–`B200`, `RTX PRO 6000`, `MI325X`, `MI300X`) | Exact `int8` matrix products & IEEE-754 basic arithmetic only |

## Headline Results

- **100% Bit-Exactness Across 8 GPUs and 4 Models**: **13,881 / 13,881** cross-GPU response comparisons produce bit-identical token IDs and FP32 log-probabilities across 8 GPU models (6 NVIDIA GPUs + AMD MI325X and MI300X) and 4 unmodified BF16 models (`Qwen3-8B`, `Qwen3.5-4B`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B`) under dynamic batching, prefix caching, tensor parallelism (`TP=2, 4`), top-$k$/top-$p$ sampling, and speculative decoding (MTP, EAGLE-3, DFlash).
- **4,096-Token Cross-Vendor Parity**: On all **1,819** MATH-500 and GSM8K problems (up to 4,096 generated tokens), default SGLang reproduces **0 / 1,819** responses between NVIDIA H200 and AMD MI325X, whereas `XV` reproduces **1,819 / 1,819** Qwen3.5-4B responses across MI325X, H200, and B200 with zero benchmark flips and no measurable accuracy degradation.
- **High Deterministic Throughput**:
  - *Without speculation*: retains **60–81%** of default throughput within a GPU family (`Family`) and up to **55%** across vendors (`XV`), outperforming SGLang's same-GPU deterministic mode on H100 Qwen3-8B by **1.84–2.60×** (`Family`) and **1.33–2.03×** (`XV`, $c \le 32$), and retaining **64%** of default throughput on B200 (vs. 35% for vLLM's batch-invariant mode).
  - *With bit-identical speculative decoding ($c=8$)*: lifts throughput to **99–128%** of non-speculative default under `Family` on H100 and **69–112%** under `XV` across NVIDIA H100 and AMD MI300X, surpassing SGLang's non-speculative deterministic mode on every tested model across both vendors.

## Citation

If you find SamePath useful in your research, please cite our paper:

```bibtex
@article{wang2026samepath,
  title   = {{SamePath}: Full-Stack Deterministic {LLM} Inference Across {GPU} Generations and Vendors},
  author  = {Yifei Wang and Jianxing Qin and Hancheng Ye and Qinsi Wang and Tingjun Chen and Hai ``Helen'' Li and Danyang Zhuo and Yiran Chen},
  journal = {arXiv preprint arXiv:2612.11575},
  year    = {2026}
}
```
