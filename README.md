<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-banner-dark.svg">
    <img src="assets/hero-banner.svg" width="100%" alt="SamePath — Bit-identical deterministic LLM inference across NVIDIA, AMD, and Google Cloud TPU.">
  </picture>
</p>

<h3 align="center">SamePath: Full-Stack Deterministic LLM Inference Across NVIDIA, AMD, and TPU</h3>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=plastic" alt="License: Apache 2.0" height="22"></a>
  <a href="https://arxiv.org/abs/2612.11575"><img src="https://img.shields.io/badge/arXiv-2612.11575-b31b1b?style=plastic" alt="arXiv: 2612.11575" height="22"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.1.0-green?style=plastic" alt="Release: v0.1.0" height="22"></a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> · <a href="#architecture">Architecture</a> · <a href="#results">Results</a> · <a href="#roadmap">Roadmap</a> ·
  <a href="#quick-start">Quick Start</a> · <a href="#verification">Verification</a> ·
  <a href="#supported-configurations">Support</a> · <a href="#repository-layout">Layout</a> · <a href="#citation">Citation</a>
</p>

**SamePath** is a full-stack **deterministic LLM inference** engine (built on SGLang `0.5.21` plus a JAX/Pallas Cloud TPU extension) that produces bit-identical token IDs and FP32 log-probabilities across batch shapes, decoding strategies, tensor-parallel ranks, GPU generations, and accelerator vendors. Fix the BF16 checkpoint, prompt tokens, sampling parameters, and seed; within a tier, every request executes the exact same logical arithmetic.

## Highlights

- **Bit-Exact Speculative Decoding & Serving Optimizations** — Supports **EAGLE-3**, **MTP**, and **DFlash** speculative decoding alongside dynamic batching, prefix caching, and multi-GPU tensor parallelism (`TP 1/2/4`) with zero output drift. Unlike standard batch-invariant deterministic modes where speculation alters sampled outputs or multi-GPU execution breaks batch invariance, SamePath treats runtime optimizations as pure speedups.
- **Cross-Generation & Cross-Vendor Hardware Parity** — Exact `8×INT8` BF16-digit matrix products, fixed-order K-grid and all-reduce schedules, and IEEE-754-only transcendental reductions deliver identical token IDs and FP32 log-probabilities across **NVIDIA** (`A100`, `L40S`, `H100`, `H200`, `B200`, `RTX PRO 6000`), **AMD** (`MI300X`, `MI325X`), and **Google Cloud TPU `v6e`**. On NVIDIA Hopper and Blackwell, the `Family` tier unlocks higher-throughput ordered native BF16 execution.
- **Frozen Numerical Contract & Conformance Checker (`samepath-spec`)** — Decouples logical-coordinate arithmetic from kernel scheduling and ships an executable C++ CPU reference, static source/PDL/binary/graph checker, and fault-injection suite—enabling reproducible LLM evaluation, auditable serving, drift-free kernel optimization, and bit-exact on-policy RL rollouts across heterogeneous fleets.

| Capability | Family | XV (GPU) | XV (TPU Extension) |
| --- | --- | --- | --- |
| **Hardware** | NVIDIA Hopper & Blackwell | NVIDIA Ampere–Blackwell, AMD CDNA3 | Google Cloud TPU v6e |
| **Matrix products** | Ordered native BF16 | Exact 8×INT8 digit products | Exact 8×INT8 digit products (Pallas) |
| **Interface** | SGLang HTTP | SGLang HTTP | Offline batch generation |
| **Decoding** | Greedy, seeded temp, top-k, top-p | Greedy, seeded temp, top-k, top-p | Greedy, seeded temp, top-p |
| **Speculation** | EAGLE-3, MTP, DFlash | EAGLE-3, MTP, DFlash | EAGLE-3, MTP |

> `xv` spans all four NVIDIA generations plus AMD and TPU, and tracked the paper's NVIDIA-only Cross tier within 2% on Qwen3-8B/H100 at low to moderate concurrency ([§6.4, Fig. 5](https://arxiv.org/pdf/2612.11575v1#page=17)), so this release ships `family` and `xv`.

## Architecture

<p align="center">
  <img src="assets/architecture.svg" width="100%" alt="Execution choices vary freely while the 5-layer numerical contract stays frozen, yielding 0-bit drift across token IDs and FP32 log-probabilities.">
</p>

The [numerical contract](docs/TIERS.md) fixes evaluation order and rounding by logical coordinates. Runtimes can freely vary batching, prefix caching, tiling, tensor parallelism, and draft length without changing a single output bit. Select the same tier on both sides of a comparison.

## Results

<p align="center">
  <img src="assets/results.svg" width="100%" alt="Left: base v1 throughput vs. same-GPU default SGLang. Right: bit-exact hardware parity across NVIDIA GPUs, AMD CDNA3, and Google Cloud TPU v6e.">
</p>

`v0.1.0` ships the base [arXiv v1](https://arxiv.org/abs/2612.11575v1) GPU implementation (`family` and `xv`) alongside the Google Cloud TPU `v6e` extension, achieving bit-identical token IDs and FP32 log-probabilities across evaluated GPUs, tensor-parallel sizes (`TP 1/2/4`), speculative paths, and TPU chips. See [docs/VERIFICATION.md](docs/VERIFICATION.md) for detailed workloads and hardware records.

## Roadmap

| Status | Milestone | Highlights |
| :---: | --- | --- |
| ✅ | **`v0.1.0` — Base Release** | Core arXiv v1 `family` and `xv` GPU tiers on SGLang `0.5.21`, conformance checker, and Google Cloud TPU `v6e` extension (`Qwen3-8B`, `Gemma-4-26B-A4B`) |
| ⬜ | **Broader Model Support** | Additional dense, MoE, and hybrid architectures across NVIDIA, AMD, and TPU backends |
| ⬜ | **Full Release** *(~April 2027)* | High-throughput kernel suite, accelerated multi-GPU and speculative paths, and updated end-to-end benchmarks |

## Quick Start

Run commands from the repository root. For a CPU-only check without an accelerator, jump to [Verification](#verification).

### NVIDIA GPUs

Requires Linux, Python 3.12, a C++ compiler, Ninja, NVIDIA drivers, and a CUDA toolkit (`nvcc`). `engine/install.py` stages an isolated copy of SGLang `0.5.21` and leaves the installed package untouched.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install sglang==0.5.21 ninja
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
python engine/install.py
export PYTHONPATH="$PWD/engine/build"
export SGLANG_DET_PRESET=xv
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000 \
  --enable-deterministic-inference --attention-backend triton --dtype bfloat16
```

Set `SGLANG_DET_PRESET=family` on Hopper or Blackwell for native BF16 throughput. First launch compiles kernels (allow several minutes). Lower `--mem-fraction-static` if GPU memory is tight.

### AMD MI300X / MI325X

```bash
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host -p 127.0.0.1:30000:30000 -e ROCR_VISIBLE_DEVICES=0 \
  -v "$PWD:/samepath" -w /samepath lmsysorg/sglang:v0.5.21-rocm720-mi30x \
  bash -lc 'python engine/install.py --target engine/build-rocm &&
  export PYTHONPATH="$PWD/engine/build-rocm" SGLANG_DET_PRESET=xv &&
  python -m sglang.launch_server --model-path Qwen/Qwen3-8B --host 0.0.0.0 --port 30000 \
    --enable-deterministic-inference --attention-backend triton --dtype bfloat16 --tp-size 1'
```

Reuse `engine/build-rocm` on subsequent runs and skip `engine/install.py`. See [engine/README.md](engine/README.md) for speculative decoding commands and build-cache configuration.

### Google Cloud TPU v6e

```bash
python3.12 -m venv .venv-tpu
source .venv-tpu/bin/activate
python -m pip install -r tpu/requirements.txt
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir "$HOME/models/Qwen3-8B"
python tpu/generate.py --model "$HOME/models/Qwen3-8B" --chips 1 \
  --prompts verify/prompts/qwen3-8b.json --out answers.json
python tpu/compare.py answers.json verify/answers/qwen3-8b.xv.json
```

See [tpu/README.md](tpu/README.md) for multi-chip TP (`--chips 2/4`), Gemma-4-26B-A4B, draft weights, and offline AOT compilation.

### Send a GPU Request

Seeded sampling depends on seed and token position (omitted seeds default to `42` on the GPU server):

```bash
curl -fsS http://127.0.0.1:30000/generate -H 'Content-Type: application/json' -d '{
  "text": "The capital of France is", "return_logprob": true,
  "sampling_params": {"temperature": 0.6, "top_p": 0.95, "sampling_seed": 7, "max_new_tokens": 32}
}'
```

## Verification

### Live GPU Server

Match `--tier` to the running preset:

```bash
python -m pip install aiohttp
python verify/check.py --model qwen3-8b --tier xv --soak 60
```

The fixed pass verifies **264 responses** across greedy, top-p sampled, and plain-temperature modes at concurrency `64`, `8`, and `1`; `--soak 60` interleaves prefix checks with random background traffic. See [verify/README.md](verify/README.md).

### CPU Conformance Suite

Requires Linux, Python 3.10+, and `g++`:

```bash
python -m pip install -e './checker[test]'
samepath-check all --require plan archive faults
```

See [checker/README.md](checker/README.md) · [checker/RESULTS.md](checker/RESULTS.md) · [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Supported Configurations

| Model | Family GPU Archive | XV GPU Archive | TPU v6e Extension |
| --- | --- | --- | --- |
| **Qwen3-8B** | 192 responses | 192 responses | 1, 2, or 4 chips |
| **Qwen3.6-35B-A3B** | 192 responses | 192 responses | — |
| **Gemma-4-26B-A4B** | — | — | 4 chips |

*arXiv v1 also evaluates Qwen3.5-4B, Qwen3.8-27B, and DFlash. The bundled GPU regression set ships the two Qwen archives above; the TPU extension uses the Qwen3-8B XV archive and a C++ reference for Gemma 4.*

- **Inputs & weights**: Text inputs with unquantized BF16 checkpoints. GPU presets require `--enable-deterministic-inference` and `--attention-backend triton`.
- **Parallelism**: Homogeneous NVIDIA TP `1`, `2`, or `4`; single-GPU AMD (`--tp-size 1`); pipeline, data, context, and expert parallelism set to `1`.
- **Decoding & speculation**: Single-chain speculation with verification width `1–16` (`--speculative-eagle-topk 1`), `min_p=0`, default penalties, and no logit bias. `xv` runs without sampling-mask output.
- **Reproducibility**: Keep checkpoint revision, tokenizer, software stack, and preset fixed. See [docs/TIERS.md](docs/TIERS.md) and [CHANGELOG.md](CHANGELOG.md).

## Repository Layout

| Path | Description |
| --- | --- |
| [`engine/`](engine/README.md) | SGLang `0.5.21` overlay (89 files), atomic installer, pure-text patch, manifest, and tests |
| [`tpu/`](tpu/README.md) | Google Cloud TPU `v6e` XV extension (JAX/Pallas engine, `xvjax` reference, C arithmetic proofs) |
| [`verify/`](verify/README.md) | Async HTTP verification client, GSM8K/HumanEval prompts, and GPU reference archives |
| [`checker/`](checker/README.md) | Numerics plan, C++ CPU reference, source/PDL/binary/graph checker, and fault suite |
| [`docs/`](docs/README.md) | Numerical tier rules ([`TIERS.md`](docs/TIERS.md)) and hardware validation matrix ([`VERIFICATION.md`](docs/VERIFICATION.md)) |

## Citation

```bibtex
@article{wang2026samepath,
  title   = {{SamePath}: Full-Stack Deterministic {LLM} Inference Across {GPU} Generations and Vendors},
  author  = {Yifei Wang and Jianxing Qin and Hancheng Ye and Qinsi Wang and Tingjun Chen and Hai ``Helen'' Li and Danyang Zhuo and Yiran Chen},
  journal = {arXiv preprint arXiv:2612.11575},
  year    = {2026}
}
```
