# SamePath XV on Google Cloud TPU v6e

This extension brings SamePath XV to Cloud TPU v6e with JAX and Pallas. It runs offline batches and returns token IDs and FP32 log-probabilities. The [arXiv v1 GPU study](https://arxiv.org/abs/2612.11575v1) covers NVIDIA and AMD. TPU and Gemma 4 results are separate extension workloads.

| Model | Chips | Draft model for speculative decoding |
| :--- | :--- | :--- |
| Qwen3-8B | 1, 2 or 4 | EAGLE-3 |
| Gemma-4-26B-A4B | 4 | the published Gemma 4 assistant |

## Requirements

| | Version we used |
| :--- | :--- |
| Machine | Cloud TPU VM `v6e-1` (Qwen3-8B on one chip) or `v6e-4`, runtime `v2-alpha-tpuv6e` |
| Python | 3.12 |
| JAX | `jax[tpu]==0.12.1` |
| libtpu | 0.0.53.3 |
| Others | see [requirements.txt](requirements.txt) |

After upgrading JAX or libtpu, repeat the [device checks](#check-your-tpu).

## Install

Run all commands of this page in this directory.

```bash
python3.12 -m venv ~/samepath-tpu && source ~/samepath-tpu/bin/activate
pip install -r requirements.txt
```

## Weights

```bash
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir ~/models/Qwen3-8B
```

Optional: the EAGLE-3 draft model for Qwen3-8B. The second command converts it and needs `torch` (a CPU build is enough).

```bash
hf download Tengyunw/qwen3_8b_eagle3 --revision 2a1059d51f622b8cad7d7d72840153ffea5488a0 --local-dir ~/models/qwen3-8b-eagle3
python -m samepath_tpu.eagle3 ~/models/qwen3-8b-eagle3 ~/models/qwen3-8b-eagle3.npz
```

Gemma-4-26B-A4B and its draft model. You may have to accept the licence of the model on Hugging Face first.

```bash
hf download google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --local-dir ~/models/gemma-4-26B-A4B-it
hf download google/gemma-4-26B-A4B-it-assistant --revision 6e5aaaf4c42b98394530b8fda2e95cadd65c151c \
    --local-dir ~/models/gemma-4-26B-A4B-it-assistant
```

## Generate answers

```bash
python generate.py --model ~/models/Qwen3-8B --prompts ../verify/prompts/qwen3-8b.json --out answers.json
```

The first run compiles for several minutes. The programs are kept in `~/.cache/samepath_tpu`.

| Option | Meaning |
| :--- | :--- |
| `--chips 4` | number of chips; the default is 1 for Qwen3-8B and 4 for Gemma |
| `--temperature 0.6 --top-p 0.95` | sampling; the default is greedy |
| `--draft FILE --draft-tokens 3` | speculative decoding with 1 to 7 tokens per step: the `.npz` file for Qwen3-8B, the assistant directory for Gemma |
| `--slots 8` | requests that run together, default 64 |
| `--max-new-tokens 512` | length of every answer |
| `--text "..."` | one question instead of a prompt file (needs `transformers`) |
| `--reference` | evaluate Qwen3-8B with the plain JAX reference on CPU or TPU |

A prompt file is a JSON list of `[id, [token ids]]`. The sampling seed of a request is `crc32(id) & 0x7fffffff`.
The output is `{"results": {id: {"output_ids": [...], "logprob": [...]}}}` and the settings.

## Compare with the reference answers

```bash
python compare.py answers.json ../verify/answers/qwen3-8b.xv.json
```

The script compares every token id and the 32 bits of every log-probability. It prints the first difference of each prompt.
The exit status is 0 if everything is equal. It also compares two files of `generate.py`, for example with and without a draft
model.

For Gemma 4, use the C++ reference with the matching checkpoint and `g++` to recompute token log-probabilities and verify greedy token choices. Sampled runs use the supplied sequence for conditional scoring. This example compares the first prompt.

```bash
python tests/reference/gemma4_reference.py ~/models/gemma-4-26B-A4B-it answers.json prompts.json 1
```

## Check your TPU

```bash
python tests/tpu/check_rounding.py
python tests/tpu/check_answers.py --model ~/models/Qwen3-8B --prompts ../verify/prompts/qwen3-8b.json \
    --reference ../verify/answers/qwen3-8b.xv.json --draft ~/models/qwen3-8b-eagle3.npz
```

`check_rounding.py` compares the scalar functions and the row-wise operators on the TPU with the CPU of the same machine. It finds
a compiler that drops a rounding step. `check_answers.py` generates the reference answers greedily and sampled, with 64, 8 and 1
slots, with and without the draft model.

## Tests without a TPU

These tests run the TPU kernels in the Pallas interpreter on a CPU. You need `pytest`, `g++` and a CPU with FMA. Without a TPU,
install `jax==0.12.1` instead of `jax[tpu]==0.12.1`.

```bash
pytest tests/cpu -m "not slow"       # several minutes on 12 cores
pytest tests/cpu                     # also the prefill steps of the attention kernel
make -C tests/proofs check           # scalar domains and sampled GEMM terms
QWEN3_8B=~/models/Qwen3-8B QWEN3_8B_EAGLE3=~/models/qwen3-8b-eagle3.npz pytest tests/weights/test_qwen3.py
GEMMA4_26B=~/models/gemma-4-26B-A4B-it GEMMA4_26B_ASSISTANT=~/models/gemma-4-26B-A4B-it-assistant pytest tests/weights/test_gemma4_weights.py
```

| Directory | What it compares |
| :--- | :--- |
| `tests/cpu` | operators and kernels with stored GPU results (`tests/data/gpu_bits.npz`, random inputs), with `xvjax` and with the C++ reference |
| `tests/weights` | the engine with real weights on 1, 2 and 4 simulated chips. The simulation uses the C++ reference for large kernels |
| `tests/reference` | the C++ reference: the operators of the GPU engine, written with `fmaf` |
| `tests/proofs` | FMA emulation against fused evaluation over documented exhaustive domains and sampled matrix products |
| `tests/tpu` | scripts that need a TPU |

## How it works

The GPU engine uses exact int8 products and the IEEE 754 operations add, multiply and fused multiply-add (FMA). A TPU has no FMA
that JAX can reach, and it computes with fp32 or bf16. The TPU engine gets the same bits in three ways.

1. Matrix products split each bf16 weight and input into signed 8-bit digits. The products and their sums are exact integers, and
   the roundings to fp32 are at the same places as on the GPU.
2. Scalar functions such as `exp2`, division and SiLU are rewritten without FMA. The scalar checks cover the domains in `tests/proofs`.
3. Every sum has a fixed order that does not depend on the batch, the chips or the cache layout.

Start with `xvjax/`: it has the same arithmetic in about 1,000 lines of plain JAX. Then read `samepath_tpu/__init__.py`, which
lists the modules of the engine and the words used in the comments.

| Path | Content |
| :--- | :--- |
| `samepath_tpu/` | the engine: Pallas kernels, the two models, the draft models, the decoding loop |
| `xvjax/` | the readable reference for Qwen3-8B |
| `generate.py`, `compare.py` | command line tools |
| `compile_offline.py` | optional: compiles the programs for 2 or 4 chips on a machine without a TPU (it needs `jax[tpu]`) |

| Environment variable | Meaning |
| :--- | :--- |
| `XV_AOT` | directory with the programs of `compile_offline.py`. They are Python pickles: use only your own files |
| `XV_FENCE` | 1: optimization barriers after every rounding. The engine does not need them on a TPU (default 0). CPU runs need them |
| `XV_INTERPRET` | 1: run the kernels in the Pallas interpreter, for tests on a CPU |
| `XV_REDO` | 1: run every step of 64 or more rows again with the exact form of the matrix product, for tests |

## Validation

The v6e extension workload matched the corresponding GPU XV answers across **81 configurations**. The table summarizes the settings represented in these runs. Typical runs generated 512 tokens per answer at 64, 8 or 1 active slots, using greedy decoding or temperature 0.6 and top-p 0.95.

| Model | Chips | Draft tokens |
| :--- | :--- | :--- |
| Qwen3-8B | 1, 2, 4 | 0, 2, 3, 5; on one chip also 1 |
| Qwen3-8B, prompts of 1,024 and 2,048 tokens, 256 new tokens | 1 | 0, 3 |
| Gemma-4-26B-A4B | 4 | 0, 1, 2, 3, 5, 7 |

The long-prompt workload used 256 generated tokens. The [release tests](../checker/RESULTS.md) cover the JAX CPU interpreter, the C++ reference, fixed-point sampling, cache signatures and input validation. Run the two hardware checks above to validate the installed TPU stack.

## Generation contract

- Supply unique nonempty string IDs and nonempty sequences of valid token IDs. A checkpoint must use BF16 storage and match the architecture in the table.
- Qwen3-8B supports up to 8,160 total tokens. Gemma 4 uses four chips and a maximum of 1,024 total tokens. Both limits include generated tokens.
- The offline generator fills available slots and produces exactly `--max-new-tokens` per prompt, including any EOS tokens. Each request receives its own prefill state.
- Set temperature to zero for greedy decoding. For sampled requests, `--top-p 1` keeps the complete vocabulary. Smaller values use the fixed-point prefix rule. The sampler switches to an exact threshold search for unresolved rows and verifies low-margin scores on the host in FP64.
- Compiled programs are keyed by model, chip count, runtime versions and input and output shapes. Use AOT files produced by a trusted build in your environment.
