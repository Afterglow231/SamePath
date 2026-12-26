# GPU engine

SamePath builds an isolated copy of SGLang 0.5.21. The overlay contains **89 files**, comprising **58 modified upstream files** and **31 additions**. The original installation remains available to other environments.

| File | Purpose |
| --- | --- |
| [install.py](install.py) | Check the upstream sources, stage a fresh copy and publish it with an atomic Linux rename |
| [manifest.json](manifest.json) | SHA-256 digests for the overlay, replaced files and selected upstream entry points |
| [overlay/sglang](overlay/sglang) | Complete source files at their installed package paths |
| [changes-to-sglang.patch](changes-to-sglang.patch) | Unified text diff for the 58 modified upstream files. Apply at the root of a clean SGLang v0.5.21 source checkout. The installer also copies the 31 new files from the overlay. |
| [tests](tests) | CPU contract tests and device sampling regressions |

## Build

From the repository root in a fresh Linux environment, follow the [NVIDIA or AMD commands](../README.md#quick-start). Use a new directory for each build. For example, with SGLang already installed, run the following once.

```bash
python engine/install.py --target engine/build-local
export PYTHONPATH="$PWD/engine/build-local"
export SGLANG_DET_PRESET=xv
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000 \
  --enable-deterministic-inference --attention-backend triton --dtype bfloat16
```

Keep the target outside the installed package and overlay. For a rebuild, start a new shell or unset PYTHONPATH first. The installer checks the replacement digests, reserved paths for additions, and selected entry points. Use the [source checker](../checker/README.md) for package-wide code comparisons.

## Native kernels

| Source | Toolchain | Execution path |
| --- | --- | --- |
| `xa_wgmma.py`, `xa_tc05.py` | CUDA toolkit and CuTe DSL | XV on Hopper and datacenter Blackwell |
| `xv_attn_hip.hip` | hipcc or nvcc | XV attention and Gated DeltaNet |
| `xa_bal8_hip.hip` | hipcc | XV matrix products on gfx942 |
| `tree_ar_cuda.py` | nvcc | NVIDIA TP2 and TP4 with symmetric memory |

Activate the Python environment so Ninja is on PATH. Set CUDA_HOME to the toolkit root for CUDA extensions. The HIP compiler lookup uses HIPCC, ROCM_HOME or ROCM_PATH, then PATH. Native artifacts use a per-user cache below XDG_CACHE_HOME or the default user cache. The build key includes source, target options, tool versions and the PyTorch ABI. A custom cache directory must be owned by the user with mode 0700. Use the same environment on every rank.

## Speculative decoding

With the GPU build on PYTHONPATH, choose one server command. EAGLE-3, MTP (`NEXTN`), and DFlash (`--speculative-algorithm DFLASH`, block size `<= 16`) all verify proposals with the target sampler.

```bash
SGLANG_DET_PRESET=xv python -m sglang.launch_server --model-path Qwen/Qwen3-8B \
  --enable-deterministic-inference --attention-backend triton --dtype bfloat16 \
  --port 30000 --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path Tengyunw/qwen3_8b_eagle3 \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
```

```bash
SGLANG_DET_PRESET=xv python -m sglang.launch_server --model-path Qwen/Qwen3.6-35B-A3B \
  --enable-deterministic-inference --attention-backend triton --dtype bfloat16 \
  --port 30000 --speculative-algorithm NEXTN \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
```

## Tests

Run the CPU tests with pytest, torch and msgspec installed. Run the device suite with the built package on PYTHONPATH.

```bash
python -m pytest engine/tests/test_release.py
python engine/tests/test_det_nucleus.py -v
```
