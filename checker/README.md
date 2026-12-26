# SamePath conformance checker

The checker pairs a numerical specification with a CPU reference and tests for graph structure, generated instructions, launch settings and output bits. Each report lists the covered inputs, findings and counts. See [Design](DESIGN.md), [Results](RESULTS.md) and the [regression matrix](faults/MATRIX.md).

## Start on CPU

Use Linux, Python 3.10 or newer, NumPy and a C++17 compiler with OpenMP. From this directory run

```bash
python -m pip install -e '.[test]'
samepath-check all --require plan archive faults
python -m pytest
```

The wheel includes the plan, registry, CPU reference sources, two sample archives and paired regression fixtures. `all` runs the checks with available inputs and lists optional checks separately. Use `--require` to turn missing inputs into a CI failure. The module entry point is `python -m samepath_spec`.

## Check the GPU build

Build the [engine](../engine/README.md) first. Choose the TP size used for the run.

```bash
samepath-check all --engine ../engine/build --gpus 1 --tier xv --require source early-launch
samepath-check source ../engine/build --gpus 4 --tier family
samepath-check early-launch ../engine/build --all
```

The Family and XV checks match code fingerprints, registered launch sites, numerical operations and preset conditions. `early-launch` checks both tiers for programmatic dependent launch (PDL). `--all` lists gated branches and their conditions. For PTX or SASS inspection supply complete listings via `--binaries`. Use `--env NAME=VALUE` to evaluate a proposed switch change offline. The serving presets reject conflicting arithmetic settings.

The registry describes text-only BF16 workloads with fixed weights, the PyTorch sampler, single-chain speculation and the [deployment assumptions](samepath_spec/registry/sglang.json). The full source profile includes AOT sources. The wheel profile accounts for upstream packaging differences. Record dependency versions and pair static checks with deployment output comparisons.

## Select a check

| Command | Input and result |
| --- | --- |
| `plan --validate` | Check schemas, operator references and step definitions |
| `graph MODEL_DIR --layers all` | Check operation coverage and connections in a full-depth Hugging Face text target graph |
| `source ENGINE --tier xv --gpus 1` | Compare source identities, registered calls, reachability and reduction order |
| `early-launch ENGINE` | Inspect PDL switches, launch attributes and library defaults |
| `binary FILES --tier xv` | Inspect instruction classes, fusion and precision changes |
| `runtime LOG --tier family` | Compare observed launches with the registered model, architecture and tier |
| `bits op FILES` | Compare recorded operator outputs with CPU reference bits |
| `bits response A B --require-all` | Check both request sets and every token/log-probability pair |
| `bits accuracy` | Measure numerical distance on shared prefixes against an independent reference |
| `replay` | Recompute selected XV answers from weights on the CPU |
| `faults` | Check paired regression samples against expected rule IDs |

### Graph and binary inputs

```bash
python -m pip install -e '.[graph]'
samepath-check graph "$HOME/models/Qwen3-8B" --layers all
workdir="$(mktemp -d)"
python tools/compile_on_cpu.py ../engine/build --tier xv --gpu sm100 --cache "$workdir/kernels"
samepath-check binary "$workdir/kernels" --tier xv
```

The graph uses the model configuration and pinned Transformers version. The default `--layers kinds` selects representative layers. Run the compile helper in the engine environment. It covers selected Triton products, norms, activations, softmax and routing. For a deployment, collect the corresponding server build artifacts.

```bash
python tools/current_builds.py "$TRITON_CACHE_DIR" --tier xv --like ../engine/build > builds.txt
samepath-check binary @builds.txt --tier xv
```

Use complete compilation directories. PTX, SASS, AMD assembly and optimized HLO provide different levels of detail. AMD code objects require llvm-objdump. Output comparisons exercise operand order, indexing and runtime behavior.

### Response comparison and replay

```bash
samepath-check replay --weights "$HOME/models/Qwen3-8B" \
  --answers ../verify/answers/qwen3-8b.xv.json --prompts ../verify/prompts/qwen3-8b.json \
  --ids greedy/gsm8k_0,sampled/gsm8k_0 --tokens 128
```

Use `bits response` with `--require-all` for release comparisons. Include prompt content or hashes on both sides. For live HTTP generation use [verify/check.py](../verify/README.md). The CPU reference covers XV and selected Family operations. Set `NUMPY_MADVISE_HUGEPAGE=0` to compare replay performance under memory pressure.

### Runtime recording

Use the SGLang environment with Python 3.11+.

```bash
workdir="$(mktemp -d)"
export SAMEPATH_RECORD="$workdir/run.json"
export PYTHONPATH="$PWD/../engine/build:$PWD"
export SGLANG_DET_PRESET=xv
python tools/record_server.py --model-path Qwen/Qwen3-8B --port 30000 \
  --enable-deterministic-inference --attention-backend triton --dtype bfloat16
```

Send a request, then stop the server and run the following in the same shell.

```bash
samepath-check runtime "$SAMEPATH_RECORD" --tier xv --gpus 1 --engine ../engine/build
```

The recorder observes Python-visible launches. The report lists kernels with registry-only evidence in one summary. Device traces complement this record for library-internal operations.

## Contributing a kernel

1. Define its ordered arithmetic and rounding steps in `samepath_spec/plan/ops.d/`. Version numerical changes.
2. Run `samepath-check source ENGINE --tier xv --propose`. Classify each site and document the supporting condition in the registry.
3. Inspect the source diff and update selected fingerprints with `--accept FILE:FUNCTION`.
4. Generate operator cases with `samepath-check bits gen DIR --op OP`, then compare the recorded outputs using `bits op`.
5. Check compiled code, PDL settings, launch logs and complete responses on each supported configuration.
6. Add paired regression fixtures as needed. Run `samepath-check faults --write` in a source checkout to regenerate the matrix.

Integration tests use `SAMEPATH_ENGINE`, `SAMEPATH_ENGINE_PYTHON`, `SAMEPATH_REPLAY`, `SAMEPATH_CONFIG_DIRS`, `SAMEPATH_GPU_OPS`, `SAMEPATH_TRITON_PYTHON`, `SAMEPATH_TRITON_SOURCE`, `SAMEPATH_TPU_PROGRAMS` and model-specific input variables. Use `pytest -rs` to inspect fixture requirements.
