# Verify a running GPU server

Use the same checkpoint, tokenizer, tier and software stack as the workload you are comparing. From the repository root, run the following with a server listening on port 30000.

```bash
python -m pip install aiohttp
python verify/check.py --model qwen3-8b --tier xv --url http://127.0.0.1:30000 --soak 60
```

The client requires a single successful response, a length stop, the requested token count, identical output IDs and per-token metadata IDs, and finite FP32 log-probabilities. It checks each returned token and all four bytes of each probability against the reference. An empty comparison, a malformed response or a difference returns a nonzero exit code.

## Bundled regression workloads

| Model | Family | XV |
| --- | --- | --- |
| Qwen3-8B | [192 responses](answers/qwen3-8b.family.json) | [192 responses](answers/qwen3-8b.xv.json) |
| Qwen3.6-35B-A3B | [192 responses](answers/qwen3.6-35b-a3b.family.json) | [192 responses](answers/qwen3.6-35b-a3b.xv.json) |

Each model uses 32 GSM8K and 32 HumanEval prompts stored as token IDs. The archives contain 512 generated tokens per answer with EOS ignored. These GPU regression workloads use different prompt selections and sampling parameters from [Table 3 of the paper](../docs/VERIFICATION.md).

| Mode | Sampling rule |
| --- | --- |
| greedy | Temperature 0 or top_k 1 with temperature 1.5 |
| sampled | Temperature 0.6 and top_p 0.95 |
| plain | Temperature 0.6 and full vocabulary |

Sampled and plain requests use `crc32(utf8(prompt_id)) & 0x7fffffff`. Each mode runs all 64 prompts at concurrency 64, then the first 16 at concurrency 8, then the first 8 at concurrency 1. The fixed pass totals **264 comparisons**. The soak phase compares prefixes of 1, 3, 17, 60 or 200 tokens alongside background traffic. Use `--seed` to select the client workload RNG seed.

## Archive format and recording

Each archive stores model, tier, answer groups and metadata. Log-probabilities are Base64-encoded little-endian FP32 bytes. The metadata binds prompt IDs, inputs and answer payloads to SHA-256 digests of compact, sorted-key JSON. The bundled archives preserve historical payloads. Null provenance fields indicate that the original recording did not include a device, checkpoint revision or TP value.

To record a new workload, supply `prompts/MODEL.json` as a list of unique `[name, [token IDs]]` pairs. This example assumes the pinned Qwen3-8B revision on a single H200 running XV. Set the flags to the actual recording environment.

```bash
python verify/check.py --model qwen3-8b --tier xv --record qwen8b-h200 \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --build "$(git rev-parse HEAD)" --device H200 --tp 1
python verify/check.py --model qwen3-8b --tier xv --archive verify/recordings/qwen8b-h200.json
```

The recorder covers every prompt in all three modes and publishes the validated file in `verify/recordings/` with exclusive creation. Compare the new recording on another configuration before adopting it as a baseline.
