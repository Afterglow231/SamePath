# Release notes

## v0.1.0

### Serving

- Two numerical presets on SGLang 0.5.21. Family uses BF16 tensor cores on NVIDIA Hopper and Blackwell. XV spans four NVIDIA generations and AMD CDNA3.
- Google Cloud TPU v6e batch generation extends XV to Qwen3-8B and Gemma-4-26B-A4B through JAX and Pallas.
- Fixed attention segments, a 64-token recurrent grid and a four-cell reduction tree keep arithmetic order independent of execution layout.
- Greedy and seeded sampling share selection rules across standalone decoding, mixed batches and single-chain speculative verification.

### Numerical and runtime safeguards

- Greedy rows select the first maximum from raw logits. Aligned vocabulary rows and fixed-point top-p thresholds preserve request-local behavior.
- Eligible pre-sliced XA dense weight blocks below 2^-64 map to zero. Gated DeltaNet uses exact row selection and bounded speculative scratch buffers.
- TP workers agree on the reduction path before initializing peer memory. Each block publishes its own quarter-relative writes after a system fence.
- GPU presets pin launch order, disable PDL and validate parallelism, dtype and sampling settings before use.
- TPU generation validates requests and BF16 checkpoints, includes output width in compilation keys and resolves long top-p candidate searches with exact prefix selection.

### Installation and verification

- The installer validates the overlay, upstream files and build target before publishing the package atomically.
- Four GPU reference archives include token IDs, FP32 log-probabilities, sampling settings and content digests.
- The checker ships the operator plan, C++ CPU reference, source registry and paired regression fixtures in one package.
