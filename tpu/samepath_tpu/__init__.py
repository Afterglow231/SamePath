"""SamePath XV on Google Cloud TPU v6e: Qwen3-8B on 1, 2 or 4 chips and Gemma-4-26B-A4B on 4 chips.

The same prompts, seeds and settings give the same token ids and the same fp32 bits of every log-probability as
SamePath XV on a GPU. They do not depend on the number of chips, the number of slots, the order of the requests, or
the draft model.

Where to start: engine.Engine.generate, then qwen3.forward. The package xvjax holds the same arithmetic in short,
plain JAX.

  engine            slots, prefill schedule, decoding loop, speculative decoding, sampling check
  qwen3, gemma4     the two models: loading, caches, one step through all layers
  eagle3            EAGLE-3 draft for Qwen3-8B
  gemma4_mtp        draft for Gemma 4 (the published assistant model)
  gemm              matrix product (Pallas kernel)
  attention_slot    attention for few slots: one cache row per slot (Pallas kernel)
  attention_wide    attention for many slots: a register holds many slots (Pallas kernel)
  moe               the experts of Gemma 4 (Pallas kernel)
  glue              runs a chain of row-wise functions as one Pallas kernel
  ops, gemma4_ops   norms, activations, rotary embedding, sampling, routing
  fmath, fmath_ext  fp32 functions without FMA

Words used in the comments
  RN(x)     x rounded to fp32, nearest even; bf16(x): the same for bf16
  K block   128 consecutive input columns of a matrix product
  xv_f      the function f as SamePath XV defines it, see xvjax/xvmath.py
  cell      a quarter of the K blocks, with its own rounding
  slot      the place of a running request in the caches
  unit      16 consecutive prompt tokens of one slot
  group     rows or slots that a kernel handles together
  lane      one of the 128 columns of a TPU vector register (8 x 128 values of 32 bits)
"""
