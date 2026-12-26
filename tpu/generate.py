#!/usr/bin/env python3
"""Generate answers with SamePath XV on a TPU and write token ids and log-probabilities to a JSON file.

  python generate.py --model Qwen3-8B --prompts ../verify/prompts/qwen3-8b.json --out answers.json
  python generate.py --model Qwen3-8B --text "Why is the sky blue?"

The model (Qwen3-8B or Gemma-4-26B-A4B) is read from config.json. --reference uses the plain JAX code in xvjax
instead of the engine: Qwen3-8B only, one device of any kind (also a CPU), slow, the same bits.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from samepath_tpu.validation import validate_prompts, validate_options


def arguments(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="directory of the model (safetensors files and config.json)")
    p.add_argument("--prompts", help="JSON file: a list of [id, [token ids]]. The id sets the sampling seed")
    p.add_argument("--limit", type=int, default=0, help="only the first N prompts (0: all)")
    p.add_argument("--chips", type=int, choices=(1, 2, 4), help="default: 1 for Qwen3-8B, 4 for Gemma 4 (always 4)")
    p.add_argument("--slots", type=int, default=64, help="requests that run at the same time")
    p.add_argument("--max-new-tokens", type=int, default=512, help="length of every answer; it does not stop earlier")
    p.add_argument("--temperature", type=float, default=0.0, help="0: greedy")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument(
        "--draft", help="draft model: the .npz of samepath_tpu.eagle3 (Qwen3-8B) or the assistant directory"
    )
    p.add_argument("--draft-tokens", type=int, default=3, help="tokens drafted per step, with --draft (1 to 7)")
    return p


def is_gemma(model):
    kind = json.load(open(os.path.join(model, "config.json")))["model_type"]
    if not (kind.startswith("gemma4") or kind == "qwen3"):
        sys.exit(f"model type {kind!r} is not supported: use Qwen3-8B or Gemma-4-26B-A4B")
    return kind.startswith("gemma4")


def read_prompts(a):
    """[(id, token ids)]"""
    if getattr(a, "text", None):
        from transformers import AutoTokenizer

        chat = [{"role": "user", "content": a.text}]
        ids = AutoTokenizer.from_pretrained(a.model).apply_chat_template(chat, add_generation_prompt=True)
        return validate_prompts([("text", list(ids["input_ids"] if hasattr(ids, "keys") else ids))])
    if not a.prompts:
        sys.exit("give --prompts FILE or --text TEXT")
    prompts = [(name, ids) for name, ids in json.load(open(a.prompts))]
    validate_prompts(prompts)
    if a.limit < 0:
        raise ValueError("--limit must be nonnegative")
    return prompts[: a.limit] if a.limit else prompts


def settings(a):
    """the arguments of Engine.generate"""
    k = a.draft_tokens if a.draft else 0
    validate_options(a.max_new_tokens, a.temperature, a.top_p, a.slots, k)
    if a.draft and not 1 <= k <= 7:
        sys.exit("--draft-tokens must be between 1 and 7")
    return dict(maxnew=a.max_new_tokens, T=a.temperature, top_p=a.top_p, slots=a.slots, k=k)


def make_engine(a):
    import jax

    from samepath_tpu import eagle3, engine, gemma4, gemma4_mtp, qwen3

    gemma = is_gemma(a.model)
    chips = a.chips or (4 if gemma else 1)
    if gemma and chips != 4:
        sys.exit("Gemma-4-26B-A4B needs --chips 4")
    if len(jax.devices()) < chips:
        sys.exit(f"{chips} chips needed, {len(jax.devices())} {jax.devices()[0].platform} devices found")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:chips]), ("tp",)) if chips > 1 else None
    model, draft = (gemma4, gemma4_mtp) if gemma else (qwen3, eagle3)
    cfg, weights = model.load(a.model, mesh=mesh)
    D = draft.load(a.draft) if a.draft else None
    return engine.Engine(cfg, weights, model.tables(), D, mesh, model, gemma4_mtp if gemma and D else None)


def reference(a, prompts):
    """the same answers from xvjax, one device, no draft"""
    import jax

    jax.config.update("jax_enable_x64", True)
    from samepath_tpu import qwen3
    from xvjax import gen, model

    if is_gemma(a.model):
        sys.exit("--reference supports Qwen3-8B only")
    weights, table, out = model.Weights(a.model), jax.numpy.asarray(qwen3.tables()), {}
    for i in range(0, len(prompts), a.slots):
        out.update(gen.generate(weights, table, prompts[i : i + a.slots], a.max_new_tokens, a.temperature, a.top_p))
    return out


def main():
    p = arguments(__doc__)
    p.add_argument("--text", help="one question instead of --prompts (needs the package transformers)")
    p.add_argument("--reference", action="store_true", help="use xvjax instead of the engine")
    p.add_argument("--cache", default="~/.cache/samepath_tpu", help="directory for compiled programs; '' for none")
    p.add_argument("--out", help="JSON file for the answers")
    a = p.parse_args()
    prompts = read_prompts(a)
    settings(a)
    if a.reference and (a.draft or (a.chips or 1) != 1):
        p.error("--reference uses one chip without a draft")
    import jax

    if a.cache:
        jax.config.update("jax_compilation_cache_dir", os.path.expanduser(a.cache))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1)
    start = time.time()
    if a.reference:
        results = reference(a, prompts)
    else:
        engine = make_engine(a)
        print(f"weights loaded in {time.time() - start:.0f} s", flush=True)
        results, stats = engine.generate(prompts, **settings(a))
        print(json.dumps(stats), flush=True)
    print(f"{len(results)} answers of {a.max_new_tokens} tokens", flush=True)
    if a.text:
        from transformers import AutoTokenizer

        print(AutoTokenizer.from_pretrained(a.model).decode(results["text"]["output_ids"]))
    if a.out:
        head = dict(temperature=a.temperature, top_p=a.top_p, max_new_tokens=a.max_new_tokens)
        with open(a.out, "w") as f:
            json.dump({**head, "results": {name: results[name] for name, _ in prompts}}, f)


if __name__ == "__main__":
    main()
