"""Input and checkpoint contracts shared by the TPU engine and JAX reference."""

import math
from numbers import Integral


def validate_prompts(prompts, vocab_size=None):
    if not prompts:
        raise ValueError("provide at least one prompt")
    seen = set()
    for key, tokens in prompts:
        name = key
        if isinstance(key, tuple):
            name, seed = key
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("explicit sampling seeds must fit uint32")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"expected a unique nonempty prompt ID, got {name!r}")
        seen.add(name)
        if not len(tokens) or any(isinstance(t, bool) or not isinstance(t, Integral) or
                                  not 0 <= t < (vocab_size or 2**31) for t in tokens):
            raise ValueError(f"{name}: expected a nonempty sequence of vocabulary IDs")
    return prompts


def validate_options(maxnew, T, top_p, slots, k):
    if type(maxnew) is not int or maxnew < 1 or (slots is not None and (type(slots) is not int or slots < 1)):
        raise ValueError("maxnew and slots must be positive integers")
    if not math.isfinite(T) or T < 0 or not 0 < top_p <= 1:
        raise ValueError("expected finite temperature >= 0 and 0 < top_p <= 1")
    if type(k) is not int or not 0 <= k <= 7:
        raise ValueError("draft width must be between 0 and 7")


def program_shape(batch, length, k, maxnew):
    """Include output width even when successive inputs share a padded cache length."""
    return batch, length, k, maxnew + k + 1


def validate_model(cfg, gemma=False):
    common = dict(num_key_value_heads=8, rms_norm_eps=1e-6)
    if gemma:
        common.update(hidden_size=2816, num_hidden_layers=30, num_attention_heads=16, head_dim=256,
                      global_head_dim=512, num_experts=128, moe_intermediate_size=704, sliding_window=1024,
                      vocab_size=262144, intermediate_size=2112, top_k_experts=8,
                      layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 5)
        rope = cfg.get("rope_parameters", {})
        if (rope.get("full_attention", {}).get("rope_theta") != 1000000
                or rope.get("sliding_attention", {}).get("rope_theta") != 10000):
            raise ValueError("expected Gemma 4 full and sliding RoPE tables")
    else:
        common.update(model_type="qwen3", hidden_size=4096, num_hidden_layers=36, num_attention_heads=32,
                      head_dim=128, vocab_size=151936, intermediate_size=12288)
        if cfg.get("rope_theta", (cfg.get("rope_parameters") or {}).get("rope_theta")) != 1000000 or cfg.get("rope_scaling"):
            raise ValueError("expected Qwen3-8B RoPE settings")
    for key, value in common.items():
        if cfg.get(key) != value:
            raise ValueError(f"checkpoint requires {key}={value}, got {cfg.get(key)}")
    if cfg.get("quantization_config"):
        raise ValueError("expected an unquantized BF16 checkpoint")


def bf16_weight(handle, name):
    import ml_dtypes

    dtype = handle.get_slice(name).get_dtype()
    if dtype != "BF16":
        raise ValueError(f"{name}: expected BF16 safetensors data, got {dtype}")
    value = handle.get_tensor(name)
    if value.dtype == ml_dtypes.bfloat16:
        return value
    if value.dtype.name != "uint16":
        raise ValueError(f"{name}: unexpected BF16 storage {value.dtype}")
    return value.view(ml_dtypes.bfloat16)
