"""The configs that tests/test_graph.py checks, copied from the config.json files of the released models (text part, only the keys that
shape the model). With SAMEPATH_CONFIG_DIRS set to the model directories (separated by ":"), the test below compares them with the files."""
import json
import os
from pathlib import Path

QWEN3_8B = {"attention_bias": False,
 "attention_dropout": 0.0,
 "head_dim": 128,
 "hidden_act": "silu",
 "hidden_size": 4096,
 "intermediate_size": 12288,
 "max_position_embeddings": 40960,
 "model_type": "qwen3",
 "num_attention_heads": 32,
 "num_hidden_layers": 36,
 "num_key_value_heads": 8,
 "rms_norm_eps": 1e-06,
 "rope_theta": 1000000,
 "tie_word_embeddings": False,
 "torch_dtype": "bfloat16",
 "vocab_size": 151936}

GEMMA4_26B = {"attention_bias": False,
 "attention_dropout": 0.0,
 "attention_k_eq_v": True,
 "dtype": "bfloat16",
 "enable_moe_block": True,
 "final_logit_softcapping": 30.0,
 "global_head_dim": 512,
 "head_dim": 256,
 "hidden_activation": "gelu_pytorch_tanh",
 "hidden_size": 2816,
 "hidden_size_per_layer_input": 0,
 "intermediate_size": 2112,
 "max_position_embeddings": 262144,
 "model_type": "gemma4_text",
 "moe_intermediate_size": 704,
 "num_attention_heads": 16,
 "num_experts": 128,
 "num_global_key_value_heads": 2,
 "num_hidden_layers": 30,
 "num_key_value_heads": 8,
 "num_kv_shared_layers": 0,
 "rms_norm_eps": 1e-06,
 "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                     "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
 "sliding_window": 1024,
 "tie_word_embeddings": True,
 "top_k_experts": 8,
 "use_bidirectional_attention": "vision",
 "use_double_wide_mlp": False,
 "vocab_size": 262144,
 "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 5}

QWEN36_35B = {"attention_bias": False,
 "attention_dropout": 0.0,
 "attn_output_gate": True,
 "dtype": "bfloat16",
 "full_attention_interval": 4,
 "head_dim": 256,
 "hidden_act": "silu",
 "hidden_size": 2048,
 "linear_conv_kernel_dim": 4,
 "linear_key_head_dim": 128,
 "linear_num_key_heads": 16,
 "linear_num_value_heads": 32,
 "linear_value_head_dim": 128,
 "max_position_embeddings": 262144,
 "model_type": "qwen3_5_moe_text",
 "moe_intermediate_size": 512,
 "num_attention_heads": 16,
 "num_experts": 256,
 "num_experts_per_tok": 8,
 "num_hidden_layers": 40,
 "num_key_value_heads": 2,
 "partial_rotary_factor": 0.25,
 "rms_norm_eps": 1e-06,
 "rope_parameters": {"mrope_interleaved": True,
                     "mrope_section": [11, 11, 10],
                     "partial_rotary_factor": 0.25,
                     "rope_theta": 10000000,
                     "rope_type": "default"},
 "shared_expert_intermediate_size": 512,
 "tie_word_embeddings": False,
 "vocab_size": 248320,
 "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10}

QWEN38_27B = {"attention_bias": False,
 "attention_dropout": 0.0,
 "attn_output_gate": True,
 "dtype": "bfloat16",
 "full_attention_interval": 4,
 "head_dim": 256,
 "hidden_act": "silu",
 "hidden_size": 5120,
 "intermediate_size": 17408,
 "linear_conv_kernel_dim": 4,
 "linear_key_head_dim": 128,
 "linear_num_key_heads": 16,
 "linear_num_value_heads": 48,
 "linear_value_head_dim": 128,
 "max_position_embeddings": 262144,
 "model_type": "qwen3_5_text",
 "num_attention_heads": 24,
 "num_hidden_layers": 64,
 "num_key_value_heads": 4,
 "partial_rotary_factor": 0.25,
 "rms_norm_eps": 1e-06,
 "rope_parameters": {"mrope_interleaved": True,
                     "mrope_section": [11, 11, 10],
                     "partial_rotary_factor": 0.25,
                     "rope_theta": 10000000,
                     "rope_type": "default"},
 "tie_word_embeddings": False,
 "vocab_size": 248320,
 "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16}

CONFIGS = {"qwen3-8b": QWEN3_8B, "qwen3.8-27b": QWEN38_27B, "qwen3.6-35b-a3b": QWEN36_35B, "gemma-4-26b-a4b": GEMMA4_26B}


def test_configs_equal_the_files():
    import pytest
    dirs = [d for d in os.environ.get("SAMEPATH_CONFIG_DIRS", "").split(":") if d]
    if not dirs:
        pytest.skip("SAMEPATH_CONFIG_DIRS is not set")
    by_type = {c["model_type"]: c for c in CONFIGS.values()}
    for d in dirs:
        have = json.loads((Path(d) / "config.json").read_text())
        have = have.get("text_config", have)
        want = by_type[have["model_type"]]
        assert {k: have.get(k) for k in want} == want
