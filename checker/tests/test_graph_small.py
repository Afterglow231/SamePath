"""Small models with real numbers: the same model code as the configs in test_graph_configs.py, a few hundred thousand random weights.

They answer two questions that the check itself cannot: does the exported graph compute the bits of a normal call, and does a changed graph
compute other logits (used by test_graph_mutations.py to tell a missed change from a change without any effect)?"""
import logging
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from samepath_spec.check import graph
from test_graph_configs import CONFIGS

logging.getLogger("transformers").setLevel(logging.ERROR)
QWEN = dict(hidden_size=64, head_dim=16, num_attention_heads=4, num_key_value_heads=2, vocab_size=211)
HYBRID = dict(QWEN, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4, linear_num_value_heads=8)
MOE = dict(HYBRID, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=12, num_experts_per_tok=3)
ROPE = dict(CONFIGS["qwen3.6-35b-a3b"]["rope_parameters"], mrope_section=[1, 1, 0])
SMALL = {
    "qwen3-8b": dict(QWEN, intermediate_size=96),
    "qwen3.8-27b": dict(HYBRID, intermediate_size=96, rope_parameters=ROPE),
    "qwen3.6-35b-a3b": dict(MOE, rope_parameters=ROPE),
    "gemma-4-26b-a4b": dict(QWEN, intermediate_size=96, moe_intermediate_size=32, global_head_dim=32, num_global_key_value_heads=1, num_experts=12,
                            top_k_experts=3, sliding_window=4),
}


def config(name, *kinds, **other):
    """The small version of a config, with one layer for each of `kinds`."""
    layers = {"num_hidden_layers": len(kinds), "layer_types": list(kinds)} if "layer_types" in CONFIGS[name] else {"num_hidden_layers": len(kinds) or 2}
    return {**CONFIGS[name], **SMALL[name], **layers, **other}


def random_weights(module, seed=0):
    """Real values for the weights and buffers of a model: matrices around 0, everything else around 1."""
    r = torch.Generator().manual_seed(seed)
    out = {}
    for n, p in [*module.named_parameters(), *module.named_buffers()]:
        if n.endswith("_log"):
            out[n] = (torch.rand(p.shape, generator=r) * 4 - 2).to(p.dtype)
        elif "inv_freq" not in n and "embed_scale" not in n:
            out[n] = (torch.randn(p.shape, generator=r) * 0.3 if p.dim() > 1 else torch.rand(p.shape, generator=r) * 0.5 + 0.75).to(p.dtype)
    return out


def prompt(tokens, seed=1):
    return torch.randint(0, 200, (1, tokens), generator=torch.Generator().manual_seed(seed)), torch.tensor([[5]])


def run_graph(ep, model, weights, ids):
    """Execute the exported graph, as it is now, on real numbers."""
    sig = ep.graph_signature
    names = {**sig.inputs_to_parameters, **sig.inputs_to_buffers}
    values = {**{n: b for n, b in model.buffers.items()}, **weights}
    given = iter(ids)
    args = [values[names[n.name].removeprefix("lm.")] if n.name in names else
            ep.constants[sig.inputs_to_lifted_tensor_constants[n.name]].clone() if n.name in sig.inputs_to_lifted_tensor_constants else next(given)
            for n in ep.graph.nodes if n.op == "placeholder"]
    with torch.no_grad():
        return torch.fx.Interpreter(ep.graph_module, graph=ep.graph).run(*args, enable_io_processing=False)


def run_model(source, weights, ids):
    """The same model in a normal call: real parameters on the CPU, nothing exported."""
    from transformers import AutoConfig, AutoModelForCausalLM
    source = dict(source)
    c = AutoConfig.for_model(source.pop("model_type"), **source)
    c._attn_implementation, c._experts_implementation = "eager", "batched_mm"
    module = AutoModelForCausalLM.from_config(c, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for n, p in [*module.named_parameters(), *module.named_buffers()]:
            if n in weights:
                p.copy_(weights[n])
        return (graph._PrefillDecode if len(ids) == 2 else graph._Prefill)(module)(*ids)


def tied(model, weights):
    """The graph may ask for a tied weight under any of its names."""
    first = {id(p): n for n, p in model.module.named_parameters()}
    return {**weights, **{n: weights[first[id(p)]] for n, p in model.module.named_parameters(remove_duplicate=False)}}


KINDS = {"qwen3-8b": (), "gemma-4-26b-a4b": ("sliding_attention", "full_attention")}


@pytest.mark.parametrize("tokens", [3, 7, 70])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_exported_graph_has_the_bits_of_a_normal_call(name, tokens):
    """What the check judges is what runs: transformers takes other branches when it is exported, and the export hides that from it."""
    source = config(name, *KINDS.get(name, ("linear_attention", "full_attention")))
    model = graph.build(source)
    weights, ids = tied(model, random_weights(model.module)), prompt(tokens)
    got = run_graph(graph.export(model, tokens=tokens), model, weights, ids)
    want = run_model(source, weights, ids)
    assert len(got) == len(want) == 2
    for a, b in zip(got, want):
        assert a.isfinite().all() and torch.equal(a.view(torch.int16), b.view(torch.int16))
        assert a.float().std() > 0.1                         # not a comparison of zeros


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_small_models_pass(name):
    r = graph.check(config(name, *KINDS.get(name, ("linear_attention", "full_attention"))))
    assert r["ok"], r["findings"]
