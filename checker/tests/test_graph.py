"""Graph coverage and mutation checks for the bundled model configurations. No weights, no GPU, real layer sizes."""
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from torch import nn
from torch.nn import functional as F
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.qwen3 import modeling_qwen3
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

from samepath_spec import plan
from samepath_spec.check import graph
from test_graph_configs import CONFIGS

HERE = "test_graph.py"


# ------------------------------------------------------------------------------------------------------- model fixtures

@pytest.fixture(scope="module", params=sorted(CONFIGS))
def full(request):
    return request.param, graph.check(CONFIGS[request.param], layers="kinds", decode=True)


def test_model_is_covered(full):
    name, r = full
    assert r["findings"] == [] and r["ok"]
    assert r["covered"] == r["stats"]["need_an_owner"] > 100
    assert {op["phase"] for op in r["plan_graph"]["ops"]} == {"prefill", "decode"}


def test_every_kind_of_layer_is_there(full):
    name, r = full
    want = set(CONFIGS[name].get("layer_types", ["full_attention"]))
    assert {op["layer_type"] for op in r["plan_graph"]["ops"]} - {None} == want


def test_plan_graph_is_connected(full):
    """Operands are earlier operators; every operator but the output is used by another one, or keeps state for the next call."""
    _, r = full
    used = set()
    for op in r["plan_graph"]["ops"]:
        for p in op["parts"]:
            for s in (s for v in p["inputs"].values() for s in v if isinstance(s, int)):
                assert s < op["id"]
                used.add(s)
    last = [op["op"] for op in r["plan_graph"]["ops"] if op["id"] not in used]
    assert set(last) <= {"softcap" if "gemma" in r["plan_graph"]["model_type"] else "lm_head"} and len(last) == 2


def test_attention_operands_of_qwen3():
    """Layer 0 of Qwen3-8B, read from the plan graph alone."""
    r = graph.check(CONFIGS["qwen3-8b"], layers=1, decode=False)
    ops = {op["id"]: op for op in r["plan_graph"]["ops"]}
    att = next(op for op in ops.values() if op["op"] == "attention")["parts"][0]
    assert [ops[i]["op"] for i in att["inputs"]["q"] + att["inputs"]["k"]] == ["qk_norm_rope"] * 2
    assert ops[att["inputs"]["v"][0]]["parts"][0]["weights"]["weight"] == "model.layers.0.self_attn.v_proj.weight"
    assert att["attributes"]["scale"] == 128 ** -0.5


def test_rules_and_plan_name_each_other():
    r = graph.check(CONFIGS["qwen3-8b"], layers=1, decode=False, plan=plan)
    assert [f for f in r["findings"] if f["rule"] == "plan"] == []


def test_two_chunks_and_a_long_prompt():
    r = graph.check(CONFIGS["qwen3.6-35b-a3b"], layers="kinds", decode=True, tokens=70)
    assert r["ok"], r["findings"]
    assert "gdn_recurrence/chunk64" in r["stats"]["forms"] and "gdn_recurrence/step" in r["stats"]["forms"]


def test_the_two_forms_of_the_recurrence_agree():
    """The pattern for the chunked form is a function in graph.py. It must compute what the token-by-token form computes."""
    torch.manual_seed(0)
    q, k, v = (F.normalize(torch.randn(1, 4, 150, 16), dim=-1) for _ in range(3))
    beta, decay, state = torch.rand(1, 4, 150), -torch.rand(1, 4, 150), torch.randn(1, 4, 16, 16)
    (y1, s1), (y2, s2) = graph.gdn_step(q, k, v, beta, decay, state), graph.gdn_chunk(q, k, v, beta, decay, state)
    assert torch.allclose(y1, y2, atol=1e-5) and torch.allclose(s1, s2, atol=1e-5)
    assert not torch.equal(y1, y2)       # and not bit for bit: this is why the form is part of the report


# ------------------------------------------------------------------------------------------------ changes that must be refused

def run(change, config="qwen3-8b", layers=2, decode=False, **build):
    model = graph.build(CONFIGS[config], layers, **build)
    change(model.module)
    return graph.analyse(model, decode=decode)


def patch(module, new):
    """Replace module.forward by new(old_forward, *inputs)."""
    old = module.forward
    module.forward = lambda *a, **k: new(old, *a, **k)


def refused(r, rule, module, text):
    """There is an error of this rule, in this module, and its location or message contains `text`."""
    hits = [f for f in r["findings"] if f["rule"] == rule and f["where"].split(" | ")[0] == module and text in f["where"] + " " + f["what"]]
    assert hits and not r["ok"], r["findings"]
    return hits


def only_in(r, *modules):
    """Nothing else is blamed: all other errors are in the same modules or are counts of operators."""
    assert {f["where"].split(" | ")[0] for f in r["findings"] if f["rule"] != "profile"} <= set(modules), r["findings"]


MLP, ATTN = "model.layers.1.mlp", "model.layers.1.self_attn"


def test_layernorm_instead_of_rmsnorm():
    def change(m):
        m.model.layers[1].post_attention_layernorm = nn.LayerNorm(4096, dtype=torch.bfloat16, device="meta")
    r = run(change)
    refused(r, "unclaimed", "model.layers.1.post_attention_layernorm", "layer_norm")
    only_in(r, "model.layers.1.post_attention_layernorm", "model.layers.1.post_attention_layernorm.weight", "model.layers.1.post_attention_layernorm.bias")


@pytest.mark.parametrize("act, rule, text", [
    (nn.ReLU(), "unclaimed", "relu"), (nn.Tanh(), "unclaimed", "tanh"),
    (nn.GELU(), "gelu_gate", "activation is gelu_none"), (nn.GELU(approximate="tanh"), "gelu_gate", "activation is gelu_tanh")])
def test_other_activation(act, rule, text):
    r = run(lambda m: setattr(m.model.layers[1].mlp, "act_fn", act))
    refused(r, rule, MLP + ".act_fn" if rule == "unclaimed" else MLP, text)
    only_in(r, MLP, MLP + ".act_fn")


@pytest.mark.parametrize("name, new", [
    ("sum", lambda f, x: f(x) + torch.sum(x, -1, keepdim=True)),
    ("einsum", lambda f, x: f(x) + torch.einsum("bti,bti->bt", x, x)[..., None]),
    ("logsumexp", lambda f, x: f(x) + torch.logsumexp(x, -1, keepdim=True)),
    ("mul", lambda f, x: f(x) * 1.0000001),
    ("add", lambda f, x: f(x) + 0.0),                                   # turns -0.0 into 0.0
    ("cast", lambda f, x: f(x).float().to(torch.bfloat16)),             # harmless here, but an unregistered rounding operation
    ("rand_like", lambda f, x: f(x) + torch.rand_like(x)),
    ("where", lambda f, x: torch.where(x > 0, f(x), 0.0)),
    ("sort", lambda f, x: f(x).sort(-1)[0]),
    ("cumsum", lambda f, x: f(x).cumsum(1)),
])
def test_extra_operation(name, new):
    r = run(lambda m: patch(m.model.layers[1].mlp, new))
    hits = refused(r, "unclaimed", MLP, name)
    assert all(HERE in h["where"] for h in hits)                        # the source line is the line of the change
    only_in(r, MLP)


def test_random_integers():
    r = run(lambda m: patch(m.model.embed_tokens, lambda f, x: f(x + torch.randint(0, 2, x.shape, device=x.device))))
    refused(r, "unclaimed", "model.embed_tokens", "randint")


def bad_attention(axis=-1, extra=1.0, dtype=torch.float32, swap=False, leak=False):
    def forward(module, q, k, v, mask, scaling, dropout=0.0, **_):
        n = module.num_key_value_groups
        k, v = modeling_qwen3.repeat_kv(k, n), modeling_qwen3.repeat_kv(v, n)
        k, v = (v, k) if swap else (k, v)
        s = torch.matmul(q, k.transpose(2, 3)) * scaling + mask
        s = s * extra
        p = F.softmax(s, dim=axis, dtype=dtype).to(q.dtype)
        y = torch.matmul(p, v)
        y = y[..., :1] + p[..., :1] if leak else y
        return y.expand(*q.shape).transpose(1, 2).contiguous(), p
    return forward


def test_softmax_axis(monkeypatch):
    monkeypatch.setattr(modeling_qwen3, "eager_attention_forward", bad_attention(axis=-2))
    r = run(lambda m: None)
    refused(r, "attention_core", ATTN, "softmax over dimension -2")
    only_in(r, ATTN, "model.layers.0.self_attn")


def test_softmax_dtype(monkeypatch):
    monkeypatch.setattr(modeling_qwen3, "eager_attention_forward", bad_attention(dtype=torch.float64))
    refused(run(lambda m: None), "unclaimed", ATTN, "softmax")


def test_factor_inside_the_attention(monkeypatch):
    monkeypatch.setattr(modeling_qwen3, "eager_attention_forward", bad_attention(extra=1.0000001))
    r = run(lambda m: None)
    refused(r, "unclaimed", ATTN, "mul(tensor, 1.0000001)")
    only_in(r, ATTN, "model.layers.0.self_attn")


def test_the_copy_of_the_attention_in_this_file_passes(monkeypatch):
    """The three tests above fail for the change, not for the copy."""
    monkeypatch.setattr(modeling_qwen3, "eager_attention_forward", bad_attention())
    assert run(lambda m: None)["ok"]


def test_attention_operands_swapped(monkeypatch):
    monkeypatch.setattr(modeling_qwen3, "eager_attention_forward", bad_attention(swap=True))
    refused(run(lambda m: None), "attention_core", ATTN, "operand k of the attention does not come from the k projection")


def test_attention_weights_used_elsewhere(monkeypatch):
    """The plan's attention does not produce the probabilities, so consumers must use the registered outputs."""
    monkeypatch.setattr(modeling_qwen3, "eager_attention_forward", bad_attention(leak=True))
    r = run(lambda m: None)
    assert not r["ok"]
    assert any(f["rule"] in ("inner_value_used", "unclaimed") and ATTN in f["where"] and HERE in f["where"] for f in r["findings"])


@pytest.mark.parametrize("change, text", [
    (lambda mask: None, "no causal mask"), (lambda mask: mask.transpose(2, 3), "the mask is not 0 for the visible keys"),
    (lambda mask: mask * 0.5, "mul(tensor, 0.5)"), (lambda mask: mask[:, :, :, :1].expand(mask.shape), "the mask is not 0")])
def test_mask(monkeypatch, change, text):
    good = modeling_qwen3.eager_attention_forward

    def forward(module, q, k, v, mask, scaling, **kw):
        return good(module, q, k, v, change(mask), scaling, **kw)
    monkeypatch.setattr(modeling_qwen3, "eager_attention_forward", forward)
    r = run(lambda m: None)
    assert any(text in f["what"] and "self_attn" in f["where"] for f in r["findings"]), r["findings"]


def test_positions():
    def shifted(f, x, position_ids):
        return f(x, position_ids + 1)
    r = run(lambda m: patch(m.model.rotary_emb, shifted), decode=True, layers=1)
    assert len(refused(r, "rope_table", "model.rotary_emb", "expected 5 tokens from 0 on")) == 1
    refused(r, "rope_table", "model.rotary_emb", "expected 1 tokens from 5 on")


def test_scaled_dot_product_attention():
    r = run(lambda m: None, attn="sdpa")
    refused(r, "unclaimed", ATTN, "scaled_dot_product_attention")


def test_extra_bias():
    def change(m):
        m.model.layers[1].self_attn.q_proj = nn.Linear(4096, 4096, bias=True, dtype=torch.bfloat16, device="meta")
    refused(run(change), "linear_call", ATTN + ".q_proj", "comes with a bias")


def test_q_and_k_norm_swapped():
    def change(m):
        a = m.model.layers[1].self_attn
        q, k = a.q_norm.forward, a.k_norm.forward
        a.q_norm.forward, a.k_norm.forward = k, q
    refused(run(change), "qk_norm_pattern", ATTN + ".q_norm", "k_norm.weight is applied to the q projection")


def test_cos_and_sin_swapped(monkeypatch):
    old = modeling_qwen3.apply_rotary_pos_emb
    monkeypatch.setattr(modeling_qwen3, "apply_rotary_pos_emb", lambda q, k, cos, sin: old(q, k, sin, cos))
    refused(run(lambda m: None), "rope_apply", ATTN, "x must be multiplied by cos")


def test_rotary_frequencies():
    model = graph.build(CONFIGS["qwen3-8b"], 1)
    model.buffers["model.rotary_emb.inv_freq"][3] *= 1.001
    refused(graph.analyse(model, decode=False), "rope_table", "model.rotary_emb", "is not theta^(-2i/d)")


def test_eps():
    r = run(lambda m: setattr(m.model.layers[1].input_layernorm, "variance_epsilon", 1e-5))
    refused(r, "rmsnorm_pattern", "model.layers.1.input_layernorm", "eps is 1e-05")
    only_in(r, "model.layers.1.input_layernorm")


def test_missing_norm():
    r = run(lambda m: setattr(m.model.layers[1], "input_layernorm", nn.Identity()))
    refused(r, "profile", "model.layers.1", "1 x rmsnorm, the engine runs 2")


def test_missing_residual(monkeypatch):
    def forward(self, hidden_states, **k):
        h = self.self_attn(hidden_states=self.input_layernorm(hidden_states), **k)[0]
        return h + self.mlp(self.post_attention_layernorm(h))
    monkeypatch.setattr(modeling_qwen3.Qwen3DecoderLayer, "forward", forward)
    refused(run(lambda m: None), "profile", "model.layers.1", "1 x residual_add, the engine runs 2")


def test_weight_not_used():
    r = run(lambda m: patch(m.model.layers[1].mlp, lambda f, x: x))
    refused(r, "weight_not_used", MLP + ".up_proj.weight", "no operator reads")


def test_heads_replaced_by_zeros():
    """Only moves and constants, no arithmetic: four heads are cut off and filled up with zeros."""
    def new(f, x):
        y = f(x)
        return torch.cat([y[..., :-512], torch.zeros_like(y[..., -512:])], -1)
    r = run(lambda m: patch(m.model.layers[1].self_attn.q_proj, new))
    assert not r["ok"] and any("layers.1.self_attn" in f["where"] for f in r["findings"]), r["findings"]


def test_write_to_a_buffer():
    def change(m):
        m.model.layers[1].mlp.register_buffer("seen", torch.zeros((), device="meta"))

        def new(f, x):
            m.model.layers[1].mlp.seen.add_(1)
            return f(x)
        patch(m.model.layers[1].mlp, new)
    r = run(change)
    assert any(f["rule"] == "mutation" and "mlp.seen" in f["where"] for f in r["findings"]), r["findings"]


def test_control_flow():
    def new(f, x):
        return torch.cond(x.sum() > 0, lambda y: y + y, lambda y: y - y, (f(x),))
    r = run(lambda m: patch(m.model.layers[1].mlp, new))
    refused(r, "unknown_operation", MLP, "cond")


def test_python_branch_on_a_value():
    r = run(lambda m: patch(m.model.layers[1].mlp, lambda f, x: f(x) if x.max() > 0 else x))
    assert not r["ok"] and r["findings"][0]["rule"] == "export_failed"


def test_opaque_operator():
    """The default MoE code of transformers calls one opaque operator for all experts."""
    r = run(lambda m: None, "qwen3.6-35b-a3b", 1, experts="grouped_mm")
    refused(r, "unclaimed", "model.layers.0.mlp.experts", "_grouped_mm")


@torch.library.custom_op("samepath_test::twice", mutates_args=())
def twice(x: torch.Tensor) -> torch.Tensor:
    return x + x


@twice.register_fake
def _(x):
    return torch.empty_like(x)


def test_custom_operator():
    r = run(lambda m: patch(m.model.layers[1].mlp, lambda f, x: twice(f(x))))
    refused(r, "unknown_operation", MLP, "samepath_test.twice")


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_other_weight_dtype(dtype):
    r = graph.check(dict(CONFIGS["qwen3-8b"], dtype=dtype), layers=1, decode=False)
    refused(r, "profile", "config", f"weights in torch.{dtype}")


def test_unknown_model_type():
    model = graph.build(CONFIGS["qwen3-8b"], 1)
    model.config.model_type = "qwen9"
    refused(graph.analyse(model, decode=False), "profile", "config", "no profile for model type 'qwen9'")


# ---- the hybrid and the Gemma model

GDN = "model.layers.0.linear_attn"


@pytest.mark.parametrize("name", ["torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"])
def test_change_inside_the_recurrence(monkeypatch, name):
    """One sum of the recurrence gets another factor."""
    old = getattr(modeling_qwen3_5_moe, name)

    def new(query, key, value, g, beta, **k):
        return old(query, key, value * 1.0000001, g=g, beta=beta, **k)
    monkeypatch.setattr(modeling_qwen3_5_moe, name, new)
    r = run(lambda m: None, "qwen3.6-35b-a3b", 4, decode=True)         # the cache of transformers needs an attention layer (layer 3)
    refused(r, "unclaimed", GDN, "mul(tensor, 1.0000001)")


def test_recurrence_of_another_formula(monkeypatch):
    """The same signature and shapes, the step form where the chunk form is expected, with one sign changed."""
    def new(query, key, value, g, beta, initial_state=None, output_final_state=False, **_):
        q, k, v, beta, g = (x.transpose(1, 2).float() for x in (query.repeat_interleave(2, 2), key.repeat_interleave(2, 2), value, beta, g))
        state = initial_state if initial_state is not None else torch.zeros(1, 32, 128, 128, device=q.device)
        y, state = graph.gdn_step(q, k, v, beta, -g, state)
        return y.transpose(1, 2).to(query.dtype), state if output_final_state else None
    monkeypatch.setattr(modeling_qwen3_5_moe, "torch_chunk_gated_delta_rule", new)
    r = run(lambda m: None, "qwen3.6-35b-a3b", 1)
    assert not r["ok"] and any(f["rule"] == "unclaimed" and f["where"].startswith(GDN) for f in r["findings"])


def test_l2norm_eps(monkeypatch):
    monkeypatch.setattr(modeling_qwen3_5_moe, "l2norm", lambda x, dim=-1, eps=0: x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + 1e-5))
    refused(run(lambda m: None, "qwen3.6-35b-a3b", 1), "gdn_recurrence", GDN, "got eps 1e-05")


def test_router_without_renormalization():
    def change(model):
        router = model.model.layers[0].mlp.gate

        def omit_normalization(x):
            logits = F.linear(x.reshape(-1, router.hidden_dim), router.weight)
            values, ids = torch.topk(F.softmax(logits, dtype=torch.float, dim=-1), router.top_k, dim=-1)
            return logits, values.to(logits.dtype), ids

        router.forward = omit_normalization

    r = run(change, "qwen3.6-35b-a3b", 1)
    refused(r, "unclaimed", "model.layers.0.mlp.gate", "topk")


def test_shared_expert_without_its_gate():
    def change(m):
        patch(m.model.layers[0].mlp.shared_expert_gate, lambda f, x: x[..., :1])
    r = run(change, "qwen3.6-35b-a3b", 1)
    assert not r["ok"] and any("shared_expert_gate" in f["where"] or f["where"].startswith("model.layers.0.mlp") for f in r["findings"])


def test_gemma_embedding_scale():
    model = graph.build(CONFIGS["gemma-4-26b-a4b"], 1)
    model.buffers["model.embed_tokens.embed_scale"].fill_(1.0)
    refused(graph.analyse(model, decode=False), "embedding_lookup", "model.embed_tokens", "is not sqrt(hidden_size)")


def test_gemma_norm_with_square_root(monkeypatch):
    """x / sqrt(m) instead of x * m^-0.5."""
    monkeypatch.setattr(modeling_gemma4.Gemma4RMSNorm, "_norm", lambda self, x: x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))
    refused(run(lambda m: None, "gemma-4-26b-a4b", 1), "unclaimed", "model.layers.0.input_layernorm", "sqrt")


def test_gemma_without_softcap():
    config = dict(CONFIGS["gemma-4-26b-a4b"], final_logit_softcapping=None)
    refused(graph.check(config, layers=1, decode=False), "profile", "outside the layers", "0 x softcap")


# ------------------------------------------------------------------------------------------------------------ command line

def test_command_line(tmp_path, capsys):
    import json
    config = dict(CONFIGS["qwen3-8b"], num_hidden_layers=1)
    (tmp_path / "config.json").write_text(json.dumps(config))
    code = graph.main([str(tmp_path), "--md", "--prefill-only", "--json", str(tmp_path / "out.json")])
    text = capsys.readouterr().out
    assert code == 0, text
    assert "| linear |  | 7 |" in text
    assert json.loads((tmp_path / "out.json").read_text())[0]["plan_graph"]["ops"][0]["op"] == "embed"
    (tmp_path / "config.json").write_text(json.dumps(dict(config, attention_bias=True)))
    assert graph.main([str(tmp_path), "--prefill-only"]) == 1
