"""Regression tests for operand order, dtype changes, indexing and state dependencies.
Export model layers with realistic dimensions and synthetic inputs."""
import copy
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from torch.nn import functional as F
from transformers.models.gemma4 import modeling_gemma4 as G
from transformers.models.qwen3 import modeling_qwen3 as Q
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M

from samepath_spec.check import graph
from test_graph import ATTN, GDN, MLP, patch, refused, run
from test_graph_configs import CONFIGS

BF, C64 = torch.bfloat16, torch.complex64
QWEN36, GEMMA = "qwen3.6-35b-a3b", "gemma-4-26b-a4b"
GDN_LAYER = dict(config=QWEN36, layers=1)                    # layer 0 is a Gated DeltaNet layer
HYBRID = dict(config=QWEN36, layers=4, decode=True)          # with the step: layer 3 has attention


def into(x, y):
    """`y`, written into a tensor that is a result of an operator: the dtype changes without a cast."""
    z = x.clone()
    z.copy_(y)
    return z


def through(dtype, y):
    """`y`, rounded by a copy into a tensor of another dtype and back."""
    z = torch.zeros(y.shape, dtype=dtype, device=y.device)
    z.copy_(y)
    return into(y, z)


def rolled(x, dim=1):
    n = x.shape[dim]
    return torch.cat([x.narrow(dim, 1, n - 1), x.narrow(dim, 0, 1)], dim)


def exchange(a, b):
    """The modules `a` and `b` do each other's work. Every weight keeps its name."""
    a.forward, b.forward = b.forward, a.forward


def mlp(f):
    return lambda m: patch(m.model.layers[1].mlp, f)


def wired(r, module, text=""):
    return refused(r, "wiring", module, text)


# ------------------------------------------------------------------------------------------------- arithmetic in unusual dtypes

@pytest.mark.parametrize("new", [
    lambda f, x: into(x, f(x).to(C64) + 1e-2),               # 0.03
    lambda f, x: into(x, f(x).to(C64).cumsum(1)),            # 4.7
    lambda f, x: into(x, f(x).to(C64) - x.to(C64)),          # 0.88
])
def test_arithmetic_on_complex_numbers(new):
    r = run(mlp(new))
    refused(r, "unclaimed", MLP, "cast(tensor)")
    refused(r, "unclaimed", MLP, "copy(tensor, tensor)")


def test_a_residual_connection_in_complex_numbers():         # 2.1
    r = run(lambda m: patch(m.model.layers[1], lambda f, h, **k: into(h, f(h, **k).to(C64) + h.to(C64))))
    refused(r, "unclaimed", "model.layers.1", "add(tensor, tensor)")


def test_complex_numbers_in_the_gated_delta_net(monkeypatch):          # 15.7
    old = M.causal_conv1d_fn
    monkeypatch.setattr(M, "causal_conv1d_fn", lambda h, *a, **k: old(into(h, h.to(C64).cumsum(-1)), *a, **k))
    refused(run(lambda m: None, **GDN_LAYER), "unclaimed", GDN, "cumsum")


@pytest.mark.parametrize("dtype", [torch.int8, torch.float16, torch.float64, C64])
def test_only_exact_dtype_changes_are_moves(dtype):
    """bf16 -> fp64 loses nothing, but the way back is an unregistered rounding operation."""
    r = run(mlp(lambda f, x: through(dtype, f(x))))
    refused(r, "unclaimed", MLP, "copy(tensor, tensor)")


def test_slice_assignment_and_concatenation_are_moves_only_in_one_dtype():
    def assign(f, x):
        z = torch.zeros(x.shape, dtype=torch.float16, device=x.device)
        z[..., 1:] = f(x)[..., 1:]
        return into(x, z)
    refused(run(mlp(assign)), "unclaimed", MLP, "copy")
    assert not graph.holds(torch.int8, BF) and not graph.holds(torch.float16, BF) and not graph.holds(C64, BF)
    assert graph.holds(torch.float32, BF) and graph.holds(BF, torch.bool) and not graph.holds(BF, torch.int8)


def test_bits_read_as_another_type():
    refused(run(mlp(lambda f, x: (f(x).view(torch.int16) + 1).view(BF))), "unclaimed", MLP, "view_dtype")


def test_state_rounded_by_a_copy(monkeypatch):               # int8: 13.9, bf16: 0.11
    old = M.torch_recurrent_gated_delta_rule
    monkeypatch.setattr(M, "torch_recurrent_gated_delta_rule",
                        lambda *a, initial_state=None, **k: old(*a, initial_state=through(BF, initial_state), **k))
    refused(run(lambda m: None, **HYBRID), "unclaimed", GDN, "copy(tensor, tensor)")


def test_routing_weights_rounded_by_a_copy():                # 1.28
    def change(m):
        patch(m.model.layers[0].experts, lambda f, h, i, w: f(h, i, through(BF, w)))
    refused(run(change, GEMMA, 1), "unclaimed", "model.layers.0.experts", "copy(tensor, tensor)")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_scores_in_another_dtype(monkeypatch, dtype):        # 0.094
    def forward(module, q, k, v, mask, scaling, dropout=0.0, **_):
        k, v = (Q.repeat_kv(x, module.num_key_value_groups) for x in (k, v))
        s = torch.matmul(q.to(dtype), k.to(dtype).transpose(2, 3)) * scaling + mask
        p = F.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(p, v).transpose(1, 2).contiguous(), p
    monkeypatch.setattr(Q, "eager_attention_forward", forward)
    refused(run(lambda m: None), "attention_core", ATTN, f"is {dtype}, expected torch.bfloat16")


@pytest.mark.parametrize("device, dtype", [("cpu", torch.float16), ("cpu", BF), ("cuda", torch.float16)])
def test_autocast_region(device, dtype):                     # cpu, fp16: 0.03
    """The export inlines the region without its casts, so the graph alone looks unchanged. For "cuda" on a machine without one, torch
    switches the region off; on a server it would be on."""
    def new(f, x):
        with torch.autocast(device, dtype=dtype):
            return f(x).to(x.dtype)
    r = run(mlp(new))
    hits = [f for f in r["findings"] if f["rule"] == "region"]
    assert not r["ok"] and len(hits) == 1 and "wrap_with_autocast" in hits[0]["what"], r["findings"]


def test_no_grad_region_is_harmless():
    def new(f, x):
        with torch.enable_grad():
            return f(x)
    assert run(mlp(new))["ok"]


# ------------------------------------------------------------------------------------------------- token ids and expert numbers

@pytest.mark.parametrize("change", [lambda x: x + 1, lambda x: x - x, lambda x: x.triu(), lambda x: rolled(x), lambda x: x[:, :1].expand(x.shape)])
def test_token_ids(change):                                  # 7.8
    wired(run(lambda m: patch(m.model.embed_tokens, lambda f, x: f(change(x)))), "model.embed_tokens")


def reversed_ranks(t):
    return torch.cat([t[:, j:j + 1] for j in reversed(range(t.shape[1]))], 1)


@pytest.mark.parametrize("change", [
    lambda w, i: (w, i + 1), lambda w, i: (w, i - i), lambda w, i: (w, i.triu()),
    lambda w, i: (w, i[..., :1].expand(i.shape)),            # every expert is the first one: 11.0
    lambda w, i: (reversed_ranks(w), i),                     # weights of other experts: 15.7
    lambda w, i: (w[:1].expand(w.shape), i),                 # weights of the first token: 11.5
    lambda w, i: (reversed_ranks(w), reversed_ranks(i)),     # the same sum in another order: other bits, not another value
])
def test_expert_numbers_and_weights(change):
    def new(m):
        patch(m.model.layers[0].mlp.gate, lambda f, x: (lambda logits, w, i: (logits, *change(w, i)))(*f(x)))
    r = run(new, **GDN_LAYER)
    assert not r["ok"] and {f["where"].split(" | ")[0] for f in r["findings"]} == {"model.layers.0.mlp.experts"}, r["findings"]


def test_router_reads_other_tokens():                        # 15.7
    wired(run(lambda m: patch(m.model.layers[0].mlp.gate, lambda f, x: f(rolled(x, 0))), **GDN_LAYER), "model.layers.0.mlp.gate")


# ------------------------------------------------------------------------------------------------- what the model returns

@pytest.mark.parametrize("change", [
    lambda y: torch.cat([y[..., :9], torch.zeros_like(y[..., 9:])], -1), lambda y: rolled(y, 2), lambda y: rolled(y), lambda y: torch.zeros_like(y)])
def test_logits_moved_after_the_last_operator(change):       # 5.6, 8.0
    r = run(lambda m: patch(m.lm_head, lambda f, x: change(f(x))))
    assert not r["ok"] and r["findings"][0]["rule"] in ("wiring", "weight_not_used"), r["findings"]


def test_logits_of_the_step_replaced():                      # 5.0
    r = run(lambda m: patch(m.lm_head, lambda f, x: f(x) if x.shape[1] > 1 else torch.zeros_like(f(x))), decode=True)
    hits = [f for f in r["findings"] if f["rule"] == "wiring"]
    assert hits and "decode: the logits are not the complete result" in hits[0]["what"]


def test_logits_rounded_by_a_copy():                         # 1.0
    refused(run(lambda m: patch(m.lm_head, lambda f, x: through(torch.int8, f(x)))), "unclaimed", "lm_head", "copy(tensor, tensor)")


# ------------------------------------------------------------------------------------------------- the step must read the cache

def test_recurrent_state_dropped(monkeypatch):               # 11.4 in the step, 0 in the prefill
    old = M.torch_recurrent_gated_delta_rule
    monkeypatch.setattr(M, "torch_recurrent_gated_delta_rule", lambda *a, initial_state=None, **k: old(*a, initial_state=None, **k))
    r = run(lambda m: None, **HYBRID)
    assert "operand state is made of zeros" in wired(r, GDN)[0]["what"]


def test_convolution_state_dropped(monkeypatch):             # 14.5 in the step
    old = M.causal_conv1d_update
    monkeypatch.setattr(M, "causal_conv1d_update", lambda h, state, *a, **k: old(h, torch.zeros_like(state), *a, **k))
    wired(run(lambda m: None, **HYBRID), GDN, "gdn_conv")


def test_keys_of_the_step_only(monkeypatch):
    """The step attends to its own token only: fewer keys than tokens so far."""
    old = Q.eager_attention_forward
    monkeypatch.setattr(Q, "eager_attention_forward", lambda module, q, k, v, mask, *a, **kw:
                        old(module, q, k[:, :, -q.shape[2]:], v[:, :, -q.shape[2]:], None if mask is None else mask[..., -q.shape[2]:], *a, **kw))
    refused(run(lambda m: None, decode=True), "attention_core", ATTN, "1 keys for 1 tokens after 5")


# ------------------------------------------------------------------------------------------------- rotary embedding

rope = Q.apply_rotary_pos_emb


@pytest.mark.parametrize("new", [
    lambda q, k, c, s: (rope(q, k, c, s)[0], k),             # k not rotated: 2.5
    lambda q, k, c, s: rope(*rope(q, k, c, s), c, s),        # rotated twice: 1.8
    lambda q, k, c, s: (q, k),                               # not at all: 3.4
    lambda q, k, c, s: rope(q, k, c[:, :1].expand(c.shape), s[:, :1].expand(s.shape)),                         # position 0 for every token: 2.6
    lambda q, k, c, s: (rope(q, k, c[:, :1].expand(c.shape), s[:, :1].expand(s.shape))[0], rope(q, k, c, s)[1]),
    lambda q, k, c, s: rope(q, k, rolled(c, 2), rolled(s, 2)),                                               # the frequency of the next pair
])
def test_use_of_the_rotary_table(monkeypatch, new):
    monkeypatch.setattr(Q, "apply_rotary_pos_emb", new)
    wired(run(lambda m: None), ATTN.replace("1", "0"))


def test_stale_rotary_entry_in_the_step():                   # 1.4
    def change(m):
        kept = []

        def new(f, x, position_ids):
            kept.append(f(x, position_ids))
            return tuple(t[:, -1:] for t in kept[0]) if len(kept) > 1 else kept[0]
        patch(m.model.rotary_emb, new)
    wired(run(change, decode=True), "model.layers.0.self_attn", "rope_apply")


@pytest.mark.parametrize("factor", [2.5e-7, 8e-7])
def test_rotary_frequencies_a_little_off(factor):
    """8e-7: 16 of 64 cosines differ in bf16 at position 40000."""
    model = graph.build(CONFIGS["qwen3-8b"], 1)
    model.buffers["model.rotary_emb.inv_freq"].mul_(1 + factor)
    refused(graph.analyse(model, decode=False), "rope_table", "model.rotary_emb", "is not theta^(-2i/d)")


# ------------------------------------------------------------------------------------------------- order and wiring of a layer

def layer(attention="input", ffn="post", between=lambda h, a: h + a, last=lambda first, h, y: h + y):
    """A decoder layer of Qwen3 with other connections."""
    def forward(self, hidden_states, **k):
        norms = {"input": self.input_layernorm, "post": self.post_attention_layernorm, None: lambda x: x}
        h = between(hidden_states, self.self_attn(hidden_states=norms[attention](hidden_states), **k)[0])
        return last(hidden_states, h, self.mlp(norms[ffn](h)))
    return forward


def mlp_first(self, hidden_states, **k):
    h = hidden_states + self.mlp(self.input_layernorm(hidden_states))
    return h + self.self_attn(hidden_states=self.post_attention_layernorm(h), **k)[0]


def post_norm(self, hidden_states, **k):
    h = hidden_states + self.input_layernorm(self.self_attn(hidden_states=hidden_states, **k)[0])
    return h + self.post_attention_layernorm(self.mlp(h))


def both_norms_first(self, hidden_states, **k):
    h = hidden_states + self.self_attn(hidden_states=self.post_attention_layernorm(self.input_layernorm(hidden_states)), **k)[0]
    return h + self.mlp(h)


@pytest.mark.parametrize("forward", [
    mlp_first, post_norm, both_norms_first,                  # 7.8, 4.1, 6.3
    layer(last=lambda first, h, y: y + y),                   # no residual around the MLP: 6.4
    layer(last=lambda first, h, y: first + y),               # the attention is left out: 5.2
])
def test_connections_of_a_layer(monkeypatch, forward):
    monkeypatch.setattr(Q.Qwen3DecoderLayer, "forward", forward)
    r = run(lambda m: None)
    assert not r["ok"] and {f["rule"] for f in r["findings"]} == {"wiring"} and "layers.0" in r["findings"][0]["where"], r["findings"]


def test_the_layer_of_this_file_passes(monkeypatch):
    monkeypatch.setattr(Q.Qwen3DecoderLayer, "forward", layer())
    assert run(lambda m: None)["ok"]


def final_norm_first(m):
    norm = m.model.norm
    apply = norm.forward
    patch(m.model.embed_tokens, lambda f, x: apply(f(x)))
    norm.forward = lambda x: x


@pytest.mark.parametrize("change", [
    final_norm_first,                                        # 31.0
    lambda m: exchange(m.model.layers[1].mlp.gate_proj, m.model.layers[1].mlp.up_proj),                              # silu(up) x gate: 4.0
    lambda m: exchange(m.model.layers[1].input_layernorm, m.model.layers[1].post_attention_layernorm),               # 1.7
    lambda m: exchange(m.model.layers[0].mlp, m.model.layers[1].mlp),                                                # 7.0
    lambda m: exchange(m.model.layers[0], m.model.layers[1]),                                                        # 7.5
    lambda m: exchange(m.model.norm, m.model.layers[0].input_layernorm),                                             # 2.9
])
def test_exchanged_modules(change):
    r = run(change)
    assert not r["ok"] and {f["rule"] for f in r["findings"]} == {"wiring"}, r["findings"]


def test_modules_exchanged_together_with_their_names_are_the_same_model():
    """gate_proj and up_proj swap their attributes: a checkpoint is loaded by name, so the weight called gate_proj is still the gate."""
    def change(m):
        p = m.model.layers[1].mlp
        p.gate_proj, p.up_proj = p.up_proj, p.gate_proj
    assert run(change)["ok"]


def test_exchanged_modules_of_gemma():
    def change(m):
        for x in m.model.layers:
            exchange(x.post_feedforward_layernorm_1, x.post_feedforward_layernorm_2)
    r = run(change, GEMMA, 1)                                # 4.6
    wired(r, "model.layers.0", "norm_residual_scale")


def test_exchanged_modules_of_the_gated_delta_net():         # 16.7
    r = run(lambda m: exchange(m.model.layers[0].linear_attn.in_proj_a, m.model.layers[0].linear_attn.in_proj_b), **GDN_LAYER)
    assert "in_proj_a.weight" in wired(r, GDN)[0]["what"]


@pytest.mark.parametrize("change", [
    lambda q, k, v, g, beta: (k, q, v, g, beta), lambda q, k, v, g, beta: (q, k, v, beta, g),                          # 13.5, 17.2
    lambda q, k, v, g, beta: (torch.cat([q, q], 2), torch.cat([k, k], 2), v, g, beta),                                 # heads tiled, not repeated
    lambda q, k, v, g, beta: (q, k, rolled(v), g, beta),
])
def test_operands_of_the_recurrence(monkeypatch, change):
    old = M.torch_chunk_gated_delta_rule

    def new(query, key, value, g=None, beta=None, **k):
        q, key, v, g, beta = change(query, key, value, g, beta)
        return old(q, key, v, g=g, beta=beta, **k)
    monkeypatch.setattr(M, "torch_chunk_gated_delta_rule", new)
    wired(run(lambda m: None, **GDN_LAYER), GDN)


def test_blame_names_both_sides(monkeypatch):
    monkeypatch.setattr(Q.Qwen3DecoderLayer, "forward", layer(last=lambda first, h, y: first + y))
    what = wired(run(lambda m: None), "model.layers.0", "residual_add")[0]["what"]
    assert "operand residual is made of embed with model.embed_tokens.weight; the definition has the result of residual_add" in what


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_graph_and_definition_agree_operator_by_operator(name):
    """Not only the logits: every operator of the graph is in the definition, and the other way round. So the first difference that `blame`
    finds is caused by a change, and the definition has no part that nothing compares."""
    model = graph.build(CONFIGS[name], "kinds")
    cover = graph.Coverage(graph.Graph(graph.export(model), model)).run()
    want, have = graph.Operators(log=True), graph.Operators(log=True)
    definition = graph.Definition(model.config, want)
    for n in cover.g.inputs:
        definition.run(cover.g.shape(n)[1])
    graph.Reader(cover, have).run()
    assert {(e[0], e[1], e[3]) for e in want.log} == {(e[0], e[1], e[3]) for e in have.log} and len(have.log) > 40


# ------------------------------------------------------------------------------------------------- wrong heads, tokens and halves

def attention(change):
    old = Q.eager_attention_forward

    def forward(module, q, k, v, mask, scaling, **kw):
        n = module.num_key_value_groups
        q, k, v = change(q, Q.repeat_kv(k, n), Q.repeat_kv(v, n))
        s = torch.matmul(q, k.transpose(2, 3)) * scaling + (0 if mask is None else mask)
        p = F.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(p, v).transpose(1, 2).contiguous(), p
    return forward


@pytest.mark.parametrize("change", [
    lambda q, k, v: (q, rolled(k), rolled(v)),               # k and v of the next head: 7.0
    lambda q, k, v: (q, k, v[:, :1].expand(v.shape)),        # v of head 0: 7.0
    lambda q, k, v: (q, k, rolled(v, 2)), lambda q, k, v: (q, rolled(k, 3), v), lambda q, k, v: (rolled(q, 3), rolled(k, 3), v)])
def test_heads_and_tokens_of_the_attention(monkeypatch, change):
    monkeypatch.setattr(Q, "eager_attention_forward", attention(change))
    wired(run(lambda m: None), ATTN.replace("1", "0"), "attention_core")


def test_attention_over_heads_instead_of_tokens(monkeypatch):
    """With as many tokens as heads every shape fits."""
    def forward(module, q, k, v, mask, scaling, **_):
        n = module.num_key_value_groups
        q, k, v = (t.transpose(1, 2) for t in (q, Q.repeat_kv(k, n), Q.repeat_kv(v, n)))
        p = F.softmax(torch.matmul(q, k.transpose(2, 3)) * scaling + mask, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(p, v).contiguous(), p
    monkeypatch.setattr(Q, "eager_attention_forward", forward)
    model = graph.build(CONFIGS["qwen3-8b"], 1)
    wired(graph.analyse(model, decode=False, tokens=32), ATTN.replace("1", "0"))


@pytest.mark.parametrize("new", [
    lambda f, x: f(x[:, :1]).expand(x.shape), lambda f, x: f(rolled(x)), lambda f, x: rolled(f(x)),                    # 4.3
    lambda f, x: f(torch.cat([x[..., :2048]] * 2, -1))])                                                               # 5.4
def test_input_of_the_mlp(new):
    r = run(mlp(new))
    assert not r["ok"] and {f["rule"] for f in r["findings"]} == {"wiring"}, r["findings"]


def test_halves_of_the_gated_q_projection():                 # 4.3
    def change(m):
        def new(f, x):
            y = f(x)
            q, gate = y.view(*y.shape[:2], -1, 512).split(256, -1)
            return torch.cat([gate, q], -1).reshape(y.shape)
        patch(m.model.layers[0].self_attn.q_proj, new)
    config = dict(CONFIGS[QWEN36], num_hidden_layers=1, layer_types=["full_attention"])
    model = graph.build(config)
    change(model.module)
    hits = wired(graph.analyse(model, decode=False), "model.layers.0.self_attn.q_norm")          # the first operator that reads the wrong half
    assert "made of linear with model.layers.0.self_attn.q_proj.weight" in hits[0]["what"]


def test_convolution_that_sees_the_future(monkeypatch):      # 17.3
    def new(hidden_states, weight, bias=None, activation=None, **_):
        n, p = hidden_states.shape[-1], weight.shape[-1] - 1
        return M.ACT2FN[activation](F.conv1d(hidden_states, weight.unsqueeze(1), None, padding=p, groups=hidden_states.shape[1])[:, :, p:p + n])
    monkeypatch.setattr(M, "causal_conv1d_fn", new)
    wired(run(lambda m: None, **GDN_LAYER), GDN, "gdn_conv")


def test_gate_of_the_gated_delta_net_from_another_token():
    wired(run(lambda m: patch(m.model.layers[0].linear_attn.in_proj_z, lambda f, x: rolled(f(x))), **GDN_LAYER), GDN + ".norm", "operand z")


@pytest.mark.parametrize("part", ["mlp", "self_attn.v_norm"])
def test_other_tokens_in_gemma(part):                        # 5.6, 9.3
    r = run(lambda m: patch(m.model.layers[0].get_submodule(part), lambda f, x: f(rolled(x))), GEMMA, 1)
    assert not r["ok"] and {f["rule"] for f in r["findings"]} == {"wiring"} and "layers.0" in r["findings"][0]["where"], r["findings"]


def test_order_inside_an_operator(monkeypatch):
    """The elements between two steps of one operator: here the halves that the split takes from the expert's first product."""
    old = torch.bmm

    def bmm(w, x):
        y = old(w, x)
        return y if y.shape[1] != 1024 else y.view(-1, 2, 512, 1).transpose(1, 2).reshape(y.shape)
    monkeypatch.setattr(torch, "bmm", bmm)
    r = run(lambda m: None, **GDN_LAYER)
    refused(r, "moe_experts", "model.layers.0.mlp.experts", "elements change places")


# ------------------------------------------------------------------------------------------------- sliding window

def test_window_is_used_by_default(monkeypatch):
    """Five tokens do not fill a window of 1024, so the check repeats itself with a short one."""
    r = graph.check(CONFIGS[GEMMA], layers=1)
    assert r["ok"] and "window of 3 tokens" in r["stats"]["short_window"]
    monkeypatch.setattr(G, "create_sliding_window_causal_mask", G.create_causal_mask)                                   # 5.0
    r = graph.check(CONFIGS[GEMMA], layers=1)
    refused(r, "attention_core", "model.layers.0.self_attn", "with a window of 3 tokens: the mask is not 0")


def test_window_of_another_size(monkeypatch):
    old = G.create_sliding_window_causal_mask

    def half(*a, config=None, **k):
        config = copy.deepcopy(config)
        config.sliding_window = (config.sliding_window + 1) // 2
        return old(*a, config=config, **k)
    monkeypatch.setattr(G, "create_sliding_window_causal_mask", half)
    refused(graph.check(CONFIGS[GEMMA], layers=1), "attention_core", "model.layers.0.self_attn", "the mask is not 0")


@pytest.mark.parametrize("tokens", [6, 7, 8, 9, 20])
def test_prompts_around_the_window(tokens):
    """The cache drops keys outside the visible window."""
    r = graph.check(dict(CONFIGS[GEMMA], sliding_window=8), layers=1, tokens=tokens)
    assert r["ok"] and ("short_window" in r["stats"]) == (tokens <= 8), r["findings"]


def test_the_window_of_the_released_model():
    r = graph.check(CONFIGS[GEMMA], layers=1, tokens=1025)
    assert r["ok"] and "short_window" not in r["stats"], r["findings"]


def test_other_keys_than_the_last_ones(monkeypatch):
    """The step keeps as many keys as the window holds, but the oldest ones."""
    old = G.eager_attention_forward

    def new(module, q, k, v, mask, *a, **kw):
        if q.shape[2] == 1:
            k = torch.cat([k[:, :, -1:], k[:, :, :-1]], 2)
        return old(module, q, k, v, mask, *a, **kw)
    monkeypatch.setattr(G, "eager_attention_forward", new)
    model = graph.build(dict(CONFIGS[GEMMA], sliding_window=3), 1)
    wired(graph.analyse(model), "model.layers.0.self_attn", "attention_core")


# ------------------------------------------------------------------------------------------------- the graph is that of a normal call

@pytest.mark.parametrize("tokens", [1, 2, 3])
@pytest.mark.parametrize("name", [QWEN36, "qwen3.8-27b"])
def test_prompts_shorter_than_the_convolution(name, tokens):
    r = graph.check(CONFIGS[name], tokens=tokens)
    assert r["ok"], r["findings"]


def test_zeros_padded_elsewhere_are_refused():
    r = run(mlp(lambda f, x: f(F.pad(x[:, 1:], (0, 0, 1, 0)))))
    refused(r, "operand", MLP + ".gate_proj", "operand x of linear_call is made of constant")
    refused(run(mlp(lambda f, x: f(F.pad(x[:, 1:], (0, 0, 1, 0), value=1.0)))), "unclaimed", MLP, "pad")


def test_the_recurrence_is_the_one_that_runs():
    """transformers replaces solve_triangular by a loop when it is exported. The check must not see that loop."""
    ep = graph.export(graph.build(CONFIGS[QWEN36], 1), decode=False)
    names = [str(n.target) for n in ep.graph.nodes]
    assert names.count("aten.linalg_solve_triangular.default") == 2 and "aten.eye.default" not in names


@pytest.mark.parametrize("new", [
    lambda f, x: f(x) if torch.compiler.is_exporting() else f(x) * 1.5, lambda f, x: f(x) if torch.compiler.is_compiling() else f(x) * 1.5,
    lambda f, x: f(x) if x.device.type == "meta" else f(x) * 1.5])
def test_branches_that_only_an_export_takes(new):            # 1.2
    refused(run(mlp(new)), "unclaimed", MLP, "mul(tensor, 1.5)")


def test_questions_are_answered_as_before_after_the_check():
    before = torch.compiler.is_exporting, torch.compiler.is_compiling
    run(lambda m: None, layers=1)
    assert (torch.compiler.is_exporting, torch.compiler.is_compiling) == before


def test_known_limit_branch_on_the_length():
    """One export takes one side of a branch. A formula for long prompts only is seen with a long prompt only."""
    def change(m):
        patch(m.model.layers[0].mlp, lambda f, x: f(x) if x.shape[1] <= 100 else f(x) * 1.5)
    model = graph.build(CONFIGS["qwen3-8b"], 1)
    change(model.module)
    assert graph.analyse(model)["ok"]
    refused(graph.analyse(model, tokens=101), "unclaimed", "model.layers.0.mlp", "mul(tensor, 1.5)")


def test_known_limit_no_profile_means_no_wiring():
    model = graph.build(CONFIGS["qwen3-8b"], 2)
    exchange(model.module.model.layers[0], model.module.model.layers[1])
    r = graph.analyse(model, decode=False, profile=False)
    assert r["ok"] and r["stats"]["wiring"] == "not compared"
    assert graph.analyse(model, decode=False)["stats"]["wiring"] == "compared"


@pytest.mark.parametrize("name", [QWEN36, "qwen3.8-27b"])
@pytest.mark.parametrize("layers", [1, 2])
def test_too_few_layers_for_the_step(name, layers):
    r = graph.check(CONFIGS[name], layers=layers)
    assert not r["ok"] and "use --layers kinds, more layers, or --prefill-only" in r["findings"][0]["what"]
    assert layers == 2 or graph.check(CONFIGS[name], layers=layers, decode=False)["ok"]
