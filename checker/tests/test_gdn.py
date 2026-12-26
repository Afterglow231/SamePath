"""Gated DeltaNet and the Qwen3.5 / 3.6 MoE model of the CPU reference. CPU only; no weights needed except for the last test."""
import hashlib
import json
import os
from fractions import Fraction

import numpy as np
import pytest

from samepath_spec.ref import gdn, ops
from samepath_spec.ref.models import Checkpoint
from samepath_spec.ref.models.qwen35_moe import ExpertWeights, Qwen35Moe

F32, U16 = np.float32, np.uint16


def bf16(rng, *shape, scale=1.0):
    return ops.to_bf16((rng.standard_normal(shape) * scale).astype(F32))


def block_inputs(T, HK=2, HV=4, seed=0):
    rng = np.random.default_rng(seed)
    g, beta = gdn.gdn_gate(bf16(rng, T, HV, scale=2), bf16(rng, T, HV, scale=2), bf16(rng, HV), bf16(rng, HV, scale=3))
    q, k = (gdn.gdn_l2norm(bf16(rng, T, HK, 128)) for _ in range(2))
    return q, k, bf16(rng, T, HV, 128), g, beta


# ---------------------------------------------------------------------------------------------------------------- the recurrence
def test_recurrence_is_the_gated_delta_rule():
    """Against S <- S exp(g) + k (beta (v - k S))^T, one token at a time in fp64. The bf16 roundings inside leave about 0.5 %."""
    T = 200
    q, k, v, g, beta = block_inputs(T)
    got = ops.to_f32(gdn.gdn_recurrence(q, k, v, g, beta)[0]).astype(np.float64)
    Q, K, V = (ops.to_f32(x).astype(np.float64) for x in (q, k, v))
    want = np.zeros_like(got)
    for h in range(4):
        S = np.zeros((128, 128))
        for t in range(T):
            S = S * np.exp(float(g[t, h]))
            S += np.outer(K[t, h // 2] * float(beta[t, h]), V[t, h] - K[t, h // 2] @ S)
            want[t, h] = Q[t, h // 2] @ S * 128 ** -0.5
    for part in (slice(0, 64), slice(64, 128), slice(128, 200)):          # inside the first chunk, with a state, in a partial chunk
        assert np.sqrt(((got - want)[part] ** 2).mean() / (want[part] ** 2).mean()) < 0.01


def test_later_tokens_do_not_change_earlier_ones():
    """Prefill = decode: a row depends only on the rows up to it, wherever the sequence ends"""
    q, k, v, g, beta = block_inputs(150)
    full, _ = gdn.gdn_recurrence(q, k, v, g, beta)
    for T in (1, 2, 3, 15, 16, 17, 33, 48, 63, 64, 65, 127, 128, 149):
        assert np.array_equal(gdn.gdn_recurrence(q[:T], k[:T], v[:T], g[:T], beta[:T])[0], full[:T])


def test_a_sequence_continues_from_the_stored_state():
    q, k, v, g, beta = block_inputs(200)
    full, end = gdn.gdn_recurrence(q, k, v, g, beta)
    first, state = gdn.gdn_recurrence(q[:64], k[:64], v[:64], g[:64], beta[:64])
    kept = state.copy()
    rest, end2 = gdn.gdn_recurrence(q[64:], k[64:], v[64:], g[64:], beta[64:], state)
    assert np.array_equal(np.concatenate([first, rest]), full) and np.array_equal(end, end2)
    assert np.array_equal(state, kept)                                    # the argument is not modified


def test_split_into_calls_matters_only_for_a_huge_spread_of_g():
    """The one place where the engine's result could depend on what is computed together: the scale of the prefix sum"""
    q, k, v, g, beta = block_inputs(64)
    whole = np.full(64, 64)
    ordinary = np.clip(g, -8.0, -1e-3)
    assert np.array_equal(gdn.gdn_recurrence(q, k, v, ordinary, beta, call_end=whole)[0], gdn.gdn_recurrence(q, k, v, ordinary, beta)[0])
    x = np.full(8, -1.3e-7, F32)
    x[7] = -3.0                                                           # 2^24 times larger, in the same chunk
    assert not np.array_equal(gdn.cumsum(x)[:7], gdn.cumsum(x[:7]))
    with pytest.raises(ValueError):
        gdn.gdn_recurrence(q, k, v, g, beta, call_end=np.zeros(64))


def test_output_bits_are_frozen():
    """A change of any chain, order or rounding of the recurrence changes this hash. The bits were checked against the engine with
    Qwen3.6-35B-A3B (last test of this file)."""
    rng = np.random.Generator(np.random.PCG64(7))
    T, HK, HV = 150, 2, 4
    bits = lambda lo, hi, *s: (rng.integers(0, 2, s) << 15 | rng.integers(lo + 127, hi + 127, s) << 7 | rng.integers(0, 128, s)).astype(U16)
    q, k = gdn.gdn_l2norm(bits(-4, 2, T, HK, 128)), gdn.gdn_l2norm(bits(-4, 2, T, HK, 128))
    g, beta = gdn.gdn_gate(bits(-4, 3, T, HV), bits(-4, 3, T, HV), bits(-3, 1, HV), bits(-3, 2, HV))
    y, S = gdn.gdn_recurrence(q, k, bits(-5, 3, T, HV, 128), g, beta)
    out = gdn.gdn_out(y, bits(-4, 2, T, HV * 128), bits(-1, 1, 128))
    h = hashlib.sha256(b"".join(a.tobytes() for a in (q, k, g, beta, y, S, out))).hexdigest()
    assert h[:16] == FROZEN


FROZEN = "29e2b55a6d528c21"


# ---------------------------------------------------------------------------------------------------------------- the small operators
def test_conv_rounds_every_product_to_bf16():
    rng = np.random.default_rng(1)
    x, w = bf16(rng, 40, 384), bf16(rng, 384, 4)
    fx, fw = np.concatenate([np.zeros((3, 384), F32), ops.to_f32(x)]), ops.to_f32(w)
    acc, acc32 = np.zeros((40, 384), F32), np.zeros((40, 384), F32)
    for j in range(4):
        p = fx[j:j + 40] * fw[:, j]
        acc, acc32 = acc + ops.to_f32(ops.to_bf16(p)), acc32 + p
    silu = lambda a: ops.to_bf16(ops.unary("silu", a))
    got = gdn.gdn_conv(x, w)
    assert np.array_equal(got, silu(acc))
    assert not np.array_equal(got, silu(acc32))                           # an fp32 multiply-add is something else
    assert np.array_equal(gdn.gdn_conv(x[7:], w, before=x[4:7]), got[7:])
    assert np.array_equal(gdn.gdn_conv(x, w.reshape(384, 1, 4)), got)     # the shape in the checkpoint


def test_conv_adds_the_oldest_token_first():
    """Four products for which the order decides the last bit. The branch of the engine's kernel for a tree of drafts goes from the newest
    token to its parents; the plan covers one chain of tokens only (see its limits)."""
    x = ops.to_bf16(np.array([[32], [2.0 ** -3], [2.0 ** -19], [2.0 ** -19]], F32))
    oldest_first = gdn.gdn_conv(x, np.full((1, 4), 0x3F80, U16))[3, 0]
    acc = F32(0)
    for p in ops.to_f32(x)[::-1, 0]:
        acc += p
    newest_first = ops.to_bf16(ops.silu(np.array([acc], F32)))[0]
    assert (oldest_first, newest_first) == (0x4200, 0x4201)


def test_cumsum_is_exact_until_the_last_rounding():
    x = -np.abs(np.random.default_rng(2).standard_normal(64) * 10.0 ** np.linspace(-4, 1, 64)).astype(F32)
    m = 42 - int(np.floor(np.log2(np.abs(x).max())))
    total, want = 0, []
    for v in x:
        total += int(Fraction(float(v)) * Fraction(2) ** m)               # int() cuts toward zero, like the conversion
        want.append(F32(total) * F32(2.0 ** -m))
    assert np.array_equal(gdn.cumsum(x), np.array(want, F32))
    assert np.array_equal(gdn.cumsum(np.zeros(5, F32)), np.zeros(5, F32))
    assert np.array_equal(gdn.cumsum(np.stack([x, x[::-1]])), np.stack([gdn.cumsum(x), gdn.cumsum(x[::-1])]))      # one scale per row


def test_functions():
    x = np.linspace(-30, 30, 1001).astype(F32)
    assert np.allclose(gdn.softplus(x), np.logaddexp(0, x.astype(np.float64)), rtol=3e-7, atol=1.2e-7)
    assert np.array_equal(gdn.safe_exp(np.array([1e-30, 5, np.nextafter(F32(0), F32(1))], F32)), np.zeros(3, F32))
    assert np.array_equal(gdn.safe_exp(-np.abs(x)), ops.unary("exp", -np.abs(x)))


def test_not_finite_or_wrong_type_is_refused():
    q, k, v, g, beta = block_inputs(4)
    bad = g.copy()
    bad[1, 1] = np.nan
    with pytest.raises(ValueError):
        gdn.gdn_recurrence(q, k, v, bad, beta)
    state = np.zeros((4, 128, 128), F32)
    state[1, 2, 3] = np.inf
    with pytest.raises(ValueError):
        gdn.gdn_recurrence(q, k, v, g, beta, state)
    with pytest.raises(ValueError):
        gdn.gdn_l2norm(np.full((1, 128), 0x7F80, U16))
    large = np.zeros((1, 128), U16)
    large[0, 3] = (64 + 127) << 7                                         # finite, but the square of 2^64 is infinity
    with pytest.raises(ValueError):
        gdn.gdn_l2norm(large)
    with pytest.raises(ValueError):
        gdn.gdn_out(large[None], large, np.full(128, 0x3F80, U16))
    with pytest.raises(TypeError):
        gdn.gdn_recurrence(ops.to_f32(q), k, v, g, beta)


# ---------------------------------------------------------------------------------------------------------------- the model
CONFIG = {"model_type": "qwen3_5_moe", "text_config": {
    "hidden_size": 512, "num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"], "head_dim": 256, "rms_norm_eps": 1e-6,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
    "num_experts_per_tok": 2, "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}, "attn_output_gate": True}}


def small_checkpoint(folder):
    """A random model with the tensor names of Qwen3.6: 2 query heads, 1 key head, 4 experts"""
    rng, H, V, t = np.random.default_rng(3), 512, 300, {}
    lin = lambda n, k: bf16(rng, n, k, scale=k ** -0.5)
    p = "model.language_model."
    t["lm_head.weight"], t[p + "embed_tokens.weight"], t[p + "norm.weight"] = lin(V, H), bf16(rng, V, H), bf16(rng, H, scale=0.1)
    for i, kind in enumerate(CONFIG["text_config"]["layer_types"]):
        q = f"{p}layers.{i}."
        t[q + "input_layernorm.weight"], t[q + "post_attention_layernorm.weight"] = bf16(rng, H, scale=0.1), bf16(rng, H, scale=0.1)
        if kind == "full_attention":
            for n, a, b in (("q_proj", 1024, H), ("k_proj", 256, H), ("v_proj", 256, H), ("o_proj", H, 512)):
                t[f"{q}self_attn.{n}.weight"] = lin(a, b)
            t[q + "self_attn.q_norm.weight"], t[q + "self_attn.k_norm.weight"] = bf16(rng, 256, scale=0.1), bf16(rng, 256, scale=0.1)
        else:
            for n, a, b in (("in_proj_qkv", 1024, H), ("in_proj_z", 512, H), ("in_proj_b", 4, H), ("in_proj_a", 4, H),
                            ("out_proj", H, 512)):
                t[f"{q}linear_attn.{n}.weight"] = lin(a, b)
            t[q + "linear_attn.conv1d.weight"] = bf16(rng, 1024, 1, 4)
            t[q + "linear_attn.A_log"], t[q + "linear_attn.dt_bias"] = bf16(rng, 4), bf16(rng, 4)
            t[q + "linear_attn.norm.weight"] = bf16(rng, 128)
        t[q + "mlp.gate.weight"], t[q + "mlp.shared_expert_gate.weight"] = lin(4, H), lin(1, H)
        t[q + "mlp.experts.gate_up_proj"], t[q + "mlp.experts.down_proj"] = (x.reshape(4, -1, 512) for x in (lin(4 * 1024, H), lin(4 * H, 512)))
        for n, a, b in (("gate_proj", 512, H), ("up_proj", 512, H), ("down_proj", H, 512)):
            t[f"{q}mlp.shared_expert.{n}.weight"] = lin(a, b)
    head, at = {}, 0
    for k, a in t.items():
        head[k] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [at, at + a.nbytes]}
        at += a.nbytes
    text = json.dumps(head).encode()
    (folder / "model.safetensors").write_bytes(len(text).to_bytes(8, "little") + text + b"".join(a.tobytes() for a in t.values()))
    (folder / "config.json").write_text(json.dumps(CONFIG))
    return Checkpoint(folder)


def test_model_prefill_equals_decode(tmp_path):
    model = Qwen35Moe(small_checkpoint(tmp_path))
    ids = np.random.default_rng(4).integers(0, 300, 80)
    record = {}
    full = model.forward(ids, record)
    for T in (1, 17, 64, 65, 79):
        assert np.array_equal(model.forward(ids[:T]), full[:T])
    logits = model.logits(full)
    assert logits.shape == (80, 300) and np.isfinite(logits).all() and logits.std() > 0.1
    assert {"0.gdn_recurrence", "2.out_proj", "3.attention", "3.moe"} <= set(record)


def test_tiny_expert_blocks():
    """What the engine does with expert weights that are almost zero, and where the reference must refuse"""
    rng = np.random.default_rng(5)
    x, w = bf16(rng, 3, 256), bf16(rng, 2, 8, 256)
    w[1, 2, :128] = rng.integers((-124 + 127) << 7, (-123 + 127) << 7, 128)
    zero = w[1].copy()
    zero[2, :128] = 0
    got = ops.linear(x, ExpertWeights(w)[1], flush_tiny=False)
    assert np.array_equal(got, ops.linear(x, zero, flush_tiny=False))
    assert np.array_equal(ExpertWeights(w)[0], w[0])
    w[1, 2, :128] = (-95 + 127) << 7                                      # 2^-95: the integers are fine, their scale is not
    with pytest.raises(ValueError):
        ops.linear(x, ExpertWeights(w)[1], flush_tiny=False)


STORED = [os.environ.get(v) for v in ("SAMEPATH_QWEN36", "SAMEPATH_QWEN36_PROMPTS", "SAMEPATH_QWEN36_ANSWERS")]


@pytest.mark.skipif(not all(STORED), reason="needs SAMEPATH_QWEN36 (weights), SAMEPATH_QWEN36_PROMPTS and SAMEPATH_QWEN36_ANSWERS (a stored run)")
def test_stored_answer_of_the_engine():
    from samepath_spec.ref import run
    weights, prompts, answers = STORED
    assert run.main(["--weights", weights, "--prompts", prompts, "--answers", answers, "--count", "1", "--tokens", "32"]) == 0
