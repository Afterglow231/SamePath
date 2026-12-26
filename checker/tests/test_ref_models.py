"""Whole models. The replay of stored GPU answers needs a checkpoint, the prompts and the answers, given by environment variables:

SAMEPATH_REPLAY="WEIGHTS|PROMPTS|ANSWERS[|TOKENS[|COUNT]]", several of them separated by ";" (default 16 tokens of 1 request; see ref/run.py for the
file formats). Without it these tests are skipped, and the skip says so. The other tests run a small random model."""
import json
import os
import struct
import zlib

import numpy as np
import pytest
from test_ref_ops import bf16, same_bits

from samepath_spec.ref import models, ops, run
from samepath_spec.ref.models.gemma4 import Gemma4
from samepath_spec.ref.models.qwen3 import Qwen3

REPLAY = [r for r in os.environ.get("SAMEPATH_REPLAY", "").split(";") if r]
V, H, D = 97, 64, 16


class Random:
    """A checkpoint of random bf16 weights with the shapes the configuration asks for"""

    def __init__(self, config, shapes):
        self.config, self.shapes, self.t = config, shapes, {}

    def __call__(self, name):
        if name not in self.t:
            shape = next(s for key, s in self.shapes.items() if key in name)
            rng = np.random.default_rng(zlib.crc32(name.encode()))
            self.t[name] = bf16(rng, shape, 0.1, 0) if len(shape) > 1 else ops.to_bf16(np.full(shape, 1.25, np.float32))
        return self.t[name]


def qwen3():
    c = dict(num_hidden_layers=2, hidden_size=H, num_attention_heads=4, num_key_value_heads=2, head_dim=D, rms_norm_eps=1e-6, rope_theta=1e6)
    s = {"embed_tokens": (V, H), "lm_head": (V, H), "q_norm": (D,), "k_norm": (D,), "norm": (H,), "q_proj": (4 * D, H), "k_proj": (2 * D, H),
         "v_proj": (2 * D, H), "o_proj": (H, 4 * D), "gate_proj": (256, H), "up_proj": (256, H), "down_proj": (H, 256)}
    return Qwen3(Random(c, s))


def gemma4():
    E, inner = 6, 32
    c = dict(num_hidden_layers=2, hidden_size=H, rms_norm_eps=1e-6, enable_moe_block=True, top_k_experts=2, sliding_window=20, head_dim=D,
             global_head_dim=2 * D, num_key_value_heads=2, num_global_key_value_heads=1, attention_k_eq_v=True, final_logit_softcapping=30.0,
             layer_types=["sliding_attention", "full_attention"],
             rope_parameters={"sliding_attention": dict(rope_theta=1e4), "full_attention": dict(rope_theta=1e6, partial_rotary_factor=0.25)})
    s = {"embed_tokens": (V, H), "0.self_attn.q_norm": (D,), "0.self_attn.k_norm": (D,), "1.self_attn.q_norm": (2 * D,), "1.self_attn.k_norm": (2 * D,),
         "layernorm": (H,), "language_model.norm": (H,), "router.scale": (H,), "per_expert_scale": (E,), "layer_scalar": (1,), "router.proj": (E, H),
         "experts.gate_up_proj": (E, 2 * inner, H), "experts.down_proj": (E, H, inner), "q_proj": (4 * D, H), "k_proj": (2 * D, H),
         "v_proj": (2 * D, H), "o_proj": (H, 4 * D), "gate_proj": (256, H), "up_proj": (256, H), "down_proj": (H, 256)}
    return Gemma4(Random(c, s))


@pytest.mark.parametrize("make", [qwen3, gemma4])
def test_rows_do_not_depend_on_later_tokens(make):
    """Prefill, decode and verification are one computation: the first n rows are the same whatever follows, also past the window"""
    model, ids = make(), np.random.default_rng(3).integers(0, V, 60)
    whole = model.logits(model.forward(ids))
    assert np.isfinite(whole).all() and len(np.unique(whole)) > 1000
    for n in (1, 2, 21, 59):
        same_bits(model.logits(model.forward(ids[:n])), whole[:n])


def test_replay_finds_one_wrong_bit():
    model, prompt = qwen3(), [5, 6, 7]
    tokens, lps = [], []
    for _ in range(6):
        logits = model.logits(model.forward(prompt + tokens)[-1:])
        tokens.append(ops.sample(logits[0]))
        lps.append(ops.log_softmax(logits)[0, tokens[-1]])
    good = run.replay(model, prompt, tokens, [float(x) for x in lps])
    assert good["bad_logprob"] == [] and good["bad_token"] == [] and good["tokens"] == 6
    wrong = list(lps)
    wrong[4] = np.nextafter(wrong[4], np.float32(-100))
    assert [b[0] for b in run.replay(model, prompt, tokens, [float(x) for x in wrong])["bad_logprob"]] == [4]
    swapped = tokens[:5] + [(tokens[5] + 1) % V]
    assert [b[0] for b in run.replay(model, prompt, swapped, [float(x) for x in lps])["bad_token"]] == [5]
    for bad in ([], [None] * 6, [float(x) for x in lps[:5]]):
        with pytest.raises(ValueError):
            run.replay(model, prompt, tokens, bad)


def write_checkpoint(folder, config, **files):
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config))
    for file, dtype in files.items():
        head = json.dumps({"w": {"dtype": dtype, "shape": [2], "data_offsets": [0, 4]}}).encode()
        (folder / f"{file}.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + np.array([1, 2], np.uint16).tobytes())
    return folder


def test_checkpoints_that_are_not_covered_are_refused(tmp_path):
    ok = models.Checkpoint(write_checkpoint(tmp_path / "a", {}, one="BF16"))
    assert ok("w").tolist() == [1, 2] and not ok("w").flags.writeable
    with pytest.raises(ValueError, match="model_type"):
        models.load_model(write_checkpoint(tmp_path / "b", {"model_type": "some_other_model"}, one="BF16"))
    with pytest.raises(ValueError, match="attention bias"):
        models.load_model(write_checkpoint(tmp_path / "c", {"model_type": "qwen3", "attention_bias": True}, one="BF16"))
    with pytest.raises(TypeError, match="F16"):
        models.Checkpoint(write_checkpoint(tmp_path / "d", {}, one="F16"))("w")
    with pytest.raises(ValueError, match="one.safetensors"):
        models.Checkpoint(write_checkpoint(tmp_path / "e", {}, one="BF16", two="BF16"))


@pytest.mark.skipif(not REPLAY, reason="SAMEPATH_REPLAY is not set: no stored GPU answer was replayed")
@pytest.mark.parametrize("case", REPLAY or [""])
def test_stored_answers(case, capsys):
    weights, prompts, answers, tokens, count = (case.split("|") + [None, None])[:5]
    code = run.main(["--weights", weights, "--prompts", prompts, "--answers", answers, "--tokens", tokens or "16", "--count", count or "1"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["ok"] and report["covered"] > 0, report
