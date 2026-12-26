"""The parts of the engine that need no weights: tables, prefill schedule, limits, and the comparison tool."""

import base64
import json
import os
import struct
import subprocess
import sys

import numpy as np
import pytest

from samepath_tpu import engine, gemma4, qwen3

HERE = os.path.dirname(os.path.abspath(__file__))


def test_tables():
    """tables() checks the hash of its bits"""
    assert qwen3.tables().shape == (8192, 128)
    assert {k: v.shape for k, v in gemma4.tables(100).items()} == {"S": (100, 256), "G": (100, 128)}


@pytest.mark.parametrize(
    "M, chips, B", [(qwen3, 1, 1), (qwen3, 1, 8), (qwen3, 1, 64), (qwen3, 4, 8), (gemma4, 4, 1), (gemma4, 4, 64)]
)
def test_schedule(M, chips, B):
    """every prompt token is prefilled once, after the tokens before it, and the last one is marked"""
    rng, L = np.random.default_rng(B), 512
    n = rng.integers(1, 300, B).tolist()
    n[-1] = 0 if B > 1 else n[-1]  # an idle slot
    done, last = [0] * B, {}
    for units, slot, pos, mark, nch, grp, tab in engine.schedule(n, 16, L, chips, M):
        assert len(units) in (8, 16)
        assert (slot >= 0).all() and pos.max() < L
        before = list(done)
        for i, (b, p) in enumerate(units):
            if 0 <= p < n[b]:
                assert p == done[b], "tokens in order"
                done[b] = p + 16
                assert p + 15 < nch * (64 if M.rep(B, chips) else 128)
                if mark[i] >= 0:
                    last[b] = p + mark[i]
        assert before != done
        if tab is not None:
            real = {(int(b), int(tab[j, b])) for j in range(tab.shape[0]) for b in range(B) if tab[j, b] < len(units)}
            assert real == {(b, i) for i, (b, p) in enumerate(units) if 0 <= p < n[b]}
    assert all(d >= k for d, k in zip(done, n))
    assert last == {b: k - 1 for b, k in enumerate(n) if k}


def test_limit():
    e = engine.Engine.__new__(engine.Engine)
    e.m, e._c = gemma4, {}
    with pytest.raises(ValueError):
        e.generate([("a", [1] * 600)], 512)


def test_compare(tmp_path):
    """compare.py reads both formats and finds a wrong bit"""
    lp = [float(x) for x in np.float32([-0.1, -1.7, -3e-8, -0.0])]
    mine = {"temperature": 0.0, "top_p": 1.0, "results": {"a": {"output_ids": [5, 6, 7], "logprob": lp[:3]}}}
    packed = {"tokens": [5, 6, 7, 8], "logprobs": base64.b64encode(struct.pack("<4f", *lp)).decode()}
    wrong = {
        "temperature": 0.0, "results": {
            "a": {"output_ids": [5, 6, 7], "logprob": [lp[0], float(np.nextafter(np.float32(lp[1]), 0)), lp[2]]}
        }
    }
    files = {"mine": mine, "ref": {"answers": {"greedy": {"a": packed}, "sampled": {}}}, "wrong": wrong}
    for name, d in files.items():
        (tmp_path / name).write_text(json.dumps(d))
    tool = os.path.join(HERE, "..", "..", "compare.py")
    run = lambda ref: subprocess.run(
        [sys.executable, tool, tmp_path / "mine", tmp_path / ref], capture_output=True, text=True
    )
    assert run("ref").returncode == 0
    bad = run("wrong")
    assert bad.returncode == 1 and "first difference at token 1" in bad.stdout


@pytest.mark.parametrize("prompts", [[], [("a", [])], [("a", [11]), ("b", [])],
                                      [("dup", [1]), ("dup", [2])], [("bad", [-1])]])
def test_reject_before_slot_assignment(prompts):
    from types import SimpleNamespace
    from xvjax import gen

    with pytest.raises(ValueError):
        engine.Engine.__new__(engine.Engine).generate(prompts, 1, slots=1)
    with pytest.raises(ValueError):
        gen.generate(SimpleNamespace(cfg=SimpleNamespace(V=100)), None, prompts, 1)


def test_program_shape_tracks_output_width():
    from samepath_tpu.validation import program_shape
    assert program_shape(1, 128, 0, 1) != program_shape(1, 128, 0, 2)


def test_dtype_guard(tmp_path):
    from safetensors import safe_open
    from safetensors.numpy import save_file
    from samepath_tpu.validation import bf16_weight
    path = str(tmp_path / "fp16.safetensors")
    save_file({"w": np.ones(1, np.float16)}, path)
    with safe_open(path, "np") as handle, pytest.raises(ValueError, match="BF16"):
        bf16_weight(handle, "w")


def test_empty_response(tmp_path):
    import compare
    f = tmp_path / "response.json"
    f.write_text('{"results":{"p":{"output_ids":[],"logprob":[]}}}')
    with pytest.raises(ValueError):
        compare.read(f)


def test_reference_explicit_seed_preserves_prompt_key(monkeypatch):
    from types import SimpleNamespace

    from xvjax import gen

    key = ("pair", 2**32 - 1)
    weights = SimpleNamespace(cfg=SimpleNamespace(V=4, HK=1, D=1), n_layers=1,
                              embed=gen.jnp.zeros((4, 1)), norm=None, lm=None, layers=[None], norms=[None])
    monkeypatch.setattr(gen, "_layer_nd", lambda c, x, r, lw, nw, k, v, *args: (x, r, k, v))
    monkeypatch.setattr(gen, "_logits", lambda *args: gen.jnp.zeros((2, 4)))
    monkeypatch.setattr(gen, "_sample_prep", lambda x, *args: (x, gen.jnp.ones_like(x, dtype=bool)))
    seeds = []

    def pick(lp, keep, seed, pos):
        seeds.append(seed)
        return 2

    monkeypatch.setattr(gen, "gumbel_pick", pick)
    results = gen.generate(weights, None, [(key, [1]), ("plain", [3])], 1, temperature=0.7)
    assert seeds == [key[1], engine.seed_of("plain")]
    assert list(results) == [key, "plain"]
    assert results[key]["output_ids"] == [2]


def test_compare_custom_sampling(tmp_path):
    tool = os.path.join(HERE, "..", "..", "compare.py")
    left, right = tmp_path / "plain.json", tmp_path / "draft.json"
    data = {"temperature": 0.7, "top_p": 0.95, "results": {"a": {"output_ids": [5], "logprob": [-0.5]}}}
    left.write_text(json.dumps(data))

    def run(other, *options):
        right.write_text(json.dumps(other))
        return subprocess.run([sys.executable, tool, left, right, *options], capture_output=True, text=True)

    assert run(data).returncode == 0
    assert run(dict(data, temperature=0.6)).returncode != 0
    assert run(dict(data, top_p=0.9)).returncode != 0
    assert run(data, "--kind", "sampled").returncode != 0
    assert run({"answers": {"sampled": {}}}).returncode != 0
    changed = dict(data, results={"a": {"output_ids": [5], "logprob": [-0.5000000596046448]}})
    assert "first difference at token 0" in run(changed).stdout
