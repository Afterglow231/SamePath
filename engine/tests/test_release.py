"""Run the release contracts on CPU without importing the SGLang runtime."""
import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ENGINE = Path(__file__).resolve().parents[1]
ROOT = ENGINE / "overlay" / "sglang"


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


preset = module(ROOT / "_det_preset.py")
draw = module(ROOT / "srt/layers/det_nucleus.py")
params = module(ROOT / "srt/sampling/sampling_params.py")
install = module(ENGINE / "install.py")


def function(file, name, **env):
    tree = ast.parse((ROOT / "srt" / file).read_text())
    node = next(n for n in tree.body if getattr(n, "name", None) == name)
    exec(compile(ast.Module([node], type_ignores=[]), str(file), "exec"), env)
    return env[name]


@pytest.mark.parametrize("n", [4096, 8192, 12288, 16384, 196608, 196640])
def test_tp4_quarter_barrier(n):
    text = (ROOT / "srt/batch_invariant_ops/tree_ar_cuda.py").read_text()
    source = text.split("void tree_ar2_kernel", 1)[1].split("// stage A", 1)[0]
    assert "i < nvq; i += stride" in source and "part * nvq + i" in source and "dst[j] = src[j]" in source
    width = n // 32
    blocks = min(48, (n + 4095) // 4096)
    owner = {q * width + i: b for b in range(blocks) for base in range(b * 512, width, blocks * 512)
             for i in range(base, min(width, base + 512)) for q in range(4)}
    assert len(owner) == n // 8
    assert all(owner[q * width + i] == (i // 512) % blocks for q in range(4) for i in range(width))


def test_peer_fallback():
    results = iter([[("host", "a"), ("host", "b")], [False, True]])
    group = SimpleNamespace(unique_name="group", world_size=2)
    cuda = SimpleNamespace(is_current_stream_capturing=lambda: False, current_device=lambda: 0,
                           device_count=lambda: 1, get_device_properties=lambda _: SimpleNamespace(uuid="a"))
    choose = function("batch_invariant_ops/kgrid_ops.py", "_tree_state", torch=SimpleNamespace(cuda=cuda),
                      _TREE_STATE={}, _os=os, _agree=lambda *_: next(results))
    assert choose(group) is None and choose(group) is None
    assert next(results, None) is None


@pytest.mark.parametrize("width", [16, 17, 18])
@pytest.mark.parametrize("offset", [0, 48, 62, 63])
def test_verify_scratch(width, offset, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "sglang._det_preset", preset)
    verify = function("layers/attention/linear/gdn_incr.py", "verify_meta", torch=torch, BT=64)
    cfg = SimpleNamespace(speculative_num_draft_tokens=width)
    if width > 16:
        with pytest.raises(ValueError):
            preset.verify_capacity(cfg)
        with pytest.raises(ValueError):
            verify(torch.tensor([offset]), torch.tensor([0]), width)
    else:
        assert preset.verify_capacity(cfg) == 16
        assert int(verify(torch.tensor([offset]), torch.tensor([0]), width)[-1].max()) < 16


def test_mixed_greedy():
    x = torch.full((3, 151936), -100.)
    x[:, :2] = 0
    x[0, 1] = 2.0**-30
    locks = draw.greedy_rows(x, torch.tensor([1, 8, 1]))
    probabilities = draw.softmax_aligned(x)
    assert probabilities[0, 0] == probabilities[0, 1]
    picks = draw.apply_greedy(torch.tensor([0, 9, 1]), locks)
    assert picks.tolist() == [1, 9, 0]
    before = probabilities[1].clone()
    draw.lock_support(probabilities, locks)
    assert torch.equal(probabilities[1], before)
    assert probabilities[0, 1] == probabilities[2, 0] == 1
    assert probabilities[0].count_nonzero() == 1


@pytest.mark.parametrize("k", [2**31, 0, -2, True, 1.5, "7"])
def test_top_k_range(k):
    with pytest.raises(ValueError):
        p = params.SamplingParams(top_k=k)
        p.normalize(None)
        p.verify(100)


@pytest.mark.parametrize("switch,value", [("PORTABLE", "0"), ("XA_WGMMA_MODE", "3"), ("TP_KGRID_TREE", "0"),
                                           ("DRAFT_NATIVE", "1"), ("XV", "0"), ("CANON_AR", "0")])
def test_preset_rejects_override(monkeypatch, switch, value):
    monkeypatch.setattr(preset, "_arch", lambda: "sm90")
    monkeypatch.setenv("SGLANG_DET_PRESET", "xv")
    monkeypatch.setenv("SGLANG_DET_" + switch, value)
    with pytest.raises(ValueError, match=switch):
        preset.apply()


def test_install_guards(tmp_path, monkeypatch):
    source = tmp_path / "sglang"
    source.mkdir()
    (source / "added.py").touch()
    monkeypatch.setattr(install, "HERE", tmp_path)
    path = tmp_path / "overlay" / "sglang" / "added.py"
    path.parent.mkdir(parents=True)
    path.touch()
    manifest = dict(upstream="SGLang v0.5.21", base_checks={}, files={"sglang/added.py": dict(sha256=install.sha256(path), upstream=None)})
    with pytest.raises(FileExistsError):
        install.check(source, manifest)
    for target in [source, source / "nested", tmp_path, path.parent / "out"]:
        with pytest.raises(ValueError):
            install.install(source, target)


@pytest.mark.parametrize("key, value", [
    ("tp_size", 3), ("dtype", "float16"), ("enable_lora", True), ("pp_size", 2),
    ("dp_size", 2), ("speculative_algorithm", "NGRAM"), ("speculative_eagle_topk", 2),
    ("speculative_num_draft_tokens", 18), ("speculative_num_steps", 17),
    ("speculative_dflash_block_size", 18), ("rl_on_policy_target", "training"),
])
def test_server_contract(key, value):
    cfg = SimpleNamespace(tp_size=1, dtype="bfloat16", speculative_algorithm="NEXTN",
                          speculative_eagle_topk=1, speculative_num_draft_tokens=4, speculative_num_steps=3)
    preset.validate_server(cfg)
    setattr(cfg, key, value)
    with pytest.raises(ValueError):
        preset.validate_server(cfg)


def test_dflash_server_contract():
    cfg = SimpleNamespace(tp_size=1, dtype="bfloat16", speculative_algorithm="DFLASH",
                          speculative_eagle_topk=1, speculative_num_steps=1,
                          speculative_num_draft_tokens=16, speculative_dflash_block_size=16)
    preset.validate_server(cfg)
    assert preset.verify_capacity(cfg) == 16


def test_rocm_tp_contract():
    cfg = SimpleNamespace(tp_size=2, dtype="bfloat16")
    preset.validate_server(cfg)
    with pytest.raises(ValueError):
        preset.validate_server(cfg, amd=True)


def test_private_native_cache(tmp_path, monkeypatch):
    build = module(ROOT / "_det_build.py")
    root = tmp_path / "shared"
    root.mkdir()
    root.chmod(0o755)
    with pytest.raises(PermissionError):
        build.private_dir(root)
    link = tmp_path / "alias"
    link.symlink_to(root)
    with pytest.raises(PermissionError):
        build.private_dir(link)
    compiler = tmp_path / "hipcc"
    compiler.write_text("#!/bin/sh\necho test-compiler\n")
    compiler.chmod(0o700)
    monkeypatch.setenv("HIPCC", str(compiler))
    assert build.compiler(True) == str(compiler)
    monkeypatch.setenv("SGLANG_DET_XA_HIP_DIR", str(tmp_path / "private"))
    keys = {build.build_dir("SGLANG_DET_XA_HIP_DIR", b"source", str(compiler), [flag])
            for flag in ("-O2", "-O3")}
    assert len(keys) == 2
    assert all(path.stat().st_mode & 0o077 == 0 for path in keys)
