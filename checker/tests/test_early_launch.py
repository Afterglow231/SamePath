"""The check that no kernel of a tier starts early, on the small engine of tests/data and, with SAMEPATH_ENGINE, on the real one"""
import json
import os
import shutil
from pathlib import Path

import pytest

from samepath_spec import registry
from samepath_spec.check import early_launch, source_scan

ROOT = Path(__file__).resolve().parent.parent
real_engine = pytest.mark.skipif(not os.environ.get("SAMEPATH_ENGINE"), reason="SAMEPATH_ENGINE is not set")
OFF = '''    if os.environ.get("SGLANG_DET_PORTABLE", "0") == "1":
        return False
    return get_jit_cuda_arch().major >= 9'''


@real_engine
def test_no_tier_of_the_engine_launches_early():
    report = early_launch.check(os.environ["SAMEPATH_ENGINE"])
    assert report["ok"] and set(report["stats"]) == {"xv", "family"}, report["findings"]
    assert all(s["kernel_launches"] > 200 for s in report["stats"].values())
    assert "amd" in report["stats"]["xv"]["gpu_groups"]


CHANGES = {   # what is wrong: (file, old text, new text, rule, what the finding must name)
    "the switch is on": ("kernels/jit/utils/arch.py", OFF, "    return True", "switch", "is_arch_support_pdl()"),
    "a new launch in a live kernel": ("srt/batch_invariant_ops/det_add_rmsnorm.py", "BLOCK=BLOCK, num_warps=4", "BLOCK=BLOCK, launch_pdl=True, num_warps=4", "launch", "det_add_rmsnorm"),
    "a kernel that asks another function": ("srt/batch_invariant_ops/xv_kernels.py", "BLOCK=BLOCK, num_warps=8", "BLOCK=BLOCK, launch_pdl=torch.cuda.get_device_capability()[0] >= 9, num_warps=8", "launch", "xv_kernels.py"),
}


@real_engine
@pytest.mark.parametrize("name", CHANGES)
def test_a_kernel_that_ignores_the_switch_is_found(name, tmp_path):
    file, old, new, rule, named = CHANGES[name]
    package = Path(source_scan.find_package(os.environ["SAMEPATH_ENGINE"]))
    shutil.copytree(package, tmp_path / "sglang", copy_function=os.symlink, ignore=shutil.ignore_patterns("__pycache__"))
    text = (package / file).read_text()
    assert old in text, (file, old)
    (tmp_path / "sglang" / file).unlink()                      # the link, not the engine's file
    (tmp_path / "sglang" / file).write_text(text.replace(old, new, 1))
    report = early_launch.check(str(tmp_path))
    hits = [f for f in report["findings"] if f["severity"] == "error" and f["rule"] == rule and named in f["where"]]
    assert not report["ok"] and hits, report["findings"][:10]


def test_compiled_text():
    bad, good = ROOT / "faults/08_early_launch", []
    for f in sorted(bad.glob("*.ptx")):
        found = early_launch.compiled([f])
        assert bool(found) == f.name.startswith("bad"), (f, found)
        good.append(f)
    assert len(good) > 1


def test_functions_of_a_package_that_launch_early_by_themselves_are_listed():
    """check implicit PDL defaults in installed libraries"""
    r = registry.load("sglang")
    assert {"sgl_kernel.rmsnorm", "sgl_kernel.gemma_rmsnorm", "flashinfer.norm.rmsnorm", "deep_gemm.bf16_gemm_nn"} <= set(r["pdl_default_on"])


@pytest.mark.parametrize("payload", [b"", b"\x00\xff", b".version 8.0\n.target sm_90\n.visible .entry f(){", b"no kernels"])
def test_invalid_listing_fails(tmp_path, payload):
    file = tmp_path / "kernel.ptx"
    file.write_bytes(payload)
    findings = early_launch.compiled([file])
    assert findings and findings[0]["severity"] == "error"
