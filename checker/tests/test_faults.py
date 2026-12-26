"""The faults of faults/index.json against the checks. CPU only.

samepath_spec/check/faults.py gives every sample that index.json names to the real check, the faulty file and the correct one, and measures the
verdict. index.json must say the same, and faults/MATRIX.md must be the table of these runs.
Samples are described in faults/<nn>_<name>/README.md and rebuilt by faults/make_*.py and faults/compile_samples.py.
"""
import importlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
FAULTS = ROOT / "faults"
sys.path[:0] = [str(FAULTS), str(ROOT)]
import arith  # noqa: E402

from samepath_spec import plan  # noqa: E402
from samepath_spec.check import binary, faults, runtime, source  # noqa: E402

INDEX = json.loads((FAULTS / "index.json").read_text())["faults"]
SAMPLES = [(f, c) for f in INDEX for c in f["samples"]]


@pytest.mark.parametrize("fault, check", SAMPLES, ids=[f"{f['id']:02d}-{c}" for f, c in SAMPLES])
def test_the_check_does_what_the_index_says(fault, check):
    verdict, rules, _ = faults.measure(fault, check)         # raises if the correct file fails, or the faulty one for another reason
    assert verdict == fault["checks"][check], rules
    assert (fault["samples"][check]["rule"] is None) == (verdict == "misses")


def test_the_stored_matrix_is_the_one_of_this_run():
    result, measured, index = faults.check()
    assert result["ok"], result["findings"]
    assert result["covered"] == len(SAMPLES) == result["stats"]["found"] + result["stats"]["missed"]
    assert (FAULTS / "MATRIX.md").read_text() == faults.matrix(measured, index)


def test_fault_15_rests_on_one_word_of_the_registry():
    """The vendor's norm is right on sm_90 and wrong on sm_100, and no instruction rule says so. The shipped registry allows it on sm_90 alone."""
    fault, = [f for f in INDEX if f["id"] == 15]
    registry = json.loads(Path(faults.shipped_registry()).read_text())
    vendor, = [k for k in registry["kernels"] if k["name"] == "flashinfer.norm.gemma_fused_add_rmsnorm"]
    assert vendor["arch"] == ["sm90"]
    vendor["arch"] = ["nvidia"]
    log = str(FAULTS / fault["name"] / fault["samples"]["runtime"]["bad"])
    assert not faults.report(fault, "runtime", "bad")["ok"] and runtime.check([log], registry, "family", "sm100")["ok"]


def test_fault_03_is_in_the_preset_alone():
    """The code was right and the preset did not switch on the all-reduce of the plan. On one GPU that is no fault."""
    fault, = [f for f in INDEX if f["id"] == 3]
    good, bad = (FAULTS / fault["name"] / side / "sglang" for side in ("engine_good", "engine_bad"))
    differing = [p.relative_to(good) for p in good.rglob("*.py") if p.read_text() != (bad / p.relative_to(good)).read_text()]
    assert [str(p) for p in differing] == ["_det_preset.py"] and "CANON_AR" not in (bad / "_det_preset.py").read_text()
    assert faults.measure(fault, "source")[:2] == ("catches", ["requires"])
    one_gpu = source.check(str(bad.parent), str(FAULTS / fault["name"] / "registry.json"), "xv", gpus=1)
    assert one_gpu["ok"], one_gpu["findings"]


@pytest.fixture
def copy(tmp_path):
    """a copy of the samples of one fault, to spoil"""
    def make(name, **changes):
        folder = tmp_path / "faults"
        shutil.copytree(FAULTS / name, folder / name)
        fault = json.loads(json.dumps(next(f for f in INDEX if f["name"] == name)))
        for key, value in changes.items():
            fault[key].update(value)
        (folder / "index.json").write_text(json.dumps(dict(kinds={}, faults=[fault])))
        return folder
    return make


def test_a_false_claim_in_the_index_is_reported(copy, capsys):
    folder = copy("16_near_zero_weights", checks={"bits_response": "catches"})
    result, _, _ = faults.check(folder)
    assert [f["where"] for f in result["findings"]] == ["16_near_zero_weights bits_response"]
    assert faults.main(["--dir", str(folder), "--write"]) == 1 and not (folder / "MATRIX.md").exists()       # a failed run writes no table


def test_a_sample_whose_correct_file_fails_shows_nothing(copy):
    folder = copy("16_near_zero_weights")
    (folder / "16_near_zero_weights/op_good.npz").write_bytes((folder / "16_near_zero_weights/op_bad.npz").read_bytes())
    result, _, _ = faults.check(folder)
    assert not result["ok"] and "the correct file fails" in result["findings"][0]["what"]


def test_an_old_matrix_is_reported(copy, capsys):
    folder = copy("16_near_zero_weights")
    assert faults.main(["--dir", str(folder), "--write"]) == 0
    assert faults.main(["--dir", str(folder)]) == 0
    (folder / "MATRIX.md").write_text((folder / "MATRIX.md").read_text().replace("undetected", "found"))
    assert faults.main(["--dir", str(folder)]) == 1
    assert "matrix-out-of-date" in capsys.readouterr().out


@pytest.mark.parametrize("fault, check", SAMPLES, ids=[f"{f['id']:02d}-{c}" for f, c in SAMPLES])
def test_the_stored_command_shows_it(fault, check, monkeypatch, capsys):
    """The command in index.json, run from the repository root: exit code 1 for a fault that is found, 0 for one that is missed"""
    monkeypatch.chdir(ROOT)
    python, dash_m, module, *words = fault["samples"][check]["command"].split()
    code = importlib.import_module(module).main(words)
    assert code == {"catches": 1, "misses": 0}[fault["checks"][check]], capsys.readouterr().out


def test_the_index_claims_nothing_else():
    assert [f["id"] for f in INDEX] == list(range(1, 19))
    for f in INDEX:
        assert set(f["checks"]) == set(faults.CHECKS), f["name"]
        for c, verdict in f["checks"].items():
            assert (verdict in ("catches", "misses")) == (c in f["samples"]), (f["name"], c)
            assert verdict in ("catches", "misses") or verdict in ("outside scope", "no fixture") and f["why"][c], (f["name"], c)
        assert f["class"] in ("compiler", "kernel", "race", "distributed", "plan error")
        assert (FAULTS / f["name"] / "README.md").read_text().startswith("# ")


def test_samples_hold_no_personal_path():
    for p in FAULTS.rglob("*"):
        if p.is_file() and p.suffix in (".ptx", ".llir", ".hlo", ".stablehlo", ".json", ".py", ".md"):
            assert not re.search(r"/(?:home|root|tmp)/", p.read_text()), p


# ---------------------------------------------------------------- the samples themselves
def test_fault_02_shows_in_the_number_of_additions():
    """The rules let the bad build pass: every instruction in it is allowed. The build for the other GPU has fewer additions."""
    alone = binary.check([str(FAULTS / "02_dot_add_fusion/bad_sm100.ptx")], None, "xv", jobs=1)
    assert alone["ok"], alone["findings"]
    good, bad = (str(FAULTS / "02_dot_add_fusion" / f"{f}.ptx") for f in ("good_sm90", "bad_sm100"))
    assert binary.same_arithmetic(good, bad) == [("add", 0, 8)]
    assert binary.same_arithmetic(good, good) == []


def test_fault_15_passes_by_the_instruction_rules_alone():
    """Only the list of GPUs in the registry entry stops the vendor kernel"""
    r = binary.check([str(FAULTS / "15_vendor_norm_unfused" / "bad_sm100.ptx")], None, "family", jobs=1)
    assert [f["rule"] for f in r["findings"] if f["severity"] == "error"] == []


def test_fault_06_the_split_division_is_exact_and_the_rewritten_one_is_not():
    x = arith.f32(np.array([p for p in range(65536) if 40 <= p >> 7 & 255 < 250], np.uint16))
    want = arith.bits(x / np.float32(0.6))
    assert np.array_equal(want, arith.bits(arith.divide_split(x, 0.6)))
    assert (want != arith.bits(arith.divide_factored(x, 0.6))).sum() > len(x) // 100


def test_the_emulated_fma_rounds_once():
    from fractions import Fraction
    r = np.random.default_rng(0)
    a, b, c = ((r.standard_normal(3000) * 2.0 ** r.integers(-12, 13, 3000)).astype(np.float32) for _ in range(3))
    c[:1500] = -(a[:1500] * b[:1500])                       # the exact product survives only if it is not rounded first
    got = arith._fma(a, b, c)
    for x, y, z, g in zip(a.tolist(), b.tolist(), c.tolist(), got):
        exact = Fraction(x) * Fraction(y) + Fraction(z)
        near = [g, np.nextafter(g, np.float32(np.inf)), np.nextafter(g, np.float32(-np.inf))]
        assert abs(Fraction(float(g)) - exact) == min(abs(Fraction(float(v)) - exact) for v in near)


def test_the_plan_can_express_the_operators_of_the_samples():
    ops = {json.loads(np.load(p)["meta"].tobytes())["op"] for p in FAULTS.glob("*/op_bad.npz")}
    assert ops == {"attention", "all_reduce_tree", "log_softmax", "temperature_div", "rmsnorm", "linear", "rope_table"}
    assert all(plan.has(op, "xv") for op in ops)
