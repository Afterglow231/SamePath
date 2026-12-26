"""The source check (L1a) on a small engine tree: tests/data/source_engine. The tree passes as it is stored; every test changes it in
one way and states which findings must follow. The fingerprints in its registry.json are stored, so the tests also show that a
fingerprint does not depend on the Python version. After a wanted change of the tree: samepath-check source --propose, review, then
--accept 'FILE' for the hashes in registry.code.json. test_source_scan.py tests what the scan sees in a line of code.

Set SAMEPATH_ENGINE to test the stored registry of the real engine as well (about seven minutes).
"""
import ast
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from samepath_spec import registry  # noqa: E402
from samepath_spec.check import source, source_eval, source_scan, source_tree  # noqa: E402

ENGINE = ROOT / "tests" / "data" / "source_engine"
REGISTRY = registry.load(str(ENGINE / "registry.json"))
LINEAR, KERNELS, GEMM, SAMPLER, MODEL = ("srt/layers/linear.py", "srt/ops/kernels.py", "srt/ops/cuda_gemm.py", "srt/layers/sampler.py",
                                         "srt/models/tiny.py")
TIERS = ("xv", "family")


class Tree:
    """a copy of the small engine and of its registry, to be changed by a test"""

    def __init__(self, folder):
        self.root = folder / "engine"
        shutil.copytree(ENGINE, self.root)
        self.registry = copy.deepcopy(REGISTRY)

    def path(self, file):
        return self.root / "sglang" / file

    def edit(self, file, old, new):
        text = self.path(file).read_text()
        assert text.count(old) == 1, f"{old!r} stands {text.count(old)} times in {file}"
        self.path(file).write_text(text.replace(old, new))

    def add(self, file, text):
        with open(self.path(file), "a") as f:
            f.write("\n\n" + text + "\n")

    def report(self, tier="xv", arch=None, **options):
        return source.check(str(self.root), self.registry, tier, arch, **options)

    def all_errors(self, tier="xv", **options):
        """[(rule, what it is about)] of all errors; the report must not be ok if there is one"""
        report = self.report(tier, **options)
        found = [(f["rule"], f["where"] + " | " + f["what"]) for f in report["findings"] if f["severity"] == "error"]
        assert report["ok"] == (not found)
        return found

    def errors(self, tier="xv", **options):
        """without those of the code table: every change of the code is one of them, and most tests are about another rule"""
        return [(rule, text) for rule, text in self.all_errors(tier, **options) if rule != "code"]

    def code(self, tier="xv"):
        """what the code table alone says: the texts of its findings"""
        return [text for rule, text in self.all_errors(tier) if rule == "code"]

    def rules(self, tier="xv", **options):
        return sorted(rule for rule, _ in self.errors(tier, **options))

    def accept(self, *patterns):
        """Update the fixture registry with current fingerprints"""
        file = self.root.parent / "registry.json"
        file.write_text(json.dumps({k: v for k, v in self.registry.items() if k != "code"}))
        Path(registry.code_path(file)).write_text(json.dumps(self.registry["code"]))
        idle = source.store(str(self.root), str(file), list(patterns))
        self.registry = registry.load(str(file))
        return idle

    def entry(self, func, call):
        return next(e for e in self.registry["torch_sites"] if (e["func"], e["call"]) == (func, call))

    def propose(self, tier="xv"):
        return source._Check(str(self.root), self.registry, tier).propose()


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


# -- the tree as it is stored ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tier, groups", [("xv", ["sm90", "sm80", "other", "amd"]), ("family", ["sm90", "sm80", "other"])])
def test_the_unchanged_tree_passes(tree, tier, groups):
    report = tree.report(tier)
    assert report["findings"] == []
    assert report["ok"] and report["check"] == "source"
    assert report["stats"]["gpu_groups"] == groups
    assert report["covered"] == 17                     # 13 sites in the scanned files, 4 in the file that is registered as a whole


@pytest.mark.parametrize("tier", TIERS)
def test_layout_comments_and_docstrings_are_no_change(tree, tier):
    tree.edit(LINEAR, "        y = super().forward(x)\n", '        """A docstring."""\n\n        # a comment\n        y = (super()\n             .forward(x))\n')
    assert tree.all_errors(tier) == []


# -- the six violations of the task ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tier", TIERS)
def test_a_new_matmul_is_an_error(tree, tier):
    tree.add(LINEAR, "def bias_free(x, w):\n    return torch.matmul(x, w)")
    (rule, text), = tree.errors(tier)
    assert rule == "unregistered" and "bias_free `torch.matmul`" in text


OTHER_WAYS = [
    ("x @ w", "`@`"), ("torch.mm(x, w)", "torch.mm"), ("x.matmul(w)", ".matmul"), ("x.__matmul__(w)", ".__matmul__"),
    ("F.linear(x, w)", "torch.nn.functional.linear"), ("torch.einsum('ij,kj->ik', x, w)", "torch.einsum"), ("x.sum(-1)", ".sum"),
    ("torch.softmax(x, -1)", "torch.softmax"), ("x.mean()", ".mean"), ("sum([x, w])", "sum()"), ("torch.Tensor.sum(x)", "torch.Tensor.sum"),
    ("torch.compile(stock)(x)", "torch.compile"), ("list(map(torch.exp, [x]))", "torch.exp"), ("x + w", "arith?"), ("x.topk(2)", ".topk"),
    ("x.max(dim=-1)", ".max(dim)"), ("torch.brand_new_function(x)", "torch.brand_new_function"),
]


@pytest.mark.parametrize("code, call", OTHER_WAYS, ids=[c for c, _ in OTHER_WAYS])
def test_every_way_to_write_an_operation_is_seen(tree, code, call):
    tree.add(LINEAR, f"def added(x, w):\n    return {code}")
    found = tree.errors()
    assert {rule for rule, _ in found} == {"unregistered"} and any(call in text for _, text in found), found


@pytest.mark.parametrize("line", ["import operator\n\n\ndef added(x, w):\n    return operator.matmul(x, w)",
                                  "from torch import matmul as harmless\n\n\ndef added(x, w):\n    return harmless(x, w)",
                                  "from torch import *",
                                  "def added(x, w):\n    from torch import bmm as t\n\n    return t(x, w)",
                                  "harmless = torch.matmul", "class Added:\n    op = staticmethod(torch.matmul)"])
def test_an_operation_under_another_name_is_seen(tree, line):
    tree.add(LINEAR, line)
    assert tree.rules() == ["unregistered"]


def test_exact_operations_are_not_reported(tree):
    tree.add(LINEAR, "def added(x, i):\n    y = torch.cat([x.view(-1), x[i].flatten()])\n    n = x.shape[0] * 2 + len(i)\n"
                     "    return torch.where(y > 0, y, 0)[:n].to(torch.float32)")
    assert tree.errors() == []


@pytest.mark.parametrize("file, old, new, text", [
    (SAMPLER, "torch.argmax(logits, -1)", "torch.argmax(logits, 0)", "sample `torch.argmax`"),
    (KERNELS, "tl.load(x_ptr) / n", "tl.load(x_ptr) * (1.0 / n)", "_norm_kernel"),
    (KERNELS, "SCALE = 0.5", "SCALE = 0.25", "_dot_kernel"),                  # used by a helper of the kernel
    (KERNELS, "x, out, x.shape[1])", "x, out, x.shape[1], enable_fp_fusion=True)", "rms_norm `launch _norm_kernel`"),
    (GEMM, "__fmaf_rn(a[0], b[0], 0.f)", "a[0] * b[0]", "gemm_kernel"),
    ("kernels/unused.py", "-1, keepdim=True", "0, keepdim=True", "registered as a whole"),
])
def test_a_changed_body_is_an_error(tree, file, old, new, text):
    tree.edit(file, old, new)
    found = tree.errors()
    assert {rule for rule, _ in found} == {"changed"} and any(text in t for _, t in found), found


ALIASES = {
    "local name": "def added(x, out):\n    fast = _norm_kernel\n    fast[(1,)](x, out, 1)",
    "import as": "from sglang.srt.ops.kernels import _norm_kernel as fast\n\n\ndef added(x, out):\n    fast[(1,)](x, out, 1)",
    "module name": "import sglang.srt.ops.kernels as k\n\n\ndef added(x, out):\n    k._norm_kernel[(1,)](x, out, 1)",
    "choice": "def added(x, out):\n    fast = _dot_kernel if len(x) else _norm_kernel\n    fast[(1,)](x, out, 1)",
    "table": "TABLE = {'n': _norm_kernel}\n\n\ndef added(x, out):\n    TABLE['n'][(1,)](x, out, 1)",
    "returned": "def pick():\n    return _norm_kernel\n\n\ndef added(x, out):\n    pick()[(1,)](x, out, 1)",
    "argument": "def added(kernel, x, out):\n    kernel[(1,)](x, out, 1)",
    "module level": "fast = _norm_kernel\n\n\ndef added(x, out):\n    fast[(1,)](x, out, 1)",
}


@pytest.mark.parametrize("text", ALIASES.values(), ids=ALIASES)
def test_a_kernel_launched_under_an_alias_is_an_error(tree, text):
    tree.add(KERNELS, text)
    found = tree.errors()
    assert found and {rule for rule, _ in found} == {"unregistered"}, found
    assert any("added `launch" in t for _, t in found) or any("kernel passed on" in t for _, t in found), found


@pytest.mark.parametrize("code", ["getattr(torch, 'matmul')(x, w)", "getattr(torch, 'mat' + 'mul')(x, w)", "getattr(F, name)(x, w)",
                                  "torch.__dict__['matmul'](x, w)", "eval('torch.matmul')(x, w)", "globals()['stock_matmul'](x, w)",
                                  "__import__('torch').matmul(x, w)", "getattr(x, name)(w)"])
def test_a_call_through_getattr_is_an_error(tree, code):
    tree.add(LINEAR, f"def added(x, w, name):\n    return {code}")
    assert any(rule == "unregistered" and "added `" in text for rule, text in tree.errors())


def test_getattr_with_a_harmless_constant_is_no_site(tree):
    tree.add(LINEAR, "def added(config):\n    return getattr(config, 'hidden_size', 0), getattr(torch, 'float16')")
    assert tree.errors() == []


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("old, new, what", [
    ('"SGLANG_DET_PDL", "1") == "0"', '"SGLANG_DET_PDL", "1") == "off"', "cannot tell whether PDL is on"),      # the engine asks the GPU
    ("launch_pdl=pdl_supported()", "launch_pdl=True", "launched with PDL"),
    ("launch_pdl=pdl_supported()", "launch_pdl=a.fast", "cannot tell whether PDL is on"),
    ("launch_pdl=pdl_supported()", "**a.options", "cannot tell whether PDL is on"),
    ("launch_pdl=pdl_supported()", "**{'launch_pdl': True}", "launched with PDL"),
])
def test_pdl_switched_on_is_an_error(tree, tier, old, new, what):
    tree.edit(KERNELS, old, new)
    launch = next(k for k in tree.registry["kernels"] if k["name"] == "_dot_kernel")["launch_sites"][0]
    del launch["fingerprint"]                          # as if a reviewer had accepted the new text: PDL must be an error all the same
    found = [t for rule, t in tree.errors(tier) if rule == "pdl"]
    assert len(found) == 1 and what in found[0] and "_dot_kernel" in found[0], tree.errors(tier)


@pytest.mark.parametrize("setting", ["", '"SGLANG_DET_PDL": "1"'])
def test_a_preset_that_no_longer_turns_pdl_off_is_an_error(tree, setting):
    preset = tree.path("_det_preset.py")
    preset.write_text(preset.read_text().replace('"SGLANG_DET_PDL": "0"', setting))
    assert tree.rules("xv") == ["pdl"] and tree.rules("family") == ["pdl"]


@pytest.mark.parametrize("env, rules", [(None, ["pdl"]), ({"SGLANG_DET_PDL": "0"}, []), ({"SGLANG_DET_PDL": "1"}, ["pdl"]), ({"SGLANG_DET_PDl": "0"}, ["pdl"])])
def test_a_function_that_turns_pdl_on_by_itself(tree, env, rules):
    """an error, unless the registry names settings that keep PDL off and the preset has all of them"""
    entry = {"arch": ["sm90"], "reason": "a test"} | ({"env": env} if env else {})
    tree.registry["pdl_default_on"] = {"tree_all_reduce": entry}
    assert tree.rules() == rules


def test_a_reviewed_argument_holds_while_the_code_it_comes_from_is_unchanged(tree):
    """also: the registry compares expressions as trees. Python 3.10 writes `for (k, v) in`, Python 3.12 `for k, v in`."""
    tree.edit(KERNELS, "launch_pdl=pdl_supported()", "**{k: v for k, v in options().items() if v}")
    tree.add(KERNELS, "def options():\n    return load_options()")
    engine = source_scan.Engine(str(tree.root))
    units = dict(engine.modules[KERNELS].units)
    next(k for k in tree.registry["kernels"] if k["name"] == "_dot_kernel")["launch_sites"][0]["fingerprint"] = source_scan.fingerprint(units["matmul"])
    assert set(tree.rules()) == {"pdl", "attribute"}   # neither PDL nor the fusion of a * b + c can be told
    tree.registry["pdl_off"] = [dict(file=KERNELS, func="matmul", arguments=["**{k: v for (k, v) in options().items() if v}"], reason="a test",
                                     follows=[dict(file=KERNELS, func="options", fingerprint=source_scan.fingerprint(units["options"]))])]
    assert tree.rules() == []
    tree.edit(KERNELS, "return load_options()", "return load_other_options()")
    assert set(tree.rules()) == {"pdl", "attribute"}


def test_pdl_is_reported_for_a_changed_function_too(tree):
    tree.edit(KERNELS, "x, out, x.shape[1])", "x, out, x.shape[1], launch_pdl=True)")
    assert tree.rules() == ["changed", "pdl"]


def test_pdl_inside_cuda_text_is_an_error(tree):
    tree.edit(GEMM, "  out[0] =", '  asm volatile("griddepcontrol.launch_dependents;");\n  out[0] =')
    assert tree.rules() == ["changed", "pdl"]


@pytest.mark.parametrize("code, call", [("torch.distributed.all_reduce(x)", "torch.distributed.all_reduce"), ("group.all_reduce(x)", ".all_reduce"),
                                        ("group.reduce_scatter(x)", ".reduce_scatter"), ("tree_all_reduce(group, x)", "tree_all_reduce"),
                                        ("dist.all_reduce(x)", "torch.distributed.all_reduce")])
def test_an_added_all_reduce_is_an_error(tree, code, call):
    tree.add(LINEAR, f"def added(group, x):\n    import torch.distributed as dist\n\n    {code}\n    return x")
    (rule, text), = tree.errors()
    assert rule == "unregistered" and f"added `{call}`" in text


# -- sites that are gone, or registered without a decision ------------------------------------------------------------------------

def test_a_site_that_is_gone_is_an_error(tree):
    tree.edit(MODEL, "        positions = positions + 1\n", "")
    assert ("missing" in tree.rules()) and any("TinyModel.forward `arith?`" in t for _, t in tree.errors())


@pytest.mark.parametrize("file, rule", [("srt/ops/tree_sum.py", "missing"), ("kernels/unused.py", "missing")])
def test_a_file_that_is_gone_is_an_error(tree, file, rule):
    tree.path(file).unlink()
    assert rule in tree.rules()


def test_a_file_that_cannot_be_read_is_an_error(tree):
    tree.path(SAMPLER).write_text("def sample(:\n")
    assert "unreadable" in tree.rules()


def test_unknown_is_an_error(tree):
    tree.entry("sample", "torch.argmax").update(disposition="unknown")
    tree.entry("TinyModel.forward", "arith?").update(disposition="fine")
    assert tree.rules() == ["unknown", "unknown"]


def test_not_in_path_needs_a_reason_and_bypassed_a_guard(tree):
    tree.entry("sample", "torch.argmax").update(disposition="not_in_path", reason="")
    del tree.entry("stock_matmul", "torch.matmul")["guard"]
    assert set(tree.rules()) == {"no_reason", "guard"}


def test_an_operator_that_the_plan_does_not_define_is_an_error(tree):
    tree.entry("sample", "torch.argmax").update(disposition="plan_op", plan_op="no_such_operator")
    assert tree.rules() == ["plan_op"]


def test_a_gpu_type_without_an_entry_is_an_error(tree):
    next(e for e in tree.registry["torch_sites"] if e["call"] == "launch C:run_gemm" and e["tier"] == ["xv"])["arch"].remove("amd")
    (rule, text), = tree.errors()
    assert rule == "arch" and text.endswith("[amd]")


def test_a_live_launch_must_stand_in_its_kernel_entry(tree):
    """a launch that is registered as a plain site would leave the kernel out of the other checks"""
    entry = next(k for k in tree.registry["kernels"] if k["name"] == "_norm_kernel")
    launch = entry["launch_sites"].pop()
    tree.registry["torch_sites"].append(dict(launch, call="launch _norm_kernel", tier=list(TIERS), disposition="plan_op", plan_op="rmsnorm"))
    assert tree.rules() == ["kernel"]


def test_a_check_that_covers_nothing_fails(tree):
    tree.registry.update(kernels=[], torch_sites=[], files=[], outside=[], scope=["no/such/file.py"])
    assert set(tree.rules()) == {"missing", "nothing_checked", "frontier"}


@pytest.mark.parametrize("arch", ["sm90", "sm80", "amd"])
def test_one_gpu_type_alone(tree, arch):
    """--arch looks for the launches of that GPU type only, but it still misses one of them that is gone"""
    assert tree.report(arch=arch)["ok"]
    gone = next(k for k in tree.registry["kernels"] if k["name"] == ("gemm_kernel" if arch == "sm90" else "_norm_kernel"))
    gone["launch_sites"].append(dict(gone["launch_sites"][0], func="elsewhere"))
    assert tree.rules(arch=arch) == ["missing"]


def test_a_gpu_type_that_the_tier_does_not_support_fails(tree):
    report = tree.report("family", arch="amd")
    assert not report["ok"] and "nothing_checked" in [f["rule"] for f in report["findings"]]


# -- guards -------------------------------------------------------------------------------------------------------------------

def test_a_preset_that_no_longer_sets_a_guard_is_an_error(tree):
    preset = tree.path("_det_preset.py")
    preset.write_text(preset.read_text().replace('"SGLANG_DET_LINEAR": "1"', '"SGLANG_DET_LINEAR": "0"', 1))
    found = tree.errors()
    assert [rule for rule, _ in found] == ["guard"] * 3        # F.linear, all_reduce and the caller of torch.matmul
    assert tree.errors("family") == []                         # only the first table, that of xv, was changed


def test_a_guard_for_one_gpu_type_only(tree):
    tree.edit("_det_preset.py", '"amd": {**_XV}', '"amd": {**_XV, "SGLANG_DET_CUDA_GEMM": "1"}')
    (rule, text), = tree.errors()
    assert rule == "guard" and "run_gemm" in text and text.endswith("[amd]")


def test_a_new_caller_of_a_bypassed_function_is_an_error(tree):
    tree.add(LINEAR, "def added(x, w):\n    return stock_matmul(x, w)")
    (rule, text), = tree.errors()
    assert rule == "guard" and "stock_matmul `torch.matmul`" in text


def test_a_new_caller_in_a_file_that_is_not_scanned_is_an_error(tree):
    tree.add("srt/vision.py", "def added(x, w):\n    from sglang.srt.layers import linear\n\n    return linear.stock_matmul(x, w)")
    assert tree.rules() == ["guard"]


def test_a_reviewed_guard_must_keep_its_text_and_value(tree):
    tree.registry["guards"]["seeded"]["code"] = "( seed is None )"
    assert tree.rules() == []                          # the same expression in another spelling
    tree.registry["guards"]["seeded"]["code"] = "seed == 0"
    assert tree.rules() == ["guard"]
    tree.registry["guards"]["seeded"].update(code="seed is None", assume=[])
    assert tree.rules() == ["guard"]                   # its value cannot be told, and no assumption states it


def test_an_unknown_condition_does_not_switch_anything_off(tree):
    tree.edit(LINEAR, '_ENABLED = os.environ.get("SGLANG_DET_LINEAR", "0") == "1"', "_ENABLED = torch.cuda.is_available()")
    assert tree.rules() == ["guard"] * 3


# -- code around the scanned files --------------------------------------------------------------------------------------------------

def test_external_call_requires_registry_entry(tree):
    tree.path("srt/extra.py").write_text("import torch\n\n\ndef total(x):\n    return torch.sum(x)\n\n\ndef shape(x):\n    return x.shape\n")
    tree.add(MODEL, "def added(x):\n    from sglang.srt.extra import shape, total\n\n    return total(x), shape(x)")
    (rule, text), = tree.errors()
    assert rule == "outside" and "srt/extra.py:total" in text


def test_a_new_caller_of_a_function_outside_is_an_error(tree):
    """the review says that this function runs for images only; that is a statement about its caller"""
    tree.add(LINEAR, "def added(x):\n    from sglang.srt.vision import encode\n\n    return encode(x)")
    (rule, text), = tree.errors()
    assert rule == "outside" and "srt/vision.py:encode" in text and "srt/layers/linear.py:added" in text


def test_a_pinned_file_must_not_change(tree):
    file = "srt/vision.py"
    engine = source_scan.Engine(str(tree.root))
    tree.registry["pinned"] = [dict(file=file, fingerprint=source_scan.fingerprint(engine.modules[file].tree), reason="a test")]
    assert tree.errors() == []
    tree.edit(file, "-1", "0")
    assert tree.rules() == ["changed"]


def test_a_missing_setting_is_an_error_unless_the_user_states_it(tree):
    tree.registry["requires"] = {"xv": {"env": {"SGLANG_DET_ALL_REDUCE": "1"}, "reason": "on more than one GPU"}}
    assert tree.rules() == tree.rules(gpus=2) == ["requires"]
    assert tree.rules(gpus=2, env={"SGLANG_DET_ALL_REDUCE": "0"}) == ["requires"]
    assert tree.rules(gpus=1) == tree.rules(gpus=2, env={"SGLANG_DET_ALL_REDUCE": "1"}) == tree.rules("family") == []
    tree.edit("_det_preset.py", '"nvidia": {**_XV}', '"nvidia": {**_XV, "SGLANG_DET_ALL_REDUCE": "1"}')
    assert [(rule, text[-6:]) for rule, text in tree.errors(gpus=2)] == [("requires", " [amd]")]        # set for one vendor: the other is named


# -- code without a site: the code table ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("file, old, new, name", [
    (MODEL, "RowParallelLinear()", "RowParallelLinear(eps=1e-5)", "TinyModel.__init__"),
    (LINEAR, "        return matmul(x, w)\n    return stock", "        return matmul(w, x)\n    return stock", "unquantized"),
    (KERNELS, "SCALE = 0.5", "SCALE = 0.25", "SCALE"),
    (LINEAR, '"SGLANG_DET_LINEAR", "0"', '"SGLANG_DET_LINEAR", "1"', "_ENABLED"),
    (LINEAR, "import torch.nn.functional as F", "import fast.functional as F", "<imports>"),
    (LINEAR, "class RowParallelLinear(Linear):", "class RowParallelLinear(torch.nn.Module):", "<layout>"),
    (KERNELS, "def pdl_supported():", "@fast\ndef pdl_supported():", "pdl_supported"),
    ("srt/vision.py", "-1", "0", "srt/vision.py"),                        # not scanned
    ("_det_preset.py", '"SGLANG_DET_XV": "0"', '"SGLANG_DET_XV": "2"', "_det_preset.py"),
])
def test_a_change_without_a_site_is_an_error(tree, file, old, new, name):
    tree.edit(file, old, new)
    assert any(name in text and "has changed since registration" in text for text in tree.code()), tree.code()
    tree.accept(file)
    assert tree.code() == []


def test_a_second_definition_is_a_change(tree):
    """Python takes the last one; the names in the file are the same as before"""
    tree.add(KERNELS, "SCALE = 0.25")
    assert any("SCALE | has changed" in text for text in tree.code())
    tree.add(LINEAR, "def unquantized(x, w):\n    return w")
    assert any("unquantized | has changed" in text for text in tree.code())


@pytest.mark.parametrize("file", ["srt/new.py", "srt/new.cu", "kernels/new.so", "srt/ops/new.cuh", "srt/lib.so.1"])
def test_a_new_file_is_an_error(tree, file):
    tree.path(file).write_text("x = 1\n")
    assert [text.split(" | ")[0] for text in tree.code()] == [file]


def test_other_changes_of_the_file_tree(tree):
    tree.path("srt/vision.py").unlink()
    tree.path("srt/more").symlink_to(tree.path("srt/ops"))
    assert sorted(text.split(" | ")[0] for text in tree.code()) == ["srt/more", "srt/vision.py"]
    tree.path("srt/__pycache__").mkdir()
    tree.path("srt/__pycache__/x.pyc").write_text("")                    # a known limit: Python writes such files itself
    assert len(tree.code()) == 2


def test_without_a_code_table_a_whole_registry_fails(tree):
    del tree.registry["code"]
    assert tree.rules() == ["no_fingerprint"]
    del tree.registry["scope"]                                           # an excerpt for one function: a warning
    assert {f["severity"] for f in tree.report()["findings"] if f["rule"] == "no_fingerprint"} == {"warn"}


def test_accept_stores_what_is_named_and_decides_nothing(tree):
    tree.edit(KERNELS, "SCALE = 0.5", "SCALE = 0.25")
    tree.edit(MODEL, "RowParallelLinear()", "RowParallelLinear(eps=1e-5)")
    tree.add(LINEAR, "def added(x, w):\n    return torch.matmul(x, w)")
    assert tree.accept(f"{KERNELS}:SCALE", "srt/typing_error.py") == ["srt/typing_error.py"]
    assert not any("SCALE" in text for text in tree.code()) and any("TinyModel.__init__" in text for text in tree.code())
    tree.accept("*")
    assert tree.code() == [] and "unregistered" in tree.rules() and "changed" in tree.rules()      # the sites still need a decision


OUTSIDE_ITSELF = [
    ('import os\n\nos.environ["SGLANG_DET_XV"] = "0"', "env SGLANG_DET_XV='0'"), ('os.environ.update({"SGLANG_DET_XV": "0"})', "env"),
    ('os.environ.setdefault("SGLANG_DET_XV", "0")', "env SGLANG_DET_XV='0'"), ('os.putenv("SGLANG_DET_XV", "0")', "env"), ('del os.environ["SGLANG_DET_XV"]', "env"),
    ('os.environ |= {"SGLANG_DET_XV": "0"}', "env"), ("def set_all(names):\n    for k in names:\n        os.environ[k] = '0'", "set_all: env <k>='0'"),
    ("torch.backends.cuda.matmul.allow_tf32 = True", "allow_tf32=True"), ('torch.set_float32_matmul_precision("medium")', "matmul_precision"),
    ("torch.use_deterministic_algorithms(False)", "deterministic"), ("torch.backends.cuda.enable_flash_sdp(True)", "enable_flash_sdp"),
    ("cuda_gemm.ON = True", "sglang.srt.ops.cuda_gemm.ON=True"), ("setattr(torch, 'matmul', print)", "torch.'matmul'"),
    ("torch.Tensor.__add__ = print", "torch.Tensor.__add__=print"), ("F.linear = print", "torch.nn.functional.linear=print"),
]


@pytest.mark.parametrize("code, what", OUTSIDE_ITSELF, ids=[c.split("\n")[-1] for c, _ in OUTSIDE_ITSELF])
@pytest.mark.parametrize("file", [LINEAR, "srt/vision.py"])
def test_a_change_outside_the_file_needs_a_decision(tree, file, code, what):
    """accepting the hash is not enough: the evaluation of the switches would be wrong"""
    tree.add(file, "import os\n\nimport torch\nimport torch.nn.functional as F\nfrom sglang.srt.ops import cuda_gemm\n" + code)
    tree.accept("*")
    found = [text for rule, text in tree.errors() if rule == "state"]
    assert found and all(file in text for text in found) and any(what in text for text in found), tree.errors()
    tree.registry["state"] = [dict(file=file, reason="a test")]
    assert "state" not in tree.rules()


def test_reading_the_environment_is_no_change(tree):
    tree.add(LINEAR, "A = os.environ.get('A'), 'A' in os.environ, os.environ['A'], dict(os.environ), {**os.environ}")
    tree.accept("*")
    assert tree.errors() == []


def test_a_variable_that_the_engine_sets_is_used(tree):
    """the decision about a write can say which value the switches see"""
    tree.registry["state"] = [dict(file=LINEAR, what=["<module>: env SGLANG_DET_LINEAR='0'"], reason="a test", env={"SGLANG_DET_LINEAR": "0"})]
    tree.add(LINEAR, 'os.environ["SGLANG_DET_LINEAR"] = "0"')
    tree.accept("*")
    assert tree.rules() == ["guard"] * 3


def test_a_file_with_operations_behind_an_import_needs_a_decision(tree):
    """no scanned function calls it by name, so the rule `outside` is silent: the files between are walked through"""
    tree.path("srt/bridge.py").write_text("from sglang.srt import engine_ops\n\nOPS = {'norm': engine_ops}\n")
    tree.path("srt/engine_ops.py").write_text("import torch\n\n\ndef norm(x):\n    return x / torch.sqrt(x)\n")
    tree.path(MODEL).write_text("from sglang.srt.bridge import OPS\n" + tree.path(MODEL).read_text())
    tree.accept("*")
    (rule, text), = tree.errors()
    assert rule == "frontier" and text.startswith("srt/engine_ops.py") and "srt/bridge.py" in text
    tree.registry["frontier"] = [dict(file="srt/engine_ops.py", reason="a test")]
    assert tree.errors() == [] and "missing" not in {f["rule"] for f in tree.report()["findings"]}
    tree.registry["frontier"].append(dict(file="srt/gone.py", reason="a test"))
    assert [(f["severity"], f["where"]) for f in tree.report()["findings"] if f["rule"] == "missing"] == [("warn", "srt/gone.py")]


# -- coverage boundaries (see the docstring of source.py): only the hash of the code shows these changes, no rule names the operation ------------------------

LIMITS = {
    "one more call of an engine function that holds sites itself": "    from sglang.srt.ops.kernels import rms_norm\n\n    x = rms_norm(x)",
    "a method of an object whose type is not known": "    x = x.layers.act(x)", "a cast to fp32": "    x = x.to(torch.float32)", "a conversion by assignment": "    w[:] = x",
    "a conversion by copy_": "    w.copy_(x)", "another order of the arguments": "    x, w = w, x", "a number that is handed on": "    w.eps = 1e-5",
}


@pytest.mark.parametrize("line", LIMITS.values(), ids=LIMITS)
def test_limit_only_the_hash_shows_it(tree, line):
    tree.edit(LINEAR, "def unquantized(x, w):\n", f"def unquantized(x, w):\n{line}\n")
    assert tree.errors() == [] and any("unquantized" in text for text in tree.code())
    tree.accept(f"{LINEAR}:unquantized")               # isolate the fingerprint check
    assert tree.all_errors() == []


def test_limit_a_wrong_reason_is_not_noticed(tree):
    tree.entry("sample", "torch.argmax").update(disposition="not_in_path", reason="not true: it runs for every token")
    assert tree.all_errors() == []


def test_limit_other_packages_and_data_files_are_not_looked_at(tree):
    tree.path("srt/config.json").write_text('{"eps": 1e-5}')
    (tree.root / "torch").mkdir()                                        # beside the package: Python would import it in place of torch
    (tree.root / "torch" / "__init__.py").write_text("def tanh(x):\n    return x\n")
    tree.add("srt/vision.py", "import sgl_kernel")
    tree.accept("srt/vision.py")
    assert tree.all_errors() == []


# -- facts, launch settings, all-reduce -----------------------------------------------------------------------------------------------------

def test_a_fact_falls_with_the_function_it_was_read_from(tree):
    tree.registry["facts"] = {"all": {"pdl_supported()": False}}
    assert tree.rules() == ["fact"]                                      # missing fact provenance
    tree.registry["fact_sources"] = {"pdl_supported()": {"from": [f"{KERNELS}:pdl_supported"], "reason": "the preset"}}
    assert tree.errors() == []
    tree.edit(KERNELS, "        return False\n    return torch", "        return True\n    return torch")
    assert tree.rules() == ["fact"]
    tree.accept("*")
    (rule, text), = tree.errors()                                        # the new code is accepted, and it contradicts the fact
    assert rule == "fact" and "returns True" in text


def test_a_fact_about_a_function_that_is_gone(tree):
    tree.registry["facts"] = {"all": {"is_npu()": False}}
    tree.registry["fact_sources"] = {"is_npu()": {"from": [f"{KERNELS}:is_npu"], "reason": "a test"}}
    assert tree.rules() == ["fact"]


@pytest.mark.parametrize("argument, what", [
    ("enable_fp_fusion=False", "enable_fp_fusion=False"), ("**{'enable_fp_fusion': False}", "enable_fp_fusion=False"), ("debug=True", "debug=True"),
    ("enable_fp_fusion=a.fast", "cannot tell what enable_fp_fusion"), ("**({'enable_fp_fusion': False} if a.fast else {})", "cannot tell what enable_fp_fusion"),
    ("**({'enable_fp_fusion': True} if _HALF else {'enable_fp_fusion': False})", "enable_fp_fusion=False"),
])
def test_another_launch_setting_is_an_error(tree, argument, what):
    tree.edit(KERNELS, "launch_pdl=pdl_supported())", f"launch_pdl=pdl_supported(), {argument})")
    tree.edit(KERNELS, "SCALE = 0.5", "SCALE = 0.5\n_HALF = False")
    entry = next(k for k in tree.registry["kernels"] if k["name"] == "_dot_kernel")
    del entry["launch_sites"][0]["fingerprint"]                          # as if a reviewer had accepted the function
    (rule, text), = tree.errors()
    assert rule == "attribute" and what in text and "matmul `launch _dot_kernel`" in text
    entry["attrs"].update(fp_fusion=[True, False], is_debug=[True, False])
    entry["launch_sites"][0]["settings"] = {"enable_fp_fusion": False}   # what a person has read
    assert tree.errors() == []


def test_a_kernel_entry_must_state_the_launch_setting(tree):
    del next(k for k in tree.registry["kernels"] if k["name"] == "_dot_kernel")["attrs"]["fp_fusion"]
    assert tree.rules() == ["attribute"]


def test_a_sum_in_rank_order_is_right_for_two_gpus_only(tree):
    tree.edit(LINEAR, "                return tree_all_reduce(self.group, y)\n",
              "                n = self.group.world_size\n                if n == 4 and _TREE:\n                    return tree_all_reduce(self.group, y)\n"
              "                return tree_all_reduce(self.group, y)\n")
    tree.edit(LINEAR, "class RowParallelLinear", '_TREE = os.environ.get("SGLANG_DET_TREE", "0") == "1"\n\n\nclass RowParallelLinear')
    tree.accept("*")
    now = next(p["fingerprint"] for p in tree.propose() if p["func"] == "RowParallelLinear.forward")
    first = tree.entry("RowParallelLinear.forward", "tree_all_reduce")
    tree.entry("RowParallelLinear.forward", "torch.distributed.all_reduce")["fingerprint"] = first["fingerprint"] = now
    first["ranks"] = [2, 4]
    tree.registry["torch_sites"].append({**first, "n": 1, "ranks": [2]})
    assert tree.rules(gpus=1) == tree.rules(gpus=2) == tree.rules(gpus=4, env={"SGLANG_DET_TREE": "1"}) == tree.rules() == []
    assert [f["severity"] for f in tree.report()["findings"] if f["rule"] == "ranks"] == ["warn"]          # the number of GPUs was not given
    (rule, text), = tree.errors(gpus=4)
    assert rule == "ranks" and "[2] GPUs, but 4 can come here" in text
    assert any("not for 3" in text for _, text in tree.errors(gpus=3))


def test_a_kernel_that_no_tier_may_launch_is_an_error(tree):
    """how the registry holds the all-reduce that adds in rotated rank order"""
    next(k for k in tree.registry["kernels"] if k["name"] == "_add_kernel").update(tier=[], launch_sites=[], reason="rotated order")
    (rule, text), = tree.errors()
    assert rule == "unregistered" and "_add_kernel" in text


# -- names that several imports bind, and other traps found in the real engine ---------------------------------------------------------

def test_a_name_with_two_imports_stands_for_both(tree):
    tree.add(LINEAR, "def added(x, w, a100):\n    if a100:\n        from sgl_kernel import fast_mm\n    else:\n        from sglang.srt.ops.kernels import matmul as fast_mm\n"
                     "    return fast_mm(x, w)")
    (rule, text), = tree.errors()
    assert rule == "unregistered" and "sgl_kernel.fast_mm" in text


def test_the_same_alias_in_two_functions(tree):
    tree.add(LINEAR, "def one(x):\n    import math as m\n\n    return m.sqrt(2.0)\n\n\ndef two(x):\n    import torch as m\n\n    return m.sqrt(x)")
    (rule, text), = tree.errors()
    assert rule == "unregistered" and "two `torch.sqrt`" in text


def test_a_table_that_is_filled_later_is_not_known(tree):
    """an empty dictionary at module level is False when the file is read, but not when the function runs"""
    tree.edit(LINEAR, "def unquantized(x, w):\n    if _ENABLED:\n", "_LOADED = {}\n\n\ndef unquantized(x, w):\n    if not _LOADED:\n")
    assert "guard" in tree.rules()


EVALUATE = [
    ("def f():\n    if g():\n        return 1\n    return 1", 1), ("def f():\n    if g():\n        return 1\n    return 2", source.UNKNOWN),
    ("def f():\n    if g():\n        return 1\n    return True", source.UNKNOWN),
    ("def f():\n    x = 1\n    if g():\n        x = 2\n    return x", source.UNKNOWN), ("def f():\n    x = 1\n    if False:\n        x = 2\n    return x", 1),
    ("def f():\n    if True:\n        if False:\n            return 1\n    return 2", 2),
    ("def f():\n    try:\n        x = 1\n    except ImportError:\n        x = 2\n    return x", source.UNKNOWN),
    ("def f():\n    for x in (1, 2):\n        pass\n    return 1", source.UNKNOWN), ("def f(a=0):\n    return a", 0),
    ("def f():\n    return g() and False", False), ("def f():\n    return g() or False", source.UNKNOWN),
    ("import os\ndef f():\n    return os.environ.get('ON', '0') == '1'", True), ("import os\ndef f():\n    return os.environ['OFF'] == '1'", source.UNKNOWN),
    ("def f():\n    return declared()", 7), ("x = 1\ndef other():\n    global x\n    x = 2\ndef f():\n    return x", source.UNKNOWN),
]


@pytest.mark.parametrize("text, wanted", EVALUATE, ids=range(len(EVALUATE)))
def test_values_of_conditions(tree, text, wanted):
    """the value of f() where g() is not known; a wrong False here would hide live code"""
    tree.path("srt/value.py").write_text(text + "\nRESULT = f()\n")
    engine = source_scan.Engine(str(tree.root))
    ev = source_eval.Evaluator(engine, {"ON": "1"}, {"declared()": 7})
    value = ev.value(engine.modules["srt/value.py"], None, ast.parse("f()", mode="eval").body)
    assert value is wanted or wanted is not source.UNKNOWN and value == wanted


# -- proposals and the command line ------------------------------------------------------------------------------------------------

def test_a_proposal_never_decides(tree):
    assert tree.propose() == []
    tree.add(LINEAR, "def added(x, w):\n    if not _ENABLED:\n        return torch.matmul(x, w)\n    return x.sum()")
    tree.edit(SAMPLER, "torch.argmax(logits, -1)", "torch.argmax(logits, 0)")
    proposed = tree.propose()
    assert {(p["func"], p["call"]) for p in proposed} == {("added", "torch.matmul"), ("added", ".sum"), ("sample", "torch.argmax"), ("sample", "torch.multinomial")}
    assert {p["disposition"] for p in proposed} == {"unknown"} and {p["plan_op"] for p in proposed} == {None}
    assert any("`not _ENABLED`" in p["reason"] for p in proposed)          # a hint for the reviewer, not a decision
    tree.registry["torch_sites"] = [e for e in tree.registry["torch_sites"] if e["func"] != "sample"] + proposed
    assert set(tree.rules()) == {"unknown"}                            # pasting the proposal does not make the check pass


def command(*args, **env):
    return subprocess.run([sys.executable, "-m", "samepath_spec.check.source", *args], capture_output=True, text=True, cwd=ROOT,
                          env={**{k: v for k, v in os.environ.items() if k != "SAMEPATH_ENGINE"}, "PYTHONDONTWRITEBYTECODE": "1", **env})


def test_the_command(tree):
    stored = ["--tier", "xv", "--registry", str(ENGINE / "registry.json")]
    good = command(str(tree.root), *stored)
    assert good.returncode == 0 and json.loads(good.stdout)["ok"]
    assert command(*stored, SAMEPATH_ENGINE=str(tree.root / "sglang")).returncode == 0
    assert command(str(tree.root), *stored, "--propose").stdout.strip() == "[]"
    tree.add(LINEAR, "def added(x, w):\n    return torch.matmul(x, w)")
    bad = command(str(tree.root), *stored)
    assert bad.returncode == 1 and not json.loads(bad.stdout)["ok"]
    proposal = command(str(tree.root), *stored, "--propose")
    assert proposal.returncode == 1 and [p["disposition"] for p in json.loads(proposal.stdout)] == ["unknown"]
    assert command(*stored).returncode != 0 and command(str(tree.root / "nothing"), *stored).returncode != 0


# -- the stored registry of the real engine --------------------------------------------------------------------------------------------

def test_the_stored_registry_is_well_formed():
    r = registry.load("sglang")
    assert not [e for e in r["torch_sites"] if e["disposition"] not in source.DISPOSITIONS or e["disposition"] == "unknown"]
    for e in r["torch_sites"]:
        for case in [e, *e.get("elsewhere", ())]:
            assert case["disposition"] != "bypassed" or case["guard"] in r["guards"], e
            assert case["disposition"] != "plan_op" or case["plan_op"], e
            assert case["disposition"] in ("bypassed", "plan_op") or case.get("reason"), e
            assert set(case.get("assume", ())) <= set(r["assumptions"]), e
    for k in r["kernels"]:
        assert k["attrs"]["pdl"] is False and (k["lang"] in source.PACKAGES) == ("fingerprint" not in k), k
        assert k["lang"] != "triton" or not k["launch_sites"] or "fp_fusion" in k["attrs"], k
    assert all(e["reason"] for part in ("state", "frontier", "outside", "files", "pinned") for e in r[part])
    assert {name for facts in r["facts"].values() for name in facts} == set(r["fact_sources"])


def test_the_stored_decisions_about_the_all_reduce():
    r = registry.load("sglang")
    kernels = {}
    for k in r["kernels"]:
        kernels.setdefault(k["name"], []).append(k)
    assert all(k["tier"] == [] for k in kernels["cross_device_reduce_2stage"])                  # adds in rotated rank order
    state = [e for e in r["state"] if "env" in e]
    assert [(e["file"], e["env"]) for e in state] == [("srt/distributed/parallel_state.py", {"SGLANG_CUSTOM_ALLREDUCE_ALGO": "1stage"})]
    for name in ("all_reduce_1shot_push_kernel", "all_reduce_1shot_pull_kernel", "all_reduce_2shot_pull_kernel", "cross_device_reduce_1stage"):
        assert kernels[name] and all(k["ranks"] == [2] and k["plan_op"] == "all_reduce_tree" for k in kernels[name])
    canonical = {(e["call"], tuple(e["ranks"])) for e in r["torch_sites"] if e["func"] == "GroupCoordinator._canonical_all_reduce" and e.get("plan_op") == "all_reduce_tree"}
    assert canonical == {("tree_all_reduce", (2, 4)), (".custom_all_reduce", (2,)), (".add_", (2,)), (".to", (2,))}


def test_stored_decisions_that_were_wrong_once():
    r = registry.load("sglang")
    assert "srt/layers/layer_boundary/*" in r["scope"] and not any("layer_boundary" in e["file"] for e in r["outside"])      # around every layer
    (qknorm,) = [k for k in r["kernels"] if k["name"] == "parallel_qknorm_across_head"]
    assert qknorm["tier"] == qknorm["launch_sites"] == []                                      # MiniMax-M2 only
    assert {k["plan_op"] for k in r["kernels"] if k["name"] in ("example_meta_kernel", "memcpy_kernel")} == {None}


real_engine = pytest.mark.skipif(not os.environ.get("SAMEPATH_ENGINE"), reason="SAMEPATH_ENGINE is not set")


@real_engine
def test_every_kernel_of_the_registry_is_in_the_engine():
    root = Path(source.Engine(os.environ["SAMEPATH_ENGINE"]).root)
    text = "\n".join(p.read_text(errors="ignore") for p in root.rglob("*") if p.suffix in (".py", ".hip", ".cu", ".cuh", ".h", ".hpp"))
    words = set(re.findall(r"\w+", text))
    for k in source.load()["kernels"]:
        if k["lang"] not in source.PACKAGES and (root / k["file"]).exists():          # an installed package has no kernels/aot
            assert {w for x in (k["name"], *k.get("entry", ())) for w in x.split(".")[-1].split("*") if len(w) > 3 and not w.startswith("kernel_cutlass")} <= words, k["name"]
        assert k["launch_sites"] or not k["tier"], f"{k['name']}: a tier but no launch"


@real_engine
@pytest.mark.parametrize("tier, gpus, env, wrong", [
    ("xv", 1, {}, set()), ("xv", 4, {}, set()), ("xv", 4, {"SGLANG_DET_CANON_AR": "0"}, {"requires", "ranks", "guard"}),
    ("xv", 4, {"SGLANG_DET_TP_KGRID_TREE": "0"}, {"ranks", "guard"}),
    ("family", 4, {}, set()),
])
def test_the_real_engine(tier, gpus, env, wrong):
    report = source.check(os.environ["SAMEPATH_ENGINE"], tier=tier, gpus=gpus, env=env)
    assert {f["rule"] for f in report["findings"] if f["severity"] == "error"} == wrong, report["findings"][:20]


@real_engine
def test_the_stored_lists_are_those_of_the_engine():
    """`writes` and `reached` are stored, because finding them takes a minute"""
    stored, engine = registry.load("sglang"), source_scan.Engine(os.environ["SAMEPATH_ENGINE"])
    scope = [rel for rel in engine.modules if any(source.fnmatch.fnmatchcase(rel, p) for p in stored["scope"])]
    assert source_tree.build(engine, scope) == stored["code"]


Q3, LAST = "srt/models/qwen3.py", "        hidden_states = ffn_exit.finish(hidden_states)\n        return hidden_states\n"
ATTACKS = [                                                              # (file, old, new, rule that must see it, what it must name)
    ("srt/layers/attention/det_canon_attention.py", "return 64 if d <= 256 else 32", "return 32", "code", "n_t_for"),
    ("srt/layers/det_gumbel.py", "\nDELTA = 0.01\n", "\nDELTA = 0.0\n", "code", "DELTA"),
    ("srt/layers/attention/linear/gdn_det_grid.py", '_FP_FUSION_KW = {"enable_fp_fusion": False} if', '_FP_FUSION_KW = {"enable_fp_fusion": True} if', "code", "_FP_FUSION_KW"),
    ("srt/layers/layer_boundary/residual/add_norm.py", "        return norm(hidden_states, residual)", "        residual = residual + hidden_states\n        return norm(residual), residual",
     "unregistered", "layer_boundary/residual/add_norm.py"),
    ("srt/batch_invariant_ops/batch_invariant_ops.py", "def is_batch_invariant_mode_enabled():\n    return _batch_invariant_MODE", "def is_batch_invariant_mode_enabled():\n    return False",
     "fact", "is_batch_invariant_mode_enabled"),
    ("srt/distributed/parallel_state.py", 'os.environ["SGLANG_CUSTOM_ALLREDUCE_ALGO"] = "1stage"', 'os.environ["SGLANG_CUSTOM_ALLREDUCE_ALGO"] = "2stage"', "state", "'2stage'"),
    ("srt/models/qwen3.py", "\nclass Qwen3Attention(nn.Module):", "\ntorch.backends.cuda.matmul.allow_tf32 = True\n\n\nclass Qwen3Attention(nn.Module):", "state", "allow_tf32=True"),
    (Q3, LAST, LAST.replace("        return", "        hidden_states = hidden_states.half().bfloat16()\n        return"), "unregistered", "Qwen3DecoderLayer.forward `.half`"),
    ("srt/models/qwen2.py", "        for i in range(self.start_layer, self.end_layer):\n            if i in self.layers_to_capture:", "        for i in reversed(range(self.start_layer, self.end_layer)):\n"
     "            if i in self.layers_to_capture:", "changed", "Qwen2Model.forward"),
]


@real_engine
def test_attacks_on_the_real_engine(tmp_path):
    """Validate independent changes across the registered source tree"""
    engine = source_scan.Engine(os.environ["SAMEPATH_ENGINE"])
    root = tmp_path / "sglang"
    shutil.copytree(engine.root, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    for file, old, new, _, _ in ATTACKS:
        text = (root / file).read_text()
        assert text.count(old) == 1, (file, old)
        (root / file).write_text(text.replace(old, new))
    errors = [(f["rule"], f["where"] + " | " + f["what"]) for f in source.check(str(root), gpus=1)["findings"] if f["severity"] == "error"]
    for *_, rule, name in ATTACKS:
        assert any(r == rule and name in text for r, text in errors), (rule, name, errors[:40])


@real_engine
def test_an_installed_package_is_read_with_a_warning(tmp_path):
    """a wheel has no source of sgl_kernel and holds compiled extensions; anything else that is new or gone stays an error"""
    root = tmp_path / "sglang"
    shutil.copytree(source_scan.find_package(os.environ["SAMEPATH_ENGINE"]), root, copy_function=os.symlink, ignore=shutil.ignore_patterns("__pycache__", "aot"))
    (root / "_version.py").write_text("version = '0'\n")
    report = source.check(str(root), gpus=1)
    assert report["ok"] and "wheel" in {f["rule"] for f in report["findings"]}, report["findings"][:10]
    (root / "extra.py").write_text("")
    errors = [f["where"] for f in source.check(str(root), gpus=1)["findings"] if f["severity"] == "error"]
    assert errors == ["extra.py"]
