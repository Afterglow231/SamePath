"""The numerics plan as data: its format, its hash, and that every name in it exists somewhere else.

With SAMEPATH_ENGINE=<checkout of the engine> the source names and the coefficients are compared with the engine too."""
import ast
import copy
import inspect
import json
import logging
import os
import re
from pathlib import Path

import pytest

from samepath_spec import plan
from samepath_spec.check import binary, source_scan

ENTRIES = plan.load()
ENGINE = os.environ.get("SAMEPATH_ENGINE") and Path(source_scan.find_package(os.environ["SAMEPATH_ENGINE"]))
FIXED_NAMES = """embed linear lm_head rmsnorm qk_norm_rope rope silu_mul gelu_mul sigmoid_gate_mul residual_add softcap attention gdn_inproj gdn_conv
gdn_recurrence gdn_out moe_router moe_experts moe_combine log_softmax top_k_top_p_mask sample all_reduce_tree""".split()   # DESIGN.md
label = lambda e: f"{e['op']}-{e['tier']}"
every_entry = pytest.mark.parametrize("e", ENTRIES, ids=label)
engine_only = pytest.mark.skipif(not ENGINE, reason="SAMEPATH_ENGINE is not set: the plan is not compared with the engine's source")


# ------------------------------------------------------------------------------------------------------------ format
@every_entry
def test_entry_is_valid(e):
    schema = plan.read_json(plan.HERE / "schema.json")
    assert plan.schema_errors([e], schema, schema) == []
    assert plan.entry_errors(e, "entry") == []


def test_every_operator_of_the_design_has_an_xv_entry():
    assert set(FIXED_NAMES) <= {e["op"] for e in plan.operators("xv")}


def test_only_sampling_leaves_a_step_of_the_xv_tier_to_the_hardware():
    assert [e["op"] for e in plan.load() if e["tier"] == "xv" and any(s.get("hw") for s in e["steps"])] == ["sample"]


def test_family_entries_with_hardware_steps_say_what_the_reference_lacks():
    for e in plan.operators("family"):
        if any(s.get("hw") for s in e["steps"]):
            assert e["ref_note"] and (e["ref"] is None or e["op"] == "sample")


def _drop(k):
    return lambda e: e.pop(k)


def _set(path, value):
    def change(e):
        for k in path[:-1]:
            e = e[k]
        e[path[-1]] = value
    return change


BROKEN = {
    "missing field": (_drop("steps"), "missing field 'steps'"),
    "unknown field": (_set(["speed"], 1), "unknown field 'speed'"),
    "unknown dtype": (_set(["inputs", 0, "dtype"], "fp16"), "not one of"),
    "unknown rounding": (_set(["steps", 0, "round"], "nearest"), "not one of"),
    "unknown reduction": (_set(["reduction", "kind"], "sum"), "not one of"),
    "reduction without its parameter": (lambda e: e["reduction"].pop("group"), "must state 'group'"),
    "bool where an integer belongs": (_set(["reduction", "group"], True), "expected integer"),
    "null reference without a reason": (lambda e: (e.pop("ref_note", None), e.update(ref=None)), "ref_note"),
    "badly written reference": (_set(["ref"], "samepath_spec.ref.ops.linear"), "does not match"),
    "version of the other tier": (_set(["version"], "family-1"), "does not name the tier"),
    "version without a number": (_set(["version"], "xv-0"), "does not match"),
    "empty source without a reason": (_set(["source"], []), "source_note"),
    "hardware rounding without hw": (_set(["steps", 0, "round"], "hardware"), "hw must be true"),
    "rounding to fp32 that gives an integer": (_set(["steps", 1, "round"], "rn_fp32"), "cannot give int32"),
    "function that is not declared": (_set(["steps", 0, "fn"], ["fn_exp2"]), "not listed in uses"),
    "function that is never used": (_set(["uses"], ["fn_exp2"]), "no step names it"),
    "no graph rule": (_set(["graph_rules"], []), "at least one graph rule"),
    "infinite number": (_set(["params", "x"], float("inf")), "not finite"),
}


@pytest.mark.parametrize("change, message", BROKEN.values(), ids=BROKEN)
def test_a_broken_entry_is_refused(tmp_path, change, message):
    e = copy.deepcopy(plan.get("linear"))
    change(e)
    text = json.dumps([e])
    (tmp_path / "a.json").write_text(text)
    with pytest.raises(plan.PlanError, match="Infinity is not allowed" if "Infinity" in text else re.escape(message)):
        plan.load_dir(tmp_path)
    if "Infinity" in text:   # the reader refuses it; the entry check must do so on its own as well
        assert any(message in m for m in plan.entry_errors(e, "entry"))


def test_other_broken_files_are_refused(tmp_path):
    e = plan.get("rope")
    for text, message in (("[]", "at least 1"), ("{}", "expected array"), ("[{]", "Expecting"), (json.dumps([e, e]), "also defined"), ('[{"op": "a", "op": "b"}]', "repeated key"),
                          (json.dumps([plan.get("softcap")]), "does not define")):
        (tmp_path / "a.json").write_text(text)
        with pytest.raises(plan.PlanError, match=message):
            plan.load_dir(tmp_path)
    with pytest.raises(plan.PlanError, match="no plan files"):
        plan.load_dir(tmp_path / "empty")
    with pytest.raises(plan.PlanError, match="does not know"):
        plan.schema_errors(1, {"maximum": 3}, {})


# ------------------------------------------------------------------------------------------------------------ hash
def _leaves(value, path=()):
    if isinstance(value, (dict, list)):
        for k, v in value.items() if isinstance(value, dict) else enumerate(value):
            yield from _leaves(v, path + (k,))
    else:
        yield path, value


@pytest.mark.parametrize("tier", plan.TIERS)
def test_the_hash_sees_every_numeric_field(tier):
    entries = [e for e in ENTRIES if e["tier"] == tier]
    before, seen = plan.hash_entries(entries), 0
    assert before == plan.plan_hash(tier) == plan.hash_entries(entries[::-1])
    for i, e in enumerate(entries):
        for path, v in _leaves(e):
            x = copy.deepcopy(e)
            _set(path, not v if isinstance(v, bool) else v + 1 if isinstance(v, int) else v * 1.0000001 + 1e-30 if isinstance(v, float) else "?" if v is None else v + "?")(x)
            numeric = path[0] in plan.NUMERIC_FIELDS and path[-1] != "note"
            assert (plan.hash_entries(entries[:i] + [x] + entries[i + 1:]) != before) == numeric, (label(e), path)
            seen += numeric
    assert seen > 100
    assert plan.hash_entries(entries[1:]) != before


# ------------------------------------------------------------------------------------------------------------ names that must exist elsewhere
@pytest.mark.parametrize("e", [e for e in ENTRIES if e["ref"]], ids=label)
def test_reference_function_exists_and_takes_these_inputs(e):
    f = plan.resolve(e["ref"])
    parameters = inspect.signature(f).parameters
    missing = [i["name"] for i in e["inputs"] if i["name"] not in parameters]
    assert missing == ([] if (e["op"], e["tier"]) != ("sample", "family") else ["logits"])         # this reference starts at the log-probabilities
    assert set(e.get("ref_args", ())) <= set(parameters)


def test_a_reference_that_does_not_exist_is_an_error():
    for ref in ("samepath_spec.ref.ops:no_such_function", "samepath_spec.no_such_module:linear"):
        with pytest.raises(plan.PlanError):
            plan.resolve(ref)


def test_compiled_rules_exist():
    for e in ENTRIES:
        binary.rules_for(e["tier"], e["compiled_rules"])   # ValueError for a name it does not know
    with pytest.raises(ValueError):
        binary.rules_for("xv", ["no_such_rule"])


def test_graph_rules_exist_and_name_the_same_operators():
    pytest.importorskip("torch", reason="check/graph.py needs torch")
    from samepath_spec.check import graph
    problems = []

    class Cover:
        error = staticmethod(lambda *a: problems.append(a))
    graph.check_plan(Cover, plan)
    assert problems == []
    known = {r.name for r in graph.RULES} | {"not_in_graph"}
    assert set(plan.graph_rules()) <= known


# ------------------------------------------------------------------------------------------------------------ output
def test_markdown_has_every_operator_and_step(capsys):
    assert plan.main(["--md"]) == 0
    text = capsys.readouterr().out
    for e in ENTRIES:
        assert f"## `{e['op']}` ({e['version']})" in text
        assert all(s["do"].replace("|", "\\|") in text for s in e["steps"])
    rows = [r for r in text.splitlines() if r.startswith("|")]
    assert {len(re.findall(r"(?<!\\)\|", r)) for r in rows} == {5, 7}   # no text breaks a table


def test_command_line(capsys):
    assert plan.main(["--hash", "--tier", "xv"]) == 0
    assert capsys.readouterr().out.split() == ["xv", plan.version("xv"), plan.plan_hash("xv")]
    assert plan.main(["--json", "linear"]) == 0
    assert json.loads(capsys.readouterr().out) == plan.get("linear")
    assert plan.main(["--json", "nothing"]) == 1


# ------------------------------------------------------------------------------------------------------------ the engine
def _python_names(path):
    names = set()

    def walk(node, prefix):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                names.add(prefix + n.name)
                walk(n, prefix + n.name + ".")
            else:
                walk(n, prefix)
    walk(ast.parse(path.read_text()), "")
    return names


@engine_only
@every_entry
def test_source_functions_exist(e):
    for s in e["source"]:
        file, name = s.split(":")
        path = ENGINE / file
        if file.endswith(".py"):
            assert any(n == name or n.endswith("." + name) for n in _python_names(path)), s
        else:
            assert re.search(rf"\b{name}\s*\(", path.read_text()), s


def _engine_function(file, name):
    text = (ENGINE / file).read_text()
    return next(ast.get_source_segment(text, n) for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name == name)


@engine_only
def test_near_zero_rule_is_that_of_the_engine():
    """Run the engine's own function on the CPU: for which K it sets a block to zero, and at which size"""
    torch, np = pytest.importorskip("torch"), pytest.importorskip("numpy")
    from samepath_spec.ref import ops
    scope = {"torch": torch, "logger": logging.getLogger("engine")}
    exec(_engine_function("srt/batch_invariant_ops/xa_bal8.py", "_flush_tiny"), scope)
    for K in (128, 192, 256, 300):
        w = np.zeros((3, K), np.uint16)
        w[:, -1] = (127 - 64) << 7, ((127 - 64) << 7) - 1, (127 - 70) << 7      # at the threshold, just below it, far below it
        mine, theirs = w.copy(), torch.from_numpy(w.view(np.int16)).view(torch.bfloat16)
        scope["_flush_tiny"](theirs, "w")
        x = np.full((1, K), (127 + 20) << 7, np.uint16)
        assert (ops.linear(x, mine) == ops.linear(x, w, flush_tiny=False)).all() and (w != mine).any() == (K % 128 == 0), K


@engine_only
def test_limits_that_name_engine_code_still_hold():
    """A limit describes a place where the engine's source does something else than the plan. If this fails, the engine changed: check the new
    form against the plan and drop the limit. The solve was such a place in an earlier version: it picks a row with a plain sum now."""
    for file, name in (("srt/layers/attention/linear/gdn_incr.py", "gdn_incr_kkt_row_kernel"), ("kernels/ops/attention/fla/chunk_fwd.py", "chunk_gated_delta_rule_fwd_kkt_solve_kernel")):
        text = _engine_function(file, name)
        assert "tl.sum(tl.where((o_i == i" in text and not re.search(r"_[rs]sum\(tl\.where\(\(o_i == it?\)", text)
    assert "if HAS_EAGLE_TREE_CUSTOM_ATTN_MASK:" in _engine_function("kernels/ops/mamba/causal_conv1d_triton.py", "_causal_conv1d_update_kernel")
    assert any("tree of drafts" in limit for limit in plan.get("gdn_conv")["limits"])


@engine_only
def test_coefficients_are_those_of_the_engine():
    text = (ENGINE / "srt/batch_invariant_ops/xv_math.py").read_text()
    engine = {float(m) for m in re.findall(r"(?<![\w.])-?\d+\.\d+(?:e-?\d+)?|-?\d+e-\d+", text)} | {float(int(m, 16)) for m in re.findall(r"0x[0-9A-F]{8}\b", text)}
    ours = [v for e in plan.functions("xv") if e["source"] for path, v in _leaves(e.get("params", {})) if isinstance(v, float) or path[-1] == "seed"]
    assert len(ours) > 25 and [v for v in ours if v not in engine] == []
