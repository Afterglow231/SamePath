"""One vocabulary: the plan, the reference, the checks and the registry name the same operators. test_plan.py holds the plan's side of this (rule
names, reference functions). Here are the pairs that no single part owns."""
import json

import pytest

from samepath_spec import plan, registry
from samepath_spec.check import binary, bits, faults, runtime, source

REGISTRY = registry.load()
XV = {e["op"] for e in plan.operators("xv")}
FAMILY = {e["op"] for e in plan.operators("family")}
# The engine runs these with others in one kernel or as a call of another operator's kernels; the registry gives the kernel the name of the operator
# that decides its order of additions: gdn_inproj -> linear, gdn_gate and gdn_l2norm -> gdn_recurrence.
INSIDE_OTHERS = {"gdn_inproj", "gdn_gate", "gdn_l2norm"}
# These run in Gemma models only, which this engine does not serve under a tier. The plan has them for the TPU version.
OTHER_ENGINE = {"gelu_mul", "moe_router_gemma4", "norm_residual_scale", "softcap"}


def registered(tier):
    sites = [s for s in REGISTRY["torch_sites"] if tier in s.get("tier", [tier])]
    entries = [k for k in REGISTRY["kernels"] if tier in k["tier"]] + sites + [x for s in sites for x in s.get("elsewhere", ())]
    return {e.get("plan_op") for e in entries} - {None}


def test_the_registry_uses_the_names_of_the_plan():
    assert registered("xv") == XV - INSIDE_OTHERS - OTHER_ENGINE
    assert registered("family") == FAMILY - INSIDE_OTHERS
    assert not FAMILY & OTHER_ENGINE


def test_the_test_vectors_cover_every_xv_entry():
    """operators and functions: each has generated cases, and each case runs the reference that the plan names"""
    names = XV | {e["op"] for e in plan.functions("xv")}
    made = set(bits.GENERATORS) | {"fn_" + f for f in bits._FUNCTIONS} | {"fn_sum", "fn_cumsum"}
    assert names == made & names, names - made
    assert set(bits.GENERATORS) <= names


@pytest.mark.parametrize("e", plan.operators(), ids=lambda e: f"{e['op']}-{e['tier']}")
def test_every_operator_can_be_judged_by_the_binary_check(e):
    rules = binary.rules_for(e["tier"], e["compiled_rules"])
    assert "no_pdl_launch" in rules and "known_instruction" in rules        # no operator may take these away


def test_every_registered_kernel_can_be_judged():
    """a kernel with a plan operator gets the rules of that operator, in each tier it is registered for"""
    for k in REGISTRY["kernels"]:
        for t in k["tier"]:
            if k["plan_op"] and k["plan_op"] in (XV if t == "xv" else FAMILY):
                assert binary.rules_for(t, plan.get(k["plan_op"], t)["compiled_rules"])


def test_all_checks_read_one_registry():
    assert {str(source.REGISTRY), str(binary.REGISTRY), str(runtime.REGISTRY)} == {registry.path()}


def test_the_fault_index_names_operators_and_rules_that_exist():
    index = json.loads((faults.FAULTS / "index.json").read_text())
    for f in index["faults"]:
        for s in (f["samples"].get(c) for c in ("binary",)):
            if s and s["rule"]:
                assert s["rule"] in binary.RULES or s["rule"] in ("same_arithmetic_on_every_gpu", "wrong_arch")
    for path in faults.FAULTS.glob("*/registry.json"):
        for k in json.loads(path.read_text())["kernels"]:
            assert all(plan.has(k["plan_op"], t) for t in k["tier"]), path
