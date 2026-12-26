"""L1b: every rule on a small input, the two historic compiler faults, and the cases that must not pass silently."""
import glob
import gzip
import json
import os
import pathlib
import re
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from samepath_spec.check import binary as B  # noqa: E402

DATA = ROOT / "tests" / "data" / "binary"


def ptx(body, target="sm_90", name="k", extra=""):
    return f".version 8.5\n.target {target}\n.address_size 64\n{extra}\n.visible .entry {name}(\n\t.param .u64 {name}_param_0\n)\n{{\n{body}\n\tret;\n}}\n"


def kinds(build):
    return {k for k, n in ((x[0], n) for x, n in build.kinds.items()) if n > 0}


def rules(builds, tier="xv", severity="error", **kw):
    return sorted({f["rule"] for b in builds for f in B.judge(b, None, tier, **kw) if f["severity"] == severity})


def of_ptx(body, **kw):
    return B.read_ptx(ptx(body, **kw), "k.ptx")[0]


# ---------------------------------------------------------------- tables
def test_every_kind_is_forbidden_by_a_rule_except_exact_division():
    named = set().union(*B.RULES.values())
    assert named <= set(B.KINDS)
    assert set(B.KINDS) - named == {"div"}                  # correctly rounded: nothing to forbid
    assert all(set(r) <= set(B.RULES) and set(r.values()) <= {"error", "warn"} for r in B.TIER_RULES.values())


def test_a_rule_named_by_the_operator_is_an_error_and_allow_removes_it():
    assert B.rules_for("xv")["no_ftz"] == "warn"
    assert B.rules_for("xv", ["no_ftz"])["no_ftz"] == "error"
    assert "no_half_arithmetic" not in B.rules_for("xv", ["allow_half_arithmetic"])
    assert "round_to_nearest" not in B.rules_for("xv", ["allow_directed_rounding"])
    for wrong in ("no_such_rule", "allow_such_rule", "allow_ftz_floors"):
        with pytest.raises(ValueError):
            B.rules_for("xv", [wrong])


# ---------------------------------------------------------------- PTX
@pytest.mark.parametrize("op, want", [
    ("fma.rn.f32", set()), ("add.rn.f32", set()), ("mul.rn.f32x2", set()), ("fma.rn.f32.bf16", set()), ("add.rn.f32.bf16", set()),
    ("add.s64", set()), ("mul.wide.u32", set()), ("mad.lo.s64", set()), ("cvt.f32.bf16", set()), ("cvt.rn.bf16x2.f32", set()), ("max.f32", set()),
    ("cvt.rzi.s32.f32", set()), ("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32", {"tc_int8"}),
    ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", {"tc_bf16"}), ("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32", {"tc_tf32"}),
    ("wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8", {"tc_int8"}), ("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16", {"tc_float"}),
    ("wgmma.fence.sync.aligned", set()), ("tcgen05.mma.cta_group::1.kind::tf32", {"tc_tf32"}), ("tcgen05.mma.cta_group::1.kind::i8", {"tc_int8"}),
    ("tcgen05.mma.cta_group::2.kind::mxf8f6f4", {"tc_float"}),
    ("add.f32", {"unqualified"}), ("mul.f32x2", {"unqualified"}), ("add.rz.ftz.f32", {"directed", "ftz"}), ("mul.rn.bf16x2", {"half"}), ("add.rn.f16", {"half"}),
    ("div.full.f32", {"approx"}), ("rsqrt.approx.ftz.f32", {"approx", "ftz"}), ("ex2.approx.f32", {"approx"}), ("div.rn.f32", {"div"}), ("sqrt.rn.f32", {"div"}),
    ("cvt.rmi.ftz.f32.f32", {"ftz_floor"}), ("cvt.rmi.f32.f32", set()), ("cvt.rz.f16.f32", {"directed"}), ("cvt.rn.e4m3x2.f32", {"fp8"}),
    ("atom.global.add.f32", {"float_atomic"}), ("atom.global.add.u32", set()), ("griddepcontrol.wait", {"pdl"}),
    # not in the tables: must be reported, also when only the type is new
    ("fancy.rn.f32", {"unknown"}), ("fmsub.rn.f32", {"unknown"}), ("add.rn.f24", {"unknown"}), ("mul.rn.tf64x2", {"unknown"}), ("quux.s32", {"unknown"}), ("mma.sync", {"unknown"}),
])
def test_ptx_kinds(op, want):
    assert B.ptx_kinds(op) == want


def test_separate_multiply_and_add_that_the_assembler_may_fuse():
    fusible = "\tmul.f32 %r1, %r2, %r3;\n\tmov.b32 %r9, %r1;\n\tadd.f32 %r4, %r9, %r5;"
    assert "no_implicit_contraction" in rules(of_ptx(fusible))
    assert rules(of_ptx(fusible.replace("mul.f32", "mul.rn.f32"))) == []          # one rounding modifier is enough (seen with ptxas, below)
    assert rules(of_ptx("\tadd.f32 %r4, %r2, %r5;")) == []
    assert rules(of_ptx("\tadd.f32 %r4, %r2, %r5;"), severity="warn") == ["no_unqualified_rounding"]
    # the product reaches the add over the back edge of a loop
    assert "no_implicit_contraction" in rules(of_ptx("$L1:\n\tadd.f32 %r4, %r1, %r5;\n\tmul.f32 %r1, %r2, %r3;\n\tbra $L1;"))


def test_the_whole_kernel_is_read_past_a_call_block():
    """A call sequence closes with a brace at column 0. Cutting there once hid the TF32 instructions of a real kernel."""
    body = "\t{ \n\tcall.uni __assertfail, (p);\n}\n\ttcgen05.mma.cta_group::1.kind::tf32 [ %r1 ], %u2;"
    assert rules(of_ptx(body, target="sm_100a")) == ["no_float_tensor_core"]


def test_call_of_code_that_is_not_in_the_file():
    assert rules(of_ptx("\tcall.uni (r0), mystery, (p0);")) == ["known_instruction"]
    lib = ".func (.param .b32 r) helper(.param .b32 a)\n{\n\tsin.approx.f32 %f1, %f2;\n\tret;\n}\n"
    assert rules(of_ptx("\tcall.uni (r0), helper, (p0);", extra=lib)) == ["no_approx_math"]


def test_truncated_or_empty_ptx_is_unreadable(tmp_path):
    for i, text in enumerate(("", ".version 8.5\n.target sm_90\n", ptx("\tadd.rn.f32 %r1, %r2, %r3;")[:-12])):
        p = tmp_path / f"{i}.ptx"
        p.write_text(text)
        assert rules(B.read_file(str(p))) == ["unreadable"], text


def test_launch_order():
    wait, release = "\tgriddepcontrol.wait;\n", "\tgriddepcontrol.launch_dependents;\n"
    load, store = "\tld.global.nc.f32 %f1, [%rd1];\n", "\tst.global.f32 [%rd2], %f1;\n"
    found = lambda body: rules(of_ptx(body))
    assert found(wait + load + store + release) == []
    assert found(wait + release + load + store) == ["no_early_release"]
    assert found(load + wait + store) == ["no_early_read"]
    assert found(wait + "$L1:\n" + load + store + release + "\t@%p1 bra $L1;\n") == ["no_early_release"]      # the loop writes again after the release
    # Require safe instruction order even when launch metadata disables PDL.
    both, = of_ptx(load + wait + release + store)
    for pdl, severity in ((False, "error"), (True, "error"), (None, "error")):
        fs = B.judge(both, {"k": [dict(reg(), attrs={"pdl": pdl})]}, "xv")
        assert {f["severity"] for f in fs if f["rule"] in ("no_early_release", "no_early_read")} == {severity}


# ---------------------------------------------------------------- a Triton cache entry
def entry(tmp_path, body, llir, **meta):
    """meta: what is in the .json; launch_pdl is False unless given, launch_pdl=None leaves it out"""
    d = tmp_path / "xa_dot" / f"E{len(list(tmp_path.glob('xa_dot/*')))}"
    d.mkdir(parents=True)
    (d / "k.ptx").write_text(ptx(body))
    if llir is not None:
        (d / "k.llir").write_text(llir)
    meta = {"launch_pdl": False, "num_warps": 4, **meta}
    (d / "k.json").write_text(json.dumps({k: v for k, v in meta.items() if v is not None}))
    return B.read_file(str(d / "k.ptx"))


def test_fused_operations_must_be_in_the_llvm_ir(tmp_path):
    fma = "\tfma.rn.f32 %r1, %r2, %r3, %r4;\n"
    one = "  %5 = tail call float @llvm.fma.f32(float %1, float %2, float %3)\n"
    assert rules(entry(tmp_path, fma, one)) == []
    assert rules(entry(tmp_path, fma * 2, one)) == ["no_implicit_contraction"]
    assert rules(entry(tmp_path, fma * 4, one.replace(".f32(float", ".v4f32(<4 x float>"))) == []
    assert rules(entry(tmp_path, fma * 2, '  call float asm "fma.rm.ftz.f32 $0; fma.rn.f32 $0", "=f,f"(float %1)\n')) == []
    assert rules(entry(tmp_path, fma, None)) == ["no_implicit_contraction"]        # nothing says who wrote it


def test_both_forms_of_a_libm_operation_count_once(tmp_path):
    twice = "".join(f"  %{i} = tail call float @llvm.nvvm.fma.rn{f}.f(float %1, float %2, float %3)\n" for i, f in enumerate((".ftz", "")))
    assert rules(entry(tmp_path, "\tfma.rn.ftz.f32 %r1, %r2, %r3, %r4;\n", twice)) == []
    assert rules(entry(tmp_path, "\tfma.rn.ftz.f32 %r1, %r2, %r3, %r4;\n" * 2, twice)) == ["no_implicit_contraction"]


def test_a_fused_operation_that_was_taken_apart(tmp_path):
    ir = "  %5 = tail call float @llvm.fmuladd.f32(float %1, float %2, float %3)\n"
    assert rules(entry(tmp_path, "\tmul.rn.f32 %r1, %r2, %r3;\n\tadd.rn.f32 %r4, %r1, %r5;", ir)) == ["no_split_fma"]


def test_a_build_made_for_an_overlapping_launch(tmp_path):
    for tier in ("xv", "family"):
        assert rules(entry(tmp_path, "\tgriddepcontrol.wait;", "", launch_pdl=True), tier) == ["no_pdl_launch"]
        assert rules(entry(tmp_path, "\tgriddepcontrol.wait;", "", launch_pdl=False), tier) == []
        late = "\tld.global.f32 %f1, [%rd1];\n\tgriddepcontrol.wait;"
        assert rules(entry(tmp_path, late, "", launch_pdl=False), tier) == []
        assert rules(entry(tmp_path, late, "", launch_pdl=True), tier) == ["no_early_read", "no_pdl_launch"]
        assert rules(entry(tmp_path, late, "", launch_pdl=None), tier) == ["no_early_read", "no_pdl_launch"]      # nothing says how it is launched


def test_division_by_a_power_of_two_carries_its_divisor():
    b = of_ptx("\tmov.b32 %r5, 0f43000000;\n\tdiv.full.f32 %r1, %r2, %r5;\n\tdiv.full.f32 %r3, %r2, 0f40400000;")[0]
    assert {i for k, i in b.kinds if k == "approx"} == {"div.full.f32 by 128", "div.full.f32"}


def test_flushing_floor():
    """floor of a subnormal differs with and without the flush; the argument x + 0.5 of xv_exp2 cannot be one"""
    floor = "\tcvt.rmi.ftz.f32.f32 %r3, %r2;"
    assert rules(of_ptx(floor), severity="warn") == ["no_ftz_floor"]
    assert rules(of_ptx("\tadd.rn.f32 %r2, %r1, 0f3F000000;\n" + floor), severity="warn") == []
    assert rules(of_ptx("\tmov.b32 %r9, 0f3F000000;\n\tadd.rn.f32 %r2, %r1, %r9;\n" + floor), severity="warn") == []
    assert rules(of_ptx("\tadd.rn.f32 %r2, %r1, 0f3F000000;\n\tadd.rn.f32 %r2, %r1, %r1;\n" + floor), severity="warn") == ["no_ftz_floor"]


# ---------------------------------------------------------------- historic fault (a): fp32 dot compiled to TF32 tensor cores on sm_100
@pytest.fixture
def real_kernel(tmp_path):
    """recompute_w_u_fwd_kernel of the xv recurrence: the PTX of Triton 3.7.1 for two GPUs, from one source"""
    out = {}
    for a in ("90", "100"):
        out[a] = tmp_path / f"sm{a}.ptx"
        out[a].write_bytes(gzip.decompress((DATA / f"recompute_w_u.sm{a}.ptx.gz").read_bytes()))
    return out


def test_tf32_fault_of_the_real_kernel(real_kernel):
    good, sums = B.read_ptx(real_kernel["90"].read_text(), "sm90")
    assert rules(good) == [] and sums["recompute_w_u_fwd_kernel"]["fma"] == 2064
    bad, _ = B.read_ptx(real_kernel["100"].read_text(), "sm100")
    assert rules(bad) == ["no_float_tensor_core"]
    assert bad[0].kinds["tc_tf32", "tcgen05.mma.cta_group::1.kind::tf32"] == 16
    assert B.same_arithmetic(str(real_kernel["90"]), str(real_kernel["100"])) == [("fma", 2064, 16)]


def test_an_addition_that_only_one_gpu_makes(tmp_path):
    """fault 02: the same fused operations, and 8 additions more. No instruction is forbidden, only the comparison sees it."""
    folder = ROOT / "faults" / "02_dot_add_fusion"
    assert B.same_arithmetic(str(folder / "good_sm90.ptx"), str(folder / "bad_sm100.ptx")) == [("add", 0, 8)]
    packed = tmp_path / "packed.ptx"
    packed.write_text(ptx("\tadd.rn.f32x2 %rd1, %rd2, %rd3;", target="sm_100a"))
    plain = tmp_path / "plain.ptx"
    plain.write_text(ptx("\tadd.rn.f32 %r1, %r2, %r3;\n\tadd.rn.f32 %r4, %r5, %r6;"))
    assert B.same_arithmetic(str(plain), str(packed)) == []


def test_two_builds_of_one_kernel(tmp_path):
    """--pair reports the difference, and refuses files that it cannot compare"""
    good, bad = (str(ROOT / "faults" / "02_dot_add_fusion" / f"{x}.ptx") for x in ("good_sm90", "bad_sm100"))
    r = B.check_pair(good, bad)
    assert not r["ok"] and r["covered"] == 2 and [f["rule"] for f in r["findings"] if f["severity"] == "error"] == ["same_arithmetic_on_every_gpu"]
    assert B.check_pair(good, good)["ok"]
    empty = tmp_path / "empty.ptx"
    empty.write_text("")
    assert not B.check_pair(good, str(empty))["ok"] and not B.check_pair(good, str(tmp_path / "missing.ptx"))["ok"]


def triton_build(folder, body, llir, name="k", **meta):
    (folder / f"{name}.ptx").write_text(ptx(body, name=name))
    (folder / f"{name}.llir").write_text(llir)
    (folder / f"{name}.json").write_text(json.dumps({"launch_pdl": False, "enable_fp_fusion": True, **meta}))
    return B.read_file(str(folder / f"{name}.ptx"))


@pytest.mark.parametrize("factor, llir, severity", [
    ("0fC0000000", "  %3 = fmul float %1, 2.000000e+00\n  %4 = fsub float %2, %3", "warn"),          # c - 2 * x: the product is exact
    ("0f3F800000", "  %3 = fmul float %1, 1.000000e+00\n  %4 = fadd float %2, %3", "warn"),
    ("0fC0400000", "  %3 = fmul float %1, 3.000000e+00\n  %4 = fsub float %2, %3", "error"),         # 3 * x is not
    ("0f3F000000", "  %3 = fmul float %1, 5.000000e-01\n  %4 = fadd float %2, %3", "error"),         # x / 2 may lose bits below 2^-126
    ("%r9", "  %3 = fmul float %1, %9\n  %4 = fadd float %2, %3", "error"),
])
def test_a_fusion_with_an_exact_product_is_only_a_warning(tmp_path, factor, llir, severity):
    r = [f for b in triton_build(tmp_path, f"\tfma.rn.f32 %r4, %r1, {factor}, %r2;", llir) for f in B.judge(b, None, "xv")]
    assert [(f["severity"], f["rule"]) for f in r] == [(severity, "no_exact_contraction" if severity == "warn" else "no_implicit_contraction")]


@pytest.mark.parametrize("constant", ["2.000000e+00", "0x41E0000000000000"])      # LLVM writes 2^31 in hexadecimal
def test_an_exact_fusion_of_the_source_does_not_hide_another_one(tmp_path, constant):
    ptx_constant = {"2.000000e+00": "0f40000000", "0x41E0000000000000": "0f4F000000"}[constant]
    body = f"\tfma.rn.f32 %r4, %r1, {ptx_constant}, %r2;\n\tfma.rn.f32 %r5, %r1, %r3, %r2;"
    llir = f"  %4 = tail call float @llvm.fma.f32(float %1, float {constant}, float %2)\n  %5 = fmul float %1, %3\n  %6 = fadd float %5, %2"
    assert rules(triton_build(tmp_path, body, llir)) == ["no_implicit_contraction"]


def test_sass_multiplication_written_as_a_fused_operation():
    """ptxas writes 0 - x * 2^-32 as FFMA x, -2^-32, RZ: one rounding or none in both forms. With another factor or addend it is a fusion."""
    ptx_sums = dict(fma=0, mul=1, add=1, div=0, approx=0)
    one = lambda args: {k for k, _ in B.compare_sass(ptx_sums, [("FFMA", args)])}
    assert one("R38, R0, -2.3283064365386962891e-10, RZ ") == {"contracted_exact"}
    assert one("R38, R0, -2.3283064365386962891e-10, R4 ") == {"contracted"}
    assert one("R38, R0, 0.30000001192092896, RZ ") == {"contracted"}
    assert one("R38, R0, R1, RZ ") == {"contracted"}


def test_a_draft_kernel_is_held_to_its_launch_only(tmp_path):
    """The draft model proposes tokens and decides none: tensor cores and fusion are free, an early start is not"""
    b = of_ptx("\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r1}, {%r2}, {%r3}, {%r4};")
    entry = dict(name="k", file="f.py", tier=["xv"], arch=["sm90"], plan_op=None, attrs={"pdl": False})
    errors = lambda entry, b: [f["rule"] for f in B.judge(b, {"k": [entry]}, "xv") if f["severity"] == "error"]
    assert errors(entry, b[0]) == ["no_float_tensor_core"]
    assert errors(dict(entry, role="draft"), b[0]) == []
    assert errors(dict(entry, role="draft"), triton_build(tmp_path, "", "", launch_pdl=True)[0]) == ["no_pdl_launch", "no_early_read"]
    assert errors(dict(entry, role="draft"), of_ptx("\tnew_instruction.f32 %r1, %r2;")[0]) == ["known_instruction"]


@pytest.mark.skipif(not os.environ.get("SAMEPATH_TRITON_PYTHON"), reason="SAMEPATH_TRITON_PYTHON is not set")
def test_retarget_finds_the_fault_without_the_gpu():
    """needs a Python with Triton and SAMEPATH_TRITON_SOURCE, the .source of a cached kernel with an fp32 dot"""
    src = os.environ.get("SAMEPATH_TRITON_SOURCE")
    if not src:
        pytest.skip("SAMEPATH_TRITON_SOURCE is not set")
    r = B.check_retarget([src], "100", os.environ["SAMEPATH_TRITON_PYTHON"])
    assert not r["ok"] and {"no_float_tensor_core", "same_arithmetic_on_every_gpu"} <= {f["rule"] for f in r["findings"]}


def test_a_kernel_that_does_not_compile_for_the_target_is_an_error(monkeypatch, tmp_path):
    """and the kernels after it are still judged"""
    def compiled(source, arch, folder, python):
        if source == "a.source":
            raise RuntimeError(f"does not compile for {arch}: error : Instruction 'griddepcontrol' requires")
        return str(good.write_text(ptx("\tadd.rn.f32 %f1, %f2, %f3;")) and good)
    good = tmp_path / "b.ptx"
    monkeypatch.setattr(B, "retarget", compiled)
    r = B.check_retarget(["a.source", "b.source"], "80", "python")
    assert not r["ok"] and [f["where"] for f in r["findings"] if f["rule"] == "unreadable"] == ["a.source for 80"] and r["covered"] == 1
    r = B.check_retarget(["a.source"], "80", "python")
    assert not r["ok"] and r["covered"] == 0


def test_retarget_takes_a_source_or_its_ptx(monkeypatch, tmp_path, capsys):
    (tmp_path / "a.ptx").write_text("")
    asked = []
    monkeypatch.setattr(B, "check_retarget", lambda sources, *a, **k: asked.append(sources) or B.report([], "", None, "xv"))
    assert B.main([str(tmp_path / "b.source"), str(tmp_path / "a.ptx"), "--tier", "xv", "--retarget", "100", "--triton-python", "python"]) == 1
    assert asked == [[str(tmp_path / "b.source"), str(tmp_path / "a.source")]]


# ---------------------------------------------------------------- historic fault (b): XLA rewrites the division by the temperature
HLO = """HloModule jit_f, is_scheduled=true

%fused (p.0: f32[64,256]) -> f32[64,256] {{
  %p.0 = f32[64,256]{{1,0}} parameter(0)
{body}
}}

ENTRY %main (x.1: f32[64,256]) -> f32[64,256] {{
  %x.1 = f32[64,256]{{1,0}} parameter(0), metadata={{op_name="x"}}
  ROOT %fusion = f32[64,256]{{1,0}} fusion(%x.1), kind=kLoop, calls=%fused, metadata={{op_name="jit(f)/add"}}
}}
"""


def hlo(body, source=None):
    return B.read_hlo(HLO.format(body=body), "x.hlo", source)


SPLIT = """  %c.1 = f32[] constant(1.66665649)
  %c.2 = f32[] constant(1.01062988e-05)
  %b.1 = f32[64,256]{1,0} broadcast(%c.1), dimensions={}
  %b.2 = f32[64,256]{1,0} broadcast(%c.2), dimensions={}
  %m.1 = f32[64,256]{1,0} multiply(%p.0, %b.1), metadata={op_name="jit(f)/mul" source_file="/x/ops.py" source_line=55}
  %m.2 = f32[64,256]{1,0} multiply(%p.0, %b.2), metadata={op_name="jit(f)/mul" source_file="/x/ops.py" source_line=55}
  ROOT %a.1 = f32[64,256]{1,0} add(%m.1, %m.2), metadata={op_name="jit(f)/add" source_file="/x/ops.py" source_line=55}"""
# written by hand after the module of the TPU compiler in faults/06_xla_refactored_division
FACTORED = """  %c.1 = f32[] constant(1.66665649)
  %c.2 = f32[] constant(1.01062988e-05)
  %s = f32[] add(%c.1, %c.2), metadata={op_name="jit(f)/mul"}
  %b.1 = f32[64,256]{1,0} broadcast(%s), dimensions={}
  ROOT %a.1 = f32[64,256]{1,0} multiply(%b.1, %p.0), metadata={op_name="jit(f)/add"}"""
BEFORE = "\n".join(f"    %{i} = stablehlo.{op} %a, %b : tensor<64x256xf32>" for i, op in enumerate(("multiply", "multiply", "add")))


def test_factored_division():
    assert rules(hlo(SPLIT)) == [] and rules(hlo(SPLIT, BEFORE)) == []
    assert rules(hlo(FACTORED)) == ["no_float_rewrite"]
    # when the compiler does not keep the names, the counts decide; without them nothing says that the program wrote the operations
    nameless = lambda s: re.sub(r', metadata=\{op_name="[^"]*"[^}]*\}', "", s)
    assert rules(hlo(nameless(FACTORED), BEFORE)) == ["no_float_rewrite"] and rules(hlo(nameless(SPLIT), BEFORE)) == []
    assert [i for b in hlo(nameless(SPLIT)) for k, i in b.kinds] == ["multiply (op_name missing)", "add (op_name missing)"]
    assert rules(hlo(nameless(SPLIT))) == ["no_float_rewrite"]


def test_factored_division_of_the_real_compiler():
    folder = ROOT / "faults" / "06_xla_refactored_division"
    assert rules(B.read_file(str(folder / "good_after.hlo"))) == []
    assert rules(B.read_file(str(folder / "bad_after.hlo"))) == ["no_float_rewrite"]


def test_a_label_that_moved_is_no_rewrite():
    """XLA folded split(30) to (30, 0) in the soft cap of a stored program and gave the four products the label `sub`. The function
    still has the operations of its other calls, so nothing was rewritten."""
    def call(ops, line):
        return [B.Hlo("c", f"{line}.{i}", op, "f32", (), (), prim, site=("fmath.py:_ul:33", f"fmath.py:rfma:{line}")) for i, (op, prim) in enumerate(ops)]
    right = [("multiply", "mul")] * 4 + [("subtract", "sub")] + [("add", "add")] * 3
    moved = [("multiply", "sub")] * 4 + right[4:]
    fewer = [("multiply", "add")] + right[4:]
    found = lambda *calls: [k for k in B.hlo_kinds(sum(calls, [])) if k[0] == "rewritten"]
    assert found(call(right, 1), call(moved, 2)) == []
    assert found(call(right, 1), call(fewer, 2)) == [("rewritten", "add compiled to multiply (fmath.py:_ul)")]
    assert found(call(moved, 2)) != []                       # nothing to compare with: report it


def test_division_by_a_constant_becomes_a_multiplication():
    """XLA:CPU does this to x / 0.6. For a power of two the multiplication is exact."""
    line = '  %c = f32[] constant({})\n  %b = f32[64,256]{{1,0}} broadcast(%c), dimensions={{}}\n  ROOT %m = f32[64,256]{{1,0}} multiply(%p.0, %b), metadata={{op_name="jit(f)/div"}}'
    assert rules(hlo(line.format("1.66666663"))) == ["no_float_rewrite"]
    assert rules(hlo(line.format("0.0078125"))) == []


@pytest.mark.parametrize("line, want", [
    ("dot(%p.0, %p.0), lhs_contracting_dims={1}, rhs_contracting_dims={1}", ["no_float_reduce"]),
    ("exponential(%p.0)", ["no_approx_math"]), ("rsqrt(%p.0)", ["no_approx_math"]),
    ('custom-call(%p.0), custom_call_target="tpu_custom_call"', ["no_opaque_code"]), ('custom-call(%p.0), custom_call_target="new"', ["known_instruction"]),
    ('custom-call(%p.0), custom_call_target="ConcatBitcast"', []), ("wavelet(%p.0)", ["known_instruction"]), ("maximum(%p.0, %p.0)", []),
])
def test_hlo_instructions(line, want):
    assert rules(hlo(f"  ROOT %r = f32[64,256]{{1,0}} {line}")) == want


def reduction(size, start, op="add"):
    return f"""HloModule jit_r

%body (a: f32[], b: f32[]) -> f32[] {{
  %a = f32[] parameter(0)
  %b = f32[] parameter(1)
  ROOT %s = f32[] {op}(%a, %b)
}}

ENTRY %main (x: f32[64,{size}]) -> f32[64] {{
  %x = f32[64,{size}]{{1,0}} parameter(0)
  %z = f32[] constant({start})
  ROOT %r = f32[64]{{0}} reduce(%x, %z), dimensions={{1}}, to_apply=%body, metadata={{source_file="/x/draft.py"}}
}}
"""


def test_a_sum_in_an_open_order():
    judge = lambda text, **kw: rules(B.read_hlo(text, "x.hlo", **kw))
    assert judge(reduction(8, 0)) == ["no_float_reduce"]
    assert judge(reduction(8, "-inf", "maximum")) == []
    assert judge(reduction(1, "-0")) == []                   # one term and -0.0: XLA writes a slice like that
    assert judge(reduction(1, 0)) == ["no_float_reduce"]     # -0.0 + 0.0 = +0.0 changes a bit
    assert judge(reduction(8, 0), draft=("draft.py",)) == []
    assert rules(B.read_hlo(reduction(8, 0), "x.hlo", draft=("draft.py",)), severity="warn") == ["no_draft_arithmetic"]


# ---------------------------------------------------------------- a pickled TPU program
def varint(n):
    out = b""
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def msg(*fields):
    """protobuf: ints as varints, bytes / str length-delimited"""
    out = b""
    for k, v in fields:
        v = v.encode() if isinstance(v, str) else v
        out += varint(k << 3) + varint(v) if isinstance(v, int) else varint(k << 3 | 2) + varint(len(v)) + v
    return out


def tpu_program(op):
    """HloModuleProto {%y = f32[64] op(%x)} with one stack frame, in a Riegeli file, inside other bytes"""
    f32 = msg((2, 11), (3, varint(64)))
    x = msg((1, "x"), (2, "parameter"), (3, f32), (35, 1))
    y = msg((1, "y"), (2, op), (3, f32), (7, msg((2, "jit(f)/" + op), (15, 1))), (35, 2), (36, varint(1)))
    frames = msg((1, "/x/ops.py"), (2, "gumbel"), (3, msg((1, 1), (2, 1), (3, 7))), (4, msg((1, 1))))
    module = msg((1, "jit__f"), (2, "main"), (3, msg((1, "main"), (2, x), (2, y), (5, 9))), (17, frames), (4, "p" * 70000))    # longer than one block
    body = b"\x0a" + varint(len(module)) + module
    signature = b"\x83\xaf\x70\xd1\x0d\x88\x4a\x3f"
    blocks = [body[i:i + 65512] for i in range(0, len(body), 65512)]
    return b"pickle header" + b"".join((signature if i == 0 else b"\0" * 8) + b"\0" * 16 + b for i, b in enumerate(blocks)) + b"."


def test_tpu_program(tmp_path):
    p = tmp_path / "prog.pkl"
    p.write_bytes(tpu_program("abs"))
    b, = B.read_file(str(p))
    assert (b.name, b.arch, b.error) == ("jit__f", "tpu", "") and rules([b]) == []
    p.write_bytes(tpu_program("log"))
    b, = B.read_file(str(p))
    assert rules([b]) == ["no_approx_math"] and ("approx", "log (ops.py:gumbel)") in b.kinds
    assert rules([b], extra=["allow_approx_math"]) == []
    for junk in (b"", b"not a program", tpu_program("log")[:3000]):
        p.write_bytes(junk)
        assert rules(B.read_file(str(p))) == ["unreadable"]


# ---------------------------------------------------------------- SASS
def sass(*lines, name="k"):
    code = "\n".join(f"        /*{i * 16:04x}*/                   {x} ;      /* 0x0 */" for i, x in enumerate(lines))
    return f"\tcode for sm_90a\n\n\t\tFunction : {name}\n\t.headerflags\t@\"EF_CUDA_SM90\"\n{code}\n\t\t...........\n"


@pytest.mark.parametrize("line, want", [
    ("IMMA.8x8.PI3 R1, R2, R3", {"tc_int8"}), ("HGMMA.64x64x16.F16.BF16 R1, R2, R3", {"tc_bf16"}), ("HGMMA.64x64x16.F32.TF32 R1, R2, R3", {"tc_tf32"}),
    ("HGMMA.64x8x16.F16 RZ, gdesc[URZ], RZ, !UPT", set()),                        # switched off by ptxas's own predicate
    ("UTCHMMA gdesc[UR1], gdesc[UR2], tmem[UR3]", {"unknown"}),                   # sm_100: the type is not in the name
    ("MUFU.EX2 R1, R2", {"approx"}), ("HFMA2.MMA R4, -RZ, RZ, 1, 2", set()), ("HADD2.F32 R1, -RZ, R2.H0_H0", set()), ("HMUL2 R1, R2, R3", {"half"}),
    ("FADD.FTZ.RZ R1, R2, R3", {"ftz", "directed"}), ("FADD2 R1, R2, R3", set()), ("ATOMG.ADD.F32 R1, [R2], R3", {"float_atomic"}),
    ("CREDUX.FADD.F32 UR1, R2", {"float_atomic"}), ("IADD3 R1, R2, R3, RZ", set()), ("IMNMX R1, R2, R3, PT", set()), ("FNEW R1, R2", {"unknown"}),
])
def test_sass_kinds(line, want):
    op, _, args = line.partition(" ")
    assert B.sass_kinds(op, " " + args) == want


def test_sass_alone_needs_the_word_of_the_build_line():
    text = sass("FFMA R1, R2, R3, R4", "EXIT")
    assert rules(B.read_sass(text, "k.so")) == ["no_implicit_contraction"]
    assert rules(B.read_sass(text, "k.so", fmad_off=True)) == []


def test_the_reciprocal_of_an_integer_division_is_no_float_approximation():
    assert rules(B.read_sass(sass("I2F.U32.RP R1, R2", "MUFU.RCP R3, R1", "EXIT"), "k")) == []
    assert rules(B.read_sass(sass("I2F.U32.RP R1, R2", "MUFU.RCP R3, R1", "MUFU.RCP R4, R5", "EXIT"), "k")) == ["no_approx_math"]


def test_sass_is_compared_with_the_ptx():
    two = "\tmul.rn.f32 %r1, %r2, %r3;\n\tadd.rn.f32 %r4, %r1, %r5;"
    _, sums = B.read_ptx(ptx(two), "k")
    assert rules(B.read_sass(sass("FMUL R1, R2, R3", "FADD R4, R1, R5", "EXIT"), "k", sums)) == []
    assert rules(B.read_sass(sass("FFMA R4, R2, R3, R5", "EXIT"), "k", sums)) == ["no_implicit_contraction"]
    assert rules(B.read_sass(sass("FMUL R1, R2, R3", "FADD R4, R1, R5", "FMUL R1, R2, R3", "FADD R4, R1, R5", "EXIT"), "k", sums)) == []      # unrolled
    _, sums = B.read_ptx(ptx("\tfma.rn.f32 %r4, %r2, %r3, %r5;"), "k")
    assert rules(B.read_sass(sass("FMUL R1, R2, R3", "FADD R4, R1, R5", "EXIT"), "k", sums)) == ["no_split_fma"]
    assert rules(B.read_sass(sass("EXIT", name="other"), "k", sums)) == ["known_instruction"]
    _, sums = B.read_ptx(ptx("\tadd.rn.f32x2 %rd1, %rd2, %rd3;\n\tmul.rn.f32x2 %rd4, %rd1, %rd3;", target="sm_100a"), "k")      # two lanes in one instruction
    assert rules(B.read_sass(sass("FADD2 R1, R2, R3", "FMUL2 R4, R1, R5", "EXIT"), "k", sums)) == []
    assert rules(B.read_sass(sass("FFMA2 R1, R2, R3, R4", "EXIT"), "k", sums)) == ["no_implicit_contraction"]


@pytest.mark.skipif(not (B._tool("ptxas") and B._tool("cuobjdump")), reason="no CUDA tools")
def test_what_ptxas_does_to_multiply_and_add(tmp_path):
    """The reason for the rule on unrounded pairs, seen with the real assembler: it fuses mul.f32 + add.f32 and nothing else."""
    def fused(mul, add):
        body = f"""\t.reg .b64 %rd<3>;\n\t.reg .f32 %f<9>;
\tld.param.u64 %rd1, [k_param_0];\n\tld.global.f32 %f1, [%rd1];\n\tld.global.f32 %f2, [%rd1+4];\n\tld.global.f32 %f3, [%rd1+8];
\t{mul} %f4, %f1, %f2;\n\t{add} %f5, %f4, %f3;\n\tst.global.f32 [%rd1+12], %f5;"""
        (tmp_path / "k.ptx").write_text(ptx(body))
        subprocess.run([B._tool("ptxas"), "-m64", "--gpu-name", "sm_90", "k.ptx", "-o", "k.cubin"], cwd=tmp_path, check=True, capture_output=True)
        out = B._run(B._tool("cuobjdump"), "-sass", str(tmp_path / "k.cubin"))
        builds, sums = B.read_ptx(ptx(body), "k")
        return "FFMA" in out, rules(builds), rules(B.read_sass(out, "k", sums))
    assert fused("mul.f32", "add.f32") == (True, ["no_implicit_contraction"], ["no_implicit_contraction"])
    for pair in (("mul.rn.f32", "add.rn.f32"), ("mul.rn.f32", "add.f32"), ("mul.f32", "add.rn.f32")):
        assert fused(*pair) == (False, [], []), pair


# ---------------------------------------------------------------- AMDGCN
def amdgcn(*lines, denorm=3):
    code = "\n".join("\t" + x for x in lines)
    return f'\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"\n\t.type\tk,@function\nk:\n{code}\n\ts_endpgm\n\t.section\t.rodata\n\t.amdhsa_kernel k\n' \
           f"\t\t.amdhsa_float_round_mode_32 0\n\t\t.amdhsa_float_denorm_mode_32 {denorm}\n\t.end_amdhsa_kernel\n"


@pytest.mark.parametrize("line, want", [
    ("v_mfma_i32_32x32x4_i8 v0, v1, v2, v3", []), ("v_mfma_f32_32x32x2_f32 v0, v1, v2, v3", ["no_fp32_mfma"]), ("v_mfma_f32_32x32x4_bf16 v0, v1, v2, v3", ["no_float_tensor_core"]),
    ("v_fma_f32 v0, v1, v2, v3", []), ("v_mad_f32 v0, v1, v2, v3", ["no_split_fma"]), ("v_rcp_f32_e32 v0, v1", ["no_approx_math"]), ("v_max3_f32 v0, v1, v2, v3", []),
    ("v_mul_f16_e32 v0, v1, v2", ["no_half_arithmetic"]), ("global_atomic_add_f32 v[0:1], v2, s[0:1]", ["no_float_atomic"]), ("v_newop_f32 v0, v1", ["known_instruction"]),
])
def test_amdgcn_instructions(line, want):
    assert rules(B.read_amdgcn(amdgcn(line), "k.s")) == want


def test_amdgcn_modes_and_integer_division():
    assert rules(B.read_amdgcn(amdgcn("v_add_f32_e32 v0, v1, v2", denorm=0), "k.s"), severity="warn") == ["no_ftz"]
    assert rules(B.read_amdgcn(amdgcn("v_cvt_f32_u32_e32 v0, v1", "v_rcp_iflag_f32_e32 v0, v0"), "k.s")) == []
    assert rules(B.read_amdgcn(amdgcn("v_add_f32_e32 v0, v1, v2").replace("s_endpgm", "s_nop 0"), "k.s")) == ["unreadable"]


def test_amdgcn_conversion_to_int64_uses_an_exact_fma(tmp_path):
    (tmp_path / "k.amdgcn").write_text(amdgcn("v_trunc_f32_e32 v1, v1", "v_mul_f32_e64 v2, |v1|, s1", "v_floor_f32_e32 v2, v2", "v_fma_f32 v3, v2, s2, |v1|"))
    (tmp_path / "k.llir").write_text("  %3 = fptosi float %1 to i64\n")
    assert rules(B.read_file(str(tmp_path / "k.amdgcn"))) == []
    (tmp_path / "k.llir").write_text("  %3 = fptosi float %1 to i32\n")
    assert rules(B.read_file(str(tmp_path / "k.amdgcn"))) == ["no_implicit_contraction"]


def test_amdgcn_division_brings_its_own_fmas(tmp_path):
    steps = ["v_div_scale_f32 v8, vcc, v7, v7, v10", "v_rcp_f32_e32 v9, v8"] + ["v_fma_f32 v15, -v8, v9, 1.0"] * 5 + ["v_div_fmas_f32 v8, v8, v9, v15", "v_div_fixup_f32 v8, v8, v7, v10"]
    (tmp_path / "k.llir").write_text("  %3 = fdiv float %1, %2\n")
    (tmp_path / "k.amdgcn").write_text(amdgcn(*steps))
    assert "no_implicit_contraction" not in rules(B.read_file(str(tmp_path / "k.amdgcn")))
    (tmp_path / "k.amdgcn").write_text(amdgcn(*steps, "v_fmac_f32_e32 v1, v2, v3"))
    assert "no_implicit_contraction" in rules(B.read_file(str(tmp_path / "k.amdgcn")))


# ---------------------------------------------------------------- registry, report, command line
def reg(**kw):
    return dict(name="k", file="srt/a.py", lang="triton", launch_sites=[], plan_op=None, tier=["xv"], arch=[], attrs={}, **kw)


def test_registry_lookup():
    b, = of_ptx("\tadd.rn.f32 %r1, %r2, %r3;")
    judge = lambda *entries, tier="auto", build=b: [f["rule"] for f in B.judge(build, {"k": list(entries)} if entries else {}, tier)]
    assert judge() == ["unknown_kernel"]
    assert judge(reg()) == []
    assert judge(dict(reg(), arch=["sm100"])) == ["wrong_arch"] and judge(dict(reg(), arch=["amd"])) == ["wrong_arch"]
    assert judge(dict(reg(), arch=["sm90"])) == [] and judge(dict(reg(), arch=["nvidia"])) == []
    assert judge(reg(), tier="family") == ["wrong_tier"]
    assert judge(dict(reg(), plan_op="no_such_operator")) == ["unknown_plan_op"]
    with pytest.raises(ValueError):
        B.judge(b, None, "auto")


def test_kernels_of_files_that_are_not_scanned(tmp_path):
    """`runtime` and `outside` name them: no plan operator, but the default rules of the tier, or those of a draft"""
    file = tmp_path / "r.json"
    file.write_text(json.dumps(dict(kernels=[], runtime=[dict(file="srt/copy.py", func="*", kind="no_arithmetic", kernels=["copy"], reason="")],
                                    outside=[dict(file="srt/draft.py", assume="draft_only", kernels=["pick"], reason=""), dict(file="srt/other.py", reason="")])))
    entries = B.load_registry(str(file))
    assert {n: (e[0]["file"], e[0].get("role")) for n, e in entries.items()} == {"copy": ("srt/copy.py", None), "pick": ("srt/draft.py", "draft")}
    judge = lambda name: [f["rule"] for b in of_ptx("\tfma.rn.f32 %r1, %r2, %r3, %r4;\n\tex2.approx.ftz.f32 %r1, %r2;", name=name) for f in B.judge(b, entries, "xv") if f["severity"] == "error"]
    assert "no_approx_math" in judge("copy") and judge("pick") == [] and judge("new") == ["unknown_kernel"]
    # a kernel with an entry of its own keeps the tier and the GPUs of that entry
    file.write_text(json.dumps(dict(kernels=[dict(reg(), name="rows", file="srt/rows.py", arch=["nvidia"])], runtime=[dict(file="srt/cache.py", kind="no_arithmetic", kernels=["srt/rows.py:rows"], reason="")])))
    assert [(e["file"], e["arch"]) for e in B.load_registry(str(file))["rows"]] == [("srt/rows.py", ["nvidia"])]


def test_builds_of_a_recorded_run(tmp_path):
    """tools/launched_builds.py: the builds that a log names. The engine keeps those of SGLANG_DET_XA_DOT apart, so one hash can stand twice in a cache"""
    cache = tmp_path / "cache"
    for folder, file in {"A": "k.ptx", "xa_dot/A": "k.ptx", "xa_dot/B": "k.amdgcn", "C": "k.json", "xa_dot/D": "k.ptx", "xa_dot_r32_v2/D": "k.ptx"}.items():
        (cache / folder).mkdir(parents=True)
        (cache / folder / file).write_text("")
    row = lambda key, phase="serve", lang="triton": dict(name="k", lang=lang, hash=key, phase=phase)
    def run(rows, *more, mode="1"):
        (tmp_path / "log.json").write_text(json.dumps(dict(env=dict(SGLANG_DET_XA_DOT=mode) if mode else {}, kernels=rows)))
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "launched_builds.py"), str(tmp_path / "log.json"), "--cache", str(cache), *more], capture_output=True, text=True)
        return r.returncode, [str(pathlib.Path(x).relative_to(cache).parent) for x in r.stdout.split()]
    rows = [row("A"), row("A"), row("B", "load"), row(None, lang="cuda")]
    assert run(rows) == (0, ["xa_dot/A", "xa_dot/B"]) and run(rows, "--serving") == (0, ["xa_dot/A"]) and run([row("A"), row("E")]) == (1, ["xa_dot/A"])
    assert run([row("A")], mode="0") == run([row("A")], mode=None) == (0, ["A"])
    # built only for the other mode; a folder without compiled code; two builds and nothing that says which one ran
    assert run([row("B")], mode="0") == run([row("C")], mode="0") == run([row("D")]) == (1, [])
    assert run([row("A"), row(None)]) == (1, ["xa_dot/A"]) and run([row(None, lang="cuda")]) == (1, [])          # a launch without a hash; no launch at all


def test_operator_rules_come_from_the_plan():
    half, = of_ptx("\tmul.rn.bf16x2 %r1, %r2, %r3;")
    judge = lambda op: [f["rule"] for f in B.judge(half, {"k": [dict(reg(), plan_op=op)]}, "xv")]
    assert judge("gdn_conv") == []                           # the plan states this product of two bf16 values
    assert judge("attention") == ["no_half_arithmetic"]


def test_one_name_in_two_files():
    """told apart by the debug information; without it the build must satisfy both"""
    line = '\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r1}, {%r2}, {%r3}, {%r4};'
    where = '\t.file\t1 "/build/srt/b.py"\n'
    both = {"k": [dict(reg(), file="srt/a.py"), dict(reg(), file="srt/b.py", tier=["family"])]}
    assert [f["rule"] for f in B.judge(of_ptx(line, extra=where)[0], both, "auto")] == []
    assert [f["rule"] for f in B.judge(of_ptx(line)[0], both, "xv")] == ["no_float_tensor_core"]


def test_tier_of_a_kernel_with_both(tmp_path):
    both = {"k": [dict(reg(), tier=["xv", "family"])]}
    line = '\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r1}, {%r2}, {%r3}, {%r4};'
    b, = of_ptx(line)
    judge = lambda where: [f["rule"] for f in B.judge(b._replace(where=where), both, "auto")]
    entry = "A2" * 26                                        # the name of a folder in the Triton cache: 52 letters and digits
    assert judge(f"/c/{entry}/k.ptx") == [] and judge(f"/c/xa_dot/{entry}/k.ptx") == ["no_float_tensor_core"]
    assert judge("/c/copied/k.ptx") == ["unknown_tier"]
    assert [f["rule"] for f in B.judge(b._replace(where="/c/copied/k.ptx"), both, "xv")] == ["no_float_tensor_core"]


def test_names_in_compiled_code():
    assert B.base_name("_Z12rowdec5_kernILi4ELb1EEvPKfPf") == "rowdec5_kern"
    assert B.base_name("_ZN2xv6kernelEPKf") == "kernel" and B.base_name("plain_kernel") == "plain_kernel"


def test_report_and_command_line(tmp_path, capsys):
    d = tmp_path / "xa_dot"
    for i, body in enumerate(("\tadd.rn.f32 %r1, %r2, %r3;", "\tex2.approx.f32 %r1, %r2;", "\tex2.approx.f32 %r1, %r2;")):
        (d / str(i)).mkdir(parents=True)
        (d / str(i) / "k.ptx").write_text(ptx(body))
        (d / str(i) / "k.json").write_text('{"launch_pdl": false}')
    r = B.check([str(tmp_path)], None, "xv", jobs=1)
    assert set(r) >= {"check", "ok", "covered", "findings"} and (r["ok"], r["covered"]) == (False, 3)
    f, unread = r["findings"]
    assert (unread["severity"], unread["rule"], unread["builds"]) == ("warn", "machine_code_not_read", 3) and "no .cubin" in unread["what"]
    assert (f["severity"], f["rule"], f["kernel"], f["builds"]) == ("error", "no_approx_math", "k", 2) and {"where", "what", "plan_op"} <= set(f)
    assert r["kernels"] == [{"kernel": "k", "isa": "ptx", "builds": 3, "with_error": 2, "arch": ["sm_90"], "rules": {"no_approx_math": 2}}]
    assert B.main([str(tmp_path), "--no-registry", "--tier", "xv", "--json"]) == 1 and json.loads(capsys.readouterr().out)["covered"] == 3
    assert B.main([str(tmp_path), "--no-registry", "--tier", "xv", "--rule", "allow_approx_math"]) == 0
    assert B.main([str(d / "0"), "--no-registry", "--tier", "xv"]) == 0
    (tmp_path / "empty").mkdir()
    assert B.main([str(tmp_path / "empty"), "--no-registry", "--tier", "xv"]) == 1      # nothing found is not a pass
    (tmp_path / "x.bin").write_bytes(b"\0\1")
    assert B.main([str(tmp_path / "x.bin"), "--no-registry", "--tier", "xv"]) == 1      # nor is a file of an unknown kind


def test_import_needs_only_the_standard_library():
    code = "import sys, samepath_spec.check.binary; print(sorted({'numpy', 'torch', 'jax', 'triton'} & set(sys.modules)))"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "[]"


def test_samples_are_small_and_hold_no_personal_path():
    files = list(DATA.glob("*"))
    assert files and sum(f.stat().st_size for f in files) < 200_000
    for f in files:
        assert not any(x in gzip.decompress(f.read_bytes()) for x in (b"/" + d + b"/" for d in (b"home", b"tmp", b"root")))
    assert not any(x in (ROOT / "samepath_spec" / "check" / "binary.py").read_text() for x in ("/" + d + "/" for d in ("home", "tmp", "root")))


# ---------------------------------------------------------------- real data, only where the paths are given
@pytest.mark.skipif(not os.environ.get("SAMEPATH_TPU_PROGRAMS"), reason="SAMEPATH_TPU_PROGRAMS (folder of pickled programs) is not set")
def test_stored_tpu_programs():
    files = sorted(glob.glob(os.environ["SAMEPATH_TPU_PROGRAMS"] + "/*.pkl"))[:8]
    assert files
    for f in files:
        for b in B.read_file(f, draft=("draft.py", "mtp.py")):
            assert not b.error and rules([b], extra=["allow_opaque_code", "allow_approx_math"]) == [], f
