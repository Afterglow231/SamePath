"""L1b: holes that people found when they attacked the check, one test for each, and the limits that remain (test_limit_*)."""
import shutil
import struct
import subprocess

import pytest

from test_binary import B, ROOT, amdgcn, entry, hlo, msg, of_ptx, ptx, reg, rules, sass, triton_build, varint

warned = lambda builds, **kw: rules(builds, severity="warn", **kw)
found = lambda builds: {i for b in builds for _, i in b.kinds}
nvcc = B._tool("nvcc")
needs_nvcc = pytest.mark.skipif(not (nvcc and B._tool("cuobjdump")), reason="no CUDA tools")


# ---------------------------------------------------------------- CUDA libraries
SUM = 'extern "C" __global__ void k(float* x, float* y, float* z) { int i = threadIdx.x; z[i] = x[i] * y[i] + z[i]; }\n'


def build(folder, *flags, code=SUM, name="k.so"):
    (folder / "k.cu").write_text(code)
    subprocess.run([nvcc, "-shared", "-Xcompiler", "-fPIC", *flags, "-o", name, "k.cu"], cwd=folder, check=True, capture_output=True)
    return str(folder / name)


@needs_nvcc
@pytest.mark.parametrize("arch", [["-arch=sm_90"], ["-gencode", "arch=compute_90,code=sm_90"]])      # with the PTX inside, and without
def test_nvcc_fuses_before_the_ptx_is_written(tmp_path, arch):
    """a * b + c is one fused operation in the PTX already, so comparing PTX and SASS shows nothing. Only nvcc's own option stops it."""
    assert rules(B.read_file(build(tmp_path, *arch))) == ["no_implicit_contraction"]
    for only_ptxas in ("-fmad=false", "--fmad=false", "--fmad false"):
        assert rules(B.read_file(build(tmp_path, *arch, "-Xptxas", only_ptxas))) == ["no_implicit_contraction"], only_ptxas
    assert rules(B.read_file(build(tmp_path, *arch, "-fmad=false"))) == []


@needs_nvcc
def test_the_word_of_a_build_line(tmp_path):
    """fmaf in the source: fused on purpose. Without PTX only a recorded build line can say that nvcc fused nothing else."""
    own = SUM.replace("x[i] * y[i] + z[i]", "fmaf(x[i], y[i], z[i])")
    assert rules(B.read_file(build(tmp_path, "-arch=sm_90", "-fmad=false", code=own))) == []
    alone = ["-gencode", "arch=compute_90,code=sm_90", "-fmad=false"]
    path = build(tmp_path, *alone, code=own)
    assert rules(B.read_file(path)) == ["no_implicit_contraction"]
    for line, want in ((" ".join(alone), []), ("-O3", ["no_implicit_contraction"]), ("-Xptxas -fmad=false", ["no_implicit_contraction"]),
                       ("-fmad=false -fmad=true", ["no_implicit_contraction"])):
        (tmp_path / "k.so.cmd").write_text(f"nvcc -shared {line} -o k.so k.cu\n")
        assert rules(B.read_file(path)) == want, line
    (tmp_path / "k.so.cmd").unlink()
    ninja = "cuda_cflags = {}\nbuild k.o: cuda_compile k.cu\nbuild {}: link k.o\n"
    for text, want in ((ninja.format("-fmad=false -O3", "k.so"), []), (ninja.format("-O3", "k.so"), ["no_implicit_contraction"]),
                       (ninja.format("-fmad=false", "other.so"), ["no_implicit_contraction"])):       # the record of another library
        (tmp_path / "build.ninja").write_text(text)
        assert rules(B.read_file(path)) == want, text


@needs_nvcc
def test_float_atomics_of_every_gpu(tmp_path):
    """the atomic add without a result is RED on sm_80 and older, REDG on sm_90"""
    code = 'extern "C" __global__ void k(float* x, float* y) { atomicAdd(y, x[threadIdx.x]); }\n'
    for arch in ("80", "90"):
        path = build(tmp_path, "-gencode", f"arch=compute_{arch},code=sm_{arch}", "-fmad=false", code=code)
        assert rules(B.read_file(path)) == ["no_float_atomic"], arch


def test_float_atomics_in_sass():
    for op in ("RED.E.ADD.F32.FTZ.RN.STRONG.GPU", "REDG.E.ADD.F32", "ATOM.E.ADD.F32", "ATOMG.ADD.F64"):
        assert B.sass_kinds(op, " [R4.64], R3") == {"float_atomic"}, op
    assert B.sass_kinds("RED.E.ADD.STRONG.GPU", " [R4.64], R3") == set() and B.sass_kinds("ATOMG.E.MAX.F32", " R1") == set()


# ---------------------------------------------------------------- the text of PTX
@pytest.mark.parametrize("body, want", [
    ("\tmov.f32 %f3, %f1; add.rz.f32 %f3, %f3, %f2;", "round_to_nearest"),          # what Triton writes for one inline assembler string
    ("$L1: add.rz.f32 %f1, %f2, %f3;", "round_to_nearest"), ("/* x */ add.rz.f32 %f1, %f2, %f3;", "round_to_nearest"),
    ("\t{ add.rz.f32 %f1, %f2, %f3; }", "round_to_nearest"), ("\t@!%p1 add.rz.f32 %f1, %f2, %f3;", "round_to_nearest"),
    ("\tadd.rz.f32\n\t\t%f1,\n\t\t%f2, %f3;", "round_to_nearest"),
    ("\tmov.u32 %r1, 0; mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%f1}, {%f2}, {%f3}, {%f4};", "no_float_tensor_core"),
])
def test_a_line_is_no_statement(body, want):
    assert rules(of_ptx(body)) == [want]
    assert "no_float" in want or rules(of_ptx(body.replace(".rz", ".rn"))) == []


def test_text_that_is_no_statement_is_reported():
    assert rules(of_ptx("\tadd.rn.f32 %f1, %f2, %f3;\n\t<garbage>;")) == ["known_instruction"]


@pytest.mark.parametrize("op, want", [
    ("cvt.rz.f32.s32", {"directed"}), ("cvt.rp.f32.s64", {"directed"}), ("cvt.rm.f64.u64", {"directed"}), ("cvt.rn.f32.s32", set()),
    ("cvt.rna.tf32.f32", {"tf32", "directed"}), ("cvt.rn.satfinite.e2m3x2.f32", {"fp8"}), ("cvt.rz.satfinite.ue8m0x2.f32", {"fp8", "directed"}),
    ("cvt.rn.f12.f32", {"unknown"}), ("cvt.rn.f32.f12", {"unknown"}), ("cvt.rzi.f32.f32", set()),
    ("add.rn.sat.f32", {"modified"}), ("add.rn.new.f32", {"unknown"}),
    # a matrix instruction that the tables do not know, whatever is in its name
    ("tcgen05.mma_ws.cta_group::1.kind::tf32", {"unknown"}), ("tcgen05.foo", {"unknown"}), ("wgmma.mma_async2.sync.aligned.m64n64k8.f32.tf32.tf32", {"unknown"}),
    ("tcgen05.ld.b32x64", set()), ("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64", set()), ("wgmma.commit_group.sync.aligned", set()),
])
def test_ptx_kinds_that_passed(op, want):
    assert B.ptx_kinds(op) == want


def test_float_arithmetic_on_uniform_registers():
    """sm_120 puts a U before the name; the operations count like the others"""
    assert rules(B.read_sass(sass("UVIMNMX.S32 UR6, URZ, UR6, !UPT", "UFSETP.GEU.AND UP0, UPT, UR7, URZ, UPT", "UFADD UR4, |UR7|, -URZ", "EXIT"), "k")) == []
    _, sums = B.read_ptx(ptx("\tmul.rn.f32 %r1, %r2, %r3;\n\tadd.rn.f32 %r4, %r1, %r5;"), "k")
    assert rules(B.read_sass(sass("UFFMA UR4, UR2, UR3, UR5", "EXIT"), "k", sums)) == ["no_implicit_contraction"]
    assert rules(B.read_sass(sass("UFADD.RZ UR4, UR2, UR3", "EXIT"), "k")) == ["round_to_nearest"]
    assert rules(B.read_sass(sass("UFNEW UR4, UR2", "EXIT"), "k")) == ["known_instruction"]


def test_directed_conversion_in_sass():
    assert rules(B.read_sass(sass("I2FP.F32.S32.RZ R1, R2", "EXIT"), "k")) == ["round_to_nearest"]
    assert rules(B.read_sass(sass("I2F.U32.RP R1, R2", "MUFU.RCP R3, R1", "I2F.F32.S32.RP R4, R5", "EXIT"), "k")) == ["round_to_nearest"]      # only one belongs to the division


# ---------------------------------------------------------------- fusion
def test_fusion_in_fp64(tmp_path):
    ir = "  %3 = fmul double %1, %2\n  %4 = fadd double %3, %5\n"
    assert rules(triton_build(tmp_path, "\tfma.rn.f64 %rd4, %rd1, %rd2, %rd5;", ir)) == ["no_implicit_contraction"]
    assert rules(triton_build(tmp_path, "\tmul.rn.f64 %rd3, %rd1, %rd2;\n\tadd.rn.f64 %rd4, %rd3, %rd5;", ir)) == []
    assert rules(of_ptx("\tmul.f64 %rd3, %rd1, %rd2;\n\tadd.f64 %rd4, %rd3, %rd5;")) == ["no_implicit_contraction"]      # ptxas may fuse them
    # a fused operation of the source in fp32 does not pay for one that the compiler made in fp64
    other = "  %5 = tail call float @llvm.fma.f32(float %1, float %2, float %3)\n" + ir
    assert rules(triton_build(tmp_path, "\tfma.rn.f64 %rd4, %rd1, %rd2, %rd5;", other)) == ["no_implicit_contraction"]
    _, sums = B.read_ptx(ptx("\tmul.rn.f64 %rd3, %rd1, %rd2;\n\tadd.rn.f64 %rd4, %rd3, %rd5;"), "k")
    assert rules(B.read_sass(sass("DFMA R4, R2, R6, R8", "EXIT"), "k", sums)) == ["no_implicit_contraction"]
    assert rules(B.read_sass(sass("DMUL R4, R2, R6", "DADD R4, R4, R8", "EXIT"), "k", sums)) == []


@pytest.mark.parametrize("line, ir, want", [
    ("v_fmac_f64_e32 v[4:5], v[0:1], v[2:3]", "  %3 = fmul double %1, %2\n  %4 = fadd double %3, %5\n", ["no_implicit_contraction"]),
    ("v_fma_mix_f32 v1, v1, v2, v3 op_sel_hi:[1,1,0]", "  %3 = fmul float %1, %2\n  %4 = fadd float %3, %5\n", ["no_implicit_contraction"]),      # fp16 factors, widened
    ("v_fma_mix_f32 v1, v1, v2, v3 op_sel_hi:[1,1,0]", "  %4 = tail call float @llvm.fma.f32(float %1, float %2, float %3)\n", []),
])
def test_fusion_on_amd(tmp_path, line, ir, want):
    (tmp_path / "k.amdgcn").write_text(amdgcn(line))
    (tmp_path / "k.llir").write_text(ir)
    assert rules(B.read_file(str(tmp_path / "k.amdgcn"))) == want


def test_amd_assembly_without_the_step_before(tmp_path):
    """.s and .hsaco have no LLVM IR beside them. hipcc fuses unless it is told not to."""
    for name in ("k.s", "k.amdgcn"):
        (tmp_path / name).write_text(amdgcn("v_fmac_f32_e32 v1, v2, v3"))
        assert rules(B.read_file(str(tmp_path / name))) == ["no_implicit_contraction"], name
        (tmp_path / name).write_text(amdgcn("v_mul_f32_e32 v1, v2, v3", "v_add_f32_e32 v1, v1, v4"))
        assert rules(B.read_file(str(tmp_path / name))) == []
    (tmp_path / "k.s").write_text(amdgcn("v_fmac_f32_e32 v1, v2, v3"))
    (tmp_path / "k.s.cmd").write_text("hipcc -S -ffp-contract=off -o k.s k.hip\n")
    assert rules(B.read_file(str(tmp_path / "k.s"))) == []
    (tmp_path / "k.s.cmd").write_text("hipcc -S -ffp-contract=fast -o k.s k.hip\n")
    assert rules(B.read_file(str(tmp_path / "k.s"))) == ["no_implicit_contraction"]


LOOP = """\tmov.b32 %r6, 0f3F800000;
$L1:
\tld.global.b32 { %r2 }, [ %rd2 + 0 ];
\tfma.rn.f32 %r6, %r6, %r2, %r3;
\t@%p2 bra $L1;"""


def test_a_register_that_starts_as_a_constant(tmp_path):
    """acc = 1; for i: acc = acc * x[i] + y[i]. The product is exact on the first turn only."""
    ir = "  %7 = phi float [ 1.000000e+00, %a ], [ %15, %b ]\n  %11 = fmul float %7, %10\n  %15 = fadd float %11, %14\n"
    assert rules(triton_build(tmp_path, LOOP, ir)) == ["no_implicit_contraction"]


def test_exact_operations_are_counted_per_lane(tmp_path):
    """A vector fma by 2.0 in the IR is four exact operations. Counted as one, it left room for three inexact fusions."""
    want = B.llir_sums("  %5 = tail call <4 x float> @llvm.fma.v4f32(<4 x float> %1, <4 x float> splat (float 2.000000e+00), <4 x float> %3)\n")
    assert (want["fma"], want["exact"]) == (4, 4)
    want = B.llir_sums("  %5 = tail call <2 x float> @llvm.fma.v2f32(<2 x float> %1, <2 x float> <float 2.000000e+00, float 3.000000e+00>, <2 x float> %3)\n")
    assert (want["fma"], want["exact"]) == (2, 1)
    ir = "  %5 = tail call <4 x float> @llvm.fma.v4f32(<4 x float> %1, <4 x float> splat (float 2.000000e+00), <4 x float> %3)\n  %6 = fmul float %7, %8\n  %9 = fadd float %6, %7\n"
    body = "\tfma.rn.f32 %r1, %r2, 0f40000000, %r3;\n" * 4 + "\tfma.rn.f32 %r4, %r5, %r6, %r7;"
    assert rules(triton_build(tmp_path, body, ir)) == ["no_implicit_contraction"]


def test_twice_a_product(tmp_path):
    """LLVM writes 2 * (x * y) as t + t and fuses one of the two: fma(x, y, t). That is 2 * t in every case, see _ptx_sums. The library
    logarithm in the engine's _pass2 has 16 of them."""
    ir = "  %3 = fmul double %1, %2\n  %4 = fmul double %3, 2.000000e+00\n"
    body = "\tld.global.f64 %rd1, [%rd8];\n\tld.global.f64 %rd2, [%rd8+8];\n\tmul.rn.f64 %rd3, %rd1, %rd2;\n\tfma.rn.f64 %rd4, %rd1, %rd2, {};{}"
    build = triton_build(tmp_path, body.format("%rd3", ""), ir)
    assert rules(build) == [] and warned(build)[0] == "no_exact_contraction"
    assert rules(triton_build(tmp_path, body.format("%rd9", ""), ir)) == ["no_implicit_contraction"]
    assert rules(triton_build(tmp_path, body.format("%rd3", "\n\tmov.b64 %rd3, %rd9;"), ir)) == ["no_implicit_contraction"]      # t is written twice


def test_a_product_written_with_a_fused_operation(tmp_path):
    """sm_80 has no mul.bf16, so LLVM writes x * y + (-0.0): one rounding, the same bits. With +0.0 the sign of a zero would change."""
    ir = "  %3 = fmul <2 x bfloat> %1, %2\n"
    body = "\tmov.b32 %r9, {};\n\tfma.rn.bf16x2 %r4, %r1, %r2, %r9;"
    ok = lambda body, ir=ir: rules(triton_build(tmp_path, body, ir), extra=["allow_half_arithmetic"])
    assert ok(body.format(-2147450880)) == []
    for other in (0, 32768, -2147483648, "%r8"):             # +0.0, one lane only, one lane only, an unknown value
        assert ok(body.format(other)) == ["no_implicit_contraction"], other
    assert ok("\tfma.rn.f32 %r4, %r1, %r2, 0f80000000;", "  %3 = fmul float %1, %2\n") == []
    assert ok("\tfma.rn.f32 %r4, %r1, %r2, 0f00000000;", "  %3 = fmul float %1, %2\n") == ["no_implicit_contraction"]


def test_an_unused_lane_is_no_addition(tmp_path):
    """sm_100 puts three additions into two instructions of two lanes and throws one lane away. A lane that somebody reads counts."""
    one = "\tadd.rn.f32 %r4, %r1, %r2;\n\tadd.rn.f32 %r5, %r1, %r3;\n\tadd.rn.f32 %r6, %r4, %r5;"
    two = "\tadd.rn.f32x2 %rd3, %rd1, %rd2;\n\tadd.rn.f32x2 %rd5, %rd3, %rd4;\n\tmov.b64 {{%r1, {}}}, %rd5;{}"
    def same(body):
        for name, x, target in (("a", one, "sm_90"), ("b", body, "sm_100a")):
            (tmp_path / f"{name}.ptx").write_text(ptx(x, target=target))
        return B.same_arithmetic(str(tmp_path / "a.ptx"), str(tmp_path / "b.ptx"))
    assert same(two.format("_", "")) == []
    assert same(two.format("%r2", "")) == same(two.format("_", "\n\tst.global.b64 [%rd9], %rd5;")) == [("add", 3, 4)]
    # against the machine code every lane counts: there the unused one could hide a fusion
    _, sums = B.read_ptx(ptx(two.format("_", ""), target="sm_100a"), "k")
    assert sums["k"]["add"] == 4


# ---------------------------------------------------------------- the files of a cache entry
def test_a_lost_json(tmp_path):
    """only the .json says whether the launch may overlap the kernel in front"""
    (tmp_path / "k.ptx").write_text(ptx("\tadd.rn.f32 %r1, %r2, %r3;"))
    (tmp_path / "k.llir").write_text("")
    for tier in ("xv", "family"):
        assert rules(B.read_file(str(tmp_path / "k.ptx")), tier) == ["no_pdl_launch"]
    # a Triton older than the option writes no launch_pdl; the report says so, and with a launch instruction in the code it is an error
    old = lambda body: entry(tmp_path, body, "", launch_pdl=None)
    r = B.report(old("\tadd.rn.f32 %r1, %r2, %r3;"), "", None, "xv")
    assert r["ok"] and "launch_not_stated" in [f["rule"] for f in r["findings"]]
    assert rules(old("\tgriddepcontrol.wait;")) == ["no_pdl_launch"]


def test_the_report_says_what_was_not_read(tmp_path, monkeypatch):
    f = lambda r: {(x["severity"], x["rule"]) for x in r["findings"]}
    triton_build(tmp_path, "\tadd.rn.f32 %r1, %r2, %r3;", "")
    r = B.check([str(tmp_path / "k.ptx")], None, "xv")
    assert r["ok"] and f(r) == {("warn", "machine_code_not_read")} and r["stats"]["read"] == {"ptx": 1}
    # an entry that lost both its PTX and its machine code
    (tmp_path / "lost.llir").write_text("")
    r = B.check([str(tmp_path)], None, "xv")
    assert f(r) == {("warn", "machine_code_not_read"), ("error", "no_compiled_code")}
    # the machine code is what runs: it is compared unless one says no
    (tmp_path / "k.cubin").write_bytes(b"")
    monkeypatch.setattr(B, "_tool", lambda name: name)
    monkeypatch.setattr(B, "_run", lambda *a: sass("FADD R1, R2, R3", "FADD.RZ R1, R2, R3", "EXIT"))
    assert f(B.check([str(tmp_path / "k.ptx")], None, "xv")) == {("error", "round_to_nearest")}
    assert f(B.check([str(tmp_path / "k.ptx")], None, "xv", sass=False)) == {("warn", "machine_code_not_read")}
    monkeypatch.setattr(B, "_run", lambda *a: "")
    assert not B.check([str(tmp_path / "k.ptx")], None, "xv")["ok"]                # cuobjdump failed


def test_machine_code_of_another_kernel():
    _, sums = B.read_ptx(ptx("\tadd.rn.f32 %r1, %r2, %r3;"), "k")
    builds = B.read_sass(sass("FADD R1, R2, R3", "EXIT", name="other"), "k", sums)
    assert found(builds) == {"function other is not in the PTX", "kernel k of the PTX is not in the machine code"}


def test_the_tier_does_not_depend_on_how_the_path_is_written(tmp_path, monkeypatch):
    folder = tmp_path / "xa_dot" / ("A2" * 26)
    folder.mkdir(parents=True)
    triton_build(folder, "\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r1}, {%r2}, {%r3}, {%r4};", "")
    both = {"k": [dict(reg(), tier=["xv", "family"])]}
    for cwd, path in (("/", str(folder)), (tmp_path, f"xa_dot/{folder.name}"), (folder, "."), (tmp_path / "xa_dot", folder.name)):
        monkeypatch.chdir(cwd)
        assert [f["rule"] for f in B.check([path], both, "auto")["findings"] if f["severity"] == "error"] == ["no_float_tensor_core"], path


# ---------------------------------------------------------------- files that were cut off
def test_ptx_that_was_cut_off():
    two = ptx("\tadd.rn.f32 %r1, %r2, %r3;") + ptx("\tadd.rz.f32 %r1, %r2, %r3;", name="k2").split(".address_size 64\n")[1]
    assert rules(B.read_ptx(two, "k")[0]) == ["round_to_nearest"]
    end = two.index("}\n") + 2                               # the end of the first kernel
    start = two.index(".visible .entry k2")
    for at in list(range(1, end - 1)) + list(range(start + 1, len(two) - 2)):
        assert rules(B.read_ptx(two[:at], "k")[0]) == ["unreadable"], two[:at][-60:]


def test_assembly_that_was_cut_off():
    text = amdgcn("v_add_f32_e32 v0, v1, v2")
    whole = B.read_amdgcn(text, "k")
    assert rules(whole) == []
    for at in range(text.index("k:"), text.index("\t.end_amdhsa_kernel")):
        assert rules(B.read_amdgcn(text[:at], "k")) == ["unreadable"], text[:at][-60:]
    code = sass("FADD R1, R2, R3", "FADD R1, R2, R3", "EXIT")
    assert rules(B.read_sass(code, "k")) == [] and rules(B.read_sass(code[:code.index("EXIT")], "k")) == ["known_instruction"]


def test_hlo_that_was_cut_off():
    text = (ROOT / "faults" / "06_xla_refactored_division" / "bad_after.hlo").read_text()
    assert rules(B.read_hlo(text, "x")) == ["no_float_rewrite"]
    start = text.index("ENTRY")
    assert rules(B.read_hlo("HloModule jit_f\n\n" + text[start:start + 90], "x")) == ["unreadable"]
    for at in range(start, len(text.rstrip()) - 1, 7):
        assert rules(B.read_hlo(text[:at], "x")) == ["unreadable"], text[:at][-60:]


# ---------------------------------------------------------------- launch order
WAIT, RELEASE = "\tgriddepcontrol.wait;\n", "\tgriddepcontrol.launch_dependents;\n"


@pytest.mark.parametrize("body, want", [
    (RELEASE + "\tst.f32 [%rd1], %f1;", ["no_early_release"]),                      # a generic address can be a global one
    (RELEASE + "\tst.relaxed.global.f32 [%rd1], %f1;", ["no_early_release"]), (RELEASE + "\tst.release.gpu.global.f32 [%rd1], %f1;", ["no_early_release"]),
    (RELEASE + "\tatom.relaxed.gpu.global.add.s32 %r1, [%rd1], %r2;", ["no_early_release"]), (RELEASE + "\tst.shared.f32 [%r1], %f1;", []),
    (RELEASE + "\tcp.async.bulk.global.shared::cta [%rd1], [%r1], 16;", ["no_early_release"]),
    ("\tld.f32 %f1, [%rd1];\n" + WAIT, ["no_early_read"]), ("\tld.acquire.gpu.global.b32 %r1, [%rd1];\n" + WAIT, ["no_early_read"]),
    ("\tcp.async.cg.shared.global [%r1], [%rd1], 16;\n" + WAIT, ["no_early_read"]), ("\tld.param.u64 %rd1, [k_param_0];\n" + WAIT, []),
    ("\t@%p1 griddepcontrol.wait;\n\tld.global.f32 %f1, [%rd1];", ["no_early_read"]),          # some threads do not wait
    ("\t@%p1 bra $L2;\n" + WAIT + "$L2:\n\tld.global.f32 %f1, [%rd1];", ["no_early_read"]),    # a path around the wait
    ("\t@%p1 bra $L2;\n" + WAIT + "\tbra $L3;\n$L2:\n" + WAIT + "$L3:\n\tld.global.f32 %f1, [%rd1];", []),       # each path waits
    (WAIT + "\t@%p1 bra $L2;\n" + RELEASE + "\tret;\n$L2:\n\tst.global.f32 [%rd2], %f1;", []),                # the store is on the other path
])
def test_launch_order_on_every_path(body, want):
    assert rules(of_ptx(body)) == want


# ---------------------------------------------------------------- AMD
def test_a_correctly_rounded_division_on_amd(tmp_path):
    """LLVM writes every IEEE division with v_div_scale, a reciprocal as the seed, five fused steps and v_div_fixup: no approximation"""
    steps = ["v_div_scale_f32 v8, vcc, v7, v7, v10", "v_rcp_f32_e32 v9, v8"] + ["v_fma_f32 v15, -v8, v9, 1.0"] * 5 + ["v_div_fmas_f32 v8, v8, v9, v15", "v_div_fixup_f32 v8, v8, v7, v10"]
    assert rules(B.read_amdgcn(amdgcn(*steps), "k")) == []
    assert rules(B.read_amdgcn(amdgcn(*steps, "v_rcp_f32_e32 v1, v2"), "k")) == ["no_approx_math"]            # one more, of a plain value
    assert rules(B.read_amdgcn(amdgcn(*steps[:-1]), "k")) == ["no_approx_math"]                               # never corrected
    assert rules(B.read_amdgcn(amdgcn("v_rcp_f32_e32 v9, v7", *steps[2:]), "k")) == ["no_approx_math"]


@pytest.mark.parametrize("line, error, warning", [
    ("ds_pk_add_bf16 v0, v1", ["no_float_atomic"], []), ("ds_pk_add_rtn_f16 v2, v0, v1", ["no_float_atomic"], []), ("ds_add_u32 v0, v1", [], []),
    ("v_add_f32_e64 v0, v1, v2 clamp", [], ["no_result_modifier"]), ("v_add_f32_e64 v0, v1, v2 mul:2", [], ["no_result_modifier"]),
    ("v_mul_legacy_f32 v0, v1, v2", ["known_instruction"], []),                       # 0 * inf = 0
    ("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 3", ["round_to_nearest"], []),     # rounds toward zero from here on
    ("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0", [], ["no_ftz"]), ("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 4), 15", [], []),
    ("s_call_b64 s[0:1], other", ["known_instruction"], []), ("s_swappc_b64 s[30:31], s[16:17]", ["known_instruction"], []), ("s_call_b64 s[0:1], k", [], []),
    ("s_setreg_b32 hwreg(HW_REG_MODE), s1", ["known_instruction"], []), ("s_round_mode 0x3", ["round_to_nearest"], []),
])
def test_amd_instructions_that_passed(line, error, warning):
    b = B.read_amdgcn(amdgcn(line), "k")
    assert (rules(b), warned(b)) == (error, warning)


# ---------------------------------------------------------------- XLA
def test_xla_gives_its_own_operation_no_name():
    """a / b / c compiled to a / (b * c), as the real compiler writes it: the new product has no op_name, so nothing claims it"""
    body = """  %b = f32[64,256]{1,0} broadcast(%c), dimensions={}
  %c = f32[] constant(3)
  %multiply.1 = f32[64,256]{1,0} multiply(%p.0, %b)
  ROOT %div.0 = f32[64,256]{1,0} divide(%p.0, %multiply.1), metadata={op_name="jit(<lambda>)/div" stack_frame_id=2}"""
    assert rules(hlo(body)) == ["no_float_rewrite"]
    assert rules(hlo(body.replace("constant(3)", "constant(2)"))) == []             # times two is exact


def test_xla_numbers_the_parts_of_a_long_tuple():
    """a float all-reduce of 8 arrays: XLA writes /*index=5*/ into the type, and the whole line was dropped"""
    parts = ", ".join("/*index=5*/f32[1,8]{1,0}" if i == 5 else "f32[1,8]{1,0}" for i in range(8))
    text = f"""HloModule jit_f

%sum (a: f32[], b: f32[]) -> f32[] {{
  %a = f32[] parameter(0)
  %b = f32[] parameter(1)
  ROOT %s = f32[] add(%a, %b), metadata={{op_name="add"}}
}}

ENTRY %main (x: f32[1,8]) -> ({parts}) {{
  %x = f32[1,8]{{1,0}} parameter(0)
  ROOT %all-reduce = ({parts}) all-reduce({", ".join(["%x"] * 8)}), channel_id=1, to_apply=%sum
}}
"""
    assert rules(B.read_hlo(text, "x")) == ["no_float_reduce"]


def test_xla_line_that_cannot_be_read():
    assert rules(hlo("  %q = f32[64,256] ???\n  ROOT %r = f32[64,256]{1,0} maximum(%p.0, %p.0)")) == ["known_instruction"]


def program(type_number, op="multiply", prim="mul"):
    """a pickled program {%y = type[64] op(%x, %x)}; type_number as in xla_data.proto"""
    shape = msg((2, type_number), (3, varint(64)))
    x = msg((1, "x"), (2, "parameter"), (3, shape), (35, 1))
    y = msg((1, "y"), (2, op), (3, shape), (7, msg((2, "jit(f)/" + prim))), (35, 2), (36, varint(1) + varint(1)))
    module = msg((1, "jit__f"), (2, "main"), (3, msg((1, "main"), (2, x), (2, y), (5, 9))), (4, "p" * 200))
    return b"pickle\x83\xaf\x70\xd1\x0d\x88\x4a\x3f" + b"\0" * 16 + b"\x0a" + varint(len(module)) + module + b"."


def test_complex_numbers_and_unknown_types(tmp_path):
    line = 'multiply(%p.0, %p.0), metadata={op_name="jit(f)/mul"}'
    assert rules(hlo(f"  ROOT %r = f32[64,256]{{1,0}} {line}")) == []
    for t in ("c64", "c128", "f24"):
        assert rules(hlo(f"  ROOT %r = {t}[64,256]{{1,0}} {line}")) == ["known_instruction"], t
    for number, want in ((11, []), (15, ["known_instruction"]), (18, ["known_instruction"]), (99, ["known_instruction"]), (4, [])):       # f32, c64, c128, a new one, s32
        (tmp_path / "p.pkl").write_bytes(program(number))
        assert rules(B.read_file(str(tmp_path / "p.pkl"))) == want, number
    (tmp_path / "p.pkl").write_bytes(program(11, prim="div"))
    assert rules(B.read_file(str(tmp_path / "p.pkl"))) == ["no_float_rewrite"]


def test_an_operation_without_a_name_beside_the_draft_model():
    """it belongs to the draft if it takes a float that the draft computed, or if only the draft reads its result"""
    at = lambda name, op, *operands, type="f32", file="ops.py", prim="add": B.Hlo("c", name, op, type, operands, (), prim, site=(f"{file}:f:1", "main.py:g:2"))
    nameless = lambda *operands: at("m", "multiply", *operands, prim="")
    ends = [at("out", "add", "m", "m")]
    kinds = lambda *ins: sorted(k for k, _ in B.hlo_kinds(ins, draft=("draft.py",)))
    logits, token = at("d", "add", "p", "p", file="draft.py"), at("t", "argmax", type="s32", file="draft.py")._replace(op="select")
    assert kinds(logits, nameless("d", "w"), *ends) == ["draft"]
    assert kinds(token, at("f", "convert", "t"), nameless("f", "w"), *ends) == ["unnamed"]          # a proposed token is an integer
    assert kinds(at("d", "add", "m", "m", file="draft.py"), nameless("p", "w")) == ["draft"]
    assert kinds(at("d", "add", "m", "m", file="draft.py"), nameless("p", "w"), *ends) == ["unnamed"]       # the target model reads it too


def test_a_broken_file_does_not_end_the_run(tmp_path):
    """whatever goes wrong in one file is one error in the report"""
    good, bad = tmp_path / "a.ptx", tmp_path / "b.ptx"
    for f in (good, bad):
        f.write_text(ptx("\tadd.rn.f32 %r1, %r2, %r3;"))
        f.with_suffix(".json").write_text('{"launch_pdl": false}')
    bad.with_suffix(".json").write_text("[1, 2]")            # JSON, but not what Triton writes
    r = B.check([str(good), str(bad)], None, "xv")
    assert not r["ok"] and r["covered"] == 2 and [(f["rule"], f["where"]) for f in r["findings"] if f["severity"] == "error"] == [("unreadable", str(bad))]


def test_a_code_object_has_no_mode(tmp_path):
    """llvm-objdump prints the instructions of a .hsaco and not the descriptor with the rounding mode; the report says so"""
    text = "0000000000001000 <k>:\n\tv_add_f32_e32 v0, v1, v2      // 000000001000: 02000501\n\ts_endpgm                      // 000000001004: BF810000\n"
    b, = B.read_amdgcn(text, "k.hsaco")
    assert rules([b]) == [] and [n for n, _ in b.notes] == ["mode_not_read"]


def test_an_empty_stablehlo(tmp_path):
    """it once ended the whole run with a traceback"""
    shutil.copy(ROOT / "faults" / "06_xla_refactored_division" / "good_after.hlo", tmp_path / "e.hlo")
    assert rules(B.read_file(str(tmp_path / "e.hlo"))) == []
    (tmp_path / "e.stablehlo").write_text("")
    assert rules(B.read_file(str(tmp_path / "e.hlo"))) == ["unreadable"]


# ---------------------------------------------------------------- coverage boundaries: what the module text says this check cannot see
def test_limit_order_and_operands_are_not_compared():
    a = "\tadd.rn.f32 %r4, %r1, %r2;\n\tadd.rn.f32 %r5, %r4, %r3;"                   # (x1 + x2) + x3
    b = "\tadd.rn.f32 %r4, %r2, %r3;\n\tadd.rn.f32 %r5, %r1, %r4;"                   # x1 + (x2 + x3)
    x = struct.unpack("3f", struct.pack("3f", 1e8, -1e8, 1.0))
    assert (x[0] + x[1]) + x[2] != struct.unpack("f", struct.pack("f", x[0] + struct.unpack("f", struct.pack("f", x[1] + x[2]))[0]))[0]
    (_, one), (_, two) = B.read_ptx(ptx(a), "k"), B.read_ptx(ptx(b), "k")
    assert one == two and rules(of_ptx(b)) == []


def test_limit_a_fusion_and_a_split_cancel(tmp_path):
    ir = "  %1 = tail call float @llvm.fma.f32(float %a, float %b, float %c)\n  %2 = fmul float %d, %e\n  %3 = fadd float %2, %f\n"
    swapped = "\tmul.rn.f32 %r1, %r11, %r12;\n\tadd.rn.f32 %r1, %r1, %r13;\n\tfma.rn.f32 %r2, %r14, %r15, %r16;"      # the wrong one of the two is fused
    assert rules(triton_build(tmp_path, swapped, ir)) == []
    _, sums = B.read_ptx(ptx("\tmul.rn.f32 %r1, %r2, %r3;\n\tadd.rn.f32 %r4, %r1, %r5;"), "k")       # fused in one copy of the code, not in the other
    assert rules(B.read_sass(sass("FFMA R1, R2, R3, R4", "FMUL R1, R2, R3", "FADD R4, R1, R5", "EXIT"), "k", sums)) == []


def test_limit_a_sum_by_compare_and_swap():
    loop = "$L1:\n\tadd.rn.f32 %f2, %f1, %f3;\n\tatom.global.cas.b32 %r1, [%rd1], %f1, %f2;\n\t@%p1 bra $L1;"
    assert rules(of_ptx(loop)) == []


def test_limit_a_division_hides_the_machine_code():
    """the steps of the division are fused operations too, so a fusion made by ptxas cannot be counted: a warning, no error"""
    _, sums = B.read_ptx(ptx("\tdiv.rn.f32 %f1, %f2, %f3;\n\tmul.rn.f32 %f4, %f1, %f2;\n\tadd.rn.f32 %f5, %f4, %f3;"), "k")
    build = B.read_sass(sass("MUFU.RCP R1, R2", "FFMA R3, R1, R2, R4", "FFMA R5, R6, R7, R8", "EXIT"), "k", sums)
    assert rules(build) == [] and warned(build) == ["no_uncompared_code"]
    _, sums = B.read_ptx(ptx("\tex2.approx.f32 %f1, %f2;\n\tmul.rn.f32 %f4, %f1, %f2;\n\tadd.rn.f32 %f5, %f4, %f3;"), "k")       # FMUL scales the argument
    assert warned(B.read_sass(sass("FMUL R1, R2, 16777216", "MUFU.EX2 R1, R1", "FFMA R3, R1, R2, R4", "EXIT"), "k", sums)) == ["no_uncompared_code"]


def test_limit_the_machine_code_of_half_arithmetic():
    """only the PTX is judged: no_half_arithmetic, unless the plan operator names the exception"""
    _, sums = B.read_ptx(ptx("\tmul.rn.bf16 %rs1, %rs2, %rs3;\n\tadd.rn.bf16 %rs4, %rs1, %rs5;"), "k")
    assert rules(B.read_sass(sass("HFMA2.BF16_V2 R4, R2, R3, R5", "EXIT"), "k", sums)) == []
    assert rules(of_ptx("\tmul.rn.bf16 %rs1, %rs2, %rs3;")) == ["no_half_arithmetic"]


def test_limit_another_build_with_equal_counts():
    _, sums = B.read_ptx(ptx("\tadd.rn.f32 %r1, %r2, %r3;"), "k")
    assert rules(B.read_sass(sass("FADD R9, R8, R7", "EXIT"), "k", sums)) == []


def test_limit_a_file_cut_between_two_kernels():
    one = ptx("\tadd.rn.f32 %r1, %r2, %r3;")
    two = one + ptx("\tadd.rz.f32 %r1, %r2, %r3;", name="k2").split(".address_size 64\n")[1]
    assert rules(B.read_ptx(two[:len(one)], "k")[0]) == []
    _, sums = B.read_ptx(two[:len(one)], "k")                # with the machine code it shows
    assert rules(B.read_sass(sass("FADD R1, R2, R3", "EXIT") + sass("FADD R1, R2, R3", "EXIT", name="k2"), "k", sums)) == ["known_instruction"]


def test_limit_the_tier_comes_from_the_folder():
    b, = of_ptx("\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r1}, {%r2}, {%r3}, {%r4};")
    both = {"k": [dict(reg(), tier=["xv", "family"])]}
    errors = lambda where: [f["rule"] for f in B.judge(b._replace(where=where), both, "auto") if f["severity"] == "error"]
    assert errors(f"/cache/xa_dot/{'A2' * 26}/k.ptx") == ["no_float_tensor_core"] and errors(f"/cache/{'A2' * 26}/k.ptx") == []


def test_limit_the_launch_of_an_nvcc_kernel(tmp_path):
    (tmp_path / "k.ptx").write_text("//\n// Generated by NVIDIA NVVM Compiler\n//\n" + ptx("\tadd.rn.f32 %r1, %r2, %r3;"))
    assert rules(B.read_file(str(tmp_path / "k.ptx"))) == []


def test_limit_a_wrong_operand_under_a_right_label():
    body = '  ROOT %a = f32[64,256]{{1,0}} multiply(%p.0, %{}), metadata={{op_name="jit(f)/mul"}}\n  %c = f32[64,256]{{1,0}} negate(%p.0)'
    assert rules(hlo(body.format("p.0"))) == rules(hlo(body.format("c"))) == []
