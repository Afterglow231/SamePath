"""The bits do not depend on -march, on the way fma is computed, on the number of threads or on the optimisation level; and a build
or a process with other fp32 arithmetic is refused."""
import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_ref_ops import SAMPLE, bf16, same_bits

from samepath_spec.ref import build, ops

X86 = platform.machine() == "x86_64"
FLAGS_CPU = set(build._cpu_features().split())


def results():
    """One call of every C++ function on inputs that reach vector bodies, tails and block borders"""
    rng = np.random.default_rng(11)
    out = {}
    for n in ops.UNARY:
        x = SAMPLE[f"math.{n}.x"] if f"math.{n}.x" in SAMPLE else np.r_[rng.standard_normal(5001) * 5, [0.0, -0.0]].astype(np.float32)
        out[n] = ops.unary(n, x)
    out["div"] = ops.div(SAMPLE["math.div.x"], SAMPLE["math.div.b"])
    out["xsum"] = ops.xsum(SAMPLE["math.xsum.x"])
    x, w = bf16(rng, (37, 1100)), bf16(rng, (53, 1100), 0.02, 1.0)
    out["linear"], out["cells"] = ops.linear(x, w), ops.linear_cells(x, w, 4)
    out["rmsnorm"] = ops.rmsnorm(x, w[0], rounded=False)
    q, k, v = (bf16(rng, (700, h, 48), 1, 0) for h in (4, 2, 2))
    pos, table = np.arange(700), ops.rope_table(700, 48, 1e6)
    out["rope"] = ops.rope(q, pos, table)
    for name, kw in (("attention", {}), ("window", dict(window=100)), ("tile", dict(tile=32))):
        out[name] = ops.attention(q, k, v, pos, 48 ** -0.5, **kw)
    g = bf16(rng, (40, 128), 1, 0)
    out["router"], ids = ops.moe_router(g, 8)
    out["router4"], _ = ops.moe_router_gemma4(g, 8, bf16(rng, (1, 128), 1, 0)[0])
    out["experts"] = ops.moe_experts(x[:9, :256], ids[:9, :2], bf16(rng, (128, 64, 256), 0.02, 0), bf16(rng, (128, 256, 32), 0.02, 0), ops.silu_mul)
    out["combine"] = ops.moe_combine(out["experts"], out["router"][:9, :2])
    lg = ops.to_f32(bf16(rng, (5, 30001), 3, 0))
    out["log_softmax"] = ops.log_softmax(lg)
    out["tree"] = ops.all_reduce_tree(np.moveaxis(out["cells"], 1, 0))
    return out


def save(path, march, threads):
    """Entry point of the child processes below"""
    ops.use_library(build.load("core", march))
    ops.set_threads(threads)
    np.savez(path, **results())


def child(tmp_path, march="native", threads=3, **env):
    path = tmp_path / f"{march}-{threads}-{len(list(tmp_path.iterdir()))}.npz"
    here = Path(__file__).parent
    code = f"import sys; sys.path[:0] = {[str(here), str(here.parent)]!r}; import test_ref_build as t; t.save({str(path)!r}, {march!r}, {threads})"
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ, **env}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return np.load(path)


@pytest.fixture(scope="module")
def reference():
    ops.use_library(build.load("core", "native"))
    ops.set_threads(1)
    yield results()
    ops.use_library(None)
    ops.set_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))


def compare(got, want):
    assert set(got.keys()) == set(want)
    for name in want:
        try:
            same_bits(got[name], want[name])
        except AssertionError as e:
            raise AssertionError(f"{name}: {e}") from None


@pytest.mark.parametrize("threads", [2, 3, 7, 12])
def test_threads(reference, tmp_path, threads):
    compare(child(tmp_path, threads=threads), reference)


@pytest.mark.skipif(not X86, reason="the levels below are x86-64")
@pytest.mark.parametrize("march", ["x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4"])
def test_march(reference, tmp_path, march):
    if march == "x86-64-v4" and "avx512bw" not in FLAGS_CPU or march == "x86-64-v3" and "avx2" not in FLAGS_CPU:
        pytest.skip(f"this CPU cannot run {march}")
    compare(child(tmp_path, march), reference)


@pytest.mark.skipif(not X86, reason="the tunable below is for x86-64")
def test_software_fma(reference, tmp_path):
    """Plain x86-64 has no fma instruction, so the code calls the C library, which uses the CPU's fma if there is one. The tunable makes
    glibc compute it without that instruction, as on an old CPU."""
    env = dict(GLIBC_TUNABLES="glibc.cpu.hwcaps=-FMA,-FMA4")
    code = "import ctypes; print(ctypes.cast(ctypes.CDLL('libm.so.6').fmaf, ctypes.c_void_p).value % 4096)"
    where = [subprocess.run([sys.executable, "-c", code], env={**os.environ, **e}, capture_output=True, text=True).stdout for e in ({}, env)]
    if not where[0] or where[0] == where[1]:
        pytest.skip("this C library did not switch to another fma")
    compare(child(tmp_path, "x86-64", **env), reference)


def compile_with(tmp_path, *flags):
    so = tmp_path / "other.so"
    subprocess.run([os.environ.get("CXX", "g++"), *build.FLAGS, *flags, "-o", str(so), str(build.HERE / "core.cpp")], check=True)
    return ctypes.CDLL(str(so))


@pytest.mark.parametrize("level", ["-O0", "-O2"])
def test_optimisation_level(reference, tmp_path, level):
    ops.use_library(compile_with(tmp_path, level))
    try:
        compare(results(), reference)
    finally:
        ops.use_library(build.load("core", "native"))


@pytest.mark.skipif("fma" not in FLAGS_CPU, reason="the compiler can only contract when the CPU has fma")
def test_contracted_build_is_refused(tmp_path):
    lib = compile_with(tmp_path, "-march=x86-64-v3", "-ffp-contract=fast")
    with pytest.raises(RuntimeError, match="self check 3"):
        build.check(lib)


# ------------------------------------------------------------------------------------------------------------ the mode of the CPU
# mode(bits) sets the bits of MXCSR that decide the arithmetic: 0x8040 flush-to-zero and denormals-are-zero, 0x6000 round toward zero
MODE = f"""import ctypes, sys
import numpy as np
sys.path.insert(0, {str(Path(__file__).parent.parent)!r})
from samepath_spec.ref import build, gdn, ops
m = ctypes.CDLL(None)
class Env(ctypes.Structure): _fields_ = [("x87", ctypes.c_uint * 7), ("mxcsr", ctypes.c_uint)]
def mode(bits):
    e = Env(); m.fegetenv(ctypes.byref(e)); e.mxcsr = e.mxcsr & ~0xE040 | bits; m.fesetenv(ctypes.byref(e))
def attempt(what, f):
    try:
        print(what, "gave", hex(int(np.asarray(f()).reshape(-1)[0])))
    except RuntimeError as err:
        print(what, "refused:", err)
x, w = np.full((64, 8), 0x3F80, np.uint16), np.full(8, 0x0040, np.uint16)        # ones times a subnormal scale
norm = lambda: ops.rmsnorm(x, w)
safe = lambda: gdn.safe_exp(np.array([-87.4], np.float32)).view(np.uint32)       # a subnormal result
"""


def mode_child(code, threads=4):
    r = subprocess.run([sys.executable, "-c", MODE + code], env={**os.environ, "OMP_NUM_THREADS": str(threads)}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.splitlines()


on_x86 = pytest.mark.skipif(not X86, reason="MXCSR is an x86 register")


@on_x86
def test_normal_process_gives_subnormal_results():
    assert mode_child("attempt('norm', norm); attempt('safe_exp', safe)") == ["norm gave 0x40", "safe_exp gave 0x782154"]


@on_x86
@pytest.mark.parametrize("bits, fault", [("0x8040", 1), ("0x8000", 1), ("0x0040", 1), ("0x2000", 2), ("0x4000", 2), ("0x6000", 2)])
@pytest.mark.parametrize("library", ["core", "gdn"])
def test_changed_mode_is_refused_when_a_library_loads(library, bits, fault):
    """Another library in the process can change how the CPU computes, before this one is loaded"""
    line, = mode_child(f"build.build({library!r}); mode({bits}); attempt('load', lambda: build.load({library!r}) and 0)")
    assert line.startswith(f"load refused: IEEE fp32 self check {fault} failed")


@on_x86
def test_changed_mode_is_refused_after_loading():
    """The check runs before every call, for both libraries and for what numpy computes in ops.py"""
    lines = mode_child("""norm(); safe()
mode(0x8040)
attempt('norm', norm); attempt('safe_exp', safe)
one = np.ones((1, 4), np.float32)
attempt('residual_add', lambda: ops.residual_add(one, one)[1]); attempt('temperature_div', lambda: ops.temperature_div(one, 0.6))
attempt('rope_table', lambda: ops.rope_table(4, 4, 1e4)); attempt('sample', lambda: ops.sample(-one[0], 1, 2))
mode(0)
attempt('norm', norm); attempt('safe_exp', safe)""")
    assert all("refused: IEEE fp32 self check 1" in line for line in lines[:6]), lines
    assert lines[6:] == ["norm gave 0x40", "safe_exp gave 0x782154"]


@on_x86
def test_worker_threads_with_another_mode_are_refused():
    """A thread of the OpenMP pool keeps the mode it was created with, also when the calling thread is back to normal"""
    lines = mode_child("""mode(0x8040)
attempt('first', safe)
mode(0)
attempt('norm', norm); attempt('safe_exp', safe)""")
    assert len(lines) == 3 and all("refused: IEEE fp32 self check 1" in line for line in lines), lines


def test_torch_flush_denormal_is_refused():
    pytest.importorskip("torch", reason="needs torch")
    lines = mode_child("import torch; attempt('norm', norm); torch.set_flush_denormal(True); attempt('norm', norm)", threads=1)
    assert lines[0] == "norm gave 0x40" and "refused: IEEE fp32 self check 1" in lines[1], lines


def test_library_without_a_self_check_is_refused(tmp_path):
    (tmp_path / "a.cpp").write_text('extern "C" long f() { return 0; }')
    subprocess.run([os.environ.get("CXX", "g++"), "-shared", "-fPIC", "-o", str(tmp_path / "a.so"), str(tmp_path / "a.cpp")], check=True)
    with pytest.raises(RuntimeError, match="no selfcheck"):
        build.check(ctypes.CDLL(str(tmp_path / "a.so")))
    for cpp in build.HERE.glob("*.cpp"):
        build.check(build.load(cpp.stem))


def test_cache_folder_is_configurable(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMEPATH_REF_CACHE", str(tmp_path / "c"))
    assert build.build("core").parent == tmp_path / "c"
