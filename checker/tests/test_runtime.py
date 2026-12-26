"""Tests of the launch recorder and of its checker (L3). CPU only.

A small stand-in engine (a package called sglang, written to a temporary folder) runs in a child process under the recorder: torch
operations are real, the C library is real, Triton is a stand-in with the same interface (JITFunction.run needs a GPU).
test_runtime_engine.py does the same with functions of the real engine.
RESULTS.md says what ran on a GPU.
"""
import copy
import functools
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from samepath_spec.check import runtime  # noqa: E402

needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed")
needs_recorder = pytest.mark.skipif(sys.version_info < (3, 11), reason="the launch recorder needs Python 3.11")
needs_gcc = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ is not installed")

FILES = {
    # Triton stand-in: same attributes and call path as triton 3.7 (kernel[grid](...) -> JITFunction.run -> CompiledKernel). It takes the
    # name of the other Triton package the recorder knows, because torch.compile imports the real `triton`.
    "tokenspeed_triton/__init__.py": "from .runtime.jit import jit\n",
    "tokenspeed_triton/runtime/__init__.py": "",
    "tokenspeed_triton/runtime/jit.py": """
        import types
        class JITFunction:
            def __init__(self, fn): self.fn, self.debug, self.compiled = fn, None, {}
            def __getitem__(self, grid): return lambda *a, **k: self.run(*a, grid=grid, warmup=False, **k)
            def warmup(self, *a, grid, **k): return self.run(*a, grid=grid, warmup=True, **k)
            def run(self, *args, grid, warmup, **kw):
                key = tuple(sorted(kw.items()))
                if key not in self.compiled:
                    meta = dict(launch_pdl=False, debug=False, enable_fp_fusion=True)
                    meta.update({k: v for k, v in kw.items() if k in meta})
                    self.compiled[key] = types.SimpleNamespace(metadata=types.SimpleNamespace(**meta), hash=f"h{len(self.compiled)}")
                return self.compiled[key]
        def jit(fn): return JITFunction(fn)
        """,
    "sglang/__init__.py": "from sglang._xa_mode import install; install()\n",
    "sglang/srt/__init__.py": "", "sglang/srt/model_executor/__init__.py": "", "sglang/srt/utils/__init__.py": "",
    # the engine wraps JITFunction.run itself: the site of a launch must not become this file
    "sglang/_xa_mode.py": """
        def install():
            from tokenspeed_triton.runtime.jit import JITFunction
            original = JITFunction.run
            def run(self, *args, grid, warmup, **kw): return original(self, *args, grid=grid, warmup=warmup, **kw)
            JITFunction.run = run
        """,
    # operators that the engine registers from Python (srt/utils/common.py); on a GPU the key is CUDA
    "sglang/srt/utils/common.py": """
        import torch
        library = torch.library.Library("sglang", "FRAGMENT")
        def direct_register_custom_op(op_name, op_func, mutates_args, fake_impl=None, target_lib=None):
            library.define(op_name + torch.library.infer_schema(op_func, mutates_args=mutates_args))
            library.impl(op_name, op_func, "CPU")
        """,
    "sglang/srt/custom.py": """
        from __future__ import annotations
        import torch
        from sglang.srt import kernels
        from sglang.srt.utils import common
        def _twice(x: torch.Tensor, stray: bool) -> torch.Tensor:
            (kernels.stray_kernel if stray else kernels.exact_gemm)[(1,)](x, enable_fp_fusion=False)
            return x + x
        common.direct_register_custom_op("twice", _twice, mutates_args=[])
        def twice(x, stray=False):
            return torch.ops.sglang.twice(x, stray)
        """,
    "sglang/srt/kernels.py": """
        import tokenspeed_triton as triton
        @triton.jit
        def exact_gemm(x, y): pass
        @triton.jit
        def stray_kernel(x): pass
        @triton.jit
        def stock_attention(x): pass
        def matmul(x, y, n=1, **kw):
            exact_gemm[(n, 2)](x, y, enable_fp_fusion=False, **kw)
        def slice_weights(x):
            exact_gemm.warmup(x, x, grid=(1,), enable_fp_fusion=False)
            exact_gemm[(9,)](x, x, enable_fp_fusion=False)
        def launch_that_fits(kernel, grid, *args):   # launches the kernel it is given
            kernel[grid](*args, enable_fp_fusion=False)
        def matmul_in_blocks(x):
            launch_that_fits(exact_gemm, (3,), x, x)
        def launch_stray(x):
            launch_that_fits(stray_kernel, (3,), x)
        def attend(x):                             # one backend for both models, as in SGLang
            stock_attention[(1,)](x, enable_fp_fusion=False)
            return x.softmax(-1)
        """,
    "sglang/srt/native.py": """
        import ctypes
        LIB = None
        def attention(rows):
            global LIB
            if LIB is None:
                import os
                LIB = ctypes.CDLL(os.environ["FAKE_LIB"])
                LIB.fake_attention.restype = ctypes.c_int
                LIB.fake_attention.argtypes = [ctypes.c_int]
            return LIB.fake_attention(rows)
        """,
    "sglang/srt/layers.py": """
        import torch
        import torch.nn.functional as F
        def norm(x):
            y = x.view(-1, 4).float()
            return torch.softmax(
                y, dim=-1) + 1.0
        def upstream(x):
            return x.sum()
        def lookup(ids, table):
            return table[ids], ids + 1
        def to_bf16(x):
            return x.to(torch.bfloat16)
        def largest(x):
            return x.max(dim=1).values, x.max(-1)[0], x.max()
        def pick(x):
            return x.argmax(-1), torch.arange(4).argmax(-1)
        def pick_one(x):
            values, ids = x.max(dim=-1)
            return ids
        @torch.compile(backend="eager")
        def fused(x):
            return x * 2 + 1
        """,
    "sglang/srt/model_executor/model_runner.py": """
        import torch
        from sglang.srt import kernels, layers
        class Attention(torch.nn.Module):
            def forward(self, x): return kernels.attend(x)
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = Attention()
            def forward(self, x): return self.attention(x)
        class ModelRunner:
            def __init__(self, is_draft_worker=False):
                self.is_draft_worker, self.model = is_draft_worker, Model()
            def load_model(self):
                self.w = torch.ones(4, 4) * 0.5        # load phase: not judged
                kernels.slice_weights(self.w)
            def forward(self, x):
                kernels.matmul(x, self.w)
                return layers.norm(x)
        """,
}

REGISTRY = {
    "engine_commit": "test",
    "kernels": [
        dict(name="exact_gemm", file="python/sglang/srt/kernels.py", lang="triton", plan_op="linear", tier=["xv"], arch=["sm90"],
             launch_sites=[dict(file="srt/kernels.py", func="matmul"), dict(file="srt/kernels.py", func="slice_weights")],
             attrs=dict(pdl=False, fp_fusion=False), evidence=dict(op_test="t", status="tested")),
        dict(name="attn_kernel", entry=["fake_attention"], file="srt/native.py", lang="cuda", plan_op="attention", tier=["xv"], arch=["sm90"],
             launch_sites=[dict(file="srt/native.py", func="attention")], attrs=dict(pdl=False), evidence=dict(op_test=None, status="registry")),
        dict(name="amd_kernel", file="srt/native.py", lang="hip", plan_op="attention", tier=["xv"], arch=["gfx942"], launch_sites=[],
             attrs=dict(pdl=False), evidence=dict(op_test=None, status="registry")),
        dict(name="stock_attention", file="srt/kernels.py", lang="triton", plan_op="attention", tier=["xv"], arch=["nvidia"], role="draft",
             launch_sites=[dict(file="srt/kernels.py", func="attend")], attrs=dict(pdl=False, fp_fusion=False), evidence=dict(op_test=None, status="registry")),
    ],
    "torch_sites": [
        dict(file="srt/layers.py", func="norm", call="torch.softmax", disposition="plan_op", plan_op="log_softmax", reason=""),
        dict(file="srt/layers.py", func="norm", call="arith", disposition="exact", plan_op=None, reason="test"),
        dict(file="srt/layers.py", func="upstream", call=".sum", disposition="bypassed", plan_op=None, reason="the xv path never gets here"),
        dict(file="srt/layers.py", func="to_bf16", call=".to", disposition="exact", plan_op=None, reason="the plan rounds here"),
        dict(file="srt/layers.py", func="pick", call=".argmax", disposition="plan_op", plan_op="sample", reason=""),
        dict(file="srt/kernels.py", func="attend", call=".softmax", disposition="not_in_path", plan_op=None, reason="draft", assume=["draft_only"]),
        dict(file="srt/kernels.py", func="launch_that_fits", call="launch ?", disposition="plan_op", plan_op="linear", reason=""),
        dict(file="srt/custom.py", func="_twice", call="arith", disposition="exact", plan_op=None, reason="test"),
    ],
}

GOOD = """
    from sglang.srt import native, layers
    from sglang.srt.model_executor.model_runner import ModelRunner
    import torch
    x = torch.randn(3, 4)
    m = ModelRunner(); m.load_model()
    with torch.inference_mode():
        for _ in range(5): m.forward(x)
        native.attention(7)
        layers.lookup(torch.tensor([0, 1]), x); layers.to_bf16(x); layers.largest(x); layers.pick(x)
"""


@pytest.fixture
def engine(tmp_path):
    for name, text in FILES.items():
        path = tmp_path / "python" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
    if shutil.which("g++"):
        source = tmp_path / "lib.cpp"
        source.write_text('extern "C" int fake_attention(int rows) { return rows + 1; }\n')
        subprocess.run(["g++", "-shared", "-fPIC", "-o", str(tmp_path / "libfake.so"), str(source)], check=True)
    return tmp_path


def environment(engine, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_")}
    return dict(env, SGLANG_DET_PRESET="xv", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", FAKE_LIB=str(engine / "libfake.so"),
                PYTHONPATH=os.pathsep.join([str(engine / "python"), ROOT, env.get("PYTHONPATH", "")]),
                SAMEPATH_RECORD=str(engine / "run.json"), SAMEPATH_RECORD_INTERVAL="0.2") | extra


def record(engine, script, **extra):
    script = "import samepath_spec.check.runtime\n" + textwrap.dedent(script)
    done = subprocess.run([sys.executable, "-c", script], env=environment(engine, **extra), capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    logs = sorted(engine.glob("run.*.json"))
    assert len(logs) == 1 and not list(engine.glob("*.partial")) and not list(engine.glob("*.tmp"))
    return json.loads(logs[0].read_text())


def verdict(folder, registry=REGISTRY, compare_source=True, arch="sm90", gpus=1):
    report = runtime.check([str(folder / "run.json")], registry, "xv", arch, str(folder / "python") if compare_source else None, gpus)
    json.dumps(report)
    assert set(report) == {"check", "ok", "covered", "findings", "stats"}
    return report


def rules(report, severity="error"):
    return sorted(f["rule"] for f in report["findings"] if f["severity"] == severity)


def rows(log, table, phase="serve"):
    return [r for r in log[table] if r["phase"] == phase]


# ---------------------------------------------------------------------------------------------------------------------

def test_without_the_variable_nothing_is_installed(engine):
    env = environment(engine)
    env.pop("SAMEPATH_RECORD")
    script = ("import sys, ctypes; before = (list(sys.meta_path), ctypes.CDLL.__init__); import samepath_spec.check.runtime as r;"
              "assert before == (list(sys.meta_path), ctypes.CDLL.__init__) and r.recorder is None and 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", script], env=env, check=True)
    assert not list(engine.glob("run*"))


@needs_recorder
@needs_torch
@needs_gcc
def test_log_and_verdict_of_a_clean_run(engine):
    log = record(engine, GOOD)
    kernels = {k["name"]: k for k in rows(log, "kernels")}
    assert set(kernels) == {"exact_gemm", "fake_attention"}
    gemm = kernels["exact_gemm"]
    assert (gemm["file"], gemm["count"], gemm["grids"], gemm["lang"]) == ("srt/kernels.py", 5, [[1, 2]], "triton")
    assert gemm["attrs"] == dict(pdl=False, is_debug=False, fp_fusion=False)
    assert (gemm["site"]["file"], gemm["site"]["func"], gemm["site"]["call"]) == ("srt/kernels.py", "matmul", "exact_gemm[n, 2]")
    assert kernels["fake_attention"]["site"]["func"] == "attention" and kernels["fake_attention"]["attrs"]["pdl"] is None
    # the warmup call in slice_weights compiles only; the launch after it belongs to the load phase
    assert [k["grids"] for k in rows(log, "kernels", "load")] == [[[9]]]

    ops = {(r["op"], r["kind"], r["site"]["func"], r["site"]["call"]) for r in rows(log, "torch_ops")}
    assert ("aten.softmax.int", "compute", "norm", "torch.softmax") in ops
    assert ("aten.add.Tensor", "compute", "norm", "+") in ops
    assert ("aten.to.dtype", "cast", "to_bf16", "x.to") in ops
    assert not any(func == "lookup" for _, _, func, _ in ops)          # indexing is exact, and ids + 1 has no float
    # which position wins among equal floats is a choice, so argmax is logged; the largest value itself is not
    assert [(op, call) for op, kind, _, call in ops if kind == "choice"] == [("aten.argmax.default", "x.argmax")]
    assert log["exact_ops"]["aten.view.default"] == 5
    assert str(engine) not in json.dumps(log)                          # no absolute paths in a log

    report = verdict(engine)
    assert report["ok"], report["findings"]
    assert not rules(report, "warn") and report["stats"]["registry_only_kernels"]
    assert report["stats"]["kernels"] == 2 and report["stats"]["rounding_casts"] == 1 and report["stats"]["gpu_processes"] == 1
    assert report["covered"] == report["stats"]["kernels"] + report["stats"]["torch_sites"] > 3
    assert rules(verdict(engine, gpus=None), "warn") == ["gpus_not_stated"] and rules(verdict(engine, gpus=2)) == ["other_gpu_count"]
    # a CPU run does not know its GPU; on AMD the kernels of the run are the wrong ones and the AMD kernel is missing (a warning)
    assert log["arch"] is None and rules(verdict(engine, arch=None)) == ["unknown_arch"]
    assert rules(verdict(engine, arch="gfx942")) == ["wrong_arch"] * 2 and "never_launched" in rules(verdict(engine, arch="gfx942"), "warn")


@needs_recorder
@needs_torch
@needs_gcc
@pytest.mark.parametrize("line, expected", [
    ("kernels.stray_kernel[(1,)](x)", ["unknown_kernel"]),
    ("kernels.matmul(x, x, launch_pdl=True)", ["pdl_on"]),
    ("kernels.exact_gemm[(1, 2)](x, x, enable_fp_fusion=False)", ["unknown_launch_site"]),
    ("kernels.matmul(x, x, debug=True)", []),
    ("layers.upstream(x)", ["ran_against_registry"]),
    ("torch.exp(x)", ["unknown_torch_site"]),
    ("torch.topk(x, 2); torch.sort(x); layers.pick_one(x)", ["unknown_torch_site"] * 3),
    ("x.half(); layers.to_bf16(x)", []),
    ("layers.fused(x)", ["unknown_torch_site"] * 3),           # the call, and the two operations of the generated code (backend "eager")
    ("import threading; t = threading.Thread(target=kernels.matmul, args=(x, x)); t.start(); t.join()", ["unwatched_thread"]),
    ("import torch.distributed as d; d.init_process_group('gloo', init_method='file://' + os.environ['FAKE_LIB'] + '.rdv', rank=0, "
     "world_size=1); d.barrier(); d.all_reduce(torch.ones(3, dtype=torch.int64)); d.all_reduce(x)", ["float_collective"]),
])
def test_what_does_not_belong_is_reported(engine, line, expected):
    log = record(engine, GOOD + "    import os; from sglang.srt import kernels\n    " + line + "\n")
    report = verdict(engine)
    assert rules(report) == expected, report["findings"]
    assert report["ok"] == (not expected)
    if "debug=True" in line:
        assert "debug_kernel" in rules(report, "warn")
    if "half" in line:                      # a rounding that the registry does not have is a warning with its line
        rounding, = [f for f in report["findings"] if f["rule"] == "unregistered_rounding"]
        assert "other/<string>" in rounding["where"] and "float32 to torch.float16" in rounding["what"] and report["stats"]["rounding_casts"] == 3
    if "all_reduce" in line:
        got = {(c["op"], c["reduce_op"], tuple(c["dtypes"]), tuple(c["elements"])) for c in log["collectives"]}
        assert got == {("c10d.allreduce_.default", "SUM", ("torch.int64",), (3,)), ("c10d.allreduce_.default", "SUM", ("torch.float32",), (12,))}
    if "fused" in line:
        compiled = [r for r in rows(log, "torch_ops") if r["kind"] == "compiled"]
        assert [(r["site"]["func"], r["site"]["call"], r["inputs"]) for r in compiled] == [("fused", "torch.compile", ["torch.float32"])]


@needs_recorder
@needs_torch
@needs_gcc
def test_a_function_that_launches_the_kernel_it_is_given(engine):
    """The innermost engine line is then `kernel[grid]`, which names no kernel. The entry `launch ?` says which operator may pass there."""
    log = record(engine, GOOD + "    from sglang.srt import kernels; kernels.matmul_in_blocks(x)\n")
    assert [k["site"]["func"] for k in rows(log, "kernels") if k["name"] == "exact_gemm"] == ["matmul", "launch_that_fits"]
    assert verdict(engine)["ok"], verdict(engine)["findings"]
    for change in (dict(plan_op="attention"), dict(disposition="bypassed"), dict(arch=["amd"]), dict(tier=["family"])):
        registry = copy.deepcopy(REGISTRY)
        entry, = [s for s in registry["torch_sites"] if s["call"] == "launch ?"]
        entry.update(change)
        assert rules(verdict(engine, registry)) == ["unknown_launch_site"], change


@needs_recorder
@needs_torch
@needs_gcc
def test_a_kernel_that_no_entry_has_is_not_saved_by_the_launching_function(engine):
    record(engine, GOOD + "    from sglang.srt import kernels; kernels.launch_stray(x)\n")
    assert rules(verdict(engine)) == ["unknown_kernel"]


@needs_recorder
@needs_torch
@needs_gcc
def test_the_inside_of_an_operator_that_the_engine_registers(engine):
    """The dispatcher pauses the recorder's mode inside a custom operator. What runs there must be logged and judged all the same, and
    the hook must survive a look for the module (find_spec) by another package before the import."""
    log = record(engine, GOOD + """
    import importlib.util
    assert importlib.util.find_spec("sglang.srt.utils.common")
    from sglang.srt import custom
    assert torch.equal(custom.twice(x), x + x) and torch.equal(torch.ops.sglang.twice(x, True), x + x)
    """)
    inside = {(r["op"], r["site"]["func"], r["site"]["call"], r["count"]) for r in rows(log, "torch_ops") if r["site"]["file"] == "srt/custom.py"}
    assert inside == {("aten.add.Tensor", "_twice", "+", 2)}
    assert [k["name"] for k in rows(log, "kernels") if k["site"]["func"] == "_twice"] == ["exact_gemm", "stray_kernel"]
    assert sorted(rules(verdict(engine))) == ["unknown_kernel", "unknown_launch_site", "unknown_torch_site"]      # the last one: x + x in this script


@needs_recorder
@needs_torch
def test_recording_does_not_change_results(engine):
    script = """
        import samepath_spec.check.runtime, hashlib, torch, torch.nn.functional as F
        torch.manual_seed(1)
        h = hashlib.sha256()
        with torch.inference_mode():
            x, w = torch.randn(2, 5, 64), torch.randn(64, 64)
            for dtype in (torch.float32, torch.bfloat16):
                y = F.linear(x.to(dtype), w.to(dtype))
                y = F.scaled_dot_product_attention(y, y, y, is_causal=True)
                y = F.silu(F.layer_norm(y, (64,))) @ w.to(dtype) + F.rms_norm(y, (64,))
                h.update(torch.log_softmax(y.float(), -1).numpy().tobytes())
        print(h.hexdigest(), samepath_spec.check.runtime.recorder is not None)
        """
    env = environment(engine)
    on, off = (subprocess.run([sys.executable, "-c", textwrap.dedent(script)], env=e, check=True, capture_output=True, text=True).stdout.split()
               for e in (env, {k: v for k, v in env.items() if k != "SAMEPATH_RECORD"}))
    assert on == [off[0], "True"] and off[1] == "False"


@needs_recorder
@needs_torch
@needs_gcc
def test_registry_decides(engine):
    """the same log against changed registries: each lost or changed entry must turn the verdict"""
    record(engine, GOOD)

    def changed(edit):
        registry = copy.deepcopy(REGISTRY)
        edit(registry)
        return rules(verdict(engine, registry))
    assert changed(lambda r: r["kernels"].pop(0)) == ["unknown_kernel"]            # two launch sites, one of them in the load phase (a warning)
    assert changed(lambda r: r["kernels"][0].update(tier=["family"])) == ["wrong_tier"]
    assert changed(lambda r: r["kernels"][0]["attrs"].update(fp_fusion=True)) == ["attribute_differs"] * 2
    assert changed(lambda r: r["kernels"][0]["attrs"].update(fp_fusion=[True, False])) == []
    for name in ("fp_fusion", "is_debug"):         # what the registry does not say cannot be checked, and the report says so
        registry = copy.deepcopy(REGISTRY)
        registry["kernels"][0]["attrs"].pop(name, None)
        assert ("attribute_not_registered" in rules(verdict(engine, registry), "warn")) == (name == "fp_fusion")
    assert changed(lambda r: r["kernels"][1]["attrs"].pop("pdl")) == ["pdl_unknown"]
    assert changed(lambda r: r["kernels"][1]["attrs"].update(pdl=True)) == ["pdl_on"]
    assert changed(lambda r: r["kernels"][1].pop("entry")) == ["unknown_kernel"]
    assert changed(lambda r: r["torch_sites"].pop(0)) == ["unknown_torch_site"]
    assert changed(lambda r: r["torch_sites"][0].update(disposition="unknown")) == ["ran_against_registry"]
    assert changed(lambda r: r["torch_sites"][3].update(disposition="bypassed")) == ["ran_against_registry"]       # the cast in to_bf16
    # decisions per GPU type: the run was on sm90
    amd = [dict(disposition="plan_op", plan_op="log_softmax", arch=["amd"])]
    assert changed(lambda r: r["torch_sites"][0].update(arch=["sm90"], elsewhere=[dict(disposition="bypassed", arch=["amd"])])) == []
    assert changed(lambda r: r["torch_sites"][0].update(arch=["sm90"], disposition="bypassed", elsewhere=amd)) == ["ran_against_registry"]
    assert changed(lambda r: r["torch_sites"][0].update(arch=["sm80"], elsewhere=amd)) == ["wrong_arch"]


def hand_written(ops=(), collectives=(), kernels=(), model=None, env=None, engine_pdl=False, **op_fields):
    """a log with one correct launch, which is never the draft's, and the given rows"""
    site = lambda s: dict(zip(("file", "func", "call", "line"), (*s, 1)))
    row = lambda k: dict(dict(name="exact_gemm", file="srt/kernels.py", lang="triton", attrs=dict(pdl=False), phase="serve", torch_ops_logged=True,
                              site=site(("srt/kernels.py", "matmul", "exact_gemm")), model=model, qualname=k.get("name", "exact_gemm")), **k)
    return dict(format=runtime.FORMAT, arch="sm90", installed_after=[], graphs=dict(replays=0, replays_of_unrecorded_graphs=0),
                env=dict(SGLANG_DET_PRESET="xv") if env is None else env, files={}, engine_pdl=engine_pdl, unseen_packages=[],
                kernels=[row(k) for k in (dict(model=None if model == "draft" else model), *kernels)],
                torch_ops=[dict(dict(op="x", kind="compute", inputs=[], outputs=[], pdl=None, phase="serve", site=site(s), model=model), **op_fields) for s in ops],
                collectives=[dict(op="all_reduce", reduce_op="SUM", dtypes=["torch.float32"], phase="serve", site=site(s), model=model) for s in collectives])


def verdict_of(tmp_path, *logs, registry=REGISTRY, tier="xv", arch=None, gpus=None):
    """the checker's report on hand-written logs"""
    paths = [tmp_path / f"by_hand_{i}.json" for i in range(len(logs))]
    for path, log in zip(paths, logs):
        path.write_text(json.dumps(log))
    return runtime.check([str(path) for path in paths], registry, tier, arch, None, gpus)


def test_the_arithmetic_of_a_draft_is_counted_not_judged(tmp_path):
    """Only where the place shows that it is the draft. A function that serves both models could hide the target's arithmetic."""
    draft = [("srt/speculative/worker.py", "sample", "torch.softmax"), ("srt/backend.py", "DraftBackend.run", "torch.softmax")]
    shared, reduce = ("srt/layers.py", "native_mm", "torch.mm"), ("srt/speculative/worker.py", "shard", "torch.distributed.all_reduce")
    registry = copy.deepcopy(REGISTRY)
    registry["torch_sites"] += [dict(file=f, func=g, call=c, disposition="not_in_path", reason="draft", assume=["draft_only"]) for f, g, c in [*draft, shared, reduce]]
    marked = hand_written(ops=draft[:1], model="draft")["torch_ops"]
    def of(draft_runs=True, **rows):
        log = hand_written(**rows)
        return verdict_of(tmp_path, dict(log, torch_ops=log["torch_ops"] + marked * draft_runs), registry=registry)
    r = of(ops=draft, collectives=[reduce])
    assert rules(r) == [] and r["stats"]["draft"] == 3 and r["covered"] == 5
    assert rules(of(ops=[shared])) == ["draft_or_target"]
    # no row is marked as the draft's: nothing shows that a draft runs
    assert rules(of(False, ops=draft)) == ["draft_or_target"] * 2 and rules(of(False, collectives=[reduce])) == ["float_collective"]
    assert rules(of(ops=[shared], model="draft")) == [] and rules(of(ops=draft + [shared], model="target")) == ["draft_in_target"] * 3
    registry["torch_sites"][-4]["assume"] = ["draft_only", "seeded"]          # another assumption besides: not covered by this rule
    assert rules(of(ops=draft[:1])) == ["ran_against_registry"]


PLACE = lambda file, func, call="f": dict(file=file, func=func, call=call, line=1)
BESIDE = dict(copy.deepcopy(REGISTRY), runtime=[
    dict(file="srt/cache.py", func="move", kind="no_arithmetic", kernels=["copy_rows", "srt/rows.py:row_numbers"], operators=["pack.same_memory"], reason="r"),
    dict(file="srt/host.py", func="*", kind="no_arithmetic", host=["prctl", "vendor:set_option"], reason="r"),
    dict(file="srt/start.py", func="warm", kind="unused", operators=["aten.mm"], reason="r"),
    dict(file="srt/drafts.py", func="*", kind="draft", reason="r")], outside=[
    dict(file="srt/util.py", func="top", assume="draft_only", shared=True, reason="r"), dict(file="srt/pick.py", assume="draft_only", kernels=["pick"], reason="r"),
    dict(file="srt/util.py", func="other", assume="no_quant", reason="r")])


def beside(tmp_path, registry=BESIDE, draft_runs=False, **k):
    """the verdict on rows at places that the registry excuses. draft_runs: the log also holds a row of the draft model"""
    log = hand_written(**k)
    if draft_runs:
        log["torch_ops"] += hand_written(ops=[("srt/drafts.py", "Draft3.forward", "*")], model="draft")["torch_ops"]
    return verdict_of(tmp_path, log, registry=registry)


def launch(file, func, name="copy_rows", home=None, **k):
    return dict(dict(name=name, qualname=name, file=home or file, site=PLACE(file, func)), **k)


def test_places_beside_the_target_model(tmp_path):
    """`runtime` of the registry: what a run passes without touching the target's numbers. The first GPU logs showed that such places exist."""
    of = functools.partial(beside, tmp_path)
    copies, numbers = launch("srt/cache.py", "move"), launch("srt/cache.py", "move.<locals>.f", "row_numbers", "srt/rows.py")
    assert rules(of(REGISTRY, kernels=[copies])) == ["unknown_kernel"]
    r = of(kernels=[copies, numbers])
    assert rules(r) == [] and r["covered"] == 3 and (r["stats"]["kernels"], r["stats"]["beside"]) == (1, 2)
    # another kernel, the right name from another file, another function
    for bad in (dict(name="scale_rows", qualname="scale_rows"), dict(file="srt/other.py"), dict(site=PLACE("srt/cache.py", "load")), dict(qualname="row_numbers"), dict(qualname="make.<locals>.copy_rows")):
        assert rules(of(kernels=[dict(copies, **bad)])) == ["unknown_kernel"], bad
    # the rules for launches hold here too
    assert rules(of(kernels=[dict(copies, attrs=dict(pdl=True))])) == rules(of(kernels=[dict(copies, attrs=dict(pdl=1))])) == ["pdl_on"]
    assert rules(of(kernels=[dict(copies, attrs=dict(pdl=None))])) == ["pdl_unknown"] and rules(of(kernels=[dict(copies, torch_ops_logged=False)])) == ["unwatched_thread"]
    # functions of the host start nothing on the GPU, but only the named ones
    host = [launch("srt/host.py", "start", "prctl", lang="ctypes", attrs=dict(pdl=None)), launch("srt/host.py", "start", "set_option", "vendor", lang="jit", attrs=dict(pdl=None))]
    assert rules(of(kernels=host)) == [] and rules(of(kernels=[dict(host[0], name="launch_it")])) == rules(of(kernels=[dict(host[1], lang="triton")])) == ["unknown_kernel"]


def test_no_reason_excuses_arithmetic(tmp_path):
    """whatever the entry says, an operation with a floating-point number is an error unless the entry names the operator"""
    move, warm = [("srt/cache.py", "move", "*")], [("srt/start.py", "warm", "@")]
    of = lambda ops, op, inputs, outputs, **k: rules(beside(tmp_path, ops=ops, op=op, inputs=inputs, outputs=outputs, **k))
    f, i = ["torch.bfloat16"], ["torch.int64"]
    assert of(move, "aten.add.Tensor", i, i) == of(move, "pack.same_memory.default", f, f, kind="custom") == of(warm, "aten.mm.default", f, f) == []
    for op, outputs, kind in (("aten.mul.Tensor", f, "compute"), ("pack.norm.default", f, "custom"), ("aten._foreach_mul_.Scalar", [], "compute"),
                              ("torch.compile", f, "compiled"), ("aten.argmax.default", i, "choice"), ("aten.view_as_complex.default", ["torch.complex64"], "compute")):
        assert of(move, op, f, outputs, kind=kind, pdl=False) == ["unknown_torch_site"], op
    assert of(move, "pack.g.default", [], [], kind="custom", pdl=False) == ["unknown_torch_site"]         # the log does not say what it takes
    assert of(warm, "aten.mm.default", f, f, model="target") == of(warm, "aten.bmm.default", f, f) == ["unknown_torch_site"]


def test_places_of_the_draft_model(tmp_path):
    """a row without a model may be the draft's only where a draft runs"""
    of = functools.partial(beside, tmp_path)
    draft, top, pick = ("srt/drafts.py", "Draft3.forward.<locals>.g", "*"), ("srt/util.py", "top", "torch.max"), launch("srt/pick.py", "choose", "pick")
    float_op = dict(op="aten.mm.default", inputs=["torch.float32"], outputs=["torch.float32"])
    any_kernel = launch("srt/drafts.py", "g", "any")         # a file that holds nothing but the draft model
    for rows in (dict(ops=[draft], **float_op), dict(ops=[top], **float_op), dict(kernels=[pick]), dict(kernels=[any_kernel])):
        name = ["unknown_kernel" if "kernels" in rows else "unknown_torch_site"]
        assert rules(of(**rows)) == name and rules(of(draft_runs=True, **rows)) == [] and rules(of(draft_runs=True, model="target", **rows)) == name
    r = of(draft_runs=True, ops=[draft], kernels=[pick])
    assert r["stats"]["draft"] == 3 and r["covered"] == 4
    assert rules(of(draft_runs=True, ops=[top]), "warn").count("shared_helper") == 1 and "shared_helper" not in rules(of(ops=[top], model="draft"), "warn")
    # elsewhere the entry names the kernels; one that names none allows none
    assert rules(of(draft_runs=True, kernels=[dict(pick, name="sort", qualname="sort")])) == rules(of(draft_runs=True, kernels=[launch("srt/util.py", "top")])) == ["unknown_kernel"]
    assert rules(of(draft_runs=True, ops=[("srt/util.py", "other", "torch.max")])) == ["unknown_torch_site"]        # assumed not to run
    assert rules(of(draft_runs=True, kernels=[dict(pick, attrs=dict(pdl=None))])) == ["pdl_unknown"]                 # the draft shares the target's stream


def test_excused_rows_do_not_show_that_the_hooks_worked(tmp_path):
    """a GPU process is one whose log holds kernels of the target model; copies and setters appear also when the other hooks saw nothing"""
    good, blind = hand_written(), hand_written(kernels=[launch("srt/cache.py", "move")])
    blind["kernels"].pop(0)
    assert rules(verdict_of(tmp_path, blind, registry=BESIDE, gpus=1)) == ["nothing_recorded", "other_gpu_count"]
    draft_only = hand_written()                 # a kernel of both models that only the draft launched
    draft_only["kernels"][0]["model"] = "draft"
    r = verdict_of(tmp_path, draft_only, gpus=1)
    assert rules(r) == ["nothing_recorded", "other_gpu_count"] and "linear" in [f["plan_op"] for f in r["findings"] if f["rule"] == "never_launched"]
    assert rules(verdict_of(tmp_path, good, blind, registry=BESIDE, gpus=2)) == ["other_gpu_count"] and rules(verdict_of(tmp_path, good, blind, registry=BESIDE, gpus=1)) == []


def test_an_integer_rounded_inside_a_registered_expression(tmp_path):
    """(p * 2^40).to(int64): the source scan lists the product, the log the product and the cast"""
    registry = copy.deepcopy(REGISTRY)
    registry["torch_sites"] += [dict(file="srt/mask.py", func="mask", call=call, n=0, line=line, disposition="plan_op", plan_op="mask") for call, line in (("arith", 1), ("torch.mm", 3))]
    cast = lambda line, to: verdict_of(tmp_path, hand_written(ops=[("srt/mask.py", "mask", "(p * 2.0).to")], kind="cast", op="aten._to_copy.default", inputs=["torch.float32"],
                                                              outputs=[to], site=dict(file="srt/mask.py", func="mask", call="(p * 2.0).to", line=line)), registry=registry)
    seen = lambda r: [f["rule"] for f in r["findings"] if f["rule"] == "unregistered_rounding"]
    assert seen(cast(1, "torch.int64")) == []
    assert all(len(seen(cast(*bad))) == 1 for bad in ((2, "torch.int64"), (3, "torch.int64"), (1, "torch.bfloat16"), (1, "torch.int32"), (1, "torch.bool")))


def test_names_of_calls():
    """A local name that holds a function is registered as `call ?name`. The log skips the frames of torch, so what the function computes may
    stand at this line. The entry says nothing about that: it explains only a row without floating-point numbers."""
    row = lambda inputs, outputs: dict(op="pack.f", inputs=inputs, outputs=outputs)
    same = lambda seen, *values: runtime._same_call("call ?kernel", seen, row(*values))
    assert same("kernel", ["torch.int32"], []) and not same("colonel", ["torch.int32"], []) and runtime._same_call("torch.mm|torch.bmm", "x.bmm")
    assert not any(same("kernel", *v) for v in ((["torch.float32"], []), ([], ["torch.bfloat16"]), (["torch.int32"], ["torch.float16"]), ([], [])))
    assert not runtime._same_call("call ?kernel", "launch C:GemmKernel.kernel")          # a launch is not a call into Python
    assert not runtime._same_call("torch.nn.functional.linear", "launch C:linear") and runtime._same_call("launch C:set_pdl", "launch C:set_pdl")


def test_a_compiled_kernel_named_like_a_call(tmp_path):
    """A setter is registered as a call site. That way in must not open for a kernel whose name is the last part of another call there."""
    registry = copy.deepcopy(REGISTRY)
    registry["torch_sites"] += [dict(file="srt/linear.py", func="apply", call=c, disposition="plan_op", plan_op="matmul") for c in ("torch.nn.functional.linear", "launch C:set_mode")]
    of = lambda name, lang: rules(verdict_of(tmp_path, hand_written(kernels=[launch("srt/linear.py", "apply", name, "srt/other.py", lang=lang, attrs=dict(pdl=None))]), registry=registry))
    assert of("set_mode", "ctypes") == [] and of("linear", "jit") == of("Evil.linear", "cute") == ["unknown_kernel"]


def test_a_collective_where_a_local_function_is_called(tmp_path):
    """a row of a collective has dtypes, not inputs and outputs"""
    registry = copy.deepcopy(REGISTRY)
    registry["torch_sites"] += [dict(file="srt/linear.py", func="forward", call=c, disposition=d, plan_op=p) for c, d, p in (("call ?act", "exact", None), (".all_reduce", "plan_op", "all_reduce_tree"))]
    of = lambda call, dtype="torch.bfloat16": rules(verdict_of(tmp_path, (lambda log: dict(log, collectives=[dict(r, dtypes=[dtype]) for r in log["collectives"]]))(
        hand_written(collectives=[("srt/linear.py", "forward", call)])), registry=registry))
    assert of("dist.all_reduce") == [] and of("dist.reduce") == of("act") == of("dist.reduce", "torch.complex64") == ["float_collective"] and of("dist.reduce", "torch.int64") == []


def test_logs_of_one_run_only(tmp_path):
    """run.mtp.12.json belongs to the run `run.mtp`, not to `run`"""
    for name in ("run.7.json", "run.mtp.12.json", "run.8.json.partial", "run.mtp.13.json.partial"):
        (tmp_path / name).write_text("{}")
    names = lambda base: [[os.path.basename(p) for p in some] for some in runtime._find(str(tmp_path / base))]
    assert names("run.json") == [["run.7.json"], ["run.8.json.partial"]] and names("run.mtp.json") == [["run.mtp.12.json"], ["run.mtp.13.json.partial"]]


def test_kernels_of_the_draft_are_refused_in_the_target_model(tmp_path):
    """The stock attention kernels are registered for the draft. Used by the target model they must not pass as attention."""
    stock = [dict(name="stock_attention", site=dict(file="srt/kernels.py", func="attend", call="stock_attention", line=1), attrs=dict(pdl=False))]
    of = lambda model, registry=REGISTRY: verdict_of(tmp_path, hand_written(kernels=stock, model=model), registry=registry)
    r = of("draft")
    assert rules(r) == [] and r["stats"]["draft"] == 1 and "attention" in [f["plan_op"] for f in r["findings"] if f["rule"] == "never_launched"]
    assert rules(of("target")) == ["draft_in_target"] and rules(of(None)) == ["draft_or_target"]
    both = copy.deepcopy(REGISTRY)                 # the same kernel at the same place is registered for the target model too: fine for both
    both["kernels"].append({k: v for k, v in both["kernels"][-1].items() if k != "role"})
    r = of("target", both)
    assert rules(r) == [] and "attention" not in [f["plan_op"] for f in r["findings"] if f["rule"] == "never_launched"]
    with open(runtime.REGISTRY) as f:
        real = json.load(f)
    for k in [k for k in real["kernels"] if k.get("role") == "draft"]:
        for s in k["launch_sites"]:
            row = dict(name=k["name"], qualname=k["name"], file=runtime._in_package(k["file"]), lang=k["lang"], model="target", attrs=dict(pdl=False),
                       site=dict(file=runtime._in_package(s["file"]), func=s["func"], call=k["name"], line=1))
            assert runtime._Registry(real, k["tier"][0]).kernel(row)[1][0] == "draft_in_target", k["name"]


@needs_recorder
@needs_torch
def test_the_log_says_which_model_ran(engine):
    log = record(engine, """
        import torch
        from sglang.srt.model_executor.model_runner import ModelRunner
        x = torch.randn(2, 4)
        target, draft = ModelRunner(), ModelRunner(is_draft_worker=True)
        target.load_model(); draft.load_model()
        target.forward(x); draft.model.forward(x); target.model.forward(x)         # .forward skips the hook of the outermost module only
        try: draft.model(None)
        except AttributeError: pass                                                # a failing module must not leave its name behind
        target.forward(x)
        """)
    assert {(k["name"], k["model"], k["count"]) for k in rows(log, "kernels")} == {
        ("exact_gemm", None, 2), ("stock_attention", "draft", 2), ("stock_attention", "target", 1)}
    assert {(o["model"], o["site"]["func"]) for o in rows(log, "torch_ops")} == {("draft", "attend"), ("target", "attend"), (None, "norm")}
    assert rules(verdict(engine)) == ["draft_in_target"] * 2


def test_a_switch_that_turns_pdl_on(tmp_path):
    """Fault 12. The launch is inside compiled code, so its row has pdl None; the registry's `false` holds only while the switch is off."""
    registry = copy.deepcopy(REGISTRY)
    registry["pdl_gates"] = {"srt/native.py": dict(env=["SGLANG_DET_PRE_EARLY"]), "kernels/jit_a.py": dict(guards=["jit_a.module"])}
    jit = dict(registry["kernels"][1], name="run_a", file="kernels/jit_a.py", launch_sites=[dict(file="kernels/jit_a.py", func="a")])
    registry["kernels"].append(jit)
    launch = lambda file, func, name, lang: dict(name=name, file=file, lang=lang, attrs=dict(pdl=None), site=dict(file=file, func=func, call=name, line=1))
    native, module = launch("srt/native.py", "attention", "fake_attention", "extension"), launch("kernels/jit_a.py", "a", "run_a", "jit")
    of = lambda row, **k: rules(verdict_of(tmp_path, hand_written(kernels=[row], **k), registry=registry))
    env = lambda **k: dict(SGLANG_DET_PRESET="xv", **k)
    assert of(native) == [] and of(native, env=env(SGLANG_DET_PRE_EARLY="0")) == []
    assert of(native, env=env(SGLANG_DET_PRE_EARLY="1")) == ["pdl_gate", "pdl_on"] == of(native, env=env(SGLANG_DET_PRE_EARLY=runtime.NOT_SHOWN))
    # the engine's JIT modules: is_arch_support_pdl() decides
    assert [of(module, engine_pdl=answer) for answer in (False, True, None)] == [[], ["pdl_on"], ["pdl_unknown"]]


def test_vendor_norms_and_their_pdl(tmp_path):
    """FlashInfer and sgl_kernel norms switch PDL on by themselves on sm90, so a log that does not say `off` is an error."""
    registry = dict(REGISTRY, pdl_default_on={"sgl_kernel.gemma_rmsnorm": {}})
    norm = dict(file="srt/layernorm.py", func="Norm.forward")
    registry["kernels"] = REGISTRY["kernels"] + [dict(REGISTRY["kernels"][0], name="flashinfer.norm.gemma_rmsnorm", entry=["RMSNormKernel.kernel"], file="flashinfer",
                                                      lang="flashinfer", plan_op="rmsnorm", launch_sites=[norm], attrs=dict(pdl=False))]
    registry["torch_sites"] = REGISTRY["torch_sites"] + [
        dict(norm, call=c, n=n, disposition=d, plan_op=o, reason="") for c, n, d, o in [
            ("sgl_kernel.gemma_rmsnorm", 0, "plan_op", "rmsnorm"), ("sgl_kernel.gemma_rmsnorm", 1, "bypassed", None),
            ("a.gelu|sgl_kernel.gelu", 0, "plan_op", "gelu_mul")]]
    of = lambda **k: rules(verdict_of(tmp_path, hand_written(**k), registry=registry))
    for lang, name in (("flashinfer", "flashinfer.norm.gemma_rmsnorm"), ("cute", "RMSNormKernel.kernel")):
        row = lambda pdl: dict(name=name, file="flashinfer", lang=lang, attrs=dict(pdl=pdl), site=dict(norm, call="plain_fn", line=1))
        assert [of(kernels=[row(pdl)]) for pdl in (False, True, None)] == [[], ["pdl_on"], ["pdl_unknown"]]
    # the operator of sgl_kernel, called through a variable (`plain_fn`): only the operator's name leads to the entry
    op = lambda name, call, pdl: of(ops=[(norm["file"], norm["func"], call)], op=f"sgl_kernel.{name}.default", kind="custom", pdl=pdl)
    assert [op("gemma_rmsnorm", "plain_fn", pdl) for pdl in (False, True, None)] == [[], ["pdl_on"], ["pdl_unknown"]]
    assert op("gelu", "gelu", None) == op("gelu", "fn", None) == [] and op("silu", "fn", None) == ["unknown_torch_site"]


def test_every_process_must_have_a_log_with_kernels(tmp_path):
    good, empty = hand_written(), dict(hand_written(), kernels=[], arch=None)
    r = verdict_of(tmp_path, good, empty)
    named, = [f for f in r["findings"] if f["rule"] == "log_without_kernels"]
    assert r["ok"] and named["where"] == "by_hand_1.json" and r["stats"]["gpu_processes"] == 1 and "gpus_not_stated" in rules(r, "warn")
    assert rules(verdict_of(tmp_path, good, empty, gpus=2)) == ["other_gpu_count"] and rules(verdict_of(tmp_path, good, empty, gpus=1)) == []
    assert rules(verdict_of(tmp_path, good, good, gpus=2)) == [] and rules(verdict_of(tmp_path, empty)) == ["nothing_recorded"]


def test_preset_and_packages_of_the_run(tmp_path):
    of = lambda **k: verdict_of(tmp_path, hand_written(**k))
    assert rules(of(env=dict(SGLANG_DET_PRESET="family"))) == ["other_preset"] == rules(of(env=dict(SGLANG_DET_PRESET="invalid")))
    assert "no_preset" in rules(of(env={}), "warn")
    assert "unseen_packages" in rules(verdict_of(tmp_path, dict(hand_written(), unseen_packages=["deep_gemm"])), "warn")


@pytest.mark.parametrize("text", ["[]", "3", "null", '"x"', "{", "{}", '{"format": "%s"}' % runtime.FORMAT, json.dumps(dict(hand_written(), kernels=[[]])),
                                  json.dumps(dict(hand_written(), torch_ops=[{}])), json.dumps(dict(hand_written(), env=[]))])
def test_a_damaged_log_is_an_error(tmp_path, text):
    path = tmp_path / "log.json"
    path.write_text(text)
    r = runtime.check([str(path)], REGISTRY, "xv")
    assert "bad_log" in rules(r) and not r["ok"]


def test_setters_of_launch_options_are_known():
    """C functions of the real registry that stand among the call sites: their log rows come from ctypes, without a kernel entry"""
    with open(runtime.REGISTRY) as f:
        registry = json.load(f)
    sites = [s for s in registry["torch_sites"] if s["call"].startswith("launch C:") and s["disposition"] in ("plan_op", "exact")]
    assert {s["call"] for s in sites} == {"launch C:register_communicator", "launch C:xv_kkt_set_lean"}
    for s in sites:
        arch = {"amd": "gfx942", "other": "sm100"}.get(*s.get("arch", ["sm90"])[:1] * 2)
        row = dict(name=s["call"][9:], qualname=s["call"][9:], file=s["file"], lang="ctypes", model=None, attrs=dict(pdl=None),
                   site=dict(file=s["file"], func=s["func"], call="fn", line=1))
        entry, problem = runtime._Registry(registry, s["tier"][0], arch).kernel(row)
        assert problem is None and entry.get("plan_op") == s.get("plan_op"), (s["call"], problem)


@needs_recorder
@needs_torch
@needs_gcc
def test_equal_calls_need_the_source_tree(engine):
    """two .sum calls in one function, one of them bypassed: only the line number tells which one ran"""
    pytest.importorskip("samepath_spec.check.source")
    path = engine / "python/sglang/srt/layers.py"
    path.write_text(path.read_text() + textwrap.dedent("""
        def both(x, slow):
            if slow:
                return x.sum()
            return x.sum(dim=0)
        """))
    registry = copy.deepcopy(REGISTRY)
    registry["torch_sites"] += [dict(file="srt/layers.py", func="both", call=".sum", n=0, disposition="bypassed", plan_op=None, reason="slow"),
                                dict(file="srt/layers.py", func="both", call=".sum", n=1, disposition="plan_op", plan_op="moe_combine", reason="")]
    record(engine, GOOD + "    layers.both(x, False)\n")
    assert rules(verdict(engine, registry, compare_source=False)) == ["ambiguous_site"]
    assert rules(verdict(engine, registry)) == []
    for old in engine.glob("run.*.json"):
        old.unlink()
    record(engine, GOOD + "    layers.both(x, True)\n")
    assert rules(verdict(engine, registry)) == ["ran_against_registry"]


@needs_recorder
@needs_torch
@needs_gcc
def test_log_of_another_engine_version_is_refused(engine):
    record(engine, GOOD, SGLANG_DET_EXAMPLE_PDL="1", SGLANG_DET_EXAMPLE_EARLY="0")
    path = engine / "python/sglang/srt/kernels.py"
    path.write_text(path.read_text() + "\n# edited\n")
    assert rules(verdict(engine)) == ["other_engine_version", "pdl_gate"]


@needs_recorder
@needs_torch
@needs_gcc
def test_a_killed_engine_leaves_no_finished_log(engine):
    script = "import samepath_spec.check.runtime\n" + textwrap.dedent(GOOD) + textwrap.dedent("""
        import sys
        for line in sys.stdin:
            m.forward(x); print("launched", flush=True)
        """)
    p = subprocess.Popen([sys.executable, "-c", script], env=environment(engine), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    log = engine / f"run.{p.pid}.json"
    try:
        deadline = time.time() + 60
        while not log.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert log.exists()                      # quiet for one interval: the log is complete, although the process still runs
        assert verdict(engine)["ok"]
        p.stdin.write("go\n")
        p.stdin.flush()
        assert p.stdout.readline() == "launched\n"
        assert not log.exists()                  # one more launch: not complete any more
        p.send_signal(signal.SIGKILL)
        p.wait()
    finally:
        p.kill()
        p.wait()
    assert not log.exists() and os.path.exists(f"{log}.partial")
    assert "unfinished_log" in rules(verdict(engine))


def test_kernels_of_the_same_name_are_told_apart():
    entry = lambda name, file, lang, site: dict(name=name, file=file, lang=lang, tier=["xv"], arch=["nvidia"], plan_op=name, attrs={},
                                                launch_sites=[dict(file="srt/a.py", func=site)])
    book = runtime._Registry(dict(torch_sites=[], kernels=[
        entry("make_a.k", "srt/a.py", "triton", "f"), entry("make_b.k", "srt/a.py", "triton", "g"),
        entry("flashinfer.norm.run", "flashinfer", "flashinfer", "f"), entry("flashinfer.gelu.run", "flashinfer", "flashinfer", "g")]), "xv", "sm90")

    def found(name, qualname, file, lang, func):
        hit, problem = book.kernel(dict(name=name, qualname=qualname, file=file, lang=lang, site=dict(file="srt/a.py", func=func)))
        return hit["name"] if hit else problem[0]
    assert found("k", "make_b.<locals>.k", "srt/a.py", "triton", "g") == "make_b.k"
    assert found("k", "make_b.<locals>.k", "srt/a.py", "triton", "f") == "unknown_launch_site"
    assert found(*["flashinfer.gelu.run"] * 2, "flashinfer", "flashinfer", "g") == "flashinfer.gelu.run"
    assert found(*["flashinfer.silu.run"] * 2, "flashinfer", "flashinfer", "g") == "unknown_kernel"


def test_no_log_or_an_empty_one_is_an_error(tmp_path):
    assert rules(runtime.check([str(tmp_path / "run.json")], REGISTRY, "xv")) == ["no_log", "nothing_recorded"]
    (tmp_path / "run.1.json").write_text("{}")
    assert rules(runtime.check([str(tmp_path / "run.json")], REGISTRY, "xv")) == ["bad_log", "nothing_recorded"]


@needs_recorder
@needs_torch
@needs_gcc
def test_spawned_workers_are_recorded_through_the_server_wrapper(engine):
    """tools/record_server.py: SGLang starts its scheduler with multiprocessing spawn and kills it with SIGKILL"""
    package = engine / "python/sglang"
    (package / "launch_server.py").write_text(textwrap.dedent("""
        import multiprocessing as mp, os, time
        def run_server(word):
            os.environ["PYTHONPATH"] = ""        # as a launcher script may do
            from sglang.srt import worker
            p = mp.get_context("spawn").Process(target=worker.run, args=(word,)); p.start()
            log = f"{os.path.splitext(os.environ['SAMEPATH_RECORD'])[0]}.{p.pid}.json"
            while p.is_alive() and not os.path.exists(log): time.sleep(0.05)
            p.kill(); p.join()
        """))
    (package / "srt/server_args.py").write_text("def prepare_server_args(argv):\n    return argv[0]\n")
    with open(package / "srt/utils/__init__.py", "a") as f:
        f.write("\ndef kill_process_tree(pid, include_parent):\n    pass\n")
    (package / "srt/worker.py").write_text(textwrap.dedent("""
        import time
        def run(word):
            assert word == "hello"
        """) + textwrap.indent(textwrap.dedent(GOOD), "    ") + "    time.sleep(100)\n")
    done = subprocess.run([sys.executable, os.path.join(ROOT, "tools/record_server.py"), "hello"], env=environment(engine), capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    report = verdict(engine)
    assert report["ok"] and report["stats"]["logs"] == 1 and report["stats"]["kernels"] == 2, report["findings"]


@needs_recorder
@needs_torch
def test_a_forked_child_writes_its_own_log(engine):
    script = """
        import os, sys, torch, samepath_spec.check.runtime as r
        torch.ones(2) + torch.ones(2)
        child = os.fork()
        if not child:
            torch.exp(torch.ones(2))
            sys.exit(0)
        os.waitpid(child, 0)
        """
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], env=environment(engine), check=True, timeout=60)
    ops = sorted([r["op"] for r in json.loads(p.read_text())["torch_ops"]] for p in engine.glob("run.*.json"))
    assert ops == [["aten.add.Tensor"], ["aten.exp.default"]]


# -- the hooks that need packages or hardware this machine does not offer to a CPU test: stand-ins with the same interface ---------

def hooked(tmp_path):
    recorder = runtime.Recorder(str(tmp_path / "unit.json"), interval=1000)
    recorder.phase = "serve"
    recorder.watched.add(threading.get_ident())             # as install() does; torch may or may not have been imported by an earlier test
    return recorder


def test_an_old_python_is_refused(tmp_path, monkeypatch):
    """Python 3.10 does not keep the column of a call. A log without it could not be matched with the registry."""
    recorder, before = hooked(tmp_path), list(sys.meta_path)
    monkeypatch.setattr(sys, "version_info", (3, 10, 12))
    with pytest.raises(RuntimeError, match="3.11"):
        recorder.install()
    assert sys.meta_path == before


@needs_recorder
def test_extension_modules_and_their_pdl_argument(tmp_path):
    calls = []
    built = types.SimpleNamespace(xa_split=lambda *a: calls.append(a), xa_rows=lambda *a: "out", version=3)
    module = types.SimpleNamespace(load_inline=lambda name, cpp_sources=None, cuda_sources=None, functions=None: built,
                                   load=lambda name, sources: built)
    recorder = hooked(tmp_path)
    recorder._hook_extensions(module)
    ext = module.load_inline("m", cpp_sources="void xa_split(torch::Tensor q, int64_t win);\nvoid xa_rows(torch::Tensor k, int64_t pdl);",
                             functions=["xa_split", "xa_rows"])
    for _ in range(2):
        ext.xa_split(1, 2)
    assert (ext.xa_rows(1, 0), ext.xa_rows(1, 1), ext.version, calls) == ("out", "out", 3, [(1, 2)] * 2)
    log = recorder.document()
    assert [(k["name"], k["attrs"]["pdl"], k["count"]) for k in log["kernels"]] == [("xa_split", None, 2), ("xa_rows", False, 1), ("xa_rows", True, 1)]
    assert all(k["file"] == "other/test_runtime.py" and k["site"]["func"].startswith("test_extension") for k in log["kernels"])


def stand_in_package(name, source):
    """a module of the vendor package `name`: its frames are skipped when the recorder looks for the engine line"""
    module = types.ModuleType(name)
    exec(compile(textwrap.dedent(source), name, "exec"), module.__dict__)
    return module


@needs_recorder
def test_cute_and_flashinfer(tmp_path, monkeypatch):
    """The names must be the ones in the registry: <class>.kernel for CuTe, flashinfer.<module>.<function> for the CUDA build"""
    class NormKernel:
        def __call__(self, x, enable_pdl, stream): pass

    def plain_kernel(x): pass

    class Compiler:
        compile_to = "kept"

        def __call__(self, kernel, *args, options=None):
            return lambda *a: ("ran", a)
    cute = types.SimpleNamespace(compile=Compiler())
    recorder = hooked(tmp_path)
    recorder._hook_cute(cute)
    assert cute.compile.compile_to == "kept"
    assert cute.compile(NormKernel(), "x", True, "s", options="o")(5) == ("ran", (5,))
    cute.compile(plain_kernel, "x")(1)
    vendor = stand_in_package("flashinfer.norm", """
        class RMSNormKernel:
            def __call__(self, x, enable_pdl): pass
        class JitSpec:
            name = "norm"
            def build_and_load(self): return types.SimpleNamespace(rmsnorm=lambda x: x)
        import types
        def rmsnorm(x, enable_pdl=None):
            enable_pdl = True if enable_pdl is None else enable_pdl        # as in flashinfer: on by default on sm90
            return JitSpec().build_and_load().rmsnorm(x)
        """)
    monkeypatch.setitem(sys.modules, "flashinfer.norm", vendor)
    cute.compile(vendor.RMSNormKernel(), "x", False)(1)
    recorder._hook_flashinfer(vendor)
    assert (vendor.rmsnorm(4), vendor.rmsnorm(4, False), vendor.JitSpec().build_and_load().rmsnorm(4)) == (4, 4, 4)
    log = recorder.document()["kernels"]
    assert [(k["lang"], k["name"], k["file"], k["attrs"]["pdl"]) for k in log] == [
        ("cute", "NormKernel.kernel", "other/test_runtime.py", True), ("cute", "plain_kernel", "other/test_runtime.py", None),
        ("cute", "RMSNormKernel.kernel", "flashinfer", False),
        *(("flashinfer", "flashinfer.norm.rmsnorm", "flashinfer", pdl) for pdl in (True, False, None))]
    assert all(k["site"]["func"] == "test_cute_and_flashinfer" for k in log)


@needs_recorder
def test_stored_cute_kernels_are_launches_without_a_name(tmp_path):
    """The engine stores compiled CuTe kernels and loads them in the next process without the compiler. Such a launch must show up,
    and it cannot match an entry. A method of a compiled kernel, here the one that stores it, is not a launch."""
    compiled = type("Compiled", (), dict(__call__=lambda self, x: x, export_to_c=lambda self, path: path))()

    class StoredModule:
        def __getitem__(self, name):
            raise KeyError(name)

        def entry(self, x):
            return x + 1
    cute = types.SimpleNamespace(compile=lambda kernel, *a, **k: compiled, runtime=types.SimpleNamespace(load_module=lambda path, enable_tvm_ffi: StoredModule()))
    recorder = hooked(tmp_path)
    recorder._hook_cute(cute)
    assert cute.compile(lambda x: x).export_to_c("k.o") == "k.o" and recorder.document()["kernels"] == []
    module = cute.runtime.load_module("k.o", enable_tvm_ffi=True)
    with pytest.raises(KeyError):                       # the engine tries module[name] first and then the attribute
        module["entry"]
    assert module.entry(1) == 2
    row, = recorder.document()["kernels"]
    assert (row["lang"], row["name"], row["attrs"]["pdl"]) == ("cute", "from a cache file: entry", None)
    assert rules(verdict_of(tmp_path, dict(hand_written(), kernels=[row]))) == ["unknown_kernel"]


@needs_recorder
def test_jit_modules_of_the_engine(tmp_path, monkeypatch):
    """The engine compiles C++ files on first use and loads them with tvm_ffi. The row must name the engine file that asked for the module."""
    built = types.SimpleNamespace(run_rope=lambda x: x + 1)
    tvm = types.SimpleNamespace(load_module=lambda path: built)
    recorder = hooked(tmp_path)
    recorder._hook_tvm(tvm)
    loader = stand_in_package("sglang.kernels.jit.utils.compile.loader", "def load_jit(tvm, name): return tvm.load_module(name)")
    vendor = stand_in_package("flashinfer.jit.core", "def load(tvm, name): return tvm.load_module(name)")
    assert vendor.load(tvm, "a.so") is built                   # FlashInfer's modules: logged by their own hook
    deep = stand_in_package("deep_gemm", "def start(tvm): return tvm.load_module('c.so').run_rope(5)")
    monkeypatch.setitem(sys.modules, "deep_gemm", deep)
    assert recorder.document()["unseen_packages"] == ["deep_gemm"]
    assert deep.start(tvm) == 6                                 # a package with one module: named by the package, and now it is seen
    assert recorder.document()["unseen_packages"] == [] and recorder.document()["kernels"][0]["file"] == "deep_gemm"
    module = loader.load_jit(tvm, "b.so")
    assert [module.run_rope(i) for i in (1, 2)] == [2, 3]
    _, row = recorder.document()["kernels"]
    assert (row["lang"], row["name"], row["file"], row["count"], row["attrs"]["pdl"]) == ("jit", "run_rope", "other/test_runtime.py", 2, None)
    assert row["site"]["func"] == "test_jit_modules_of_the_engine"


@needs_recorder
@needs_torch
def test_pdl_argument_of_a_custom_operator(engine):
    """torch.ops.sgl_kernel.*norm*(..., enable_pdl): the vendor's Python function sets it, the engine's source does not show it"""
    (engine / "python/sgl_kernel.py").write_text(textwrap.dedent("""
        import torch
        library = torch.library.Library("sgl_kernel", "DEF")
        library.define("rmsnorm(Tensor x, float eps, bool enable_pdl) -> Tensor")
        library.impl("rmsnorm", lambda x, eps, enable_pdl: x * 1, "CompositeExplicitAutograd")
        def rmsnorm(x, enable_pdl=True): return torch.ops.sgl_kernel.rmsnorm(x, 1e-6, enable_pdl)
        """))
    log = record(engine, GOOD + "    import sgl_kernel; norm = sgl_kernel.rmsnorm\n    norm(x); norm(x, False); norm(x)\n")
    got = [(r["op"], r["pdl"], r["count"], r["site"]["call"]) for r in rows(log, "torch_ops") if r["kind"] == "custom"]
    assert got == [("sgl_kernel.rmsnorm.default", True, 1, None), ("sgl_kernel.rmsnorm.default", False, 1, None), ("sgl_kernel.rmsnorm.default", True, 1, None)]
    assert "pdl_on" in rules(verdict(engine))


@needs_recorder
@needs_torch
def test_launches_during_a_graph_capture_are_marked(engine):
    log = record(engine, """
        import torch
        class Graph:                                   # torch.cuda.CUDAGraph needs a GPU; the engine calls these three methods
            def capture_begin(self, pool=None): pass
            def capture_end(self): pass
            def replay(self): pass
        torch.cuda.CUDAGraph = Graph
        samepath_spec.check.runtime.recorder._hook_graphs(torch)
        from sglang.srt.model_executor.model_runner import ModelRunner
        m = ModelRunner(); m.load_model(); x = torch.ones(2, 4)
        m.forward(x)
        g = Graph(); g.capture_begin(); m.forward(x); g.capture_end()
        for _ in range(9): g.replay()
        torch.cuda.CUDAGraph.replay.__closure__        # still our wrapper
        """)
    assert [(k["captured"], k["count"]) for k in rows(log, "kernels")] == [(False, 1), (True, 1)]
    assert log["graphs"] == dict(replays=9, replays_of_unrecorded_graphs=0)


@needs_recorder
@needs_torch
def test_the_real_triton_class_is_hooked(engine):
    """only the body of run is replaced: decorator, kernel[grid] and attributes come from the installed Triton"""
    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton is not installed")
    kernels = engine / "python/sglang/srt/kernels.py"
    kernels.write_text(kernels.read_text().replace("tokenspeed_triton as triton", "triton"))
    log = record(engine, """
        import types, triton.runtime.jit as jit
        compiled = types.SimpleNamespace(hash="0f" * 32, metadata=types.SimpleNamespace(launch_pdl=False, debug=False, enable_fp_fusion=False))
        def run(self, *args, grid, warmup, **kw):
            return compiled
        jit.JITFunction.run = run
        samepath_spec.check.runtime.recorder._hook_triton(jit)
        """ + textwrap.indent(textwrap.dedent(GOOD.split("native.attention")[0]), " " * 8))
    gemm, = rows(log, "kernels")
    assert (gemm["name"], gemm["count"], gemm["file"]) == ("exact_gemm", 5, "srt/kernels.py")
    from triton.runtime.cache import _base32
    assert gemm["hash"] == _base32("0f" * 32)          # the folder of this kernel in the Triton cache
    assert log["versions"]["triton"] != "?"


@needs_torch
def test_which_casts_are_exact():
    import torch
    holds = lambda target, source: runtime._holds(target, torch.zeros(1, dtype=source))
    assert holds(torch.float32, torch.bfloat16) and holds(torch.float32, torch.float16) and holds(torch.float64, torch.float32)
    assert holds(torch.bfloat16, torch.int8) and holds(torch.float32, torch.int16) and holds(torch.float64, torch.int32)
    assert not holds(torch.bfloat16, torch.float32) and not holds(torch.float16, torch.bfloat16) and not holds(torch.bfloat16, torch.float16)
    assert not holds(torch.float32, torch.int32) and not holds(torch.int32, torch.float32)


def test_every_entry_of_the_real_registry_can_be_matched():
    """a log row written as the recorder writes it must find its entry; an entry that no row can match would be dead text"""
    with open(runtime.REGISTRY) as f:
        registry = json.load(f)
    lost = []
    for tier in ("xv", "family"):
        book = runtime._Registry(registry, tier)
        for k in registry["kernels"]:
            for s in k["launch_sites"] if tier in k["tier"] else []:
                for name in k["lang"] in ("cuda", "hip") and k.get("entry") or [k["name"]]:
                    row = dict(name=runtime._kernel_name(name, k["lang"]), qualname=name, lang=k["lang"], file=runtime._in_package(k["file"]), model="draft",
                               site=dict(file=runtime._in_package(s["file"]), func=s["func"]))
                    entry, problem = book.kernel(row)
                    if problem:
                        lost.append((tier, k["name"], s["func"], problem))
        for s in registry["torch_sites"]:
            if tier in s.get("tier", [tier]) and s["disposition"] in ("plan_op", "exact"):
                call = "+" if s["call"].startswith("arith") else s["call"].removeprefix("call ?")
                _, problem = book.torch_site(dict(model=None, op="x", inputs=["torch.int32"], outputs=[], site=dict(file=runtime._in_package(s["file"]), func=s["func"], call=call, line=None)))
                if problem and problem[0] != "ambiguous_site":
                    lost.append((tier, s["file"], s["func"], s["call"], problem))
    assert not lost, f"{len(lost)} entries, e.g. {lost[:5]}"
