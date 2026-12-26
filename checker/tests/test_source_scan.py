"""What the source scan sees in a piece of code: source_scan.py finds the sites, source_tree.py finds what a file changes outside itself.
Every case of EVASIONS is a change of one line that once passed the check without a finding. test_source.py tests the rules on top."""
import ast
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from samepath_spec.check import source_scan as scan, source_tree  # noqa: E402

ENGINE = ROOT / "tests" / "data" / "source_engine"


@pytest.fixture
def sites(tmp_path):
    """sites(code) -> the calls that are sites in a new file of the small engine"""
    shutil.copytree(ENGINE, tmp_path / "engine")

    def of(code, func=None):
        (tmp_path / "engine" / "sglang" / "srt" / "added.py").write_text(code)
        engine = scan.Engine(str(tmp_path / "engine"))
        return [s["call"] for s in scan.scan_module(engine, engine.modules["srt/added.py"]) if func in (None, s["func"])]
    return of


def body(*lines):
    return "import torch\n\n\ndef forward(self, x):\n" + "".join(f"    {line}\n" for line in lines) + "    return x\n"


EVASIONS = {
    "bound method under a name": (["scale = x.mul", "x = scale(1.001)"], "stored .mul"),
    "bound method passed on": (["x = apply(x.mul, 1.001)"], "stored .mul"),
    "getattr, called later": (["op = getattr(x, 'mul')", "x = op(1.001)"], "getattr(.mul)"),
    "getattr with a computed name": (["op = getattr(x, 'mu' + 'l')", "x = op(1.001)"], "getattr(?)"),
    "a mask times a tensor": (["x = (x > 0) * x * 1.001"], "arith"),
    "a comparison is a tensor": (["keep = x > 0", "y = keep * x", "return y"], "arith?"),
    "half": (["x = x.half()"], ".half"), "bfloat16": (["x = x.bfloat16()"], ".bfloat16"), "to fp16": (["x = x.to(torch.float16)"], ".to"),
    "to a dtype that is not shown": (["x = x.to(self.dtype)"], ".to"), "to, by keyword": (["x = x.to(dtype=self.dtype)"], ".to"),
    "to another tensor's type": (["x = x.to(self.weight)"], ".to"), "type_as": (["x = x.type_as(self.weight)"], ".type_as"),
    "type by name": (["x = x.type('torch.cuda.HalfTensor')"], ".type"),
    "unbound method": (["x = torch.Tensor.__mul__(x, 1.001)"], "torch.Tensor.__mul__"),
    "operator.methodcaller": (["import operator", "x = operator.methodcaller('mul', 1.001)(x)"], "operator.methodcaller()"),
    "path into torch.nn.modules": (["x = torch.nn.modules.activation.Tanh()(x)"], "torch.nn.modules.activation.Tanh"),
    "autocast": (["with torch.autocast('cuda', dtype=torch.float16):", "    x = self.mlp(x)"], "torch.autocast"),
    "scatter_ that adds": (["x = x.scatter_(0, i, y, reduce='add')"], ".scatter_"), "scatter_ that adds, by position": (["x = x.scatter_(0, i, y, 'add')"], ".scatter_"),
    "index_put_ that adds": (["x = x.index_put_((i,), y, accumulate=True)"], ".index_put_"), "put_ that adds": (["x = x.put_(i, y, accumulate=add)"], ".put_"),
    "another package": (["import einops", "x = einops.reduce(x, '(t two) d -> t d', 'mean', two=2)"], "einops.reduce"),
    "a function out of a table": (["from transformers.activations import ACT2FN", "act = ACT2FN['gelu']", "x = act(x)"], "call ?act"),
    "a function from an argument": (["x = self(x)", "for f in self.hooks:", "    x = f(x)"], "call ?f"),
    "math.prod": (["import math", "x = math.prod([x, 1.001])"], "math.prod()"), "sum of a list": (["x = sum([x, x])"], "sum()"),
    "in-place running sum": (["x = x.cumsum_(-1)"], ".cumsum_"), "sum_to_size": (["x = x.sum_to_size(1, 4)"], ".sum_to_size"), "logit": (["x = x.logit()"], ".logit"),
    "numpy": (["import numpy as np", "x = torch.from_numpy(np.tanh(x.numpy()))"], "numpy.tanh"),
    "a kernel by its name in a text": (["from sglang.srt.ops import kernels", "f = getattr(kernels, '_norm' + '_kernel')[(1,)]", "f(x)"], "getattr(?)"),
    "a library by index": (["import ctypes", "lib = ctypes.cdll['libfast.so']", "lib.fast_gemm(x.data_ptr())"], "ctypes.cdll"),
    "torch.cuda.comm": (["x = torch.cuda.comm.reduce_add([x, x])"], "torch.cuda.comm.reduce_add"),
    "torch.jit": (["x = torch.jit.script(self.f)(x)"], "torch.jit.script"), "_foreach": (["torch._foreach_mul_([x], 1.001)"], "torch._foreach_mul_"),
    "torch under another name": (["ops = torch", "x = ops.tanh(x)"], ".tanh"), "functools.partial": (["import functools", "x = functools.partial(torch.mul, other=1.001)(x)"], "torch.mul"),
}


@pytest.mark.parametrize("lines, call", EVASIONS.values(), ids=EVASIONS)
def test_an_operation_in_disguise_is_a_site(sites, lines, call):
    found = sites(body(*lines), "forward")
    assert any(call in c for c in found), found


HARMLESS = ["x = x.to('cuda')", "x = x.to(x.device)", "x = x.to(self.device, non_blocking=True)", "x = x.to(torch.float32)", "x = x.to(torch.int64)", "x = x.float()", "n = x.shape[0] * 2 + 1",
            "x = x.scatter_(0, i, x)", "x = x.index_put_((i,), x)", "x = x.scatter_(0, i, x, reduce=None)", "mode = self.mode", "x = self.norm(x)", "seen = set()\n    seen.add(x.shape)",
            "m = getattr(self.config, 'hidden_size', None)", "t = torch.backends.cuda.is_built()", "x = torch.nn.functional.pad(x, (0, 1))", "x = x.view(-1).contiguous()"]


@pytest.mark.parametrize("line", HARMLESS)
def test_what_cannot_round_is_no_site(sites, line):
    assert sites(body(line)) == []


def test_every_method_of_a_tensor_is_in_a_list():
    """A new torch adds methods. One that is in no list would not be reported, because the scan does not know the type of its receiver."""
    torch = pytest.importorskip("torch")
    public = {name for name in dir(torch.Tensor) if not name.startswith("_")}
    lists = [scan._EXACT, scan._EXACT_METHODS, scan._METHODS, scan._CAST_METHODS]
    assert sorted(public - set().union(*lists)) == []
    assert not set(scan._METHODS) & (set(scan._EXACT) | set(scan._EXACT_METHODS))
    special = {name[2:-2] for name in dir(torch.Tensor) if name.startswith("__") and callable(getattr(torch.Tensor, name))}
    assert {n for n in special if n.lstrip("ri") in scan._OPERATORS} == {n for n in special if scan._operator(f"__{n}__")}


def test_a_torch_function_in_no_list_is_reported(sites):
    assert sites(body("x = torch.a_function_of_next_year(x)")) == ["torch.a_function_of_next_year"]


KERNEL_TEXTS = {
    "plain": ("__global__ void a_kernel(int n) {}", ["a_kernel"]),
    "attributes": ("static __global__ __launch_bounds__(256, max(1, 2)) void a_kernel(int n) {}", ["a_kernel"]),
    "a macro for the attribute": ("#define PUSH_KERNEL static __global__ \\\n  __launch_bounds__(512)\nPUSH_KERNEL void push_kernel(P p) {}", ["push_kernel"]),
    "a macro of a macro": ("#define G __global__\n#define KERNEL G inline\nKERNEL void deep_kernel(P p) {}", ["deep_kernel"]),
    "a macro with arguments": ("#define KERNEL(n) __global__ __launch_bounds__(n)\nKERNEL(256) void sized_kernel(P p) {}", ["sized_kernel"]),
    "launched only": ("void run() { other_kernel<T, 4><<<n, 256>>>(p); }", ["other_kernel"]),
    "cudaLaunchKernelEx": ("cudaLaunchKernelExC(&config, ex_kernel, args);", ["ex_kernel"]),
    "in a comment": ("// __global__ void old_kernel(int n)\n/* __global__ void older_kernel() */", []),
    "an attribute that is a macro of its own": ("#define KERNEL_ATTR __global__\nKERNEL_ATTR void hip_kernel(P p) {}", ["hip_kernel"]),
}


@pytest.mark.parametrize("text, names", KERNEL_TEXTS.values(), ids=KERNEL_TEXTS)
def test_kernels_in_cuda_text(text, names):
    assert scan.c_kernels(text) == names


def test_a_macro_that_writes_the_whole_kernel():
    (name,) = scan.c_kernels("#define DECLARE(name, n) __global__ void name##_kernel(P p) { run<n>(p); }\nDECLARE(copy, 256)")
    assert "copy" in name


def test_kernels_of_a_header_belong_to_the_file_that_names_it(tmp_path):
    """the all-reduce that is compiled at load: its kernels stand in a header, declared with a macro"""
    root = tmp_path / "sglang"
    shutil.copytree(ENGINE / "sglang", root)
    (root / "kernels/jit/csrc/distributed").mkdir(parents=True)
    (root / "kernels/jit/csrc/distributed/reduce.cuh").write_text('#include "attr.cuh"\n#define PUSH __global__\nPUSH void push_kernel(P p) {}\n')
    (root / "kernels/jit/csrc/distributed/attr.cuh").write_text("__global__ void inner_kernel(P p) {}\n")
    (root / "kernels/reduce.py").write_text('from sglang.kernels.jit.utils import load_jit\n\n\ndef module():\n    return load_jit("r", cuda_files=["distributed/reduce.cuh"])\n')
    engine = scan.Engine(str(tmp_path))
    assert set(scan.native_kernels(engine, engine.modules["kernels/reduce.py"])) == {"push_kernel", "inner_kernel"}


def test_the_code_table_does_not_depend_on_the_python_version():
    """Python 3.10 writes `lambda : 0`, and it does not know U+9FFF"""
    assert scan.short(ast.parse("f.x = lambda: 0").body[0]) == "f.x = lambda: 0"
    assert "'\\u9fff'" in scan.normalised(ast.parse("x = '\u9fff'"))


def test_a_fingerprint_is_about_the_code_only():
    one, same, other = (ast.parse(t).body[0] for t in ('def f(x):\n    """doc"""\n    return x  # why', "def f(x):\n    return (x)", "def f(x):\n    return -x"))
    assert scan.fingerprint(one) == scan.fingerprint(same) != scan.fingerprint(other)


@pytest.mark.parametrize("before, after", [("A = 1\nB = 2", "B = 2\nA = 1"), ("if X:\n    A = 1", "if not X:\n    A = 1"), ("try:\n    A = 1\nexcept E:\n    A = 2", "try:\n    A = 1\nexcept F:\n    A = 2"),
                                           ("class C(D):\n    a = 1", "class C(E):\n    a = 1"), ("@one\nclass C:\n    pass", "@two\nclass C:\n    pass"), ("f()\nA = 1", "A = 1\nf()"),
                                           ("for i in range(2):\n    A = i", "for i in range(3):\n    A = i"), ("def f(a=1):\n    pass", "def f(a=2):\n    pass"), ("A += 1", "A += 2"),
                                           ("async def f():\n    pass", "def f():\n    pass"), ("x: int = 1", "x: int = 2"), ("with a:\n    A = 1", "with b:\n    A = 1")])
def test_every_statement_of_a_file_is_in_the_code_table(tmp_path, before, after):
    """whatever stands at module level, and in which order"""
    def prints(text):
        (tmp_path / "sglang" / "srt").mkdir(parents=True, exist_ok=True)      # what makes a folder the engine package
        (tmp_path / "sglang" / "m.py").write_text(text + "\n")
        return {k: v for k, (v, _) in source_tree.unit_prints(scan.Engine(str(tmp_path)).modules["m.py"]).items()}
    assert prints(before) != prints(after) and prints(before) == prints(before + "\n\n# a comment")
