"""The launch recorder on the real engine's Python code, without a GPU.

The engine's own functions are called on CPU tensors in a child process. What needs a GPU is replaced: the body of JITFunction.run,
extension modules, CuTe's compiler and the questions about the card. Everything between the engine's line and the launch is real:
decorators, wrappers, custom operators, call frames, and the options given to a launch. The log is then judged with the shipped registry.
This shows that names and lines of the log are the ones the registry has; it does not show what a real launch does.

Needs two variables, or the tests are skipped: SAMEPATH_ENGINE, the engine's source tree, and SAMEPATH_ENGINE_PYTHON, a Python in which
that tree can be imported (torch, triton, flashinfer, cutlass).
"""
import json
import os
import subprocess
import textwrap

import pytest

from samepath_spec.check import runtime, source_scan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE, PYTHON = os.environ.get("SAMEPATH_ENGINE"), os.environ.get("SAMEPATH_ENGINE_PYTHON")
with open(runtime.REGISTRY) as f:
    REGISTRY = json.load(f)
pytestmark = pytest.mark.skipif(not (ENGINE and PYTHON), reason="SAMEPATH_ENGINE and SAMEPATH_ENGINE_PYTHON are not set")

PRELUDE = """
    import samepath_spec.check.runtime as r, torch, types
    import torch.library, torch.utils.cpp_extension as extension, triton.runtime.jit as jit, cutlass.cute as cute
    Card = types.SimpleNamespace(multi_processor_count=132, shared_memory_per_block_optin=232448, shared_memory_per_block=49152,
                                 total_memory=8 << 30, name="card", major=9, minor=0)
    for name, answer in dict(get_device_capability=(9, 0), is_available=True, device_count=1, current_device=0, get_device_properties=Card,
                             _lazy_init=None, synchronize=None, is_initialized=True).items():
        setattr(torch.cuda, name, lambda *a, answer=answer: answer)

    def run(self, *args, grid, warmup, launch_pdl=False, enable_fp_fusion=True, **options):
        return types.SimpleNamespace(hash="0f" * 32, metadata=types.SimpleNamespace(launch_pdl=launch_pdl, debug=False, enable_fp_fusion=enable_fp_fusion))
    jit.JITFunction.run = run
    r.recorder._hook_triton(jit)

    class Module:
        def __init__(self, functions): self.functions = functions
        def __getattr__(self, name):
            if name.startswith("__"): raise AttributeError(name)
            return lambda *a: None
    extension.load_inline = lambda name, cpp_sources=None, cuda_sources=None, functions=None, **k: Module(functions)
    r.recorder._hook_extensions(extension)

    class Compiler:
        def __call__(self, kernel, *a, **k): return lambda *x: None
    cute.compile = Compiler()
    r.recorder._hook_cute(cute)

    register = torch.library.Library.impl            # operators that the engine registers for CUDA only
    torch.library.Library.impl = lambda self, name, fn, key="", **k: register(self, name, fn, "CPU" if key == "CUDA" else key, **k)
    f32, bf16 = torch.float32, torch.bfloat16
    x, res, w, one = torch.randn(4, 64, dtype=bf16), torch.randn(4, 64, dtype=bf16), torch.ones(64, dtype=bf16), torch.ones(1)
    W, wide = torch.randn(128, 64, dtype=bf16), torch.randn(600, 64, dtype=bf16)
"""

XV = """
    from sglang.srt.batch_invariant_ops import xv_kernels as xv, xa_bal8, xa_moe, kgrid_ops, batch_invariant_ops as bi
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers import layernorm
    from sglang.srt.layers.layernorm import RMSNorm
    q, pos, table = torch.randn(4, 2, 64, dtype=bf16), torch.arange(4), torch.randn(100, 1, 64)
    logits, logprobs = torch.randn(2, 1000, dtype=bf16), torch.randn(2, 1000).log_softmax(-1)
    router, experts, weights, parts = torch.randn(4, 64), torch.randn(32, 64), torch.ones(4, 8), torch.randn(4, 4, 64)
    top_k, top_p = torch.tensor([20, 20]), torch.tensor([.9, .9])
    norm, silu = RMSNorm(64), SiluAndMul()
    xa_bal8.register_weight(W, "w")
    Wt = W.t()
    bi.enable_batch_invariant_mode()                 # the model runner does this after it has loaded the model
    layernorm.get_exec = lambda: types.SimpleNamespace(deterministic=types.SimpleNamespace(rl_on_policy_target=None))
    r.recorder.phase = "serve"
    with torch.inference_mode():
        xv.xv_rmsnorm(x, w, 1e-6); xv.xv_rmsnorm(x, w, 1e-6, residual=res)
        xv.xv_silu_and_mul(x); xv.xv_log_softmax(logits); xv.xv_top_k_top_p_mask(logprobs, top_k, top_p)
        xv.xv_rope(pos, q, table, 64, 64); fused_sigmoid_mul(x.clone(), res)
        xa_bal8.bal8_matmul(x, Wt); xa_bal8.bal8_matmul(wide, Wt)
        xa_moe.topk_softmax(router, 8, True); xa_moe.moe_combine(experts, weights); kgrid_ops.tree_sum(parts)
        norm(x); silu(x)                              # layers of a model, which choose the kernel by the preset
        bi.matmul_persistent(x, Wt)
"""

FAMILY = """
    from sglang.srt.batch_invariant_ops import batch_invariant_ops as bi
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers import layernorm
    from sglang.srt.layers.layernorm import RMSNorm
    norm, silu = RMSNorm(64), SiluAndMul()
    Wt, logits = W.t(), torch.randn(2, 1000, dtype=bf16)
    torch.Tensor.is_cuda = property(lambda self: True)
    bi.enable_batch_invariant_mode()                 # the model runner does this after it has loaded the model
    layernorm.get_exec = lambda: types.SimpleNamespace(deterministic=types.SimpleNamespace(rl_on_policy_target=None))
    r.recorder.phase = "serve"
    with torch.inference_mode():
        bi.matmul_persistent(wide, Wt); bi.matmul_persistent(x, Wt); bi.log_softmax(logits); bi.rms_norm(x, w, 1e-6)
        norm(x); norm(x, res)                         # a layer of a model, which chooses the kernel by the preset
        try:
            silu(x)                                   # compiled here with the CUDA compiler; it fails when it asks for the GPU
        except RuntimeError as error:
            assert "no CUDA-capable device" in str(error), error
"""


def recorded(folder, tier, script, **settings):
    smi = folder / "nvidia-smi"                      # the preset asks this program which GPU generation it is on
    smi.write_text("#!/bin/sh\necho 9.0\n")
    smi.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_")}
    env.update(PYTHONPATH=os.pathsep.join((ROOT, os.path.dirname(source_scan.find_package(ENGINE)))), PATH=os.pathsep.join((str(folder), os.path.dirname(PYTHON), env["PATH"])),
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", SAMEPATH_RECORD=str(folder / "run.json"),
               XDG_CACHE_HOME=str(folder / "cache"), SGLANG_DET_PRESET=tier, SGLANG_ENABLE_DETERMINISTIC_INFERENCE="1", **settings)
    done = subprocess.run([PYTHON, "-c", textwrap.dedent(PRELUDE) + textwrap.dedent(script)], env=env, cwd=folder, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-4000:]
    path, = folder.glob("run.*.json")
    report = runtime.check([str(path)], REGISTRY, tier=tier, arch="sm90", engine=ENGINE, gpus=1)
    kernels = [k for k in json.loads(path.read_text())["kernels"] if k["phase"] == "serve"]
    return report, {(k["name"], k["site"]["func"]) for k in kernels}


def errors(report):
    return {(f["rule"], f["what"].split()[0].strip(":")) for f in report["findings"] if f["severity"] == "error"}


def test_every_exact_function_matches_its_registry_entry(tmp_path):
    report, launched = recorded(tmp_path, "xv", XV)
    assert launched == {
        *((f"_xv_{kernel}_kernel", "xv_" + func) for kernel, func in dict(
            rmsnorm="rmsnorm", silu_mul="silu_and_mul", log_softmax="log_softmax", fixed_prob="top_k_top_p_mask", rope="rope").items()),
        ("_fused_sigmoid_mul_kernel", "fused_sigmoid_mul"),
        ("_bal_fly_kernel", "bal8_matmul"), ("_topk_softmax_kernel", "topk_softmax"), ("_moe_combine_kernel", "moe_combine"), ("_tree_sum_kernel", "tree_sum")}
    assert report["ok"] and not errors(report), errors(report)


def test_kernels_of_the_family_tier(tmp_path):
    report, launched = recorded(tmp_path, "family", FAMILY)
    assert launched == {
        ("matmul_kernel_persistent", "_launch_fit_smem"), ("_log_softmax_kernel", "log_softmax"), ("_rms_norm_kernel", "rms_norm"), ("mean_kernel", "mean_dim"),
        ("_det_add_rmsnorm_pre", "det_add_rmsnorm"), ("_det_add_rmsnorm_post", "det_add_rmsnorm"), ("run_activation", "_run_activation_inplace")}
    assert errors(report) == set()


def test_conflicting_launch_setting_is_rejected(tmp_path):
    with pytest.raises(AssertionError, match="conflicts with SGLANG_DET_PORTABLE"):
        recorded(tmp_path, "family", FAMILY, SGLANG_DET_PORTABLE="0")
