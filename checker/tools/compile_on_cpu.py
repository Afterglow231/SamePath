#!/usr/bin/env python3
"""Compile Triton kernels of the engine on a machine without a GPU, so that the binary check has something to read.

    python tools/compile_on_cpu.py ENGINE --tier xv --gpu sm100 --cache DIR
    samepath-check binary DIR --tier xv

Runs under the Python environment of the engine. It calls functions of the engine on small CPU tensors, with the settings of the tier for that GPU.
Every launch stops after the compilation, so the values are never computed. --gpu: sm80, sm90, sm100 or gfx942.

It covers the kernels that the calls below reach, with these shapes: products of matrices, norms, activations, rotary embedding, softmax, the mask of
the sampler, router, sum of the experts and sum over the grid. Not covered: attention, Gated DeltaNet, the expert products, and every kernel that is
written in CUDA or HIP. For these, run the engine once and give its Triton cache to the check."""
import argparse
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GPUS = {"sm80": ("sm80", "cuda", 80, 32), "sm90": ("sm90", "cuda", 90, 32), "sm100": ("other", "cuda", 100, 32), "gfx942": ("amd", "hip", "gfx942", 64)}


def stand_in(gpu):
    """a driver that only knows the name of the GPU, and launches that stop after the compilation"""
    import torch
    import triton.runtime.jit as jit
    from triton.backends.compiler import GPUTarget
    from triton.runtime.driver import driver
    _, vendor, arch, warp = GPUS[gpu]
    target = GPUTarget(vendor, arch, warp)
    driver.set_active(types.SimpleNamespace(get_current_target=lambda: target, get_current_device=lambda: 0, get_current_stream=lambda device=None: 0,
                                            get_active_torch_device=lambda: torch.device("cpu")))
    run = jit.JITFunction.run
    jit.JITFunction.run = lambda self, *args, grid, warmup, **options: run(self, *args, grid=grid, warmup=True, **options)
    major = arch // 10 if vendor == "cuda" else 9
    card = types.SimpleNamespace(multi_processor_count=132, shared_memory_per_block_optin=232448, shared_memory_per_block=49152, total_memory=8 << 30, name=gpu, major=major, minor=0)
    for name, answer in dict(get_device_capability=(major, 0), is_available=True, device_count=1, current_device=0, get_device_properties=card, _lazy_init=None,
                             synchronize=None, is_initialized=True).items():
        setattr(torch.cuda, name, lambda *a, answer=answer: answer)
    if vendor == "hip":
        torch.version.hip = "6.4"


def calls(tier):
    import torch
    from sglang.srt.batch_invariant_ops import batch_invariant_ops as bi, kgrid_ops, xa_bal8, xa_moe, xv_kernels as xv
    f = lambda *shape, dtype=torch.bfloat16: torch.randn(*shape, dtype=dtype)
    f32 = torch.float32
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
    torch.Tensor.is_cuda = property(lambda self: True)
    x, res, w, W, wide = f(4, 64), f(4, 64), torch.ones(64, dtype=torch.bfloat16), f(128, 64), f(600, 64)
    if tier == "family":
        from sglang.srt.batch_invariant_ops.det_add_rmsnorm import det_add_rmsnorm
        yield "product, 4 rows", lambda: bi.matmul_persistent(x, W.t())
        yield "product, 600 rows", lambda: bi.matmul_persistent(wide, W.t())
        yield "log_softmax", lambda: bi.log_softmax(f(2, 1000))
        yield "norm", lambda: bi.rms_norm(x, w, 1e-6)
        yield "residual and norm", lambda: det_add_rmsnorm(x, res, w, 1e-6)
    else:
        xa_bal8.register_weight(W, "w")
        yield "product, 4 rows", lambda: xa_bal8.bal8_matmul(x, W.t())
        yield "product, 600 rows", lambda: xa_bal8.bal8_matmul(wide, W.t())
        yield "norm", lambda: xv.xv_rmsnorm(x, w, 1e-6)
        yield "residual and norm", lambda: xv.xv_rmsnorm(x, w, 1e-6, residual=res)
        yield "silu and product", lambda: xv.xv_silu_and_mul(x)
        yield "log_softmax", lambda: xv.xv_log_softmax(f(2, 1000))
        yield "mask", lambda: xv.xv_top_k_top_p_mask(f(2, 1000, dtype=f32).log_softmax(-1), torch.tensor([20, 20]), torch.tensor([.9, .9]))
        yield "rotary embedding", lambda: xv.xv_rope(torch.arange(4), f(4, 2, 64), f(100, 1, 64, dtype=f32), 64, 64)
        yield "router", lambda: xa_moe.topk_softmax(f(4, 64, dtype=f32), 8, True)
        yield "sum of the experts", lambda: xa_moe.moe_combine(f(32, 64, dtype=f32), torch.ones(4, 8))
    yield "gate of the attention output", lambda: fused_sigmoid_mul(x, f(4, 64))
    yield "sum over the grid", lambda: kgrid_ops.tree_sum(f(4, 4, 64, dtype=f32))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engine")
    p.add_argument("--tier", choices=["xv", "family"], required=True)
    p.add_argument("--gpu", choices=GPUS, required=True)
    p.add_argument("--cache", required=True, help="folder for the compiled kernels")
    a = p.parse_args()
    from samepath_spec.check import source_eval, source_scan
    package = source_scan.find_package(a.engine)
    env = source_eval.preset_settings(types.SimpleNamespace(root=package)).get((a.tier, GPUS[a.gpu][0]))
    if env is None:
        p.error(f"the tier {a.tier} has no settings for {a.gpu}")
    env.pop("SGLANG_DET_PRESET")                       # the engine would ask nvidia-smi which GPU this is
    os.environ.update(env, SGLANG_ENABLE_DETERMINISTIC_INFERENCE="1", SGLANG_DET_XA_DOT_ROWS="32" if a.gpu == "sm100" else "0", TRITON_CACHE_DIR=a.cache, CUDA_VISIBLE_DEVICES="")
    sys.path.insert(0, os.path.dirname(package))
    stand_in(a.gpu)
    import torch
    failed = 0
    with torch.inference_mode():
        for name, call in calls(a.tier):
            try:
                call()
                print(f"compiled  {name}")
            except Exception as e:
                failed += 1
                print(f"FAILED    {name}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
