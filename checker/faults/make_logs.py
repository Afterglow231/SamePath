"""Generate paired synthetic launch logs and matching minimal registries.
Each pair isolates a single launch condition using the runtime recorder schema."""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from samepath_spec.check import runtime, source                                 # noqa: E402


def kernel(name, file, func, line, pdl=False, lang="triton", site=None, call=None, fp_fusion=False):
    attrs = dict(pdl=pdl, is_debug=False, fp_fusion=fp_fusion) if lang == "triton" else dict(pdl=pdl)
    return dict(name=name, qualname=name, file=file, lang=lang, attrs=attrs, flags={}, hash=None, phase="serve", captured=False, model=None, count=1,
                torch_ops_logged=True, site=dict(file=site or file, line=line, func=func, call=call or name))


def torch_op(op, file, func, line, call):
    return dict(op=op, kind="compute", inputs=["torch.float32"], outputs=["torch.float32"], pdl=None, phase="serve", captured=False, model=None, count=1,
                site=dict(file=file, line=line, func=func, call=call))


def log(kernels, torch_ops=(), collectives=(), arch="sm90", tier="xv", **env):
    return dict(format=runtime.FORMAT, arch=arch, versions={}, env=dict(SGLANG_DET_PRESET=tier, **env), engine_pdl=False, installed_after=[],
                unseen_packages=[], files={}, graphs=dict(replays=0, replays_of_unrecorded_graphs=0),
                note="synthetic recorder fixture", exact_ops={}, other_libraries=[], kernels=kernels, torch_ops=list(torch_ops), collectives=list(collectives))


LSM = kernel("_xv_log_softmax_kernel", "srt/batch_invariant_ops/xv_kernels.py", "xv_log_softmax", 13)
TREE = kernel("_tree_sum_kernel", "srt/batch_invariant_ops/kgrid_ops.py", "tree_all_reduce", 13)
CUDA = "srt/batch_invariant_ops/example_cuda.py"
EARLY = kernel("example_kernel", CUDA, "example_kernel", 29, None, "extension", call="_ext().example_kernel")      # Python cannot see what the CUDA text does
BIM = "srt/batch_invariant_ops/batch_invariant_ops.py"
ROUTER = "kernels/ops/moe/router.py"
NORM = "srt/layers/layernorm.py"
DET_NORM = "srt/batch_invariant_ops/det_gemma_norm.py"
VENDOR_NORM = "FusedAddRMSNormKernel.kernel"               # the class of the CuTe kernel in flashinfer

LOGS = {
    "03_sum_order_4gpu": (log([TREE]), log([TREE], collectives=[dict(
        op="c10d.allreduce_.default", reduce_op="SUM", dtypes=["torch.bfloat16"], elements=[4096], phase="serve", captured=False, model=None, count=1,
        site=dict(file="srt/distributed/parallel_state.py", line=19, func="GroupCoordinator.all_reduce", call="torch.distributed.all_reduce"))])),
    "04_spec_logprob_softmax": (log([LSM]), log([LSM], [torch_op("aten.log_softmax.int", "srt/layers/logprob_processor.py", "det_log_softmax", 5,
                                                               "torch.nn.functional.log_softmax")])),
    "05_greedy_logprob_softmax": (log([LSM]), log([LSM], [torch_op("aten.log_softmax.int", "srt/layers/sampler.py", "Sampler.forward", 9,
                                                                  "torch.nn.functional.log_softmax")])),
    "08_early_launch": tuple(log([kernel("matmul_kernel_persistent", BIM, "bim_matmul", 18, pdl, fp_fusion=True)], tier="family") for pdl in (False, True)),
    "09_early_launch_by_default": tuple(log([kernel("router_gate_matvec_kernel", ROUTER, "router_gate_matvec", 16, pdl, fp_fusion=True)], tier="family") for pdl in (False, True)),
    "12_early_release_in_text": tuple(log([EARLY], SGLANG_DET_EXAMPLE_EARLY=value) for value in "01"),
    # the log of an sm_100 GPU: the good engine starts its own copy of the norm there, the bad one the FlashInfer kernel. PDL is off in both, so that
    # nothing but the GPU type can be the reason.
    "15_vendor_norm_unfused": (log([kernel("_gemma_norm_kernel", DET_NORM, "_launch", 120)], arch="sm100", tier="family"),
                                   log([kernel(VENDOR_NORM, "flashinfer", "GemmaRMSNorm._forward_impl", 1209, False, "cute", NORM, "fused_fn")],
                                       arch="sm100", tier="family")),
}

# plan operator, tier, and for a Triton kernel whether the compiler may fuse a * b + c
PLAN = {"_tree_sum_kernel": ("all_reduce_tree", "xv", False), "_xv_log_softmax_kernel": ("log_softmax", "xv", False),
        "matmul_kernel_persistent": ("linear", "family", True), "router_gate_matvec_kernel": ("linear", "family", True), "example_kernel": ("gdn_recurrence", "xv", None)}
# the CUDA text of fault 12 can release the next kernel early; this switch of the preset turns it on
GATES = {"12_early_release_in_text": {CUDA: {"env": ["SGLANG_DET_EXAMPLE_EARLY"]}}}
# fault 03, as in the shipped registry: the stock all-reduce is switched off by a condition, and the switch behind it is a requirement on the preset
CANON = dict(file="srt/distributed/parallel_state.py", func="GroupCoordinator.all_reduce", line=15, code="_DET_CANON_AR", value=True, by="path")
REQUIRES = {"xv": {"env": {"SGLANG_DET_CANON_AR": "1"}, "reason": "on more than one GPU the all-reduce of the plan must be on"}}


def entry(name, file, plan_op, tier, fp_fusion, lang="triton"):
    return dict(name=name, file=file, lang=lang, launch_sites=[], plan_op=plan_op, tier=[tier], arch=["sm90", "sm100"],
                attrs=dict(pdl=False) if fp_fusion is None else dict(pdl=False, fp_fusion=fp_fusion), evidence=dict(op_test=None, status="registry"))


def registry(fault):
    """Everything that the source scan finds in the good tree, written down as correct"""
    kernels, torch_sites = {}, []
    engine = source.Engine(str(HERE / fault / "engine_good"))
    for rel in engine.modules:
        for s in source.scan_module(engine, engine.modules[rel]):
            if s["kind"] == "launch":
                for k in s["kernels"]:
                    file, name = k.split(":")
                    native = file == "C"
                    if name not in kernels:
                        home = engine.modules[rel if native else file]
                        kernels[name] = dict(entry(name, home.rel, *PLAN[name], lang="cuda" if native else "triton"),
                                             fingerprint=source.native_fingerprint(engine, home) if native else source.kernel_fingerprint(engine, home, name))
                    site = dict(file=s["file"], func=s["func"], fingerprint=s["fingerprint"])
                    if site not in kernels[name]["launch_sites"]:
                        kernels[name]["launch_sites"].append(site)
            else:
                op = "all_reduce_tree" if s["kind"] == "comm" else "sample" if s["call"] == "torch.argmax" else None
                torch_sites.append(dict(file=s["file"], func=s["func"], call=s["call"], n=s["n"], fingerprint=s["fingerprint"], reason=f"sample: {s['kind']}",
                                        disposition="plan_op" if op else "exact", plan_op=op))
    extra = {}
    if fault.startswith("03"):
        stock, = [s for s in torch_sites if s["call"] == "torch.distributed.all_reduce"]
        stock.update(disposition="bypassed", plan_op=None, guard="canonical", reason="")
        extra = dict(guards=dict(canonical=CANON), requires=REQUIRES)
    return dict(engine="sample", kernels=list(kernels.values()), torch_sites=torch_sites, pdl_gates=GATES.get(fault, {}), **extra)


def write(path, data):
    path.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    for fault in [d.parent.name for d in sorted(HERE.glob("*/engine_good"))]:
        write(HERE / fault / "registry.json", registry(fault))
    for fault, (good, bad) in LOGS.items():
        write(HERE / fault / "launch_log_good.json", good)
        write(HERE / fault / "launch_log_bad.json", bad)
