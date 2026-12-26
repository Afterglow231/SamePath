#!/usr/bin/env python3
"""compile_samples.py triton | cuda | xla : rebuild the compiler samples of faults 01, 02, 06, 08, 09 and 12 on a machine without GPU or TPU.

triton  needs triton 3.7.1. Compiles one FP32 dot of bf16 operands for sm_90 and sm_100 and stops at the PTX. As in a Triton cache, the LLVM
        IR (.llir) and the options (.json) lie beside the .ptx: they tell which fused operations the source wrote.
cuda    needs nvcc. Compiles the CUDA text in 12_*/engine_good to PTX, without and with the early release.
xla     needs jax[tpu] 0.12. Compiles a division by a constant temperature for one v6e chip and stores the HLO before and after optimization.

These are the real compilers that made the mistakes, not models of them. File names, line tables and debug sections are removed.
"""
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def strip_ptx(t):
    t = re.sub(r"^\s*\.(loc|file)\b.*\n", "", t, flags=re.M)
    return re.sub(r"^\s*\.section\s+\.debug_\w+\s*\{.*?^\s*\}\s*\n", "", t, flags=re.M | re.S)


def strip_hlo(t):
    t = re.sub(r"^(FileNames|FunctionNames|FileLocations|StackFrames)\n(?:\d.*\n)*\n?", "", t, flags=re.M)
    return re.sub(r", metadata=\{([^}]*)\}", lambda m: ", metadata={" + " ".join(re.findall(r'op_(?:type|name)="[^"]*"', m[1])) + "}", t)


def strip_llir(t):
    t = re.sub(r"^!.*\n", "", t, flags=re.M)
    return re.sub(r",? !dbg !\d+", "", t)


def with_triton():
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, compile

    @triton.jit
    def dot_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        rm = tl.arange(0, M); rn = tl.arange(0, N); rk = tl.arange(0, K)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :]); b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
        c = tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")   # "ieee" asks for FP32 fused multiply-adds
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], c)

    @triton.jit
    def pdl_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, PDL: tl.constexpr):
        if PDL:   # wait for the kernel in front, and let the next one start at once
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        rm = tl.arange(0, M); rn = tl.arange(0, N); rk = tl.arange(0, K)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :]); b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], tl.dot(a, b))              # Family: the bf16 tensor core

    @triton.jit
    def router_kernel(a_ptr, b_ptr, c_ptr, K: tl.constexpr, E: tl.constexpr, USE_GDC: tl.constexpr):
        """The order of SGLang's router_gate_matvec_kernel: weights are read before the wait, the next kernel is released before the store"""
        re, rk = tl.arange(0, E), tl.arange(0, K)
        w = tl.load(b_ptr + re[:, None] * K + rk[None, :]).to(tl.float32)
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        x = tl.load(a_ptr + tl.program_id(0) * K + rk).to(tl.float32)
        tl.store(c_ptr + tl.program_id(0) * E + re, tl.sum(w * x[None, :], axis=1))

    @triton.jit
    def dot_add_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
        rm = tl.arange(0, M); rn = tl.arange(0, N); rk = tl.arange(0, K)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :]).to(tl.float32); b = tl.load(b_ptr + rk[:, None] * N + rn[None, :]).to(tl.float32)
        p = c_ptr + rm[:, None] * N + rn[None, :]
        acc = tl.load(p)
        if R:   # the first fix: row blocks of R. The reshape hides the dot from Triton's dot + add fusion.
            d = tl.reshape(tl.dot(tl.reshape(a, [M // R, R, K]), tl.broadcast_to(b[None, :, :], [M // R, K, N]), input_precision="ieee"), [M, N])
        else:
            d = tl.dot(a, b, input_precision="ieee")
        tl.store(p, acc + d)

    options = {"num_warps": 4, "enable_fp_fusion": False}

    def build(fn, sm, const, options):
        src = ASTSource(fn, {"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32"}, const)
        asm = compile(src, target=GPUTarget("cuda", sm, 32), options=options).asm
        return strip_ptx(asm["ptx"]), strip_llir(asm["llir"])

    print("triton", triton.__version__)
    size = {"M": 64, "N": 16, "K": 16}
    for out, fn, sm, const, *more in (("01_tf32_lowering/good_sm90.ptx", dot_kernel, 90, size), ("01_tf32_lowering/bad_sm100.ptx", dot_kernel, 100, size),
                               ("02_dot_add_fusion/good_sm90.ptx", dot_add_kernel, 90, {**size, "R": 0}),
                               ("02_dot_add_fusion/bad_sm100.ptx", dot_add_kernel, 100, {**size, "R": 32}),
                                      ("08_early_launch/good_sm90.ptx", pdl_kernel, 90, {**size, "PDL": False}),
                                      ("08_early_launch/bad_sm90.ptx", pdl_kernel, 90, {**size, "PDL": True}, {"launch_pdl": True}),
                                      ("09_early_launch_by_default/good_sm90.ptx", router_kernel, 90, {"K": 32, "E": 4, "USE_GDC": False}),
                                      ("09_early_launch_by_default/bad_sm90.ptx", router_kernel, 90, {"K": 32, "E": 4, "USE_GDC": True}, {"launch_pdl": True})):
        opt = dict(options, **(more[0] if more else {}))
        t, llir = build(fn, sm, const, opt)
        (HERE / out).write_text(t)
        (HERE / out).with_suffix(".llir").write_text(llir)
        (HERE / out).with_suffix(".json").write_text(json.dumps({"name": fn.__name__, **opt}) + "\n")
        print(out, {k: len(re.findall(p, t)) for k, p in (("fma.rn.f32", r"\bfma\.rn\.f32"), ("add.rn.f32", r"\badd\.rn\.f32"), ("tf32 MMA", r"kind::tf32"))})


def with_cuda():
    import subprocess
    import tempfile
    engine = HERE / "12_early_release_in_text/engine_good/sglang/srt/batch_invariant_ops/example_cuda.py"
    text = re.search(r'_SRC = r"""(.*?)"""', engine.read_text(), re.S)[1]
    for name, early in (("good", 0), ("bad", 1)):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "k.cu").write_text(text)
            subprocess.run(["nvcc", "-ptx", "--gpu-architecture=sm_90", "-O3", f"-DEARLY={early}", "-o", f"{d}/k.ptx", f"{d}/k.cu"], check=True)
            (HERE / "12_early_release_in_text" / f"{name}_sm90.ptx").write_text(strip_ptx(Path(d, "k.ptx").read_text()))


def with_xla():
    os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1"); os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.mesh import AbstractDevice
    from jax.experimental import topologies
    from jax.sharding import AbstractMesh, use_abstract_mesh
    one = jax.sharding.SingleDeviceSharding(topologies.get_topology_desc("v6e:1x1", "tpu").devices[0])
    mesh = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU v6e", 1, "tpu"))
    from arith import split_reciprocal
    r1, r2 = split_reciprocal(np.float32(0.6))
    print("jax", jax.__version__, "r1", r1, "r2", r2)
    for name, f in (("bad", lambda x: x * r1 + x * r2), ("good", lambda x: x * r1 + jax.lax.optimization_barrier(x) * r2)):
        with use_abstract_mesh(mesh):
            low = jax.jit(f).lower(jax.ShapeDtypeStruct((64, 256), jnp.float32, sharding=one))
        (HERE / "06_xla_refactored_division" / f"{name}_before.stablehlo").write_text(low.as_text())
        for when, t in (("before", low.compiler_ir(dialect="hlo").as_hlo_text()), ("after", low.compile().as_text())):
            (HERE / "06_xla_refactored_division" / f"{name}_{when}.hlo").write_text(strip_hlo(t))
            print(name, when, re.findall(r"= f32\[[\d,]*\]\S* (?:add|multiply)\(", t))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("triton", "cuda", "xla"):
        sys.exit(__doc__)
    sys.path.insert(0, str(HERE))
    {"triton": with_triton, "cuda": with_cuda, "xla": with_xla}[sys.argv[1]]()
