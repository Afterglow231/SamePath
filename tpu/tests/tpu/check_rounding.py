#!/usr/bin/env python3
"""Run this once on every new TPU type or JAX version: does the compiler keep every rounding?

  python tests/tpu/check_rounding.py

The scalar functions and row-wise operators of the engine run on the device, as they do in the engine. The expected
bits come from xvjax, which runs with optimization barriers on the CPU of the same machine.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, "..")]


def inputs():
    rng, n = np.random.default_rng(7), 1 << 18
    wide = lambda: (rng.standard_normal(n) * np.exp2(rng.uniform(-20, 20, n))).astype(np.float32)
    bf16 = lambda *s, scale=1.0: H.random_bf16(rng, *s, scale=scale).view(np.uint16)
    d = dict(a=wide(), b=wide(), c=wide(), e=-40 * np.abs(rng.standard_normal(n)).astype(np.float32))
    d.update(x=bf16(64, 4096, scale=3), r=bf16(64, 4096, scale=30), w=bf16(4096), wq=bf16(128))
    d.update(q=bf16(64, 4096, scale=2), logits=bf16(16, 151936, scale=3.5))
    d.update(pos=rng.integers(10, 700, 64).astype(np.int32), seed=rng.integers(0, 2**31, 16, dtype=np.uint32))
    return d


def expected(d):
    """with xvjax, on the CPU"""
    import jax.numpy as jnp

    from samepath_tpu import qwen3
    from xvjax import fp32, gen, ops, xvmath

    B, xv = lambda n: d[n].view(H.BF16), H.xv
    p, o = np.abs(d["a"]), {}
    o["fma"], o["div"] = xv(xvmath.fma, d["a"], d["b"], d["c"]), xv(xvmath.div, d["a"], d["b"])
    o["log2"], o["rsqrt"], o["exp2"] = xv(xvmath.log2, p), xv(xvmath.rsqrt, p), xv(xvmath.exp2, d["e"])
    o["exp2 to bf16"] = xv(lambda e: fp32.bf16_round(xvmath.exp2(e)), d["e"])
    o["silu"] = xv(xvmath.silu, H.all_bf16())
    y, r = xv(lambda x, w, r: ops.rmsnorm(x, w, 1e-6, r), B("x"), B("w"), B("r"))
    o["norm"], o["residual"] = H.f32(y), H.f32(r)
    table = jnp.asarray(qwen3.tables())
    f = lambda pos, q, w: ops.qk_norm_rope(pos, q, q[:, :1024], w, w, 1e-6, 1e-6, table)[0]
    o["norm and rotation"] = H.f32(xv(f, d["pos"], B("q"), B("wq")))
    x = H.f32(d["logits"])
    with H.jax.enable_x64(True):
        t, lp = gen._greedy(x)
        o["greedy token"], o["greedy log-probability"] = np.int32(t), np.asarray(lp)
        lp, keep = map(np.asarray, gen._sample_prep(x, 0.6, 0.95))
    t = [gen.gumbel_pick(lp[i], keep[i], int(d["seed"][i]), int(d["pos"][i])) for i in range(16)]
    o["sampled token"], o["sampled log-probability"] = np.int32(t), lp[np.arange(16), t]
    return o


def measured(d):
    """with the engine's functions, on the default device"""
    import jax
    import jax.numpy as jnp

    from samepath_tpu import fmath, fmath_ext, ops, qwen3

    J, x, p, o = jax.jit, {n: H.f32(v) if v.dtype == np.uint16 else v for n, v in d.items()}, np.abs(d["a"]), {}
    o["fma"], o["div"] = J(fmath_ext.fma)(x["a"], x["b"], x["c"]), J(fmath_ext.div)(x["a"], x["b"])
    o["log2"], o["rsqrt"], o["exp2"] = J(fmath_ext.log2)(p), J(fmath_ext.rsqrt)(p), J(fmath.exp2)(x["e"])
    o["exp2 to bf16"], o["silu"] = J(fmath.exp2_bf16)(x["e"]), J(ops.silu)(H.all_bf16())
    o["norm"], o["residual"] = J(lambda x, w, r: ops.rmsnorm(x, w, 1e-6, r))(x["x"], x["w"], x["r"])
    cs = jnp.asarray(qwen3.tables())[d["pos"]][:, None]
    f = J(lambda q, w, cs: ops.norm_rope(q, w, 1e-6, cs[..., :64], cs[..., 64:])[0])
    q = jnp.asarray(x["q"]).astype(jnp.bfloat16).reshape(64, 32, 128)
    o["norm and rotation"] = f(q, x["wq"], cs).reshape(64, -1)
    o["greedy token"], o["greedy log-probability"] = J(ops.greedy)(x["logits"])
    f = J(lambda x, s, p: ops.sample(x, ops.temp_div(0.6), 0.95, s, p))
    o["sampled token"], o["sampled log-probability"], *_ = f(x["logits"], d["seed"], np.uint32(d["pos"][:16]))
    o["division by the temperature"] = np.int32(ops.temp_check(0.6) and ops.temp_check(0.6, ops.temp_div32(0.6)))
    return o


def main():
    if len(sys.argv) > 1:  # the subprocess on the CPU
        np.savez(sys.argv[1], **expected(inputs()))
        return
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, JAX_PLATFORMS="cpu", XV_FENCE="1")
        subprocess.run([sys.executable, os.path.abspath(__file__), f"{d}/expected.npz"], env=env, check=True)
        want = dict(np.load(f"{d}/expected.npz"), **{"division by the temperature": np.int32(1)})
    import jax

    bad = 0
    for name, got in measured(inputs()).items():
        n = int((H.bits(got) != H.bits(want[name])).sum())
        bad += n
        print(f"{name:30s} {'equal' if n == 0 else f'{n} of {np.size(got)} DIFFER'}", flush=True)
    print(
        f"{jax.devices()[0].device_kind}: {'all roundings are kept' if not bad else 'FAIL - rounding mismatch. Check the runtime and compiler before inference.'}"
    )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    import helpers as H

    main()
