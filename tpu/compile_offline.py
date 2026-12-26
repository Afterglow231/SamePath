#!/usr/bin/env python3
"""Compile the engine for a TPU v6e on a machine without a TPU, to save time on the TPU machine. Optional.

  python compile_offline.py --model Qwen3-8B --prompts prompts.json --chips 4 --out programs
  XV_AOT=programs python generate.py --model Qwen3-8B --prompts prompts.json --chips 4       (on the TPU machine)

Use the same arguments, the same files in samepath_tpu, and the same versions of jax and libtpu for both commands,
and 2 or 4 chips. A program that does not match is compiled on the TPU machine as usual. The programs are Python
pickles: only use files that you made yourself. Of the model directory only config.json is read. The draft model
must be complete.
"""

import functools
import json
import os
import sys
import time

os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1")  # no TPU machine: do not ask for its metadata
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import topologies
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as PS

from generate import arguments, is_gemma, read_prompts, settings
from samepath_tpu import eagle3, engine, gemma4, gemma4_mtp, moe, qwen3

S = jax.ShapeDtypeStruct
F, B16, I32, I8, U32 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.int8, jnp.uint32


def packed(tp, layers, n, k):
    """shapes of gemm.pack for a matrix with n outputs and k inputs per chip"""
    b = k // 128
    q = -(-b // 4)
    s = {"p": ((b, n, 256), I8), "f": ((q, n, 128), I8), "sb": ((q, 4, n), F)}
    return {name: S((tp, layers) + shape, t) for name, (shape, t) in s.items()}


def qwen_weights(tp):
    v = lambda n: S((36, n), F)
    P = {
        "qkv": packed(tp, 36, 6144 // tp, 4096),
        "o": packed(tp, 36, 4096, 4096 // tp),
        "gu": packed(tp, 36, 24576 // tp, 4096),
        "down": packed(tp, 36, 4096, 12288 // tp),
        "lm": packed(tp, 1, -(-151936 // (1024 * tp)) * 1024, 4096),
        "n": {"in": v(4096), "post": v(4096), "q": v(128), "k": v(128)},
        "norm": S((4096,), F),
        "embed": S((151936, 4096), B16),
    }
    return {**P, "v": jax.eval_shape(qwen3.vectors, {"n": P["n"]})}


def gemma_weights(tp):
    v = lambda l, n: S((l, n), F)
    x = [jax.tree.map(lambda x: S((tp,) + x.shape, x.dtype), t) for t in moe.shapes(30)]
    P = {
        "S": {"qkv": packed(tp, 25, 2048, 2816), "o": packed(tp, 25, 2816, 1024)},
        "G": {"qkv": packed(tp, 5, 2560, 2816), "o": packed(tp, 5, 2816, 2048)},
        "gu": packed(tp, 30, 1280, 2816),
        "down": packed(tp, 30, 2816, 768),
        "rt": packed(tp, 30, 128, 2816),
        "x1": x[0],
        "x2": x[1],
        "lm": packed(tp, 1, 65536, 2816),
        "embed": S((262144, 2816), B16),
        "norm": S((2816,), F),
        "n": {**{a: v(30, 2816) for a in ("in", "post", "pre", "pre2", "p1", "p2", "p3", "rw")}, "ls": v(30, 1)},
        "nS": {a: v(25, 256) for a in "qk"},
        "nG": {a: v(5, 512) for a in "qk"},
    }
    P["n"]["sc"] = v(30, 128)
    return {**P, "v": jax.eval_shape(gemma4.vectors, {a: P[a] for a in ("n", "nS", "nG")})}


def programs(a, lengths, mesh):
    """every program that Engine.generate needs for prompts of these lengths: an engine without weights, and
    [(key, function, abstract arguments)]"""
    gemma, tp, kw = is_gemma(a.model), mesh.size, settings(a)
    maxnew, T, top_p, k = kw["maxnew"], kw["T"], kw["top_p"], kw["k"]
    M = gemma4 if gemma else qwen3
    chip = lambda t: jax.tree.map(lambda x: S(x.shape, x.dtype, sharding=NamedSharding(mesh, PS("tp"))), t)
    rep = lambda t: jax.tree.map(lambda x: S(x.shape, x.dtype, sharding=NamedSharding(mesh, PS())), t)
    P = (gemma_weights if gemma else qwen_weights)(tp)
    P = {name: chip(x) if name in M.PACKED else rep(x) for name, x in P.items()}
    D = rep(jax.eval_shape(lambda: (gemma4_mtp if gemma else eagle3).load(a.draft))) if k else None
    cs = rep(jax.eval_shape(lambda: jax.tree.map(lambda x: jnp.asarray(x, F), M.tables())))
    E = engine.Engine.__new__(engine.Engine)
    E.m, E.mtp, E.mesh, E.tp = M, gemma4_mtp if gemma and k else None, mesh, tp
    E.V, E.H, E.nl, E.eps = (262144, 2816, 30, 1e-6) if gemma else (151936, 4096, 36, 1e-6)
    E.kw = dict(Nt=1024, KB=16)
    B = min(a.slots, len(lengths))
    L = -(-(max(lengths) + maxnew + 2 * k + engine.PQ) // 128) * 128
    W = maxnew + k + 1
    caches = jax.eval_shape(lambda: M.caches(E.nl, B, L, tp))
    kc, vc = chip(jax.tree.map(lambda x: S((tp,) + x.shape, x.dtype), caches))
    ints, one = (lambda *s: S(s, I32)), S((), I32)
    st = dict(hb=S((B, E.H), F), lo=S((), F), tok=ints(B), cur=ints(B), cnt=ints(B), seed=S((B,), U32))
    st.update(o=[S((B, W), t) for t in (I32, F, I32, F, F)], bad=ints(E.nl, 3), rounds=one, acc=one, vis=one)
    if k:
        st["d"] = ints(B, k)
    if k and not gemma:
        st.update(ha=S((B, E.H), F), dk=S((B, L, 8, 128), B16), dv=S((B, L, 8, 128), B16))
    st = dict(rep(st), kc=kc, vc=vc)
    key, flags, I = engine.program_shape(B, L, k, maxnew), rep(S((B,), bool)), lambda *s: rep(ints(*s))
    seeds = rep(S((B,), U32))
    out = [
        (("start", T, top_p) + key, functools.partial(E._start, k, T, top_p), (P, D, st, cs, flags, I(B), seeds)),
        (
            ("loop", T, top_p, maxnew) + key,
            functools.partial(E._loop, k, T, top_p, maxnew),
            (P, D, st, cs, flags, rep(S((), bool))),
        ),
    ]
    shapes = set()
    for i in range(0, len(lengths), B):  # a guess: the engine refills a slot as soon as it is free
        for t in engine.schedule((lengths[i : i + B] + [0] * B)[:B], 16, L, tp, M):
            shapes.add((len(t[0]), None if t[6] is None else len(t[6])))
    for u, j in sorted(shapes, key=str):
        place = (None, None) if not M.rep(B, tp) else (I(M.groups(B, tp)), I(j, B))
        args = (P, D, st, cs, I(u, 16), I(u, 16), I(u), I(u), I(u), I(), *place)
        out.append((("prefill", u, j) + key, functools.partial(E._prefill, k), args))
    return E, out


def main():
    p = arguments(__doc__)
    p.add_argument("--out", required=True, help="directory for the compiled programs")
    a = p.parse_args()
    chips = a.chips or (4 if is_gemma(a.model) else 1)
    if chips == 1:
        sys.exit("only for 2 or 4 chips")
    topology = topologies.get_topology_desc("v6e:2x2", "tpu")
    mesh = jax.sharding.Mesh(np.array(topology.devices[:chips]), ("tp",))
    E, todo = programs(a, [len(ids) for _, ids in read_prompts(a)], mesh)
    for key, f, args in todo:
        start = time.time()
        program = jax.jit(E._spmd(f, args), donate_argnums=2).lower(*args).compile()
        engine.aot_save(a.out, E.tag(), key, program)
        print(json.dumps(key), f"compiled in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
