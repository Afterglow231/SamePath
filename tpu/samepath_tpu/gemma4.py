"""Gemma-4-26B-A4B under SamePath XV on four TPU chips: the counterpart of qwen3.py, with the same interface for the
engine.

30 layers = 5 blocks of 5 sliding layers (head size 256, 8 kv heads) and 1 full layer (head size 512, 2 kv heads).
Every layer has a dense MLP and 128 experts, 8 per token. Every chip holds a quarter of all query heads, a quarter
of the kv heads of the sliding layers (a kv head of a full layer lives on two chips), a quarter of the outputs of
qkv, gate / up and lm_head, and one of the four cells of every product that is split by inputs (o, down, experts).
_sum4() adds the cells in the fixed order.
"""

from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import json
import os
import struct

import jax
import jax.numpy as jnp
import numpy as np

from samepath_tpu import attention_wide, gemm, gemma4_ops, glue, moe
from samepath_tpu.fmath import _b, bf16r, f_
from samepath_tpu.qwen3 import f_one
from samepath_tpu.ops import (
    temp_div32 as temp_div,
)  # used by the engine as model.temp_div: the soft-capped logits are fp32

F, I32, B16 = jnp.float32, jnp.int32, jnp.bfloat16
INTERPRET = os.environ.get("XV_INTERPRET", "0") == "1"  # run the Pallas kernels in the interpreter (CPU tests)
TP = 4
LOG2E = float(
    f_(1.4426950408889634)
)  # the factor on the attention scores: the model does not scale them, exp2 needs log2(e)
ROOT = 0.018798828125  # 2816 ** -0.5 rounded to bf16
PACKED = (
    "S",
    "G",
    "gu",
    "down",
    "x1",
    "x2",
    "rt",
    "lm",
)  # arrays with a chip axis; S: sliding layers, G: full layers, rt: router
EPS = 1e-6
# longest prompt plus answer: the window of the sliding layers. No key ever leaves it, so it is not implemented
MAX_TOKENS = 1024
POSITIONS = 4096  # length of the rotary tables
ROTARY_SHA256 = "b67797124adda3882363a5ec662eec47d813551470d404b73fbf750662e23221"


class Ckpt:
    """bf16 tensors of a safetensors directory as uint16 memory maps"""

    def __init__(self, path):
        self.t = {}
        for f in sorted(os.listdir(path)):
            if f.endswith(".safetensors"):
                p = os.path.join(path, f)
                with open(p, "rb") as h:
                    n = struct.unpack("<Q", h.read(8))[0]
                    for k, v in json.loads(h.read(n)).items():
                        if k != "__metadata__":
                            self.t[k] = (p, 8 + n + v["data_offsets"][0], tuple(v["shape"]), v["dtype"])

    def __call__(self, k):
        p, off, sh, dt = self.t[k]
        if dt != "BF16":
            raise ValueError(f"{k}: expected BF16, got {dt}")
        return np.memmap(p, np.uint16, "r", off, sh)


def _f32(u):
    """bf16 bits -> fp32"""
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def _bf(x):
    """fp32 -> bf16 bits, nearest even"""
    b = np.asarray(x, np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def tables(P=POSITIONS):
    """cos | sin of both rotary embeddings for the cache positions 0 .. P - 1 (P <= 4096), computed in float64 and
    rounded once to fp32. The reference engine adds 1 to every position. Full layers rotate only the first 64 of
    their 256 pairs. The tables are part of the numerics, so a hash of their bits is checked"""
    t = np.arange(1, POSITIONS + 1, dtype=np.float64)[:, None]
    i1 = 1.0 / (10000.0 ** (np.arange(0, 256, 2, dtype=np.float64) / 256))
    i2 = 1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 512))
    cs = [np.concatenate([np.cos(t * i), np.sin(t * i)], 1).astype("<f4") for i in (i1, i2)]
    if hashlib.sha256(cs[0].tobytes() + cs[1].tobytes()).hexdigest() != ROTARY_SHA256:
        raise RuntimeError("the rotary tables of this machine differ from the reference tables")
    return {"S": jnp.asarray(cs[0][:P]), "G": jnp.asarray(cs[1][:P])}


def _pad(w, rows=0, cols=0):
    """zero rows and columns up to the given numbers"""
    return np.pad(w, ((0, rows and rows - w.shape[0]), (0, cols and cols - w.shape[1])))


def _pack(w, dev=None):
    w = jax.device_put(np.ascontiguousarray(w), dev)
    p, ok = _packj(w)
    if not bool(ok):
        raise ValueError(f"weights exceed the packing range: {w.shape}")
    return p


_packj = jax.jit(lambda w: gemm.pack(jax.lax.bitcast_convert_type(w, B16)))


def pack_experts(gu, dw, c, dev=None):
    """gate_up [E, 1408, 2816], down [E, 2816, 704] (bf16 bits) -> cell c of both, packed as described in moe.py,
    leading axis E"""
    E, a, b = gu.shape[0], slice(176 * c, 176 * c + 128), slice(176 * c + 128, 176 * c + 176)
    g, u = gu[:, :704], gu[:, 704:]
    w1 = np.concatenate([g[:, a], u[:, a], g[:, b], u[:, b]], axis=1)
    w2 = np.concatenate([dw[:, :, 176 * c : 176 * c + 176], np.zeros((E, 2816, 80), np.uint16)], axis=2)
    out = []
    for w in (w1, w2):
        n = w.shape[1]
        p, ok = _packx(jax.device_put(w.reshape(E * n, -1), dev), E)
        if not bool(ok):
            raise ValueError("expert weights exceed the packing range")
        out.append(p)
    x1, x2 = out
    x1["sb"] = jnp.pad(x1["sb"], ((0, 0), (0, 0), (0, 0), (0, 32)))  # whole registers of 128 lanes
    return x1, _packd(x2)


_packd = jax.jit(moe.pack_down)


def _packx_(w, E):
    p, ok = gemm.pack(jax.lax.bitcast_convert_type(w, B16))
    n = w.shape[0] // E
    NB, n4 = p["p"].shape[0], p["f"].shape[0]
    return {
        "p": p["p"].reshape(NB, E, n, 256).transpose(1, 0, 2, 3),
        "f": p["f"].reshape(n4, E, n, 128).transpose(1, 0, 2, 3),
        "sb": p["sb"].reshape(n4, 4, E, n).transpose(2, 0, 1, 3),
    }, ok


_packx = jax.jit(_packx_, static_argnums=1)


PRE = "model.language_model."


def packed(C, n_layers, mesh):
    """the arrays of PACKED, with a leading chip axis"""
    dev, pre = list(mesh.devices.flat), PRE
    g = lambda i, n: np.asarray(C(f"{pre}layers.{i}.{n}"))
    # [1, n, ...]: with the chip axis from the start, because adding it later would copy the whole array
    put = jax.jit(
        lambda s, a, i: jax.tree.map(lambda x, y: jax.lax.dynamic_update_index_in_dim(x, y[None], i, 1), s, a),
        donate_argnums=0,
    )
    sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("tp"))

    def stack(n, f):
        """f(j, chip, device) -> tree, for j < n: stacked on every chip, then one global array per leaf"""

        def chip(c):
            s, d = None, dev[c]
            for j in range(n):
                a = f(j, c, d)
                if s is None:
                    s = jax.tree.map(lambda x: jnp.zeros((1, n) + x.shape, x.dtype, device=d), a)
                s = put(s, a, j)
            return s

        with ThreadPoolExecutor(TP) as ex:  # the four chips side by side
            st = list(ex.map(chip, range(TP)))
        return jax.tree.map(
            lambda *x: jax.make_array_from_single_device_arrays((TP,) + x[0].shape[1:], sh, list(x)), *st
        )

    nl, nb = n_layers, n_layers // 6
    sl = [i for i in range(nl) if i % 6 != 5]
    gl = [i for i in range(nl) if i % 6 == 5]
    cut = lambda w, n, c: w[n * c : n * (c + 1)]
    P = {}
    P["S"] = {
        "qkv": stack(
            len(sl),
            lambda j, c, d: _pack(
                np.concatenate(
                    [
                        cut(g(sl[j], f"self_attn.{t}_proj.weight"), n, c)
                        for t, n in (("q", 1024), ("k", 512), ("v", 512))
                    ]
                ),
                d,
            ),
        ),
        "o": stack(
            len(sl), lambda j, c, d: _pack(g(sl[j], "self_attn.o_proj.weight")[:, 1024 * c : 1024 * (c + 1)], d)
        ),
    }
    P["G"] = {
        "qkv": stack(
            nb,
            lambda j, c, d: _pack(
                np.concatenate(
                    [
                        cut(g(gl[j], "self_attn.q_proj.weight"), 2048, c),
                        cut(g(gl[j], "self_attn.k_proj.weight"), 512, c // 2),
                    ]
                ),
                d,
            ),
        ),
        "o": stack(nb, lambda j, c, d: _pack(g(gl[j], "self_attn.o_proj.weight")[:, 2048 * c : 2048 * (c + 1)], d)),
    }
    P["gu"] = stack(
        nl,
        lambda j, c, d: _pack(
            np.concatenate([_pad(cut(g(j, f"mlp.{t}_proj.weight"), 528, c), rows=640) for t in ("gate", "up")]), d
        ),
    )
    P["down"] = stack(
        nl, lambda j, c, d: _pack(_pad(g(j, "mlp.down_proj.weight")[:, 528 * c : 528 * (c + 1)], cols=768), d)
    )
    P["rt"] = stack(nl, lambda j, c, d: _pack(g(j, "router.proj.weight"), d))
    X = stack(nl, lambda j, c, d: pack_experts(g(j, "experts.gate_up_proj"), g(j, "experts.down_proj"), c, d))
    P["x1"], P["x2"] = X
    emb = np.asarray(C(pre + "embed_tokens.weight"))
    P["lm"] = stack(1, lambda j, c, d: _pack(cut(emb, emb.shape[0] // TP, c), d))
    return P


def load(path, n_layers=30, mesh=None):
    """safetensors directory -> (config, pytree); n_layers must be a multiple of 6"""
    cfg = json.load(open(os.path.join(path, "config.json")))["text_config"]
    C, pre, nl = Ckpt(path), PRE, n_layers
    from samepath_tpu.validation import validate_model
    validate_model(cfg, gemma=True)
    if mesh is None or mesh.size != TP or nl % 6:
        raise ValueError("Gemma 4 requires four chips and complete six-layer groups")
    g = lambda i, n: np.asarray(C(f"{pre}layers.{i}.{n}"))
    sl, gl = [i for i in range(nl) if i % 6 != 5], [i for i in range(nl) if i % 6 == 5]
    P = packed(C, nl, mesh)
    emb = np.asarray(C(pre + "embed_tokens.weight"))
    P["embed"] = jnp.asarray(
        np.concatenate([_bf(_f32(emb[a : a + 65536]) * np.float32(2816**0.5)) for a in range(0, len(emb), 65536)])
    ).view(B16)
    st = lambda n, ls=range(nl): jnp.asarray(np.stack([_f32(g(i, n)) for i in ls]))
    P["n"] = {
        "in": st("input_layernorm.weight"),
        "post": st("post_attention_layernorm.weight"),
        "pre": st("pre_feedforward_layernorm.weight"),
        "pre2": st("pre_feedforward_layernorm_2.weight"),
        "p1": st("post_feedforward_layernorm_1.weight"),
        "p2": st("post_feedforward_layernorm_2.weight"),
        "p3": st("post_feedforward_layernorm.weight"),
        "ls": st("layer_scalar"),
        "sc": st("router.per_expert_scale"),
        "rw": jnp.asarray(np.stack([_f32(_bf(_f32(g(i, "router.scale")) * np.float32(ROOT))) for i in range(nl)])),
    }
    P["nS"], P["nG"] = ({t: st(f"self_attn.{t}_norm.weight", ls) for t in "qk"} for ls in (sl, gl))
    P["norm"] = jnp.asarray(_f32(C(pre + "norm.weight")))
    P["v"] = vectors(P)
    return cfg, P


def vectors(P):
    """the norm weights in the form of the combined kernels (glue.rows8)"""
    ft = lambda t: jnp.concatenate([t] * (128 // t.shape[1]), 1)  # scalars: a whole register
    n = P["n"]
    return {
        **{
            a: glue.rows8(ft(n[a]) if a == "ls" else n[a])
            for a in ("in", "post", "pre", "pre2", "p1", "p2", "p3", "rw", "ls")
        },
        "S": {a: glue.rows8(P["nS"][a]) for a in "qk"},
        "G": {a: glue.rows8(P["nG"][a]) for a in "qk"},
    }


def _sum4(c, H=2816):
    """four bf16 cells side by side -> bf16((c0 + c1) + (c2 + c3))"""
    a = [c[:, j * H : (j + 1) * H] for j in range(4)]
    return bf16r(_b(_b(a[0] + a[1]) + _b(a[2] + a[3])))


def _after_attention(c, x, post, pre, rw, pre2):
    """cells of o, residual -> new residual, and the inputs of the dense MLP, the router and the experts"""
    s = _b(gemma4_ops.norm(_sum4(c), post, EPS) + x)
    res = bf16r(s)
    rs = gemma4_ops.inv_rms(res, EPS)
    return res, gemma4_ops.norm(s, pre, EPS), gemma4_ops.norm(res, rw, EPS, rs), gemma4_ops.norm(res, pre2, EPS, rs)


def _gate(y):
    """gate | up -> bf16(gelu(gate) up) of the dense MLP"""
    return bf16r(_b(gemma4_ops.gelu_tanh(y[:, :640]) * y[:, 640:]))


def _after_mlp(d, e, res, p1, p2, p3, ls):
    """cells of down and of the experts, residual -> the output of the layer"""
    return gemma4_ops.dual_norm(_sum4(d), p1, _sum4(e), p2, p3, res, ls[:, :1], EPS)


def _heads(D, hk, r, y, c, nq, nk):
    """rows [8, (4 + hk (+ hk)) D] of the qkv product, cos | sin of the rows -> q and k (normed, rotated), v
    (normed), and the smallest non-zero magnitude before the rotation"""

    def rot(t):
        a = t if 2 * r == D else jnp.concatenate([t[:, :r], t[:, D // 2 : D // 2 + r]], 1)
        o = gemma4_ops.rope(a, c[:, :r], c[:, r:])
        return (
            o if 2 * r == D else jnp.concatenate([o[:, :r], t[:, r : D // 2], o[:, r:], t[:, D // 2 + r :]], 1)
        ), jnp.min(jnp.where(a == 0, f_(1.0), jnp.abs(a)), 1, keepdims=True)

    h = lambda j: y[:, j * D : (j + 1) * D]
    q = [rot(gemma4_ops.norm(h(j), nq, EPS)) for j in range(4)]
    k = [rot(gemma4_ops.norm(h(4 + j), nk, EPS)) for j in range(hk)]
    v = [
        gemma4_ops.norm(h((4 + hk if y.shape[1] == (4 + 2 * hk) * D else 4) + j), None, EPS) for j in range(hk)
    ]  # full layers: v = k before the norms
    lo = functools.reduce(jnp.minimum, [t[1] for t in q + k])
    return (
        jnp.concatenate([t[0] for t in q], 1),
        jnp.concatenate([t[0] for t in k], 1),
        jnp.concatenate(v, 1),
        jnp.broadcast_to(lo, (lo.shape[0], 128)),
    )


def rep(slots, tp=TP):
    """lane sets per slot of the sliding layers (64 slots x 2 kv heads per register). The full layers (1 kv head per
    chip) have twice as many"""
    return 2 if 2 * slots <= 64 else 1


def groups(slots, tp=TP):
    """cache groups"""
    return -(-slots * rep(slots) // 64)


def caches(nl, slots, L, tp=TP):
    """empty K and V caches for nl layers and L positions, for both kinds of layers"""
    nb, gr = nl // 6, groups(slots)
    S, G_ = attention_wide.caches(5 * nb, gr, L, 256), attention_wide.caches(nb, gr, L, 512)
    return {"S": S[0], "G": G_[0]}, {"S": S[1], "G": G_[1]}


def forward(
    P,
    kc,
    vc,
    cs,
    toks,
    slot,
    pos,
    eps,
    aux=False,
    nch=None,
    aligned=False,
    lane_sets=1,
    grp=None,
    tab=None,
    Nt=1024,
    KB=8,
    cc=256,
    rc=8,
    GB=4,
    BB=1,
    form="exact",
    tp=TP,
    m=8,
    rec=None,
):
    """one step through all layers, on every chip of the mesh axis 'tp'; same interface as qwen3.forward. toks [g,
    Q] at positions pos[g] + 0 .. Q - 1 of cache rows slot[g] -> hidden rows after the final norm [g Q, H], caches,
    aux (the hidden rows before the final norm), the smallest magnitude seen by an emulated FMA, and bad (always
    False: only the exact form is used). m: rows per unit of the experts. rec: a dict that receives the output of
    every operator (tests)"""
    if grp is None:
        grp = jnp.arange(kc["S"].shape[1], dtype=I32)
    g, Q = toks.shape
    T = g * Q
    nb = kc["G"].shape[0]
    m = 32 if T >= 256 else 16 if T >= 32 else m
    M = max(8, -(-T // 8) * 8)
    padr = lambda x: x if M == T else jnp.concatenate([x, jnp.zeros((M - T,) + x.shape[1:], x.dtype)])
    x = padr(P["embed"][toks.reshape(T)].astype(F))
    pr = (jnp.maximum(pos, 0)[:, None] + jnp.arange(Q)).astype(I32)
    if nch is None:
        nch = jnp.max(pr) // 64 + 1
    n = P["n"]

    def gm(a, w, i):
        return gemm.gemm(a.astype(B16), w, Nt=Nt, KB=KB, cc=cc, rc=rc, layer=i, interpret=INTERPRET, chunk=64)

    def put(name, t):
        if rec is not None:
            rec[name] = t

    lanes, rot = {"S": lane_sets, "G": 2 * lane_sets}, {kind: padr(cs[kind][pr.reshape(T)]) for kind in "SG"}
    plans = {
        kind: attention_wide.plan(kc[kind].shape[3], grp, pos, Q, hk, 4 // hk, lanes[kind], tab)
        for kind, hk in (("S", 2), ("G", 1))
    }

    def layer(kind, i, j, x, kc, vc):
        """global layer i, the j-th of its kind"""
        D, hk = (256, 2) if kind == "S" else (512, 1)
        W = P[kind]
        vs = P["v"]
        gl = functools.partial(glue.glue, interpret=INTERPRET)
        (h,) = gl(lambda x, w: gemma4_ops.norm(x, w, EPS), [x], [(2816, B16)], [(vs["in"], i)])
        y = gm(h, W["qkv"], j)
        c = rot[kind]
        q, k, v, lo = gl(
            functools.partial(_heads, D, hk, c.shape[1] // 2),
            [y, c],
            [(4 * D, F), (hk * D, B16), (hk * D, B16), (128, F)],
            [(vs[kind]["q"], j), (vs[kind]["k"], j)],
        )
        q, k, v, lo = q[:T].reshape(T, 4, D), k[:T].reshape(T, hk, D), v[:T].reshape(T, hk, D), jnp.min(lo[:T, 0])
        put("q", q)
        put("k", k.astype(F))
        put("v", v.astype(F))
        o, kj, vj = attention_wide.attend(
            q,
            k,
            v,
            kc[kind],
            vc[kind],
            j,
            grp,
            pos,
            nch if kind == "S" else 2 * nch,
            LOG2E,
            lanes[kind],
            tab,
            INTERPRET,
            gq=4 // hk,
            plan_=plans[kind],
        )
        kc, vc = dict(kc, **{kind: kj}), dict(vc, **{kind: vj})
        put("attn", o.astype(F))
        cells = lambda y: jax.lax.all_gather(y, "tp", axis=1, tiled=True)
        o = cells(gm(padr(o), W["o"], j))
        if rec is not None:
            put("o", _sum4(o.astype(F)))
        res, h, hr, he = gl(
            _after_attention,
            [o, x],
            [(2816, F), (2816, B16), (2816, B16), (2816, F)],
            [(vs[a], i) for a in ("post", "pre", "rw", "pre2")],
        )
        put("res", res)
        (a,) = gl(
            lambda y: jnp.concatenate([_gate(y), jnp.zeros((y.shape[0], 128), F)], 1),
            [gm(h, P["gu"], i)],
            [(768, B16)],
        )
        d = cells(gm(a, P["down"], i))
        w, ids = gemma4_ops.routing(gm(hr, P["rt"], i).astype(F), n["sc"][i], glue=gl)
        ids = ids[:T]
        put("ids", ids)
        put("w", w[:T])
        e = cells(moe.experts(he, w, ids, P["x1"], P["x2"], i, m, cc, INTERPRET))
        if rec is not None:
            put("mlp", _sum4(d.astype(F)))
            put("moe", _sum4(e.astype(F)))
        (x,) = gl(_after_mlp, [d, e, res], [(2816, F)], [(vs[a], i) for a in ("p1", "p2", "p3", "ls")])
        put("out", x)
        return x, kc, vc, lo

    def block(st, b):
        def sliding(st, s):
            x, kc, vc, lo = st
            x, kc, vc, l = layer("S", 6 * b + s, 5 * b + s, x, kc, vc)
            return (x, kc, vc, jnp.minimum(lo, l)), None

        (x, kc, vc, lo), _ = jax.lax.scan(sliding, st, jnp.arange(5, dtype=I32))
        x, kc, vc, l = layer("G", 6 * b + 5, b, x, kc, vc)
        return (x, kc, vc, jnp.minimum(lo, l)), None

    if rec is not None:  # tests: the layers unrolled, rec becomes {layer: {name: value}}

        def one(kind):  # jitted: traced once per kind
            def f(i, j, x, kc, vc):
                r = layer(kind, i, j, x, kc, vc)
                d = dict(rec)
                rec.clear()
                return r, d

            return jax.jit(f)

        fs, lo, all_ = {k: one(k) for k in "SG"}, f_one(), {}
        for i in range(6 * nb):
            (x, kc, vc, _), all_[i] = fs["G" if i % 6 == 5 else "S"](
                jnp.int32(i), jnp.int32(i // 6 if i % 6 == 5 else i - i // 6), x, kc, vc
            )
        rec.update(all_)
    else:
        (x, kc, vc, lo), _ = jax.lax.scan(block, (x, kc, vc, f_one()), jnp.arange(nb, dtype=I32))
    h = gemma4_ops.norm(x, P["norm"], EPS)
    return (
        h,
        kc,
        vc,
        x[None, :T] if aux else jnp.zeros((0, T, x.shape[-1]), F),
        jax.lax.pmin(lo, "tp"),
        jnp.zeros((6 * nb, 3), bool),
    )


def logits(P, h, V, Nt=1024, KB=8, cc=256, rc=8, form="exact", tp=TP, shard=False, **_):
    """h [M, H] (M a multiple of 8) -> soft-capped fp32 logits [M, V], and a flag that is always False. shard: only
    this chip's columns"""
    y = gemm.gemm(h.astype(B16), P["lm"], Nt=Nt, KB=KB, cc=cc, rc=rc, layer=jnp.int32(0), interpret=INTERPRET)
    if shard:
        return gemma4_ops.softcap(y.astype(F)), jnp.zeros((), bool)
    return gemma4_ops.softcap(jax.lax.all_gather(y, "tp", axis=1, tiled=True)[:, :V].astype(F)), jnp.zeros((), bool)
