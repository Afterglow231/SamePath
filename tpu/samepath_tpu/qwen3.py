"""Qwen3-8B under SamePath XV on 1, 2 or 4 TPU chips: loading, caches, and one jitted step.

The step is a lax.scan over the 36 layers. Weights and caches are stacked, and the kernels address them by layer
number. A step takes g groups of Q consecutive tokens (request slot, first position), so greedy decoding (Q = 1),
the verification of drafts (Q = k + 1) and prefill (Q = 16) are the same function.
"""

import functools
import glob
import hashlib
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from samepath_tpu import attention_slot, attention_wide, gemm, glue, ops
from samepath_tpu.fmath import _b, bf16r
from samepath_tpu.ops import temp_div  # used by the engine as model.temp_div: the logits are bf16 values here

F = jnp.float32
I32 = jnp.int32
B16 = jnp.bfloat16
QK_SCALE = float(np.float32(128**-0.5 * 1.4426950408889634))
AUX = (2, 18, 33)  # the EAGLE-3 draft reads the input of these layers
INTERPRET = os.environ.get("XV_INTERPRET", "0") == "1"  # run the Pallas kernels in the interpreter (CPU tests)
PACKED = ("qkv", "o", "gu", "down", "lm")  # the arrays with a leading chip axis
POSITIONS = 8192  # length of the rotary table
MAX_TOKENS = 8160  # longest prompt plus answer that the engine accepts
ROTARY_SHA256 = "01f94967f931ef3241c43a4ef0f2b9bd5fac46d5f4cf6f94bb51c2cb295b4818"


def tables(P=POSITIONS):
    """cos | sin of the rotary embedding for the positions 0 .. P - 1 (P <= 8192), fp32 [P, 128]: computed in
    float64 and rounded once. The table is part of the numerics, so a hash of its bits is checked: a math library
    could round one value differently"""
    inv = 1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128))
    t = np.arange(POSITIONS, dtype=np.float64)[:, None]
    cs = np.concatenate([np.cos(t * inv), np.sin(t * inv)], 1).astype("<f4")
    if hashlib.sha256(cs.tobytes()).hexdigest() != ROTARY_SHA256:
        raise RuntimeError("the rotary table of this machine differs from the reference table")
    return cs[:P]


def load(path, n_layers=None, mesh=None):
    """safetensors directory -> (config, pytree of stacked arrays). The weights are packed on the device, one layer
    at a time. mesh: over tp chips the packed arrays get a leading chip axis. qkv, gu and lm are split by outputs, o
    and down by inputs (whole cells of the 4-cell sum). The rest is replicated. n_layers: only the first layers
    (tests)"""
    import safetensors
    from samepath_tpu.validation import bf16_weight, validate_model

    cfg = json.load(open(os.path.join(path, "config.json")))
    validate_model(cfg)
    H = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        h = safetensors.safe_open(f, "np")
        for n in h.keys():
            H[n] = h

    def g(n):
        return bf16_weight(H[n], n)

    nl = n_layers or cfg["num_hidden_layers"]
    put = jax.jit(
        lambda s, a, i: jax.tree.map(lambda x, y: jax.lax.dynamic_update_index_in_dim(x, y, i, 0), s, a),
        donate_argnums=0,
    )
    dev = list(mesh.devices.flat) if mesh else [None]
    tp = len(dev)

    def part(w, i, by):
        n = w.shape[by] // tp
        return w[i * n : (i + 1) * n] if by == 0 else w[:, i * n : (i + 1) * n]

    def packed(k, w):
        """the packed share of every chip"""
        out = []
        for i, d in enumerate(dev):
            a, ok = gemm.pack(
                jax.device_put(
                    np.ascontiguousarray(np.concatenate([part(t, i, 1 if k in ("o", "down") else 0) for t in w])), d
                )
            )
            if not bool(ok):
                raise ValueError(f"{k}: weights exceed the BF16 packing range")
            out.append(a)
        return out

    def spread(st):
        if not mesh:
            return st[0]
        sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("tp"))
        return jax.tree.map(
            lambda *x: jax.make_array_from_single_device_arrays((tp,) + x[0].shape, sh, [t[None] for t in x]), *st
        )

    P = {}
    for k in ("qkv", "o", "gu", "down"):
        st = None
        for i in range(nl):
            p = f"model.layers.{i}."
            n = {
                "qkv": [f"self_attn.{t}_proj" for t in "qkv"],
                "o": ["self_attn.o_proj"],
                "gu": ["mlp.gate_proj", "mlp.up_proj"],
                "down": ["mlp.down_proj"],
            }[k]
            w = packed(k, [g(f"{p}{t}.weight") for t in n])
            if st is None:
                st = [
                    jax.tree.map(lambda x: jnp.zeros((nl,) + x.shape, x.dtype, device=d), a) for a, d in zip(w, dev)
                ]
            st = [put(t, a, i) for t, a in zip(st, w)]
        P[k] = spread(st)
    w = g("lm_head.weight")
    P["lm"] = spread(
        [
            jax.tree.map(lambda x: x[None], a)
            for a in packed("lm", [np.concatenate([w, np.zeros((-w.shape[0] % (1024 * tp), w.shape[1]), w.dtype)])])
        ]
    )
    st = lambda s: jnp.asarray(np.stack([g(f"model.layers.{i}.{s}.weight") for i in range(nl)])).astype(F)
    P["n"] = {
        "in": st("input_layernorm"),
        "post": st("post_attention_layernorm"),
        "q": st("self_attn.q_norm"),
        "k": st("self_attn.k_norm"),
    }
    P["norm"] = jnp.asarray(g("model.norm.weight")).astype(F)
    P["v"] = vectors(P)
    P["embed"] = jnp.asarray(g("model.embed_tokens.weight"))
    return cfg, P


def vectors(P):
    """the norm weights in the form of the combined kernels (glue.rows8)"""
    return {a: glue.rows8(P["n"][a]) for a in ("in", "post", "q", "k")}


def _sum(c, tp, H=4096):
    """the 4-cell sum of o and down, always rounded as bf16((c0 + c1) + (c2 + c3)). c holds the parts of all chips
    side by side: one chip has the finished sum, two chips the fp32 sum of a pair each, four chips one bf16 cell
    each"""
    a = [c[:, j * H : (j + 1) * H] for j in range(tp)]
    return a[0] if tp == 1 else bf16r(_b(a[0] + a[1]) if tp == 2 else _b(_b(a[0] + a[1]) + _b(a[2] + a[3])))


def _norm(tp, eps, c, r, w):
    """the parts of o or down, residual -> RMSNorm of the sum, new residual"""
    return ops.rmsnorm(_sum(c, tp), w, eps, r)


def _heads(eps, yq, yk, c, wq, wk):
    """the q and k columns of the qkv product, cos | sin of the rows -> q and k (normed, rotated), and the smallest
    non-zero magnitude before the rotation"""
    f = lambda y, w: [
        ops.norm_rope(y[:, j : j + 128], w, eps, c[:, :64], c[:, 64:], axis=1) for j in range(0, y.shape[1], 128)
    ]
    q, k = f(yq, wq), f(yk, wk)
    lo = functools.reduce(jnp.minimum, [t[1] for t in q + k])
    return (
        jnp.concatenate([t[0] for t in q], 1),
        jnp.concatenate([t[0] for t in k], 1),
        jnp.broadcast_to(lo, (lo.shape[0], 128)),
    )


def rep(slots, tp=1):
    """lane sets per slot in the wide layout (attention_wide.py, 16 tp slots per register): 1, or 2 / 4 if the slots
    fill at most a half / a quarter of the lanes. 0: the layout with one cache row per slot (attention_slot.py; one
    chip and few slots)"""
    if tp == 1:
        return 1 if slots % 16 == 0 else 2 if slots == 8 else 0
    return next(r for r in (4, 2, 1) if r == 1 or r * slots <= 16 * tp)


def groups(slots, tp=1):
    """cache groups of the wide layout"""
    return -(-slots * rep(slots, tp) // (16 * tp))


def caches(nl, slots, L, tp=1):
    """empty K and V caches for nl layers and L positions"""
    if rep(slots, tp):
        return attention_wide.caches(nl, groups(slots, tp), L)
    return jnp.zeros((nl, slots, 128, 8, L), B16), jnp.zeros((nl, slots, L, 8, 128), B16)


def forward(
    P,
    kc,
    vc,
    cos_sin,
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
    tp=1,
):
    """one step through all layers.

    toks [g, Q] int32 at positions pos[g] + 0 .. Q - 1 of cache rows slot[g] -> hidden rows after the final norm [g
    Q, H] (bf16-valued fp32), caches, aux [3, g Q, H] (the inputs of the layers AUX), the smallest magnitude seen by
    an emulated FMA, bad [layers, 3].

    grp, tab  place the units in wide caches (attention_wide.attend); None: one unit per slot, all slots in order
    form      'short': the shorter combine step (gemm.term_short). bad marks the kernels (qkv, gu, down) that
              overflowed. The caller then repeats the step with form 'exact'; its cache writes land on the same
              places
    tp        chips. For tp > 1 this runs on every chip of the mesh axis 'tp' with its share of the packed weights
              and of the heads
    Nt, KB, cc, rc (gemm.gemm), GB and BB (attention_slot.segments) cut the work into pieces and never change a bit
    """
    wide = kc.ndim == 6
    if wide and grp is None:
        grp = jnp.arange(kc.shape[1], dtype=I32)
    g, Q = toks.shape
    T = g * Q
    nl = kc.shape[0]
    M = max(8, -(-T // 8) * 8)
    x = P["embed"][toks.reshape(T)].astype(F)
    H = x.shape[-1]
    if M != T:
        x = jnp.concatenate([x, jnp.zeros((M - T, H), F)])
    pr = (jnp.maximum(pos, 0)[:, None] + jnp.arange(Q)).astype(I32)  # [g, Q]
    cs = cos_sin[pr.reshape(T)][:, None]
    qpos = jnp.tile(pr, (1, 4))  # rows ordered as (query head of the group, position)
    if nch is None:
        nch = jnp.max(pr) // (64 if wide else 128) + 1
    elif not wide:
        # idle units sit past the visited keys; without this bound they would merge segments that no grid step has
        # written
        qpos = jnp.minimum(qpos, nch * 128 - 1)
    nq, nk, nh = 4096 // tp, 1024 // tp, 8 // tp  # q outputs, k (or v) outputs, and kv heads of this chip
    gk = functools.partial(gemm.gemm, Nt=Nt, KB=KB, cc=cc, rc=rc, interpret=INTERPRET, form=form)
    ax = jnp.zeros((3, T, H), F) if aux else jnp.zeros((0, T, H), F)
    gl = functools.partial(glue.glue, interpret=INTERPRET)
    ct = F if tp < 4 else B16  # what a chip holds of o and down: the sum, the fp32 sum of a pair, or one bf16 cell
    cells = lambda y: y.astype(ct) if tp == 1 else jax.lax.all_gather(y, "tp", axis=1, tiled=True)
    cM = jnp.concatenate([cs[:, 0], jnp.zeros((M - T, 128), F)]) if M != T else cs[:, 0]

    plan = attention_wide.plan(kc.shape[3], grp, pos, Q, nh, 4, lane_sets, tab) if wide else None

    def layer(st, i):
        x, r, kc, vc, ax, lo = st
        bad = []

        def gm(*a, **k):
            if form == "exact":
                return gk(*a, **k)
            y, f = gk(*a, **k)
            bad.append(f)
            return y

        v8 = P["v"]
        for j in range(ax.shape[0]):
            ax = ax.at[j].set(jnp.where(i == AUX[j], _sum(x[:T].astype(F), tp) + r[:T], ax[j]))
        h, r = gl(functools.partial(_norm, tp, eps), [x, r], [(H, B16), (H, F)], [(v8["in"], i)])
        y = gm(h, P["qkv"], layer=i)
        q, k, l1 = gl(
            functools.partial(_heads, eps),
            [y, y, cM],
            [(1024, F), (256, B16), (128, F)],
            [(v8["q"], i), (v8["k"], i)],
            cols=(4 // tp, [(0, 1024), (nq, 256), None]),
        )
        q, k, v, l1 = (
            q[:T].reshape(T, 4 * nh, 128),
            k[:T].reshape(T, nh, 128),
            y[:T, nq + nk :].reshape(g, Q, nh, 128),
            jnp.min(l1[:T, ::128]),
        )
        if wide:
            o, kc, vc = attention_wide.attend(
                q,
                k.astype(B16),
                v.reshape(T, nh, 128),
                kc,
                vc,
                i,
                grp,
                pos,
                nch,
                QK_SCALE,
                lane_sets,
                tab,
                INTERPRET,
                plan_=plan,
            )
            o = o.astype(B16)
        else:
            kc, vc = attention_slot.write_kv(
                kc, vc, k.astype(B16).reshape(g, Q, 8, 128), v, i, slot, pos, aligned, interpret=INTERPRET
            )
            qr = q.reshape(g, Q, 8, 4, 128).transpose(0, 3, 1, 2, 4).reshape(g, 4 * Q, 8, 128)
            a, l, m = attention_slot.segments(qr, qpos, kc, vc, i, slot, QK_SCALE, nch, GB, BB, interpret=INTERPRET)
            o = (
                bf16r(attention_slot.merge(a, l, m, qpos))
                .reshape(g, 4, Q, 8, 128)
                .transpose(0, 2, 3, 1, 4)
                .reshape(T, 4096)
                .astype(B16)
            )
        if M != T:
            o = jnp.concatenate([o, jnp.zeros((M - T, nq), B16)])
        # always the exact form: the o product overflows the short one often
        o = cells(gk(o, P["o"], cells=CELLS[tp], layer=i, form="exact"))
        h, r = gl(functools.partial(_norm, tp, eps), [o, r], [(H, B16), (H, F)], [(v8["post"], i)])
        gu = gm(h, P["gu"], layer=i)
        (d,) = gl(ops.silu_mul, [gu], [(gu.shape[1] // 2, B16)])
        x = cells(
            (gk if tp == 2 else gm)(d, P["down"], cells=CELLS[tp], layer=i, **(dict(form="exact") if tp == 2 else {}))
        )
        return (x, r, kc, vc, ax, jnp.minimum(lo, l1)), jnp.stack(bad + [jnp.zeros((), bool)] * (3 - len(bad)))

    x0 = jnp.concatenate([x.astype(ct)] + [jnp.zeros((M, (tp - 1) * H), ct)] * (tp > 1), 1)
    (x, r, kc, vc, ax, lo), bad = jax.lax.scan(
        layer, (x0, jnp.zeros_like(x), kc, vc, ax, f_one()), jnp.arange(nl, dtype=I32)
    )
    h, _ = ops.rmsnorm(_sum(x.astype(F), tp), P["norm"], eps, r)
    if tp > 1:
        lo, bad = jax.lax.pmin(lo, "tp"), jax.lax.pmax(bad.astype(I32), "tp") > 0
    return h, kc, vc, ax, lo, bad


# chips -> the argument `cells` of gemm.gemm for o and down. Between chips the cells only move; nothing is reduced
# on the way
CELLS = {1: 4, 2: 2, 4: 0}


def f_one():
    return jnp.float32(1.0)


def logits(P, h, V, Nt=1024, KB=8, cc=256, rc=8, form="exact", tp=1, shard=False, **_):
    """h [M, H] (M a multiple of 8) -> logits [M, V], bf16 values in fp32, and the overflow flag of the short form.
    shard: only this chip's columns, with the padding"""
    y = gemm.gemm(
        h.astype(B16), P["lm"], Nt=Nt, KB=KB, cc=cc, rc=rc, layer=jnp.int32(0), interpret=INTERPRET, form=form
    )
    y, bad = (y, jnp.zeros((), bool)) if form == "exact" else y
    if tp > 1:
        bad = jax.lax.pmax(bad.astype(I32), "tp") > 0
        if shard:
            return y.astype(F), bad
        y = jax.lax.all_gather(y, "tp", axis=1, tiled=True)
    return y[:, :V].astype(F), bad
