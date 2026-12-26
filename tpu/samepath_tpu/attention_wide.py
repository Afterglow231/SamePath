"""The canonical attention of SamePath XV for many slots at a time. One vector register holds 128 lanes = slots x kv
heads (for example 16 slots x 8 heads) and 8 sublanes = keys (scores) or dimensions (weighted sum). The values q_d
and p_i of a row are then constant over the sublanes, which a load broadcasts, so nothing has to move across lanes.
Same chains, order and roundings as xvjax/attn.py.

  K cache [layers, groups, D, L / 16, 16, 128], V cache [layers, groups, L, D / 16, 16, 128], bf16; lane = slot *
  heads + head
  group     a set of slots that fills the 128 lanes
  tile      64 keys (head size D <= 256) or 32 keys (D = 512). The tile size is part of the numerics
  segment   512 keys. The segments of a row are merged from left to right
  lane set  the lanes of one slot. If few slots are in use, a slot owns 2 or 4 lane sets with copies of its keys,
            and its query heads or rows are shared out among them (attend)
With tp chips, every chip holds its share of the heads, so a register holds more slots. One grid step = one tile of
one group.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from samepath_tpu import fmath as fm, fmath_ext

F, I32, B16 = jnp.float32, jnp.int32, jnp.bfloat16
f_ = np.float32
NEG = f_(-np.inf)
_b = fm._b


def tile(D):
    """keys per tile of the online softmax; part of the numerics"""
    return 64 if D <= 256 else 32


def caches(nl, groups, L, D=128):
    """empty K and V caches for L positions"""
    return jnp.zeros((nl, groups, D, L // 16, 16, 128), B16), jnp.zeros((nl, groups, L, D // 16, 16, 128), B16)


def _kernel(
    R,
    D,
    NT,
    S,
    scale,
    nch,
    ix,
    q,
    qpos,
    k,
    v,
    out,
    sc,
    mm,
    mx,
    ub,
    al,
    l,
    acc,
    lr,
    yr,
    sm=None,
    ss=None,
    se=None,
    wo=None,
    wn=None,
    qp=None,
):
    """tile c of group g: R query rows, NT keys per tile, S segments in the cache, nch tiles visited. The arguments
    after out are scratch: scores and probabilities sc, running maxima mm, chains l and acc, and the state of the
    segment merge (sm .. qp)"""
    g, c = pl.program_id(0), pl.program_id(1)
    RG = min(R, 4)  # rows whose chains are interleaved in one loop
    grp = [range(a, min(a + RG, R)) for a in range(0, R, RG)]

    CT, KP = 512 // NT, NT // 16  # tiles per segment, blocks of 16 keys per tile

    @pl.when(c % CT == 0)
    def _():
        mm[...] = jnp.full(mm.shape, NEG)
        l[...] = jnp.zeros(l.shape, F)
        acc[...] = jnp.zeros(acc.shape, F)

    # a tile past the last visible key of the group would change nothing: skipped
    @pl.when(c * NT <= ix[pl.num_programs(0) + g])
    def _():
        def score(kp, _):
            key = c * NT + kp * 16 + jax.lax.broadcasted_iota(I32, (16, 128), 0)
            for rs in grp:

                def f(t, s):
                    for u in range(16):
                        kd = k[0, 0, t * 16 + u, kp].astype(F)
                        s = tuple(_b(x + _b(q[0, r, t * 2 + u // 8, u % 8 : u % 8 + 1] * kd)) for x, r in zip(s, rs))
                    return s

                s = jax.lax.fori_loop(0, D // 16, f, tuple(jnp.zeros((16, 128), F) for _ in rs))
                for x, r in zip(s, rs):
                    sc[r, kp] = jnp.where(key <= qpos[0, r], _b(x * f_(scale)), NEG)
            return 0

        jax.lax.fori_loop(0, KP, score, 0)
        for r in range(R):
            mx[r : r + 1] = jnp.max(sc[r].reshape(NT, 128), axis=0, keepdims=True)
        m = jnp.maximum(mm[...], mx[...])
        u = jnp.where(m == NEG, f_(0), m)
        al[...] = fm.exp2(_b(mm[...] - u))
        ub[...] = u
        mm[...] = m

        def prob(kp, _):
            for r in range(R):
                sc[r, kp] = fm.exp2_bf16(_b(sc[r, kp] - ub[r : r + 1]))
            return 0

        jax.lax.fori_loop(0, KP, prob, 0)
        for rs in grp:

            def fl(t, L):
                for u in range(16):
                    L = tuple(_b(x + sc[r, t, u : u + 1]) for x, r in zip(L, rs))
                return L

            L = jax.lax.fori_loop(0, KP, fl, tuple(_b(l[r] * al[r : r + 1]) for r in rs))
            for x, r in zip(L, rs):
                l[r] = x

        def value(dp, _):
            for rs in grp:

                def f(t, A):
                    for u in range(16):
                        vi = v[0, 0, t * 16 + u, dp].astype(F)
                        A = tuple(_b(x + _b(sc[r, t, u : u + 1] * vi)) for x, r in zip(A, rs))
                    return A

                A = jax.lax.fori_loop(0, KP, f, tuple(_b(acc[r, dp] * al[r : r + 1]) for r in rs))
                for x, r in zip(A, rs):
                    acc[r, dp] = x
            return 0

        jax.lax.fori_loop(0, D // 16, value, 0)

    # At the end of a segment its quotient joins the running merge (the steps and the order of attn.merge_segments).
    # The last tile writes the row. Per-row scalars (weights, reciprocals) are computed for all rows together, the
    # quotients UN blocks of 16 dimensions at a time.
    j, ND, UN = c // CT, D // 16, 4
    row = lambda t, r: t[r : r + 1]

    def quotients(r, b, y, use):
        """use(dp, div) for every block dp of row r, div(a) = xv_div(a, b) with y = rcp(b)"""
        b, y = row(b, r), row(y, r)
        bs, ys = fm.split(b), fm.split(y)

        def div(a):
            q = _b(a * y)
            return fm.hfma(fm.rfma(b, bs, q, a), y, ys, q)

        def f(t, _):
            for u in range(UN):
                use(t * UN + u, div)
            return 0

        jax.lax.fori_loop(0, ND // UN, f, 0)

    def only():  # one segment visited: the merge weights are 1, and the output is its quotient
        for r in range(R):
            lr[r : r + 1] = l[r, 0:1]
        yr[...] = fm.rcp(lr[...])
        for r in range(R):

            def one(dp, div, r=r):
                out[0, r, dp] = fm.bf16r(div(acc[r, dp])).astype(B16)

            quotients(r, lr, yr, one)

    if S == 1:
        pl.when((c % CT == CT - 1) | (c == nch - 1))(only)
        return
    pl.when((c == nch - 1) & (nch <= CT))(only)

    @pl.when(((c % CT == CT - 1) | (c == nch - 1)) & (nch > CT))
    def _():
        for r in range(R):
            lr[r : r + 1] = l[r, 0:1]
            qp[r : r + 1] = qpos[0, r]
        has = qp[...] >= j * 512
        lx, mj = jnp.where(has, lr[...], f_(1.0)), jnp.where(has, mm[...], f_(0.0))
        s0, e0 = jnp.where(j == 0, f_(0.0), ss[...]), jnp.where(j == 0, NEG, se[...])
        lse = _b(mj + fmath_ext.log2(lx))
        n = jnp.maximum(e0, lse)
        old, w = fm.exp2(_b(e0 - n)), fm.exp2(_b(lse - n))
        ss[...] = jnp.where(has, _b(_b(s0 * old) + w), s0)
        se[...] = jnp.where(has, n, e0)
        lr[...], yr[...], wo[...], wn[...] = lx, fm.rcp(lx), old, w
        for r in range(R):
            h, o_, w_ = row(qp, r) >= j * 512, row(wo, r), row(wn, r)

            def join(dp, div, r=r, h=h, o_=o_, w_=w_):
                a = jnp.where(j == 0, f_(0.0), sm[r, dp])
                o = div(jnp.where(h, acc[r, dp], f_(0.0)))
                sm[r, dp] = jnp.where(h, _b(_b(a * o_) + _b(w_ * o)), a)

            quotients(r, lr, yr, join)

    @pl.when((c == nch - 1) & (nch > CT))
    def _():
        yr[...] = fm.rcp(ss[...])
        for r in range(R):

            def last(dp, div, r=r):
                out[0, r, dp] = fm.bf16r(div(sm[r, dp])).astype(B16)

            quotients(r, ss, yr, last)


def segments(q, qpos, kc, vc, layer, grp, scale, nch, last, interpret=False):
    """q [G, R, D / 8, 8, 128] fp32 (dimensions as D / 8 x 8), qpos [G, R, 1, 128] int32 (last visible key of every
    lane), grp [G] cache groups, nch = tiles visited, last [G] = last visible key of the group (None: grp holds
    both, [2 G]) -> attention output [G, R, D / 16, 16, 128] bf16"""
    G, R, D = q.shape[0], q.shape[1], q.shape[2] * 8
    NT = tile(D)
    S = -(-vc.shape[2] // 512)
    R8 = -(-R // 8) * 8
    V, SD = pltpu.VMEM, jax.ShapeDtypeStruct
    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(G, nch),
        in_specs=[
            pl.BlockSpec((1, R, D // 8, 8, 128), lambda g, c, ly, ix: (g, 0, 0, 0, 0)),
            pl.BlockSpec((1, R, 1, 128), lambda g, c, ly, ix: (g, 0, 0, 0)),
            pl.BlockSpec((1, 1, D, NT // 16, 16, 128), lambda g, c, ly, ix: (ly[0], ix[g], 0, c, 0, 0)),
            pl.BlockSpec((1, 1, NT, D // 16, 16, 128), lambda g, c, ly, ix: (ly[0], ix[g], c, 0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, R, D // 16, 16, 128), lambda g, c, ly, ix: (g, 0, 0, 0, 0)),
        scratch_shapes=[
            V((R, NT // 16, 16, 128), F),
            V((R8, 128), F),
            V((R8, 128), F),
            V((R8, 128), F),
            V((R8, 128), F),
            V((R, 8, 128), F),
            V((R, D // 16, 16, 128), F),
        ]
        + [V((R8, 128), F)] * 2
        + ([V((R, D // 16, 16, 128), F)] + [V((R8, 128), F)] * 4 + [V((R8, 128), I32)] if S > 1 else []),
    )
    ix = grp if last is None else jnp.concatenate([grp.astype(I32), last.astype(I32)])
    return pl.pallas_call(
        lambda ly, *a: _kernel(R, D, NT, S, scale, pl.num_programs(1), *a),
        grid_spec=spec,
        out_shape=SD((G, R, D // 16, 16, 128), B16),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=(24 + R * (D // 128)) << 20),
        interpret=interpret,
    )(jnp.asarray(layer, I32)[None], ix, q, qpos, kc, vc)


def places(nb, grp, pos, Q):
    """what write_kv needs to know about the positions pos [G, sl]; it is the same for every layer: the touched
    blocks of 16 keys as (cache group, group, block) [3 n], their number, and the first position of the slot of
    every lane [G, 1, 128]. nb: blocks in the cache"""
    G, sl = pos.shape
    kb = jnp.where(pos >= 0, pos >> 4, -1)
    if Q > 1:
        kb = jnp.concatenate([kb, jnp.where(pos >= 0, (pos + Q - 1) >> 4, -1)], 1)
    # c: number of touched blocks up to (group, block). e: the j-th touched one; if there is none, any block, which
    # stays unchanged
    c = jnp.cumsum(jnp.any(kb[:, :, None] == jnp.arange(nb), 1).reshape(-1).astype(I32))
    e = jnp.minimum(jnp.sum(c[None] <= jnp.arange(min(kb.size, G * nb))[:, None], 1), G * nb - 1).astype(I32)
    return (
        jnp.concatenate([grp.astype(I32)[e // nb], e // nb, e % nb]),
        jnp.maximum(c[-1], 1),
        jnp.repeat(pos, 128 // sl, axis=1).astype(I32)[:, None],
    )


def write_kv(kc, vc, k, v, layer, at, interpret=False):
    """write k [G, D, Q, 128], v [G, Q, D / 16, 16, 128] bf16 of the rows at positions pos[g, slot] + 0 .. Q - 1
    (negative: the slot is idle) in place. One grid step per touched block of 16 keys of a group; their number is
    known only at run time. at: places(..)"""
    Q, D = k.shape[2], k.shape[1]
    ix, steps, lp = at
    n = ix.shape[0] // 3

    def f(ly, ix, lp, kn, vn, kin, vin, kout, vout):
        b = ix[2 * n + pl.program_id(0)]
        p = lp[0]  # [1, 128]
        key = b * 16 + jax.lax.broadcasted_iota(I32, (16, 128), 0)
        hit = [key == p + r for r in range(Q)]
        for d in range(D):
            y = kin[0, 0, d, 0].astype(F)
            for r in range(Q):
                y = jnp.where(hit[r], kn[0, d, r : r + 1].astype(F), y)
            kout[0, 0, d, 0] = y.astype(B16)
        for i in range(16):
            h = [jnp.broadcast_to(p + r == b * 16 + i, (16, 128)) for r in range(Q)]
            for dp in range(D // 16):
                y = vin[0, 0, i, dp].astype(F)
                for r in range(Q):
                    y = jnp.where(h[r], vn[0, r, dp].astype(F), y)
                vout[0, 0, i, dp] = y.astype(B16)

    grp_, g_, b_ = (lambda j, ix, i=i: ix[i * n + j] for i in range(3))
    KS = pl.BlockSpec((1, 1, D, 1, 16, 128), lambda j, ly, ix: (ly[0], grp_(j, ix), 0, b_(j, ix), 0, 0))
    VS = pl.BlockSpec((1, 1, 16, D // 16, 16, 128), lambda j, ly, ix: (ly[0], grp_(j, ix), b_(j, ix), 0, 0, 0))
    SD = jax.ShapeDtypeStruct
    return pl.pallas_call(
        f,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(steps,),
            in_specs=[
                pl.BlockSpec((1, 1, 128), lambda j, ly, ix: (g_(j, ix), 0, 0)),
                pl.BlockSpec((1, D, Q, 128), lambda j, ly, ix: (g_(j, ix), 0, 0, 0)),
                pl.BlockSpec((1, Q, D // 16, 16, 128), lambda j, ly, ix: (g_(j, ix), 0, 0, 0, 0)),
                KS,
                VS,
            ],
            out_specs=[KS, VS],
        ),
        out_shape=[SD(kc.shape, kc.dtype), SD(vc.shape, vc.dtype)],
        input_output_aliases={5: 0, 6: 1},
        interpret=interpret,
    )(jnp.asarray(layer, I32)[None], ix, lp, k, v, kc, vc)


class _Shape:
    """how the slots and their rows lie in the lanes of G cache groups (see attend). S slots fit; B are in use. Free
    slots hold copies of the keys: slot b + i B has those of slot b. c copies share the Q rows of a unit, r rows
    each. a: query heads per lane"""

    def __init__(z, G, hk, gq, rep, B, Q):
        z.G, z.hk, z.a, z.rep, z.B, z.Q, z.sl, z.S = G, hk, gq // rep, rep, B, Q, 128 // hk, 128 // hk * G // rep
        assert z.a * rep == gq
        z.f = z.S // B
        z.c = min(z.f, Q)
        z.r = -(-Q // z.c)

    def pad(z, x, fill):
        """fill up to S slots"""
        return (
            x
            if x.shape[0] == z.S
            else jnp.concatenate([x, jnp.full((z.S - x.shape[0],) + x.shape[1:], fill, x.dtype)])
        )

    def copies(z, x, fill):
        """one entry per slot -> S entries, the free slots as copies"""
        return z.pad(x if z.f == 1 else jnp.concatenate([x] * z.f), fill)

    def deal(z, x):
        """[B, Q, ..] -> [B c, r, ..]: copy i gets the rows i, i + c, i + 2 c ..; missing ones repeat the last row"""
        x = x if z.r * z.c == z.Q else jnp.concatenate([x] + [x[:, -1:]] * (z.r * z.c - z.Q), 1)
        return (
            x
            if z.c == 1
            else jnp.moveaxis(x.reshape((z.B, z.r, z.c) + x.shape[2:]), 2, 0).reshape((z.B * z.c, z.r) + x.shape[2:])
        )


def plan(nb, grp, pos, Q, hk, gq, rep=1, tab=None, write=True):
    """the part of attend() that depends only on the positions, so it is the same for every layer. nb: blocks of 16
    keys in the cache"""
    z = _Shape(grp.shape[0], hk, gq, rep, pos.shape[0] if tab is None else tab.shape[1], Q)
    U = pos.shape[0]
    out = []
    for j in range(1 if tab is None else tab.shape[0]):
        p = pos if tab is None else jnp.where(tab[j] < U, pos[jnp.minimum(tab[j], U - 1)], -1000)  # [B]
        n = z.pad(z.deal((jnp.maximum(p, 0)[:, None] + jnp.arange(Q)).astype(I32)), 0)  # [S, r]
        idle = z.pad(jnp.tile(p, z.c), -1000) < 0
        qpos = jnp.tile(
            jnp.repeat(n.T.reshape(z.r, z.G, z.S // z.G).transpose(1, 0, 2), rep * hk, axis=2), (1, z.a, 1)
        )[:, :, None]
        last = jnp.max(jnp.where(idle, 0 if tab is None else -1, jnp.max(n, 1)).reshape(z.G, -1), 1)
        out.append(
            (
                (qpos, jnp.concatenate([grp.astype(I32), last.astype(I32)])),
                places(nb, grp, jnp.repeat(z.copies(p, -1000), rep).reshape(z.G, z.sl), Q) if write else (),
            )
        )
    r = {"rows": jax.tree.map(lambda *x: jnp.stack(x), *out)}
    if tab is not None:
        hit = tab.reshape(-1)[None] == jnp.arange(U)[:, None]  # place of unit u
        r.update(tab=tab, ts=z.copies(tab.T, U).T, has=jnp.any(hit, 1)[:, None, None], at=jnp.argmax(hit, 1))
    return r


def attend(q, k, v, kc, vc, layer, grp, pos, nch, scale, rep=1, tab=None, interpret=False, gq=4, plan_=None):
    """the attention of one layer, with its cache writes.

    q [U Q, gq hk, D] fp32 and k, v [U Q, hk, D] bf16 of U units of Q consecutive tokens -> output [U Q, gq hk D]
    bf16, caches. k None: read only (the queries of a draft against the keys of the target).
    grp [G]  the cache groups of this step
    rep      lane sets per slot (1, 2 or 4). Each has gq / rep of the query heads of a kv head and a copy of the
             keys
    tab      None: unit u is slot u at positions pos[u] + 0 .. Q - 1 (negative: idle; slots from U on are empty).
             Otherwise tab [J, B] is the unit of slot b in row block j (U: none), and pos[u] is a multiple of Q =
             16. A slot can then bring up to J units in one step
    plan_    plan(..) of this step; None: computed here
    If the B slots leave room, the free slots hold copies of the keys and share the rows of a unit.
    """
    read_only = k is None
    hk, D = q.shape[1] // gq, q.shape[2]
    U = pos.shape[0]
    Q = q.shape[0] // U
    z = _Shape(grp.shape[0], hk, gq, rep, U if tab is None else tab.shape[1], Q)
    G, S, B, r, c, a = z.G, z.S, z.B, z.r, z.c, z.a
    pn = plan_ or plan(kc.shape[3], grp, pos, Q, hk, gq, rep, tab, not read_only)
    q = q.reshape(U, Q, hk, a, rep, D)
    if not read_only:
        k, v = k.reshape(U, Q, hk, D), v.reshape(U, Q, hk, D)

    def new(k, v, at, kc, vc):
        """write the keys and values of one unit per slot ([S, Q, hk, D])"""
        f = lambda x: jnp.repeat(x.reshape(G, S // G, 1, Q, hk, D), rep, axis=2)  # [G, S / G, rep, Q, hk, D]
        kn = f(k).transpose(0, 5, 3, 1, 2, 4).reshape(G, D, Q, 128)
        vn = f(v).transpose(0, 3, 5, 1, 2, 4).reshape(G, Q, D // 16, 16, 128)
        return write_kv(kc, vc, kn, vn, layer, at, interpret)

    def read(q, rows, kc, vc):
        """attention output [B, Q, gq hk D] of one unit per slot ([B, Q, hk, a, rep, D])"""
        qr = (
            z.pad(z.deal(q), 0)
            .reshape(G, S // G, r, hk, a, rep, D)
            .transpose(0, 4, 2, 6, 1, 5, 3)
            .reshape(G, a * r, D // 8, 8, 128)
        )
        o = segments(qr, rows[0], kc, vc, layer, rows[1], scale, nch, None, interpret)  # [G, a r, D / 16, 16, 128]
        o = o.reshape(G, a, r, D, S // G, rep, hk).transpose(0, 4, 2, 6, 1, 5, 3).reshape(S, r, gq * hk * D)[: B * c]
        return o if c == 1 else jnp.moveaxis(o.reshape(c, B, r, -1), 0, 2).reshape(B, r * c, -1)[:, :Q]

    row = lambda j: jax.tree.map(lambda x: x[j], pn["rows"])
    if tab is None:
        rows, at = row(0)
        if not read_only:
            kc, vc = new(z.copies(k, 0), z.copies(v, 0), at, kc, vc)
        return read(q, rows, kc, vc).reshape(U * Q, gq * hk * D), kc, vc
    pick = lambda x, t: jnp.where((t < U).reshape(-1, *[1] * (x.ndim - 1)), x[jnp.minimum(t, U - 1)], 0)
    kc, vc = jax.lax.fori_loop(
        0, tab.shape[0], lambda j, c: new(pick(k, pn["ts"][j]), pick(v, pn["ts"][j]), row(j)[1], *c), (kc, vc)
    )
    out = jax.lax.map(
        lambda j: read(pick(q, tab[j]), row(j)[0], kc, vc), jnp.arange(tab.shape[0])
    )  # [J, B, Q, gq hk D]
    out = jnp.where(pn["has"], out.reshape(-1, Q, gq * hk * D)[pn["at"]], jnp.zeros((), B16))  # idle units: zero
    return out.reshape(U * Q, gq * hk * D), kc, vc
