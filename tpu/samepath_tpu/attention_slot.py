"""The canonical attention of SamePath XV with one cache row per request slot, for one chip and few slots
(qwen3.rep() == 0). Same chains in the same order as xvjax/attn.py: segments of 512 keys, tiles of 64 keys.

Cache layouts: K [B, D, HK, L] (one register = 8 kv heads x 128 keys at one dimension d), V [B, L, HK, D] (8 kv
heads x D at one key). One grid step = one group of requests and 128 keys (two tiles). The kernel returns the chains
of every segment (acc, l, m). merge() does the division, the log2 and the left-to-right merge of the segments
outside the kernel.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from samepath_tpu import fmath as fm, fmath_ext

F = jnp.float32
I32 = jnp.int32
f_ = np.float32
NEG = f_(-np.inf)
_b = fm._b


def _lane(j):
    """lane of row j (< 16) of an interleaved group after _tile_max: bits 0 .. 3 of j -> lane bits 5 .. 2"""
    return 32 * (j & 1) + 16 * (j >> 1 & 1) + 8 * (j >> 2 & 1) + 4 * (j >> 3 & 1)


def _lanes(R, GB, BB):
    """lane of row n = b R + r in the per-step vectors (tile maxima, alphas); the loop pass r // GB adds 0 .. 3"""
    return [_lane((n // R) * GB + n % R % GB) + n % R // GB for n in range(BB * R)]


def _tile_max(xs, lane):
    """xs: up to 16 score vectors of two tiles of 64 keys each -> one vector whose lane _lane(j) + 64 t holds the
    maximum of tile t of row j. Every level folds two rows into one vector."""
    rl = lambda x, k: pltpu.roll(x, k % 128, 1)
    s = 32
    while s:
        up = (lane & s) != 0
        if len(xs) > 1:
            if len(xs) % 2:
                xs = xs + [xs[-1]]
            xs = [
                jnp.maximum(jnp.where(up, rl(b, s), a), jnp.where(up, b, rl(a, -s)))
                for a, b in zip(xs[::2], xs[1::2])
            ]
        else:
            xs = [jnp.maximum(xs[0], rl(xs[0], -s))]  # valid for the lanes whose bit s and lower bits are 0
        s //= 2
    assert len(xs) == 1
    return xs[0]


def _kernel(BB, R, HK, D, scale, GB, nch, ix, qpos, q, *rest):
    """one grid step: BB requests (their chains are independent and interleaved), R = 4 Q query rows per kv head, GB
    rows of each request per inner iteration. nch = chunks of 128 keys visited per request. Row b R + r uses lane
    _lanes()[b R + r] of mm."""
    ks, vs, (oa, ol, om, qb, sc, mm, l, acc) = rest[:BB], rest[BB : 2 * BB], rest[2 * BB :]
    c = pl.program_id(1)
    cs = c % 4  # chunk within the segment
    lane = jax.lax.broadcasted_iota(I32, (HK, 128), 1)
    t0 = lane < 64
    full = lambda x: jnp.broadcast_to(x, (HK, 128))
    its = R // GB

    @pl.when(c == 0)
    def _():
        def per(n, _):
            qr = q[n // R, n % R]
            for d in range(D):
                qb[d, n] = full(qr[:, d : d + 1])
            return 0

        jax.lax.fori_loop(0, BB * R, per, 0)

    @pl.when(cs == 0)
    def _():
        mm[...] = jnp.full((HK, 128), NEG)
        l[...] = jnp.zeros((BB * R, HK, 128), F)
        acc[...] = jnp.zeros((BB * R, HK, D), F)

    # a chunk past the last visible key of all requests would only multiply by exp2(0) = 1 and add zeros: skipped
    last = functools.reduce(jnp.maximum, [qpos[b, 0, R - 1] for b in range(BB)])

    @pl.when(c * 128 <= last)
    def _():
        _chunk(BB, R, HK, D, scale, GB, c, lane, t0, full, its, qpos, ks, vs, qb, sc, mm, l, acc)

    @pl.when((cs == 3) | (c == nch - 1))
    def _():
        oa[...] = acc[...].reshape(BB, 1, R, HK, D)
        ol[...] = l[...].reshape(BB, 1, R, HK, 128)
        om[...] = jnp.broadcast_to(mm[...], (BB, 1, HK, 128))


def _chunk(BB, R, HK, D, scale, GB, c, lane, t0, full, its, qpos, ks, vs, qb, sc, mm, l, acc):
    """two tiles of 64 keys for all rows of the step"""
    rows = lambda g: [(b, g * GB + i) for b in range(BB) for i in range(GB)]

    # scores: the chain over d, the mask, and the maxima of tile 0 (in the lane of the row) and of tile 1 (in that
    # lane + 64)
    def score(g, mx):
        rs = rows(g)
        s = [jnp.zeros((HK, 128), F) for _ in rs]
        for d in range(D):
            kd = [k[0, 0, d].astype(F) for k in ks]
            s = [s[i] + qb[d, b * R + r] * kd[b] for i, (b, r) in enumerate(rs)]
        for i, (b, r) in enumerate(rs):
            s[i] = jnp.where(lane + c * 128 <= qpos[b, 0, r], _b(s[i] * f_(scale)), NEG)
            sc[b * R + r] = s[i]
        t = _tile_max(s, lane)
        return t if its == 1 else jnp.where((lane & 3) == g, pltpu.roll(t, g, 1), mx)

    mx = score(0, None) if its == 1 else jax.lax.fori_loop(0, its, score, jnp.full((HK, 128), NEG))
    m0 = jnp.maximum(mm[...], mx)
    m1 = jnp.maximum(m0, pltpu.roll(mx, 64, 1))
    u0 = jnp.where(m0 == NEG, f_(0), m0)
    u1 = jnp.where(m1 == NEG, f_(0), m1)
    al0 = fm.exp2(_b(mm[...] - u0))
    al1 = fm.exp2(_b(m0 - u1))
    mm[...] = m1
    LN = _lanes(R, GB, BB)

    def lanes(x, b, r, g):
        """x at the lane of row (b, r) of pass g, over all lanes"""
        n = LN[b * R + r]
        return (
            full(x[:, n : n + 1])
            if its == 1
            else full(jnp.max(jnp.where(lane == n + g, x, NEG), axis=1, keepdims=True))
        )

    def pv(g, _):
        rs = rows(g)
        P, L_, A, Y = [], [], [], []
        for j, (b, r) in enumerate(rs):
            n, i = b * R + r, j % GB
            P.append(fm.exp2_bf16(_b(sc[n] - jnp.where(t0, lanes(u0, b, i, g), lanes(u1, b, i, g)))))
            a0 = lanes(al0, b, i, g)
            Y.append(lanes(al1, b, i, g))
            L_.append(_b(l[n] * a0))
            A.append(_b(acc[n] * a0))
        for i in range(128):
            if i == 64:
                L_ = [_b(x * y) for x, y in zip(L_, Y)]
                A = [_b(x * y) for x, y in zip(A, Y)]
            vi = [v[0, 0, i].astype(F) for v in vs]
            for j, (b, _r) in enumerate(rs):
                pi = full(P[j][:, i : i + 1])
                L_[j] = _b(L_[j] + pi)
                A[j] = _b(A[j] + pi * vi[b])
        for j, (b, r) in enumerate(rs):
            l[b * R + r] = L_[j]
            acc[b * R + r] = A[j]
        return 0

    pv(0, 0) if its == 1 else jax.lax.fori_loop(0, its, pv, 0)


def segments(q, qpos, kc, vc, layer, slot, qk_scale, nch, GB=4, BB=1, interpret=False):
    """the chains of every segment for g groups of query rows.

    q [g, R, HK, D] fp32, qpos [g, R] int32 (last visible key of each row), slot [g] int32 (cache row of each
    group), kc [layers, slots, D, HK, L] and vc [layers, slots, L, HK, D] bf16, nch = chunks of 128 keys to visit
    (traced) -> acc [g, S, R, HK, D], l [g, S, R, HK, 128] (all lanes equal), m [g, S, HK, R]
    """
    B, R, HK, D = q.shape
    L = vc.shape[2]
    S = -(-L // 512)
    SD = jax.ShapeDtypeStruct
    assert B % BB == 0 and R % GB == 0 and BB * GB <= 16 and R // GB <= 4
    f = functools.partial(_kernel, BB, R, HK, D, qk_scale, GB)
    V = pltpu.VMEM
    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(B // BB, nch),
        in_specs=[
            pl.BlockSpec((BB, 1, R), lambda b, c, ix: (b, 0, 0), memory_space=pltpu.SMEM),
            pl.BlockSpec((BB, R, HK, D), lambda b, c, ix: (b, 0, 0, 0)),
        ]
        + [
            pl.BlockSpec(
                (1, 1, D, HK, 128), functools.partial(lambda i, b, c, ix: (ix[0], ix[1 + b * BB + i], 0, 0, c), i)
            )
            for i in range(BB)
        ]
        + [
            pl.BlockSpec(
                (1, 1, 128, HK, D), functools.partial(lambda i, b, c, ix: (ix[0], ix[1 + b * BB + i], c, 0, 0), i)
            )
            for i in range(BB)
        ],
        out_specs=[
            pl.BlockSpec((BB, 1, R, HK, D), lambda b, c, ix: (b, c // 4, 0, 0, 0)),
            pl.BlockSpec((BB, 1, R, HK, 128), lambda b, c, ix: (b, c // 4, 0, 0, 0)),
            pl.BlockSpec((BB, 1, HK, 128), lambda b, c, ix: (b, c // 4, 0, 0)),
        ],
        scratch_shapes=[
            V((D, BB * R, HK, 128), F),
            V((BB * R, HK, 128), F),
            V((HK, 128), F),
            V((BB * R, HK, 128), F),
            V((BB * R, HK, D), F),
        ],
    )
    ix = jnp.concatenate([jnp.asarray(layer, I32)[None], slot.astype(I32)])
    a, l, m = pl.pallas_call(
        lambda *a: f(pl.num_programs(1), *a),
        grid_spec=spec,
        out_shape=[SD((B, S, R, HK, D), F), SD((B, S, R, HK, 128), F), SD((B, S, HK, 128), F)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=max(32, BB * R * 3 // 4) << 20),
        interpret=interpret,
    )(ix, qpos[:, None], q, *[kc] * BB, *[vc] * BB)
    LN = np.array(_lanes(R, GB, BB)).reshape(BB, R)
    m = jnp.stack([m[b::BB][..., LN[b]] for b in range(BB)], 1).reshape(B, S, HK, R)
    return a, l, m


def write_kv(kc, vc, k, v, layer, slot, pos, aligned=False, interpret=False):
    """write k, v [g, Q, HK, D] bf16 of the rows at positions pos[g] .. pos[g] + Q - 1 into cache row slot[g], in
    place (input and output are aliased). K needs a read-modify-write of the blocks of 128 keys that hold the rows.

    aligned False: up to two blocks per group. If the rows lie in one block, the second is its neighbour, so no
    block is touched twice. The groups must have distinct slots. aligned True: every group lies inside one block,
    and groups of the same (slot, block) are consecutive, so the block stays in VMEM and is extended in place.
    """
    G, Q, HK, D = k.shape
    nb = kc.shape[-1] // 128
    c0 = pos // 128
    c1 = jnp.where(c0 + 1 < nb, c0 + 1, c0 - 1)
    two = 1 if Q == 1 or aligned else 2
    ly = jnp.asarray(layer, I32)[None]
    ix = jnp.concatenate([ly, slot.astype(I32), pos.astype(I32), c0.astype(I32), c1.astype(I32)])

    vr = Q if aligned else 1  # V rows per block
    n2 = two if aligned else max(two, Q)

    def f(ix, knew, vnew, kin, vin, kout, vout):
        g, j = pl.program_id(0), pl.program_id(1)

        @pl.when(j < Q // vr)
        def _():
            vout[...] = vnew[...].reshape(1, 1, vr, HK, D)

        @pl.when(j < two)
        def _():
            c = ix[1 + 2 * G + jnp.minimum(j, two - 1) * G + g]
            lane = jax.lax.broadcasted_iota(I32, (HK, 128), 1) + c * 128
            hit = [lane == ix[1 + G + g] + r for r in range(Q)]
            nw = [knew[0, r].astype(F) for r in range(Q)]
            if aligned:
                p = jnp.maximum(g - 1, 0)

                @pl.when((g == 0) | (ix[1 + p] != ix[1 + g]) | (ix[1 + 2 * G + p] != c))
                def _():
                    kout[...] = kin[...]

            for d in range(D):
                y = (kout if aligned else kin)[0, 0, d].astype(F)
                for r in range(Q):
                    y = jnp.where(hit[r], jnp.broadcast_to(nw[r][:, d : d + 1], (HK, 128)), y)
                kout[0, 0, d] = y.astype(jnp.bfloat16)

    kb = lambda g, j, ix: (ix[0], ix[1 + g], 0, 0, ix[1 + 2 * G + jnp.minimum(j, two - 1) * G + g])
    vb = lambda g, j, ix: (ix[0], ix[1 + g], ix[1 + G + g] // vr + jnp.minimum(j, Q // vr - 1), 0, 0)
    KS, VS = pl.BlockSpec((1, 1, D, HK, 128), kb), pl.BlockSpec((1, 1, vr, HK, D), vb)
    SD = jax.ShapeDtypeStruct
    return pl.pallas_call(
        f,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(G, n2),
            in_specs=[
                pl.BlockSpec((1, Q, HK, D), lambda g, j, ix: (g, 0, 0, 0)),
                pl.BlockSpec((1, vr, HK, D), lambda g, j, ix: (g, jnp.minimum(j, Q // vr - 1), 0, 0)),
                KS,
                VS,
            ],
            out_specs=[KS, VS],
        ),
        out_shape=[SD(kc.shape, kc.dtype), SD(vc.shape, vc.dtype)],
        input_output_aliases={3: 0, 4: 1},
        interpret=interpret,
    )(ix, k, v, kc, vc)


def merge(acc, l, m, qpos):
    """the results of segments() -> attention output [B, R, HK, D] fp32"""
    return merge_segments(acc, l[..., :1], m.transpose(0, 1, 3, 2)[..., None], qpos[:, :, None, None])


def merge_segments(acc, l, m, qpos):
    """segment chains [B, S, ...], with l and m broadcastable to acc and qpos to acc[:, 0] -> output. Per segment:
    o_j = acc / l and lse = m + log2(l); then the segments are merged from left to right"""
    S = acc.shape[1]

    def step(j, st):
        a, s, e = st
        has = qpos >= j * 512
        lx = jnp.where(has, l[:, j], f_(1.0))
        mx = jnp.where(has, m[:, j], f_(0.0))
        o = fmath_ext.div(jnp.where(has, acc[:, j], f_(0.0)), lx)
        lse = _b(mx + fmath_ext.log2(lx))
        n = jnp.maximum(e, lse)
        old = fm.exp2(_b(e - n))
        w = fm.exp2(_b(lse - n))
        a2 = _b(_b(a * old) + _b(w * o))
        s2 = _b(_b(s * old) + w)
        return jnp.where(has, a2, a), jnp.where(has, s2, s), jnp.where(has, n, e)

    def many(_):
        z = jnp.zeros(l[:, 0].shape, F)
        st = (jnp.zeros(acc[:, 0].shape, F), z, jnp.full(z.shape, NEG))
        for j in range(S):
            st = step(j, st)
        return fmath_ext.div(st[0], st[1])

    # one segment everywhere: the merge weights are exp2(0) = 1 and the last division is by 1, so the output is the
    # first quotient
    one = lambda _: fmath_ext.div(acc[:, 0], l[:, 0])
    return jax.lax.cond(jnp.any(qpos >= 512), many, one, None) if S > 1 else one(None)
