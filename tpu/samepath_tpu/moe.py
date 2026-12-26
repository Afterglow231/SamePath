"""The experts of Gemma 4 on one chip of four: this chip computes cell c of every expert (intermediate columns c 704
/ 4 and up).

The (token, expert) pairs are grouped by expert into units of m rows, and one kernel step does a whole unit: the
gate / up product to bf16, gelu_erf(gate) * up to bf16, its digits, and the down product, which stays in fp32.
Consecutive units of one expert keep its weights in VMEM. The rows y_k of all pairs stay in VMEM as well. The last
grid step adds w_k y_k in fp32 in rank order k = 0 .. 7 and rounds the cell to bf16. The caller adds the four cells.

Packed weights of one expert: gate / up has K = 2816 (22 blocks) and 352 output columns in the order gate 0:128, up
0:128, gate 128:176, up 128:176. down has K = 176 (block a of 128 columns, block b of 48) and 2816 output columns,
stored without the zeros of block b (pack_down).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from samepath_tpu import fmath as fm, gemm, gemma4_ops

F, I32, I8, B16 = jnp.float32, jnp.int32, jnp.int8, jnp.bfloat16
_b = fm._b
E = 128  # experts


def units(T, m, k=8):
    """the largest number of units that T tokens can need: the sum of ceil(n / m) over the experts"""
    P = T * k
    return min(P, (P + (m - 1) * min(E, P)) // m)


def group(ids, m, M=None):
    """group the pairs by expert. ids [T, k] ->
    tab [U, m]    token | place << 12 of every row, with place = rank M + token (idle rows: token 0, place k M)
    expert [U]    the expert of every unit
    units         their number
    place [T, k]  of every pair in the U m rows
    Every line is one fused operation; there is no cumulative sum, gather or scatter."""
    T, k = ids.shape
    U, P, M = units(T, m, k), T * k, M or T
    l = m.bit_length() - 1
    assert m == 1 << l
    e, p, ar = (
        ids.reshape(-1).astype(I32),
        np.arange(P, dtype=np.int32),
        lambda n: np.arange(n, dtype=np.int32)[:, None],
    )
    # rank of the pair within its expert
    r = jnp.sum((e[:, None] == e[None]) & (p[None] < p[:, None]), 1, dtype=I32)
    first = (r & (m - 1)) == 0
    un = jnp.sum(first[None] & (e[None] < e[:, None]), 1, dtype=I32) + (
        r >> l
    )  # units of smaller experts, then its own
    at = (un << l) + (r & (m - 1))
    # token | place << 12 of a pair, minus the value of an idle row
    val = (((ar(k).T * M + ar(T)) << 12) | ar(T)).reshape(-1) - (k * M << 12)
    tab = (k * M << 12) + jnp.sum(jnp.where(at[None] == ar(U * m), val[None], 0), 1, dtype=I32)
    ue = jnp.sum(jnp.where(first[None] & (un[None] == ar(U)), e[None], 0), 1, dtype=I32)
    return tab.reshape(U, m), ue, jnp.sum(first, dtype=I32), at.reshape(T, k)


def pack_down(X):
    """gemm.pack of a down matrix (K = 176 + zeros, N = 2816, any leading axes) in a denser form:
    q [N, 256]     P1 | mid of block a
    r [N, 128]     P1 (48) | mid (48) | zeros of block b
    f [1536, 128]  the codes; tile t of 256 columns is row block t // 2, from bit 4 (t % 2) on
    sb             unchanged"""
    p, f, N = X["p"], X["f"], X["p"].shape[-2]
    a, b = p[..., 0, :, :], p[..., 1, :, :]
    t = N // 256
    f = (
        jnp.concatenate([f[..., 0, :, :], jnp.zeros(f.shape[:-3] + (256 * (t % 2), 128), I8)], -2)
        .reshape(f.shape[:-3] + (-1, 2, 256, 128))
        .astype(jnp.uint8)
    )
    f = (f[..., 0, :, :] | (f[..., 1, :, :] << 4)).reshape(f.shape[:-4] + (-1, 128))
    return {
        "q": a,
        "r": jnp.concatenate([b[..., :48], b[..., 128:176], jnp.zeros(b.shape[:-1] + (32,), I8)], -1),
        "f": jax.lax.bitcast_convert_type(f, I8),
        "sb": X["sb"],
    }


def _store_digits(j, x, m, L1, L2, sa, L1b=None):
    """the digit rows (gemm.x_digits3) of one block x [m, 128] fp32. L1b: the rows of block b of the down product,
    48 columns per digit"""
    mx = jnp.max(jnp.abs(x), axis=1, keepdims=True)
    e = jnp.where(mx > 0, ((pltpu.bitcast(mx, I32) >> 23) & 0xFF) - 127, 0)
    p2 = lambda k: pltpu.bitcast((k + 127) << 23, F)
    v = ((x * p2(21 - e)).astype(I32) + 0x808080) ^ 0x808080
    h, md, lo = ((v << 8) >> 24).astype(I8), ((v << 16) >> 24).astype(I8), ((v << 24) >> 24).astype(I8)
    z = jnp.zeros((m, 128), I8)
    for t, (a, b) in enumerate(((h, z), (md, h), (lo, md), (z, lo))):
        if L1b is not None:
            L1b[t * m : (t + 1) * m] = jnp.concatenate([a[:, :48], b[:, :48], z[:, :32]], axis=1)
            continue
        L1[j, t * m : (t + 1) * m, :128] = a
        L1[j, t * m : (t + 1) * m, 128:] = b
    o = j % 2
    for t, a in enumerate((h, md)):
        L2[j // 2, (2 * o + t) * m : (2 * o + t + 1) * m, 128 * o : 128 * (o + 1)] = a
        L2[j // 2, (2 * o + t) * m : (2 * o + t + 1) * m, 128 * (1 - o) : 128 * (2 - o)] = z
    sa[j] = p2(e - 17)


def _down(m, N2, cc, L1a, L1b, L2, sa, q, r, f, sb, out):
    """gemm.accumulate for the two K blocks of the down product in the layout of pack_down"""
    dn = (((1,), (1,)), ((), ()))
    dot = lambda a, b: jax.lax.dot_general(a, b, dn, preferred_element_type=I32)
    word = lambda a: pltpu.bitcast(a, I32)
    for n0 in range(0, N2, cc):
        c, t = slice(n0, n0 + cc), n0 // 256
        o = n0 % 256
        code = word(f[0, 0, t // 2 * 256 + o : t // 2 * 256 + o + cc])
        mask = lambda k: ((code >> (4 * (t % 2) + 2 * k)) & 0x03030303) * 0x55
        pa, pb = word(q[0, 0, c, 0:128]), word(r[0, 0, c])
        la, lb = pa & mask(0), pb & mask(1)
        o2 = dot(L2[0], jnp.concatenate([pltpu.bitcast(la, I8), pltpu.bitcast(lb, I8)], axis=1))
        for i, o1 in enumerate(
            (
                lambda: dot(L1a[0], jnp.concatenate([pltpu.bitcast(pa ^ la, I8), q[0, 0, c, 128:256]], axis=1)),
                lambda: dot(L1b[...], pltpu.bitcast(pb ^ lb, I8)),
            )
        ):
            y = o1()
            for e in range(0, m, 8):
                a, b = (
                    (lambda k: y[k * m + e : k * m + e + 8]),
                    (lambda k: o2[(2 * i + k) * m + e : (2 * i + k) * m + e + 8]),
                )
                out[0, e : e + 8, c] = out[0, e : e + 8, c] + gemm.term(
                    a(0), a(1), a(2) + b(0), a(3) + b(1), sa[i, e : e + 8] * sb[0, 0, 0, i : i + 1, c]
                )


def _kernel(
    m,
    NB,
    N1,
    N2,
    M,
    T,
    k,
    cc,
    ly,
    nu,
    ue,
    tab,
    x,
    w,
    w1,
    f1,
    s1,
    q,
    r,
    f2,
    s2,
    out,
    L1,
    L2,
    sa,
    acc,
    act,
    L1d,
    L1e,
    L2d,
    sad,
    xs,
    y,
    Y,
):
    """one unit per grid step; the grid has exactly the units in use (a run-time number). tab [1, 1, m]: token |
    place << 12 of every row. Y holds the rows of all pairs of this call, one per (rank, token), and the last grid
    step adds them up. The arguments after out are scratch"""
    u = pl.program_id(0)
    if T < M:  # rows without a token: zero

        @pl.when(u == 0)
        def _():
            for j in range(k):
                Y[(j + 1) * M - 8 : (j + 1) * M] = jnp.zeros((8, N2), F)

    ld = lambda w, f, s: (
        lambda j, c, t: w[0, 0, j, c, t],
        lambda j, c: f[0, 0, j, c],
        lambda j, t, c: s[0, 0, j, t : t + 1, c],
    )
    for i in range(m):
        xs[i : i + 1] = x[pl.ds(tab[0, 0, i] & 4095, 1), :]
    for j in range(NB):
        _store_digits(j, xs[:, j * 128 : (j + 1) * 128], m, L1, L2, sa)
    acc[...] = jnp.zeros((m, N1), F)
    gemm.accumulate(m, N1, cc, 8, NB, L1, L2, sa, *ld(w1, f1, s1), acc)
    z = lambda a, n: gemm.to_bf16_bits(acc[:, a : a + n])
    h = N1 // 2 - 128  # columns of the second, partial block: 48 of gate, then 48 of up
    act[:, :128] = gemm.to_bf16_bits(_b(gemma4_ops.gelu_erf(z(0, 128)) * z(128, 128)))
    act[:, 128:] = jnp.zeros((m, 128), F)
    act[:, 128 : 128 + h] = gemm.to_bf16_bits(_b(gemma4_ops.gelu_erf(z(256, h)) * z(256 + h, h)))
    _store_digits(0, act[:, :128], m, L1d, L2d, sad)
    _store_digits(1, act[:, 128:], m, None, L2d, sad, L1e)
    y[0] = jnp.zeros((m, N2), F)
    _down(m, N2, cc or 256, L1d, L1e, L2d, sad, q, r, f2, s2, y)
    for i in range(m):
        Y[pl.ds(tab[0, 0, i] >> 12, 1), :] = y[0, i : i + 1, :]

    @pl.when(u == nu[0] - 1)
    def _():
        for t in range(0, M, 8):
            a = jnp.zeros((8, N2), F)
            for j in range(k):
                a = _b(a + _b(w[t : t + 8, j : j + 1] * Y[j * M + t : j * M + t + 8, :]))
            out[t : t + 8] = gemm.to_bf16_bits(a).astype(B16)


def experts(x, w, ids, X1, X2, layer, m=8, cc=256, interpret=False):
    """x [M, 2816] bf16-valued (M >= T, a multiple of 8), routing weights w [T or M, k] fp32, experts ids [T, k] ->
    this chip's cell [M, 2816] bf16 (rows from T on: zero). X1, X2: packed weights with leading axes [layers, 128].
    m: rows per unit (never changes a bit)"""
    T, k = ids.shape
    M = x.shape[0]
    assert M % 8 == 0 and M - 8 < T <= M < 4096
    tab, ue, nu, _ = group(ids, m, M)
    ly = jnp.asarray(layer, I32)[None]
    NB, N1, N2 = X1["p"].shape[2], X1["p"].shape[3], X2["q"].shape[2]
    assert NB % 2 == 0 and N2 % 256 == 0
    Ws = [X1[t] for t in ("p", "f", "sb")] + [X2[t] for t in ("q", "r", "f", "sb")]
    V = pltpu.VMEM
    blk = lambda a: pl.BlockSpec((1, 1) + a.shape[2:], lambda u, ly, un, ue: (ly[0], ue[u]) + (0,) * (a.ndim - 2))
    whole = lambda *s: pl.BlockSpec(s, lambda u, *_: (0, 0))
    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(nu,),
        in_specs=[
            pl.BlockSpec((1, 1, m), lambda u, *_: (u, 0, 0), memory_space=pltpu.SMEM),
            whole(M, x.shape[1]),
            whole(M, k),
        ]
        + [blk(X) for X in Ws],
        out_specs=whole(M, N2),
        scratch_shapes=[
            V((NB, 4 * m, 256), I8),
            V((NB // 2, 4 * m, 256), I8),
            V((NB, m, 1), F),
            V((m, N1), F),
            V((m, 256), F),
            V((1, 4 * m, 256), I8),
            V((4 * m, 128), I8),
            V((1, 4 * m, 256), I8),
            V((2, m, 1), F),
            V((m, x.shape[1]), F),
            V((1, m, N2), F),
            V((k * M + 8, N2), F),
        ],
    )
    y = pl.pallas_call(
        functools.partial(_kernel, m, NB, N1, N2, M, T, k, cc),
        grid_spec=spec,
        out_shape=jax.ShapeDtypeStruct((M, N2), B16),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 << 20),
        interpret=interpret,
    )(
        ly,
        nu[None],
        ue,
        tab[:, None],
        x.astype(F),
        w if w.shape[0] == M else jnp.concatenate([w, jnp.zeros((M - T, k), F)]),
        *Ws,
    )
    return y


def shapes(n):
    """abstract packed weights of n layers"""
    S = lambda *s, t=I8: jax.ShapeDtypeStruct((n, E) + s, t)
    return {"p": S(22, 352, 256), "f": S(6, 352, 128), "sb": S(6, 4, 384, t=F)}, {
        "q": S(2816, 256),
        "r": S(2816, 128),
        "f": S(1536, 128),
        "sb": S(1, 4, 2816, t=F),
    }
