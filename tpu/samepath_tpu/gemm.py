"""The matrix product of SamePath XV as one Pallas kernel for TPU v6e: y = x W^T with the integers, the roundings
and the order of xvjax/bal8.py. Read that file first; it is the short version. Nothing of size [NB, M, N] leaves
VMEM here.

The arithmetic
  x and W are cut into K blocks of 128 input columns. Every block of a row gets one exponent e, and a value v
  becomes the integer q = trunc(v 2^(21 - e)) = hi 2^16 + mid 2^8 + lo with three signed bytes. The block sum S is
  the integer sum of the digit products without lo x lo. With the digits of x and w (xh is the hi digit of x):
    hh = xh wh,  b = xh wm + xm wh,  c = xl wh + xm wm + xh wl,  d = xl wm + xm wl
    S / 2^8 = hh 2^24 + b 2^16 + c 2^8 + d
  S is converted to fp32 with one rounding, scaled by 2^(ea + eb - 42), and added to the accumulator in block order.

Packed weights, 2.25 bytes per weight (pack)
  p  int8 [NB, N, 256]      P1 | mid of every K block
  f  int8 [NB / 4, N, 128]  one 2-bit code per element and block
  sb fp32 [NB / 4, 4, N]    the scale 2^(eb - 17) of every block
  hi and lo share the byte P1, because a bf16 value with lo != 0 has hi = 0 (code 3, P1 = lo). The only exception is
  q = 32640 (code 2, hi = 1, lo = -128, P1 = 81h). With mask = code * 55h: lo = P1 & mask, hi = P1 ^ lo, on packed
  32-bit words.

Digit rows of x, for matrix-unit products over 256 columns
  L1: (xh, 0) (xm, xh) (xl, xm) (0, xl) times (hi | mid) of one block give hh, b, xl wh + xm wm and xl wm
  L2: (xh, 0) (xm, 0) and (0, xh) (0, xm) times (lo of one block | lo of the next block) give xh wl and xm wl of
      both blocks
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F = jnp.float32
I32 = jnp.int32
I8 = jnp.int8
bc = jax.lax.bitcast_convert_type


def pow2(k):
    """2^k for int32 k in [-126, 127]"""
    return bc((k + 127) << 23, F)


def _digits(x):
    """[N, NB, 128] bf16 -> the digits hi, mid, lo (int8) and the block exponents [N, NB]"""
    xf = x.astype(F)
    m = jnp.max(jnp.abs(xf), axis=-1)
    e = jnp.where(m > 0, ((bc(m, I32) >> 23) & 0xFF) - 127, 0).astype(I32)
    q = (xf * pow2(21 - e)[..., None]).astype(I32)
    v = (q + 0x808080) ^ 0x808080
    return (v >> 16).astype(I8), (v >> 8).astype(I8), v.astype(I8), e


@jax.jit
def pack(w):
    """bf16 weights [N, K] -> the packed form {'p', 'f', 'sb'} of the module docstring (NB / 4 rounded up, padded
    with zeros), and a flag: True if every element fits the format"""
    N, K = w.shape
    NB = K // 128
    blocks = w.reshape(N, NB, 128)
    tiny = jnp.max(jnp.abs(blocks.astype(F)), axis=-1, keepdims=True) < 2.0**-64
    hi, mid, lo, e = _digits(jnp.where(tiny, jnp.zeros_like(blocks), blocks))
    ex = (lo != 0) & (hi != 0)
    ok = jnp.all(~ex | ((hi == 1) & (lo == -128)))
    code = jnp.where(lo != 0, jnp.where(hi != 0, 2, 3), 0).astype(jnp.uint8)
    p1 = jnp.where(ex, jnp.int8(-127), jnp.where(lo != 0, lo, hi))
    p = jnp.concatenate([p1, mid], axis=-1).transpose(1, 0, 2)
    n4 = -(-NB // 4)
    if NB % 4:
        code = jnp.concatenate([code, jnp.zeros((N, 4 * n4 - NB, 128), code.dtype)], axis=1)
        e = jnp.concatenate([e, jnp.zeros((N, 4 * n4 - NB), e.dtype)], axis=1)
    c4 = code.reshape(N, n4, 4, 128)
    f = (c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)).transpose(1, 0, 2)
    return {"p": p, "f": bc(f, I8), "sb": pow2(e - 17).T.reshape(n4, 4, N)}, ok


def x_digits3(x):
    """x [M, K] bf16 -> the digit rows L1 int8 [NB, 4 M, 256] and L2 int8 [NB / 2, 4 M, 256] of the module
    docstring, and the scales sa [NB, M, 1]"""
    M, K = x.shape
    NB = K // 128
    h, m, l, e = _digits(x.reshape(M, NB, 128))
    h, m, l = (t.transpose(1, 0, 2) for t in (h, m, l))
    z = jnp.zeros_like(h)
    cat = lambda a, b: jnp.concatenate([a, b], axis=-1)
    L1 = jnp.concatenate([cat(h, z), cat(m, h), cat(l, m), cat(z, l)], axis=1)
    z2 = z[0::2]
    L2 = jnp.concatenate([cat(h[0::2], z2), cat(m[0::2], z2), cat(z2, h[1::2]), cat(z2, m[1::2])], axis=1)
    return L1, L2, pow2(e - 17).T[:, :, None]


def to_bf16_bits(x):
    """fp32 -> bf16 rounded to nearest even on the bits, kept in fp32 (finite x)"""
    b = bc(x, jnp.uint32)
    return bc((b + jnp.uint32(0x7FFF) + ((b >> 16) & jnp.uint32(1))) & jnp.uint32(0xFFFF0000), F)


def term(hh, b, c, d, sab):
    """RN(S / 2^8) sab: the high part H & ~127 (at weight 2^16) and the low 23 bits of S / 2^8 are both exact in
    fp32, so their sum is the only rounding"""
    V = (c << 8) + d
    H = (hh << 8) + (b + (V >> 16))
    lo23 = ((b << 16) + V) & 0x7FFFFF
    return ((H & ~127).astype(F) * F(65536.0) + lo23.astype(F)) * sab


def term_short(hh, b, c, d, sb, sa):
    """the value of term() with three operations less, valid for |H| < 2^24. For a larger H the scaling by 2^104
    gives an infinity, which stays in the accumulator, and gemm() reports it. The low 16 bits enter as the mantissa
    of a float whose last bit is worth 2^88; its leading bit, 2^111, is the 128 taken from H. sa carries the factor
    2^-88. Checked by tests/proofs/gemm_term.c."""
    V = (c << 8) + d
    H = (hh << 8) + (b + (V >> 16)) - 128
    return (H.astype(F) * F(2.0**104) + pltpu.bitcast((V & 0xFFFF) | (238 << 23), F)) * sb * sa


def accumulate(M, Nt, cc, rc, KB, L1, L2, sa, wp, fl, sb, acc, short=False):
    """add the terms of KB consecutive K blocks to acc, in order (one kernel step). wp, fl, sb load the weights of
    one block and a slice of output columns. cc output columns per matrix product (None: all), rc rows per combine
    step: this only cuts the work"""
    dn = (((1,), (1,)), ((), ()))
    dot = lambda a, b: jax.lax.dot_general(a, b, dn, preferred_element_type=I32)

    def planes(j, c):
        p1 = pltpu.bitcast(wp(j, c, slice(0, 128)), I32)
        lo = p1 & (((pltpu.bitcast(fl(j // 4, c), I32) >> (2 * (j % 4))) & 0x03030303) * 0x55)
        return pltpu.bitcast(p1 ^ lo, I8), wp(j, c, slice(128, 256)), pltpu.bitcast(lo, I8)

    for j in range(0, KB, 2):
        for n0 in range(0, Nt, cc or Nt):
            c = slice(n0, min(n0 + (cc or Nt), Nt))
            (h0, m0_, l0), (h1, m1_, l1) = planes(j, c), planes(j + 1, c)
            o2 = dot(L2[j // 2], jnp.concatenate([l0, l1], axis=1))
            for i, (h, m) in enumerate(((h0, m0_), (h1, m1_))):
                jj = j + i
                o1 = dot(L1[jj], jnp.concatenate([h, m], axis=1))
                sbj = sb(jj // 4, jj % 4, c)
                for r in range(0, M, rc):
                    a, b = (
                        (lambda t: o1[t * M + r : t * M + r + rc]),
                        (lambda t: o2[(2 * i + t) * M + r : (2 * i + t) * M + r + rc]),
                    )
                    acc[r : r + rc, c] = acc[r : r + rc, c] + (
                        term_short(a(0), a(1), a(2) + b(0), a(3) + b(1), sbj, sa[jj, r : r + rc])
                        if short
                        else term(a(0), a(1), a(2) + b(0), a(3) + b(1), sa[jj, r : r + rc] * sbj)
                    )


class _Bad:
    """flags of one tile: bad[0] marks an infinity in the result, bad[1] an x block too small for the short form"""

    def __init__(self, a):
        self.a = a

    def __setitem__(self, i, v):
        self.a[0, i] = v


class _From:
    """a view of a that starts at index off"""

    def __init__(self, a, off):
        self.a, self.off = a, off

    def __getitem__(self, i):
        return self.a[(self.off + i[0],) + i[1:]] if isinstance(i, tuple) else self.a[self.off + i]


def _digits_in(x, M, NB, short, L1, L2, sa):
    """x_digits3 inside the kernel, 8 rows at a time: fills L1, L2 and sa in VMEM and returns the smallest scale"""
    p2 = lambda k: pltpu.bitcast((k + 127) << 23, F)
    z = jnp.zeros((8, 128), I8)
    low = jnp.full((8, 1), 1.0, F)
    for j in range(NB):
        o = j % 2
        for r in range(0, M, 8):
            v = x[r : r + 8, j * 128 : (j + 1) * 128].astype(F)
            mx = jnp.max(jnp.abs(v), axis=1, keepdims=True)
            e = jnp.where(mx > 0, ((pltpu.bitcast(mx, I32) >> 23) & 0xFF) - 127, 0)
            q = ((v * p2(21 - e)).astype(I32) + 0x808080) ^ 0x808080
            h, m, l = ((q << 8) >> 24).astype(I8), ((q << 16) >> 24).astype(I8), ((q << 24) >> 24).astype(I8)
            for t, (a, b) in enumerate(((h, z), (m, h), (l, m), (z, l))):
                L1[j, t * M + r : t * M + r + 8, :128] = a
                L1[j, t * M + r : t * M + r + 8, 128:] = b
            for t, a in enumerate((h, m)):
                i = (2 * o + t) * M + r
                L2[j // 2, i : i + 8, 128 * o : 128 * (o + 1)] = a
                L2[j // 2, i : i + 8, 128 * (1 - o) : 128 * (2 - o)] = z
            y = p2(e - 17)
            sa[j, r : r + 8] = y * F(2.0**-88) if short else y
            if short:
                low = jnp.minimum(low, y)
    return low


def _kernel_in(M, Nt, cc, rc, KC, KB, short, NB, x, wp, fl, sb, out, bad, acc, L1, L2, sa, *cel):
    """_kernel for up to 64 rows: the digits of x are computed inside the kernel, once, at the first grid step"""
    n, k = pl.program_id(0), pl.program_id(1)

    @pl.when((n == 0) & (k == 0))
    def _():
        low = _digits_in(x, M, NB, short, L1, L2, sa)
        if short:
            bad[1] = jnp.broadcast_to(jnp.where(low < F(2.0**-38), 1, 0), (8, 128))

    @pl.when((n != 0) & (k == 0))
    def _():
        if short:
            bad[1] = jnp.zeros((8, 128), I32)

    _kernel(
        M,
        Nt,
        cc,
        rc,
        KC,
        KB,
        short,
        _From(L1, k * KB),
        _From(L2, k * (KB // 2)),
        _From(sa, k * KB),
        wp,
        fl,
        sb,
        out,
        bad,
        acc,
        cel[0] if cel else None,
    )


def _kernel(M, Nt, cc, rc, KC, KB, short, L1, L2, sa, wp, fl, sb, out, bad, acc, cel):
    """one grid step: KB K blocks for M rows and Nt output columns. KC steps form one cell; cel is None for a plain
    product"""
    k = pl.program_id(1)
    kc = k % KC  # step within the cell

    @pl.when(kc == 0)
    def _():
        acc[...] = jnp.zeros((M, Nt), F)

    accumulate(
        M,
        Nt,
        cc,
        rc,
        KB,
        L1,
        L2,
        sa,
        lambda j, c, t: wp[0, j, c, t],
        lambda j, c: fl[0, j, c],
        lambda j, t, c: sb[0, j, t : t + 1, c],
        acc,
        short,
    )

    def emit(y):
        out[...] = y.astype(jnp.bfloat16)
        if short:
            f = jnp.zeros((8, 128), I32)
            for r in range(0, M, 8):
                for n in range(0, Nt, 128):
                    f = f + jnp.where(jnp.abs(y[r : r + 8, n : n + 128]) < F(jnp.inf), 0, 1)
            bad[0] = f

    @pl.when(kc == KC - 1)
    def _():
        if cel is None:
            emit(to_bf16_bits(acc[...]))
        else:
            c = k // KC
            r = to_bf16_bits(acc[...])

            @pl.when(c == 0)
            def _():
                cel[0] = r

            @pl.when(c == 1)
            def _():
                if (
                    out.dtype == F
                ):  # this chip holds 2 of the 4 cells: it gives their fp32 sum, the caller adds the other pair
                    out[...] = cel[0] + r
                else:
                    cel[0] = cel[0] + r

            @pl.when(c == 2)
            def _():
                cel[1] = r

            @pl.when(c == 3)
            def _():
                if out.dtype != F:
                    emit(to_bf16_bits(cel[0] + (cel[1] + r)))


def gemm(x, W, cells=0, Nt=1024, layer=None, KB=8, cc=256, rc=8, interpret=False, form="exact", chunk=0):
    """x [M, K] bf16 (M a multiple of 8), W = pack(w)[0] -> x W^T in bf16 [M, N], the bits of xvjax.bal8.gemm.

    cells   0: one accumulator over all K blocks. 4: the K blocks form four cells, each rounded to bf16, then summed
            as (c0 + c1) + (c2 + c3) in fp32 and rounded once. 2: x and W hold two of the four cells (2 chips); y is
            their fp32 sum
    layer   traced int32: the arrays of W have a leading layer axis and the kernel reads that layer in place
    form    'exact', or 'short' (term_short), which returns (y, flag). If flag is set (an infinity in the result, or
            an x block below 2^-21), y is wrong and the caller must repeat the product with 'exact'
    chunk   non-zero: more than 64 rows are processed 64 at a time
    Nt, KB, cc, rc: output columns and K blocks per grid step, output columns per matrix product, rows per combine
    step. They cut the work into pieces and never change a bit.
    """
    M, K = x.shape
    assert cells != 2 or form == "exact"
    # also in pieces of 64 rows if one step holds all K blocks
    if M > 64 and (chunk or W["p"].shape[-3] % 4):
        assert form == "exact" and not cells
        xs = jnp.concatenate([x, jnp.zeros((-M % 64, K), x.dtype)]).reshape(-1, 64, K)
        return jax.lax.map(lambda x: gemm(x, W, 0, Nt, layer, KB, cc, rc, interpret), xs).reshape(
            xs.shape[0] * 64, -1
        )[:M]
    Nt = next(n for n in (Nt, 768, 512, W["sb"].shape[-1]) if W["sb"].shape[-1] % n == 0)
    if layer is None:
        W = {k: v[None] for k, v in W.items()}
        layer = jnp.int32(0)
    _, NB, N, _ = W["p"].shape
    inside = M <= 64  # where the digits of x are computed
    if not inside:
        L1, L2, sa = x_digits3(x)
    cc, rc = min(cc or Nt, Nt), min(rc or M, M)
    # K blocks per step: the largest divisor up to KB, or all of them if their number is not a multiple of 4
    KB = NB if NB % 4 else max(b for b in range(4, KB + 1, 4) if NB // (cells or 1) % b == 0)
    n4 = -(-KB // 4)
    steps = NB // KB
    assert steps * KB == NB and steps % (cells or 1) == 0, (NB, KB, cells)
    KC = steps // cells if cells else steps
    Np = -(-N // Nt) * Nt
    assert Np == N, (N, Nt)
    S = jax.ShapeDtypeStruct
    scr = [pltpu.VMEM((M, Nt), F)] + ([pltpu.VMEM((2, M, Nt), F)] if cells else [])
    SM = jax.ShapeDtypeStruct((N // Nt, 8, 128), I32)

    def run(short):
        W3 = [
            pl.BlockSpec((1, KB, Nt, 256), lambda n, k, ly: (ly[0], k, n, 0)),
            pl.BlockSpec((1, n4, Nt, 128), lambda n, k, ly: (ly[0], k, n, 0)),
            pl.BlockSpec((1, n4, 4, Nt), lambda n, k, ly: (ly[0], k, 0, n)),
        ]
        big = 2 * (KB * Nt * 256 + n4 * Nt * 144) + KB * 6 * M * 256 + 3 * M * Nt * 4 > 24 << 20
        if inside:
            body = functools.partial(_kernel_in, M, Nt, cc, rc, KC, KB, short, NB)
            V = pltpu.VMEM
            spec = pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(N // Nt, steps),
                in_specs=[pl.BlockSpec((M, K), lambda n, k, ly: (0, 0))] + W3,
                out_specs=[
                    pl.BlockSpec((M, Nt), lambda n, k, ly: (0, n)),
                    pl.BlockSpec((1, 2, 8, 128), lambda n, k, ly: (n, 0, 0, 0)),
                ],
                scratch_shapes=scr[:1]
                + [V((NB, 4 * M, 256), I8), V((NB // 2, 4 * M, 256), I8), V((NB, M, 1), F)]
                + scr[1:],
            )
            fn = lambda ly, x, p, f, s, out, bad, *sc: body(x, p, f, s, out, _Bad(bad), *sc)
            return pl.pallas_call(
                fn,
                grid_spec=spec,
                out_shape=[S((M, N), F if cells == 2 else jnp.bfloat16), S((N // Nt, 2, 8, 128), I32)],
                compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 << 20) if big else None,
                interpret=interpret,
            )(layer[None], x.astype(jnp.bfloat16), W["p"], W["f"], W["sb"])
        body = functools.partial(_kernel, M, Nt, cc, rc, KC, KB, short)
        spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(N // Nt, steps),
            in_specs=[
                pl.BlockSpec((KB, 4 * M, 256), lambda n, k, ly: (k, 0, 0)),
                pl.BlockSpec((KB // 2, 4 * M, 256), lambda n, k, ly: (k, 0, 0)),
                pl.BlockSpec((KB, M, 1), lambda n, k, ly: (k, 0, 0)),
            ]
            + W3,
            out_specs=[
                pl.BlockSpec((M, Nt), lambda n, k, ly: (0, n)),
                pl.BlockSpec((1, 8, 128), lambda n, k, ly: (n, 0, 0)),
            ],
            scratch_shapes=scr,
        )
        return pl.pallas_call(
            (lambda ly, *a: body(*a)) if cells else (lambda ly, *a: body(*a, None)),
            grid_spec=spec,
            out_shape=[S((M, N), F if cells == 2 else jnp.bfloat16), SM],
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 << 20) if big else None,
            interpret=interpret,
        )(layer[None], L1, L2, sa * F(2.0**-88) if short else sa, W["p"], W["f"], W["sb"])

    if form == "exact":
        return run(False)[0]
    y, bad = run(True)
    if inside:
        return y, jnp.any(bad != 0)
    # sa = 2^(e - 17): with e < -21 the extra factor 2^-88 could underflow
    return y, jnp.any(bad != 0) | (jnp.min(sa) < F(2.0**-38))
