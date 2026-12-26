"""The matrix product of SamePath XV: y = x W^T for bf16 x [M, K] and W [N, K].

  1. The K input columns are cut into blocks of 128. A block of a row has one exponent e, that of its largest
     magnitude.
  2. Every value becomes the integer q = trunc(v 2^(21 - e)), written with three signed bytes: q = hi 2^16 + mid 2^8
     + lo.
  3. The block sum S = sum over k of qx qw, without the products lo x lo, is an exact integer.
  4. S is converted to fp32 with one rounding and scaled by a power of two.
  5. The block sums are added in fp32 in increasing block order, and the total is rounded to bf16.
Row-parallel layers use four cells: a quarter of the blocks each, every cell rounded to bf16, then bf16((c0 + c1) +
(c2 + c3)). The result is then the same on 1, 2 and 4 chips.
"""

import jax
import jax.numpy as jnp

from xvjax.fp32 import add, bf16_round, mul, to_bf16

F = jnp.float32
I32 = jnp.int32


def _bf16_to_f32(x):
    return jnp.asarray(x).astype(F)


def slices(x, axis=-1, *, weight=True):
    """x [..., K] -> its digits hi, mid, lo int8 [..., K] and the block exponents e int32 [..., NB]"""
    xf = _bf16_to_f32(x)
    K = xf.shape[-1]
    NB = -(-K // 128)
    if NB * 128 != K:
        xf = jnp.pad(xf, [(0, 0)] * (xf.ndim - 1) + [(0, NB * 128 - K)])
    xb = xf.reshape(*xf.shape[:-1], NB, 128)
    m = jnp.max(jnp.abs(xb), axis=-1)
    if weight:
        tiny = m < 2.0**-64
        xb = jnp.where(tiny[..., None], F(0), xb)
        m = jnp.where(tiny, F(0), m)
    mbits = jax.lax.bitcast_convert_type(m, I32)
    e = jnp.where(m > 0, ((mbits >> 23) & 0xFF) - 127, 0).astype(I32)
    sc = jax.lax.bitcast_convert_type((21 - e + 127) << 23, F)
    q = mul(xb, sc[..., None]).astype(I32)  # exact scaling, truncation toward zero
    v = (q + 0x808080) ^ 0x808080
    hi = (v >> 16).astype(jnp.int8)
    mid = (v >> 8).astype(jnp.int8)
    lo = v.astype(jnp.int8)
    rs = lambda t: t.reshape(*xf.shape[:-1], NB * 128)[..., :K]
    return rs(hi), rs(mid), rs(lo), e


def s_to_f32(T_hi, T_lo):
    """RN(S) for S = T_hi 2^24 + T_lo 2^8, with one rounding"""
    c0 = T_lo & 0xFFFF
    H = T_hi + (T_lo >> 16)
    H1 = H >> 7
    L = ((H & 0x7F) << 16) | c0
    h1f = mul(jax.lax.bitcast_convert_type(H1 + 0x4B400000, F), F(1.0)) - F(12582912.0)
    lf = jax.lax.bitcast_convert_type(L | 0x4B000000, F) - F(8388608.0)
    # h1f 2^23 is exact (|H1| < 2^21), so the addition is the only rounding
    return mul(add(mul(h1f, F(8388608.0)), lf), F(256.0))


def _blk(t, NB):
    """[..., K] -> [NB, ..., 128] (K zero-padded to NB * 128)"""
    K = t.shape[-1]
    if NB * 128 != K:
        t = jnp.pad(t, [(0, 0)] * (t.ndim - 1) + [(0, NB * 128 - K)])
    t = t.reshape(*t.shape[:-1], NB, 128)
    return jnp.moveaxis(t, -2, 0)


def _dot(a, b):
    """[NB, M, 128] int8 x [NB, N, 128] int8 -> [NB, M, N] int32, exact"""
    return jax.lax.dot_general(a, b, (((2,), (2,)), ((0,), (0,))), preferred_element_type=I32)


def block_terms(xs, ws):
    """the terms RN(S_b) 2^(ea + eb - 42) of every K block, fp32 [NB, M, N]"""
    xh, xm, xl, ea = xs
    wh, wm, wl, eb = ws
    NB = ea.shape[-1]
    xh, xm, xl, wh, wm, wl = (_blk(t, NB) for t in (xh, xm, xl, wh, wm, wl))
    # digit products of equal weight are summed in one dot over the concatenated columns (exact in int32: each sum
    # is at most 3 * 128^3)
    cat = lambda *ts: jnp.concatenate(ts, axis=-1)
    T_hi = (_dot(xh, wh) << 8) + _dot(cat(xh, xm), cat(wm, wh))
    T_lo = (_dot(cat(xh, xm, xl), cat(wl, wm, wh)) << 8) + _dot(cat(xm, xl), cat(wl, wm))
    S = s_to_f32(T_hi, T_lo)
    k = jnp.moveaxis(ea, -1, 0)[:, :, None] + jnp.moveaxis(eb, -1, 0)[:, None, :] - 42
    return mul(S, jax.lax.bitcast_convert_type((k + 127) << 23, F))


def _accumulate(terms):
    """0 + terms[0] + terms[1] + .. in this order, rounded to fp32 at every step"""

    def body(acc, t):
        return add(acc, t), None

    acc, _ = jax.lax.scan(body, jnp.zeros(terms.shape[1:], F), terms)
    return acc


# largest number of terms [NB, M, N] in memory at a time. Output columns are independent, so cutting N changes no
# bit.
CHUNK_ELEMS = 1 << 26


def gemm(x, ws, cells=0, chunk_elems=None):
    """y = x W^T in bf16 [M, N]. x [M, K] bf16, ws = slices(W) of W [N, K] bf16, cells: 0, 2 or 4"""
    xs = slices(x, weight=False)
    N = ws[0].shape[0]
    NB = ws[3].shape[-1]
    per = max(128, ((chunk_elems or CHUNK_ELEMS) // max(1, NB * x.shape[0])) // 128 * 128)
    if N > per:
        outs = [_gemm1(xs, tuple(t[n0 : n0 + per] for t in ws), cells) for n0 in range(0, N, per)]
        return jnp.concatenate(outs, axis=-1)
    return _gemm1(xs, ws, cells)


def _gemm1(xs, ws, cells):
    terms = block_terms(xs, ws)
    if not cells:
        return to_bf16(_accumulate(terms))
    NB = terms.shape[0]
    C = NB // cells
    cs = [bf16_round(_accumulate(terms[j * C : (j + 1) * C])) for j in range(cells)]
    if cells == 4:
        tot = add(add(cs[0], cs[1]), add(cs[2], cs[3]))
    elif cells == 2:
        tot = add(cs[0], cs[1])
    else:
        raise ValueError(cells)
    return to_bf16(tot)
