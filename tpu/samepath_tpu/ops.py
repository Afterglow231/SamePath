"""Row-wise operators and sampling: RMSNorm, SiLU, the rotary embedding, division by the temperature, log-softmax,
greedy and seeded top-p sampling. Same bits as xvjax/ops.py, without FMA and without 64-bit integers. Tokens are
chosen on the device."""

import jax
import jax.numpy as jnp
import numpy as np

from samepath_tpu import fmath as fm, fmath_ext
from samepath_tpu.fmath import _b, bf16r, f_

F = jnp.float32
I32 = jnp.int32
U32 = jnp.uint32


def rmsnorm(x, w, eps, residual):
    """x, residual [T, N] (bf16 values in fp32), w [N] -> (y, new residual), bf16 values in fp32"""
    s = _b(x + residual)
    n = s.shape[-1]
    rs = fmath_ext.rsqrt(_b(_b(fmath_ext.xsum_sq(s) * f_(1.0 / n)) + f_(eps)))
    return bf16r(_b(_b(s * rs[..., None]) * w)), bf16r(s)


def silu(x):
    """xv_silu(x) for bf16-valued x. The steps k >= 3 of exp2 are plain (tests/proofs/silu.c: every finite bf16
    input)"""
    xc = jnp.clip(x, f_(-80.0), f_(80.0))
    n, fr = fm._reduce(_b(-xc * fm.LOG2E))
    e = _b(fm._poly(fr, 3, False) * fm.pow2(n.astype(I32)))
    # 1 + e lies in [1, 2^116): scaled by 2^-57 (xv_rcp commutes with powers of two) no correction term becomes
    # subnormal
    return _b(x * _b(fm.rcp(_b(_b(f_(1.0) + e) * f_(2.0**-57))) * f_(2.0**-57)))


def silu_mul(gu):
    """[T, 2 I] bf16 (gate | up) -> bf16(silu(gate) up) [T, I]"""
    d = gu.shape[-1] // 2
    return bf16r(_b(silu(gu[:, :d].astype(F)) * gu[:, d:].astype(F))).astype(jnp.bfloat16)


def norm_rope(x, w, eps, c, s, axis=None):
    """x [T, H, 128] bf16 -> RMSNorm per head, then the rotation by (c, s) [T, 1, 64]: bf16-valued fp32, and the
    smallest non-zero magnitude before the rotation (axis 1: one per row)"""
    x = x.astype(F)
    rs = fmath_ext.rsqrt(_b(_b(fmath_ext.xsum_sq(x) * f_(1.0 / 128)) + f_(eps)))
    y = bf16r(_b(_b(x * rs[..., None]) * w))
    a, b = y[..., :64], y[..., 64:]
    o = jnp.concatenate([fmath_ext.fma(a, c, -_b(b * s)), fmath_ext.fma(b, c, _b(a * s))], axis=-1)
    return bf16r(o), jnp.min(jnp.where(y == 0, f_(1.0), jnp.abs(y)), axis=axis, keepdims=axis is not None)


def temp_div(T):
    """x -> RN(x / T) for bf16-valued x, computed as x r1 + x r2 (r1 = 1 / T cut to 16 bits, so x r1 is exact). XLA
    may rewrite x a + x b as x (a + b), which changes the rounding, so the second factor goes through a barrier.
    temp_check() tests the compiled form on the device."""
    T = f_(T)
    r1 = np.uint32(f_(1.0 / float(T)).view(np.uint32) & np.uint32(0xFFFFFF00)).view(np.float32)
    r2 = f_(1.0 / float(T) - float(r1))
    x = _all_bf16()
    v = ((x * r1).astype(np.float32) + (x * r2).astype(np.float32)).astype(np.float32)
    if not np.array_equal(v.view(np.uint32), (x / T).view(np.uint32)):
        raise ValueError("temperature requires a different division rule")
    return lambda z: _b(_b(z * r1) + _b(jax.lax.optimization_barrier(z) * r2))


def _all_bf16():
    """the bf16 values that the temperature division is tested with: magnitudes from 2^-87 to 1e36, both signs, no
    zero"""
    h = np.arange(65536, dtype=np.uint32) << 16
    ex = (h >> 23) & 255
    x = h[(ex != 255) & (ex >= 40)].view(np.float32)
    return x[np.abs(x) < 1e36]


def temp_div32(T):
    """x -> RN(x / T) for fp32 x of ordinary size (soft-capped logits). q = RN(x RN(1 / T)) is within one ulp, r = x
    - T q is exact, and RN(q + r RN(1 / T)) is the correctly rounded quotient (Markstein). The last step is an
    emulated FMA."""
    T, y = f_(T), f_(1.0 / float(f_(T)))

    def f(x):
        q = _b(x * y)
        t = jnp.full_like(x, T)
        r = fm.rfma(t, fm.split(t), q, x)
        return jnp.where(q == 0, q, fm.hfma(r, jnp.full_like(x, y), fm.split(jnp.full_like(x, y)), q))

    return f


def temp_check(T, div=None):
    """True if the compiled division equals IEEE division on this device: every bf16 value of _all_bf16(); for
    temp_div32 the bf16 values and four million fp32 values up to 64 (the soft cap is 30)"""
    x = _all_bf16()
    if div is not None and div.__qualname__.startswith("temp_div32"):
        x = np.concatenate(
            [
                x[(np.abs(x) > 1e-30) & (np.abs(x) <= 64)],
                np.random.default_rng(0).uniform(-64, 64, 1 << 22).astype(np.float32),
            ]
        )
    y = np.asarray(jax.jit(div or temp_div(T))(jnp.asarray(x)))
    return np.array_equal(y.view(np.uint32), (x / f_(T)).view(np.uint32))


class Row:
    """reductions over the vocabulary. axis None: whole rows. Otherwise every chip of the mesh axis holds n columns
    (chip c: from column c n on; columns from V on are padding). Maxima and integer sums do not depend on this
    split, so the bits are the same."""

    def __init__(self, n, V=None, axis=None):
        self.n, self.axis = n, axis
        self.off = jax.lax.axis_index(axis).astype(I32) * n if axis else 0
        self.ids = (jnp.arange(n, dtype=I32) + self.off)[None]
        self.real = None if V is None or (n if axis is None else n * jax.lax.axis_size(axis)) == V else self.ids < V

    def pad(self, x):
        return x if self.real is None else jnp.where(self.real, x, f_(-np.inf))

    def max(self, x):
        m = jnp.max(x, axis=-1)
        return jax.lax.pmax(m, self.axis) if self.axis else m

    def sum(self, x):
        s = jnp.sum(x, axis=-1)
        return jax.lax.psum(s, self.axis) if self.axis else s

    def argmax(self, x):
        """the first column with the largest value"""
        i = jnp.argmax(x, axis=-1).astype(I32)
        if not self.axis:
            return i
        m = jnp.max(x, axis=-1)
        return jax.lax.pmin(jnp.where(m == jax.lax.pmax(m, self.axis), i + self.off, I32(2**31 - 1)), self.axis)

    def at(self, x, tok):
        """x[t, tok[t]] of every row t"""
        if not self.axis:
            return jnp.take_along_axis(x, tok[:, None], 1)[:, 0]
        t = tok - self.off
        v = jnp.take_along_axis(x, jnp.clip(t, 0, self.n - 1)[:, None], 1)[:, 0]
        return jax.lax.pmax(jnp.where((t >= 0) & (t < self.n), v, f_(-np.inf)), self.axis)


def _logsum(x, R):
    """log(sum(exp(x))) per row: m = max x, then m + log(2^-40 sum of trunc(exp(x - m) 2^40)), an exact integer sum"""
    m = R.max(x)[:, None]
    e = _b(fm.exp2(_b(_b((x if R.real is None else jnp.where(R.real, x, m)) - m) * fm.LOG2E)) * f_(2.0**40))
    ls = [t.astype(U32) if R.real is None else jnp.where(R.real, t.astype(U32), U32(0)) for t in fmath_ext._limbs(e)]
    t = _b(fmath_ext.limbs_to_f32(*(R.sum(t)[:, None] for t in ls)) * f_(2.0**-40))
    return _b(m + _b(fmath_ext.log2(t) * f_(0.6931471805599453)))


def greedy(lg, V=None, axis=None):
    """logits [T, V] (bf16 values in fp32), or this chip's columns of them (Row) -> the first argmax and its
    log-probability"""
    R = Row(lg.shape[1], V, axis)
    lg = R.pad(lg)
    tok = R.argmax(lg)
    lse = _logsum(lg, R)
    return tok, _b(R.max(lg) - lse[:, 0])


def _rotl(x, r):
    return (x << U32(r)) | (x >> U32(32 - r))


def _mix(h, k):
    k = _rotl(k * U32(0xCC9E2D51), 15) * U32(0x1B873593)
    return _rotl(h ^ k, 13) * U32(5) + U32(0xE6546B64)


def gumbel(seed, pos, ids):
    """fp32 Gumbel noise from the murmur hash of (seed, position, token): seed, pos uint32 [T], token ids [1, V] ->
    [T, V]. It is close to the fp64 definition (within about 2e-6) but not equal to it; see sample()"""
    h = _mix(_mix(_mix(jnp.zeros_like(seed), seed), jnp.zeros_like(seed)), pos)[:, None]
    h = _mix(h, ids.astype(U32)) ^ U32(16)
    h = (h ^ (h >> U32(16))) * U32(0x85EBCA6B)
    h = (h ^ (h >> U32(13))) * U32(0xC2B2AE35)
    h = h ^ (h >> U32(16))
    hi = -jnp.log1p(-((U32(0xFFFFFFFF) - h).astype(F) * f_(2.0**-32)))
    lo = -jnp.log(jnp.maximum(h, U32(1)).astype(F) * f_(2.0**-32))
    g = -jnp.log(jnp.maximum(jnp.where(h >= U32(1 << 31), hi, lo), f_(2.0**-32)))
    return jnp.where(h == 0, f_(-709.78), g)


def sample(lg, div, top_p, seed, pos, V=None, axis=None):
    """seeded Gumbel-max over the top-p set -> token, its log-probability, the runner-up and its log-probability,
    the margin of the scores. The top-p test of a candidate is an exact fixed-point sum over the tokens ranked
    before it. The scores are fp32, so the host checks every token with a small margin again in fp64
    (engine._recheck)."""
    R = Row(lg.shape[1], V, axis)
    x = R.pad(div(lg))
    T = x.shape[0]
    lp = _b(x - _logsum(x, R))
    q = _b(fm.exp2(_b(lp * fm.LOG2E)) * f_(2.0**40))  # exp(lp) 2^40
    a, b, c = (t.astype(U32) for t in fmath_ext._limbs(q))
    ta, tb, tc = _thr(top_p)
    ids = R.ids
    M = U32(0x3FFF)

    def within_limit(bef):
        if R.real is not None:
            bef = bef & R.real
        s = [R.sum(jnp.where(bef, t, U32(0))) for t in (a, b, c)]
        s1 = s[1] + (s[2] >> U32(14))
        s0 = s[0] + (s1 >> U32(14))
        s1, s2 = s1 & M, s[2] & M
        return (s0 < ta) | ((s0 == ta) & ((s1 < tb) | ((s1 == tb) & (s2 <= tc))))

    def kept(tok):
        if np.float32(top_p) >= 1:
            return jnp.ones_like(tok, dtype=bool)
        lt = R.at(lp, tok)[:, None]
        return within_limit((lp > lt) | ((lp == lt) & (ids < tok[:, None])))

    sc = R.pad(lp + gumbel(seed, pos, ids))

    def body(st):
        sc, tok, done, n = st
        t = R.argmax(sc)
        k = kept(t)
        tok = jnp.where(done, tok, t)
        sc = jnp.where((~done & ~k)[:, None] & (ids == t[:, None]), f_(-np.inf), sc)
        return sc, tok, done | k, n + 1

    sc, tok, done, _ = jax.lax.while_loop(
        lambda s: ~jnp.all(s[2]) & (s[3] < 64), body, (sc, jnp.zeros(T, I32), jnp.zeros(T, bool), 0)
    )
    def select(scores):
        first = R.argmax(scores)
        remaining = jnp.where(ids == first[:, None], f_(-np.inf), scores)
        second = R.argmax(remaining)
        return first, second, R.at(scores, first) - R.max(remaining)

    def exact_prefix(_):
        # Find the last admissible rank in lexicographic (-logprob, ID) order.
        # Nonnegative FP32 magnitudes have the same order as their uint32 bits.
        rank = jax.lax.bitcast_convert_type(jnp.abs(lp), U32)
        def search(bits, admissible):
            def step(i, prefix):
                trial = prefix | (U32(1) << U32(bits - 1 - i))
                return jnp.where(admissible(trial[:, None]), trial, prefix)
            return jax.lax.fori_loop(0, bits, step, jnp.zeros(T, U32))[:, None]
        limit = search(31, lambda v: within_limit(rank < v))
        before, equal = rank < limit, rank == limit
        last = search(31, lambda t: within_limit(before | (equal & (ids < t))))
        mask = before | (equal & (ids <= last))
        return select(R.pad(jnp.where(mask, sc, f_(-np.inf))))

    pair = select(sc)
    if np.float32(top_p) < 1:
        # An excluded runner-up must never enter the host FP64 arbitration.
        need = ~done | ((pair[2] < f_(5e-5)) & ~kept(pair[1]))
        pair = jax.lax.cond(jnp.any(need), exact_prefix, lambda _: pair, None)
    tok, t2, margin = pair
    return tok, R.at(lp, tok), t2, R.at(lp, t2), margin


def _thr(top_p):
    """trunc(RN(top_p) 2^40) as three limbs"""
    t = int(np.float32(np.float32(top_p) * np.float32(2.0**40)))
    return U32(t >> 28), U32((t >> 14) & 0x3FFF), U32(t & 0x3FFF)
