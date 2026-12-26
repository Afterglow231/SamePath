"""The arithmetic of the faults in numpy: for each fault the operation as the plan says and as the faulty kernel did it.

Where the hardware is not public (the inside of a TF32 tensor core) the faulty side is a model and says so. Everything else is
exact: numpy fp32 additions and multiplications are IEEE with one rounding each.
bf16 arrays are uint16 bit patterns; a product of two bf16 numbers is exact in fp32, so fp32 `acc + a * b` equals fma(a, b, acc).
"""
import numpy as np

F = np.float32


def f32(x):
    return (np.asarray(x, np.uint16).astype(np.uint32) << 16).view(F)


def bf16(x):
    b = np.ascontiguousarray(x, F).view(np.uint32)
    return ((b + np.uint32(0x7FFF) + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def bits(x):
    """The bit pattern of every element, for comparisons"""
    return x if x.dtype == np.uint16 else x.view(np.uint32)


def random_bf16(rng, shape, spread=4):
    """bf16 numbers whose exponents differ by up to 2 * spread, so that rounding happens"""
    return bf16((rng.standard_normal(shape) * 2.0 ** rng.integers(-spread, spread + 1, shape)).astype(F))


def chain(acc, a, b):
    """acc + a @ b as the plan says: one fused multiply-add per k, k increasing, starting from acc. a [K], b [K, N], fp32 that hold bf16"""
    for k in range(len(a)):
        acc = acc + a[k] * b[k]
    return acc


def chain_then_add(acc, a, b):
    """fault 02: the chain starts from 0 and acc is added at the end"""
    return acc + chain(np.zeros_like(acc), a, b)


def grouped(acc, a, b, group=4):
    """fault 01, a MODEL of a tensor core: the products of `group` steps of k are summed without rounding, then added to the
    accumulator with one rounding. The true rounding of tcgen05 with TF32 operands is not documented."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    for k in range(0, len(a), group):
        acc = (acc + a[k:k + group] @ b[k:k + group]).astype(F)
    return acc


def attention_row(q, k, v, scale, dot, exp2, div, tile=64):
    """One query head q [D] over at most 512 keys k and values v [L, D], all bf16, as in ref/core.cpp, with `dot` in place of the
    accumulation over the keys. dot = chain gives the bits of the reference; exp2 and div are the reference's own functions."""
    q, k, v = f32(q), f32(k), f32(v)
    acc, m, l = np.zeros(len(q), F), F(-np.inf), F(0)
    for t in range(0, len(k), tile):
        s = chain(np.zeros(len(k[t:t + tile]), F), q, k[t:t + tile].T) * scale
        top = max(m, s.max())
        decay = exp2(m - top)
        p = f32(bf16(exp2(s - top)))
        l = l * decay
        for x in p:
            l = l + x
        acc, m = dot(acc * decay, p, v[t:t + tile]), top
    return bf16(div(acc, l))


def sum_tree4(p):
    return (p[0] + p[1]) + (p[2] + p[3])


def sum_ring4(p, start=0):
    """fault 03: one left-to-right order, as a ring all-reduce produces for one chunk; `start` differs between chunks"""
    q = [p[(start + i) % 4] for i in range(4)]
    return ((q[0] + q[1]) + q[2]) + q[3]


def split_reciprocal(T):
    """fault 06: 1 / T = r1 + r2 with r1 cut to 16 bits, so that x * r1 is exact for a bf16 x"""
    r = 1.0 / float(F(T))
    r1 = np.uint32(F(r).view(np.uint32) & np.uint32(0xFFFFFF00)).view(F)
    return r1, F(r - float(r1))


def divide_split(x, T):
    r1, r2 = split_reciprocal(T)
    return x * r1 + x * r2


def divide_factored(x, T):
    """what XLA made of divide_split: x * (r1 + r2), one rounding less and at another place"""
    r1, r2 = split_reciprocal(T)
    return x * F(r1 + r2)


def torch_like_log_softmax(x):
    """faults 04 and 05: a log-softmax with the usual formula in fp32. Any exp / log / sum other than the plan's gives other last bits."""
    x = np.asarray(x, F)
    m = x.max(-1, keepdims=True)
    return (x - m) - np.log(np.exp(x - m).sum(-1, keepdims=True))


def sum_squares_chain(x):
    """fault 15, H100: one fma chain over the squares"""
    s = np.zeros(x.shape[0], F)
    for j in range(x.shape[1]):
        s = _fma(x[:, j], x[:, j], s)
    return s


def sum_squares_packed(x):
    """fault 15, B200: every square is rounded first; even and odd elements are two separate sums, added at the end"""
    q = x * x
    even, odd = np.zeros(x.shape[0], F), np.zeros(x.shape[0], F)
    for j in range(0, x.shape[1], 2):
        even, odd = even + q[:, j], odd + q[:, j + 1]
    return even + odd


def _fma(a, b, c):
    """fused multiply-add for fp32 through fp64 with rounding to odd, so that the second rounding is harmless"""
    p = a.astype(np.float64) * b.astype(np.float64)              # exact: 48 bits
    s = p + c.astype(np.float64)
    t = s - p
    err = (p - (s - t)) + (c.astype(np.float64) - t)
    bits = s.view(np.int64)
    fix = (err != 0) & ((bits & 1) == 0)
    step = np.where((err > 0) == (s > 0), 1, -1)
    return (bits + np.where(fix, step, 0)).view(np.float64).astype(F)
