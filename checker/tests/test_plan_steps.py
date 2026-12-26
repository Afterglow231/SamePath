"""Carry out the steps that the plan writes down, in exact rational arithmetic, and compare the bits with the reference.

Every coefficient, block size, seed and scale is read from the plan, none is written here. The inputs of the operators are chosen so
that large terms cancel: what is left is mostly rounding error, so another order or another block size changes the result visibly.
A last-bit change of a small coefficient can stay invisible in a few hundred samples; test_coefficients covers that case."""
import math
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from samepath_spec import plan
from samepath_spec.ref import ops

P = {e["op"]: e.get("params", {}) for e in plan.load() if e["tier"] == "xv"}
F32 = np.float32


# ------------------------------------------------------------------------------------------------------------ one rounding
def rn(x, digits=24, smallest=-149):
    """Exact x rounded to nearest, ties to even, with `digits` significant bits (24: fp32, 8: bf16)"""
    x = Fraction(x)
    if x == 0:
        return x
    e = max(x.numerator.bit_length() - x.denominator.bit_length() - digits - 1, smallest)
    while abs(x) / Fraction(2) ** e >= 2 ** digits:
        e += 1
    return round(x / Fraction(2) ** e) * Fraction(2) ** e   # Python rounds a Fraction half to even


def rn16(x):
    return rn(x, 8, -133)


def fma(a, b, c):
    return rn(a * b + c)


def f32(x):
    return Fraction(float(F32(x)))


def exponent(x):
    """Exponent field minus 127 of a normal number"""
    return math.frexp(float(x))[1] - 1


def horner(c, x):
    p = f32(c[0])
    for k in c[1:]:
        p = fma(p, x, f32(k))
    return p


def clamp(x, lo, hi):
    return min(max(x, f32(lo)), f32(hi))


# ------------------------------------------------------------------------------------------------------------ the fn_ entries
def exp2(x):
    p = P["fn_exp2"]
    x = clamp(x, *p["clamp"])
    n = math.floor(rn(x + Fraction(1, 2)))
    y = horner(p["c"], rn(x - n))
    return Fraction(0) if n < p["zero_below"] else rn(y * Fraction(2) ** n)


def exp(x):
    return exp2(rn(x * f32(P["fn_exp"]["log2_e"])))


def from_bits(b):
    return Fraction(float(np.uint32(b).view(F32)))


def bits(x):
    return int(F32(float(x)).view(np.uint32))


def rcp(x):
    p, a = P["fn_rcp"], abs(x)
    y = from_bits(p["seed"] - bits(a))
    for _ in range(p["steps"]):
        y = fma(y, fma(-a, y, 1), y)
    return y if x > 0 else -y


def div(a, b):
    r = rcp(b)
    q = rn(a * r)
    return fma(r, fma(-b, q, a), q)


def rsqrt(x):
    p = P["fn_rsqrt"]
    y, h = from_bits(p["seed"] - (bits(x) >> 1)), rn(x / 2)
    for _ in range(p["steps"]):
        y = rn(y * fma(-h, rn(y * y), Fraction(3, 2)))
    return y


def sqrt(x):
    z = max(x, f32(P["fn_sqrt"]["smallest"]))
    r = rsqrt(z)
    s = rn(z * r)
    return fma(r / 2, fma(-s, s, z), s) if x > 0 else Fraction(0)


def log2(x):
    p, e = P["fn_log2"], exponent(x)
    m = x / Fraction(2) ** e
    if m > f32(p["split"]):
        m, e = m / 2, e + 1
    s = div(m - 1, rn(m - 1 + 2))
    return fma(horner(p["c"], rn(s * s)), s, e)


def log(x):
    return rn(log2(x) * f32(P["fn_log"]["ln_2"]))


def sigmoid(x):
    return rcp(rn(1 + exp(-clamp(x, *P["fn_sigmoid"]["clamp"]))))


def silu(x):
    return rn(x * sigmoid(x))


def softplus(x):
    t = f32(P["fn_softplus"]["threshold"])
    return x if x > t else log(rn(1 + exp(min(x, t))))


def tanh(x):
    p, a = P["fn_tanh"], abs(x)
    s = rn(a * a)
    small = fma(rn(a * s), horner(p["c"], s), a)
    big = rn(1 - 2 * rcp(rn(exp(2 * min(a, f32(p["clamp"]))) + 1)))
    y = small if a < f32(p["split"]) else big
    return y if x >= 0 else -y


def erf(x):
    p, a = P["fn_erf"], abs(x)
    small = fma(a, horner(p["c_small"], rn(a * a)), a)
    big = Fraction(1) if a > f32(p["clamp"]) else rn(1 - exp(horner(p["c_big"], min(a, f32(p["clamp"])))))
    y = small if a < f32(p["split"]) else big
    return y if x >= 0 else -y


def gelu_tanh(x):
    p = P["fn_gelu_tanh"]
    u = rn(f32(p["sqrt_2_over_pi"]) * rn(x + rn(f32(p["cubic"]) * rn(rn(x * x) * x))))
    return rn(x / 2 * rn(1 + tanh(u)))


def gelu_erf(x):
    return rn(x / 2 * rn(1 + erf(rn(x * f32(P["fn_gelu_erf"]["sqrt_half"])))))


def xsum(xs):
    m = max(abs(x) for x in xs)
    k = min(max(P["fn_sum"]["fraction_bits"] - exponent(m), -126), 126) if m else 0
    return rn(sum(math.trunc(x * Fraction(2) ** k) for x in xs)) / Fraction(2) ** k


# ------------------------------------------------------------------------------------------------------------ comparison
def exact(a):
    """An array of fp32, or of bf16 bits, as exact numbers"""
    a = np.asarray(a)
    a = ops.to_f32(a) if a.dtype == np.uint16 else a
    return [exact(r) for r in a] if a.ndim > 1 else [Fraction(float(v)) for v in a]


def same_bits(got, want):
    """got: exact numbers; want: fp32 or bf16 bits of the reference. A zero may have either sign, a Fraction has none."""
    w = np.asarray(want)
    g = np.array([[float(v) for v in r] for r in got] if isinstance(got[0], list) else [float(v) for v in got], F32)
    w32 = ops.to_f32(w) if w.dtype == np.uint16 else w
    bad = np.flatnonzero((g.view(np.uint32) != w32.view(np.uint32)) & ~((g == 0) & (w32 == 0)))
    assert g.shape == w32.shape and bad.size == 0, f"{bad.size} of {g.size} differ, first at {bad[:1]}"


def sample(low, high, n=300, positive=False):
    """fp32 values whose size is spread evenly over the exponents 2^low .. 2^high"""
    rng = np.random.default_rng(7)
    x = np.exp2(rng.uniform(low, high, n)).astype(F32)
    return x if positive else np.where(rng.random(n) < 0.5, x, -x)


def bf16(shape, spread=6, seed=1):
    rng = np.random.default_rng(seed)
    return ops.to_bf16((rng.standard_normal(shape) * np.exp2(rng.uniform(-spread, spread, shape))).astype(F32))


UNARY = {"exp2": (exp2, -20, 6.9), "exp": (exp, -20, 6.4), "rcp": (rcp, -60, 60), "sigmoid": (sigmoid, -20, 8), "silu": (silu, -20, 6), "tanh": (tanh, -12, 4), "erf": (erf, -12, 3),
         "gelu_tanh": (gelu_tanh, -12, 4), "gelu_erf": (gelu_erf, -12, 4), "softplus": (softplus, -20, 6)}
POSITIVE = {"log2": (log2, -100, 100), "log": (log, -100, 100), "rsqrt": (rsqrt, -100, 100), "sqrt": (sqrt, -100, 100)}


BELOW_HALF = [0.49999997, -0.49999997]               # the largest fp32 number below 1/2: 0.49999997 + 0.5 rounds to 1


@pytest.mark.parametrize("name", [*UNARY, *POSITIVE])
def test_function(name):
    f, low, high = {**UNARY, **POSITIVE}[name]
    x = sample(low, high, positive=name in POSITIVE)
    more = {"exp2": [*np.linspace(-126.49, -126, 200), -126.6, -140, 127.4, *BELOW_HALF], "rsqrt": np.linspace(1.1754944e-38, 2.3509887e-38, 200)}
    x = np.concatenate([x, F32([1, 2, 0.5, 0.55, 0.921875, 1.4142135]), F32(more.get(name, []))])
    same_bits([f(v) for v in exact(x)], plan.resolve(P_REF["fn_" + name])(x))


P_REF = {e["op"]: e["ref"] for e in plan.load() if e["tier"] == "xv"}


def test_steps_marked_exact_are_exact():
    """A checker may move an exact step, so the mark must be true for every input. The arithmetic steps of the functions, on all inputs where
    they could round"""
    steps = {(e["op"], s["do"]): s["round"] for e in plan.functions("xv") for s in e["steps"]}
    mark = lambda op, start: next(r for (o, do), r in steps.items() if o == op and do.startswith(start))
    every = lambda low, high: np.arange(F32(low).view(np.int32), F32(high).view(np.int32) + 1).astype(np.int32).view(F32)
    rounds = lambda y, a, op, b: bool((y.astype(np.float64) != op(a.astype(np.float64), np.float64(b))).any())
    # f = x - n of fn_exp2: n is an integer, so only |x| up to 1 can have bits that x - n loses
    x = every(2.0 ** -4, 1.0)
    for sign, rounded in ((1, True), (-1, False)):
        v = sign * x
        n = np.floor(v + F32(0.5))
        assert rounds(v - n, v, np.subtract, n) == rounded
        assert set(v[(v - n).astype(np.float64) != v.astype(np.float64) - n]) <= {F32(BELOW_HALF[0])}
    # p 2^n of fn_exp2 and h = x / 2 of fn_rsqrt round when the result is subnormal
    p, tiny = every(0.70710677, 1.0), every(2.0 ** -126, 2.0 ** -125)
    assert rounds(p * F32(2.0 ** -126), p, np.multiply, 2.0 ** -126) and not rounds(p * F32(2.0 ** -125), p, np.multiply, 2.0 ** -125)
    assert rounds(tiny * F32(0.5), tiny, np.multiply, 0.5)
    for op, start in (("fn_exp2", "f = x - n"), ("fn_exp2", "p * 2^n"), ("fn_rsqrt", "h = 0.5")):
        assert mark(op, start) == "rn_fp32"
    # t = m - 1 of fn_log2, for all significands
    m = every(0.70710677, 1.4142135)
    assert mark("fn_log2", "t = m - 1") == "exact" and not rounds(m - F32(1), m, np.subtract, 1)
    # s 2^-k of fn_sum and fn_cumsum: s is an integer and k at most 126
    s = np.concatenate([np.arange(1, 5000), 2 ** np.arange(24, 63, dtype=np.int64) - 1, [2 ** 62]]).astype(F32)
    for op, start in (("fn_sum", "y = s * 2^-k"), ("fn_cumsum", "y_i = s_i * 2^-k")):
        assert mark(op, start) == "exact" and not rounds(s * F32(2.0 ** -126), s, np.multiply, 2.0 ** -126)


def test_div():
    a, b = sample(-30, 30), sample(-30, 30)[::-1].copy()
    same_bits([div(x, y) for x, y in zip(exact(a), exact(b))], plan.resolve(P_REF["fn_div"])(a, b))


def test_sum():
    x = sample(-20, 10, 40 * 50).reshape(40, 50)
    x[20:, 25:] = -x[20:, :25]           # large terms cancel ...
    x[20:, 3] *= F32(1 + 2.0 ** -20)     # ... and leave little more than what the truncation keeps
    x[20:, 7] = sample(-40, -20, 20)
    same_bits([xsum(r) for r in exact(x)], plan.resolve(P_REF["fn_sum"])(x))


# ------------------------------------------------------------------------------------------------------------ operators
def digits(block):
    """(exponent, the three balanced digits of every value) of one block"""
    p = P["linear"]
    m = max(abs(v) for v in block)
    e = exponent(m) if m else 0
    out = []
    for v in block:
        q, d = math.trunc(v * Fraction(2) ** (p["block_fraction_bits"] - e)), []
        for _ in range(p["digit_planes"] - 1):
            low = (q + p["digit_base"] // 2) % p["digit_base"] - p["digit_base"] // 2
            d.append(low)
            q = (q - low) // p["digit_base"]
        out.append(dict(zip("lmh", d + [q])))
    return e, out


def product(x, w, cells):
    """The grid cells of one element of linear: a row of x times a row of w, fp32"""
    p, partial = P["linear"], []
    weight = {"l": 0, "m": 1, "h": 2}
    kc = len(x) // cells
    for c in range(cells):
        acc = Fraction(0)
        xs, ws = x[c * kc:(c + 1) * kc], w[c * kc:(c + 1) * kc]
        for b in range(0, len(xs), p["block"]):
            wb = ws[b:b + p["block"]]
            if (cells > 1 or len(x) % p["block"] == 0) and max(map(abs, wb)) < Fraction(p["flush_below"]):
                wb = [Fraction(0)] * len(wb)
            (ea, da), (eb, db) = digits(xs[b:b + p["block"]]), digits(wb)
            s = sum(i[t[0]] * j[t[1]] * p["digit_base"] ** (weight[t[0]] + weight[t[1]]) for i, j in zip(da, db) for t in p["products"])
            acc = rn(acc + rn(s) * Fraction(2) ** (ea + eb + p["scale_exponent"]))
        partial.append(acc)
    return partial


def tree(c):
    """(c0 + c1) + (c2 + c3) of cells rounded to bf16, one rounding at the end"""
    c = [rn16(v) for v in c]
    return rn16(c[0] if len(c) == 1 else rn(rn(c[0] + c[1]) + rn(c[2] + c[3])))


@pytest.mark.parametrize("K, cells", [(256, 1), (300, 1), (512, 4), (528, 4), (2048, 4)])
def test_linear(K, cells):
    x, w = bf16((3, K), 4), bf16((4, K), 4, 2)
    half = K // cells // 2 if cells > 1 else K // 2
    for c in range(cells):                                                      # the halves of a cell cancel, but for one value
        a = c * (K // cells)
        x[:, a + half:a + 2 * half] = x[:, a:a + half]
        w[2:, a + half:a + 2 * half] = w[2:, a:a + half] ^ 0x8000
        w[2:, a] = ops.to_bf16(ops.to_f32(w[2:, a]) * F32(1.01))
    w[1, :128] = ops.to_bf16(ops.to_f32(w[1, :128]) * F32(2.0 ** -75))          # a near-zero block; test_near_zero_weights has the rule
    c = [[product(a, b, cells) for b in exact(w)] for a in exact(x)]
    same_bits([[v for e in row for v in e] for row in c], ops.linear_cells(x, w, cells).transpose(0, 2, 1).reshape(3, -1))
    assert cells in (1, P["linear"]["grid_cells"])
    same_bits([[tree(e) for e in row] for row in c], plan.resolve(P_REF["linear"])(x, w, cells=cells))


@pytest.mark.parametrize("K, cells, applies", [(128, 1, True), (192, 1, False), (768, 4, True)])
def test_near_zero_weights(K, cells, applies):
    """A weight block at the threshold counts, one just below it is zero, unless K cannot be cut into whole blocks"""
    limit = float(P["linear"]["flush_below"])
    w = np.zeros((2, K), F32)
    w[0, -5], w[1, -5] = limit, limit * (1 - 2.0 ** -8)
    x, w = bf16((1, K)), ops.to_bf16(w)
    want = plan.resolve(P_REF["linear"])(x, w, cells=cells)
    same_bits([[tree(product(exact(x)[0], b, cells)) for b in exact(w)]], want)
    assert want[0, 0] != 0 and (want[0, 1] == 0) == applies


def test_rmsnorm():
    x, w = bf16((3, 200), 2), bf16((200,), 1, 3)
    n, eps, rows = f32(1 / 200), f32(1e-6), []
    for r in exact(x):
        s = rsqrt(rn(rn(xsum([rn(v * v) for v in r]) * n) + eps))
        rows.append([rn16(rn(rn(v * s) * g)) for v, g in zip(r, exact(w))])
    same_bits(rows, plan.resolve(P_REF["rmsnorm"])(x, w, 1e-6))


@pytest.mark.parametrize("D, L", [(16, 620), (512, 100)])
def test_attention(D, L):
    p = P["attention"]
    tile = p["tile_when_head_is_512"] if D == 512 else p["tile"]
    q, k, v = bf16((1, 1, D), 0), bf16((L, 1, D), 0, 4), bf16((L, 1, D), 0, 5)
    if D == 512:
        k = k[np.argsort(ops.to_f32(k)[:, 0] @ ops.to_f32(q)[0, 0])]     # scores rise, so every tile has a new maximum
    k[L // 2:], v[L // 2:] = k[:L // 2], v[:L // 2] ^ 0x8000             # every value meets its negative again
    c = f32(D ** -0.5 * p["log2_e"])
    Q, Ks, V = exact(q)[0][0], [r[0] for r in exact(k)], [r[0] for r in exact(v)]
    scores = []
    for key in Ks:
        s = Fraction(0)
        for a, b in zip(Q, key):
            s = fma(a, b, s)
        scores.append(rn(s * c))
    minus_infinity = Fraction(-10 ** 9)      # exp2 gives 0 for it, as for -infinity
    y, e, top = [Fraction(0)] * D, Fraction(0), None
    for start in range(0, L, p["segment"]):
        m, l, acc = None, Fraction(0), [Fraction(0)] * D
        for t in range(start, min(start + p["segment"], L), tile):
            keys = range(t, min(t + tile, start + p["segment"], L))
            new = max([scores[i] for i in keys] + ([] if m is None else [m]))
            alpha = exp2(minus_infinity if m is None else rn(m - new))
            l, acc, m = rn(l * alpha), [rn(a * alpha) for a in acc], new
            for i in keys:
                w = rn16(exp2(rn(scores[i] - new)))
                l, acc = rn(l + w), [fma(w, x, a) for x, a in zip(V[i], acc)]
        o, lse = [div(a, l) for a in acc], rn(m + log2(l))
        n = lse if top is None else max(top, lse)
        a, b = exp2(minus_infinity if top is None else rn(top - n)), exp2(rn(lse - n))
        y, e, top = [rn(rn(u * a) + rn(b * x)) for u, x in zip(y, o)], rn(rn(e * a) + b), n
    same_bits([[rn16(div(x, e)) for x in y]], plan.resolve(P_REF["attention"])(q, k, v, np.array([L - 1], np.int32), D ** -0.5)[0])


def test_log_softmax_and_mask():
    x = np.random.default_rng(7).normal(0, 4, (2, 300)).astype(F32)
    unit, want = Fraction(2) ** P["log_softmax"]["fraction_bits"], plan.resolve(P_REF["log_softmax"])(x)
    rows = []
    for r in exact(x):
        m = max(r)
        z = rn(m + log(rn(sum(math.trunc(exp(rn(v - m)) * unit) for v in r)) / unit))
        rows.append([rn(v - z) for v in r])
    same_bits(rows, want)
    want[0, 7] = 0                                                                  # this row adds up to about 2: only "no limit" keeps its tail
    for top_k, top_p in ((20, 0.8), (300, 1.0)):
        for lp, got in zip(exact(want), plan.resolve(P_REF["top_k_top_p_mask"])(want, top_k, top_p)):
            order, before, keep = sorted(range(len(lp)), key=lambda i: (-lp[i], i)), 0, set()
            for rank, i in enumerate(order):
                if rank < top_k and (top_p >= 1 or before <= math.trunc(f32(top_p) * unit)):
                    keep.add(i)
                before += math.trunc(exp(lp[i]) * unit)
            assert keep == set(np.flatnonzero(got > -np.inf))


def test_log_softmax_truncation():
    """200,000 probabilities of 2^-40.4 count as zero; as many of 2^-39.4 count as 2^-40 each and move the sum"""
    unit = Fraction(2) ** P["log_softmax"]["fraction_bits"]
    for low in (-28.0, -27.3):
        n, q = 200000, math.trunc(exp(f32(low)) * unit)
        z = log(rn(math.trunc(exp(Fraction(0)) * unit) + n * q) / unit)
        got = plan.resolve(P_REF["log_softmax"])(np.concatenate([F32([0]), np.full(n, low, F32)])[None])
        same_bits([-z, rn(f32(low) - z)], got[0, :2])


def test_moe_combine():
    rng = np.random.default_rng(9)
    y, w = rng.normal(0, 1, (2, 3, 4, 5)).astype(F32), rng.random((2, 3)).astype(F32)
    w[:, 1] = w[:, 0]
    y[:, 1] = -y[:, 0] * F32(1 + 2.0 ** -20)
    y[:, 2] *= F32(1e-6)
    rows = []
    for t in range(2):
        row = []
        for n in range(5):
            c = []
            for j in range(4):
                acc = Fraction(0)
                for i in range(3):
                    acc = rn(acc + rn(f32(w[t, i]) * f32(y[t, i, j, n])))
                c.append(rn16(acc))
            row.append(rn16(rn(rn(c[0] + c[1]) + rn(c[2] + c[3]))))
        rows.append(row)
    same_bits(rows, plan.resolve(P_REF["moe_combine"])(y, w))


# ------------------------------------------------------------------------------------------------------------ constants
def test_coefficients():
    """Every number of the plan's functions is written in the source of the reference, digit for digit"""
    folder = Path(ops.__file__).parent
    text = " ".join((folder / f).read_text() for f in ("xv_math.h", "core.cpp"))
    there = {float(m) for m in re.findall(r"\d+\.\d*(?:e-?\d+)?|\d+e-\d+", text)} | {int(m, 16) for m in re.findall(r"0x[0-9A-Fa-f]{8}", text)}
    numbers = [abs(v) for op, p in P.items() if op.startswith("fn_") for k, x in p.items() if k not in ("steps", "max_terms") for v in (x if isinstance(x, list) else [x])
               if isinstance(v, float) or k == "seed"]
    assert len(numbers) > 50 and [v for v in numbers if v not in there] == []
