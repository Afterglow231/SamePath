"""Compare the NumPy evaluation of the GDN plan to the C++ reference.
H200 fixtures exercise diagonal row selection below 2^-103."""
import os
from fractions import Fraction

import numpy as np
import pytest

from samepath_spec import plan
from samepath_spec.ref import gdn, ops

F32, F64, U16 = np.float32, np.float64, np.uint16
P = plan.get("gdn_recurrence")["params"]
CHUNK, BLOCK, D = P["chunk"], P["block"], P["head"]


def same_bits(got, want):
    got, want = np.ascontiguousarray(got), np.ascontiguousarray(want)
    assert got.dtype == want.dtype and got.shape == want.shape
    u = {2: U16, 4: np.uint32}[got.dtype.itemsize]
    bad = np.argwhere(got.view(u) != want.view(u))
    assert len(bad) == 0, f"{len(bad)} of {got.size} values differ, first at {bad[0]}"


# ------------------------------------------------------------------------------------------------------------ arithmetic
def fma(a, b, c):
    """a * b + c rounded once to fp32. The product is exact in fp64. If the fp64 sum is not exact it is moved to the neighbour with an odd
    last bit, towards the exact value; rounding that to fp32 gives the same as rounding the exact value (round to odd)."""
    p, c = np.broadcast_arrays(np.multiply(a, b, dtype=F64), np.asarray(c, F64))
    s = np.ascontiguousarray(p + c)
    t = s - p
    error = (p - (s - t)) + (c - t)
    even = s.view(np.int64) & 1 == 0
    return np.where((error != 0) & even, np.nextafter(s, np.copysign(np.inf, error)), s).astype(F32)


def chain(a, b, acc=0.0):
    """The matrix a @ b: per element one fma after the other over the inner index, from acc"""
    for j in range(a.shape[1]):
        acc = fma(a[:, j, None], b[None, j], acc)
    return acc


def bf16(x):
    """fp32 values rounded to bf16, held in fp32"""
    return ops.to_f32(ops.to_bf16(np.ascontiguousarray(x)))


def fn_sum(x):
    """One sum per column of x"""
    return ops.xsum(np.ascontiguousarray(x.T))


# ------------------------------------------------------------------------------------------------------------ the steps
def inverse_row(r, A, inv, triton):
    """Row r of (I + A)^-1. A(rows, columns) gives a part of A, inv holds the rows above."""
    s, first = r // BLOCK, r - r % BLOCK
    row = np.zeros(CHUNK, F32)
    n = F32(0) - A([r], range(first, r))[0] if r > first else np.zeros(0, F32)
    if triton and r - first >= 2:                    # an earlier form of the Triton kernels: a loop over rows 2, 3, ... of a block
        n = fn_sum(n[None])
    for c in range(r - first):
        below = slice(first + c + 1, r)
        row[first + c] = n[c] + (fn_sum((n[c + 1:] * inv[below, first + c])[:, None])[0] if r > first + c + 1 else F32(0))
    row[r] = 1
    rows, own = range(first, r + 1), row[None, first:r + 1].copy()
    block = lambda q: slice(q * BLOCK, (q + 1) * BLOCK)
    for p in range(s):
        if p == s - 1:
            x = chain(chain(own, A(rows, range(CHUNK)[block(p)])), inv[block(p), block(p)])
        else:
            t = 0.0
            for q in range(p, s):
                t = chain(A(rows, range(CHUNK)[block(q)]), inv[block(q), block(p)], t)
            x = chain(own, t)
        row[block(p)] = F32(0) - x[0]
    return row


def recurrence(q, k, v, g, beta, S, triton=False):
    """gdn_recurrence of one value head; everything fp32 -> output bf16 bits [T, 128], state"""
    out, scale = np.empty((len(q), D), U16), F32(P["scale"])
    for c0 in range(0, len(q), CHUNK):
        rows = slice(c0, c0 + CHUNK)
        Q, K, V, b, S16 = q[rows], k[rows], v[rows], beta[rows], bf16(S)
        dots = chain(K, K.T)
        inv, N = np.zeros((CHUNK, CHUNK), F32), np.zeros((CHUNK, D), F32)
        for r in range(len(Q)):
            seen = slice(0, r + 1)
            G = gdn.cumsum(g[rows][seen])
            A = lambda i, j: (dots[np.ix_(i, j)] * gdn.safe_exp(G[i][:, None] - G[j][None])) * b[i][:, None]
            inv[r] = inverse_row(r, A, inv, triton)
            a = bf16(inv[None, r, seen])
            u = bf16(chain(a, bf16(V[seen] * b[seen, None])))
            w = bf16(chain(a, bf16((K[seen] * b[seen, None]) * ops.exp(G)[:, None])))
            N[r] = u[0] - chain(w, S16)[0]
            o, qk = chain(Q[None, r], S16)[0], chain(Q[None, r], K[seen].T)
            m = chain(bf16(qk * gdn.safe_exp(G[r] - G)), bf16(N[seen]))[0]
            m = m + F32(0) if r < CHUNK - 1 else m
            out[c0 + r] = ops.to_bf16((o * ops.exp(G[None, r])) * scale + m * scale)
        if len(Q) == CHUNK:
            S = (F32(0) + S) * ops.exp(G[-1:]) + chain(K.T, bf16(N * gdn.safe_exp(G[-1] - G)[:, None]))
    return out, S


def compare(q, k, v, g, beta, state=None, triton=False):
    """(outputs, state values) that differ between the steps above and the reference, for one head"""
    y, S = gdn.gdn_recurrence(q, k, v, g, beta, state)
    S0 = np.zeros((D, D), F32) if state is None else state[0]
    out, end = recurrence(*(ops.to_f32(x[:, 0]) for x in (q, k, v)), g[:, 0], beta[:, 0], S0, triton)
    assert out.shape == y[:, 0].shape and end.dtype == S.dtype
    return int((out != y[:, 0]).sum()), int((end.view(np.uint32) != S[0].view(np.uint32)).sum())


# ------------------------------------------------------------------------------------------------------------ tests
def test_fma_rounds_once():
    """Against exact fractions, on sums that lie next to the middle of two fp32 numbers and on subnormal results"""
    rng = np.random.default_rng(1)
    a, b = rng.uniform(1, 2, (2, 6000)).astype(F32)
    a[:2000], b[:2000] = 1 + (2 * rng.integers(0, 500, (2, 2000)) + 1) * 2.0 ** -12          # the product is the middle of two fp32 numbers
    c = (rng.choice([-1, 1], 6000) * np.exp2(rng.integers(-60, 60, 6000))).astype(F32)
    a[4000:] *= F32(2.0 ** -130)
    c[4000:] = 0
    exact = [Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z)) for x, y, z in zip(a, b, c)]

    def nearest(x):
        e = max(x.numerator.bit_length() - x.denominator.bit_length() - 25, -149)
        while abs(x) / Fraction(2) ** e >= 2 ** 24:
            e += 1
        return float(round(x / Fraction(2) ** e) * Fraction(2) ** e)
    want = np.array([nearest(x) for x in exact], F32)
    same_bits(fma(a, b, c), want)
    assert ((a.astype(F64) * b + c).astype(F32) != want).any()                  # two roundings, fp64 and then fp32, are not enough


def heads(x):
    """fp32 vectors [T, 128] of one head, normalised, as bf16 bits"""
    return gdn.gdn_l2norm(ops.to_bf16(np.ascontiguousarray(x[:, None])))


@pytest.mark.parametrize("low, high", [(-3, 1), (-14, -6), (-1, 5)], ids=["ordinary", "slow decay", "fast decay"])
def test_recurrence(low, high):
    """70 rows: a whole chunk with a state before it, the state update, and a partial chunk. |g| is between 2^low and 2^high."""
    rng, T = np.random.default_rng(high - low), 70
    q, k, v, S = (rng.normal(size=s).astype(F32) for s in ((T, D), (T, D), (T, 1, D), (1, D, D)))
    v *= np.exp2(rng.integers(-6, 6, (T, 1, 1))).astype(F32)
    g = -np.exp2(rng.uniform(low, high, (T, 1))).astype(F32)
    beta = bf16((1 / (1 + np.exp(-2 * rng.normal(size=(T, 1))))).astype(F32))
    assert compare(heads(q), heads(k), ops.to_bf16(v), g, beta, S) == (0, 0)


@pytest.mark.parametrize("seed", range(3))
def test_recurrence_where_large_terms_cancel(seed):
    """The keys are almost parallel, beta is 1, the values are small, and every token reads the key that it has just written: what it reads
    is what is left of large terms. So a difference in the last fp32 bit of any step reaches the output."""
    rng, T = np.random.default_rng(seed), 70
    k = rng.normal(size=(1, D)) + 0.1 * rng.normal(size=(T, D))
    v, g, S = (rng.normal(size=s) * c for s, c in (((T, 1, D), 1e-3), ((T, 1), 1e-3), ((1, D, D), 1.0)))
    k = heads(k.astype(F32))
    assert compare(k, k, ops.to_bf16(v.astype(F32)), -np.abs(g).astype(F32), np.ones((T, 1), F32), S.astype(F32)) == (0, 0)


def test_signs_of_zero():
    """-0 + -0 is the only sum of zeros that is -0. The engine starts its sums at +0 or adds an empty row, so it gives +0 here."""
    tiny = F32(2.0 ** -80)
    q, k, v, beta = np.zeros((1, 1, D), F32), np.zeros((1, 1, D), F32), np.full((1, 1, D), 2.0 ** -100, F32), np.ones((1, 1), F32)
    q[0, 0, :2], k[0, 0, 0] = [-(2.0 ** -60), 1], 1
    S = np.zeros((1, D, D), F32)
    S[0, 1] = -1                                                       # o < 0 and exp(g) = 0: o exp(g) = -0; the read-out of the chunk is -2^-160
    x = [ops.to_bf16(a) for a in (q, k, v)]
    assert compare(*x, np.full((1, 1), -100, F32), beta, S) == (0, 0)
    assert (gdn.gdn_recurrence(*x, np.full((1, 1), -100, F32), beta, S)[0] == 0).all()

    k = np.full((CHUNK, 1, D), tiny)
    k[:, 0, 0] = 1
    k, v = ops.to_bf16(k), ops.to_bf16(np.full((CHUNK, 1, D), -tiny))
    x = k, k, v, np.full((CHUNK, 1), -0.01, F32), np.ones((CHUNK, 1), F32), np.full((1, D, D), -0.0, F32)
    assert compare(*x) == (0, 0)
    assert (gdn.gdn_recurrence(*x)[1][0, 1:].view(np.uint32) == 0).all()


def test_small_operators():
    """gdn_conv, gdn_gate, gdn_l2norm and gdn_out"""
    rng = np.random.default_rng(2)
    wide = lambda *shape: ops.to_bf16((rng.normal(size=shape) * np.exp2(rng.uniform(-8, 6, shape))).astype(F32))
    f = ops.to_f32
    x, w = wide(30, 64), wide(64, 4)
    rows, acc = np.concatenate([np.zeros((3, 64), U16), x]), np.zeros((30, 64), F32)
    for j in range(plan.get("gdn_conv")["params"]["taps"]):
        acc = acc + bf16(f(rows[j:j + 30]) * f(w[:, j]))
    same_bits(gdn.gdn_conv(x, w), ops.to_bf16(ops.silu(acc)))

    a, b, a_log, dt = wide(40, 8), wide(40, 8), ops.to_bf16(rng.normal(size=8).astype(F32)), wide(8)
    g, beta = gdn.gdn_gate(a, b, a_log, dt)
    s, limit = f(a) + f(dt), F32(plan.get("gdn_gate")["params"]["softplus_threshold"])
    same_bits(g, -ops.exp(f(a_log)) * np.where(s <= limit, ops.log(F32(1) + ops.exp(np.minimum(s, limit))), s))
    same_bits(beta, bf16(ops.sigmoid(f(b))))

    x, z, w = wide(20, D), wide(20, D), wide(D)
    eps = F32(plan.get("gdn_l2norm")["params"]["eps"])
    total = ops.xsum(f(x) * f(x))
    same_bits(gdn.gdn_l2norm(x), ops.to_bf16(ops.div(f(x), ops.sqrt(total + eps)[:, None])))
    norm = (f(x) * ops.rsqrt(total * F32(1 / D) + eps)[:, None]) * f(w)
    same_bits(gdn.gdn_out(x[:, None], z, w), ops.to_bf16(norm * (f(z) * ops.sigmoid(f(z)))))


def decayed_solve(g2):
    """8 tokens; token 2 decays by exp(g2), so its row of the solve, and its output, are that small. Use it as an operator test of every
    engine kernel of gdn_recurrence: g2 = -84 separates the two forms below."""
    rng, T, e = np.random.default_rng(1), 8, np.eye(D, dtype=F32)
    first = rng.normal(size=D).astype(F32)
    k, q, v = np.zeros((3, T, 1, D), F32)
    k[0, 0], k[1, 0, :2], k[2, 0], k[3:, 0] = first, [first[1], -first[0]], first + F32(0.3) * rng.normal(size=D).astype(F32), e[5]
    q[:, 0] = e[9]
    q[2, 0] = k[2, 0] - first * (k[2, 0] @ first / (first @ first))      # token 2 reads what the solve leaves, not token 0
    v[0, 0] = 4 * rng.normal(size=D)
    g, beta = np.full((T, 1), -0.01, F32), np.full((T, 1), 0.99609375, F32)
    g[2] = g2
    return gdn.gdn_l2norm(ops.to_bf16(q)), gdn.gdn_l2norm(ops.to_bf16(k)), ops.to_bf16(v), g, beta


def test_the_solve_keeps_tiny_values():
    """The reference follows the plan; the form that passes n_j and n_c through fn_sum gives other bits here."""
    x = decayed_solve(-84.0)
    assert compare(*x) == (0, 0)
    different, _ = compare(*x, triton=True)
    assert different > 100
    small = np.array([[1.2345678 * 2.0 ** -100], [1.2345678 * 2.0 ** -120]], F32)
    assert [int(b) for b in ops.xsum(small).view(np.uint32) - small[:, 0].view(np.uint32)] == [0, 2 ** 32 - 0x651]


def test_the_solve_of_the_engine_on_a_gpu():
    """(I + A)^-1 of seven windows, five of them with tiny values. `inverse`: gdn_incr_kkt_row_kernel and xv_kkt_rows_launch gave these bits,
    `chunk`: chunk_gated_delta_rule_fwd_kkt_solve_kernel, `before`: an earlier version of gdn_incr_kkt_row_kernel."""
    z = np.load(os.path.join(os.path.dirname(__file__), "data", "gdn_solve_h200.npz"))
    changed = []
    for w, last in enumerate(z["R"]):
        n = last + 1
        k, g, b = ops.to_f32(z["K"][w, :n]), z["G"][w, :n], z["B"][w, :n]
        a = (chain(k, k.T) * gdn.safe_exp(g[:, None] - g[None])) * b[:, None]
        for triton, stored in ((False, "inverse"), (True, "before")):
            inv = np.zeros((CHUNK, CHUNK), F32)
            for r in range(n):
                inv[r] = inverse_row(r, lambda i, j: a[np.ix_(i, j)], inv, triton)
            assert np.array_equal(inv.view(np.uint32), z[stored][w].view(np.uint32)), (w, stored)
            if not triton:
                assert np.array_equal(ops.to_bf16(inv), z["chunk"][w])
        changed.append(bool((z["inverse"][w] != z["before"][w]).any()))
    assert changed == [False, True, True, True, False, True, True]


def test_both_forms_of_the_solve_agree_on_larger_values():
    for g2 in (-1.0, -30.0, -60.0):
        assert compare(*decayed_solve(g2)) == compare(*decayed_solve(g2), triton=True) == (0, 0)
