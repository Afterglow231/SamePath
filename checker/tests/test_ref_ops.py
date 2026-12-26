"""The CPU reference against (1) slow exact-integer definitions written here on their own, (2) results a GPU produced.

data/ref_gpu_sample.npz holds inputs and outputs of the engine's XV kernels, recorded on an H100 and cut down to a few
rows per operator. With SAMEPATH_GPU_OPS=<folder of gpu_{math,ops,gemm,attn}_ref.npz> the complete recording is compared too."""
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from samepath_spec.ref import ops

SAMPLE = np.load(Path(__file__).parent / "data" / "ref_gpu_sample.npz")
FULL = os.environ.get("SAMEPATH_GPU_OPS")
MATH = ("exp2", "exp", "rcp", "rsqrt", "sqrt", "log2", "log", "sigmoid", "silu")


def same_bits(got, want):
    got, want = np.asarray(got), np.asarray(want)
    assert got.dtype.itemsize == want.dtype.itemsize and got.size == want.size
    u = {2: np.uint16, 4: np.uint32}[got.dtype.itemsize]
    bad = np.flatnonzero(np.ascontiguousarray(got).view(u).reshape(-1) != np.ascontiguousarray(want).view(u).reshape(-1))
    assert bad.size == 0, f"{bad.size} of {got.size} values differ, first at {bad[0]}"


def bf16(rng, shape, scale=1.0, spread=2.0):
    """Random bf16 bits whose rows differ in size by powers of ten"""
    x = rng.standard_normal(shape) * scale * 10.0 ** rng.uniform(-spread, spread, (*shape[:-1], 1))
    return ops.to_bf16(x.astype(np.float32))


# ------------------------------------------------------------------------------------------------------------ exact definitions
def round_to(v, bits, e_min):
    """A Fraction rounded to nearest, ties to even, with `bits` significant bits and smallest exponent e_min"""
    if v == 0:
        return Fraction(0)
    a, e = abs(v), 0
    while a >= Fraction(2) ** (e + 1):
        e += 1
    while a < Fraction(2) ** e:
        e -= 1
    ulp = Fraction(2) ** (max(e, e_min) - bits + 1)
    return round(v / ulp) * ulp                      # round() of a Fraction is half to even


def test_bf16_rounding():
    x = np.random.default_rng(1).integers(0, 2 ** 32, 20000, dtype=np.uint64).astype(np.uint32).view(np.float32)
    x = np.concatenate([x[np.isfinite(x)], np.array([1 + 2.0 ** -8, 1 + 3 * 2.0 ** -8, 2.0 ** -140, 0.0], np.float32)])
    big = np.abs(x) >= 3.39e38                       # rounds to infinity
    got = ops.to_f32(ops.to_bf16(x))
    assert all(Fraction(float(g)) == round_to(Fraction(float(v)), 8, -126) for g, v in zip(got[~big][-6000:], x[~big][-6000:]))
    assert np.isinf(ops.to_f32(ops.to_bf16(np.array([3.4e38], np.float32)))).all()
    nan = np.array([0x7FFFFFFF, 0xFFFFFFFF, 0x7F800001], np.uint32).view(np.float32)
    assert np.isnan(ops.to_f32(ops.to_bf16(nan))).all()
    every = np.arange(65536).astype(np.uint16)
    v = ops.to_f32(every)
    same_bits(ops.to_bf16(v)[~np.isnan(v)], every[~np.isnan(v)])


def slow_linear(x, w, cells):
    """The definition of the integer GEMM with Python integers and exact fractions"""
    def digits(v):
        m = max(abs(a) for a in v)
        e = int(np.floor(np.log2(m))) if m else 0
        q = [int(Fraction(a) * Fraction(2) ** (21 - e)) for a in v]                 # int() truncates toward zero
        return e, q, [(a + 128) % 256 - 128 for a in q]
    rn32 = lambda v: round_to(v, 24, -126)
    out = np.empty((len(x), len(w)), np.float32)
    kc = x.shape[1] // cells
    for i, a in enumerate(ops.to_f32(x).astype(float)):
        for j, b in enumerate(ops.to_f32(w).astype(float)):
            c = []
            for k in range(cells):
                acc = Fraction(0)
                for s in range(k * kc, (k + 1) * kc, 128):
                    (ea, qa, la), (eb, qb, lb) = digits(a[s:min(s + 128, (k + 1) * kc)]), digits(b[s:min(s + 128, (k + 1) * kc)])
                    exact = sum(p * q for p, q in zip(qa, qb)) - sum(p * q for p, q in zip(la, lb))
                    acc = rn32(acc + rn32(Fraction(exact)) * Fraction(2) ** (ea + eb - 42))
                c.append(round_to(acc, 8, -126))
            total = c[0] if cells == 1 else rn32(rn32(c[0] + c[1]) + rn32(c[2] + c[3]))
            out[i, j] = float(round_to(total, 8, -126))
    return ops.to_bf16(out)


@pytest.mark.parametrize("K,cells", [(100, 1), (384, 1), (1024, 4), (700, 4)])
def test_linear_is_the_exact_integer_definition(K, cells):
    rng = np.random.default_rng(K)
    x, w = bf16(rng, (3, K)), bf16(rng, (5, K), 0.02, 1.0)
    x[1, :128] = 0                                   # a block of zeros
    same_bits(ops.linear(x, w, cells), slow_linear(x, w, cells))


def test_linear_flushes_tiny_weight_blocks():
    rng = np.random.default_rng(3)
    x, w = bf16(rng, (2, 256)), bf16(rng, (2, 256))
    w[0, :128] = ops.to_bf16(np.full(128, 1e-25, np.float32))
    zeroed = w.copy()
    zeroed[0, :128] = 0
    assert ops.count_tiny_blocks(w) == 1
    same_bits(ops.linear(x, w), ops.linear(x, zeroed))


def test_near_zero_rule_needs_whole_blocks():
    """The engine applies the rule to a dense weight only if K is a multiple of 128; it pads a grid cell to whole blocks first"""
    pow2 = lambda e: (e + 127) << 7
    for K, cells, applied in ((128, 1, True), (192, 1, False), (256, 1, True), (100, 1, False), (768, 4, True), (400, 4, True)):
        x, w = np.full((1, K), pow2(20), np.uint16), np.zeros((1, K), np.uint16)
        w[0, -64:] = pow2(-70)
        kept, flushed = (ops.linear(x, w, cells, flush_tiny=f) for f in (False, True))
        assert kept[0, 0] == pow2(-44) and flushed[0, 0] == 0
        same_bits(ops.linear(x, w, cells), flushed if applied else kept)
        same_bits(ops.linear_cells(x, w, cells)[0, -1], ops.to_f32(flushed if applied else kept)[0])
    x, w = np.full((1, 192), pow2(20), np.uint16), np.full((1, 192), pow2(-70), np.uint16)
    assert ops.lm_head(x, w)[0, 0] == 192 * 2.0 ** -50


def test_range_of_the_block_exponents():
    """The limit of linear in the plan: 2^(ea + eb - 42) must be a normal number, and a block of zeros has exponent 0"""
    block = lambda e: np.full((1, 128), 0 if e is None else (e + 127) << 7, np.uint16)
    product = lambda a, b: ops.linear(block(a), block(b), flush_tiny=False)[0, 0]
    assert product(None, -84) == product(-84, None) == product(None, 127) == 0
    assert product(-42, -42) == (-84 + 7 + 127) << 7
    for a, b in ((None, -85), (-86, None), (None, -90), (-42, -43), (-90, 0)):
        with pytest.raises(ValueError):
            product(a, b)
    # what a kernel computes for a zero block and a partner of exponent -86: the bits of the scale are those of -infinity
    scale = np.array([(-86 - 42 + 127) << 23], np.int32).view(np.float32)
    assert np.isneginf(scale[0])
    with np.errstate(invalid="ignore"):
        assert np.isnan(np.float32(0) * scale[0])


def test_undefined_inputs_are_refused():
    x, w = np.zeros((1, 128), np.uint16), np.zeros((1, 128), np.uint16)
    for bits in (0x7FC0, 0x7F80, 0xFF80):            # NaN, +inf, -inf
        bad = x.copy()
        bad[0, 5] = bits
        with pytest.raises(ValueError):
            ops.linear(bad, w)
        with pytest.raises(ValueError):
            ops.linear(x, bad)
    tiny = np.full((1, 128), ops.to_bf16(np.full(1, 1e-30, np.float32))[0])
    with pytest.raises(ValueError):                  # 2^(e_x + e_w - 42) is below the fp32 range
        ops.linear(tiny, tiny, flush_tiny=False)
    with pytest.raises(ValueError):
        ops.log_softmax(np.array([[1.0, np.nan]], np.float32))
    with pytest.raises(TypeError):
        ops.linear(ops.to_f32(x), w)
    with pytest.raises(ValueError):
        ops.linear(x, w[:, :64])
    with pytest.raises(ValueError):
        ops.embed(np.zeros((4, 8), np.uint16), [4])


def _undefined_calls():
    """Every operator with a function that puts one bad value into one of its inputs"""
    rng = np.random.default_rng(4)
    b = lambda *shape: bf16(rng, shape, 1, 0)
    f = lambda *shape: ops.to_f32(b(*shape))
    pos, table, one = np.arange(6), ops.rope_table(6, 16, 1e4), np.ones((6, 1), np.float32)
    return {
        "embed": (lambda t: ops.embed(t, [0]), b(4, 16)), "embed scaled": (lambda t: ops.embed(t, [0], 2.0), b(4, 16)),
        "linear": (lambda x: ops.linear(x, b(3, 16)), b(2, 16)), "lm_head": (lambda w: ops.lm_head(b(3, 16), w), b(2, 16)),
        "all_reduce_tree": (lambda c: ops.all_reduce_tree([b(16), c]), b(16)), "local_tree_sum": (ops.local_tree_sum, f(2, 16)),
        "rmsnorm": (ops.rmsnorm, b(2, 16)), "rmsnorm fp32": (ops.rmsnorm, f(2, 16)), "rmsnorm scale": (lambda w: ops.rmsnorm(b(2, 16), w), b(16)),
        "residual_add": (lambda r: ops.residual_add(b(2, 16), r), b(2, 16)),
        "norm_residual_scale": (lambda r: ops.norm_residual_scale(b(2, 16), b(16), b(2, 16), b(16), b(16), r, b(1)), b(2, 16)),
        "rope": (lambda x: ops.rope(x, pos, table), b(6, 1, 16)),
        "qk_norm_rope": (lambda k: ops.qk_norm_rope(b(6, 1, 16), k, b(16), b(16), pos, table), b(6, 1, 16)),
        "silu_mul": (lambda g: ops.silu_mul(g, b(16)), b(16)), "gelu_mul": (lambda u: ops.gelu_mul(b(16), u), b(16)),
        "sigmoid_gate_mul": (lambda g: ops.sigmoid_gate_mul(b(16), g), b(16)), "softcap": (lambda x: ops.softcap(x, 30.0), f(2, 16)),
        "attention q": (lambda q: ops.attention(q, b(6, 1, 16), b(6, 1, 16), pos, 1.0), b(6, 1, 16)),
        "attention k": (lambda k: ops.attention(b(6, 1, 16), k, b(6, 1, 16), pos, 1.0), b(6, 1, 16)),
        "attention v": (lambda v: ops.attention(b(6, 1, 16), b(6, 1, 16), v, pos, 1.0), b(6, 1, 16)),
        "moe_router": (lambda g: ops.moe_router(g, 2), b(2, 8)),
        "moe_router_gemma4": (lambda s: ops.moe_router_gemma4(b(2, 8), 2, s), b(8)),
        "moe_experts": (lambda x: ops.moe_experts(x, np.zeros((6, 1), np.int32), b(1, 8, 16), b(1, 16, 4), ops.silu_mul), b(6, 16)),
        "moe_combine": (lambda y: ops.moe_combine(y, one), f(6, 1, 4, 16)),
        "moe_shared_gate_add": (lambda x: ops.moe_shared_gate_add(b(6, 4, 16), b(6, 4, 16), x, b(16)), b(6, 16)),
        "temperature_div": (lambda x: ops.temperature_div(x, 0.6), f(2, 16)), "log_softmax": (ops.log_softmax, f(2, 16)),
        "xsum": (ops.xsum, f(2, 16)), "div": (lambda x: ops.div(x, f(16)), f(16)),
    }


@pytest.mark.parametrize("name", _undefined_calls())
def test_nan_and_infinity_are_refused(name):
    call, x = _undefined_calls()[name]
    call(x)                                          # defined as it is
    for bad in (np.nan, np.inf, -np.inf):
        y = x.copy()
        y.reshape(-1)[1] = bad if x.dtype == np.float32 else ops.to_bf16(np.array([bad], np.float32))[0]
        with pytest.raises(ValueError):
            call(y)


def _overflows():
    """Finite inputs with an infinity on the way: name -> (is the result defined?, call)"""
    b = lambda *v: ops.to_bf16(np.array(v, np.float32))
    big = lambda *e: b(*(2.0 ** i for i in e)).reshape(1, -1)
    row = lambda *v: np.array([v], np.float32)
    heads = lambda *e: np.stack([np.append(b(2.0 ** i), np.zeros(15, np.uint16)) for i in e])[:, None]
    attend = lambda q, *k: ops.attention(heads(q), heads(*k), heads(0, 1), [1], 1.0)
    one, square, up = big(0, 0, 0, 0), big(64, 0, 0, 0), 2.0 ** 127
    large = [b(3e38), b(3e38), b(-3e38), b(-3e38)]
    cells = np.zeros((1, 4, 4), np.uint16)
    return {
        # the square of 2^64 is infinite, and a fixed-point sum would convert it to an integer: another one on every kind of chip
        "norm of 2^63": (True, lambda: ops.rmsnorm(big(63, 0, 0, 0))),
        "norm of 2^64": (False, lambda: ops.rmsnorm(square)),
        "norm of fp32 2^64": (False, lambda: ops.rmsnorm(ops.to_f32(square))),
        "infinite sum of squares": (False, lambda: ops.rmsnorm(big(63.5, 63.5, 63.5, 63.5))),
        "norm of heads": (False, lambda: ops.qk_norm_rope(heads(0), heads(64), None, None, [0], ops.rope_table(1, 16, 1e4))),
        "end of a Gemma 4 layer": (False, lambda: ops.norm_residual_scale(square, one, one, one, one, one, b(1))),
        "gate of the shared expert": (False, lambda: ops.moe_shared_gate_add(cells, cells, big(70, 0, 0, 0), big(70, 0, 0, 0)[0])),
        "large scores": (True, lambda: attend(70, 50, 0)),
        "infinite score": (False, lambda: attend(70, 70, 0)),
        "both scores infinite": (False, lambda: attend(70, 70, 70)),
        "sum of 2^127": (True, lambda: ops.xsum(row(up, up, up))),
        "1 / 2^126": (True, lambda: ops.rcp(row(2.0 ** 126))),
        "1 / 2^126.1": (False, lambda: ops.rcp(row(2.0 ** 126.1))),
        "1 / subnormal": (False, lambda: ops.rcp(row(1e-40))),
        "division by 2^127": (False, lambda: ops.div(row(1), row(up))),
        "division by 0": (False, lambda: ops.div(row(1), row(0))),
        "log of 0": (False, lambda: ops.log(row(0))),
        "1 / sqrt(infinity)": (False, lambda: ops.rsqrt(row(np.inf))),
        "silu_mul": (True, lambda: ops.silu_mul(big(100), big(100))),
        "gelu_mul, the cube overflows": (True, lambda: ops.gelu_mul(big(50), big(0))),
        "residual_add": (True, lambda: ops.residual_add(b(3.3e38), b(3.3e38))),
        "rotation": (True, lambda: ops.rope(b(3.3e38, 3.3e38).reshape(1, 1, 2), [0], row(0.7, -0.75))),
        # infinities of both signs meet
        "experts": (False, lambda: ops.moe_combine(row(up, up, -up, -up).reshape(1, 4, 1, 1), np.full((1, 4), 2, np.float32))),
        "reduction": (False, lambda: ops.all_reduce_tree(large)),
        "local sum": (False, lambda: ops.local_tree_sum(np.stack(large))),
        "matrix product": (False, lambda: ops.linear(b(*[1e38] * 128, *[-1e38] * 128)[None], b(*[1e30] * 256)[None])),
    }


@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning", "ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("name", _overflows())
def test_overflow_is_an_infinity_or_refused_but_never_nan(name):
    defined, call = _overflows()[name]
    if not defined:
        with pytest.raises(ValueError):
            call()
        return
    y = call()
    for y in y if isinstance(y, tuple) else (y,):
        assert not np.isnan(ops.to_f32(y) if y.dtype == np.uint16 else y).any()


def test_nan_is_refused_by_functions_and_sampling():
    nan, inf = np.array([[0.0, np.nan]], np.float32), np.array([[0.0, np.inf]], np.float32)
    for name in ops.UNARY:
        with pytest.raises(ValueError):
            ops.unary(name, nan)
    for bad in (nan, inf):
        with pytest.raises(ValueError):
            ops.top_k_top_p_mask(bad)
        with pytest.raises(ValueError):
            ops.sample(bad[0])
    with pytest.raises(ValueError):
        ops.sample(np.full(4, -np.inf, np.float32))
    with pytest.raises(ValueError):
        ops.temperature_div(np.zeros((1, 2), np.float32), 0.0)


# ------------------------------------------------------------------------------------------------------------ rows and positions
def test_attention_row_does_not_depend_on_later_keys_or_other_rows():
    rng = np.random.default_rng(5)
    L, HQ, HK, D = 1100, 4, 2, 32
    q, k, v = bf16(rng, (L, HQ, D), 1, 0), bf16(rng, (L, HK, D), 1, 0), bf16(rng, (L, HK, D), 1, 0)
    whole = ops.attention(q, k, v, np.arange(L), D ** -0.5)
    for p in (0, 1, 63, 64, 511, 512, 700, 1023, 1024, 1099):
        same_bits(ops.attention(q[p:p + 1], k[:p + 1], v[:p + 1], [p], D ** -0.5)[0], whole[p])


def test_attention_window():
    rng = np.random.default_rng(6)
    L, D, W = 1300, 16, 600
    q, k, v = (bf16(rng, (L, 2, D), 1, 0) for _ in range(3))
    p = 1290
    a = ops.attention(q[p:p + 1], k, v, [p], 1.0, window=W)
    k2, v2 = k.copy(), v.copy()
    k2[:p - W + 1] = v2[:p - W + 1] = 0x4000         # keys outside the window must not matter
    same_bits(a, ops.attention(q[p:p + 1], k2, v2, [p], 1.0, window=W))
    k2[p - W + 1] ^= 0x8000                          # the oldest visible key must
    assert (a != ops.attention(q[p:p + 1], k2, v2, [p], 1.0, window=W)).any()
    same_bits(ops.attention(q[:W], k, v, np.arange(W), 1.0, window=W), ops.attention(q[:W], k, v, np.arange(W), 1.0))


def test_attention_is_close_to_softmax():
    rng = np.random.default_rng(7)
    L, D = 900, 64
    q, k, v = (bf16(rng, (L, 1, D), 1, 0) for _ in range(3))
    got = ops.to_f32(ops.attention(q[-1:], k, v, [L - 1], D ** -0.5))[0, 0]
    s = ops.to_f32(k)[:, 0].astype(float) @ ops.to_f32(q)[-1, 0] * D ** -0.5
    p = np.exp(s - s.max())
    want = (p / p.sum()) @ ops.to_f32(v)[:, 0]
    assert np.abs(got - want).max() < 0.02 * np.abs(want).max()


def test_moe_experts_and_combine_match_one_dense_layer_per_expert():
    rng = np.random.default_rng(8)
    T, H, E, inner, k = 6, 256, 5, 176 * 4, 2
    x, gu, down = bf16(rng, (T, H), 1, 0), bf16(rng, (E, 2 * inner, H), 0.02, 0), bf16(rng, (E, H, inner), 0.02, 0)
    w, ids = ops.moe_router(bf16(rng, (T, E), 1, 0), k)
    y = ops.moe_experts(x, ids, gu, down, ops.silu_mul)
    out, cells = ops.moe_combine(y, w), ops.moe_combine(y, w, keep_cells=True)
    same_bits(out, ops.all_reduce_tree(np.moveaxis(cells, 1, 0)))
    for t in range(T):
        for r in range(k):
            g, u = np.split(ops.linear(x[t:t + 1], gu[ids[t, r]]), 2, 1)
            same_bits(y[t, r], ops.linear_cells(ops.silu_mul(g, u), down[ids[t, r]], 4)[0])


def test_router_order_and_ties():
    g = ops.to_bf16(np.array([[1.0, 3.0, 3.0, -2.0, 3.0]], np.float32))
    for w, ids in (ops.moe_router(g, 3), ops.moe_router_gemma4(g, 3, np.full(5, 0x3F80, np.uint16))):
        assert ids.tolist() == [[1, 2, 4]]
        assert np.allclose(w, 1 / 3, atol=1e-6)


def test_top_p_and_sampling():
    p = np.array([[0.5, 0.25, 0.125, 0.125]])
    lp = ops.log_softmax(np.log(p).astype(np.float32))
    kept = lambda **kw: np.flatnonzero(ops.top_k_top_p_mask(lp, **kw)[0] > -np.inf).tolist()
    assert kept(top_p=0.4) == [0] and kept(top_p=0.6) == [0, 1] and kept(top_p=1.0) == [0, 1, 2, 3]
    assert kept(top_k=2) == [0, 1] and kept(top_p=0.8) == [0, 1, 2]                 # equal values: the lower id stays
    over = np.array([[2.0 ** -24, 2.0 ** -24, 1.0, 1e-9, 1e-9]])                    # top_p = 1 sets no limit, although
    over = np.log(over).astype(np.float32)                                          # these add up to more than 2^40 units
    assert (ops.top_k_top_p_mask(over, top_p=1.0) == over).all() and (ops.top_k_top_p_mask(over, top_p=0.999)[0, 3:] == -np.inf).all()
    assert ops.sample(np.array([0.0, 2.0, 2.0], np.float32)) == 1
    n = np.bincount([ops.sample(lp[0], seed=7, position=i) for i in range(4000)], minlength=4) / 4000
    assert np.abs(n - p[0]).max() < 0.03


def test_rope_table_does_not_depend_on_the_fp64_library():
    """Extended precision gives the same fp32 table up to the first position whose fp64 value is too close to a rounding boundary.
    That position is a property of each table; past it the bits belong to the host's pow, cos and sin (see ops.rope_table)."""
    L = np.longdouble
    if np.finfo(L).nmant < 60:
        pytest.skip("no extended precision on this machine")
    # Qwen3-8B; Gemma 4 sliding-window layers; Gemma 4 full-attention layers
    for n, dim, theta, part in ((9489, 128, 1e6, 1.0), (3902, 256, 1e4, 1.0), (5515, 512, 1e6, 0.25)):
        k = int(dim * part) // 2
        inv = np.zeros(dim // 2, L)
        inv[:k] = 1 / L(theta) ** (np.arange(0, 2 * k, 2, dtype=L) / dim)
        a = np.arange(n, dtype=L)[:, None] * inv
        same_bits(ops.rope_table(n, dim, theta, part), np.concatenate([np.cos(a), np.sin(a)], 1).astype(np.float32))


# ------------------------------------------------------------------------------------------------------------ recorded GPU results
@pytest.mark.parametrize("name", MATH)
def test_gpu_math(name):
    same_bits(ops.unary(name, SAMPLE[f"math.{name}.x"]), SAMPLE[f"math.{name}.out"])


def test_gpu_div_and_sum():
    same_bits(ops.div(SAMPLE["math.div.x"], SAMPLE["math.div.b"]), SAMPLE["math.div.out"])
    same_bits(ops.xsum(SAMPLE["math.xsum.x"]), SAMPLE["math.xsum.out"])


def test_gpu_small_operators():
    g = lambda k: SAMPLE[k]
    same_bits(ops.rmsnorm(g("rmsnorm.x"), g("rmsnorm.w")), g("rmsnorm.out"))
    s, res = ops.residual_add(g("rmsnorm.x"), g("rmsnorm.r"))
    same_bits(res, g("rmsnorm.res"))
    same_bits(ops.rmsnorm(s, g("rmsnorm.w")), g("rmsnorm.out_res"))
    same_bits(ops.silu_mul(g("silu_mul.gate"), g("silu_mul.up")), g("silu_mul.out"))
    q, k = ops.qk_norm_rope(g("qk.q"), g("qk.k"), g("qk.wq"), g("qk.wk"), g("qk.pos"), g("qk.table"))
    same_bits(q, g("qk.q_out"))
    same_bits(k, g("qk.k_out"))


@pytest.mark.parametrize("name", ["small", "o", "down"])
def test_gpu_linear(name):
    g = lambda k: SAMPLE[f"linear.{name}.{k}"]
    same_bits(ops.linear(g("x"), g("w"), int(g("cells"))), g("out"))


@pytest.mark.parametrize("name", ["dec1", "ext0", "ext1"])
def test_gpu_attention(name):
    g = lambda k: SAMPLE[f"attention.{name}.{k}"]
    same_bits(ops.attention(g("q"), g("k"), g("v"), g("pos"), 128 ** -0.5), g("out"))


@pytest.mark.skipif(not FULL, reason="SAMEPATH_GPU_OPS is not set")
def test_gpu_full_recording():
    load = lambda n: np.load(Path(FULL) / f"gpu_{n}_ref.npz")
    d = load("math")
    for name in MATH:
        same_bits(ops.unary(name, d["x_" + name]), d["o_" + name])
    same_bits(ops.div(d["x_div"], d["y_div"]), d["o_div"])
    same_bits(ops.xsum(d["x_sum"]), d["o_sum"])
    d = load("ops")
    u = lambda k: d[k].view(np.uint16)
    same_bits(ops.rmsnorm(u("rms_x"), u("rms_w")), d["rms_y0"])
    s, res = ops.residual_add(u("rms_x"), u("rms_r"))
    same_bits(ops.rmsnorm(s, u("rms_w")), d["rms_y1"])
    same_bits(res, d["rms_r1"])
    same_bits(ops.silu_mul(*np.split(u("silu_x"), 2, 1)), d["silu_y"])
    heads = lambda x: x.reshape(len(x), -1, 128)
    q, k = ops.qk_norm_rope(heads(u("qk_q")), heads(u("qk_k")), u("qk_wq"), u("qk_wk"), d["qk_pos"], d["cos_sin"])
    same_bits(q, d["qk_qo"])
    same_bits(k, d["qk_ko"])
    same_bits(ops.log_softmax(d["lsm_x"]), d["lsm_y"])
    same_bits(ops.temperature_div(d["lsm_x"], 0.6), d["lsmt_div"])
    same_bits(ops.log_softmax(ops.temperature_div(d["lsm_x"], 0.6)), d["lsmt_y"])
    d = load("gemm")
    for n in ("small", "qkv", "o", "down"):
        same_bits(ops.linear(d[n + "_x"].view(np.uint16), d[n + "_w"].view(np.uint16), max(1, int(d[n + "_cells"]))), d[n + "_y"])
    d = load("attn")
    for n in ("dec", "pre", "ext"):
        prefix, rows, L = d[n + "_prefix"], d[n + "_qlen"], d[n + "_L"]
        qs, ks = np.r_[0, np.cumsum(rows)], np.r_[0, np.cumsum(L)]
        for b in range(len(L)):
            q, o = (d[n + s][qs[b]:qs[b + 1]].view(np.uint16) for s in ("_q", "_o"))
            k, v = (d[n + s][ks[b]:ks[b + 1]].view(np.uint16) for s in ("_k", "_v"))
            same_bits(ops.attention(q, k, v, np.arange(prefix[b], L[b]), 128 ** -0.5), o)


@pytest.mark.skipif(not os.environ.get("SAMEPATH_ENGINE"), reason="SAMEPATH_ENGINE is not set")
def test_the_support_of_top_p_is_that_of_the_engine():
    """det_nucleus.py of the engine is plain PyTorch, so it runs on a CPU"""
    torch = pytest.importorskip("torch")
    import importlib.util
    from samepath_spec.check import source_scan
    path = os.path.join(source_scan.find_package(os.environ["SAMEPATH_ENGINE"]), "srt/layers/det_nucleus.py")
    spec = importlib.util.spec_from_file_location("det_nucleus", path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    r = np.random.default_rng(3)
    for V, scale in ((1000, 1), (1000, 8), (4099, 3), (17, 0)):                   # scale 0: every probability is the same
        p = torch.softmax(torch.from_numpy((r.standard_normal((6, V)) * scale).astype(np.float32)), -1)
        top_k, top_p = [1, 5, 20, V, V, 3], [1.0, 0.1, 0.5, 0.95, 1.0, 0.0]
        got = np.stack([ops.nucleus_support(row[None], k, q)[0] for row, k, q in zip(p.numpy(), top_k, top_p)])
        ordered, index = p.sort(dim=-1, descending=True, stable=True)
        kept = engine.nucleus_support(ordered, torch.tensor(top_k), torch.tensor(top_p))
        want = torch.zeros_like(kept).scatter(1, index, kept).numpy()
        assert (got == want).all(), (V, scale)
