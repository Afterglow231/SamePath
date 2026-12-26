"""The operators of the XV plan, one function per operator, on the CPU.

Arrays: a bf16 array is a numpy uint16 array of its bits; fp32 arrays are numpy float32. Letters in shapes: T or M rows (tokens),
H hidden size, HQ / HK query and key heads, D head size, V vocabulary, E experts. Every function treats its rows
independently: a result does not depend on the batch, and prefill, decode and verification are the same computation.

Single fp32 additions, multiplications and IEEE divisions are written in numpy (one rounding each); everything longer is in core.cpp.

Where the plan defines no result, an operator raises ValueError. That is the case for an input with NaN or infinity, and for finite but
huge inputs if an infinity on the way reaches a step that is not defined for it: the fixed-point sums (chips convert infinity to
different integers), 1 / sqrt, 1 / x, a score of the attention, or a difference of infinities, which is NaN. If every step is defined, a
result that is too large is an infinity, as in IEEE 754.

A process that does not do IEEE fp32 arithmetic is refused with RuntimeError, see build.check. The check runs before every call of
core.cpp and for every array that numpy computes with here."""
import ctypes
import functools

import numpy as np

from . import build

F32, U16, I32, I64 = np.float32, np.uint16, np.int32, np.int64
LOG2E = 1.4426950408889634
# the order of `unary` in core.cpp
UNARY = ("exp2", "exp", "log2", "log", "rcp", "rsqrt", "sqrt", "sigmoid", "silu", "tanh", "erf", "gelu_tanh", "gelu_erf",
         "softplus")
_library = None


def use_library(lib):
    """Run on another build of core.cpp (tests compare builds); None goes back to the default one."""
    global _library
    _library = lib


def _lib(name="core"):
    """The compiled library, after a check of the arithmetic of this thread and of the threads it uses"""
    lib = _library if _library is not None and name == "core" else build.load(name)
    build.check(lib)
    return lib


def _call(name, *args, check=True, library="core"):
    """Call the C++ part: arrays as pointers, ints as long, floats as fp32, None as null. It returns the number of undefined results."""
    conv = []
    for a in args:
        if a is None:
            conv.append(ctypes.c_void_p(None))
        elif isinstance(a, np.ndarray):
            conv.append(a.ctypes.data_as(ctypes.c_void_p))
        elif isinstance(a, float):
            conv.append(ctypes.c_float(a))
        else:
            conv.append(ctypes.c_long(int(a)))
    f = getattr(_lib(library), name)
    f.restype = ctypes.c_long
    n = f(*conv)
    if check and n:
        raise ValueError(f"{name}: the plan defines no result for {n} place(s): NaN, infinity, or a value outside the range of a step")
    return n


def _arr(a, dtype, ndim=None):
    """a as a contiguous array; a wrong dtype or number of dimensions is an error, never a silent conversion"""
    a = np.asarray(a)
    if a.dtype != dtype or (ndim is not None and a.ndim != ndim):
        raise TypeError(f"expected {np.dtype(dtype).name} with {ndim or 'any'} dimensions, got {a.dtype.name} {a.shape}")
    return np.ascontiguousarray(a)


def _same(what, a, b):
    if a != b:
        raise ValueError(f"{what}: {a} and {b} do not match")


def set_threads(n):
    """Threads of the C++ part. Changes the speed only."""
    _call("set_threads", n)


# ------------------------------------------------------------------------------------------------------------ number formats
def to_f32(x):
    """bf16 -> fp32, exact"""
    return (_arr(x, U16).astype(np.uint32) << 16).view(F32)


def to_bf16(x, check=False):
    """fp32 -> bf16, round to nearest, ties to even. A NaN stays a NaN; the operators below pass check=True, which refuses it."""
    x = _arr(x, F32)
    y = np.empty(x.shape, U16)
    _call("round_to_bf16", x, x.size, y, check=check)
    return y


def _finite(x):
    """x itself, a bf16 or fp32 array; NaN and infinity are refused"""
    _lib()                                           # numpy is going to compute with x on this thread
    x = np.asarray(x)
    if not (((x & 0x7F80) != 0x7F80).all() if x.dtype == U16 else np.isfinite(x).all()):
        raise ValueError("the plan defines no result for an input with NaN or infinity")
    return x


def _f32(x):
    """fp32 values of a finite bf16 or fp32 array"""
    x = _finite(x)
    return to_f32(x) if x.dtype == U16 else _arr(x, F32)


def unary(name, x):
    """One of the fp32 functions of xv_math.h (see UNARY), element by element. Infinity is allowed where the function is defined for it
    (exp2(-inf) is 0). rsqrt, log2 and log take positive normal numbers only, and rcp numbers of size 2^-126 to 2^126."""
    x = _arr(x, F32)
    if np.isnan(x).any():
        raise ValueError(f"{name}: the plan defines no result for NaN")
    y = np.empty_like(x)
    _call("unary", x, x.size, UNARY.index(name), y)
    return y


exp2, exp, log2, log, rcp, rsqrt, sqrt, sigmoid, silu, tanh, erf, gelu_tanh, gelu_erf, softplus = (
    functools.partial(unary, name) for name in UNARY)


def div(a, b):
    """The plan's software division (xv_div); it can differ from the IEEE quotient in the last bit"""
    a, b = np.broadcast_arrays(_f32(a), _f32(b))
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    y = np.empty_like(a)
    _call("div_", a, b, a.size, y)
    return y


def xsum(x):
    """Order-independent sum of every row of x [M, N] (64-bit fixed point, one rounding to fp32)"""
    x = _arr(_finite(x), F32, 2)
    y = np.empty(x.shape[0], F32)
    _call("row_sum", x, *x.shape, y)
    return y


# ------------------------------------------------------------------------------------------------------------ linear layers
def _linear(x, w, cells, flush_tiny, want16, want_cells):
    x, w = _arr(x, U16, 2), _arr(w, U16, 2)
    (M, K), (N, Kw) = x.shape, w.shape
    _same("columns of x and w", K, Kw)
    if cells not in (1, 2, 4) or K % cells:
        raise ValueError(f"{K} columns cannot be cut into {cells} grid cells")
    if flush_tiny is None:
        flush_tiny = cells > 1 or K % 128 == 0
    y = np.empty((M, N), U16) if want16 else None
    c = np.empty((M, cells, N), F32) if want_cells else None
    if M and N:
        _call("linear", x, w, M, K, N, cells, int(flush_tiny), y, c)
    return y, c


def linear(x, w, cells=1, flush_tiny=None):
    """x [M, K] bf16 times w [N, K] bf16 -> [M, N] bf16.

    Values are cut into integers of 22 bits that share one power of two per 128 columns; every block's dot product is an exact
    integer sum, rounded once to fp32; the blocks are added in fp32 in increasing K; the result is rounded to bf16.
    cells = 4 is the form of the layers that are split by K over GPUs (o_proj, down_proj): four equal K ranges are computed
    separately, each rounded to bf16, then added as (c0 + c1) + (c2 + c3) in fp32 and rounded once.
    flush_tiny: weight blocks below 2^-64 count as zero. None: where the engine does it for a dense layer, that is with grid cells (it pads
    them with zero columns to whole blocks) or if K is a multiple of 128; it skips the rule for any other K. False: never, as for the
    routed experts. True: always; for one grid cell on its own, whose padding this function cannot see."""
    return _linear(x, w, cells, flush_tiny, True, False)[0]


def linear_cells(x, w, cells, flush_tiny=None):
    """The grid cells of linear, [M, cells, N] fp32, before they are rounded and added"""
    return _linear(x, w, cells, flush_tiny, False, True)[1]


def lm_head(h, w):
    """Logits of rows h [M, H] bf16 with the output matrix w [V, H]: a linear layer whose bf16 results are held in fp32"""
    return to_f32(linear(h, w))


def count_tiny_blocks(w):
    """How many 128-wide blocks of w [N, K] are not zero but below 2^-64: those that count as zero where the rule flush_tiny applies"""
    w = _arr(w, U16, 2)
    return _call("count_tiny_blocks", w, *w.shape, check=False)


def all_reduce_tree(parts):
    """The reduction of a layer that is split over R = 1, 2 or 4 GPUs. parts: one array per GPU in rank order.

    fp32 parts are partial sums: a GPU with several grid cells adds its own bf16 cells in tree order and does not round
    (local_tree_sum). bf16 parts are single cells. Every GPU computes p0, p0 + p1 or (p0 + p1) + (p2 + p3) in fp32 and rounds
    once to bf16. The four cells are the same for every R, so R does not change the result."""
    p = np.stack([_f32(a) for a in parts])
    if len(p) not in (1, 2, 4):
        raise ValueError(f"the tree is defined for 1, 2 or 4 parts, not {len(p)}")
    y = np.empty(p.shape[1:], U16)
    _call("all_reduce_tree", p, len(p), p[0].size, y)
    return y


def local_tree_sum(cells):
    """One GPU's partial sum before all_reduce_tree: its bf16 cells [C, ...] added in fp32 in tree order, not rounded"""
    c = _f32(cells)
    if len(c) not in (1, 2, 4):
        raise ValueError(f"the tree is defined for 1, 2 or 4 cells, not {len(c)}")
    y = c[0] if len(c) == 1 else c[0] + c[1] if len(c) == 2 else (c[0] + c[1]) + (c[2] + c[3])
    if np.isnan(y).any():
        raise ValueError("the cells overflow to infinities of both signs: the plan defines no result")
    return y


# ------------------------------------------------------------------------------------------------------------ embedding, norms
def embed(table, ids, scale=None):
    """Rows ids of the table [V, H] bf16. scale (Gemma: sqrt(H)): one fp32 multiplication, rounded to bf16"""
    ids = np.asarray(ids)
    if ids.size and not 0 <= ids.min() <= ids.max() < len(table):
        raise ValueError(f"token id outside the vocabulary of {len(table)}")
    h = np.ascontiguousarray(_finite(table[ids]))
    return h if scale is None else to_bf16(to_f32(h) * F32(scale), check=True)


def rmsnorm(x, w=None, eps=1e-6, rounded=True):
    """(x * rsqrt(mean(x^2) + eps)) * w over the last axis; the sum of squares is xsum. x bf16, or fp32 straight from
    residual_add; w bf16 [N] or None. rounded=False returns the fp32 values (Gemma 4 adds two norms before it rounds)."""
    s = _f32(x)
    N = s.shape[-1]
    f = None if w is None else _f32(w).reshape(-1)
    if f is not None:
        _same("width of x and its scale", N, f.size)
    y = np.empty_like(s)
    _call("rmsnorm", s, f, s.size // N, N, float(eps), y)
    return to_bf16(y, check=True) if rounded else y


def residual_add(x, r):
    """x + r in fp32. Returns (the fp32 sum, the same rounded to bf16): the next norm reads the unrounded sum, the residual
    stream keeps the rounded one."""
    s = _f32(x) + _f32(r)
    return s, to_bf16(s, check=True)


def norm_residual_scale(x1, w1, x2, w2, w3, r, scale, eps=1e-6):
    """End of a Gemma 4 layer: (norm(norm(x1) + norm(x2)) + r) * scale with the norm scales w1, w2, w3. fp32 throughout, one
    rounding to bf16 at the end. x1: dense MLP, x2: experts, r: residual, scale: the layer's bf16 scalar [1]."""
    y = rmsnorm(x1, w1, eps, rounded=False) + rmsnorm(x2, w2, eps, rounded=False)
    y = rmsnorm(y, w3, eps, rounded=False) + _f32(r)
    return to_bf16(y * _f32(scale), check=True)


# ------------------------------------------------------------------------------------------------------------ rotary embedding
def rope_table(n, dim, theta, partial=1.0):
    """[n, dim] fp32: cos | sin of position / theta^(2 i / dim), computed in fp64 and rounded once.

    The engine builds its table with torch in fp64 on the host, so the last bit of pow, cos and sin belongs to the host's library.
    It matters only where the fp64 value lies almost exactly between two fp32 numbers. This function and the engine's table
    (torch 2.13 on x86 with AVX2 or AVX-512) are equal below position 9,685 for Qwen3-8B and below 4,527 for Gemma 4; over
    131,072 positions 86 to 251 entries differ. rope rounds to bf16, so such a difference rarely gets further: a Gemma 4 answer after
    8,192 prompt tokens came out the same with both tables. To rule it out, give the model the engine's own table (rope_table=).
    partial < 1 (Gemma 4 full attention): only that part of the pairs turns."""
    _lib()                                           # the rounding mode of this thread also decides fp64 results
    k = int(dim * partial) // 2
    inv = np.zeros(dim // 2)
    inv[:k] = 1.0 / float(theta) ** (np.arange(0, 2 * k, 2, dtype=np.float64) / dim)
    angle = np.arange(n, dtype=np.float64)[:, None] * inv
    return np.concatenate([np.cos(angle), np.sin(angle)], 1).astype(F32)


def rope(x, pos, table):
    """x [T, heads, D] bf16 turned by the table rows pos [T]: x1' = fma(x1, cos, -(x2 sin)), x2' = fma(x2, cos, x1 sin)"""
    x, pos, table = _arr(_finite(x), U16, 3), _arr(np.asarray(pos, I32), I32, 1), _arr(_finite(table), F32, 2)
    _same("rows of x and pos", len(x), len(pos))
    _same("head size of x and the table", x.shape[2], table.shape[1])
    if pos.size and not 0 <= pos.min() <= pos.max() < len(table):
        raise ValueError(f"position outside the rotary table of {len(table)} rows")
    y = np.empty_like(x)
    _call("rope", x, pos, table, *x.shape, y)
    return y


def qk_norm_rope(q, k, wq, wk, pos, table, eps=1e-6):
    """Query and key heads [T, HQ, D], [T, HK, D] bf16: rmsnorm of every head, rounded to bf16, then rope"""
    return rope(rmsnorm(q, wq, eps), pos, table), rope(rmsnorm(k, wk, eps), pos, table)


# ------------------------------------------------------------------------------------------------------------ activations
def silu_mul(gate, up):
    """silu(gate) * up, bf16 in and out, fp32 between"""
    return to_bf16(silu(_f32(gate)) * _f32(up), check=True)


def gelu_mul(gate, up, approximate="tanh"):
    """gelu(gate) * up. approximate "tanh" (Gemma 4 dense MLP) or "none", the erf form (Gemma 4 experts)"""
    f = {"tanh": "gelu_tanh", "none": "gelu_erf"}[approximate]
    return to_bf16(unary(f, _f32(gate)) * _f32(up), check=True)


def sigmoid_gate_mul(x, gate):
    """x * sigmoid(gate), element by element (Qwen3.6: the gate on the attention output); the sigmoid is not rounded to bf16"""
    return to_bf16(_f32(x) * sigmoid(_f32(gate)), check=True)


def softcap(x, cap):
    """cap * tanh(x / cap) on fp32 logits, with the plan's division and tanh; not rounded to bf16"""
    x = _f32(x)
    return F32(cap) * tanh(div(x, np.full(1, cap, F32)))


# ------------------------------------------------------------------------------------------------------------ attention
def attention(q, k, v, pos, scale, tile=None, window=None):
    """q [Q, HQ, D] bf16 at positions pos [Q] over k, v [L, HK, D] bf16 at positions 0..L-1 -> [Q, HQ, D] bf16.

    A query sees the keys at positions <= its own, or only the last `window` of them. scale multiplies the scores (1 / sqrt(D)
    for Qwen3, 1 for Gemma 4); it is multiplied by log2(e) here because the softmax works in base 2. Keys are taken in
    segments of 512 and tiles of 64 (32 for heads of 512) from absolute position 0, so a row's result depends only on its
    position and on the keys and values before it."""
    q, k, v = (_arr(_finite(a), U16, 3) for a in (q, k, v))
    pos = _arr(np.asarray(pos, I32), I32, 1)
    (Q, HQ, D), (L, HK, Dk) = q.shape, k.shape
    _same("shape of k and v", k.shape, v.shape)
    _same("head size of q and k", D, Dk)
    _same("rows of q and pos", Q, len(pos))
    _same("query heads modulo key heads", HQ % HK, 0)
    if Q and not 0 <= pos.min() <= pos.max() < L:
        raise ValueError(f"query position outside the {L} keys")
    tile = tile or (64 if D <= 256 else 32)
    if not 0 < tile <= 64 or 512 % tile:
        raise ValueError(f"tile {tile}")
    o = np.empty_like(q)
    # the product with log2(e) is formed in fp64 and rounded to fp32 once, as the engine passes it to its kernels
    _call("attention", q, pos, k, v, Q, HQ, L, HK, D, float(scale * LOG2E), tile, -1 if window is None else window - 1, o)
    return o


# ------------------------------------------------------------------------------------------------------------ experts
def _router(logits, k, scale):
    g = _arr(_finite(logits), U16, 2)
    if not 0 < k <= g.shape[1]:
        raise ValueError(f"{k} of {g.shape[1]} experts")
    w, ids = np.empty((len(g), k), F32), np.empty((len(g), k), I32)
    _call("moe_router", g, scale, *g.shape, k, w, ids)
    return w, ids


def moe_router(logits, k):
    """The k experts of every row of router logits [T, E] bf16 -> (weights fp32 [T, k], ids int32 [T, k]), best first.
    p = exp(logit - largest logit); ordered by p, equal values by the lower id; w_i = p_i / (p_0 + p_1 + ... in rank order)."""
    return _router(logits, k, None)


def moe_router_gemma4(logits, k, per_expert_scale):
    """Gemma 4's rule: ordered by logit; w_i = p_i / xsum(p over the k experts), times per_expert_scale [E] bf16 of the expert"""
    scale = _arr(_finite(per_expert_scale), U16, 1)
    _same("experts", np.shape(logits)[1], len(scale))
    return _router(logits, k, scale)


def moe_experts(x, ids, gate_up, down, act, cells=4):
    """Outputs of the selected experts: x [T, H] bf16, ids [T, k] -> [T, k, cells, H] fp32, not rounded.

    gate_up [E, 2 I, H] and down [E, H, I] bf16 (anything that can be indexed by the expert). Per expert: a linear layer to
    (gate | up), act(gate, up) rounded to bf16, then the K-grid cells of the down projection."""
    T, k = ids.shape
    if ids.size and ids.min() < 0:
        raise ValueError(f"expert id {ids.min()}")
    y = np.empty((T, k, cells, x.shape[1]), F32)
    for e in np.unique(ids):
        row, rank = np.nonzero(ids == e)
        # expert weights are used as stored: the engine does not flush their tiny blocks
        g, u = np.split(linear(x[row], np.ascontiguousarray(gate_up[e]), flush_tiny=False), 2, axis=1)
        y[row, rank] = linear_cells(act(g, u), np.ascontiguousarray(down[e]), cells, flush_tiny=False)
    return y


def moe_combine(y, w, keep_cells=False):
    """Expert outputs y [T, k, cells, N] fp32 weighted by w [T, k] fp32 -> [T, N] bf16. Per cell: products added in rank order in
    fp32, rounded to bf16; then the cells are added as a tree and rounded once. keep_cells: stop before the tree and return the
    bf16 cells [T, cells, N] (a model with a shared expert adds its cells first)."""
    y, w = _arr(_finite(y), F32, 4), _arr(_finite(w), F32, 2)
    T, k, C, N = y.shape
    _same("rows and ranks of y and w", (T, k), w.shape)
    c = np.empty((T, C, N), U16) if keep_cells else None
    o = None if keep_cells else np.empty((T, N), U16)
    _call("moe_combine", y, w, T, k, C, N, c, o)
    return c if keep_cells else o


def moe_shared_gate_add(routed, shared, x, w_gate):
    """Qwen: add the gated shared expert to the routed experts -> [T, H] bf16.

    routed, shared [T, cells, H] bf16: the cells of moe_combine and of the shared expert's down projection. The gate of a row is
    sigmoid(xsum(x * w_gate)) for the experts' input x [T, H] and w_gate [H], fp32. Per cell bf16(gate * shared + routed) with a
    separate multiply and add; then the cells are added as a tree and rounded once."""
    gate = sigmoid(xsum(_f32(x) * _f32(w_gate).reshape(-1)))
    cells = to_bf16(gate[:, None, None] * _f32(shared) + _f32(routed), check=True)
    return all_reduce_tree(np.moveaxis(cells, 1, 0))


# ------------------------------------------------------------------------------------------------------------ sampling
def temperature_div(logits, temperature):
    """logits / temperature: the IEEE fp32 division, not the plan's div"""
    if not temperature > 0:
        raise ValueError(f"temperature {temperature}; greedy decoding skips this step")
    return _arr(_finite(logits), F32) / F32(temperature)


def log_softmax(logits):
    """fp32 log-probabilities of the rows of logits [M, V] fp32"""
    x = _arr(_finite(logits), F32, 2)
    y = np.empty_like(x)
    _call("log_softmax", x, *x.shape, y)
    return y


def top_k_top_p_mask(lp, top_k=None, top_p=1.0):
    """lp [M, V] fp32 with every token outside the row's top-k and top-p set at -inf.

    Order: descending lp, equal values by token id. A token's probability is exp(lp) in units of 2^-40, an integer, so the
    sums are exact. A token stays if its rank is below top_k and the tokens before it sum to at most top_p. top_p of 1 or more sets no
    limit: the rounded probabilities of a row can add up to a little more than 1. lp may hold -inf."""
    lp = _arr(lp, F32, 2)
    if not (lp <= 0).all():                          # exp of a larger value could leave the 64-bit range of the sums
        raise ValueError("a log-probability is NaN or above 0")
    q = (exp(lp) * F32(2.0 ** 40)).astype(I64)
    order = np.argsort(-lp, axis=1, kind="stable")
    q = np.take_along_axis(q, order, 1)
    before = np.cumsum(q, axis=1) - q
    keep_sorted = np.full(lp.shape, True) if top_p >= 1 else before <= int(F32(top_p) * F32(2.0 ** 40))
    if top_k is not None and top_k > 0:
        keep_sorted[:, top_k:] = False
    keep = np.zeros(lp.shape, bool)
    np.put_along_axis(keep, order, keep_sorted, 1)
    return np.where(keep, lp, F32(-np.inf))


def nucleus_support(p, top_k=None, top_p=1.0):
    """The family tier's form of top_k_top_p_mask: bool [M, V], true where a token may be drawn.

    p [M, V] fp32 are the probabilities themselves, from the softmax of the engine. The units of 2^-40, the order (equal values
    by token id), the exact sums and the limit are those of top_k_top_p_mask."""
    p = _arr(p, F32, 2)
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("a probability is NaN or outside [0, 1]")
    q = (p * F32(2.0 ** 40)).astype(I64)
    order = np.argsort(-p, axis=1, kind="stable")
    q = np.take_along_axis(q, order, 1)
    before = np.cumsum(q, axis=1) - q
    keep_sorted = np.full(p.shape, True) if top_p >= 1 else before <= int(F32(top_p) * F32(2.0 ** 40))
    if top_k is not None and top_k > 0:
        keep_sorted[:, top_k:] = False
    keep = np.zeros(p.shape, bool)
    np.put_along_axis(keep, order, keep_sorted, 1)
    return keep


def murmur_hash32(seed, position, columns):
    """The engine's 32-bit hash of (seed low, seed high, position, column), one value per column"""
    mask = np.uint64(0xFFFFFFFF)
    u = np.uint64
    rotl = lambda x, r: ((x << u(r)) | (x >> u(32 - r))) & mask
    h = np.zeros(len(columns), np.uint64)
    for key in (int(seed) & 0xFFFFFFFF, int(seed) >> 32 & 0xFFFFFFFF, int(position) & 0xFFFFFFFF, columns):
        key = np.asarray(key).astype(np.uint64)
        key = rotl(key * u(0xCC9E2D51) & mask, 15) * u(0x1B873593) & mask
        h = (rotl(h ^ key, 13) * u(5) + u(0xE6546B64)) & mask
    h ^= u(16)
    h = (h ^ h >> u(16)) * u(0x85EBCA6B) & mask
    h = (h ^ h >> u(13)) * u(0xC2B2AE35) & mask
    return h ^ h >> u(16)


def sample(lp, seed=None, position=None, return_gap=False):
    """The token of one row lp [V] fp32 (after top_k_top_p_mask).

    seed None: the largest lp, equal values by the lower token id. Otherwise Gumbel-max with noise that depends only on (seed,
    position, token): argmax of lp - log(-log(u)) in fp64, u = hash / (2^32 - 1). fp64 log is not fixed by IEEE 754, so two libraries
    can differ in its last bits; return_gap also returns the distance to the runner-up, which must be far above 1e-12 for
    the choice to be safe (inf when only one token is left)."""
    _lib()                                           # numpy's fp64 arithmetic below runs on this thread
    lp = _arr(lp, F32, 1)
    cols = np.flatnonzero(lp > -np.inf)
    if not (lp < np.inf).all() or not cols.size:
        raise ValueError("a log-probability is NaN or +infinity, or no token is left")
    x = lp[cols].astype(np.float64)
    if seed is not None:
        u = murmur_hash32(seed, position, cols).astype(np.float64) / 4294967295.0
        with np.errstate(divide="ignore"):
            t = -np.clip(np.log(u), np.finfo(np.float64).min, -(2.0 ** -32))
        x = x - np.log(t)
    best = int(np.argmax(x))
    token = int(cols[best])
    if not return_gap:
        return token
    rest = np.delete(x, best)
    return token, float(x[best] - rest.max()) if rest.size else np.inf
