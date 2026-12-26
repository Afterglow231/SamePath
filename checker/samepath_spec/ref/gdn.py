"""Gated DeltaNet linear attention of the XV plan on the CPU (Qwen3.5 / 3.6 MoE). The arithmetic is in gdn.cpp.

Arrays follow ops.py: bf16 is uint16 bits, fp32 is float32. T tokens, HK key heads, HV value heads, head size 128. Row 0 of every
array is the first row of a 64-token chunk, normally the start of the sequence. To continue a sequence, start at a chunk boundary and
pass the state and the last three convolution inputs of the call before."""
import numpy as np

from . import ops

F32, U16, I64 = np.float32, np.uint16, np.int64
HEAD = 128
CHUNK = 64


def _call(name, *args):
    ops._call(name, *args, library="gdn")


def _in(a, dtype, shape):
    """a as a contiguous array, after a check of its type, its shape and that all values are finite. None stays None."""
    if a is None:
        return None
    a = np.asarray(a)
    if a.dtype != dtype or a.shape != tuple(shape):
        raise TypeError(f"expected {np.dtype(dtype).name} {tuple(shape)}, got {a.dtype.name} {a.shape}")
    return np.ascontiguousarray(ops._finite(a))


def gdn_inproj(x, w_qkvz, w_ba, key_heads=16, value_heads=32):
    """The two input projections. w_qkvz: rows of q, k, v, z in this order; w_ba: rows of b, a. Returns q k v as one array [T, C], z,
    b and a, all bf16. Rows of a linear layer do not influence each other, so stacking the weights is not part of the arithmetic."""
    conv = (2 * key_heads + value_heads) * HEAD
    y, ba = ops.linear(x, w_qkvz), ops.linear(x, w_ba)
    return y[:, :conv], y[:, conv:], ba[:, :value_heads], ba[:, value_heads:]


def gdn_conv(x, w, before=None):
    """Causal convolution over 4 tokens per channel, then SiLU. x [T, C], w [C, 4] or [C, 1, 4]; before [3, C]: the tokens before x."""
    T, C = x.shape
    x, w, before = _in(x, U16, (T, C)), _in(np.reshape(w, (C, 4)), U16, (C, 4)), _in(before, U16, (3, C))
    out = np.empty((T, C), U16)
    _call("gdn_conv", x, w, before, T, C, out)
    return out


def gdn_gate(a, b, a_log, dt_bias):
    """Decay exponent g (fp32, <= 0) and write strength beta (a bf16 value held in fp32) per token and value head."""
    T, H = a.shape
    a, b, a_log, dt_bias = _in(a, U16, (T, H)), _in(b, U16, (T, H)), _in(a_log, U16, (H,)), _in(dt_bias, U16, (H,))
    g, beta = np.empty((T, H), F32), np.empty((T, H), F32)
    _call("gdn_gate", a, b, a_log, dt_bias, T, H, g, beta)
    return g, beta


def gdn_l2norm(x, eps=1e-6):
    """Heads x [..., 128] divided by sqrt(sum x^2 + eps), bf16"""
    x = _in(x, U16, (*x.shape[:-1], HEAD))
    out = np.empty_like(x)
    _call("gdn_l2norm", x, x.size // HEAD, float(eps), out)
    return out


def gdn_recurrence(q, k, v, g, beta, state=None, call_end=None):
    """q, k [T, HK, 128] (normalised), v [T, HV, 128], g, beta [T, HV] -> output [T, HV, 128] bf16 and the state [HV, 128, 128] fp32
    (key, value) after the last complete chunk. `state`: the state before row 0 (None: zero); it is not modified.
    call_end [T]: one past the last row the engine processed together with row t; None is token-by-token decode. See the note on the
    prefix sum in gdn.cpp: this is the only place where the split could matter.
    The rows are one chain of tokens. A tree of drafts (more than one candidate per position) is not covered, here or in the plan."""
    T, HK, HV = q.shape[0], q.shape[1], v.shape[1]
    if HV % HK:
        raise ValueError(f"{HV} value heads cannot share {HK} key heads")
    q, k, v = _in(q, U16, (T, HK, HEAD)), _in(k, U16, (T, HK, HEAD)), _in(v, U16, (T, HV, HEAD))
    g, beta = _in(g, F32, (T, HV)), _in(beta, F32, (T, HV))
    state = np.zeros((HV, HEAD, HEAD), F32) if state is None else np.array(_in(state, F32, (HV, HEAD, HEAD)), order="C")   # a copy
    if call_end is not None:
        call_end = np.ascontiguousarray(call_end).astype(I64)
        if call_end.shape != (T,) or (call_end <= np.arange(T)).any():
            raise ValueError("a row must be part of its own call")
    out = np.empty((T, HV, HEAD), U16)
    _call("gdn_recurrence", q, k, v, g, beta, call_end, T, HK, HV, state, out)
    return out, state


def gdn_out(x, z, w, eps=1e-6):
    """RMS norm of each value head x [T, HV, 128] with scale w [128] as stored (no + 1), times silu(z) for z [T, HV * 128]. Both steps in
    fp32, one rounding to bf16 -> [T, HV * 128]. The output projection after it is ops.linear with 4 grid cells."""
    T, HV = x.shape[:2]
    x, z, w = _in(x, U16, (T, HV, HEAD)), _in(z, U16, (T, HV * HEAD)), _in(w, U16, (HEAD,))
    y = np.empty((T, HV * HEAD), U16)
    _call("gdn_out", x, z, w, T * HV, float(eps), y)
    return y


def cumsum(x):
    """Prefix sums over the last axis of x, one vector per row: exact integer sums on the row's own scale, each rounded to fp32 once"""
    x = _in(x, F32, np.shape(x))
    y = np.empty_like(x)
    if x.size:
        _call("gdn_cumsum", x, x.size // x.shape[-1], x.shape[-1], y)
    return y


def safe_exp(x):
    """exp(x) for x <= 0, and 0 for x > 0"""
    x = _in(x, F32, np.shape(x))
    y = np.empty_like(x)
    _call("gdn_safe_exp", x, x.size, y)
    return y


softplus = ops.softplus                              # log(1 + exp(x)) for x <= 20, and x above
