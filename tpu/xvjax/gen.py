"""Batched generation with xvjax.model. Every prompt is prefilled on its own, then all requests decode together.

Greedy: the first token with the largest logit. Sampling: log-probabilities of logits / T, the top-p set by exact
fixed-point sums, then the largest log-probability + Gumbel noise. The noise is a function of the seed of the
request, the position and the token, computed in fp64 on the host.
"""

import functools
import zlib

import jax
import jax.numpy as jnp
import numpy as np

from xvjax import model as Mdl
from xvjax import ops
from xvjax import xvmath as XM

F = jnp.float32
PREFILL_BUCKET = 64


@functools.partial(jax.jit, static_argnums=(0, 9), donate_argnums=(5, 6))
def _layer(c, x, residual, lw, nw, kc, vc, pos, cos_sin, first):
    return Mdl.layer(c, x, residual, lw, nw, kc, vc, pos, cos_sin, first)


@functools.partial(jax.jit, static_argnums=(0, 9))
def _layer_nd(c, x, residual, lw, nw, kc, vc, pos, cos_sin, first):
    """_layer without buffer donation, for the prefill (a slice of the cache may be the cache buffer itself)"""
    return Mdl.layer(c, x, residual, lw, nw, kc, vc, pos, cos_sin, first)


@functools.partial(jax.jit, static_argnums=(0,))
def _logits(c, W_norm, W_lm, x, residual):
    class _W:
        norm = W_norm
        lm = W_lm

    return Mdl.lm_logits(c, _W, x, residual)


@jax.jit
def _greedy(lg):
    """logits -> token and its log-probability"""
    lp = ops.log_softmax(lg)
    tok = jnp.argmax(lg, axis=-1)
    return tok, jnp.take_along_axis(lp, tok[:, None], 1)[:, 0]


@functools.partial(jax.jit, static_argnums=(1, 2))
def _sample_prep(lg, temperature, top_p):
    """logits -> log-probabilities at this temperature, and the top-p set: a token stays if the tokens before it
    (larger probability, or equal and a smaller id) add up to at most top_p"""
    lp = ops.log_softmax(ops.div_ieee(lg, F(temperature)))
    if np.float32(top_p) >= 1:
        return lp, jnp.ones_like(lp, dtype=bool)
    q = XM.mul(XM.exp(lp), F(2.0**40)).astype(jnp.int64)
    idx = jnp.argsort(-lp, axis=-1, stable=True)  # descending, ties by token id
    q_s = jnp.take_along_axis(q, idx, 1)
    before = jnp.cumsum(q_s, axis=-1) - q_s
    thr = XM.mul(F(top_p), F(2.0**40)).astype(jnp.int64)
    keep_s = before <= thr
    keep = jnp.zeros_like(keep_s).at[jnp.arange(lg.shape[0])[:, None], idx].set(keep_s)
    return lp, keep


def _u32(x):
    return np.asarray(x, np.uint64) & np.uint64(0xFFFFFFFF)


def _rotl(x, r):
    x = _u32(x)
    return ((x << np.uint64(r)) | (x >> np.uint64(32 - r))) & np.uint64(0xFFFFFFFF)


def _mix(h, k):
    k = _u32(k * np.uint64(0xCC9E2D51))
    k = _rotl(k, 15)
    k = _u32(k * np.uint64(0x1B873593))
    h = _u32(h) ^ k
    h = _rotl(h, 13)
    return _u32(h * np.uint64(5) + np.uint64(0xE6546B64))


def murmur(seed, pos, cols):
    """the 32-bit murmur hash of (seed, position, token) for every token id in cols"""
    h = np.zeros(cols.shape, np.uint64)
    s = np.uint64(seed)
    h = _mix(h, s & np.uint64(0xFFFFFFFF))
    h = _mix(h, (s >> np.uint64(32)) & np.uint64(0xFFFFFFFF))
    h = _mix(h, np.uint64(pos) & np.uint64(0xFFFFFFFF))
    h = _mix(h, cols.astype(np.uint64))
    h = h ^ np.uint64(16)
    h ^= h >> np.uint64(16)
    h = _u32(h * np.uint64(0x85EBCA6B))
    h ^= h >> np.uint64(13)
    h = _u32(h * np.uint64(0xC2B2AE35))
    h ^= h >> np.uint64(16)
    return h


def gumbel_pick(lp_row, keep_row, seed, pos):
    """the token of the top-p set with the largest log-probability + Gumbel noise"""
    cols = np.flatnonzero(keep_row)
    x = murmur(seed, pos, cols).astype(np.float64) / 4294967295.0
    x = np.clip(np.log(x), np.finfo(np.float64).min, -(2.0**-32))
    x = -np.log(-x)
    x = x + lp_row[cols].astype(np.float64)
    return int(cols[int(np.argmax(x))])


def seed_of(pid):
    """Use the supplied seed for (id, seed), or derive it from a string ID."""
    if isinstance(pid, tuple):
        return pid[1]
    return zlib.crc32(pid.encode()) & 0x7FFFFFFF


def generate(W, cos_sin, prompts, maxnew, temperature=0.0, top_p=1.0, log=None):
    """prompts [(id, token ids)] -> {id: {"output_ids": [..], "logprob": [..]}}, maxnew tokens each. cos_sin: the
    rotary table (samepath_tpu.qwen3.tables). Result keys preserve the original string or (id, seed)."""
    from samepath_tpu.validation import validate_options, validate_prompts

    c = W.cfg
    validate_prompts(prompts, c.V)
    validate_options(maxnew, temperature, top_p, None, 0)
    B = len(prompts)
    P = [len(ids) for _, ids in prompts]
    Lmax = -(-(max(P) + maxnew) // 64) * 64
    kcs = [jnp.zeros((B, Lmax, c.HK, c.D), jnp.bfloat16) for _ in range(W.n_layers)]
    vcs = [jnp.zeros((B, Lmax, c.HK, c.D), jnp.bfloat16) for _ in range(W.n_layers)]
    out = {pid: {"output_ids": [], "logprob": []} for pid, _ in prompts}
    last_x = []
    last_r = []
    for b, (pid, ids) in enumerate(prompts):
        # The prompt is padded to a multiple of PREFILL_BUCKET, so there are few shapes to compile. A padding row
        # never changes a real row: no operator mixes rows, a query sees no later key, and decoding overwrites the
        # padding in the cache before a query can see it.
        Pb = min(-(-len(ids) // PREFILL_BUCKET) * PREFILL_BUCKET, Lmax)
        x = W.embed[jnp.asarray(list(ids) + [0] * (Pb - len(ids)))][None]
        pos = jnp.arange(Pb)[None]
        kb = [kc[b : b + 1] for kc in kcs]
        vb = [vc[b : b + 1] for vc in vcs]
        r = None
        for i in range(W.n_layers):
            x, r, kb[i], vb[i] = _layer_nd(
                c, x, r if r is not None else x, W.layers[i], W.norms[i], kb[i], vb[i], pos, cos_sin, i == 0
            )
        for i in range(W.n_layers):
            kcs[i] = kcs[i].at[b : b + 1].set(kb[i])
            vcs[i] = vcs[i].at[b : b + 1].set(vb[i])
        last_x.append(x[0, len(ids) - 1])
        last_r.append(r[0, len(ids) - 1])
    x = jnp.stack(last_x)
    r = jnp.stack(last_r)
    cur = np.array(P) - 1  # position of the last token
    for step in range(maxnew):
        lg = _logits(c, W.norm, W.lm, x, r)
        if temperature == 0.0:
            tok, lpv = _greedy(lg)
            tok = np.asarray(tok)
            lpv = np.asarray(lpv)
        else:
            lp, keep = _sample_prep(lg, temperature, top_p)
            lp = np.asarray(lp)
            keep = np.asarray(keep)
            tok = np.array([gumbel_pick(lp[b], keep[b], seed_of(prompts[b][0]), cur[b]) for b in range(B)])
            lpv = lp[np.arange(B), tok]
        for b, (pid, _) in enumerate(prompts):
            out[pid]["output_ids"].append(int(tok[b]))
            out[pid]["logprob"].append(float(lpv[b]))
        if step == maxnew - 1:
            break
        cur = cur + 1
        x = W.embed[jnp.asarray(tok)][:, None]
        pos = jnp.asarray(cur)[:, None]
        rr = None
        for i in range(W.n_layers):
            x, rr, kcs[i], vcs[i] = _layer(
                c, x, rr if rr is not None else x, W.layers[i], W.norms[i], kcs[i], vcs[i], pos, cos_sin, i == 0
            )
        x = x[:, 0]
        r = rr[:, 0]
        if log and (step % 32 == 0):
            log(f"{step + 1} of {maxnew} tokens")
    return out
