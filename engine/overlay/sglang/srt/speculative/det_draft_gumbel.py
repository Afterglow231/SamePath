"""Coupled Gumbel drafting for the deterministic modes (SGLANG_DET_UNIFIED_DECODE=1 and SGLANG_DET_COUPLED_DRAFT=1).

With a seed, the target samples every token as argmax_j(log softmax(z / T)_j + G(seed, q, j)), G the Gumbel noise of
murmur_hash32(seed, q, j) and q the position of the verify row that produced the logits z (eagle_utils
det_gumbel_verify, layers/det_gumbel.py). A greedy draft proposes argmax_j z'_j, which misses whenever the noise moves
the target off its top token (at T = 1 that is often). Here a topk=1 draft proposes argmax_j(z'_j / T + G(seed, q, j))
with the target's own seed and position, so wherever draft and target logits agree the proposal is exactly the token
the target is about to sample.

Output does not depend on this: acceptance compares every proposal with the target's own seeded sample, and the
accepted tokens and their logprobs come from the target. So the noise here is det_gumbel's fp32 approximation
(|error| < 1e-3); ties go to the smallest index, as in the target.

Positions: an EAGLE / MTP draft row at position p carries the hidden state of target position p and the token of
target position p + 1, and its logits propose the token of p + 2. The target verify row that samples that token holds
the token of p + 1, so the noise position is p + 1 (pos_offset; SGLANG_DET_COUPLED_DRAFT_POS_OFFSET overrides it).
"""
import os

import torch
import triton
import triton.language as tl

from sglang.srt.layers.det_gumbel import _approx, _murmur

_BLOCK = 8192


def enabled() -> bool:
    return (
        os.environ.get("SGLANG_DET_UNIFIED_DECODE", "0") == "1"
        and os.environ.get("SGLANG_DET_COUPLED_DRAFT", "0") == "1"
    )


def pos_offset() -> int:
    return int(os.environ.get("SGLANG_DET_COUPLED_DRAFT_POS_OFFSET", "1"))


def batch_on(sampling_info) -> bool:
    """True when the target verify of this batch is the seeded Gumbel one (same conditions as det_gumbel_verify
    in eagle_utils, for topk = 1 without rejection sampling)."""
    si = sampling_info
    return bool(
        si is not None
        and si.sampling_seed is not None
        and not si.is_all_greedy
        and not (si.need_top_k_sampling or si.need_top_p_sampling or si.need_min_p_sampling)
    )


def eager_args(sampling_info, bs: int, device):
    """(temperatures [bs], seeds [bs], flag [bs] int32) for a batch outside the draft CUDA graph."""
    on = batch_on(sampling_info)
    flag = torch.full((bs,), 1 if on else 0, dtype=torch.int32, device=device)
    if on:
        temps = sampling_info.temperatures.reshape(-1)[:bs].contiguous()
        seeds = sampling_info.sampling_seed.reshape(-1)[:bs].contiguous()
    else:
        temps = torch.ones((bs,), dtype=torch.float32, device=device)
        seeds = torch.zeros((bs,), dtype=torch.int64, device=device)
    return temps, seeds, flag


@triton.jit
def _partial_kernel(logits, temps, seeds, positions, flag, hot, pvals, pidx, s_row, V, NS, OFF,
                    HOT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    split = tl.program_id(1)
    offs = split * BLOCK + tl.arange(0, BLOCK)
    ok = offs < V
    z = tl.load(logits + row.to(tl.int64) * s_row + offs, mask=ok, other=-float("inf")).to(tl.float32)
    z = tl.where(z == z, z, -1e30)                     # NaN on a valid lane must not pick the masked tail
    if tl.load(flag + row) != 0:
        t = tl.load(temps + row)
        seed = tl.load(seeds + row).to(tl.uint64)
        pos = (tl.load(positions + row) + OFF).to(tl.uint32)
        if HOT:                                         # hot-vocabulary draft head: column -> vocabulary id
            col = tl.load(hot + offs, mask=ok, other=0).to(tl.uint32)
        else:
            col = offs.to(tl.uint32)
        z = _approx(_murmur(seed, pos, col), z / t)
        z = tl.where(ok, z, -float("inf"))
    tl.store(pvals + row * NS + split, tl.max(z, axis=0))
    tl.store(pidx + row * NS + split, split * BLOCK + tl.argmax(z, axis=0))


@triton.jit
def _finalize_kernel(pvals, pidx, topk_p, topk_index, positions, draft_tokens, s_draft, column, NS,
                     WRITE: tl.constexpr, ADVANCE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    vals = tl.load(pvals + row * NS + offs, mask=offs < NS, other=-float("inf"))
    split = tl.argmax(vals, axis=0)
    index = tl.load(pidx + row * NS + split).to(tl.int64)
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE:
        tl.store(draft_tokens + row * s_draft + column, index)
    if ADVANCE:
        p = tl.load(positions + row)
        tl.store(positions + row, p + 1)


def draft_gumbel_topk1(logits: torch.Tensor, temps: torch.Tensor, seeds: torch.Tensor, flag: torch.Tensor,
                       positions: torch.Tensor, *, advance: bool, draft_tokens: torch.Tensor = None,
                       column: int = 0, offset: int = None, hot: torch.Tensor = None):
    """Per row: argmax_j(z_j / T + G(seed, position + offset, j)) where flag != 0, argmax_j z_j otherwise.
    Returns (topk_p [bs, 1] ones, topk_index [bs, 1] int64), like draft_topk1_postprocess. With advance, positions
    is incremented in place (the draft loop); with draft_tokens, the token is also written to draft_tokens[:, column].
    With hot (the draft head's vocabulary ids, int64 [V]) column j hashes as vocabulary id hot[j] and the returned index
    stays in the head's own space (the caller maps it). CUDA-graph safe (no host sync)."""
    assert logits.ndim == 2 and logits.stride(1) == 1
    assert positions.ndim == 1 and positions.is_contiguous() and positions.shape[0] == logits.shape[0]
    bs, V = logits.shape
    dev = logits.device
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=dev)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=dev)
    if bs == 0:
        return topk_p, topk_index
    write = draft_tokens is not None
    if write:
        assert draft_tokens.dtype == torch.long and draft_tokens.stride(1) == 1 and draft_tokens.shape[0] == bs
    ns = triton.cdiv(V, _BLOCK)
    pvals = torch.empty((bs, ns), dtype=torch.float32, device=dev)
    pidx = torch.empty((bs, ns), dtype=torch.int32, device=dev)
    if hot is not None:
        assert hot.shape[0] == V and hot.is_contiguous()
    _partial_kernel[(bs, ns)](logits, temps, seeds, positions, flag, hot if hot is not None else positions, pvals, pidx,
                              logits.stride(0), V, ns, pos_offset() if offset is None else offset,
                              HOT=hot is not None, BLOCK=_BLOCK, num_warps=8)
    _finalize_kernel[(bs,)](pvals, pidx, topk_p, topk_index, positions,
                            draft_tokens if write else topk_index, draft_tokens.stride(0) if write else 0,
                            column, ns, WRITE=write, ADVANCE=advance,
                            BLOCK=triton.next_power_of_2(ns), num_warps=1)
    return topk_p, topk_index
