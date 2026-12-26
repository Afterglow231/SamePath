"""Splitting a layer over 1, 2 or 4 GPUs does not change a bit.

A layer split by K (o_proj, down_proj, an expert's down projection) gives every GPU a range of the columns. The plan always computes
four grid cells of K, wherever they live, so the number of GPUs only decides who adds which cells."""
import numpy as np
import pytest
from test_ref_models import gemma4, qwen3
from test_ref_ops import bf16, same_bits

from samepath_spec.ref import ops


def split_linear(x, w, R):
    """What R GPUs do for y = x W^T: each has K / R columns of x and w"""
    parts = []
    for xr, wr in zip(np.split(x, R, 1), np.split(w, R, 1)):
        if R == 4:                                   # one cell per GPU: a plain layer whose bf16 output is reduced
            parts.append(ops.linear(xr, wr, flush_tiny=True))        # the engine pads a cell to whole blocks: the near-zero rule applies
        else:                                        # its cells, each rounded to bf16, added in fp32 and not rounded
            cells = ops.to_bf16(ops.linear_cells(xr, wr, 4 // R))
            parts.append(ops.local_tree_sum(np.moveaxis(cells, 1, 0)))
    return ops.all_reduce_tree(parts)


# K: Qwen3-8B o_proj 4096 and down_proj 12288; Gemma 4 down_proj 2112 (cells of 528, padded to 640)
@pytest.mark.parametrize("K", [512, 4096, 12288, 2112])
@pytest.mark.parametrize("seed", [0, 1])
def test_row_parallel_linear(K, seed):
    rng = np.random.default_rng(seed)
    x, w = bf16(rng, (24, K)), bf16(rng, (96, K), 0.02, 1.0)
    w[0], w[1, K // 4:K // 4 + 128] = 0, (127 - 70) << 7        # a row of zeros, but for the last value; a near-zero block
    w[0, -1] = (127 - 70) << 7
    one = ops.linear(x, w, cells=4)
    for R in (1, 2, 4):
        same_bits(split_linear(x, w, R), one)
    # The usual split (every GPU rounds its own partial sum, whatever its share of K) depends on R: this input can show it.
    usual = [ops.all_reduce_tree([ops.linear(a, b, flush_tiny=True) for a, b in zip(np.split(x, R, 1), np.split(w, R, 1))]) for R in (1, 2, 4)]
    assert all((usual[i] != usual[j]).mean() > 0.2 for i, j in ((0, 1), (0, 2), (1, 2)))
    same_bits(usual[2], one)                         # the grid is the usual split over 4, computed by any number of GPUs


def test_tree_order():
    """Four bf16 cells almost always add exactly in fp32 (8 of 24 significant bits), so the order matters only when their sizes lie
    far apart. It is part of the plan all the same: here the tree and the running sum differ."""
    c = [np.array([v], np.float32) for v in (1.0, 2.0 ** -8, 2.0 ** -24, 2.0 ** -24)]
    c = [ops.to_bf16(v) for v in c]
    f = [ops.to_f32(v) for v in c]
    tree, running = (f[0] + f[1]) + (f[2] + f[3]), ((f[0] + f[1]) + f[2]) + f[3]
    assert tree != running and ops.to_bf16(tree) != ops.to_bf16(running)
    same_bits(ops.all_reduce_tree(c), ops.to_bf16(tree))


def test_column_parallel_linear():
    rng = np.random.default_rng(2)
    x, w = bf16(rng, (8, 1024)), bf16(rng, (64, 1024), 0.02, 1.0)
    for R in (2, 4):
        same_bits(np.concatenate([ops.linear(x, p) for p in np.split(w, R)], 1), ops.linear(x, w))


@pytest.mark.parametrize("inner", [512, 704])        # Qwen3.6-35B-A3B and Gemma-4-26B-A4B experts
def test_experts_split_over_gpus(inner):
    rng = np.random.default_rng(inner)
    T, H, E, k = 10, 256, 4, 3
    x, gu, down = bf16(rng, (T, H), 1, 0), bf16(rng, (E, 2 * inner, H), 0.02, 0), bf16(rng, (E, H, inner), 0.02, 0)
    weights, ids = ops.moe_router(bf16(rng, (T, E), 1, 0), k)
    one = ops.moe_combine(ops.moe_experts(x, ids, gu, down, ops.silu_mul), weights)
    gate, up = np.split(gu, 2, 1)
    for R in (1, 2, 4):
        parts = []
        for g, u, d in zip(np.split(gate, R, 1), np.split(up, R, 1), np.split(down, R, 2)):     # each GPU: inner / R columns
            y = ops.moe_experts(x, ids, np.concatenate([g, u], 1), d, ops.silu_mul, cells=4 // R)
            cells = ops.moe_combine(y, weights, keep_cells=True)
            parts.append(ops.local_tree_sum(np.moveaxis(cells, 1, 0)))
        same_bits(ops.all_reduce_tree(parts), one)


@pytest.mark.parametrize("make", [qwen3, gemma4])
def test_whole_model_split_over_gpus(make, monkeypatch):
    """A small random model whose o_proj and down_proj are computed by R GPUs gives the logits of the unsplit model"""
    model, ids = make(), np.arange(40) % 97
    one, linear, used = model.logits(model.forward(ids)), ops.linear, []
    for R in (2, 4):
        def split(x, w, cells=1, **kw):
            used.append(cells)
            return split_linear(x, w, R) if cells == 4 else linear(x, w, cells, **kw)
        monkeypatch.setattr(ops, "linear", split)
        same_bits(model.logits(model.forward(ids)), one)
        monkeypatch.setattr(ops, "linear", linear)
    assert used.count(4) == 2 * 2 * 2                # two runs, two layers, two split projections each


def test_tree_refuses_other_sizes():
    with pytest.raises(ValueError):
        ops.all_reduce_tree([np.zeros(4, np.float32)] * 3)
    with pytest.raises(ValueError):
        ops.linear(np.zeros((1, 512), np.uint16), np.zeros((1, 512), np.uint16), cells=3)
