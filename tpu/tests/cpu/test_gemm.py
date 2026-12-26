"""The matrix product kernel, run in the Pallas interpreter, against xvjax.bal8 and the C++ reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xvref
from helpers import BF16, interpreted, random_bf16, same, u16, xv

from samepath_tpu import fmath, gemm
from xvjax import bal8


def matrices(rng, M, N, K):
    """weights as in a trained model, with some large values, zero blocks, and the one value that needs its own code"""
    w = random_bf16(rng, N, K, scale=0.02) * np.exp2(rng.integers(-3, 3, (N, 1))).astype(BF16)
    w[rng.integers(0, N, 200), rng.integers(0, K, 200)] *= 64
    w[3, :256] = 0
    w[5, 128:131] = np.float32([1.0, 255 / 128 * 2.0**-7, -255 / 128 * 2.0**-7])
    x = random_bf16(rng, M, K) * np.exp2(rng.integers(-6, 6, (M, 1))).astype(w.dtype)
    x[1, 128:256] = 0
    return x, w


def product(x, w, cells=0, form="exact", **kw):
    p, ok = jax.jit(gemm.pack)(jnp.asarray(w))
    assert bool(ok)
    f = interpreted(
        lambda x, p, interpret: gemm.gemm(x, p, cells, Nt=256, cc=128, form=form, interpret=interpret, **kw)
    )
    return f(jnp.asarray(x), p)


@pytest.mark.parametrize("M, K, cells", [(16, 1024, 0), (8, 768, 0), (72, 1024, 0), (16, 2048, 4)])
def test_exact(M, K, cells):
    x, w = matrices(np.random.default_rng(K + M), M, 512, K)
    want = xv(lambda x, w: bal8.gemm(x, bal8.slices(w), cells), x, w)
    same(xvref.gemm(u16(x), u16(w), cells), u16(want), "xvjax and C++")
    same(product(x, w, cells, KB=4), want, "kernel")


def test_two_cells():
    """half of a product of four cells, as one of two chips computes it"""
    x, w = matrices(np.random.default_rng(1), 16, 512, 1024)
    c = [xv(lambda x, w: bal8.gemm(x, bal8.slices(w)), x[:, s], w[:, s]) for s in (slice(0, 512), slice(512, 1024))]
    same(product(x, w, 2, KB=4), c[0].astype(np.float32) + c[1].astype(np.float32), "sum of two cells")


@pytest.mark.parametrize("M", [16, 72])
def test_short(M):
    x, w = matrices(np.random.default_rng(M), M, 512, 1024)
    want = xv(lambda x, w: bal8.gemm(x, bal8.slices(w)), x, w)
    y, repeat = product(x, w, form="short", KB=4)
    assert not bool(repeat)
    same(y, want, "short form")
    big = np.full((16, 128), 1.9921875, x.dtype)  # every block sum is as large as possible
    y, repeat = product(np.tile(big, 4), np.tile(big, (32, 4)), form="short", KB=4)
    assert bool(repeat), "an overflow must be reported"


def test_layers():
    """weights with a leading layer axis"""
    rng = np.random.default_rng(9)
    (x, a), (_, b) = matrices(rng, 8, 256, 1024), matrices(rng, 8, 256, 1024)
    p = jax.tree.map(lambda *t: jnp.stack(t), *(gemm.pack(jnp.asarray(w))[0] for w in (a, b)))
    f = interpreted(lambda x, p, i, interpret: gemm.gemm(x, p, Nt=256, KB=4, cc=128, layer=i, interpret=interpret))
    for i, w in enumerate((a, b)):
        same(f(jnp.asarray(x), p, jnp.int32(i)), xvref.gemm(u16(x), u16(w)).view(x.dtype), f"layer {i}")


def test_rounding_of_a_block_sum():
    rng, n = np.random.default_rng(0), 1 << 20
    hh, b, c, d = (
        rng.integers(-(1 << e), 1 << e, n).astype(np.int32) >> rng.integers(0, 12, n) for e in (15, 20, 21, 21)
    )
    s = (hh.astype(np.int64) << 24) + (b.astype(np.int64) << 16) + (c.astype(np.int64) << 8) + d
    same(jax.jit(gemm.term)(hh, b, c, d, np.float32(1)), s.astype(np.float32), "term")
    same(jax.jit(fmath.bf16r)(s.astype(np.float32)), s.astype(np.float32).astype(BF16).astype(np.float32), "bf16r")


def test_tiny_weight_threshold():
    x, w = np.ones((8, 512), BF16), np.zeros((256, 512), BF16)
    w[:3, :128] = np.exp2(np.array([-64, -65, -100], np.float32))[:, None]
    want = xv(lambda a, b: bal8.gemm(a, bal8.slices(b)), x, w)
    assert np.array_equal(np.asarray(want[0, :3], np.float32), [2.0**-57, 0, 0])
    same(xvref.gemm(u16(x), u16(w), 0), u16(want), "tiny weight blocks")
    same(product(x, w, KB=4), want, "packed weights")
