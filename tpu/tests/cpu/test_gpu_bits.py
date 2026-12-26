"""xvjax and the C++ reference against bits computed by the SamePath XV kernels on a GPU, for random inputs
(data/gpu_bits.npz)."""

import os

import jax.numpy as jnp
import numpy as np
import pytest
import xvref
from helpers import QK_SCALE, same, to_jax, xv

from samepath_tpu import qwen3
from xvjax import attn, bal8, ops, xvmath

GPU = np.load(os.path.join(os.path.dirname(__file__), "..", "data", "gpu_bits.npz"))


@pytest.mark.parametrize("name", ["exp2", "exp", "rcp", "div", "rsqrt", "log2", "log", "sigmoid", "silu"])
def test_functions(name):
    x, want = GPU["x_" + name], GPU["o_" + name]
    got = xv(getattr(xvmath, name), x, *([GPU["y_div"]] if name == "div" else []))
    want = np.where(np.abs(want) < 2.0**-126, np.float32(0), want)  # XLA flushes subnormal results to zero
    same(got, want, name)
    if name in xvref.UNARY:
        same(np.where(np.abs(r := xvref.unary(x, name)) < 2.0**-126, np.float32(0), r), want, name + " (C++)")


def test_exact_sums():
    same(xv(lambda x: xvmath.xsum(x, -1), GPU["x_sum"]), GPU["o_sum"], "sum")
    same(xv(lambda x: xvmath.xcumsum(x, -1), GPU["x_sum"]), GPU["o_cumsum"], "running sum")


@pytest.mark.parametrize("name", ["small", "qkv", "o", "down"])
def test_matrix_product(name):
    x, w, want, cells = (GPU[f"{name}_{t}"] for t in ("x", "w", "y", "cells"))
    f = lambda x, w, n: bal8.gemm(x, bal8.slices(w), int(cells), n)
    same(xv(f, to_jax(x), to_jax(w), None, static=2), want, name)
    same(xv(f, to_jax(x), to_jax(w), 1 << 12, static=2), want, name + " in pieces")
    same(xvref.gemm(x, w, int(cells)), want, name + " (C++)")


@pytest.mark.parametrize("name", ["dec0", "dec1", "dec2", "dec3", "ext0", "ext1", "pre0", "pre1"])
def test_attention(name):
    q, k, v, want, first = (GPU[f"attn_{name}_{t}"] for t in ("q", "k", "v", "o", "first"))
    pos = first + np.arange(len(q))
    f = lambda q, k, v, p: attn.attend(q, k, v, p, QK_SCALE)
    same(xv(f, to_jax(q), to_jax(k), to_jax(v), pos.astype(np.int32)), want, name)
    same(xvref.attend(q, pos, k, v, 64, QK_SCALE), want, name + " (C++)")


def test_operators():
    g = {n: to_jax(GPU[n]) for n in GPU.files if n[:3] in ("rms", "sil", "qk_")}
    table = jnp.asarray(qwen3.tables())
    same(xv(lambda x, w: ops.rmsnorm(x, w, 1e-6), g["rms_x"], g["rms_w"]), GPU["rms_y0"], "norm")
    y, r = xv(lambda x, w, r: ops.rmsnorm(x, w, 1e-6, r), g["rms_x"], g["rms_w"], g["rms_r"])
    same(y, GPU["rms_y1"], "norm with residual")
    same(r, GPU["rms_r1"], "residual")
    same(xv(ops.silu_mul, g["silu_mul_x"]), GPU["silu_mul_y"], "silu")
    f = lambda p, q, k, a, b: ops.qk_norm_rope(p, q, k, a, b, 1e-6, 1e-6, table)
    q, k = xv(f, GPU["qk_pos"], g["qk_q"], g["qk_k"], g["qk_wq"], g["qk_wk"])
    same(q, GPU["qk_qo"], "query norm and rotation")
    same(k, GPU["qk_ko"], "key norm and rotation")


def test_log_softmax():
    x = np.asarray(to_jax(GPU["logits"])).astype(np.float32)
    same(xv(ops.log_softmax, x)[:, ::16], GPU["lsm_y"], "log-softmax")
    y = xv(lambda x: ops.div_ieee(x, np.float32(0.6)), x)
    same(y[:, ::16], GPU["lsmt_div"], "division by the temperature")
    same(xv(ops.log_softmax, y)[:, ::16], GPU["lsmt_y"], "log-softmax at temperature 0.6")
