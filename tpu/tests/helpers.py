"""Shared by the tests: random bf16 arrays, comparison of bits, calls into xvjax."""

import functools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

BF16 = ml_dtypes.bfloat16
QK_SCALE = float(np.float32(128**-0.5 * 1.4426950408889634))  # factor on the attention scores of Qwen3


def bits(x):
    x = np.asarray(x)
    return x.view({2: np.uint16, 4: np.uint32}[x.itemsize])


def same(got, want, what="values"):
    """every bit of two arrays is equal"""
    a, b = bits(got), bits(want)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    d = a != b
    assert not d.any(), (
        f"{what}: {int(d.sum())} of {d.size} differ, first at {tuple(int(i) for i in np.argwhere(d)[0])}"
    )


def random_bf16(rng, *shape, scale=1.0):
    """normal numbers rounded to bf16"""
    return (rng.standard_normal(shape) * scale).astype(np.float32).astype(BF16)


def f32(x):
    """bf16 values or their bits -> fp32"""
    x = np.asarray(x)
    return x.view(BF16).astype(np.float32) if x.dtype == np.uint16 else x.astype(np.float32)


def u16(x):
    """bf16 values, or bf16-valued fp32 -> bits"""
    x = np.asarray(x)
    return np.ascontiguousarray(x.astype(BF16) if x.dtype == np.float32 else x).view(np.uint16)


def all_bf16(low=0.0, high=np.inf):
    """every finite bf16 value that is not subnormal, as fp32: zeros, and magnitudes from low to below high"""
    h = np.arange(65536, dtype=np.uint32) << 16
    e = (h >> 23) & 255
    x = h[(e != 255) & ((e > 0) | (h << 1 == 0))].view(np.float32)
    return x[(x == 0) | ((np.abs(x) >= low) & (np.abs(x) < high))]


def xv(f, *args, static=()):
    """f from xvjax, jitted, with the 64-bit integers that it needs"""
    with jax.enable_x64(True):
        return jax.tree.map(np.asarray, jax.jit(f, static_argnums=static)(*args))


def interpreted(f, static=()):
    return jax.jit(functools.partial(f, interpret=True), static_argnums=static)


def to_jax(x):
    return jnp.asarray(np.asarray(x).view(BF16) if np.asarray(x).dtype == np.uint16 else x)
