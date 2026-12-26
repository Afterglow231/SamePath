"""Greedy and seeded top-p sampling: against xvjax, and split over the columns of 2 and 4 chips."""

import jax
import numpy as np
import pytest
from helpers import f32, random_bf16, same
from jax.sharding import PartitionSpec as PS

from samepath_tpu import engine, ops
from xvjax import gen


def logits(rng, T, V):
    x = f32(random_bf16(rng, T, V)) * np.repeat(np.float32([1, 2, 4, 8]), -(-T // 4))[:T, None]
    for i in range(0, T, 3):  # ties for the largest logit
        x[i, rng.integers(0, V, 5)] = x[i].max()
    return x


def test_against_xvjax():
    rng = np.random.default_rng(4)
    x = logits(rng, 24, 151936)
    t, lp = jax.jit(ops.greedy)(x)
    with jax.enable_x64(True):
        t0, lp0 = map(np.asarray, gen._greedy(x))
    assert np.array_equal(t, t0)
    same(lp, lp0, "greedy log-probability")
    seed, pos = [engine.seed_of(f"p{i}") for i in range(24)], rng.integers(10, 700, 24)
    f = jax.jit(lambda x, s, p: ops.sample(x, ops.temp_div(0.6), 0.95, s, p))
    out = [np.asarray(o) for o in f(x, np.uint32(seed), np.uint32(pos))]
    with jax.enable_x64(True):
        lp0, keep = map(np.asarray, gen._sample_prep(x, 0.6, 0.95))
    want = [gen.gumbel_pick(lp0[i], keep[i], seed[i], pos[i]) for i in range(24)]
    assert out[0].tolist() == want
    same(out[1], lp0[np.arange(24), want], "sampled log-probability")
    for i in range(24):  # the engine's fp64 check agrees, whatever the margin
        engine.Engine._recheck(seed[i], pos[i] + 1, [o[i : i + 1] for o in out], 0.6)
        if out[4][i] < 1:
            a, b = (engine._score64(seed[i], int(pos[i]), int(out[j][i]), out[j + 1][i]) for j in (0, 2))
            assert abs((a - b) - out[4][i]) < 2e-5


@pytest.mark.parametrize("V, chips, columns", [(262144, 4, 65536), (151936, 4, 38912), (151936, 2, 76800)])
def test_split_vocabulary(V, chips, columns):
    rng, T = np.random.default_rng(3), 12
    x = logits(rng, T, V)
    padded = np.concatenate([x, np.zeros((T, columns * chips - V), np.float32)], 1)
    seed, pos = rng.integers(0, 2**32, T, dtype=np.uint32), rng.integers(0, 900, T, dtype=np.uint32)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:chips]), ("tp",))
    for f in (
        ops.greedy,
        lambda x, **k: ops.sample(x, ops.temp_div(0.6), 0.95, seed, pos, **k),
        lambda x, **k: ops.sample(x, ops.temp_div32(1.3), 0.5, seed, pos, **k),
    ):
        part = jax.shard_map(
            lambda x: f(x, V=V, axis="tp"), mesh=mesh, in_specs=PS(None, "tp"), out_specs=PS(), check_vma=False
        )
        for a, b in zip(jax.jit(part)(padded), jax.jit(f)(x)):
            same(a, b, "split over the chips")


def test_temperature():
    for T in (0.6, 0.7, 1.0, 1.3):
        assert ops.temp_check(T) and ops.temp_check(T, ops.temp_div32(T))


@pytest.mark.parametrize("temperature,p,seed", [(1., 1., 640760457), (.6, .01, 1)])
def test_unfiltered_tail_and_exhausted_candidates(temperature, p, seed):
    lg = np.zeros((1, 151936), np.float32)
    if p == 1.:
        lg[0, [53138, 68126, 114117]] = [64, 64, 50]
    with jax.enable_x64(True):
        lp, keep = map(np.asarray, gen._sample_prep(lg, temperature, p))
    want = gen.gumbel_pick(lp[0], keep[0], seed, 100)
    if p == 1.:
        assert keep.all() and want == 114117
    f = jax.jit(lambda x: ops.sample(x, ops.temp_div(temperature), p, np.uint32([seed]), np.uint32([100])))
    out = [np.asarray(o) for o in f(lg)]
    assert out[0][0] == want and out[4][0] >= 0
    engine.Engine._recheck(seed, 101, out, temperature)
