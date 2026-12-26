"""The first layers of Qwen3-8B on 1, 2 and 4 simulated chips (simulation.py) against xvjax. Needs the weights:

QWEN3_8B=/path/to/Qwen3-8B [QWEN3_8B_EAGLE3=eagle3.npz] pytest tests/weights/test_qwen3.py
"""

import os

import jax
import numpy as np
import pytest
import simulation

from samepath_tpu import eagle3, engine, qwen3
from xvjax import gen, model

MODEL, DRAFT = os.environ.get("QWEN3_8B"), os.environ.get("QWEN3_8B_EAGLE3")
pytestmark = pytest.mark.skipif(not MODEL, reason="QWEN3_8B is not set")
LAYERS, NEW = 2, 6


def prompts():
    rng = np.random.default_rng(0)
    return [(f"p{i}", rng.integers(100, 90000, 5 + 3 * i).tolist()) for i in range(17)]


def bits(answers):
    return {p: (r["output_ids"], np.float32(r["logprob"]).view(np.uint32).tolist()) for p, r in answers.items()}


@pytest.fixture(scope="module")
def reference():
    with jax.enable_x64(True):
        W, table = model.Weights(MODEL, LAYERS), jax.numpy.asarray(qwen3.tables())
        return {T: bits(gen.generate(W, table, prompts(), NEW, T, 0.95 if T else 1.0)) for T in (0.0, 0.6)}


@pytest.mark.parametrize("chips", [1, 2, 4])
def test_engine(reference, monkeypatch, chips):
    simulation.install(monkeypatch, qwen3)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:chips]), ("tp",)) if chips > 1 else None
    cfg, P = qwen3.load(MODEL, LAYERS, mesh)
    E = engine.Engine(cfg, P, qwen3.tables(), eagle3.load(DRAFT) if DRAFT else None, mesh)
    for k, slots, T in [(0, 16, 0.0), (0, 3, 0.6)] + [(2, 3, 0.6), (3, 8, 0.0)] * bool(DRAFT):
        some = prompts()[: slots + 1]  # one more than the slots: it needs a refill
        out, _ = E.generate(some, NEW, T=T, top_p=0.95 if T else 1.0, slots=slots, k=k)
        assert bits(out) == {p: reference[T][p] for p, _ in some}, (k, slots, T)
