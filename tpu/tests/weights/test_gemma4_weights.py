"""All layers of Gemma-4-26B-A4B on 4 simulated chips (simulation.py) against the C++ reference. Needs the weights
and about 20 GB of memory:

  GEMMA4_26B=/path/to/gemma-4-26B-A4B-it [GEMMA4_26B_ASSISTANT=/path/to/assistant] pytest
  tests/weights/test_gemma4_weights.py
"""

import os

import jax
import numpy as np
import pytest
import simulation
import xvref
from gemma4_reference import Gemma

from samepath_tpu import engine, gemma4, gemma4_mtp

MODEL, DRAFT = os.environ.get("GEMMA4_26B"), os.environ.get("GEMMA4_26B_ASSISTANT")
pytestmark = pytest.mark.skipif(not MODEL, reason="GEMMA4_26B is not set")
NEW = 6


@pytest.mark.parametrize("k, T", [(0, 0.0), (3, 0.6)])
def test_engine(monkeypatch, k, T):
    if k and not DRAFT:
        pytest.skip("GEMMA4_26B_ASSISTANT is not set")
    simulation.install(monkeypatch, gemma4, MODEL)
    rng = np.random.default_rng(k)
    prompts = [(f"p{n}", rng.integers(1000, 200000, n).tolist()) for n in (7, 35, 18)]
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]), ("tp",))
    cfg, P = gemma4.load(MODEL, mesh=mesh)
    D = gemma4_mtp.load(DRAFT) if k else None
    E = engine.Engine(cfg, P, gemma4.tables(), D, mesh, gemma4, gemma4_mtp if k else None)
    # the third prompt needs a refill
    out, _ = E.generate(prompts, NEW, T=T, top_p=0.95 if T else 1.0, slots=2, k=k)
    ref = Gemma(MODEL)
    for name, ids in prompts:
        tokens, got = out[name]["output_ids"], np.float32(out[name]["logprob"])
        logits = ref.logits(ref.forward(ids + tokens[:-1])[len(ids) - 1 :])
        want, best = xvref.logprob(logits, tokens, T, 30.0)
        assert got.tobytes() == want.tobytes(), name
        assert T or tokens == best.tolist(), name
