"""Unit tests for srt/layers/det_nucleus.py: the seeded draw of a request does not depend on its batch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.det_nucleus import nucleus_support, softmax_aligned
from sglang.srt.layers.sampler import (
    sampling_from_probs_torch,
    top_k_top_p_min_p_sampling_from_probs_torch,
)
from sglang.srt.sampling.sampling_params import TOP_K_ALL

VOCAB = 4096
DEVICE = "cuda"  # the hash of the noise is a GPU kernel


def _filtered(probs, top_ks, top_ps, seeds, positions):
    return top_k_top_p_min_p_sampling_from_probs_torch(
        probs, top_ks, top_ps, torch.zeros_like(top_ps), False, seeds, positions
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestSeededNucleusDraw(unittest.TestCase):
    def setUp(self):
        torch.set_default_device(DEVICE)
        self.addCleanup(torch.set_default_device, None)
        g = torch.Generator(DEVICE).manual_seed(0)
        n = 64
        self.probs = torch.softmax(torch.randn(n, VOCAB, generator=g) * 3, dim=-1)
        self.seeds = torch.randint(0, 1 << 30, (n,), generator=g)
        self.positions = torch.randint(0, 4096, (n,), generator=g)

    def test_row_without_limit_draws_as_in_a_batch_without_filters(self):
        n = self.probs.shape[0]
        alone = sampling_from_probs_torch(self.probs, self.seeds, self.positions)
        for top_p, top_k in ((0.9, TOP_K_ALL), (1.0, 1), (1.0, 20)):
            top_ps = torch.ones(n)
            top_ks = torch.full((n,), TOP_K_ALL)
            top_ps[::2] = top_p
            top_ks[::2] = top_k
            mixed = _filtered(self.probs, top_ks, top_ps, self.seeds, self.positions)
            self.assertTrue(torch.equal(mixed[1::2], alone[1::2]))

    def test_filtered_row_does_not_depend_on_the_batch(self):
        n = self.probs.shape[0]
        top_ps = torch.tensor([0.95, 0.5, 1.0, 0.8] * (n // 4))
        top_ks = torch.tensor([TOP_K_ALL, 50, TOP_K_ALL, 5] * (n // 4))
        batch = _filtered(self.probs, top_ks, top_ps, self.seeds, self.positions)
        for i in range(n):
            row = slice(i, i + 1)
            one = _filtered(
                self.probs[row], top_ks[row], top_ps[row], self.seeds[row], self.positions[row]
            )
            self.assertEqual(int(one), int(batch[i]))

    def test_mask_request_keeps_the_draw(self):
        n = self.probs.shape[0]
        top_ps, top_ks = torch.full((n,), 0.9), torch.full((n,), TOP_K_ALL)
        ids = _filtered(self.probs, top_ks, top_ps, self.seeds, self.positions)
        got, weights, order, selected = top_k_top_p_min_p_sampling_from_probs_torch(
            self.probs, top_ks, top_ps, torch.zeros(n), False, self.seeds, self.positions,
            return_filtered_probs=True,
        )
        self.assertTrue(torch.equal(ids, got))
        self.assertTrue(torch.equal(selected, self.probs[torch.arange(n), ids.long()]))
        self.assertTrue(bool((selected > 0).all()))

    def test_softmax_does_not_depend_on_the_place_in_the_batch(self):
        logits = torch.randn(16, VOCAB + 1) * 3  # rows start at different offsets from a 16-byte boundary
        for log in (False, True):
            batch = softmax_aligned(logits, log=log)
            for i in range(16):
                self.assertTrue(torch.equal(softmax_aligned(logits[i : i + 1].clone(), log=log)[0], batch[i]))

    def test_mixed_logits_match_target_verification(self):
        from sglang.srt.layers import sampler
        from sglang.srt.speculative.eagle_utils import _det_verify_pick_rows

        # Normalization rounds both leading probabilities to 0.5. The raw
        # maximum must still win for the greedy row, including during verify.
        logits = torch.zeros((2, 151936), dtype=torch.float32)
        logits[0] = -100
        logits[0, :2] = torch.tensor([0., 2.0**-30])
        info = SimpleNamespace(
            is_all_greedy=False, need_top_k_sampling=True, need_top_p_sampling=True,
            need_min_p_sampling=False, top_ks=torch.tensor([1, 100], dtype=torch.int32),
            top_ps=torch.tensor([1., .9]), min_ps=torch.zeros(2),
            temperatures=torch.tensor([[1.], [.6]]), sampling_seed=torch.tensor([77, 88]),
            sampling_mask_batch_indices=None, sampling_support_logprobs_capture_indices=None,
        )
        positions = torch.tensor([100, 200])
        service = object.__new__(sampler.Sampler)
        torch.nn.Module.__init__(service)
        service.rl_on_policy_target = None
        service.use_ascend_backend = service.use_log_softmax_logprob = False
        service.enable_deterministic = True
        service._preprocess_logits = lambda x, _: x
        service._sync_token_ids_across_tp = lambda *_: None
        cfg = SimpleNamespace(kernel=SimpleNamespace(sampling_backend="pytorch"))
        with patch.object(sampler, "get_exec", return_value=cfg):
            ids = service.forward(SimpleNamespace(next_token_logits=logits.clone()), info, False, [], [], positions)
            verified = _det_verify_pick_rows(logits, info.temperatures, info.sampling_seed, info.top_ks,
                                             info.top_ps, info.min_ps, positions, True)
        self.assertEqual(int(ids[0]), 1)
        self.assertTrue(torch.equal(ids, verified))

    def test_support(self):
        p = torch.tensor([[0.5, 0.25, 0.125, 0.125]])
        k, all_k = torch.tensor([2]), torch.tensor([TOP_K_ALL])
        self.assertEqual(nucleus_support(p, k, torch.tensor([1.0])).tolist(), [[True, True, False, False]])
        self.assertEqual(nucleus_support(p, all_k, torch.tensor([0.5])).tolist(), [[True, True, False, False]])
        self.assertEqual(nucleus_support(p, all_k, torch.tensor([0.25])).tolist(), [[True, False, False, False]])


if __name__ == "__main__":
    unittest.main()
