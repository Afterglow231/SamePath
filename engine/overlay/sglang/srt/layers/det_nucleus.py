"""The seeded top-k / top-p draw of deterministic inference.

Rule, per row (seed s, position t):
    order    probability descending, equal values by token id
    mass     floor(probability * 2**40), int64, so the prefix sums do not depend on the order of the additions
    support  ranks j < top_k whose preceding mass is at most floor(top_p * 2**40); top_p >= 1 sets no limit
    token    argmax over the support of log(probability) + g, g the seeded Gumbel noise indexed by rank
A row without any limit draws as it does in a batch without top-k / top-p, with g indexed by token id, so the token of a
request does not depend on the sampling parameters of the other requests of its batch."""

import torch

MASS_BITS = 40
NO_LIMIT = 1 << 62


def greedy_rows(logits, top_ks):
    """Capture the first maximum before normalization can merge distinct logits."""
    return top_ks.reshape(-1) == 1, logits.argmax(dim=-1)


def apply_greedy(draw, locked):
    if locked is None:
        return draw
    rows, ids = locked
    return torch.where(rows, ids.to(draw.dtype), draw.reshape(-1)).reshape_as(draw)


def lock_support(probs, locked):
    """Represent greedy rows as singleton distributions for sampling-mask consumers."""
    rows, ids = locked
    index = ids[:, None]
    values = probs.gather(1, index)
    probs.masked_fill_(rows[:, None], 0)
    probs.scatter_(1, index, torch.where(rows[:, None], 1.0, values))


def softmax_aligned(x: torch.Tensor, log: bool = False) -> torch.Tensor:
    """torch.softmax or log_softmax over the last dimension of [n, V], with every row at a 16-byte boundary: torch assigns
    the elements of a row's sum to threads by address, so the bits would depend on the row's place in the batch."""
    fn = torch.log_softmax if log else torch.softmax
    pad = -x.shape[-1] % 4
    if pad == 0:
        return fn(x, dim=-1)
    padded = torch.nn.functional.pad(x, (0, pad), value=float("-inf"))
    return fn(padded, dim=-1)[..., :-pad].contiguous()


def mass_limit(top_ps: torch.Tensor) -> torch.Tensor:
    limit = (top_ps.to(torch.float32) * float(1 << MASS_BITS)).to(torch.int64)
    return torch.where(top_ps >= 1, NO_LIMIT, limit)


def nucleus_support(probs_sort: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
    """bool [n, V]: the ranks kept by the rule of the module docstring; probs_sort in stable descending order."""
    q = (probs_sort * float(1 << MASS_BITS)).to(torch.int64)
    before = torch.cumsum(q, dim=-1) - q
    rank = torch.arange(probs_sort.shape[1], device=probs_sort.device).view(1, -1)
    return (rank < top_ks.view(-1, 1)) & (before <= mass_limit(top_ps).view(-1, 1))


def seeded_nucleus_draw(
    probs: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """probs [n, V] fp32 from softmax, one row per draw; token ids [n], int32."""
    from sglang.srt.layers.sampler import multinomial_with_seed

    probs_sort, probs_idx = probs.sort(dim=-1, descending=True, stable=True)
    logp = probs_sort.to(torch.float64).log_()
    logp.masked_fill_(~nucleus_support(probs_sort, top_ks, top_ps), float("-inf"))
    free = ((top_ps >= 1) & (top_ks >= probs.shape[1])).view(-1, 1)
    logp = torch.where(free, torch.log(probs).to(torch.float64), logp)
    column = multinomial_with_seed(logp, seeds, positions).view(-1, 1)
    token = torch.where(free, column, torch.gather(probs_idx, 1, column))
    return token.view(-1).to(torch.int32)
