import torch


def compute_spec_logprobs(batch, logits_output, gathered_logits, accepted_token_ids):
    gathered_logprobs = torch.nn.functional.log_softmax(gathered_logits, dim=-1)
    logits_output.next_token_logprobs = gathered_logprobs.gather(1, accepted_token_ids.unsqueeze(-1)).squeeze(-1)
