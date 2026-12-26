import torch


def compute_spec_logprobs(batch, logits_output, gathered_logits, accepted_token_ids):
    from sglang.srt.batch_invariant_ops.xv_kernels import xv_log_softmax

    gathered_logprobs = xv_log_softmax(gathered_logits)
    logits_output.next_token_logprobs = gathered_logprobs.gather(1, accepted_token_ids.unsqueeze(-1)).squeeze(-1)
