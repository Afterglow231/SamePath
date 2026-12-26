import torch


class Sampler(torch.nn.Module):
    def forward(self, logits, sampling_info, return_logprob):
        if sampling_info.is_all_greedy:
            batch_next_token_ids = torch.argmax(logits, -1)
            if return_logprob:
                logprobs = torch.nn.functional.log_softmax(logits, dim=-1)
        return batch_next_token_ids, logprobs
