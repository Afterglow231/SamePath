import torch


class Sampler(torch.nn.Module):
    def forward(self, logits, sampling_info, return_logprob):
        if sampling_info.is_all_greedy:
            batch_next_token_ids = torch.argmax(logits, -1)
            if return_logprob:
                from sglang.srt.batch_invariant_ops.xv_kernels import xv_log_softmax

                logprobs = xv_log_softmax(logits)
        return batch_next_token_ids, logprobs
