import torch


def sample(logits, seed):
    if seed is None:
        return torch.multinomial(logits, 1)
    return torch.argmax(logits, -1)
