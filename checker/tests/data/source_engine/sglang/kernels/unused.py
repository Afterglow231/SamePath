import torch


def old_norm(x):
    return x / torch.sqrt(torch.mean(x * x, -1, keepdim=True))
