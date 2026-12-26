import torch


def encode(image):
    return torch.softmax(image, -1)
