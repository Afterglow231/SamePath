from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.sampler import sample
from sglang.srt.ops.kernels import rms_norm
from sglang.srt.vision import encode


class TinyModel:
    def __init__(self, config):
        self.proj = RowParallelLinear()

    def forward(self, x, positions, seed, image=None):
        if image is not None:
            x = encode(image)
        positions = positions + 1
        return sample(self.proj.forward(rms_norm(x)), seed), positions
