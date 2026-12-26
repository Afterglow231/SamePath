"""Models built from ref.ops: qwen3 (dense), gemma4 (mixture of experts), qwen35_moe (Gated DeltaNet and experts).

A model has two methods: forward(ids) -> final hidden rows [T, H] bf16, and logits(rows) -> [M, V] fp32. forward runs the whole
sequence at once. That covers decoding too: under the plan a row's result depends only on the tokens up to it."""
import importlib
import json
import struct
from pathlib import Path

import numpy as np

# model_type in config.json -> module and class
MODELS = {"qwen3": ("qwen3", "Qwen3"), "gemma4": ("gemma4", "Gemma4"), "qwen3_5_moe": ("qwen35_moe", "Qwen35Moe")}


class Checkpoint:
    """The bf16 tensors of a folder of safetensors files: ckpt(name) is a uint16 view of the mapped file, read only"""

    def __init__(self, path):
        self.path = Path(path)
        self.config = json.loads((self.path / "config.json").read_text())
        self.files, self.tensors = {}, {}
        for f in sorted(self.path.glob("*.safetensors")):
            with open(f, "rb") as h:
                self.files[f] = np.memmap(f, np.uint8, "r")
                n = struct.unpack("<Q", h.read(8))[0]
                for name, t in json.loads(h.read(n)).items():
                    if name in self.tensors:
                        raise ValueError(f"{name} is in {self.tensors[name][0].name} and in {f.name}")
                    if name != "__metadata__":
                        self.tensors[name] = (f, [8 + n + o for o in t["data_offsets"]], tuple(t["shape"]), t["dtype"])
        if not self.tensors:
            raise FileNotFoundError(f"no safetensors files in {path}")

    def __contains__(self, name):
        return name in self.tensors

    def __call__(self, name):
        f, (start, end), shape, dtype = self.tensors[name]
        if dtype != "BF16":
            raise TypeError(f"{name} is {dtype}; the plan starts from bf16 weights")
        return np.require(self.files[f][start:end].view(np.uint16).reshape(shape), requirements="A")


def load_model(path, **kw):
    """The reference model for a checkpoint folder, chosen by the model_type in its config.json"""
    ckpt = Checkpoint(path)
    kind = ckpt.config["model_type"]
    if kind not in MODELS:
        raise ValueError(f"no reference model for model_type {kind!r}; known: {sorted(MODELS)}")
    module, cls = MODELS[kind]
    return getattr(importlib.import_module(f"{__name__}.{module}"), cls)(ckpt, **kw)
