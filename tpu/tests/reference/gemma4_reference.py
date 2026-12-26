#!/usr/bin/env python3
"""Gemma-4-26B-A4B under SamePath XV on a CPU, operator by operator with xvref.py, a whole sequence at a time. Slow
and simple.

  python gemma4_reference.py MODEL_DIR ANSWERS.json PROMPTS.json [N]

checks the answers of generate.py: it feeds prompt and answer of the first N prompts and compares the
log-probability of every generated token, bit by bit.
"""

import json
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xvref as X

LOG2E = 1.4426950408889634
ROOT = 0.018798828125  # 2816 ** -0.5 rounded to bf16


class Checkpoint:
    """bf16 tensors of a safetensors directory as uint16 memory maps"""

    def __init__(self, path):
        self.t = {}
        for f in sorted(os.listdir(path)):
            if f.endswith(".safetensors"):
                p = os.path.join(path, f)
                with open(p, "rb") as h:
                    n = struct.unpack("<Q", h.read(8))[0]
                    for k, v in json.loads(h.read(n)).items():
                        if k != "__metadata__":
                            self.t[k] = (p, 8 + n + v["data_offsets"][0], tuple(v["shape"]), v["dtype"])

    def __call__(self, k):
        p, off, shape, dtype = self.t[k]
        if dtype != "BF16":
            raise ValueError(f"{k}: expected BF16, got {dtype}")
        return np.memmap(p, np.uint16, "r", off, shape)


def f32(u):
    """bf16 bits -> fp32"""
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def tables(P=1026):
    """cos | sin of the rotary embeddings of the sliding and the full layers, float64 rounded once to fp32"""
    t = np.arange(P, dtype=np.float64)[:, None]
    i1 = 1.0 / (10000.0 ** (np.arange(0, 256, 2, dtype=np.float64) / 256))
    i2 = np.concatenate([1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 512)), np.zeros(192)])
    return [np.concatenate([np.cos(t * i), np.sin(t * i)], 1).astype(np.float32) for i in (i1, i2)]


class Gemma:
    def __init__(self, path):
        self.g = Checkpoint(path)
        self.cs = tables()
        self.pre = "model.language_model."

    def layer(self, i, h, pos, rec=None):
        """rec: a dict that receives the output of every operator"""
        g = lambda n: np.ascontiguousarray(self.g(self.pre + f"layers.{i}." + n))

        def put(n, x):
            if rec is not None:
                rec[f"{i}.{n}"] = x
            return x

        full = i % 6 == 5
        D, tile = (512, 32) if full else (256, 64)
        T = h.shape[0]
        res = h
        x = X.rmsnorm(h, g("input_layernorm.weight"))
        q, k = X.gemm(x, g("self_attn.q_proj.weight")), X.gemm(x, g("self_attn.k_proj.weight"))
        v = k if full else X.gemm(x, g("self_attn.v_proj.weight"))
        norm = lambda t, w: X.rmsnorm(t.reshape(-1, D), w).reshape(T, -1, D)
        q, k = norm(q, g("self_attn.q_norm.weight")), norm(k, g("self_attn.k_norm.weight"))
        v = put("v", norm(v, None))
        q, k = put("q", X.rope(q, pos + 1, self.cs[full])), put("k", X.rope(k, pos + 1, self.cs[full]))
        o = put("attn", X.attend(q, pos, k, v, tile, LOG2E).reshape(T, 16 * D))
        x = put("o", X.gemm(o, g("self_attn.o_proj.weight"), 4))
        x = X.rmsnorm(x, g("post_attention_layernorm.weight"))
        x, res = X.rmsnorm(x, g("pre_feedforward_layernorm.weight"), r=res)
        put("res", res)
        a = X.gelu_mul(X.gemm(x, g("mlp.gate_proj.weight")), X.gemm(x, g("mlp.up_proj.weight")), 0)
        h1 = put("mlp", X.gemm(a, g("mlp.down_proj.weight"), 4))
        rw = X.mulscale(g("router.scale"), ROOT)
        lg = X.gemm(X.rmsnorm(res, rw), g("router.proj.weight"))
        w, ids = X.routing(lg, g("router.per_expert_scale"))
        put("w", w), put("ids", ids)
        x = X.rmsnorm(res, g("pre_feedforward_layernorm_2.weight"))
        y = np.empty((T, 8, 4, 2816), np.float32)
        gate_up, down = (self.g(f"{self.pre}layers.{i}.experts.{n}") for n in ("gate_up_proj", "down_proj"))
        for e in np.unique(ids):
            r, s = np.nonzero(ids == e)
            t = X.gemm(x[r], np.ascontiguousarray(gate_up[e]))
            t = X.gelu_mul(np.ascontiguousarray(t[:, :704]), np.ascontiguousarray(t[:, 704:]), 1)
            y[r, s] = X.gemm(t, np.ascontiguousarray(down[e]), 4, raw=True)
        h2 = put("moe", X.combine(y, w))
        w1, w2, w3 = (g(f"post_feedforward_layernorm{s}.weight") for s in ("_1", "_2", ""))
        return put("out", X.dual(h1, w1, h2, w2, w3, res, float(f32(g("layer_scalar"))[0])))

    def forward(self, ids, layers=30, rec=None):
        """token ids -> hidden rows after the final norm"""
        emb = self.g(self.pre + "embed_tokens.weight")
        h = X.mulscale(np.ascontiguousarray(emb[np.asarray(ids)]), math.sqrt(2816))
        for i in range(layers):
            h = self.layer(i, h, np.arange(len(ids)), rec)
        return X.rmsnorm(h, np.ascontiguousarray(self.g(self.pre + "norm.weight")))

    def logits(self, h):
        return X.gemm(h, self.g(self.pre + "embed_tokens.weight"))


def main():
    model, answers, prompts = sys.argv[1:4]
    d, G = json.load(open(answers)), Gemma(model)
    equal = total = 0
    for name, ids in json.load(open(prompts))[: int(sys.argv[4]) if len(sys.argv) > 4 else 1]:
        r = d["results"][name]
        out = r["output_ids"]
        if not ids or not out or len(out) != len(r["logprob"]) or not np.isfinite(r["logprob"]).all():
            sys.exit(f"{name}: invalid prompt or response")
        if any(type(t) is not int or not 0 <= t < 262144 for t in ids + out):
            sys.exit(f"{name}: token outside Gemma 4 vocabulary")
        h = G.forward(ids + out[:-1])[len(ids) - 1 :]
        lp, greedy = X.logprob(G.logits(h), out, d["temperature"], 30.0)
        if not d["temperature"] and not np.array_equal(greedy, out):
            sys.exit(f"{name}: greedy token mismatch")
        n = int((lp.view(np.int32) == np.array(r["logprob"], np.float32).view(np.int32)).sum())
        equal, total = equal + n, total + len(out)
        print(f"{name}: {n} of {len(out)} log-probabilities equal", flush=True)
    sys.exit(0 if total and equal == total else 1)


if __name__ == "__main__":
    main()
