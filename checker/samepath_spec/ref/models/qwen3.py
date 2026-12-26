"""Qwen3 (dense, e.g. Qwen3-8B) under the XV plan."""
import numpy as np

from .. import ops


class Qwen3:
    def __init__(self, ckpt, layers=None, rope_table=None):
        """layers: run only the first ones. rope_table: use this fp32 table instead of ops.rope_table"""
        c = self.config = ckpt.config
        if c.get("attention_bias") or c.get("rope_scaling") or c.get("use_sliding_window"):
            raise ValueError("attention bias, rope scaling and sliding windows are not covered by this reference")
        self.ckpt, self.table = ckpt, rope_table
        self.layers = layers or c["num_hidden_layers"]
        self.D = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
        self.eps = c["rms_norm_eps"]
        self.head = "model.embed_tokens.weight" if c.get("tie_word_embeddings") else "lm_head.weight"

    def layer(self, i, s, pos, table, put):
        """One decoder layer. s: its input, fp32 (the unrounded sum with the residual). Returns the MLP output and the residual."""
        w = lambda name: self.ckpt(f"model.layers.{i}.{name}.weight")
        out = lambda name, x: put(f"{i}.{name}", x)
        heads = lambda x: x.reshape(len(x), -1, self.D)
        res = ops.to_bf16(s)
        x = out("input_norm", ops.rmsnorm(s, w("input_layernorm"), self.eps))
        q, k, v = (heads(ops.linear(x, w(f"self_attn.{n}_proj"))) for n in "qkv")
        q, k = ops.qk_norm_rope(q, k, w("self_attn.q_norm"), w("self_attn.k_norm"), pos, table, self.eps)
        out("q", q), out("k", k), out("v", v)
        o = out("attention", ops.attention(q, k, v, pos, self.D ** -0.5))
        o = out("o_proj", ops.linear(o.reshape(len(o), -1), w("self_attn.o_proj"), cells=4))
        s, res = ops.residual_add(o, res)
        x = out("post_attention_norm", ops.rmsnorm(s, w("post_attention_layernorm"), self.eps))
        a = out("silu_mul", ops.silu_mul(ops.linear(x, w("mlp.gate_proj")), ops.linear(x, w("mlp.up_proj"))))
        return out("down_proj", ops.linear(a, w("mlp.down_proj"), cells=4)), res

    def forward(self, ids, record=None):
        """Token ids -> hidden rows after the final norm. record: a dict that receives every operator's output"""
        def put(name, x):
            if record is not None:
                record[name] = x
            return x
        pos = np.arange(len(ids))
        table = self.table if self.table is not None else ops.rope_table(len(ids), self.D, self.config["rope_theta"])
        h = put("embed", ops.embed(self.ckpt("model.embed_tokens.weight"), ids))
        s = ops.to_f32(h)
        for i in range(self.layers):
            y, res = self.layer(i, s, pos, table, put)
            s, _ = ops.residual_add(y, res)
        return put("norm", ops.rmsnorm(s, self.ckpt("model.norm.weight"), self.eps))

    def logits(self, h):
        return ops.lm_head(h, self.ckpt(self.head))
