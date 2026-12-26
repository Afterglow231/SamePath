"""Gemma 4 text model with experts (Gemma-4-26B-A4B) under the XV plan."""
import math

import numpy as np

from .. import ops


class Gemma4:
    def __init__(self, ckpt, layers=None, rope_table=None, prefix="model.language_model."):
        """layers: run only the first ones. rope_table: a function (rows, head size, theta, part) -> fp32 table that replaces
        ops.rope_table (the two kinds of layers need two tables)"""
        c = self.config = ckpt.config.get("text_config", ckpt.config)
        if not c.get("enable_moe_block") or c.get("num_kv_shared_layers") or c.get("hidden_size_per_layer_input"):
            raise ValueError("this reference covers the Gemma 4 variant with experts, without shared KV layers or per-layer inputs")
        self.ckpt, self.prefix, self.rope_table = ckpt, prefix, rope_table or ops.rope_table
        self.layers = layers or c["num_hidden_layers"]
        self.H, self.eps = c["hidden_size"], c["rms_norm_eps"]
        # the model keeps H^-0.5 in a bf16 buffer and multiplies the router's scale by it
        self.router_root = ops.to_f32(ops.to_bf16(np.full(1, self.H ** -0.5, np.float32)))

    def attention_shape(self, i):
        """(full attention?, head size, key heads, window, (theta, part of the head that is rotated)) of layer i"""
        c = self.config
        kind = c["layer_types"][i]
        r = c["rope_parameters"][kind]
        rope = (r["rope_theta"], r.get("partial_rotary_factor", 1.0))
        if kind == "full_attention":
            return True, c["global_head_dim"], c["num_global_key_value_heads"], None, rope
        return False, c["head_dim"], c["num_key_value_heads"], c["sliding_window"], rope

    def layer(self, i, h, pos, tables, put):
        w = lambda name: self.ckpt(f"{self.prefix}layers.{i}.{name}")
        out = lambda name, x: put(f"{i}.{name}", x)
        norm = lambda x, name, **kw: ops.rmsnorm(x, None if name is None else w(name + ".weight"), self.eps, **kw)
        lin = lambda x, name, cells=1: ops.linear(x, w(name + ".weight"), cells)
        full, D, _, window, rope = self.attention_shape(i)
        T = len(h)

        # attention
        x = out("input_norm", norm(h, "input_layernorm"))
        q, k = lin(x, "self_attn.q_proj"), lin(x, "self_attn.k_proj")
        v = k if full and self.config["attention_k_eq_v"] else lin(x, "self_attn.v_proj")
        q, k, v = (a.reshape(T, -1, D) for a in (q, k, v))
        # rotary positions start at 1: the served model class adds 1 to every position
        q, k = ops.qk_norm_rope(q, k, w("self_attn.q_norm.weight"), w("self_attn.k_norm.weight"), pos + 1, tables[(D, *rope)], self.eps)
        v = norm(v, None)
        out("q", q), out("k", k), out("v", v)
        o = out("attention", ops.attention(q, k, v, pos, 1.0, window=window))
        o = out("o_proj", lin(o.reshape(T, -1), "self_attn.o_proj", 4))
        s, res = ops.residual_add(norm(o, "post_attention_layernorm"), h)
        out("residual", res)

        # dense MLP
        x = norm(s, "pre_feedforward_layernorm")
        a = ops.gelu_mul(lin(x, "mlp.gate_proj"), lin(x, "mlp.up_proj"), "tanh")
        dense = out("mlp", lin(a, "mlp.down_proj", 4))

        # experts: the router and the experts read the rounded residual
        scale = ops.to_bf16(ops.to_f32(w("router.scale")) * self.router_root)
        logits = out("router_logits", lin(ops.rmsnorm(res, scale, self.eps), "router.proj"))
        weights, ids = ops.moe_router_gemma4(logits, self.config["top_k_experts"], w("router.per_expert_scale"))
        out("router_weights", weights), out("router_ids", ids)
        y = ops.moe_experts(norm(res, "pre_feedforward_layernorm_2"), ids, w("experts.gate_up_proj"), w("experts.down_proj"),
                            lambda gate, up: ops.gelu_mul(gate, up, "none"))
        experts = out("experts", ops.moe_combine(y, weights))

        n = lambda name: w(f"post_feedforward_layernorm{name}.weight")
        return out("output", ops.norm_residual_scale(dense, n("_1"), experts, n("_2"), n(""), res, w("layer_scalar"), self.eps))

    def forward(self, ids, record=None):
        """Token ids -> hidden rows after the final norm. record: a dict that receives every operator's output"""
        def put(name, x):
            if record is not None:
                record[name] = x
            return x
        tables = {}
        for i in range(self.layers):
            _, D, _, _, (theta, part) = self.attention_shape(i)
            if (D, theta, part) not in tables:
                tables[D, theta, part] = self.rope_table(len(ids) + 1, D, theta, part)
        h = put("embed", ops.embed(self.ckpt(self.prefix + "embed_tokens.weight"), ids, math.sqrt(self.H)))
        pos = np.arange(len(ids))
        for i in range(self.layers):
            h = self.layer(i, h, pos, tables, put)
        return put("norm", ops.rmsnorm(h, self.ckpt(self.prefix + "norm.weight"), self.eps))

    def logits(self, h):
        x = ops.lm_head(h, self.ckpt(self.prefix + "embed_tokens.weight"))
        return ops.softcap(x, self.config["final_logit_softcapping"])
