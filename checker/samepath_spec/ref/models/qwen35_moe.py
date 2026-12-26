"""Qwen3.5 / 3.6 MoE text model (Qwen3.6-35B-A3B) under the XV plan: three Gated DeltaNet layers, then one full-attention layer, and so
on; every layer has 256 routed experts and one shared expert."""
import numpy as np

from .. import gdn, ops


class ExpertWeights:
    """gate_up weights of the routed experts, read one expert at a time.

    The engine sets weight blocks below 2^-64 to zero when it loads a dense layer, but not here. In this checkpoint every tiny
    expert block has the exponent -124. For exponents up to -108 the engine's scale 2^(21 - e) wraps around to a tiny number, all
    integers become 0 and the block counts as zero after all. That case is reproduced here. A block between -107 and -65 keeps its
    value, and ops.linear refuses it if the result would leave the fp32 exponent range."""

    def __init__(self, w):
        self.w = w

    def __getitem__(self, e):
        w = np.array(self.w[e])
        blocks = w.reshape(len(w), -1, 128)
        exponent = ((blocks & 0x7FFF).max(2) >> 7).astype(int) - 127
        blocks[exponent <= -108] = 0
        return w


class Qwen35Moe:
    def __init__(self, ckpt, layers=None, rope_table=None, prefix="model.language_model."):
        """layers: run only the first ones. rope_table: use this fp32 table instead of ops.rope_table"""
        c = self.config = ckpt.config.get("text_config", ckpt.config)
        if c.get("attention_bias") or c.get("use_sliding_window"):
            raise ValueError("attention bias and sliding windows are not covered by this reference")
        if not c.get("attn_output_gate", True) or not c.get("norm_topk_prob", True):
            raise ValueError("this reference needs a gated attention output and expert weights that are renormalised to sum 1")
        if c["linear_key_head_dim"] != gdn.HEAD or c["linear_value_head_dim"] != gdn.HEAD or c["linear_conv_kernel_dim"] != 4:
            raise ValueError("Gated DeltaNet heads must have size 128 and the convolution 4 taps")
        self.ckpt, self.prefix, self.table = ckpt, prefix, rope_table
        self.layers = layers or c["num_hidden_layers"]
        self.D, self.eps = c["head_dim"], c["rms_norm_eps"]
        rope = c["rope_parameters"]
        # interleaved multimodal rope: for text all three position axes are equal, so it is the plain one
        self.rope_dim, self.theta = int(self.D * rope["partial_rotary_factor"]), rope["rope_theta"]
        self.head = prefix + "embed_tokens.weight" if c.get("tie_word_embeddings") else "lm_head.weight"

    def norm(self, x, name):
        """RMS norm with the scale 1 + w: the checkpoint stores the scale minus one, the addition is one fp32 operation"""
        return ops.rmsnorm(x, np.float32(1) + ops.to_f32(self.ckpt(f"{self.prefix}{name}.weight")), self.eps)

    def full_attention(self, i, x, pos, table, out):
        T, D, R = len(x), self.D, self.rope_dim
        w = lambda name: self.ckpt(f"{self.prefix}layers.{i}.self_attn.{name}.weight")
        heads = lambda a, d: a.reshape(T, -1, d)
        q, gate = np.split(heads(ops.linear(x, w("q_proj")), 2 * D), 2, axis=2)     # each head's row holds its q, then its gate
        k, v = heads(ops.linear(x, w("k_proj")), D), heads(ops.linear(x, w("v_proj")), D)
        turned = []
        for a, name in ((q, "q_norm"), (k, "k_norm")):
            a = self.norm(np.ascontiguousarray(a), f"layers.{i}.self_attn.{name}")
            turned.append(np.concatenate([ops.rope(a[:, :, :R], pos, table), a[:, :, R:]], 2))   # only the first 64 values turn
        q, k = out("q", turned[0]), out("k", turned[1])
        o = out("attention", ops.attention(q, k, out("v", v), pos, D ** -0.5))
        o = out("attention_gate", ops.sigmoid_gate_mul(o, gate))
        return out("o_proj", ops.linear(o.reshape(T, -1), w("o_proj"), cells=4))

    def linear_attention(self, i, x, call_end, out):
        T, H = len(x), gdn.HEAD
        w = lambda name: self.ckpt(f"{self.prefix}layers.{i}.linear_attn.{name}")
        HK, HV = self.config["linear_num_key_heads"], self.config["linear_num_value_heads"]
        qkv, z, b, a = gdn.gdn_inproj(x, np.concatenate([w("in_proj_qkv.weight"), w("in_proj_z.weight")]),
                                      np.concatenate([w("in_proj_b.weight"), w("in_proj_a.weight")]), HK, HV)
        out("gdn_inproj", qkv), out("z", z), out("b", b), out("a", a)
        qkv = out("gdn_conv", gdn.gdn_conv(qkv, w("conv1d.weight")))
        q, k, v = (t.reshape(T, -1, H) for t in np.split(qkv, [HK * H, 2 * HK * H], axis=1))
        g, beta = gdn.gdn_gate(a, b, w("A_log"), w("dt_bias"))
        out("g", g), out("beta", beta)
        o, _ = gdn.gdn_recurrence(gdn.gdn_l2norm(q), gdn.gdn_l2norm(k), v, g, beta, call_end=call_end)
        y = out("gdn_out", gdn.gdn_out(out("gdn_recurrence", o), z, w("norm.weight"), self.eps))
        return out("out_proj", ops.linear(y, w("out_proj.weight"), cells=4))

    def experts(self, i, x, out):
        w = lambda name: self.ckpt(f"{self.prefix}layers.{i}.mlp.{name}")
        logits = out("router_logits", ops.linear(x, w("gate.weight")))
        weights, ids = ops.moe_router(logits, self.config["num_experts_per_tok"])
        out("router_weights", weights), out("router_ids", ids)
        y = ops.moe_experts(x, ids, ExpertWeights(w("experts.gate_up_proj")), w("experts.down_proj"), ops.silu_mul)
        routed = out("experts", ops.moe_combine(y, weights, keep_cells=True))
        a = ops.silu_mul(ops.linear(x, w("shared_expert.gate_proj.weight")), ops.linear(x, w("shared_expert.up_proj.weight")))
        shared = out("shared_expert", ops.to_bf16(ops.linear_cells(a, w("shared_expert.down_proj.weight"), 4)))
        return out("moe", ops.moe_shared_gate_add(routed, shared, x, w("shared_expert_gate.weight")))

    def forward(self, ids, record=None, call_end=None):
        """Token ids -> hidden rows after the final norm. record: a dict that receives every operator's output.
        call_end: see gdn.gdn_recurrence; None means token-by-token decoding, which is what the plan defines."""
        def put(name, x):
            if record is not None:
                record[name] = x
            return x
        pos = np.arange(len(ids))
        table = self.table if self.table is not None else ops.rope_table(len(ids), self.rope_dim, self.theta)
        res = put("embed", ops.embed(self.ckpt(self.prefix + "embed_tokens.weight"), ids))
        s = ops.to_f32(res)
        for i in range(self.layers):
            out = lambda name, x, i=i: put(f"{i}.{name}", x)
            x = out("input_norm", self.norm(s, f"layers.{i}.input_layernorm"))
            if self.config["layer_types"][i] == "full_attention":
                y = self.full_attention(i, x, pos, table, out)
            else:
                y = self.linear_attention(i, x, call_end, out)
            s, res = ops.residual_add(y, res)                        # the norm reads the unrounded sum
            x = out("post_attention_norm", self.norm(s, f"layers.{i}.post_attention_layernorm"))
            s, res = ops.residual_add(self.experts(i, x, out), res)
        return put("norm", self.norm(s, "norm"))

    def logits(self, h):
        return ops.lm_head(h, self.ckpt(self.head))
