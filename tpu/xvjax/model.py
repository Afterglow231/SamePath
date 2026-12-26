"""Qwen3-8B under SamePath XV in plain JAX: the readable reference of the TPU engine, for one device.

embedding -> 36 layers -> norm -> lm_head. One layer: RMSNorm, qkv product, norm and rotation of q and k, attention,
o product (4 cells), RMSNorm, gate / up product, SiLU, down product (4 cells). The hidden rows between the operators
are bf16. The addition of a layer output to the residual belongs to the next RMSNorm.
"""

import glob
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import safetensors

from xvjax import attn, bal8, ops

F = jnp.float32
CELLS = 4  # cells of the products that are split by inputs over several chips (o_proj, down_proj)
QK_SCALE = float(np.float32(128**-0.5 * 1.4426950408889634))


class Cfg:
    """the sizes in config.json"""

    def __init__(self, d):
        self.H = d["hidden_size"]
        self.L = d["num_hidden_layers"]
        self.HQ = d["num_attention_heads"]
        self.HK = d["num_key_value_heads"]
        self.D = d.get("head_dim", self.H // self.HQ)
        self.I = d["intermediate_size"]
        self.V = d["vocab_size"]
        self.eps = d["rms_norm_eps"]


# ------------------------------------------------------------------ weights
def planes_from_bf16(w, e):
    """the digits of a bf16 weight [N, K] from its stored block exponents e [N, NB]: the same values as
    bal8.slices(w)"""
    N, K = w.shape
    NB = e.shape[-1]
    sc = jax.lax.bitcast_convert_type((21 - e + 127) << 23, F)
    q = (w.astype(F).reshape(N, NB, 128) * sc[:, :, None]).astype(jnp.int32).reshape(N, K)
    v = (q + 0x808080) ^ 0x808080
    return (v >> 16).astype(jnp.int8), (v >> 8).astype(jnp.int8), v.astype(jnp.int8), e


class Weights:
    """a Qwen3-8B safetensors directory on the default device: weights in bf16 with their block exponents. n_layers:
    only the first layers"""

    def __init__(self, path, n_layers=None):
        from samepath_tpu.validation import validate_model, bf16_weight
        cfg = json.load(open(os.path.join(path, "config.json")))
        validate_model(cfg)
        self.cfg = Cfg(cfg)
        c = self.cfg
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        self.h = {}
        for f in files:
            hd = safetensors.safe_open(f, "np")
            for n in hd.keys():
                self.h[n] = hd
        self.n_layers = n_layers or c.L
        g = lambda n: jnp.asarray(bf16_weight(self.h[n], n))
        self.get = g
        self.embed = g("model.embed_tokens.weight")
        self.norm = g("model.norm.weight")
        # the digits of the weights are computed again in every product (planes_from_bf16), which saves memory
        layers = {k: [] for k in ("qkv", "o", "gu", "down")}
        norms = {k: [] for k in ("in", "post", "qn", "kn")}
        exps = jax.jit(lambda w: bal8.slices(w)[3])
        for i in range(self.n_layers):
            pre = f"model.layers.{i}."
            ws = {
                "qkv": jnp.concatenate(
                    [
                        g(pre + "self_attn.q_proj.weight"),
                        g(pre + "self_attn.k_proj.weight"),
                        g(pre + "self_attn.v_proj.weight"),
                    ]
                ),
                "o": g(pre + "self_attn.o_proj.weight"),
                "gu": jnp.concatenate([g(pre + "mlp.gate_proj.weight"), g(pre + "mlp.up_proj.weight")]),
                "down": g(pre + "mlp.down_proj.weight"),
            }
            for k, w in ws.items():
                layers[k].append((w, exps(w)))
            norms["in"].append(g(pre + "input_layernorm.weight"))
            norms["post"].append(g(pre + "post_attention_layernorm.weight"))
            norms["qn"].append(g(pre + "self_attn.q_norm.weight"))
            norms["kn"].append(g(pre + "self_attn.k_norm.weight"))
        self.layers = [{k: layers[k][i] for k in layers} for i in range(self.n_layers)]
        self.norms = [{k: norms[k][i] for k in norms} for i in range(self.n_layers)]
        lm = g("lm_head.weight")
        self.lm = (lm, exps(lm))


# ------------------------------------------------------------------ forward
def layer(c, x, residual, lw, nw, kc, vc, pos, cos_sin, first):
    """one layer for B requests: x, residual [B, Q, H] bf16 of Q new rows per request at the positions pos [B, Q],
    caches kc, vc [B, Lmax, HK, D] bf16 -> x, residual, kc, vc. first: the first layer, where x itself is the
    residual"""
    B, Q, H = x.shape
    T = B * Q
    x2 = x.reshape(T, H)
    if first:
        residual2 = x2
        h = ops.rmsnorm(x2, nw["in"], c.eps)
    else:
        h, residual2 = ops.rmsnorm(x2, nw["in"], c.eps, residual.reshape(T, H))
    qkv = bal8.gemm(h, planes_from_bf16(*lw["qkv"]))
    q, k, v = qkv[:, : c.HQ * c.D], qkv[:, c.HQ * c.D : (c.HQ + c.HK) * c.D], qkv[:, (c.HQ + c.HK) * c.D :]
    q, k = ops.qk_norm_rope(pos.reshape(T), q, k, nw["qn"], nw["kn"], c.eps, c.eps, cos_sin, c.D)
    q = q.reshape(B, Q, c.HQ, c.D)
    k = k.reshape(B, Q, c.HK, c.D)
    v = v.reshape(B, Q, c.HK, c.D)
    # the new keys and values go to the cache first
    bidx = jnp.arange(B)[:, None].repeat(Q, 1)
    kc = kc.at[bidx, pos].set(k)
    vc = vc.at[bidx, pos].set(v)
    o = jax.vmap(lambda qq, kk, vv, pp: attn.attend(qq, kk, vv, pp, QK_SCALE))(q, kc, vc, pos)  # [B, Q, HQ, D]
    o = bal8.gemm(o.reshape(T, c.HQ * c.D), planes_from_bf16(*lw["o"]), cells=CELLS)
    h, residual2 = ops.rmsnorm(o, nw["post"], c.eps, residual2)
    gu = bal8.gemm(h, planes_from_bf16(*lw["gu"]))
    a = ops.silu_mul(gu)
    y = bal8.gemm(a, planes_from_bf16(*lw["down"]), cells=CELLS)
    return y.reshape(B, Q, H), residual2.reshape(B, Q, H), kc, vc


def lm_logits(c, W, x, residual):
    """the last norm and the lm_head: rows x [T, H] -> fp32 logits (bf16 values) [T, V]"""
    h, _ = ops.rmsnorm(x, W.norm, c.eps, residual)
    lg = bal8.gemm(h, planes_from_bf16(*W.lm))
    return lg.astype(F)
