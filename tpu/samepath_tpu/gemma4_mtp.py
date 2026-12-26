"""The published Gemma 4 assistant (4 layers: 3 sliding, 1 full; hidden size 1024) as a draft in plain bf16 JAX on 4
chips.

It has no cache of its own: its queries read the keys and values of the target's last sliding and last full layer.
Its arithmetic is not bit-exact and does not have to be: a draft only decides how many verified tokens one step
yields, never which tokens.
"""

import jax
import jax.numpy as jnp
import numpy as np

from samepath_tpu import attention_wide

F, B16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
KINDS = "SSSG"  # config.layer_types of the assistant: sliding, sliding, sliding, full


def load(path):
    """safetensors directory -> weights on the device"""
    from samepath_tpu.gemma4 import Ckpt

    C = Ckpt(path)
    t = lambda k: jax.lax.bitcast_convert_type(jnp.asarray(np.array(C(k))), B16)
    D = {
        "embed": t("model.embed_tokens.weight"),
        "norm": t("model.norm.weight"),
        "pre": t("pre_projection.weight"),
        "post": t("post_projection.weight"),
    }
    for i in range(len(KINDS)):
        for s in (
            "self_attn.q_proj",
            "self_attn.o_proj",
            "self_attn.q_norm",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            D[f"{i}.{s}"] = t(f"model.layers.{i}.{s}.weight")
        D[f"{i}.scalar"] = t(f"model.layers.{i}.layer_scalar")
    return D


def _norm(x, w=None, eps=1e-6):
    x = x.astype(F)
    x = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps)
    return x if w is None else x * w.astype(F)


def _lin(x, w):
    return jnp.einsum("bk,nk->bn", x.astype(B16), w, preferred_element_type=F)


def drafts(M, k, P, D, kc, vc, cs, tok, hid, cur, tp):
    """k greedy tokens after tok [B]. hid [B, H]: the final hidden state of the target at the position before tok.
    cur [B]: tokens in the cache of the target. M, P, kc, vc, cs: module, weights, caches and rotary tables of the
    target"""
    B = tok.shape[0]
    c = jax.lax.axis_index("tp")

    def cut(w, axis):
        n = w.shape[axis] // tp
        return jax.lax.dynamic_slice_in_dim(w, c * n, n, axis)

    last = jnp.maximum(cur - 1, 0).astype(I32)
    grp, r = jnp.arange(kc["S"].shape[1], dtype=I32), M.rep(B, tp)
    nch = jnp.max(last) // 64 + 1

    lanes = {"S": r, "G": 2 * r}
    plans = {
        kind: attention_wide.plan(kc[kind].shape[3], grp, last, 1, hk, 4 // hk, lanes[kind], write=False)
        for kind, hk in (("S", 2), ("G", 1))
    }

    def attention(i, x):
        kind = KINDS[i]
        d, hk = (256, 2) if kind == "S" else (512, 1)
        q = _norm(_lin(x, cut(D[f"{i}.self_attn.q_proj"], 0)).reshape(B, 4, d), D[f"{i}.self_attn.q_norm"])
        t = cs[kind][jnp.maximum(last, 0)][:, None]  # the queries sit at the last cached position
        n = t.shape[-1] // 2
        a, b = q[..., :n], q[..., d // 2 : d // 2 + n]
        q = jnp.concatenate(
            [
                a * t[..., :n] - b * t[..., n:],
                q[..., n : d // 2],
                b * t[..., :n] + a * t[..., n:],
                q[..., d // 2 + n :],
            ],
            -1,
        )
        o, _, _ = attention_wide.attend(
            q,
            None,
            None,
            kc[kind],
            vc[kind],
            jnp.int32(kc[kind].shape[0] - 1),
            grp,
            last,
            nch if kind == "S" else 2 * nch,
            M.LOG2E,
            lanes[kind],
            None,
            M.INTERPRET,
            gq=4 // hk,
            plan_=plans[kind],
        )
        return _lin(o, cut(D[f"{i}.self_attn.o_proj"], 1))

    def mlp(i, x):
        return _lin(
            jax.nn.gelu(_lin(x, cut(D[f"{i}.mlp.gate_proj"], 0)), approximate=True)
            * _lin(x, cut(D[f"{i}.mlp.up_proj"], 0)),
            cut(D[f"{i}.mlp.down_proj"], 1),
        )

    out = []
    for _ in range(k):
        x = _lin(jnp.concatenate([P["embed"][tok].astype(F), hid.astype(F)], -1), D["pre"])
        for i in range(len(KINDS)):
            x = x + _norm(
                jax.lax.psum(attention(i, _norm(x, D[f"{i}.input_layernorm"])), "tp"),
                D[f"{i}.post_attention_layernorm"],
            )
            x = x + _norm(
                jax.lax.psum(mlp(i, _norm(x, D[f"{i}.pre_feedforward_layernorm"])), "tp"),
                D[f"{i}.post_feedforward_layernorm"],
            )
            x = x * D[f"{i}.scalar"].astype(F)
        x = _norm(x, D["norm"])
        hid = _lin(x, D["post"])
        w = cut(D["embed"], 0)
        lg = _lin(x, w)
        best, at = (
            jax.lax.all_gather(jnp.max(lg, 1), "tp"),
            jax.lax.all_gather(jnp.argmax(lg, 1).astype(I32), "tp"),
        )  # [tp, B]
        j = jnp.argmax(best, 0)
        tok = at[j, jnp.arange(B)] + j.astype(I32) * w.shape[0]
        out.append(tok)
    return jnp.stack(out, 1).astype(I32)
