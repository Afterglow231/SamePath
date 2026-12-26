"""The EAGLE-3 draft model of Qwen3-8B (one Llama layer, a head of 32,000 tokens) in plain bf16 JAX.

Its arithmetic is not bit-exact and does not have to be: a draft only decides how many verified tokens one step
yields, never which tokens. tp > 1: runs on every chip of the mesh axis 'tp'; each chip reads its share of the
replicated weights.

  python -m samepath_tpu.eagle3 SRC_DIR DST.npz    converts the published PyTorch checkpoint (needs torch)
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

F = jnp.float32
B16 = jnp.bfloat16


def convert(src, dst):
    """SRC/pytorch_model.bin -> npz with the bits of the bf16 weights"""
    import torch

    d = torch.load(os.path.join(src, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    if any(t.is_floating_point() and t.dtype != torch.bfloat16 for t in d.values()):
        raise ValueError("EAGLE-3 requires BF16 weights")
    out = {"d2t": (d["d2t"] + torch.arange(d["d2t"].shape[0])).int().numpy()}
    out.update(
        {
            k.replace("midlayer.", "").replace(".weight", ""): v.view(torch.uint16).numpy()
            for k, v in d.items()
            if v.dtype == torch.bfloat16
        }
    )
    np.savez(dst, **out)


def load(path):
    """npz of convert() -> weights on the device"""
    z = np.load(path, allow_pickle=False)
    if any(z[k].dtype != (np.int32 if k == "d2t" else np.uint16) for k in z.files):
        raise ValueError("expected the BF16 archive produced by eagle3.convert")
    D = {
        k: (jnp.asarray(z[k]) if k == "d2t" else jax.lax.bitcast_convert_type(jnp.asarray(z[k]), B16))
        for k in z.files
    }
    D["qkv"] = jnp.concatenate([D.pop(f"self_attn.{t}_proj") for t in "qkv"])
    return D


def _norm(x, w, eps=1e-6):
    x = x.astype(F)
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * w.astype(F)


def _lin(x, w):
    return jnp.einsum("...k,nk->...n", x.astype(B16), w)


def _cut(w, tp, axis=0):
    """the share of this chip of a replicated weight"""
    n = w.shape[axis] // tp
    assert n * tp == w.shape[axis]
    return w if tp == 1 else jax.lax.dynamic_slice_in_dim(w, jax.lax.axis_index("tp") * n, n, axis)


def _all(x, w, tp):
    """x w^T; every chip computes a part of the outputs"""
    y = _lin(x, _cut(w, tp))
    return y if tp == 1 else jax.lax.all_gather(y, "tp", axis=y.ndim - 1, tiled=True)


def fuse(D, aux, tp=1):
    """[3, T, H] captured target states -> [T, H]"""
    return _all(jnp.concatenate([aux[0], aux[1], aux[2]], -1), D["fc"], tp).astype(F)


def forward(D, embed, dk, dv, cs, ids, hid, slot, pos, tp=1):
    """ids [g, Q] (the token after each row) and hid [g, Q, H] (states of the target) at positions pos + 0 .. Q - 1
    -> normed states, states for the next draft step, caches [slots, L, 8, 128]. slot None: group g is cache row g"""
    g, Q = ids.shape
    p = pos[:, None] + jnp.arange(Q)
    x = jnp.concatenate([_norm(embed[ids], D["input_layernorm"]), _norm(hid, D["hidden_norm"])], -1)
    y = _all(x, D["qkv"], tp)
    c = cs[p][:, :, None]
    c, s = c[..., :64], c[..., 64:]

    def rot(t):
        t = t.astype(F)
        a, b = t[..., :64], t[..., 64:]
        return jnp.concatenate([a * c - b * s, b * c + a * s], -1).astype(B16)

    q = rot(y[..., :4096].reshape(g, Q, 32, 128)).reshape(g, Q, 8, 4, 128)
    k, v = rot(y[..., 4096:5120].reshape(g, Q, 8, 128)), y[..., 5120:].reshape(g, Q, 8, 128)
    sl = jnp.arange(g) if slot is None else slot
    dk = dk.at[sl[:, None], p].set(k)
    dv = dv.at[sl[:, None], p].set(v)
    kk, vv = (dk, dv) if slot is None else (dk[slot], dv[slot])
    sc = jnp.einsum("gqhad,glhd->ghaql", q, kk, preferred_element_type=F) * np.float32(128**-0.5)
    sc = jnp.where(jnp.arange(kk.shape[1]) <= p[:, None, None, :, None], sc, -jnp.inf)
    o = jnp.einsum("ghaql,glhd->gqhad", jax.nn.softmax(sc, -1).astype(B16), vv).reshape(g, Q, 4096)
    r = _all(o, D["self_attn.o_proj"], tp).astype(F) + hid
    h = _norm(r, D["post_attention_layernorm"])
    m = _lin(
        jax.nn.silu(_lin(h, _cut(D["mlp.gate_proj"], tp))) * _lin(h, _cut(D["mlp.up_proj"], tp)),
        _cut(D["mlp.down_proj"], tp, 1),
    ).astype(F)
    r = r + (m if tp == 1 else jax.lax.psum(m, "tp"))
    return _norm(r, D["norm"]), r, dk, dv


def top1(D, h, tp=1):
    """the most likely token of each row, as an id of the target's vocabulary"""
    y = _lin(h, _cut(D["lm_head"], tp))
    if tp == 1:
        return D["d2t"][jnp.argmax(y, -1)]
    best, at = (
        jax.lax.all_gather(jnp.max(y, -1), "tp"),
        jax.lax.all_gather(jnp.argmax(y, -1), "tp"),
    )  # the same on all chips
    j = jnp.argmax(best, 0)
    return D["d2t"][jnp.take_along_axis(at, j[None], 0)[0] + j * y.shape[-1]]


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
