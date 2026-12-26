"""Builds the operator and module samples of faults/ (op_*.npz, trace_*.npz). Seeds are fixed, so a second run gives the same files.

    python faults/make_ops.py

op_bad.npz is a case file for `samepath-check bits op`: the inputs of one operator, and the output that the faulty kernel gave. The
faulty output comes from the arithmetic in arith.py. Where the inside of the hardware is unknown it is a model (`note` in the file).
op_good.npz holds the same inputs with the output of correct arithmetic that is written independently of ref/.
The layer trace of fault 02 is a cut from two recordings, made on an sm_90 and an sm_100 GPU; no script makes it.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import arith as A                                                   # noqa: E402
from samepath_spec.check import bits                                # noqa: E402
from samepath_spec.ref import ops                                   # noqa: E402

F = np.float32


def rng(n):
    return np.random.default_rng(n)


def save(fault, op, inputs, note, good, bad, names=None, tier="xv"):
    """good and bad: arrays or tuples of arrays in the order of the plan's outputs"""
    if names is None:
        names = bits.reference(op, tier)[1]
    for name, out in (("op_good", good), ("op_bad", bad)):
        if out is None:
            continue
        out = out if isinstance(out, tuple) else (out,)
        case = {"op": op, "name": f"fault {fault}", "seed": int(fault[:2]), "undefined": False, "rows": None, "note": note, "inputs": inputs}
        bits.save_case(os.path.join(HERE, fault, name + ".npz"), case, dict(zip(names, out, strict=True)))
    a, b = (x if isinstance(x, tuple) else (x,) for x in (good, bad))
    print(f"{fault:32} {op:18} wrong elements: {sum(int((A.bits(x) != A.bits(y)).sum()) for x, y in zip(a, b))} of {sum(x.size for x in a)}")


def attention(fault, dot, note):
    """The rows with q = 0 weigh all keys equally, and there the values cancel: what is left is small, so the rounding of the sum
    reaches the bf16 result. With ordinary values about one element in 100,000 differs, as in the real recording of fault 02."""
    r, D, L = rng(int(fault[:2])), 64, 150
    k, v = A.random_bf16(r, (L, 1, D), 1), A.random_bf16(r, (L, 1, D), 10)
    v[L // 2:] = v[:L // 2][::-1] ^ 0x8000
    v[0] = A.random_bf16(r, (1, D), 0)
    q, pos = A.random_bf16(r, (6, 1, D), 1), np.array([63, 100, 149, 149, 149, 149], np.int32)
    q[3:] = 0
    scale = 1 / np.sqrt(D)
    exp2 = lambda x: ops.unary("exp2", np.atleast_1d(np.asarray(x, F)))
    div = lambda a, b: ops.div(a, np.full_like(a, b))
    row = lambda i, f: A.attention_row(q[i, 0], k[:pos[i] + 1, 0], v[:pos[i] + 1, 0], F(scale * np.log2(np.e)), f, exp2, div)
    out = [np.stack([row(i, f) for i in range(len(pos))])[:, None] for f in (A.chain, dot)]
    save(fault, "attention", {"q": q, "k": k, "v": v, "pos": pos, "scale": float(scale)}, note, *out)


def sum_order():
    p = A.random_bf16(rng(3), (4, 2, 512), 10)                     # a wide range: sums of close bf16 numbers are exact in fp32
    p[2, :, ::2] = p[0, :, ::2] ^ 0x8000                            # two cells cancel: the result is small and shows the order
    x = A.f32(p)
    ring = np.concatenate([A.sum_ring4(c, i) for i, c in enumerate(np.split(x, 4, axis=2))], 1)   # every chunk of a ring starts at another GPU
    save("03_sum_order_4gpu", "all_reduce_tree", {"parts": p}, "each quarter of the vector starts at another GPU, as in a ring all-reduce",
         A.bf16(A.sum_tree4(x)), A.bf16(ring))


def log_softmax(fault):
    x = (rng(int(fault[:2])).standard_normal((4, 4096)) * 4).astype(F)
    save(fault, "log_softmax", {"logits": x}, "faulty output: the usual fp32 formula with numpy's exp and log; torch gives still other last bits",
         ops.log_softmax(x), A.torch_like_log_softmax(x))


def temperature():
    x = A.f32(A.random_bf16(rng(6), (4, 4096), 3))
    save("06_xla_refactored_division", "temperature_div", {"logits": x, "temperature": 0.6}, "x * r1 + x * r2 against x * (r1 + r2)",
         A.divide_split(x, 0.6), A.divide_factored(x, 0.6))


def norm():
    """Family has no CPU reference, so the two files are compared with each other. The rounding of the sum rarely reaches the bf16
    result, so of many random rows the sample keeps four that differ and four that do not."""
    x = A.random_bf16(rng(15), (4096, 256), 2)
    v = A.f32(x)
    y = [A.bf16(v * (F(1) / np.sqrt(s * F(1 / 256) + F(1e-6)))[:, None]) for s in (A.sum_squares_chain(v), A.sum_squares_packed(v))]
    differ = (y[0] != y[1]).any(1)
    keep = np.concatenate([np.flatnonzero(differ)[:4], np.flatnonzero(~differ)[:4]])
    print("15: rows that differ", int(differ.sum()), "of", len(x))
    x, y = x[keep], [a[keep] for a in y]
    save("15_vendor_norm_unfused", "rmsnorm", {"x": x, "eps": 1e-6}, "a model of the two sums of squares seen in good_sm90.ptx and bad_sm100.ptx",
         *y, names=["y"], tier="family")


def near_zero_weights():
    r = rng(16)
    x, w = A.random_bf16(r, (4, 256)), A.random_bf16(r, (8, 256))
    w[2, 128:] = bits._spread(r, 128, -104, -90)                    # the range in which the scale of the products left fp32
    clean = w.copy()
    clean[2, 128:] = 0
    good = ops.linear(x, clean, flush_tiny=False)
    bad = good.copy()
    bad[:, 2] = 0x7FC0                                              # NaN: the next layer cut it to zeros, so the head was off
    save("16_near_zero_weights", "linear", {"x": x, "w": w}, "row 2 has a block of weights near 2^-100", good, bad)
    for name in ("ref", "bad"):                                     # the module trace of two GPUs with the same mistake
        np.savez_compressed(os.path.join(HERE, "16_near_zero_weights", f"trace_{name}.npz"), **{"layers.0.linear_attn.in_proj": bad})


def rope_table():
    """Gemma 4 full attention: heads of 512, a quarter of the pairs turns"""
    kw = {"n": 32, "dim": 512, "theta": 1e6}
    save("18_rope_table_partial", "rope_table", {**kw, "partial": 0.25}, "faulty table: all 256 pairs turn", rope(32, 512, 1e6, 64), rope(32, 512, 1e6, 256))


def rope(n, dim, theta, pairs):
    inv = np.array([theta ** (-2 * i / dim) if i < pairs else 0.0 for i in range(dim // 2)])
    a = np.arange(n)[:, None] * inv
    return np.concatenate([np.cos(a), np.sin(a)], 1).astype(F)


def stale_planes():
    """The output projection got the digits of the attention output from before the in-place gate"""
    r = rng(14)
    x, gate, w = A.random_bf16(r, (3, 512), 2), A.random_bf16(r, (3, 512), 1), A.random_bf16(r, (64, 512), 2)
    gated = ops.sigmoid_gate_mul(x, gate)
    for name, planes in (("ref", gated), ("bad", x)):
        np.savez_compressed(os.path.join(HERE, "14_stale_copy", f"trace_{name}.npz"), **{
            "layers.0.self_attn.core": x, "layers.0.self_attn.gate": gated, "layers.0.self_attn.o_proj": ops.linear(planes, w, cells=4)})


if __name__ == "__main__":
    for d in ("14_stale_copy", "18_rope_table_partial"):
        os.makedirs(os.path.join(HERE, d), exist_ok=True)
    attention("01_tf32_lowering", A.grouped, "MODEL of a TF32 tensor core: four products are added without rounding")
    attention("02_dot_add_fusion", A.chain_then_add, "the sum over 64 keys starts from 0 and is then added to the running sum")
    sum_order()
    log_softmax("04_spec_logprob_softmax")
    log_softmax("05_greedy_logprob_softmax")
    temperature()
    norm()
    near_zero_weights()
    rope_table()
    stale_planes()
