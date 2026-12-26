"""A chain of row-wise functions (norms, rotations, activations, residual sums) as one Pallas kernel. The functions
are those of ops.py and gemma4_ops.py, unchanged. Only the number of separately launched operations falls."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F, I32 = jnp.float32, jnp.int32
ON = True  # False: run the functions as ordinary XLA operations (host simulation in the tests)


def rows8(t):
    """per-layer vectors [L, K] -> [L, 8, K], the form the kernels read (whole 8-row registers, no broadcast)"""
    return jnp.broadcast_to(t[:, None], (t.shape[0], 8, t.shape[1])).astype(F)


def glue(f, xs, outs, vs=(), interpret=False, rows=8, cols=None):
    """run f(*xs, *vs) row by row and return its outputs.

    xs    arrays [M, K_i], fp32 or bf16, seen by f as fp32
    outs  (width K_o, dtype) of every output [M, K_o] of f
    vs    (table [L, 8, K] from rows8, layer index) of per-layer vectors, seen by f as [8, K] ([1, K] outside the
          kernel)
    rows  rows per grid step; if M is not a multiple of it, f runs as ordinary XLA operations
    cols  (n, [(first, width) or None per x]): n grid steps per block of rows. Step c sees the columns first + c
          width .. of x (first is a multiple of width; None: all of x) and gives the columns c K_o .. of the
          outputs, which are then n K_o wide. This keeps the program of one step short.
    """
    M = xs[0].shape[0]
    nc, part = cols or (1, [None] * len(xs))
    if nc > 1 and (not ON or M % rows):
        a = [
            glue(
                f,
                [x if q is None else x[:, q[0] + c * q[1] : q[0] + (c + 1) * q[1]] for x, q in zip(xs, part)],
                outs,
                vs,
                interpret,
                rows,
            )
            for c in range(nc)
        ]
        return tuple(jnp.concatenate(t, 1) for t in zip(*a))
    if not ON or M % rows:
        xs = [x if q is None else x[:, q[0] : q[0] + q[1]] for x, q in zip(xs, part)]
        r = f(*(x.astype(F) for x in xs), *(jax.lax.dynamic_index_in_dim(t, i, 0, False)[:1] for t, i in vs))
        return tuple(a.astype(d) for a, (_, d) in zip(r if isinstance(r, tuple) else (r,), outs))
    n = len(vs)
    ix = jnp.stack([jnp.asarray(i, I32) for _, i in vs]) if n else None

    def body(*a):
        a = a[1:] if n else a
        x, v, o = a[: len(xs)], a[len(xs) : len(xs) + n], a[len(xs) + n :]
        r = f(*(t[...].astype(F) for t in x), *(t[0] for t in v))
        for p, q in zip(o, r if isinstance(r, tuple) else (r,)):
            p[...] = q.astype(p.dtype)

    row = lambda k: pl.BlockSpec((rows, k), lambda m, *_: (m, 0))
    piece = lambda k, o: pl.BlockSpec((rows, k), lambda m, c, *_: (m, o + c))
    vec = lambda j, k: pl.BlockSpec((1, 8, k), lambda m, *ix: (ix[-1][j], 0, 0))
    ins, os = (
        [row(x.shape[1]) if q is None else piece(q[1], q[0] // q[1]) for x, q in zip(xs, part)]
        + [vec(j, t.shape[2]) for j, (t, _) in enumerate(vs)],
        [row(k) if nc == 1 else piece(k, 0) for k, _ in outs],
    )
    spec = dict(grid=(M // rows,) if cols is None else (M // rows, nc), in_specs=ins, out_specs=os)
    if n:
        spec = dict(grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, **spec))
    return tuple(
        pl.pallas_call(
            body,
            **spec,
            out_shape=[jax.ShapeDtypeStruct((M, nc * k), d) for k, d in outs],
            interpret=interpret,
        )(*([ix] if n else []), *xs, *(t for t, _ in vs))
    )
