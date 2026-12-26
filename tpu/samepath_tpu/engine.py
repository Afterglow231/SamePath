"""Batched generation with SamePath XV on 1, 2 or 4 TPU chips.

Prompts are prefilled in units of 16 tokens, several units per step. Then a loop on the device decodes until a
request is done, and the host refills its slot. Logits never leave the device: a step returns the token, its
log-probability and, when sampling, the runner-up and the margin of the scores. The host decides small margins again
in fp64, which is the definition.

Speculative decoding: with k > 0 a draft model proposes k tokens and one step verifies them. The verified token of
every position is the token of plain decoding, so k never changes the output.
"""

import functools
import hashlib
import importlib.metadata
import os
import pickle
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as PS

from samepath_tpu import eagle3, ops, qwen3

from samepath_tpu.validation import program_shape, validate_options, validate_prompts

PQ = 16  # tokens per prefill unit (divides 128)
MARGIN = 5e-5  # sampled tokens with a smaller fp32 score margin are checked in fp64


def seed_of(pid):
    """the sampling seed of a request: derived from its id, or given as (id, seed)"""
    if isinstance(pid, tuple):
        return pid[1]
    return zlib.crc32(pid.encode()) & 0x7FFFFFFF


def _score64(seed, pos, tok, lp):
    """the score of a token by definition, in fp64: lp - log(-log(u)) with u = murmur(seed, pos, tok) / (2^32 - 1)"""
    m32 = 0xFFFFFFFF
    rotl = lambda x, r: ((x << r) | (x >> (32 - r))) & m32
    h = 0
    for k in (seed & m32, seed >> 32, pos & m32, tok):
        k = rotl(k * 0xCC9E2D51 & m32, 15) * 0x1B873593 & m32
        h = (rotl(h ^ k, 13) * 5 + 0xE6546B64) & m32
    h ^= 16
    h = (h ^ (h >> 16)) * 0x85EBCA6B & m32
    h = (h ^ (h >> 13)) * 0xC2B2AE35 & m32
    h ^= h >> 16
    with np.errstate(divide="ignore"):
        x = np.clip(np.log(np.float64(h) / 4294967295.0), np.finfo(np.float64).min, -(2.0**-32))
    return -np.log(-x) + np.float64(lp)


class Engine:
    """a fixed number of slots with refill, and one device loop for plain decoding (k = 0) and for a chain of k
    draft tokens. The token of a position is the argmax, or the Gumbel-max keyed by the seed of the request and the
    position."""

    def __init__(self, cfg, P, cos_sin, D=None, mesh=None, model=qwen3, mtp=None, **kw):
        """cfg, P   config and weights from model.load(.., mesh)
        cos_sin  rotary table(s) from model.tables()
        D        weights of a draft: EAGLE-3 (eagle3.load), or with mtp = gemma4_mtp the Gemma 4 assistant
                 (gemma4_mtp.load)
        mesh     1-d mesh with the axis 'tp' (2 or 4 chips); None: one chip
        model    module qwen3 or gemma4
        kw       cuts the kernels into pieces (gemm.gemm); never changes a bit

        Every chip runs the same program on its share of the packed weights and of the heads. Hidden states, logits,
        tokens and the draft are replicated.
        """
        self.m, self.mtp = model, mtp
        self.mesh, self.tp = mesh, mesh.size if mesh else 1
        rep = (lambda t: jax.device_put(t, jax.sharding.NamedSharding(mesh, PS()))) if mesh else lambda t: t
        P = {k: v if k in self.m.PACKED else rep(v) for k, v in P.items()}
        self.cfg, self.P, self.D, self.cs = (
            cfg,
            P,
            rep(D),
            rep(jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), cos_sin)),
        )
        self.V, self.eps, self.nl, self.H = (
            cfg["vocab_size"],
            cfg["rms_norm_eps"],
            P["n"]["in"].shape[0],
            cfg["hidden_size"],
        )
        self.kw = dict(dict(Nt=1024, KB=16), **kw)
        self.compile_s = 0.0
        self._c = {}

    # ---------------------------------------------------------------- jitted pieces
    def _tile(self, g, Q):
        """how the kernels cut the work of g groups of Q tokens"""
        R = 4 * Q
        bb = next(b for b in (4, 2, 1) if b * R <= 16 and g % b == 0 or b == 1)
        gb = next(x for x in (16, 12, 8, 4) if R % x == 0)
        T = g * Q
        return dict(
            self.kw,
            KB=self.kw["KB"] if T < 128 else min(8, self.kw["KB"]),
            cc=None if T <= 16 else self.kw.get("cc", 256),
            GB=min(gb, R),
            BB=bb,
        )

    def _prefill(self, k, P, D, st, cs, toks, nxt, slot, pos, last, nch, grp, tab):
        """one prefill step. last [g]: the row within the unit that holds the last prompt token of the request, or
        -1. Its hidden row (and its state for the draft) goes to the buffers of the slot. nxt: the prompt tokens
        shifted by one (inputs of the draft)"""
        g, Q = toks.shape
        B = st["hb"].shape[0]
        (h, kc, vc, ax, lo), st["bad"] = self._sure(
            lambda kc, vc, form: self.m.forward(
                P,
                kc,
                vc,
                cs,
                toks,
                slot,
                pos,
                self.eps,
                aux=k > 0 and not self.mtp,
                nch=nch,
                aligned=True,
                lane_sets=self.m.rep(B, self.tp),
                tp=self.tp,
                grp=grp,
                tab=tab,
                form=form,
                **self._tile(g, Q),
            ),
            st,
            g * Q,
        )
        ix = jnp.where(last >= 0, slot, B)
        row = lambda x: x[: g * Q].reshape(g, Q, -1)[jnp.arange(g), jnp.maximum(last, 0)]
        st = dict(st, kc=kc, vc=vc, hb=st["hb"].at[ix].set(row(h), mode="drop"), lo=jnp.minimum(st["lo"], lo))
        if k and not self.mtp:
            f = eagle3.fuse(D, ax, self.tp)
            st["ha"] = st["ha"].at[ix].set(row(f), mode="drop")
            dp = jnp.where(pos < 0, st["dk"].shape[1] - Q, pos)  # idle units write to a place that is never visible
            _, _, st["dk"], st["dv"] = eagle3.forward(
                D, P["embed"], st["dk"], st["dv"], cs, nxt, f.reshape(g, Q, -1), slot, dp, self.tp
            )
        return st

    @staticmethod
    def _sure(f, st, rows):
        """run a step f(kc, vc, form) -> (..., bad): from 64 rows on with the short form of the matrix product, and
        again with the exact form if a kernel overflowed. The repeated cache writes land on the same places.
        XV_REDO=1 repeats every step (test)"""
        if rows < 64:
            return f(st["kc"], st["vc"], "exact")[:-1], st["bad"]
        *r, bad = f(st["kc"], st["vc"], "short")
        n = st["bad"] + bad.astype(jnp.int32)
        return jax.lax.cond(
            jnp.any(bad) | bool(int(os.environ.get("XV_REDO", "0"))),
            lambda r: tuple(f(r[1], r[2], "exact")[:-1]),
            lambda r: r,
            tuple(r),
        ), n

    def _pick(self, P, h, seed, pos, T, top_p):
        """hidden rows -> token, log-probability, runner-up, its log-probability, margin"""
        n = h.shape[0]
        m = max(8, -(-n // 8) * 8)
        lg = self.m.logits(
            P,
            h if m == n else jnp.concatenate([h, jnp.zeros((m - n, h.shape[1]), h.dtype)]),
            self.V,
            **dict(self.kw, cc=None if m <= 16 else self.kw.get("cc", 256)),
            tp=self.tp,
            shard=self.tp > 1,
        )[0][:n]
        sh = dict(V=self.V, axis="tp") if self.tp > 1 else {}
        if T == 0:
            t, l = ops.greedy(lg, **sh)
            return t, l, t, l, jnp.full(n, jnp.inf, jnp.float32)
        return ops.sample(lg, self.m.temp_div(T), top_p, seed, pos.astype(jnp.uint32), **sh)

    def _drafts(self, k, P, D, dk, dv, cs, ids, hid, pos, n):
        """add the verified rows (ids: the token after each row, hid: its target state) to the cache of the draft,
        then draft a greedy chain of k tokens from row n of each request"""
        B = ids.shape[0]
        a = jnp.arange(B)
        h, r, dk, dv = eagle3.forward(D, P["embed"], dk, dv, cs, ids, hid, None, pos, self.tp)
        h, r = h[a, n], r[a, n]
        out = [eagle3.top1(D, h, self.tp)]
        for i in range(1, k):
            h, r, dk, dv = eagle3.forward(
                D, P["embed"], dk, dv, cs, out[-1][:, None], r[:, None], None, pos + n + i, self.tp
            )
            h, r = h[:, 0], r[:, 0]
            out.append(eagle3.top1(D, h, self.tp))
        return jnp.stack(out, 1).astype(jnp.int32), dk, dv

    def _start(self, k, T, top_p, P, D, st, cs, new, plen, seed):
        """the first token of the slots in `new` from their last prompt row (position plen - 1), and their first
        drafts"""
        B = plen.shape[0]
        r = self._pick(P, st["hb"], seed, plen - 1, T, top_p)
        st = dict(st, seed=seed)
        st["o"] = [o.at[:, 0].set(jnp.where(new, x, o[:, 0])) for o, x in zip(st["o"], r)]
        st["tok"] = jnp.where(new, r[0], st["tok"])
        st["cur"] = jnp.where(new, plen, st["cur"])
        st["cnt"] = jnp.where(new, 1, st["cnt"])
        if k and self.mtp:
            d = self.mtp.drafts(self.m, k, P, D, st["kc"], st["vc"], cs, st["tok"], st["hb"], st["cur"], self.tp)
            st["d"] = jnp.where(new[:, None], d, st["d"])
        elif k:
            # the other slots run through the same code: they keep their drafts and write to a position that is
            # never visible
            pos = jnp.where(new, plen - 1, st["dk"].shape[1] - 1)
            d, dk, dv = self._drafts(
                k, P, D, st["dk"], st["dv"], cs, st["tok"][:, None], st["ha"][:, None], pos, jnp.zeros(B, jnp.int32)
            )
            st["d"] = jnp.where(new[:, None], d, st["d"])
            st["dk"], st["dv"] = dk, dv
        return st

    def _loop(self, k, T, top_p, maxnew, P, D, st, cs, occ, refill):
        """decoding rounds until every occupied slot has maxnew tokens or, with refill, until one of them has"""
        B, Q = occ.shape[0], k + 1
        slot, a = jnp.arange(B, dtype=jnp.int32), jnp.arange(B)
        jj = jnp.arange(Q)

        def cond(st):
            act = occ & (st["cnt"] < maxnew)
            return jnp.any(act) & ~(refill & jnp.any(occ & ~act))

        def body(st):
            act = occ & (st["cnt"] < maxnew)
            cur, cnt = st["cur"], st["cnt"]
            toks = jnp.concatenate([st["tok"][:, None], st["d"]], 1) if k else st["tok"][:, None]
            (h, kc, vc, ax, lo), bad = self._sure(
                lambda kc, vc, form: self.m.forward(
                    P,
                    kc,
                    vc,
                    cs,
                    toks,
                    slot,
                    cur,
                    self.eps,
                    aux=k > 0 and not self.mtp,
                    lane_sets=self.m.rep(B, self.tp),
                    tp=self.tp,
                    form=form,
                    **self._tile(B, Q),
                ),
                st,
                B * Q,
            )
            r = [
                x.reshape(B, Q)
                for x in self._pick(
                    P, h[: B * Q], jnp.repeat(st["seed"], Q), (cur[:, None] + jj).reshape(-1), T, top_p
                )
            ]
            y = r[0]
            n = jnp.sum(jnp.cumprod((st["d"] == y[:, :k]).astype(jnp.int32), 1), 1) if k else jnp.zeros(B, jnp.int32)
            W = st["o"][0].shape[1]
            ix = jnp.where(act[:, None], cnt[:, None] + jj, W)
            st = dict(
                st,
                kc=kc,
                vc=vc,
                bad=bad,
                lo=jnp.minimum(st["lo"], lo),
                rounds=st["rounds"] + 1,
                acc=st["acc"] + jnp.sum(jnp.where(act, n + 1, 0)),
                vis=st["vis"] + jnp.sum(act),
            )
            st["o"] = [o.at[a[:, None], ix].set(x, mode="drop") for o, x in zip(st["o"], r)]
            if k:
                if self.mtp:
                    d = self.mtp.drafts(
                        self.m, k, P, D, kc, vc, cs, y[a, n], h[: B * Q].reshape(B, Q, -1)[a, n], cur + n + 1, self.tp
                    )
                else:
                    d, st["dk"], st["dv"] = self._drafts(
                        k, P, D, st["dk"], st["dv"], cs, y, eagle3.fuse(D, ax, self.tp).reshape(B, Q, -1), cur, n
                    )
                st["d"] = jnp.where(act[:, None], d, st["d"])
            st["tok"] = jnp.where(act, y[a, n], st["tok"])
            adv = jnp.where(act, n + 1, 0)
            st["cur"], st["cnt"] = cur + adv, cnt + adv
            return st

        return jax.lax.while_loop(cond, body, st)

    def _spmd(self, f, args):
        """f(P, D, st, cs, ...) -> st as one program per chip. Packed weights and caches have a leading chip axis;
        the rest is replicated"""

        def g(P, D, st, *a):
            P = {k: jax.tree.map(lambda x: x[0], v) if k in self.m.PACKED else v for k, v in P.items()}
            pick = lambda t: jax.tree.map(lambda x: x[0], t)
            st = f(P, D, dict(st, kc=pick(st["kc"]), vc=pick(st["vc"])), *a)
            lead = lambda t: jax.tree.map(lambda x: x[None], t)
            return dict(st, kc=lead(st["kc"]), vc=lead(st["vc"]))

        P, _, st, *_ = args
        sp = {k: PS("tp") if k in self.m.PACKED else PS() for k in P}
        ss = {k: PS("tp") if k in ("kc", "vc") else PS() for k in st}
        return jax.shard_map(
            g, mesh=self.mesh, in_specs=(sp, PS(), ss) + (PS(),) * (len(args) - 3), out_specs=ss, check_vma=False
        )

    def tag(self):
        """name of a compiled program, together with its key: model, chips, kw"""
        return (
            f"{self.m.__name__.split('.')[-1]}_tp{self.tp}_{'_'.join(f'{a}{b}' for a, b in sorted(self.kw.items()))}"
        )

    def _get(self, key, f, *args):
        """the compiled program of f for this key: from memory, from an offline file (aot_load), or compiled now"""
        if key not in self._c:
            t = time.time()
            self._c[key] = (
                aot_load(self.tag(), key, self.mesh)
                or jax.jit(self._spmd(f, args) if self.mesh else f, donate_argnums=2).lower(*args).compile()
            )
            self.compile_s += time.time() - t
        return self._c[key]

    # ---------------------------------------------------------------- generation
    def generate(self, prompts, maxnew, T=0.0, top_p=1.0, slots=None, k=0):
        """prompts [(id, token ids)] -> ({id: {"output_ids", "logprob"}}, statistics).

        maxnew  number of new tokens for every request; an end-of-sequence token does not stop a request
        T       temperature; 0: greedy
        slots   requests that run at the same time (default: all)
        k       draft tokens per round; 0: no draft"""
        validate_prompts(prompts, getattr(self, "V", None))
        validate_options(maxnew, T, top_p, slots, k)
        if k and self.D is None:
            raise ValueError("draft weights are required when k > 0")
        B = min(slots or len(prompts), len(prompts))
        if T and ("tchk", T) not in self._c:
            if not ops.temp_check(T, self.m.temp_div(T)):
                raise ValueError("temperature division failed the device parity check")
            self._c[("tchk", T)] = True
        PL = [len(i) for _, i in prompts]
        if max(PL) + maxnew > self.m.MAX_TOKENS:
            raise ValueError(
                f"prompt + new tokens = {max(PL) + maxnew}: this model supports at most {self.m.MAX_TOKENS}"
            )
        L = -(-(max(PL) + maxnew + 2 * k + PQ) // 128) * 128
        g = 16
        W = maxnew + k + 1
        kc, vc = (jax.eval_shape if self.mesh else lambda f: f())(lambda: self.m.caches(self.nl, B, L, self.tp))
        if self.mesh:
            sh = jax.sharding.NamedSharding(self.mesh, PS("tp"))
            kc, vc = (
                jax.tree.map(
                    lambda x: jax.jit(lambda: jnp.zeros((self.tp,) + x.shape, x.dtype), out_shardings=sh)(), t
                )
                for t in (kc, vc)
            )
        z, f = (lambda *s: jnp.zeros(s, jnp.int32)), (lambda *s: jnp.zeros(s, jnp.float32))
        st = dict(
            kc=kc,
            vc=vc,
            hb=f(B, self.H),
            lo=jnp.float32(1),
            tok=z(B),
            cur=z(B),
            cnt=z(B),
            seed=jnp.zeros(B, jnp.uint32),
            o=[z(B, W), f(B, W), z(B, W), f(B, W), f(B, W)],
            bad=z(self.nl, 3),
            rounds=jnp.int32(0),
            acc=jnp.int32(0),
            vis=jnp.int32(0),
        )
        if k:
            st["d"] = z(B, k)
        if k and not self.mtp:
            st.update(
                ha=f(B, self.H),
                dk=jnp.zeros((B, L, 8, 128), jnp.bfloat16),
                dv=jnp.zeros((B, L, 8, 128), jnp.bfloat16),
            )
        P, D, cs = self.P, self.D if k else None, self.cs
        key = program_shape(B, L, k, maxnew)
        queue = list(range(len(prompts)))
        own = [-1] * B
        plen, seed = np.zeros(B, np.int32), np.zeros(B, np.uint32)
        res, tpre, nst, redo = {}, 0.0, 0, 0
        c0, t0 = self.compile_s, time.time()
        while True:
            new = np.zeros(B, bool)
            c1, t1 = self.compile_s, time.time()
            free = [b for b in range(B) if own[b] < 0][: len(queue)]
            # neighbours of similar length share steps
            for b, r in zip(free, sorted(queue[: len(free)], key=lambda r: PL[r])):
                queue.remove(r)
                own[b], new[b], plen[b], seed[b] = r, True, PL[r], seed_of(prompts[r][0])
            if new.any():
                for toks, slot, pos, last, nch, grp, tab in schedule(
                    [PL[own[b]] if new[b] else 0 for b in range(B)], g, L, self.tp, self.m
                ):
                    u = len(toks)
                    tk = np.zeros((2, u, PQ), np.int32)
                    for j, (s, p) in enumerate(toks):
                        if 0 <= p < plen[s]:
                            for i in (0, 1):
                                ids = prompts[own[s]][1][p + i : p + i + PQ]
                                tk[i, j, : len(ids)] = ids
                    a = (
                        P,
                        D,
                        st,
                        cs,
                        *(jnp.asarray(x) for x in (tk[0], tk[1], slot, pos, last)),
                        jnp.int32(nch),
                        *(x if x is None else jnp.asarray(x) for x in (grp, tab)),
                    )
                    st = self._get(
                        ("prefill", u, None if tab is None else len(tab)) + key,
                        functools.partial(self._prefill, k),
                        *a,
                    )(*a)
                    nst += 1
                a = (P, D, st, cs, jnp.asarray(new), jnp.asarray(plen), jnp.asarray(seed))
                st = self._get(("start", T, top_p) + key, functools.partial(self._start, k, T, top_p), *a)(*a)
                jax.block_until_ready(st["cnt"])
                tpre += time.time() - t1 - (self.compile_s - c1)
            occ = np.array([o >= 0 for o in own])
            if not occ.any():
                break
            a = (P, D, st, cs, jnp.asarray(occ), jnp.asarray(bool(queue)))
            st = self._get(("loop", T, top_p, maxnew) + key, functools.partial(self._loop, k, T, top_p, maxnew), *a)(
                *a
            )
            cnt = np.asarray(st["cnt"])
            o = [np.asarray(x) for x in st["o"]]
            for b in range(B):
                if own[b] >= 0 and cnt[b] >= maxnew:
                    redo += self._recheck(seed[b], plen[b], [x[b, :maxnew] for x in o], T)
                    res[prompts[own[b]][0]] = {
                        "output_ids": o[0][b, :maxnew].tolist(),
                        "logprob": o[1][b, :maxnew].tolist(),
                    }
                    own[b] = -1
        wall = time.time() - t0 - (self.compile_s - c0)
        lo = float(st["lo"])
        self.bad = np.asarray(st["bad"])  # overflows of the short form by layer and kernel (qkv, gu, down)
        if not lo > 2.0**-60:
            raise ArithmeticError(f"operand outside the supported FMA range: {lo}")
        return res, {
            "wall_s": wall,
            "prefill_s": tpre,
            "decode_s": wall - tpre,
            "compile_s": self.compile_s - c0,
            "prefill_steps": nst,
            "rounds": int(st["rounds"]),
            "tokens_per_verify": round(int(st["acc"]) / max(1, int(st["vis"])), 3),
            "tokens": len(prompts) * maxnew,
            "rechecked": redo,
            "overflows": self.bad.sum(0).tolist(),
        }

    @staticmethod
    def _recheck(seed, plen, o, T):
        """Validate low-margin draws with the FP64 scoring rule before returning results."""
        if not np.isfinite(o[1]).all() or (T and (np.isnan(o[4]).any() or (o[4] < 0).any())):
            raise ArithmeticError("invalid log-probability or sampling margin")
        n = 0
        for i in np.flatnonzero(o[4] < MARGIN) if T else ():
            s, p = int(seed), int(plen) - 1 + int(i)
            winner, other = int(o[0][i]), int(o[2][i])
            a, b = _score64(s, p, winner, o[1][i]), _score64(s, p, other, o[3][i])
            if not a >= b or (a == b and winner > other):
                raise ArithmeticError(f"FP64 sampling check failed at position {p}")
            n += 1
        return n


def _aot_name(tag, key):
    """file name of a program compiled by compile_offline.py; any change of the sources gives a new name"""
    here = os.path.dirname(os.path.abspath(__file__))
    src = hashlib.sha256(
        b"".join(open(os.path.join(here, n), "rb").read() for n in sorted(os.listdir(here)) if n.endswith(".py"))
    ).hexdigest()[:10]
    versions = [jax.__version__, importlib.metadata.version("jaxlib")]
    try:
        versions.append(importlib.metadata.version("libtpu"))
    except importlib.metadata.PackageNotFoundError:
        versions.append("cpu")
    tag = tag + "_" + "_".join(versions)
    return f"{tag}_{'_'.join(str(k) for k in key)}_{src}.pkl"


def aot_save(d, tag, key, compiled):
    """store a compiled program in the directory d"""
    from jax.experimental import serialize_executable as se

    os.makedirs(d, exist_ok=True)
    pickle.dump(se.serialize(compiled), open(os.path.join(d, _aot_name(tag, key)), "wb"))


def aot_load(tag, key, mesh):
    """the program compiled offline for these sources (directory XV_AOT), or None: then it is compiled here. The
    files are Python pickles: load only files that you made yourself"""
    f = os.path.join(os.environ.get("XV_AOT", ""), _aot_name(tag, key)) if os.environ.get("XV_AOT") and mesh else ""
    if not f or not os.path.exists(f):
        return None
    try:
        from jax.experimental import serialize_executable as se

        t, c = (
            time.time(),
            se.deserialize_and_load(*pickle.load(open(f, "rb")), execution_devices=list(mesh.devices.flat)),
        )
        print(f"  loaded {os.path.basename(f)} in {time.time() - t:.1f}s", flush=True)
        return c
    except Exception as e:
        print(f"  offline program not usable, compiling here: {type(e).__name__} {str(e)[:200]}", flush=True)
        return None


def schedule(P, g, L, tp=1, M=qwen3):
    """cut the prompts (lengths P, one per slot) into prefill steps of g units, or of g / 2 if that is enough. A
    unit is 16 consecutive prompt tokens of one slot. -> [(units, slot, pos, last, nch, grp, tab)], the arguments of
    Engine._prefill.

    One cache row per slot: the units are in (slot, position) order. So a unit finds the earlier keys of its request
    in the cache, and units of one block of 128 keys are neighbours. Wide caches: while at least half of a slot
    group has work, a step takes one unit of each of its slots (tab None). The rest is packed, lowest positions
    first, with up to 8 units per slot and step. Idle units write to positions that are never visible, or nowhere.
    """
    B, J = len(P), 8
    left = [(b, p) for b in range(B) for p in range(0, P[b], PQ)]
    steps = []

    size = lambda t: g // 2 if len(t) <= g // 2 else g

    def add(toks, grp=None, tab=None):
        nch = max(p for _, p in toks) + PQ - 1
        slot = np.array([b for b, _ in toks], np.int32)
        pos = np.array([p for _, p in toks], np.int32)
        last = np.array(
            [P[b] - 1 - p if 0 <= p < L - PQ and p <= P[b] - 1 < p + PQ else -1 for b, p in toks], np.int32
        )
        steps.append((toks, slot, pos, last, nch // (64 if M.rep(B, tp) else 128) + 1, grp, tab))

    if not M.rep(B, tp):
        for i in range(0, len(left), g):
            t = left[i : i + g]
            nch = max(p for _, p in t)
            add(t + [(t[-1][0], L - PQ)] * (size(t) - len(t)))
            steps[-1] = steps[-1][:4] + (nch // 128 + 1,) + steps[-1][5:]
        return steps
    if tp == 1 and M.rep(B) == 1:
        for a in range(0, B, 16):
            for p in range(0, max(P[a : a + 16]), PQ):
                if sum(p < n for n in P[a : a + 16]) >= 8:  # at least half of the rows are real
                    add([(b, p if p < P[b] else -1000) for b in range(a, a + 16)], np.array([a // 16], np.int32))
                    left = [u for u in left if not (a <= u[0] < a + 16 and u[1] == p)]
    left.sort(key=lambda u: (u[1], u[0]))  # low positions first: units of many slots share one row block

    def pick(m, j):
        """the first m units of left with at most j per slot"""
        cnt, t = [0] * B, []
        for u in left:
            if len(t) < m and cnt[u[0]] < j:
                t.append(u)
                cnt[u[0]] += 1
        return t

    while left:  # two shapes only: g units with 2 per slot, or g / 2 units with up to J per slot
        t, j = pick(g, 2), 2
        if len(t) <= g // 2:
            t, j = pick(g // 2, J), J
        left = [u for u in left if u not in t]
        tab = np.full((j, B), size(t), np.int32)
        n = [0] * B
        for i, (b, _) in enumerate(t):
            tab[n[b], b] = i
            n[b] += 1
        add(t + [(0, -1000)] * (size(t) - len(t)), np.arange(M.groups(B, tp), dtype=np.int32), tab)
    return steps
