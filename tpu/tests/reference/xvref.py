"""numpy interface of xvref.cpp, the CPU reference of the SamePath XV operators. bf16 arrays are passed as uint16
bits. The library is compiled with g++ on the first import and needs a CPU with FMA."""

import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

U16, F32, I32 = np.uint16, np.float32, np.int32
_long, _float = ctypes.c_long, ctypes.c_float
UNARY = ("tanh", "erf", "gelu_tanh", "gelu_erf", "exp2", "rcp", "rsqrt", "log2", "div30")


def _build():
    """Cache the reference by source, compiler, flags and native CPU target."""
    src = Path(__file__).resolve().with_name("xvref.cpp")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "samepath_tpu"
    cache = Path(os.environ.get("SAMEPATH_TPU_CACHE") or cache).expanduser().resolve()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    cxx = os.environ.get("CXX", "g++")
    flags = "-O3 -march=native -ffp-contract=off -fno-math-errno -fopenmp -shared -fPIC".split()
    version = subprocess.check_output([cxx, "--version"])
    target = subprocess.check_output([cxx, "-march=native", "-dM", "-E", "-x", "c++", "-"], input=b"")
    key = hashlib.sha256(src.read_bytes())
    for part in [cxx.encode(), platform.machine().encode(), version, target, *map(str.encode, flags)]:
        key.update(b"\0" + part)
    lib = cache / f"libxvref-{key.hexdigest()[:20]}.so"
    if not lib.is_file():
        # Concurrent imports may build the same key. Publish only a finished library.
        with tempfile.TemporaryDirectory(dir=cache) as build:
            tmp = Path(build) / lib.name
            subprocess.run([cxx, *flags, "-o", tmp, src], check=True)
            os.replace(tmp, lib)
    return ctypes.CDLL(str(lib))


L = _build()


def _p(a, t):
    if a is None:
        return None
    assert a.dtype == t and a.flags.c_contiguous, (a.dtype, t)
    return a.ctypes.data_as(ctypes.c_void_p)


def gemm(x, w, cells=0, raw=False):
    """x [M, K], w [N, K] -> x w^T [M, N]; raw: the fp32 cells [M, cells, N]"""
    M, K = x.shape
    N = w.shape[0]
    o = np.empty((M, N), U16)
    c = np.empty((M, max(cells, 1), N), F32) if raw else None
    if M:
        L.gemm(
            _p(x, U16), _long(K), _long(M), _long(K), _p(w, U16), _long(K), _long(N), cells, _p(o, U16), _p(c, F32)
        )
    return c if raw else o


def rmsnorm(x, w, eps=1e-6, r=None):
    """RMSNorm of x, or of x + r; then also the new residual x + r"""
    o = np.empty_like(x)
    ro = np.empty_like(x) if r is not None else None
    n, d = x.shape
    L.rmsnorm(_p(x, U16), _p(r, U16), _p(w, U16), _long(n), _long(d), _float(eps), _p(o, U16), _p(ro, U16))
    return o if r is None else (o, ro)


def dual(x1, w1, x2, w2, w3, r, scalar, eps=1e-6):
    """(norm(norm(x1) w1 + norm(x2) w2) w3 + r) scalar"""
    o = np.empty_like(x1)
    a = [_p(t, U16) for t in (x1, w1, x2, w2, w3, r)]
    L.dual(*a, _float(scalar), _long(x1.shape[0]), _long(x1.shape[1]), _float(eps), _p(o, U16))
    return o


def rope(x, pos, cs):
    """rotary embedding of x [M, H, D] at the positions pos [M]; cs [P, D] fp32: cos | sin"""
    x = x.copy()
    M, H, D = x.shape
    L.rope(_p(x, U16), _long(M), _long(H), _long(D), _p(cs, F32), _p(pos.astype(I32), I32))
    return x


def gelu_mul(g, u, kind):
    """bf16(gelu(g) u); kind 0: tanh form, 1: erf form"""
    o = np.empty_like(g)
    L.gelu_mul(_p(g, U16), _p(u, U16), _long(g.size), kind, _p(o, U16))
    return o


def routing(g, scale, k=8):
    """router logits [M, E] -> weights fp32 [M, k], expert ids [M, k]"""
    w, ids = np.empty((g.shape[0], k), F32), np.empty((g.shape[0], k), I32)
    L.routing(_p(g, U16), _p(scale, U16), _long(g.shape[0]), _long(g.shape[1]), k, _p(w, F32), _p(ids, I32))
    return w, ids


def attend(q, qpos, k, v, tile, scale):
    """q [Q, HQ, D] at positions qpos [Q], k and v [L, HK, D] -> [Q, HQ, D]"""
    Q, HQ, D = q.shape
    o = np.empty_like(q)
    sizes = [_long(n) for n in (Q, HQ, k.shape[1], D)]
    keys = _p(k, U16), _p(v, U16), _long(k.shape[0])
    L.attend(_p(q, U16), _p(qpos.astype(I32), I32), *sizes, *keys, tile, _float(scale), _p(o, U16))
    return o


def mulscale(x, s):
    """bf16(x s)"""
    o = np.empty_like(x)
    L.mulscale(_p(x, U16), _long(x.size), _float(s), _p(o, U16))
    return o


def combine(y, w):
    """fp32 cells y [M, k, 4, N] of the experts, weights w [M, k] -> [M, N]"""
    o = np.empty((y.shape[0], y.shape[3]), U16)
    L.combine(_p(y, F32), _p(w, F32), _long(y.shape[0]), y.shape[1], _long(y.shape[3]), _p(o, U16))
    return o


def logprob(lg, tok, temp=0.0, cap=0.0):
    """bf16 logits [M, V] -> log-probability of tok [M] (after soft cap and temperature), argmax"""
    lp, am = np.empty(lg.shape[0], F32), np.empty(lg.shape[0], I32)
    n = _long(lg.shape[0]), _long(lg.shape[1])
    L.logprob(_p(lg, U16), *n, _p(np.asarray(tok, I32), I32), _float(temp), _float(cap), _p(lp, F32), _p(am, I32))
    return lp, am


def unary(x, f):
    """one of the scalar functions UNARY on fp32 values"""
    y = np.empty_like(x)
    L.unary(_p(x, F32), _long(x.size), UNARY.index(f), _p(y, F32))
    return y
