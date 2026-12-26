"""XV attention and recurrent updates using the HIP and CUDA compilers."""
import ctypes
import os
import threading

import torch

_ENABLED = os.environ.get("SGLANG_DET_XV_HIP_ATTN", "0") == "1" and os.environ.get("SGLANG_DET_XV", "0") == "1"
_IS_HIP = torch.version.hip is not None
# NVIDIA: the same source compiled by nvcc with -DXV_CUDA (xv_attn_hip.hip header): same kernels, same op chains, so the same
# bits as the Triton XV kernels. SGLANG_DET_XV_CUDA_ATTN=1 enables it (with SGLANG_DET_XV=1); rmsnorm stays AMD-only.
_CUDA_ON = (not _IS_HIP and os.environ.get("SGLANG_DET_XV_CUDA_ATTN", "0") == "1"
            and os.environ.get("SGLANG_DET_XV", "0") == "1")
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xv_attn_hip.hip")
_LIB = None
_LOCK = threading.Lock()
_KKT_LEAN = int(os.environ.get("SGLANG_DET_XV_HIP_KKT_LEAN", "1"))   # 1: k rows staged per 16-row block (less LDS): same bits
_ROWDEC_V = int(os.environ.get("SGLANG_DET_XV_HIP_ROWDEC", "4"))   # 1, 2 (batched loads), 3 (coalesced state chunks), 4 (3 with 8 KB LDS): same bits


def _lib():
    global _LIB
    if _LIB is None:
        with _LOCK:
            if _LIB is None:
                from sglang._det_build import library
                if _IS_HIP:
                    flags = ["-O3", "--offload-arch=gfx942", "-ffp-contract=off", "-fPIC", "-shared"]
                else:
                    cap = torch.cuda.get_device_capability()
                    flags = ["-O3", "-std=c++17", f"-arch=sm_{cap[0]}{cap[1]}", "-fmad=false",
                             "--expt-relaxed-constexpr", "-Xcompiler", "-fPIC", "-shared", "-DXV_CUDA", "-x", "cu"]
                so = library(_SRC, "libxvattn.so", _IS_HIP, flags)
                lib = ctypes.CDLL(so)
                lib.xv_gdn_rowdec_launch.restype = ctypes.c_int
                lib.xv_gdn_rowdec_launch.argtypes = ([ctypes.c_void_p] * 10 + [ctypes.c_float, ctypes.c_long] + [ctypes.c_void_p] * 2
                                                     + [ctypes.c_long] * 2 + [ctypes.c_void_p] * 2 + [ctypes.c_long] * 2
                                                     + [ctypes.c_int] * 4 + [ctypes.c_void_p])
                lib.xv_gdn_rowdec2_launch.restype = ctypes.c_int
                lib.xv_gdn_rowdec2_launch.argtypes = lib.xv_gdn_rowdec_launch.argtypes
                lib.xv_gdn_rowdec3_launch.restype = ctypes.c_int
                lib.xv_gdn_rowdec3_launch.argtypes = lib.xv_gdn_rowdec_launch.argtypes
                lib.xv_gdn_rowdec4_launch.restype = ctypes.c_int
                lib.xv_gdn_rowdec4_launch.argtypes = lib.xv_gdn_rowdec_launch.argtypes
                lib.xv_kkt_rows_launch.restype = ctypes.c_int
                lib.xv_kkt_rows_launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_long] * 2 + [ctypes.c_int, ctypes.c_void_p]
                lib.xv_split_launch.restype = ctypes.c_int
                lib.xv_split_launch.argtypes = ([ctypes.c_void_p] * 9 + [ctypes.c_float] + [ctypes.c_int] * 6 + [ctypes.c_void_p]
                                                + [ctypes.c_int] * 4 + [ctypes.c_void_p])
                lib.xv_gdn_rowver_launch.restype = ctypes.c_int
                lib.xv_gdn_rowver_launch.argtypes = ([ctypes.c_void_p] * 11 + [ctypes.c_float] + [ctypes.c_long] * 2 + [ctypes.c_int]
                                                     + [ctypes.c_void_p] * 3 + [ctypes.c_long] * 4 + [ctypes.c_void_p] * 2
                                                     + [ctypes.c_long] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p])
                if not _IS_HIP:   # prefill attention: NVIDIA build only (cp.async)
                    lib.xv_prefill128_launch.restype = ctypes.c_int
                    lib.xv_prefill128_launch.argtypes = ([ctypes.c_void_p] * 8 + [ctypes.c_float] + [ctypes.c_int] * 4
                                                         + [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p])
                    lib.xv_prefill256_launch.restype = ctypes.c_int
                    lib.xv_prefill256_launch.argtypes = lib.xv_prefill128_launch.argtypes
                if _IS_HIP:   # the CUDA build leaves the rmsnorm kernel out
                    lib.xv_rmsnorm_launch.restype = ctypes.c_int
                    lib.xv_rmsnorm_launch.argtypes = ([ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_float] * 2
                                                      + [ctypes.c_long] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p])
                lib.xv_gdn_rowdec_d_launch.restype = ctypes.c_int
                lib.xv_gdn_rowdec_d_launch.argtypes = list(lib.xv_gdn_rowdec_launch.argtypes[:-3]) + [ctypes.c_int, ctypes.c_void_p,
                                                                                                    ctypes.c_int, ctypes.c_void_p]
                lib.xv_gdn_rowdec4_d_launch.restype = ctypes.c_int
                lib.xv_gdn_rowdec4_d_launch.argtypes = lib.xv_gdn_rowdec_d_launch.argtypes
                lib.xv_kkt_rows_d_launch.restype = ctypes.c_int
                lib.xv_kkt_rows_d_launch.argtypes = ([ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_long] * 2
                                                     + [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p])
                lib.xv_kkt_set_lean.restype = None
                lib.xv_kkt_set_lean.argtypes = [ctypes.c_int]
                lib.xv_kkt_set_lean(_KKT_LEAN)
                _LIB = lib
    return _LIB


def _gfx942(dev):
    return torch.cuda.get_device_capability(dev) == (9, 4)


def _on(dev):
    """the xv attention / GDN kernels of this file run here: gfx942 with SGLANG_DET_XV_HIP_ATTN=1, or NVIDIA with
    SGLANG_DET_XV_CUDA_ATTN=1"""
    return (_ENABLED and _IS_HIP and _gfx942(dev)) or _CUDA_ON


def gdn_rowdec(q, k, v, gc, beta, pool, idx, st, nb, o, scale, cache, slot, vn_cache, vn_valid, compact):
    """Run the native XV update for compatible layouts, otherwise use Triton."""
    if not _on(q.device):
        return False
    if k.dim() != 4 or k.shape[0] != 1 or k.shape[-1] != 128 or v.shape[-1] != 128 or k.shape[1] % 64:
        return False
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16) or any(t.dtype != torch.float32 for t in (gc, beta, pool, cache, vn_cache)):
        return False
    if not all(t.is_contiguous() for t in (q, k, v, gc, beta)) or q.shape != k.shape:
        return False
    H, V, K = v.shape[2], 128, 128
    if pool.dim() != 4 or tuple(pool.stride()[1:]) != (V * K, K, 1) or pool.shape[1] != H:
        return False
    if cache.stride(-1) != 1 or cache.stride(-2) != 64 or vn_cache.stride(-1) != 1 or vn_cache.stride(-2) != V:
        return False
    if o.dtype != torch.bfloat16 or not o.is_contiguous():
        return False
    i32 = lambda t: t if t.dtype == torch.int32 else t.int()  # noqa: E731
    idx, st, nb, slot, vn_valid = i32(idx), i32(st), i32(nb), i32(slot), i32(vn_valid)
    T, Hg = k.shape[1], k.shape[2]
    fn = {2: _lib().xv_gdn_rowdec2_launch, 3: _lib().xv_gdn_rowdec3_launch, 4: _lib().xv_gdn_rowdec4_launch}.get(_ROWDEC_V, _lib().xv_gdn_rowdec_launch)
    rc = fn(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), gc.data_ptr(), beta.data_ptr(), pool.data_ptr(), idx.data_ptr(), st.data_ptr(),
        nb.data_ptr(), o.data_ptr(), float(scale), pool.stride(0), cache.data_ptr(), slot.data_ptr(), cache.stride(0),
        cache.stride(1), vn_cache.data_ptr(), vn_valid.data_ptr(), vn_cache.stride(0), vn_cache.stride(1), H, Hg, T // 64,
        1 if compact else 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError(f"xv_attn_hip: xv_gdn_rowdec_launch returned {rc}")
    return True


def kkt_rows(k, g, beta, A_out, cache, lo, hi, slot):
    """gdn_incr_kkt_row_kernel (XV) through the HIP port when the call matches its layout; False otherwise."""
    if not _on(k.device):
        return False
    if k.dim() != 4 or k.shape[0] != 1 or k.shape[-1] != 128 or k.shape[1] % 64 or k.dtype != torch.bfloat16:
        return False
    if g.dtype != torch.float32 or beta.dtype != torch.float32 or cache.dtype != torch.float32 or A_out.dtype != torch.bfloat16:
        return False
    if not all(t.is_contiguous() for t in (k, g, beta, A_out)) or cache.stride(-1) != 1 or cache.stride(-2) != 64:
        return False
    H = beta.shape[-1]
    if A_out.shape[-1] != 64 or A_out.shape[-2] != H:
        return False
    i32 = lambda t: t if t.dtype == torch.int32 else t.int()  # noqa: E731
    lo, hi, slot = i32(lo), i32(hi), i32(slot)
    rc = _lib().xv_kkt_rows_launch(k.data_ptr(), g.data_ptr(), beta.data_ptr(), A_out.data_ptr(), cache.data_ptr(), lo.data_ptr(),
                                   hi.data_ptr(), slot.data_ptr(), H, k.shape[2], cache.stride(0), cache.stride(1), k.shape[1] // 64,
                                   ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError(f"xv_attn_hip: xv_kkt_rows_launch returned {rc}")
    return True


def split(q, k_buf, v_buf, Op, LSEp, qo_indptr, kv_indptr, kv_indices, ext_loc, qk_scale, bs, n_qt, maxseg, window, decode_kv):
    """det_canon_attention._split_kernel (XV) through the HIP port when the call matches the CUDA replica's layout
    (head_dim 128 / 256, G in 1, 2, 4, 8, 16, bf16, 16-byte aligned, fp32 partials); False otherwise."""
    if not _on(q.device):
        return False
    if q.dim() != 3 or k_buf.dim() != 3 or q.shape[-1] not in (128, 256):
        return False
    HQ, HK, D = q.shape[1], k_buf.shape[1], q.shape[-1]
    G = HQ // HK
    if HQ % HK or G not in (1, 2, 4, 6, 8, 16) or k_buf.shape[-1] != D or v_buf.shape[-1] != D or (G == 6 and D != 256):
        return False
    if G == 6 and os.environ.get("SGLANG_DET_XV_HIP_SPLIT_G6", "0") != "1":
        return False   # bit-equal but slower than Triton (2 of every 8 rows are padding)
    if not (q.dtype == k_buf.dtype == v_buf.dtype == torch.bfloat16):
        return False
    if q.stride(2) != 1 or k_buf.stride(2) != 1 or v_buf.stride(2) != 1:
        return False
    if any(t.data_ptr() % 16 for t in (q, k_buf, v_buf)) or any(
            st % 8 for st in (q.stride(0), q.stride(1), k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1))):
        return False
    if Op.dtype != torch.float32 or LSEp.dtype != torch.float32 or Op.stride(3) != 1:
        return False
    if kv_indices.dtype not in (torch.int32, torch.int64) or ext_loc.dtype not in (torch.int32, torch.int64):
        return False
    qo_i = qo_indptr if qo_indptr.dtype == torch.int32 else qo_indptr.int()
    kv_i = kv_indptr if kv_indptr.dtype == torch.int32 else kv_indptr.int()
    st = (ctypes.c_long * 11)(q.stride(0), q.stride(1), k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
                              Op.stride(0), Op.stride(1), Op.stride(2), LSEp.stride(0), LSEp.stride(1))
    rc = _lib().xv_split_launch(q.data_ptr(), k_buf.data_ptr(), v_buf.data_ptr(), Op.data_ptr(), LSEp.data_ptr(), qo_i.data_ptr(),
                                kv_i.data_ptr(), kv_indices.data_ptr(), ext_loc.data_ptr(), float(qk_scale), int(bs), HK, G, D,
                                int(n_qt), int(maxseg), st, int(window), 1 if decode_kv else 0,
                                1 if kv_indices.dtype == torch.int64 else 0, 1 if ext_loc.dtype == torch.int64 else 0,
                                ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError(f"xv_attn_hip: xv_split_launch returned {rc}")
    return True


# NVIDIA prefill uses the same XV arithmetic as the Triton implementation.
_PREFILL_ON = _CUDA_ON and os.environ.get("SGLANG_DET_XV_CUDA_PREFILL", "1") == "1"


def prefill(q, k_buf, v_buf, o, qo_indptr, kv_indptr, kv_indices, ext_loc, qk_scale, bs, max_q_len):
    """det_canon_attention._fused_kernel (XV, prefill / extend, no window) through the CUDA replica when the call matches
    its layout (head_dim 128 or 256, G in 1, 2, 4, 8, 16, bf16, 16-byte aligned rows); False otherwise (the caller runs Triton)."""
    if not _PREFILL_ON:
        return False
    if q.dim() != 3 or k_buf.dim() != 3 or v_buf.dim() != 3 or o.dim() != 3 or q.shape[-1] not in (128, 256):
        return False
    D = q.shape[-1]
    HQ, HK = q.shape[1], k_buf.shape[1]
    G = HQ // HK
    if HQ % HK or G not in (1, 2, 4, 8, 16) or k_buf.shape[-1] != D or v_buf.shape[-1] != D or o.shape[-1] != D:
        return False
    if not (q.dtype == k_buf.dtype == v_buf.dtype == o.dtype == torch.bfloat16):
        return False
    if q.stride(2) != 1 or k_buf.stride(2) != 1 or v_buf.stride(2) != 1 or o.stride(2) != 1:
        return False
    if any(t.data_ptr() % 16 for t in (q, k_buf, v_buf)) or any(
            st % 8 for st in (q.stride(0), q.stride(1), k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1))):
        return False
    if kv_indices.dtype not in (torch.int32, torch.int64) or ext_loc.dtype not in (torch.int32, torch.int64):
        return False
    qo_i = qo_indptr if qo_indptr.dtype == torch.int32 else qo_indptr.int()
    kv_i = kv_indptr if kv_indptr.dtype == torch.int32 else kv_indptr.int()
    st = (ctypes.c_long * 8)(q.stride(0), q.stride(1), k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
                             o.stride(0), o.stride(1))
    launch = _lib().xv_prefill128_launch if D == 128 else _lib().xv_prefill256_launch
    rc = launch(q.data_ptr(), k_buf.data_ptr(), v_buf.data_ptr(), o.data_ptr(), qo_i.data_ptr(),
                                     kv_i.data_ptr(), kv_indices.data_ptr(), ext_loc.data_ptr(), float(qk_scale), int(bs), HK,
                                     G, int(max_q_len), st, 1 if kv_indices.dtype == torch.int64 else 0,
                                     1 if ext_loc.dtype == torch.int64 else 0,
                                     ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError(f"xv_attn_hip: xv_prefill{D}_launch returned {rc}")
    return True


def gdn_rowver(q, k, v, gc, beta, pool, idx, tr, nb, o, track, scale, D, cache, scratch, slot, vn_cache, vn_valid):
    """gdn_incr_rowver_kernel (XV) through the HIP port when the call matches the CUDA replica's layout; False otherwise."""
    if not _on(q.device):
        return False
    if scratch is None or track is None or scratch.dtype != torch.float32 or track.dtype != torch.float32:
        return False
    if scratch.stride(-1) != 1 or scratch.stride(-2) != 64 or track.dim() != 4 or tuple(track.stride()[1:]) != (128 * 128, 128, 1):
        return False
    if k.dim() != 4 or k.shape[0] != 1 or k.shape[-1] != 128 or v.shape[-1] != 128 or k.shape[1] % 128 or not 1 <= int(D) <= 8:
        return False
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16) or any(t.dtype != torch.float32 for t in (gc, beta, pool, cache, vn_cache)):
        return False
    if not all(t.is_contiguous() for t in (q, k, v, gc, beta, o)) or q.shape != k.shape or o.dtype != torch.bfloat16:
        return False
    H, V, K = v.shape[2], 128, 128
    if pool.dim() != 4 or tuple(pool.stride()[1:]) != (V * K, K, 1) or pool.shape[1] != H:
        return False
    if cache.stride(-1) != 1 or cache.stride(-2) != 64 or vn_cache.stride(-1) != 1 or vn_cache.stride(-2) != V:
        return False
    i32 = lambda t: t if t.dtype == torch.int32 else t.int()  # noqa: E731
    idx, tr, nb, slot, vn_valid = i32(idx), i32(tr), i32(nb), i32(slot), i32(vn_valid)
    rc = _lib().xv_gdn_rowver_launch(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), gc.data_ptr(), beta.data_ptr(), pool.data_ptr(), idx.data_ptr(), tr.data_ptr(),
        nb.data_ptr(), o.data_ptr(), track.data_ptr(), float(scale), pool.stride(0), track.stride(0), int(D), cache.data_ptr(),
        scratch.data_ptr(), slot.data_ptr(), cache.stride(0), cache.stride(1), scratch.stride(0), scratch.stride(1),
        vn_cache.data_ptr(), vn_valid.data_ptr(), vn_cache.stride(0), vn_cache.stride(1), H, k.shape[2], k.shape[1] // 128,
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError(f"xv_attn_hip: xv_gdn_rowver_launch returned {rc}")
    return True


def rmsnorm(x2, residual2, weight, out, rout, M, N, eps, inv_n, gemma):
    """xv_kernels._xv_rmsnorm_kernel through the HIP port (bf16 rows, unit inner stride, N <= 8192); False otherwise.
    out / rout may alias x2 / residual2 (each element is written only by the thread that read it)."""
    if not _ENABLED or not _gfx942(x2.device) or N > 8192:
        return False
    ts = [x2, weight, out] + ([residual2, rout] if residual2 is not None else [])
    if any(t.dtype != torch.bfloat16 or t.stride(-1) != 1 for t in ts) or not weight.is_contiguous():
        return False
    has = residual2 is not None
    rc = _lib().xv_rmsnorm_launch(x2.data_ptr(), residual2.data_ptr() if has else x2.data_ptr(), weight.data_ptr(), out.data_ptr(),
                                  rout.data_ptr() if has else out.data_ptr(), M, N, float(eps), float(inv_n), x2.stride(0),
                                  residual2.stride(0) if has else 0, out.stride(0), rout.stride(0) if has else 0, 1 if has else 0,
                                  1 if gemma else 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError(f"xv_attn_hip: xv_rmsnorm_launch returned {rc}")
    return True


class _Direct:
    """The DIRECT decode entry points of the CUDA module (gdn_incr.decode_direct calls these names), as HIP ports."""

    @staticmethod
    def xa_kkt_rows_d(k, g, beta, A_out, cache, lo, hi, slot, win):
        i32 = lambda t: t if t.dtype == torch.int32 else t.int()  # noqa: E731
        lo, hi, slot, win = i32(lo), i32(hi), i32(slot), i32(win)
        rc = _lib().xv_kkt_rows_d_launch(k.data_ptr(), g.data_ptr(), beta.data_ptr(), A_out.data_ptr(), cache.data_ptr(), lo.data_ptr(),
                                         hi.data_ptr(), slot.data_ptr(), beta.shape[-1], k.shape[2], cache.stride(0), cache.stride(1),
                                         lo.shape[0], win.data_ptr(), k.shape[1], ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc != 0:
            raise RuntimeError(f"xv_attn_hip: xv_kkt_rows_d_launch returned {rc}")

    @staticmethod
    def xa_gdn_rowdec_d(q, k, v, g, beta, pool, idx, st, nb, o, scale, cache, slot, vnc, vn_valid, win):
        i32 = lambda t: t if t.dtype == torch.int32 else t.int()  # noqa: E731
        idx, st, nb, slot, vn_valid, win = i32(idx), i32(st), i32(nb), i32(slot), i32(vn_valid), i32(win)
        fn = _lib().xv_gdn_rowdec4_d_launch if _ROWDEC_V == 4 else _lib().xv_gdn_rowdec_d_launch
        rc = fn(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(), pool.data_ptr(), idx.data_ptr(), st.data_ptr(),
            nb.data_ptr(), o.data_ptr(), float(scale), pool.stride(0), cache.data_ptr(), slot.data_ptr(), cache.stride(0),
            cache.stride(1), vnc.data_ptr(), vn_valid.data_ptr(), vnc.stride(0), vnc.stride(1), v.shape[2], k.shape[2], nb.shape[0],
            win.data_ptr(), k.shape[1], ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc != 0:
            raise RuntimeError(f"xv_attn_hip: xv_gdn_rowdec_d_launch returned {rc}")




def direct_module(dev):
    """the DIRECT entry points when the HIP ports are on (XV, gfx942), else None"""
    return _Direct if _on(dev) else None
