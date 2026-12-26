"""Canonical 64-token grid for GDN linear attention.

Gated by SGLANG_DET_GDN_GRID=1 (det mode).  Every GDN output is computed by the same chunked kernel pipeline
(l2norm -> chunk_local_cumsum -> fwd_intra -> fwd_h -> chunk_fwd_o with the row tile pinned to 64) on chunks that
start at ABSOLUTE multiples of 64, whether the token is prefilled, decoded, or verified:

  * per (request, GDN layer) we keep  temporal[slot] = fp32 state at the last absolute 64-boundary b = 64*floor(t/64)
    and a buffer of the partial chunk's kernel inputs (q, k, v, g, beta) for tokens [b, t)   (t = tokens processed);
  * decode: partial chunk [b, t] (buffer + new token), zero-padded to 64 with neutral tokens, recomputed every step;
    the boundary state is written (in-kernel) only when the chunk completes;
  * target verify (MTP, chain): window [b, t+D) zero-padded to 128 (two chunks); the state at b+64 is written to
    intermediate_ssm[i, 0] (fp32) and committed after acceptance iff the accepted length crosses b+64;
  * extend: the buffer is prepended so the chunk grid is anchored at b; the kernel stores the state at the last
    complete boundary; prefix-cache checkpoints are copied from that fp32 state (only 64-aligned positions).
"""
import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.xa_launch import xa_cfg, xa_h_kernel, xa_o_kernel, xa_o_launch
from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_kernel_o
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd

_XV_DUMP = bool(__import__("os").environ.get("SGLANG_DET_XV_DUMP", ""))

ENABLED = os.environ.get("SGLANG_DET_GDN_GRID", "0") == "1"
# GDN incremental decode: decode computes only the new row of (I+A)^-1 from an
# fp32 row cache (bit-identical to the stock 64-row pipeline); prefill primes the cache for the partial chunk.
INCR = os.environ.get("SGLANG_DET_GDN_INCR", "0") == "1"
# Skip the dead state update after the last chunk of a window (execution only: no stored value changes).
SKIPDEAD = os.environ.get("SGLANG_DET_GDN_SKIPDEAD", "0") == "1"
CS = 64
_STATS = {"extend_calls": 0, "track_skipped_unaligned": 0, "track_final": 0, "track_inner": 0, "verify_commits": 0}


def _log(msg):
    import sys

    sys.stderr.write(f"[gdn-det-grid pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


# sm_90 contracts the output kernel's mul+add into fma.rn.f32 while sm_120
# vectorizes into mul.f32x2/add.f32x2 without contraction, so the bits differ across GPU generations. Under
# SGLANG_DET_PORTABLE=1 the GDN state/output kernels are compiled without automatic FP fusion on every GPU.
_FP_FUSION_KW = {"enable_fp_fusion": False} if os.environ.get("SGLANG_DET_PORTABLE", "0") == "1" else {}


def cg_chunk_fwd(q, k, v, g, beta, scale, pool, idx, cu, ci, co, store_chunk=None, track_state=None,
                 track_chunk_idx=None):
    """Stock chunk_gated_delta_rule arithmetic (use_qk_l2norm_in_kernel=True) with BT pinned to 64, precomputed
    (graph-static) chunk indices/offsets, and per-sequence control over which chunk-boundary state is written to the
    pool (store_chunk[i]: chunk index whose START state is stored; == #chunks => final state; -1 => none)."""
    q = l2norm_fwd(q)
    k = l2norm_fwd(k)
    gc = chunk_local_cumsum(g, chunk_size=CS, cu_seqlens=cu, chunk_indices=ci)
    w, u, _A = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=gc, beta=beta, cu_seqlens=cu, chunk_indices=ci)
    B, T, Hg, K = k.shape
    assert K <= 128
    H, V = u.shape[-2], u.shape[-1]
    N = cu.shape[0] - 1
    NT = ci.shape[0]
    h = k.new_empty(B, NT, H, V, K)
    v_new = torch.empty_like(u)

    def grid_h(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    xa_h_kernel(k)[grid_h](
        k=k, v=u, w=w, v_new=v_new, g=gc, gk=None, h=h, initial_state=pool, initial_state_indices=idx,
        stride_init_state=pool.stride(0), cu_seqlens=cu, chunk_offsets=co, track_state=track_state,
        track_chunk_idx=track_chunk_idx, stride_track_state=(track_state.stride(0) if track_state is not None else 0),
        cg_store_chunk=store_chunk, T=T, H=H, Hg=Hg, K=K, V=V, BT=CS, USE_G=True, USE_GK=False,
        USE_INITIAL_STATE=True, INPLACE_UPDATE=False, SAVE_NEW_VALUE=True, IS_VARLEN=True,
        NT_BUCKET=(0 if NT <= 32 else (1 if NT <= 128 else 2)), USE_EXP2=False,
        TRACK_STATE=track_state is not None, CG_STORE=store_chunk is not None, CG_SKIP_DEAD=SKIPDEAD, **(xa_cfg("chunk_h", k.device) or {}), **_FP_FUSION_KW)
    o = torch.zeros_like(v_new)

    def grid_o(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    xa_o_kernel(k)[grid_o](q, k, v_new, h, gc, o, cu, ci, scale, T=T, H=H, Hg=Hg, K=K, V=V, BT=CS, USE_G=True,
                               IS_VARLEN=True, **xa_o_launch(k), **_FP_FUSION_KW)
    return o


@triton.jit
def _cg_pack_kernel(buf_ptr, buf_s_req, buf_s_row, new_ptr, new_s_i, new_s_j, out_ptr, save_ptr, save_s_i, save_s_j,
                    req_ptr, nb_ptr, E: tl.constexpr, W: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
                    MODE: tl.constexpr):
    """Build one row of the zero-padded partial-chunk window: rows < nb from the per-request buffer, rows nb..nb+D-1
    from the new tokens, the rest zeros (neutral tokens).  MODE 1 (decode): also append the new token to the buffer;
    MODE 2 (verify): also save the draft rows to the verify scratch."""
    i = tl.program_id(0)
    r = tl.program_id(1)
    req = tl.load(req_ptr + i).to(tl.int64)
    nb = tl.load(nb_ptr + i).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < E
    is_buf = r < nb
    j = r - nb
    is_new = (j >= 0) & (j < D)
    jj = tl.where(is_new, j, 0)
    rr = tl.where(is_buf, r, 0)
    x_buf = tl.load(buf_ptr + req * buf_s_req + rr * buf_s_row + offs, mask=m & is_buf, other=0.0)
    x_new = tl.load(new_ptr + i * new_s_i + jj * new_s_j + offs, mask=m & is_new, other=0.0)
    x = tl.where(is_new, x_new, x_buf)
    tl.store(out_ptr + (i * W + r) * E + offs, x, mask=m)
    if MODE == 1:
        tl.store(buf_ptr + req * buf_s_req + nb * buf_s_row + offs, x_new, mask=m & is_new)
    if MODE == 2:
        tl.store(save_ptr + i * save_s_i + jj * save_s_j + offs, x_new, mask=m & is_new)


def _pack(buf, new2d, bs, D, W, req, nb, mode, save=None):
    """buf: [R, CAP, *row] (this layer), new2d: [bs*D, E] (row stride s, unit inner stride), returns [bs, W, *row]."""
    row = tuple(buf.shape[2:])
    E = 1
    for x in row:
        E *= x
    assert new2d.stride(-1) == 1 and new2d.shape[-1] == E
    out = torch.empty((bs, W) + row, dtype=buf.dtype, device=buf.device)
    s = new2d.stride(0)
    if save is not None:
        sv, ss_i, ss_j = save, save.stride(0), save.stride(1)
    else:
        sv, ss_i, ss_j = out, 0, 0
    _cg_pack_kernel[(bs, W)](buf, buf.stride(0), buf.stride(1), new2d, s * D, s, out, sv, ss_i, ss_j, req, nb, E=E, W=W,
                             D=D, BLOCK=triton.next_power_of_2(E), MODE=mode, num_warps=4)
    return out


@triton.jit
def _cg_pack_row(buf_ptr, buf_s_req, buf_s_row, new_ptr, new_s_i, new_s_j, out_ptr, save_ptr, save_s_i, save_s_j,
                 i, r, req, nb, E, W: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    # body of _cg_pack_kernel for one (request, row) of one tensor, in BLOCK-wide pieces of the runtime width E
    is_buf = r < nb
    j = r - nb
    is_new = (j >= 0) & (j < D)
    jj = tl.where(is_new, j, 0)
    rr = tl.where(is_buf, r, 0)
    for c0 in range(0, E, BLOCK):
        offs = c0 + tl.arange(0, BLOCK)
        m = offs < E
        x_buf = tl.load(buf_ptr + req * buf_s_req + rr * buf_s_row + offs, mask=m & is_buf, other=0.0)
        x_new = tl.load(new_ptr + i * new_s_i + jj * new_s_j + offs, mask=m & is_new, other=0.0)
        x = tl.where(is_new, x_new, x_buf)
        if MODE == 2:
            # verify windows: the second chunk (rows W/2..W-1) is read only for requests whose drafts reach the chunk
            # end (nb + D >= W/2, the verify's track flag); for the others it is never read, so it is not written
            tl.store(out_ptr + (i * W + r) * E + offs, x, mask=m & ((r < W // 2) | (nb + D >= W // 2)))
        else:
            tl.store(out_ptr + (i * W + r) * E + offs, x, mask=m)
        if MODE == 1:
            tl.store(buf_ptr + req * buf_s_req + nb * buf_s_row + offs, x_new, mask=m & is_new)
        if MODE == 2:
            tl.store(save_ptr + i * save_s_i + jj * save_s_j + offs, x_new, mask=m & is_new)


@triton.jit
def _cg_pack5_kernel(b0, b0r, b0w, n0, n0i, n0j, o0, s0, s0i, s0j, E0,
                     b1, b1r, b1w, n1, n1i, n1j, o1, s1, s1i, s1j, E1,
                     b2, b2r, b2w, n2, n2i, n2j, o2, s2, s2i, s2j, E2,
                     b3, b3r, b3w, n3, n3i, n3j, o3, s3, s3i, s3j, E3,
                     b4, b4r, b4w, n4, n4i, n4j, o4, s4, s4i, s4j, E4,
                     req_ptr, nb_ptr, W: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    """The five _cg_pack_kernel launches of one GDN layer (q, k, v, g, beta) in one launch: grid (bs, W, 5), axis 2
    picks the tensor. Pure data movement, element for element the same copies as the separate launches."""
    i = tl.program_id(0)
    r = tl.program_id(1)
    t = tl.program_id(2)
    req = tl.load(req_ptr + i).to(tl.int64)
    nb = tl.load(nb_ptr + i).to(tl.int64)
    if t == 0:
        _cg_pack_row(b0, b0r, b0w, n0, n0i, n0j, o0, s0, s0i, s0j, i, r, req, nb, E0, W, D, BLOCK, MODE)
    elif t == 1:
        _cg_pack_row(b1, b1r, b1w, n1, n1i, n1j, o1, s1, s1i, s1j, i, r, req, nb, E1, W, D, BLOCK, MODE)
    elif t == 2:
        _cg_pack_row(b2, b2r, b2w, n2, n2i, n2j, o2, s2, s2i, s2j, i, r, req, nb, E2, W, D, BLOCK, MODE)
    elif t == 3:
        _cg_pack_row(b3, b3r, b3w, n3, n3i, n3j, o3, s3, s3i, s3j, i, r, req, nb, E3, W, D, BLOCK, MODE)
    else:
        _cg_pack_row(b4, b4r, b4w, n4, n4i, n4j, o4, s4, s4i, s4j, i, r, req, nb, E4, W, D, BLOCK, MODE)


def _pack5(items, bs, D, W, req, nb, mode):
    """items: five (buf, new2d, save_or_None); returns the five packed tensors exactly as five _pack calls would."""
    outs, args, widths = [], [], []
    for buf, new2d, save in items:
        row = tuple(buf.shape[2:])
        E = 1
        for x in row:
            E *= x
        assert new2d.stride(-1) == 1 and new2d.shape[-1] == E
        out = torch.empty((bs, W) + row, dtype=buf.dtype, device=buf.device)
        s = new2d.stride(0)
        sv, ss_i, ss_j = (save, save.stride(0), save.stride(1)) if save is not None else (out, 0, 0)
        args += [buf, buf.stride(0), buf.stride(1), new2d, s * D, s, out, sv, ss_i, ss_j, E]
        outs.append(out); widths.append(E)
    _cg_pack5_kernel[(bs, W, 5)](*args, req, nb, W=W, D=D, BLOCK=1024, MODE=mode, num_warps=4)
    return outs


@triton.jit
def _put_rows_kernel(q_src, k_src, v_src, kn_src, s_q, s_k, s_v, s_kn, qb, kb, vb, knb, s_br, s_bc, s_vr, s_vc, req_ptr,
                     nb_ptr, EQ: tl.constexpr, EV: tl.constexpr, BLOCK: tl.constexpr):
    """DIRECT decode: row nb[i] of the q / k / v / l2-normed-k chunk buffers of request req[i] <- the new token's rows.
    Pure data movement (one launch instead of four index_put); grid (bs, 4), axis 1 picks the buffer."""
    i = tl.program_id(0)
    t = tl.program_id(1)
    req = tl.load(req_ptr + i).to(tl.int64)
    nb = tl.load(nb_ptr + i).to(tl.int64)
    if t == 0:
        for c0 in range(0, EQ, BLOCK):
            o = c0 + tl.arange(0, BLOCK); m = o < EQ
            tl.store(qb + req * s_br + nb * s_bc + o, tl.load(q_src + i * s_q + o, mask=m), mask=m)
    elif t == 1:
        for c0 in range(0, EQ, BLOCK):
            o = c0 + tl.arange(0, BLOCK); m = o < EQ
            tl.store(kb + req * s_br + nb * s_bc + o, tl.load(k_src + i * s_k + o, mask=m), mask=m)
    elif t == 2:
        for c0 in range(0, EV, BLOCK):
            o = c0 + tl.arange(0, BLOCK); m = o < EV
            tl.store(vb + req * s_vr + nb * s_vc + o, tl.load(v_src + i * s_v + o, mask=m), mask=m)
    else:
        for c0 in range(0, EQ, BLOCK):
            o = c0 + tl.arange(0, BLOCK); m = o < EQ
            tl.store(knb + req * s_br + nb * s_bc + o, tl.load(kn_src + i * s_kn + o, mask=m), mask=m)


_PACK5 = os.environ.get("SGLANG_DET_GDN_PACK5", "0") == "1"
# XA decode reads k (l2-normed, kept per chunk row in self.kn) and v straight from the chunk buffers instead of packing
# 64-row windows every step; only the new row is normalized (l2norm is per row with a fixed launch, so a row's value
# does not depend on the rows normalized with it). Same bits as the packed path, so the choice is per GPU: "auto" (default)
# uses it on sm_86 (A6000, 6 MB L2: the packed windows went through DRAM; rollout decode step at 16 rows 23.0 -> 21.9
# ms), not on H100 / RTX PRO 6000 (large L2 keeps the packed windows; there the direct reads were not faster).
_DIRECT_MODE = os.environ.get("SGLANG_DET_GDN_DIRECT", "auto")
# the fused decode kernel stores each request's new output row straight into [bs, HV, V]
# (needs SGLANG_DET_GDN_FUSED_ACACHE); the same values, without the full-window buffer and the gather after it
_COMPACT_OUT = os.environ.get("SGLANG_DET_GDN_COMPACT_OUT", "0") == "1"
# A verify of length 1 (adaptive speculation's zero-draft-step state) always accepts its one token, so it is a decode
# step: run the decode kernels (state updated in place, row written straight into the chunk buffers) instead of the
# two-chunk verify recompute, and commit_verify keeps only the conv-window scatter. Same arithmetic as plain decoding.
_D1_DECODE = os.environ.get("SGLANG_DET_GDN_D1_DECODE", "1") == "1"
# Verify: l2-normalize q of the draft rows only (SGLANG_DET_GDN_QNORM_NEW, default on); see verify()
_QNORM_NEW = os.environ.get("SGLANG_DET_GDN_QNORM_NEW", "1") == "1"


def _uniform_static(bs, nch, device):
    n = CS * nch
    cu = torch.arange(0, n * (bs + 1), n, dtype=torch.int32, device=device)
    ci = torch.stack([torch.arange(bs, device=device).repeat_interleave(nch), torch.arange(nch, device=device).repeat(bs)],
                     1).to(torch.int32)
    co = torch.arange(0, nch * (bs + 1), nch, dtype=torch.int32, device=device)
    return cu, ci, co


class ExtendPlan:
    pass


class GDNDetGrid:
    def __init__(self, backend, model_runner):
        from sglang.srt.configs.hybrid_arch import hybrid_gdn_config

        cfg = hybrid_gdn_config(model_runner.model_config)
        from sglang.srt.runtime_context import get_parallel

        tp = get_parallel().attn_tp_size  # tensor parallelism: this rank holds 1/tp of the key and value heads
        assert cfg.linear_num_key_heads % tp == 0 and cfg.linear_num_value_heads % tp == 0
        self.H, self.K = cfg.linear_num_key_heads // tp, cfg.linear_key_head_dim
        self.HV, self.V = cfg.linear_num_value_heads // tp, cfg.linear_value_head_dim
        self.scale = self.K ** -0.5
        pool = backend.req_to_token_pool
        self.lmap = dict(pool.mamba_map)
        NL = len(self.lmap)
        R = pool.size + 2
        dev = backend.device
        bf = torch.bfloat16
        CAP = CS + 1  # row CS is a trash row for masked scatters
        self.R = R
        self.q = torch.zeros(NL, R, CAP, self.H, self.K, dtype=bf, device=dev)
        self.k = torch.zeros(NL, R, CAP, self.H, self.K, dtype=bf, device=dev)
        self.v = torch.zeros(NL, R, CAP, self.HV, self.V, dtype=bf, device=dev)
        use_direct = _DIRECT_MODE == "1" or (_DIRECT_MODE == "auto" and torch.cuda.get_device_capability(dev) == (8, 6))
        # MI325X / MI300X with the HIP ports of the XV kernels: the DIRECT decode (no window repack, l2norm of the new row only)
        use_direct = use_direct or (_DIRECT_MODE == "auto" and torch.cuda.get_device_capability(dev) == (9, 4)
                                    and os.environ.get("SGLANG_DET_XV", "0") == "1" and os.environ.get("SGLANG_DET_XV_HIP_ATTN", "0") == "1")
        # NVIDIA with the same kernels built by nvcc (xv_attn_hip.py, SGLANG_DET_XV_CUDA_ATTN=1): the same DIRECT decode
        use_direct = use_direct or (_DIRECT_MODE == "auto" and torch.version.hip is None and os.environ.get("SGLANG_DET_XV", "0") == "1"
                                    and os.environ.get("SGLANG_DET_XV_CUDA_ATTN", "0") == "1")
        # l2norm of each row of self.k: read by DIRECT decode and, with speculation (SGLANG_DET_GDN_KN_BUF, default on), by the
        # verify windows (normalized k rows packed straight from here instead of re-normalizing the whole window)
        self.direct = use_direct
        self.kn_verify = False
        self.kn = torch.zeros_like(self.k) if use_direct else None
        self.g = torch.zeros(NL, R, CAP, self.HV, dtype=torch.float32, device=dev)
        self.b = torch.zeros(NL, R, CAP, self.HV, dtype=torch.float32, device=dev)
        from sglang.srt.runtime_context import get_spec

        from sglang._det_preset import verify_capacity

        D = verify_capacity(get_spec())
        self.D = D            # capacity (rows per request in the verify buffers); each verify passes its own length
        if D > 0 and get_spec().speculative_algorithm is not None and (get_spec().speculative_eagle_topk or 1) > 1:
            raise ValueError("The deterministic GDN grid verifies a chain of draft tokens; start with --speculative-eagle-topk 1 "
                             "(NGRAM: --speculative-ngram-max-bfs-breadth 1).")
        if D > 0 and _PACK5 and os.environ.get("SGLANG_DET_GDN_KN_BUF", "1") == "1":
            self.kn_verify = True
            if self.kn is None:
                self.kn = torch.zeros_like(self.k)
        self._last_D = D
        if D > 0:
            self.vq = torch.zeros(NL, R, D, self.H, self.K, dtype=bf, device=dev)
            self.vk = torch.zeros(NL, R, D, self.H, self.K, dtype=bf, device=dev)
            self.vkn = torch.zeros_like(self.vk) if self.kn is not None else None
            self.vv = torch.zeros(NL, R, D, self.HV, self.V, dtype=bf, device=dev)
            self.vg = torch.zeros(NL, R, D, self.HV, dtype=torch.float32, device=dev)
            self.vb = torch.zeros(NL, R, D, self.HV, dtype=torch.float32, device=dev)
        # decode, prefill priming and MTP verify all maintain the fp32 (I+A)^-1 row cache; drafts that cross
        # into the next chunk keep its first rows in a 16-row scratch until commit_verify knows the accepted length
        self.incr = INCR
        self.ai = torch.zeros(NL, R, self.HV, CS, CS, dtype=torch.float32, device=dev) if self.incr else None
        self.ai_s = torch.zeros(NL, R, self.HV, 16, CS, dtype=torch.float32, device=dev) if self.incr and D > 0 else None
        # XA_DOT decode: fp32 v_new cache of the current chunk per request and layer (gdn_incr VNC) and the number of its
        # rows that hold current-chunk values (r + 1 after a decode step; 0 after prefill or verify, which rebuild it)
        self.vnc = (self.incr and os.environ.get("SGLANG_DET_XA_DOT", "0") == "1"
                    and os.environ.get("SGLANG_DET_GDN_VNCACHE", "1") == "1")  # feeds gdn_incr_rowdec_kernel (XA decode)
        self.vn = torch.zeros(NL, R, self.HV, CS, self.V, dtype=torch.float32, device=dev) if self.vnc else None
        self.vn_rows = torch.zeros(NL, R, dtype=torch.int32, device=dev) if self.vnc else None
        self.vt = torch.zeros(R, dtype=torch.int64, device=dev)
        self.vreq = torch.zeros(R, dtype=torch.int64, device=dev)
        self.ar = torch.arange(max(2 * CS, R), device=dev)
        self.static = {}
        self.plan = None
        self.device = dev
        self._step_key = None
        self._step_val = None
        self._idx32_src = self._idx32_bs = self._idx32_val = None
        self.first_layer = min(self.lmap)
        mb = sum(t.numel() * t.element_size() for t in (self.q, self.k, self.v, self.g, self.b)) / 2**20
        if self.vnc:
            mb += self.vn.numel() * 4 / 2**20
        if self.incr:
            mb += (self.ai.numel() + (self.ai_s.numel() if self.ai_s is not None else 0)) * 4 / 2**20
        _log(f"enabled: NL={NL} rows={R} H={self.H} K={self.K} HV={self.HV} V={self.V} draft={D} buffers={mb:.0f} MiB incr={self.incr}")

    # ------------------------------------------------------------------ helpers
    def _static(self, bs, nch):
        key = (bs, nch)
        if key not in self.static:
            self.static[key] = _uniform_static(bs, nch, self.device)
        return self.static[key]

    # ------------------------------------------------------------------ decode
    def _step_meta(self, layer_id, fb, bs, verify, D=0):
        # per-forward metadata, recomputed at the first GDN layer of every forward (and on any shape change)
        key = (bs, verify, D)
        if layer_id == self.first_layer or self._step_key != key:
            req = fb.req_pool_indices[:bs].long()
            t = fb.seq_lens[:bs].long() if verify else fb.seq_lens[:bs].long() - 1
            nb = t % CS
            if verify:
                st = torch.where(nb + D >= CS, 1, -1).to(torch.int32)
                self.vt[:bs].copy_(t)
                self.vreq[:bs].copy_(req)
            else:
                st = torch.where(nb == CS - 1, 1, -1).to(torch.int32)
            self._step_key = key
            self._step_val = (req, nb, st)
            # int32 copies for the GDN kernels (they take int32 metadata; converting per layer cost 6 launches x 24)
            self._step_i32 = (req.int(), nb.int(), (nb + 1).to(torch.int32))
            self._idx32_src = None
        return self._step_val

    def _idx32(self, cache_indices, bs):
        # int32 state slots of this forward, converted once (cache_indices is the same tensor for every layer)
        if self._idx32_src is not cache_indices or self._idx32_bs != bs:
            self._idx32_val = cache_indices[:bs].int()
            self._idx32_src, self._idx32_bs = cache_indices, bs
        return self._idx32_val

    def decode(self, layer, fb, mixed_qkv, a, b, ssm_states, cache_indices):
        H, K, HV, V = self.H, self.K, self.HV, self.V
        bs = mixed_qkv.shape[0]
        qd, kd = layer.q_dim, layer.k_dim
        q2 = mixed_qkv[:, :qd]
        k2 = mixed_qkv[:, qd:qd + kd]
        v2 = mixed_qkv[:, qd + kd:qd + kd + layer.v_dim]
        g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)  # [1, bs, HV] fp32
        li = self.lmap[layer.layer_id]
        req, nb, st = self._step_meta(layer.layer_id, fb, bs, False)
        if _XV_DUMP:  # cross-vendor debugging aid: caches before / after this layer's decode step (xv_dump.py)
            from sglang.srt.batch_invariant_ops import xv_dump as _xd

            if _xd.active():
                ci_ = cache_indices[:bs].long()
                for nm, t in (("ai", self.ai), ("vn", self.vn), ("q", self.q), ("k", self.k), ("v", self.v), ("g", self.g),
                              ("b", self.b)):
                    if t is not None:
                        _xd.record("gdn%d.pre.%s" % (li, nm), t[li][req])
                _xd.record("gdn%d.pre.ssm" % li, ssm_states[ci_])
                _xd.record("gdn%d.in.g" % li, g)
                _xd.record("gdn%d.in.beta" % li, beta)
                o = self._decode_core(li, bs, q2, k2, v2, g, beta, req, nb, st, ssm_states, cache_indices, mixed_qkv.device)
                for nm, t in (("ai", self.ai), ("vn", self.vn)):
                    if t is not None:
                        _xd.record("gdn%d.post.%s" % (li, nm), t[li][req])
                _xd.record("gdn%d.nb" % li, nb.float())
                _xd.record("gdn%d.post.ssm" % li, ssm_states[ci_])
                _xd.record("gdn%d.out" % li, o)
                return o
        return self._decode_core(li, bs, q2, k2, v2, g, beta, req, nb, st, ssm_states, cache_indices, mixed_qkv.device)

    def _verify_as_decode(self, layer, fb, query, key, value, a, b, ssm_states, cache_indices):
        """Verify of length 1 (see _D1_DECODE): the decode step of the one (always accepted) token."""
        H, K, HV, V = self.H, self.K, self.HV, self.V
        T = query.numel() // (H * K)
        q2 = query.reshape(T, H * K)
        k2 = key.reshape(T, H * K)
        v2 = value.reshape(T, HV * V)
        g, beta = fused_gdn_gating(layer.A_log, a.reshape(T, HV), b.reshape(T, HV), layer.dt_bias)
        li = self.lmap[layer.layer_id]
        req, nb, st = self._step_meta(layer.layer_id, fb, T, True, 1)   # position = seq_lens; st as decode (nb == CS - 1)
        return self._decode_core(li, T, q2, k2, v2, g, beta, req, nb, st, ssm_states, cache_indices, query.device)

    def _decode_core(self, li, bs, q2, k2, v2, g, beta, req, nb, st, ssm_states, cache_indices, dev):
        H, K, HV, V = self.H, self.K, self.HV, self.V
        if self.direct and self.kn is not None and self.incr and self.vnc:
            from sglang.srt.layers.attention.linear import gdn_incr as GI

            xc = GI.direct_module(dev)
            if xc is not None:
                return self._decode_direct(xc, GI, li, bs, q2, k2, v2, g, beta, req, nb, st, ssm_states, cache_indices)
        if _PACK5:
            Q, Kk, Vv, G, Bt = _pack5([(self.q[li], q2, None), (self.k[li], k2, None), (self.v[li], v2, None),
                                       (self.g[li], g.view(bs, HV), None), (self.b[li], beta.view(bs, HV), None)],
                                      bs, 1, CS, req, nb, 1)
        else:
            Q = _pack(self.q[li], q2, bs, 1, CS, req, nb, 1)
            Kk = _pack(self.k[li], k2, bs, 1, CS, req, nb, 1)
            Vv = _pack(self.v[li], v2, bs, 1, CS, req, nb, 1)
            G = _pack(self.g[li], g.view(bs, HV), bs, 1, CS, req, nb, 1)
            Bt = _pack(self.b[li], beta.view(bs, HV), bs, 1, CS, req, nb, 1)
        if self.kn is not None:
            # the pack just wrote the raw row nb of self.k; its l2norm for the verify windows (row by row, same bits)
            self.kn[li][req, nb] = l2norm_fwd(k2.reshape(bs, H, K).contiguous())
        cu, ci, co = self._static(bs, 1)
        T = bs * CS
        if self.incr:
            from sglang.srt.layers.attention.linear import gdn_incr as GI

            req32, nb32, nb1 = self._step_i32
            vnk = dict(vn_cache=self.vn[li], vn_valid=self.vn_rows[li][req]) if self.vnc else {}
            o = GI.cg_chunk_fwd_incr(Q.view(1, T, H, K), Kk.view(1, T, H, K), Vv.view(1, T, HV, V), G.view(1, T, HV),
                                     Bt.view(1, T, HV), self.scale, ssm_states, self._idx32(cache_indices, bs), cu, ci, co,
                                     self.ai[li], req32, nb32, store_chunk=st, compact_out=_COMPACT_OUT, **vnk)
            if self.vnc:
                self.vn_rows[li].index_put_((req,), nb1)
            if o.dim() == 3:  # compact: [bs, HV, V], row nb of each window already in place
                return o.unsqueeze(0)
        else:
            o = cg_chunk_fwd(Q.view(1, T, H, K), Kk.view(1, T, H, K), Vv.view(1, T, HV, V), G.view(1, T, HV),
                             Bt.view(1, T, HV), self.scale, ssm_states, cache_indices[:bs], cu, ci, co, store_chunk=st)
        out = o.view(bs, CS, HV, V)[self.ar[:bs], nb]
        return out.unsqueeze(0)

    def _decode_direct(self, xc, GI, li, bs, q2, k2, v2, g, beta, req, nb, st, ssm_states, cache_indices):
        H, K, HV, V = self.H, self.K, self.HV, self.V
        G = _pack(self.g[li], g.view(bs, HV), bs, 1, CS, req, nb, 1)       # also stores row nb of g / beta
        Bt = _pack(self.b[li], beta.view(bs, HV), bs, 1, CS, req, nb, 1)
        qn = l2norm_fwd(q2.reshape(bs, H, K).contiguous())
        kn = l2norm_fwd(k2.reshape(bs, H, K).contiguous())
        qb, kb, vb, knb = self.q[li], self.k[li], self.v[li], self.kn[li]    # raw rows: verify / extend pack them
        assert q2.stride(-1) == k2.stride(-1) == v2.stride(-1) == 1
        _put_rows_kernel[(bs, 4)](q2, k2, v2, kn, q2.stride(0), k2.stride(0), v2.stride(0), H * K, qb, kb, vb, knb,
                                  qb.stride(0), qb.stride(1), vb.stride(0), vb.stride(1), req, nb, EQ=H * K, EV=HV * V,
                                  BLOCK=1024, num_warps=4)
        cu, ci, co = self._static(bs, 1)
        T = bs * CS
        gc = chunk_local_cumsum(G.view(1, T, HV), chunk_size=CS, cu_seqlens=cu, chunk_indices=ci)
        req32, nb32, nb1 = self._step_i32
        o = GI.decode_direct(xc, qn, self.kn[li], self.v[li], gc, Bt.view(1, T, HV), ssm_states,
                             self._idx32(cache_indices, bs), st if st.dtype == torch.int32 else st.int(), nb32,
                             self.scale, self.ai[li], req32, self.vn[li], self.vn_rows[li][req], req32)
        self.vn_rows[li].index_put_((req,), nb1)
        return o.unsqueeze(0)

    # ------------------------------------------------------------------ target verify (chain)
    def verify(self, layer, fb, query, key, value, a, b, ssm_states, cache_indices, inter_ssm):
        H, K, HV, V = self.H, self.K, self.HV, self.V
        D = fb.spec_info.draft_token_num
        from sglang._det_preset import validate_width
        validate_width(D, self.D)
        self._last_D = D
        if D == 1 and _D1_DECODE:
            return self._verify_as_decode(layer, fb, query, key, value, a, b, ssm_states, cache_indices)
        T = query.numel() // (H * K)
        bs = T // D
        assert inter_ssm is not None and inter_ssm.dtype == torch.float32
        if _QNORM_NEW:
            # only the draft rows' q enters any output (row r reads q_r alone), and l2norm is row by row: normalize
            # these D rows here instead of the whole packed 128-row window (same bits for the rows that are used)
            q2 = l2norm_fwd(query.reshape(T, H, K).contiguous()).view(T, H * K)
        else:
            q2 = query.reshape(T, H * K)
        k2 = key.reshape(T, H * K)
        v2 = value.reshape(T, HV * V)
        g, beta = fused_gdn_gating(layer.A_log, a.reshape(T, HV), b.reshape(T, HV), layer.dt_bias)
        li = self.lmap[layer.layer_id]
        req, nb, tr = self._step_meta(layer.layer_id, fb, bs, True, D)
        kn_new = None
        if self.kn is not None:
            kn_new = l2norm_fwd(k2.reshape(T, H, K).contiguous())
            self.vkn[li][:bs, :D] = kn_new.view(bs, D, H, K)
        W = 2 * CS
        if _PACK5 and self.kn_verify:
            # normalized k rows straight from self.kn (earlier rows) and kn_new (draft rows; also saved to vkn for the
            # commit); the raw draft rows still go to vk for the raw buffer the other paths read
            self.vk[li][:bs, :D] = k2.view(bs, D, H, K)
            Q, Kk, Vv, G, Bt = _pack5([(self.q[li], q2, self.vq[li]), (self.kn[li], kn_new.view(T, H * K), self.vkn[li]),
                                       (self.v[li], v2, self.vv[li]),
                                       (self.g[li], g.view(T, HV), self.vg[li]), (self.b[li], beta.view(T, HV), self.vb[li])],
                                      bs, D, W, req, nb, 2)
        elif _PACK5:
            Q, Kk, Vv, G, Bt = _pack5([(self.q[li], q2, self.vq[li]), (self.k[li], k2, self.vk[li]), (self.v[li], v2, self.vv[li]),
                                       (self.g[li], g.view(T, HV), self.vg[li]), (self.b[li], beta.view(T, HV), self.vb[li])],
                                      bs, D, W, req, nb, 2)
        else:
            Q = _pack(self.q[li], q2, bs, D, W, req, nb, 2, self.vq[li])
            Kk = _pack(self.k[li], k2, bs, D, W, req, nb, 2, self.vk[li])
            Vv = _pack(self.v[li], v2, bs, D, W, req, nb, 2, self.vv[li])
            G = _pack(self.g[li], g.view(T, HV), bs, D, W, req, nb, 2, self.vg[li])
            Bt = _pack(self.b[li], beta.view(T, HV), bs, D, W, req, nb, 2, self.vb[li])
        cu, ci, co = self._static(bs, 2)
        TT = bs * W
        if self.incr:
            from sglang.srt.layers.attention.linear import gdn_incr as GI

            req32, nb32, _ = self._step_i32
            if layer.layer_id == self.first_layer or getattr(self, "_vmeta_key", None) != (bs, D):
                self._vmeta = GI.verify_meta(nb32, req32, D)  # int32 index tensors (kernels only)
                self._vmeta_key = (bs, D)
            o = GI.cg_chunk_fwd_incr_verify(Q.view(1, TT, H, K), Kk.view(1, TT, H, K), Vv.view(1, TT, HV, V),
                                            G.view(1, TT, HV), Bt.view(1, TT, HV), self.scale, ssm_states,
                                            self._idx32(cache_indices, bs), cu, ci, co, self.ai[li], self.ai_s[li],
                                            req32, nb32, D,
                                            track_state=inter_ssm[:bs, 0], track_chunk_idx=tr, meta=self._vmeta,
                                            q_normed=_QNORM_NEW, k_normed=self.kn_verify,
                                            **(dict(vn_cache=self.vn[li], vn_valid=self.vn_rows[li][req]) if self.vnc else {}))
        else:
            o = cg_chunk_fwd(Q.view(1, TT, H, K), Kk.view(1, TT, H, K), Vv.view(1, TT, HV, V), G.view(1, TT, HV),
                             Bt.view(1, TT, HV), self.scale, ssm_states, cache_indices[:bs], cu, ci, co,
                             track_state=inter_ssm[:bs, 0], track_chunk_idx=tr)
        rows = nb[:, None] + self.ar[None, :D]
        out = o.view(bs, W, HV, V)[self.ar[:bs, None], rows]  # [bs, D, HV, V]
        return out.reshape(1, T, HV, V)

    def commit_verify(self, mamba_caches, state_idx, lcs, track_idx, steps_to_track, D=None):
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            _conv_multi_eligible,
            fused_conv_window_scatter_multi,
            fused_conv_window_scatter_with_mask,
            fused_mamba_state_scatter_with_mask,
        )

        bs = lcs.shape[0]
        # length of the verify being committed: passed by the active target backend (adaptive speculation swaps backends
        # per draft-step count); _last_D is only the eager-mode fallback (not updated by CUDA-graph replays)
        from sglang._det_preset import validate_width
        D = validate_width(self._last_D if D is None else D, self.D)
        if D == 1 and _D1_DECODE:
            # the verify ran as a decode step (state and chunk rows already final): only the conv windows remain
            assert track_idx is None, "mamba state tracking with a length-1 decode-style verify"
            pairs = list(zip(mamba_caches.conv, mamba_caches.intermediate_conv_window))
            if pairs:
                if _conv_multi_eligible(pairs):
                    fused_conv_window_scatter_multi(pairs, state_idx, lcs, None, None)
                else:
                    for cs_, icw in pairs:
                        fused_conv_window_scatter_with_mask(cs_, icw, state_idx, lcs)
            _STATS["verify_commits"] += 1
            return
        acc = lcs.long() + 1
        t = self.vt[:bs]
        req = self.vreq[:bs]
        nb = t % CS
        cross = (nb + acc) >= CS
        ssm = mamba_caches.temporal
        inter = mamba_caches.intermediate_ssm
        steps = torch.where(cross, 0, -1).to(lcs.dtype)
        fused_mamba_state_scatter_with_mask(ssm, inter, state_idx, steps)
        if track_idx is not None:
            assert steps_to_track is not None
            tsteps = torch.where(steps_to_track >= 0, 0, -1).to(steps_to_track.dtype)
            fused_mamba_state_scatter_with_mask(ssm, inter, track_idx, tsteps)
        pairs = list(zip(mamba_caches.conv, mamba_caches.intermediate_conv_window))
        if pairs:
            if _conv_multi_eligible(pairs):
                fused_conv_window_scatter_multi(pairs, state_idx, lcs, track_idx, steps_to_track)
            else:
                for cs_, icw in pairs:
                    fused_conv_window_scatter_with_mask(cs_, icw, state_idx, lcs)
                if track_idx is not None:
                    for cs_, icw in pairs:
                        fused_conv_window_scatter_with_mask(cs_, icw, track_idx, steps_to_track)
        # partial-chunk buffers (all layers at once)
        j = self.ar[None, :D]
        rows = nb[:, None] + j - CS * cross.long()[:, None]
        ok = (j < acc[:, None]) & (rows >= 0)
        rows = torch.where(ok, rows, torch.full_like(rows, CS))
        rq = req[:, None].expand(bs, D)
        self.q[:, rq, rows] = self.vq[:, :bs, :D]
        self.k[:, rq, rows] = self.vk[:, :bs, :D]
        if self.kn is not None:
            self.kn[:, rq, rows] = self.vkn[:, :bs, :D]
        self.v[:, rq, rows] = self.vv[:, :bs, :D]
        self.g[:, rq, rows] = self.vg[:, :bs, :D]
        self.b[:, rq, rows] = self.vb[:, :bs, :D]
        if self.vnc:
            # v_new cache: the per-row verify kernel left rows up to the last draft row of chunk 1 in it; the accepted
            # ones are now final (rows < nb + acc). Accepted tokens that crossed into the next chunk: rebuilt by the next
            # step. A verify the per-row kernels do not serve (longer than gdn_incr.ROWVER_MAX_D, or them disabled) did
            # not write the cache: mark it empty (the next step recomputes the missing rows).
            from sglang.srt.layers.attention.linear import gdn_incr as _GI

            if D <= _GI.ROWVER_MAX_D and os.environ.get("SGLANG_DET_GDN_ROWDEC", "1") == "1":
                self.vn_rows[:, req] = torch.where(cross, 0, nb + acc).to(torch.int32)[None, :]
            else:
                self.vn_rows[:, req] = 0
        if self.incr:
            # accepted tokens crossed into the next chunk: its first rows come from the verify scratch (all layers)
            cur = self.ai[:, req, :, :16, :16]
            self.ai[:, req, :, :16, :16] = torch.where(cross[None, :, None, None, None], self.ai_s[:, req, :, :16, :16], cur)
        _STATS["verify_commits"] += 1

    # ------------------------------------------------------------------ extend
    def prepare_extend(self, backend, fb):
        self.plan = None
        fm = fb.forward_mode
        if not fm.is_extend() or fm.is_target_verify():
            return
        prefix = fb.extend_prefix_lens_cpu
        ext = fb.extend_seq_lens_cpu
        if prefix is None:
            prefix = fb.extend_prefix_lens.cpu()
        if ext is None:
            ext = fb.extend_seq_lens.cpu()
        prefix = [int(x) for x in (prefix.tolist() if isinstance(prefix, torch.Tensor) else prefix)]
        ext = [int(x) for x in (ext.tolist() if isinstance(ext, torch.Tensor) else ext)]
        bs = len(ext)
        req = [int(x) for x in fb.req_pool_indices[:bs].tolist()]
        dst_new, buf_src_req, buf_src_row, buf_dst, tail_src, tail_req, tail_row = [], [], [], [], [], [], []
        cu, nchunks, store = [0], [], []
        Ls = []
        for i in range(bs):
            p, m = prefix[i], ext[i]
            nb = p % CS
            L = nb + m
            off = cu[-1]
            Ls.append(L)
            dst_new.extend(range(off + nb, off + L))
            for r in range(nb):
                buf_src_req.append(req[i])
                buf_src_row.append(r)
                buf_dst.append(off + r)
            nt = L % CS
            for r in range(nt):
                tail_src.append(off + L - nt + r)
                tail_req.append(req[i])
                tail_row.append(r)
            cu.append(off + L)
            nchunks.append((L + CS - 1) // CS)
            store.append(L // CS if L >= CS else -1)
        ci = [(i, c) for i in range(bs) for c in range(nchunks[i])]
        co = [0]
        for n in nchunks:
            co.append(co[-1] + n)
        dev = self.device

        def T(x, dt=torch.int64):
            return torch.tensor(x, dtype=dt, device=dev)

        P = ExtendPlan()
        P.bs = bs
        P.Tc = cu[-1]
        P.dst_new = T(dst_new)
        P.has_buf = len(buf_dst) > 0
        if P.has_buf:
            P.buf_src_req, P.buf_src_row, P.buf_dst = T(buf_src_req), T(buf_src_row), T(buf_dst)
        P.has_tail = len(tail_src) > 0
        if P.has_tail:
            P.tail_src, P.tail_req, P.tail_row = T(tail_src), T(tail_req), T(tail_row)
        P.n_prime = 0
        if self.incr:
            # requests whose last chunk is partial: window j holds its nt tail rows (rows 0..nt-1), zero elsewhere
            pr_req, pr_hi, pr_pos = [], [], []
            for i in range(bs):
                nt = Ls[i] % CS
                if nt:
                    j = len(pr_req)
                    pr_req.append(req[i])
                    pr_hi.append(nt - 1)
                    pr_pos.extend(j * CS + r for r in range(nt))
            P.n_prime = len(pr_req)
            if P.n_prime:
                P.pr_req, P.pr_hi, P.pr_pos = T(pr_req), T(pr_hi), T(pr_pos)
                P.pr_lo = torch.zeros_like(P.pr_hi)
        P.cu = T(cu, torch.int32)
        P.ci = T(ci, torch.int32).view(-1, 2)
        P.co = T(co, torch.int32)
        P.store = T(store, torch.int32)
        # prefix-cache tracking (absolute 64-aligned only)
        P.track_final_src_rows, P.track_final_dst, P.track_inner_rows, P.track_inner_dst = None, None, None, None
        P.track_chunk = None
        md = backend.forward_metadata
        mask_cpu = getattr(fb, "mamba_prefill_track_mask_cpu", None)
        tsl_cpu = getattr(fb, "mamba_track_seqlens_cpu", None)
        if md is not None and md.has_mamba_track_mask and mask_cpu is not None and tsl_cpu is not None:
            fin_rows, fin_dst_rows, in_rows, tchunk = [], [], [], [-1] * bs
            for i in range(bs):
                if not mask_cpu[i]:
                    continue
                p = prefix[i]
                nb = p % CS
                ptrack = p + ((int(tsl_cpu[i]) - p) // CS) * CS
                rel = ptrack - (p - nb)
                if ptrack % CS != 0 or rel <= 0 or rel > Ls[i]:
                    _STATS["track_skipped_unaligned"] += 1
                    continue
                c = rel // CS
                if c == Ls[i] // CS:
                    fin_rows.append(i)
                    _STATS["track_final"] += 1
                else:
                    in_rows.append(i)
                    tchunk[i] = c
                    _STATS["track_inner"] += 1
            if fin_rows:
                P.track_final_src_rows = T(fin_rows)
                P.track_final_dst = fb.mamba_track_indices.index_select(0, P.track_final_src_rows)
            if in_rows:
                P.track_inner_rows = T(in_rows)
                P.track_inner_dst = fb.mamba_track_indices.index_select(0, P.track_inner_rows)
                P.track_chunk = T(tchunk, torch.int32)
        self.plan = P
        _STATS["extend_calls"] += 1
        if _STATS["extend_calls"] in (1, 10, 100, 1000) or (_STATS["extend_calls"] % 5000 == 0):
            _log(f"stats {_STATS}")

    def extend(self, layer, fb, query, key, value, g, beta, ssm_states, cache_indices):
        P = self.plan
        assert P is not None, "GDN grid: extend plan missing"
        H, K, HV, V = self.H, self.K, self.HV, self.V
        li = self.lmap[layer.layer_id]
        if self.vnc:
            self.vn_rows[li].index_fill_(0, fb.req_pool_indices[:P.bs].long(), 0)
        Tn = query.numel() // (H * K)
        q = query.reshape(Tn, H, K)
        k = key.reshape(Tn, H, K)
        v = value.reshape(Tn, HV, V)
        g = g.reshape(Tn, HV)
        beta = beta.reshape(Tn, HV)
        bs = P.bs
        if P.has_buf or P.Tc != Tn:
            Tc = P.Tc
            Qc = q.new_empty(Tc, H, K)
            Kc = k.new_empty(Tc, H, K)
            Vc = v.new_empty(Tc, HV, V)
            Gc = g.new_empty(Tc, HV)
            Bc = beta.new_empty(Tc, HV)
            Qc[P.dst_new] = q
            Kc[P.dst_new] = k
            Vc[P.dst_new] = v
            Gc[P.dst_new] = g
            Bc[P.dst_new] = beta
            if P.has_buf:
                Qc[P.buf_dst] = self.q[li][P.buf_src_req, P.buf_src_row]
                Kc[P.buf_dst] = self.k[li][P.buf_src_req, P.buf_src_row]
                Vc[P.buf_dst] = self.v[li][P.buf_src_req, P.buf_src_row]
                Gc[P.buf_dst] = self.g[li][P.buf_src_req, P.buf_src_row]
                Bc[P.buf_dst] = self.b[li][P.buf_src_req, P.buf_src_row]
        else:
            Tc = Tn
            Qc, Kc, Vc, Gc, Bc = q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous()
        track_state = None
        if P.track_inner_rows is not None:
            track_state = torch.zeros(bs, HV, V, K, dtype=torch.float32, device=q.device)
        o = cg_chunk_fwd(Qc.view(1, Tc, H, K), Kc.view(1, Tc, H, K), Vc.view(1, Tc, HV, V), Gc.view(1, Tc, HV),
                         Bc.view(1, Tc, HV), self.scale, ssm_states, cache_indices[:bs], P.cu, P.ci, P.co,
                         store_chunk=P.store, track_state=track_state,
                         track_chunk_idx=(P.track_chunk if track_state is not None else None))
        if P.has_tail:
            self.q[li][P.tail_req, P.tail_row] = Qc[P.tail_src]
            self.k[li][P.tail_req, P.tail_row] = Kc[P.tail_src]
            if self.kn is not None:
                self.kn[li][P.tail_req, P.tail_row] = l2norm_fwd(Kc[P.tail_src].contiguous())
            self.v[li][P.tail_req, P.tail_row] = Vc[P.tail_src]
            self.g[li][P.tail_req, P.tail_row] = Gc[P.tail_src]
            self.b[li][P.tail_req, P.tail_row] = Bc[P.tail_src]
        if self.incr and P.n_prime:
            self._prime(li, P, Kc, Gc, Bc)
        if P.track_final_src_rows is not None:
            ssm_states[P.track_final_dst] = ssm_states[cache_indices.index_select(0, P.track_final_src_rows)]
        if track_state is not None:
            ssm_states[P.track_inner_dst] = track_state.index_select(0, P.track_inner_rows)
        if P.Tc == Tn and not P.has_buf:
            return o
        return o[:, P.dst_new]


def _prime_impl(self, li, P, Kc, Gc, Bc):
    """Fill the (I+A)^-1 row cache with rows 0..nt-1 of each request's partial last chunk (same values the stock
    pipeline computed for them: row r depends only on rows <= r of its absolute 64-chunk)."""
    from sglang.srt.layers.attention.linear import gdn_incr as GI

    n = P.n_prime
    H, K, HV = self.H, self.K, self.HV
    Kw = Kc.new_zeros(n * CS, H, K)
    Gw = Gc.new_zeros(n * CS, HV)
    Bw = Bc.new_zeros(n * CS, HV)
    Kw[P.pr_pos] = Kc[P.tail_src]
    Gw[P.pr_pos] = Gc[P.tail_src]
    Bw[P.pr_pos] = Bc[P.tail_src]
    cu, ci, co = self._static(n, 1)
    kn = l2norm_fwd(Kw.view(1, n * CS, H, K))
    gc = chunk_local_cumsum(Gw.view(1, n * CS, HV), chunk_size=CS, cu_seqlens=cu, chunk_indices=ci)
    A = kn.new_zeros(1, n * CS, HV, CS)
    GI.kkt_rows(kn, gc, Bw.view(1, n * CS, HV), A, self.ai[li], P.pr_lo, P.pr_hi, P.pr_req)


GDNDetGrid._prime = _prime_impl


def make_grid(backend, model_runner):
    """One grid per model runner: adaptive speculation builds a target attention backend per step count, and every one
    must see the same per-request chunk buffers / row caches (they carry state across steps)."""
    g = getattr(model_runner, "_xa_gdn_det_grid", None)
    if g is None:
        g = GDNDetGrid(backend, model_runner)
        model_runner._xa_gdn_det_grid = g
    return g
