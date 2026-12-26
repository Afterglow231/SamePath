"""XA-bal8 decode GEMM on AMD CDNA3 (gfx942: MI300X / MI325X) as a hand-written HIP kernel (xa_bal8_hip.hip, dec2).

Same digits, the same eight exact int8 products per 128-block, the same RN conversion (_s_to_f32), power-of-two scale,
fp32 accumulation in increasing k with separate rounding, KGRID cell rounding and tree fold, and one RN cast to bf16:
the same bits as every Triton bal8 kernel (every shape of Qwen3-8B at M 1..64 bit-equal). Only the
speed changes. Used by xa_bal8.bal8_matmul for M <= 64 on gfx942 when the weight has int8 digit planes
(SGLANG_DET_XA_WMODE=planes) and SGLANG_DET_XA_HIP=1. The kernel is compiled once with hipcc into SGLANG_DET_XA_HIP_DIR.
"""
import ctypes
import os
import threading

import torch

_ENABLED = os.environ.get("SGLANG_DET_XA_HIP", "0") == "1"
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xa_bal8_hip.hip")
_LIB = None
_LOCK = threading.Lock()
# dec2 launch code: 1000 + 100 * activation ring depth + 10 * weight ring depth + column tiles per workgroup. One column
# tile per workgroup at M <= 16 and on KGRID-cell weights (o / out_proj / down), two otherwise (Qwen3-8B
# shapes in graphs with rotated weights: o 76 -> 60 us, down 206 -> 157 us at M 64; qkv / gate_up / lm_head faster with two)
_CODE = os.environ.get("SGLANG_DET_XA_HIP_CODE")


def _code(M, cells):
    if _CODE:
        return int(_CODE)
    return 1241 if (M <= 16 or cells) else 1242


def _lib():
    global _LIB
    if _LIB is None:
        with _LOCK:
            if _LIB is None:
                from sglang._det_build import library
                flags = ["-O3", "--offload-arch=gfx942", "-ffp-contract=off", "-DBAL8_F64B", "-fPIC", "-shared"]
                so = library(_SRC, "libbal8hip.so", True, flags)
                lib = ctypes.CDLL(so)
                lib.bal8_dec6s_launch.restype = ctypes.c_int
                lib.bal8_dec6s_launch.argtypes = ([ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_long] + [ctypes.c_int] * 5
                                                  + [ctypes.c_void_p] * 3)
                lib.bal8_dec6_launch.restype = ctypes.c_int
                lib.bal8_dec6_launch.argtypes = ([ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_long] + [ctypes.c_int] * 5
                                                 + [ctypes.c_void_p] * 3)
                lib.bal8_dec2_launch.restype = ctypes.c_int
                lib.bal8_dec2_launch.argtypes = ([ctypes.c_void_p] * 9 + [ctypes.c_int] * 4 + [ctypes.c_long] + [ctypes.c_int] * 3
                                                 + [ctypes.c_void_p])
                _LIB = lib
    return _LIB


def usable(cap, M, K, en, bias, cells, stack):
    """the HIP kernel covers this call: gfx942, 1 <= M <= _MAX_M, digit planes present, no bias, K a multiple of 512 (the
    weight ring depth divides the block count), no stacked cell output"""
    return (_ENABLED and cap == (9, 4) and 1 <= M <= _MAX_M and en is not None and en.h is not None and bias is None
            and K % 512 == 0 and not stack)


_WS = {}
_ET = {}
_WS_N = 8192   # KGRID-cell weights up to this output width split their cells over workgroups
_MAX_M = 16384   # rows handled by the HIP kernel (groups of 64 rows along the grid; prefill chunks included)
_WS_M = 256      # rows covered by the workspace of the split kernels (larger M never splits)
_WS_LEN = 4 * _WS_M * _WS_N   # cell values / per-block terms (fp32 bits) of the split kernels
_CNT_LEN = 16384               # per (row group, column tile) arrival counters


def prepare(device):
    """workspace (cell values) and per-tile counters of the cell-split kernel, allocated once per device before any graph
    capture; the kernel leaves every counter at zero"""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _WS:
        _WS[idx] = (torch.zeros(_WS_LEN, device=device, dtype=torch.int32), torch.zeros(_CNT_LEN, device=device, dtype=torch.int32))
    return _WS[idx]


def _weT(en):
    """block exponents of a registered weight transposed to [NB, Npad] (kept in sync by refresh_entry)"""
    r = _ET.get(id(en))
    if r is None or r[2] is not en.e:
        NB = en.e.shape[1]; Npad = (en.N + 15) // 16 * 16
        t = torch.zeros((NB, Npad), device=en.e.device, dtype=torch.int32)
        t[:, : en.N].copy_(en.e.t())
        r = _ET[id(en)] = (t, Npad, en.e)
    return r[0], r[1]


def refresh_entry(en):
    r = _ET.get(id(en))
    if r is not None:
        r[0][:, : en.N].copy_(en.e.t())


# fastest bit-equal launch code per weight shape (N, K, KGRID cells) and decode row bucket (M <= 8, 32, 64, 256), measured
# on MI325X (every shape of the four models in graphs with rotated weights; entries only
# where the rule below is more than 3% slower). Every code computes the same digits, products, order and rounding.
_TABLE = {
    (64, 2048, 0): {8: 8221, 32: 8221, 64: 8221, 256: 16221},
    (64, 2560, 0): {8: 10221, 32: 10221, 64: 10221, 256: 16221},
    (96, 5120, 0): {8: 10221, 32: 10241, 64: 10221, 256: 10221},
    (1024, 2048, 0): {8: 8221, 32: 16221, 64: 16221, 256: 16221},
    (2048, 512, 4): {8: 16221, 32: 16221, 64: 16221, 256: 16221},
    (2048, 4096, 4): {8: 1221, 32: 1221, 64: 1221, 256: 221},
    (2560, 4096, 4): {8: 1221, 32: 1221, 64: 1221, 256: 221},
    (2560, 9216, 4): {8: 1221, 32: 1221, 64: 1221},
    (4096, 4096, 4): {8: 1221, 32: 1221, 256: 16222},
    (4096, 12288, 4): {8: 1221, 256: 16222},
    (5120, 6144, 4): {8: 1221, 32: 1221, 64: 1221, 256: 16122},
    (5120, 17408, 4): {8: 1221, 32: 1221, 64: 1221},
    (6144, 4096, 0): {32: 221, 64: 16221, 256: 16122},
    (9216, 2048, 0): {8: 16221, 32: 16221, 64: 221, 256: 16122},
    (10240, 2560, 0): {8: 221, 32: 16221, 64: 16221, 256: 16122},
    (12288, 2048, 0): {8: 221, 32: 16221, 64: 221, 256: 16122},
    (12288, 2560, 0): {8: 221, 32: 16221, 64: 221, 256: 16122},
    (14336, 5120, 0): {8: 221, 32: 16221, 64: 221, 256: 16122},
    (18432, 2560, 0): {8: 221},
    (151936, 4096, 0): {8: 16221},
    (248320, 2560, 0): {8: 16221},
    (248320, 5120, 0): {8: 16221},
}


def _fits(code, M, N, NB, cells):
    """the launcher accepts code for this call and its workspace / counters fit"""
    c = code % 16000
    split, PG, ct = c // 1000, (c // 10) % 10, c % 10
    rg = (M + 63) // 64 if M > 64 else 1
    tiles = rg * ((N + 16 * ct - 1) // (16 * ct))
    if split >= 2:   # split-K terms (dec6 only): NB per-block terms per output in the workspace
        return code < 16000 and NB % split == 0 and (NB // split) % PG == 0 and NB * M * N <= _WS_LEN and tiles <= _CNT_LEN
    if split == 1 and cells:
        return (NB // cells) % PG == 0 and N <= _WS_N and cells * M * N <= _WS_LEN and tiles <= _CNT_LEN
    return NB % PG == 0


def _code6(M, N, NB, cells):
    if M > 256:   # prefill chunks: dec6s, 2 column tiles, 2-deep weight ring, no split (MI325X, M 1024-8192: 1.15-1.9x over the
        return 16122   # Triton pre2 kernel on every shape of the four models, same bits)
    t = _TABLE.get((N, NB * 128, cells))
    if t is not None:
        c = t.get(8 if M <= 8 else 32 if M <= 32 else 64 if M <= 64 else 256)
        if c is not None and _fits(c, M, N, NB, cells):
            return c
    return _code6_rule(M, N, NB, cells)


def _code6_rule(M, N, NB, cells):
    """dec6 launch code: 1000 * split + 100 * activation ring depth + 10 * weight ring depth + column tiles per workgroup
    (Qwen3-8B shapes in graphs with rotated weights, all bit-equal: o / down split over their four cells
    60 -> 35 / 155 -> 76 us at M 64; qkv / gate_up / lm_head 2 column tiles, 2-deep rings; one tile at M <= 16)"""
    rg = (M + 63) // 64 if M > 64 else 1
    if cells and N <= _WS_N and (NB // cells) % 2 == 0 and cells * M * N <= _WS_LEN and rg * ((N + 31) // 32) <= _CNT_LEN:
        return 1222
    if N >= 16384:   # wide projections (gate_up, lm_head): one LDS slot, 3 workgroups per CU (dec6s; 8B gate_up 157 -> 130 us)
        return 16222 if M <= 16 else 16122
    if M <= 16 and NB % 4 == 0:
        return 241
    return 222


def gemm6(xp, xeT, en, y, M, N, K, NB, Mpad, cells, tree):
    """y [M, N] (bf16) = bal8 product of the packed activation (xa_bal8._bal_slice_pack_kernel) and the planes of en"""
    ws, cnt = prepare(y.device)
    weT, Npad = _weT(en)
    cell = NB // cells if cells else 0
    code = _code6(M, N, NB, cells)
    fn = _lib().bal8_dec6s_launch if code >= 16000 else _lib().bal8_dec6_launch
    rc = fn(xp.data_ptr(), xeT.data_ptr(), en.h.data_ptr(), en.m.data_ptr(), en.l.data_ptr(), weT.data_ptr(),
                                 y.data_ptr(), M, N, K, NB, y.stride(0), cell, 1 if tree else 0, Mpad, Npad, code % 16000,
                                 ctypes.c_void_p(ws.data_ptr()), ctypes.c_void_p(cnt.data_ptr()),
                                 ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError(f"xa_hip: bal8_dec6_launch returned {rc} (M {M}, N {N}, K {K})")


def gemm(xh, xm, xl, xe, en, y, M, N, K, NB, cells, tree):
    """y [M, N] (bf16, row stride y.stride(0)) = bal8 product of the sliced activation and the registered planes of en"""
    cell = NB // cells if cells else 0
    rc = _lib().bal8_dec2_launch(xh.data_ptr(), xm.data_ptr(), xl.data_ptr(), xe.data_ptr(), en.h.data_ptr(), en.m.data_ptr(),
                                 en.l.data_ptr(), en.e.data_ptr(), y.data_ptr(), M, N, K, NB, y.stride(0), cell, 1 if tree else 0,
                                 _code(M, cells) % 1000, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError(f"xa_hip: bal8_dec2_launch returned {rc} (M {M}, N {N}, K {K})")
