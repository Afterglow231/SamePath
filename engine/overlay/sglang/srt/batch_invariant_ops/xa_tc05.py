"""xa_tc05.py : bal8 GEMM on Blackwell (sm_100) tensor cores, tcgen05.mma kind::i8 (CuTe DSL), for xa_bal8.bal8_matmul.
Bit-identical to xa_bal8._bal_pre2_kernel (CELL 0, no STACK): the tensor cores only form the exact int32 sums of each
128-K block; the fp32 sequence per element is the Triton kernel's (details below). Tests:
(39/39 cases equal to _bal_pre2_kernel, 23/23 to bal8_matmul; every config
bit-checked on every weight copy before timing). Imported only on cap (10, 0) when SGLANG_DET_XA_TC05 is on.

D[i, j] = sum over 128-K blocks b (in K order) of RN32(S_b[i, j]) * 2^(ea[i, b] + eb[j, b] - 42), with
  S_b = (T_hi << 24) + (T_lo << 8),  T_hi = (P_hh << 8) + P_hm + P_mh,  T_lo = ((P_hl + P_mm + P_lh) << 8) + P_ml + P_lm,
  P_xy = exact int32 sum over the block of A-plane x times B-plane y.
A rows are i (Ra rows), B rows are j (Rb rows); both operands K-major int8 digit planes (h, m, l) plus int32 block exponents
[R, NB]. y[i, j] is written through an arbitrary (Ra, Rb) strided view, so decode passes the weights as A (MMA M = 128)
and the tokens as B (tile N = 8..256), with y.t() as the output view.

One CTA per 128 x BN output tile, warp-specialised:
  warps 0-3  epilogue: per K block, tcgen05.ld the four int32 accumulators of one TMEM stage, fold them exactly
             (inline PTX: mad.lo.s32, then _s_to_f32 or the int64 path, mul.rn.f32, add.rn.f32: no FMA contraction),
             release the stage; fp32 accumulators stay in registers for the whole K loop.
  warp 4     TMA: the six digit-plane tiles of one 128-K block per pipeline stage.
  warp 5     MMA: per block, 8 products x 4 k-steps of 32 into 4 TMEM accumulators
             (A1 = hh, A2 = hm + mh, A3 = hl + mm + lh, A4 = ml + lm), then commit.
Integer sums are exact and the per-element fp32 sequence (one RN of the exact S, exact power-of-two scale, one add per
block in K order, then bias, then one RN to the output dtype) is the Triton kernel's, so the bits match by construction.
"""
import torch
from cuda.bindings import driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.runtime import from_dlpack

# same value through xa_bal8._s_to_f32 (32-bit ops only; Triton's own path on non-H100), scale bits passed in
_STEP_ASM_S2F = """{
.reg .b32 bthi, btlo, bc0, bH, bt, bH1, bL, bh1, blb;
.reg .f32 bh1f, blf, bu, bsf, bscf, bp;
mad.lo.s32 bthi, $2, 256, $3;
mad.lo.s32 btlo, $4, 256, $5;
and.b32 bc0, btlo, 65535;
shr.s32 bt, btlo, 16;
add.s32 bH, bthi, bt;
shr.s32 bH1, bH, 7;
and.b32 bL, bH, 127;
shl.b32 bL, bL, 16;
or.b32 bL, bL, bc0;
add.s32 bh1, bH1, 1262485504;
mov.b32 bh1f, bh1;
sub.rn.f32 bh1f, bh1f, 0f4B400000;
or.b32 blb, bL, 1258291200;
mov.b32 blf, blb;
sub.rn.f32 blf, blf, 0f4B000000;
fma.rn.f32 bu, bh1f, 0f4B000000, blf;
mul.rn.f32 bsf, bu, 0f43800000;
mov.b32 bscf, $6;
mul.rn.f32 bp, bsf, bscf;
add.rn.f32 $0, $1, bp;
}"""

# int64 variant with scale bits passed in
_STEP_ASM_C64B = """{
.reg .b32 bthi, btlo;
.reg .b64 bs, bt;
.reg .f32 bsf, bscf, bp;
mad.lo.s32 bthi, $2, 256, $3;
mad.lo.s32 btlo, $4, 256, $5;
cvt.s64.s32 bs, bthi;
shl.b64 bs, bs, 24;
cvt.s64.s32 bt, btlo;
shl.b64 bt, bt, 8;
add.s64 bs, bs, bt;
cvt.rn.f32.s64 bsf, bs;
mov.b32 bscf, $6;
mul.rn.f32 bp, bsf, bscf;
add.rn.f32 $0, $1, bp;
}"""


@dsl_user_op
def bal_step2(acc, a1, a2, a3, a4, scb, c64: bool = False, *, loc=None, ip=None):
    """scb = bit pattern of the scale, ((ea + eb - 42) + 127) << 23 as int32 (== ((ea + 85) << 23) + (eb << 23) mod 2^32)"""
    vals = [Float32(acc).ir_value(loc=loc, ip=ip)] + [Int32(v).ir_value(loc=loc, ip=ip) for v in (a1, a2, a3, a4, scb)]
    r = llvm.inline_asm(T.f32(), vals, _STEP_ASM_C64B if c64 else _STEP_ASM_S2F, "=f,f,r,r,r,r,r",
                        has_side_effects=False, asm_dialect=0, loc=loc, ip=ip)
    return Float32(r)


@dsl_user_op
def add_rn(a, b, *, loc=None, ip=None):
    r = llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                        "add.rn.f32 $0, $1, $2;", "=f,f,f", has_side_effects=False, asm_dialect=0, loc=loc, ip=ip)
    return Float32(r)


# (accumulator, A plane, B plane) in issue order; the first product of each accumulator overwrites it
_SCHED = ((0, 0, 0), (1, 0, 1), (1, 1, 0), (2, 0, 2), (2, 1, 1), (2, 2, 0), (3, 1, 2), (3, 2, 1))


class Bal8Tc05:
    def __init__(self, bn: int = 64, ab_stages: int = 3, acc_stages: int = 2, epi_n: int = 16,
                 has_bias: bool = False, bias_on_a: bool = True, epi_wg: int = 1, c64: bool = False):
        assert bn in (8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256), bn
        self.bm, self.bn, self.bk = 128, bn, 128
        self.ab_stages, self.acc_stages = ab_stages, acc_stages
        self.epi_n = min(epi_n, bn)
        self.epi_wg = epi_wg
        assert bn % (self.epi_n * epi_wg) == 0, (bn, epi_n, epi_wg)
        self.has_bias, self.bias_on_a, self.c64 = has_bias, bias_on_a, c64
        cols = 4 * bn * acc_stages
        self.tmem_cols = max(32, 1 << (cols - 1).bit_length())
        assert self.tmem_cols <= 512, f"TMEM: 4 x {bn} x {acc_stages} columns > 512"
        self.mma_tiler = (self.bm, self.bn, self.bk)
        self.n_epi = 128 * epi_wg              # epilogue threads: warpgroup g handles column chunks [g::epi_wg]
        self.tma_warp = 4 * epi_wg
        self.mma_warp = 4 * epi_wg + 1
        self.threads = self.n_epi + 64

    @cute.jit
    def __call__(self, ah: cute.Tensor, am: cute.Tensor, al: cute.Tensor, ea: cute.Tensor,
                 bh: cute.Tensor, bm: cute.Tensor, bl: cute.Tensor, eb: cute.Tensor,
                 y: cute.Tensor, bias: cute.Tensor, stream: cuda.CUstream):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            cutlass.Int8, cutlass.Int8, OperandMajorMode.K, OperandMajorMode.K, Int32,
            tcgen05.CtaGroup.ONE, self.mma_tiler[:2])
        nst = 3 * self.ab_stages
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, nst)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, cutlass.Int8, nst)
        a_one = cute.select(a_smem_layout, mode=[0, 1, 2])
        b_one = cute.select(b_smem_layout, mode=[0, 1, 2])
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_ah, t_ah = cute.nvgpu.make_tiled_tma_atom_A(op, ah, a_one, self.mma_tiler, tiled_mma)
        tma_am, t_am = cute.nvgpu.make_tiled_tma_atom_A(op, am, a_one, self.mma_tiler, tiled_mma)
        tma_al, t_al = cute.nvgpu.make_tiled_tma_atom_A(op, al, a_one, self.mma_tiler, tiled_mma)
        tma_bh, t_bh = cute.nvgpu.make_tiled_tma_atom_B(op, bh, b_one, self.mma_tiler, tiled_mma)
        tma_bm, t_bm = cute.nvgpu.make_tiled_tma_atom_B(op, bm, b_one, self.mma_tiler, tiled_mma)
        tma_bl, t_bl = cute.nvgpu.make_tiled_tma_atom_B(op, bl, b_one, self.mma_tiler, tiled_mma)
        tx = 3 * (cute.size_in_bytes(cutlass.Int8, a_one) + cute.size_in_bytes(cutlass.Int8, b_one))

        ab_st, acc_st, bn = self.ab_stages, self.acc_stages, self.bn

        @cute.struct
        class Storage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, ab_st * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, acc_st * 2]
            tmem_buf: Int32
            eb_s: cute.struct.Align[cute.struct.MemRange[Int32, 2 * bn], 16]

        self.storage = Storage
        # B tiles fastest: the CTAs that share an A tile (decode: the same weight rows) run side by side (L2 reuse)
        grid = (cute.ceil_div(cute.size(bh, mode=[0]), self.bn), cute.ceil_div(cute.size(ah, mode=[0]), self.bm), 1)
        self.kernel(tiled_mma, tma_ah, t_ah, tma_am, t_am, tma_al, t_al, tma_bh, t_bh, tma_bm, t_bm, tma_bl, t_bl,
                    ea, eb, y, bias, a_smem_layout, b_smem_layout, tx).launch(
            grid=grid, block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma,
               tma_ah: cute.CopyAtom, mAh: cute.Tensor, tma_am: cute.CopyAtom, mAm: cute.Tensor,
               tma_al: cute.CopyAtom, mAl: cute.Tensor,
               tma_bh: cute.CopyAtom, mBh: cute.Tensor, tma_bm: cute.CopyAtom, mBm: cute.Tensor,
               tma_bl: cute.CopyAtom, mBl: cute.Tensor,
               mEA: cute.Tensor, mEB: cute.Tensor, mY: cute.Tensor, mBias: cute.Tensor,
               a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout, tx: cutlass.Constexpr):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, bidy, _ = cute.arch.block_idx()
        coord = (bidy, bidx, None)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.storage)
        sA = smem.allocate_tensor(element_type=cutlass.Int8, layout=a_smem_layout.outer, byte_alignment=128,
                                  swizzle=a_smem_layout.inner)
        sB = smem.allocate_tensor(element_type=cutlass.Int8, layout=b_smem_layout.outer, byte_alignment=128,
                                  swizzle=b_smem_layout.inner)
        sEB = storage.eb_s.get_tensor(cute.make_layout((self.bn, 2)))

        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=self.threads)
        tmem = utils.TmemAllocator(storage.tmem_buf.ptr, barrier_for_retrieve=tmem_bar)
        tmem.allocate(self.tmem_cols)

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_ah)
            cpasync.prefetch_descriptor(tma_am)
            cpasync.prefetch_descriptor(tma_al)
            cpasync.prefetch_descriptor(tma_bh)
            cpasync.prefetch_descriptor(tma_bm)
            cpasync.prefetch_descriptor(tma_bl)

        ab_prod, ab_cons = pipeline.PipelineTmaUmma.create(
            num_stages=self.ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=tx, barrier_storage=storage.ab_mbar.data_ptr()).make_participants()
        acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.n_epi),
            barrier_storage=storage.acc_mbar.data_ptr()).make_participants()

        # global tiles: (bM, bK, RestK) / (bN, bK, RestK)
        thr_mma = tiled_mma.get_slice(0)
        gAh = cute.local_tile(mAh, self.mma_tiler, coord, proj=(1, None, 1))
        gAm = cute.local_tile(mAm, self.mma_tiler, coord, proj=(1, None, 1))
        gAl = cute.local_tile(mAl, self.mma_tiler, coord, proj=(1, None, 1))
        gBh = cute.local_tile(mBh, self.mma_tiler, coord, proj=(None, 1, 1))
        gBm = cute.local_tile(mBm, self.mma_tiler, coord, proj=(None, 1, 1))
        gBl = cute.local_tile(mBl, self.mma_tiler, coord, proj=(None, 1, 1))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        sA_g = cute.group_modes(sA, 0, 3)
        sB_g = cute.group_modes(sB, 0, 3)
        tAsA, tAgAh = cpasync.tma_partition(tma_ah, 0, cute.make_layout(1), sA_g, cute.group_modes(thr_mma.partition_A(gAh), 0, 3))
        _, tAgAm = cpasync.tma_partition(tma_am, 0, cute.make_layout(1), sA_g, cute.group_modes(thr_mma.partition_A(gAm), 0, 3))
        _, tAgAl = cpasync.tma_partition(tma_al, 0, cute.make_layout(1), sA_g, cute.group_modes(thr_mma.partition_A(gAl), 0, 3))
        tBsB, tBgBh = cpasync.tma_partition(tma_bh, 0, cute.make_layout(1), sB_g, cute.group_modes(thr_mma.partition_B(gBh), 0, 3))
        _, tBgBm = cpasync.tma_partition(tma_bm, 0, cute.make_layout(1), sB_g, cute.group_modes(thr_mma.partition_B(gBm), 0, 3))
        _, tBgBl = cpasync.tma_partition(tma_bl, 0, cute.make_layout(1), sB_g, cute.group_modes(thr_mma.partition_B(gBl), 0, 3))

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 4 * self.acc_stages))

        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Int32)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

        nkb = cute.size(gAh, mode=[2])

        # ------------------------------------------------------------------ TMA producer
        if warp_idx == self.tma_warp:
            for kb in cutlass.range(nkb, unroll=1):
                h = ab_prod.acquire_and_advance()
                s3 = h.index * 3
                cute.copy(tma_ah, tAgAh[(None, kb)], tAsA[(None, s3 + 0)], tma_bar_ptr=h.barrier)
                cute.copy(tma_am, tAgAm[(None, kb)], tAsA[(None, s3 + 1)], tma_bar_ptr=h.barrier)
                cute.copy(tma_al, tAgAl[(None, kb)], tAsA[(None, s3 + 2)], tma_bar_ptr=h.barrier)
                cute.copy(tma_bh, tBgBh[(None, kb)], tBsB[(None, s3 + 0)], tma_bar_ptr=h.barrier)
                cute.copy(tma_bm, tBgBm[(None, kb)], tBsB[(None, s3 + 1)], tma_bar_ptr=h.barrier)
                cute.copy(tma_bl, tBgBl[(None, kb)], tBsB[(None, s3 + 2)], tma_bar_ptr=h.barrier)

        # ------------------------------------------------------------------ MMA issuer
        if warp_idx == self.mma_warp:
            nk = cute.size(tCrA, mode=[2])
            for kb in cutlass.range(nkb, unroll=1):
                acc_h = acc_prod.acquire_and_advance()
                ab_h = ab_cons.wait_and_advance()
                s3 = ab_h.index * 3
                a4 = acc_h.index * 4
                for t in cutlass.range_constexpr(len(_SCHED)):
                    q, pa, pb = _SCHED[t]
                    if cutlass.const_expr(t == 0 or _SCHED[t - 1][0] != q):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    acc_q = tCtAcc[(None, None, None, a4 + q)]
                    for k in cutlass.range_constexpr(nk):
                        cute.gemm(tiled_mma, acc_q, tCrA[(None, None, k, s3 + pa)], tCrB[(None, None, k, s3 + pb)], acc_q)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                ab_h.release()
                acc_h.commit()

        # ------------------------------------------------------------------ epilogue
        tmem.relinquish_alloc_permit()
        if warp_idx < self.tma_warp:
            etid = tidx % 128
            wg = (tidx // 128) * (self.epi_wg - 1)      # 0 for one epilogue warpgroup (folded)
            epi_tile = (self.bm, self.epi_n)
            atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.epi_n)), Int32)
            tAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, None)], epi_tile)   # (BM, EPI_N, 1, NCH, 4*ST)
            t2r = tcgen05.make_tmem_copy(atom, tAcc_epi[(None, None, 0, 0, 0)])
            thr = t2r.get_slice(etid)
            tTR_t = thr.partition_S(tAcc_epi)                                            # (T2R, T2R_M, T2R_N, 1, NCH, 4*ST)
            cC = cute.make_identity_tensor((self.bm, self.bn))
            tTR_c = thr.partition_D(cute.flat_divide(cC, epi_tile))                      # (T2R, T2R_M, T2R_N, 1, NCH)
            nch = self.bn // self.epi_n
            ncw = nch // self.epi_wg                                                     # chunks per warpgroup
            frag_shape = tTR_c[(None, None, None, 0, 0)].shape
            nfrag = cute.size(frag_shape)
            r1 = cute.make_rmem_tensor(frag_shape, Int32)
            r2 = cute.make_rmem_tensor(frag_shape, Int32)
            r3 = cute.make_rmem_tensor(frag_shape, Int32)
            r4 = cute.make_rmem_tensor(frag_shape, Int32)
            reb = cute.make_rmem_tensor((self.epi_n,), Int32)
            accf = cute.make_rmem_tensor((nfrag * ncw,), Float32)
            accf.fill(0.0)
            Ra = cute.size(mY, mode=[0])
            Rb = cute.size(mY, mode=[1])
            m0 = bidy * self.bm
            n0 = bidx * self.bn
            row = m0 + tTR_c[(None, None, None, 0, 0)][0][0]
            row_c = cutlass.min(row, Ra - 1)
            n0c = cutlass.min(n0 + tidx, Rb - 1)
            for kb in cutlass.range(nkb, unroll=1):
                buf = kb % 2
                # block exponents of the B rows of this tile, pre-shifted into the float exponent field, through smem
                if tidx < self.bn:
                    sEB[tidx, buf] = mEB[n0c, kb] << 23
                ea_s = (mEA[row_c, kb] + 85) << 23
                cute.arch.barrier(barrier_id=3, number_of_threads=self.n_epi)
                h = acc_cons.wait_and_advance()
                a4 = h.index * 4
                for cw in cutlass.range_constexpr(ncw):
                    c = cw * self.epi_wg + wg
                    cute.copy(t2r, tTR_t[(None, None, None, 0, c, a4 + 0)], r1)
                    cute.copy(t2r, tTR_t[(None, None, None, 0, c, a4 + 1)], r2)
                    cute.copy(t2r, tTR_t[(None, None, None, 0, c, a4 + 2)], r3)
                    cute.copy(t2r, tTR_t[(None, None, None, 0, c, a4 + 3)], r4)
                    cute.autovec_copy(cute.local_tile(sEB[(None, buf)], (self.epi_n,), (c,)), reb)
                    cute.arch.fence_view_async_tmem_load()
                    for e in cutlass.range_constexpr(nfrag):
                        accf[cw * nfrag + e] = bal_step2(accf[cw * nfrag + e], r1[e], r2[e], r3[e], r4[e], ea_s + reb[e],
                                                         self.c64)
                h.release()
            # store
            i_ok = row < Ra
            b_a = Float32(0.0)
            if cutlass.const_expr(self.has_bias and self.bias_on_a):
                b_a = mBias[row_c].to(Float32)
            for cw in cutlass.range_constexpr(ncw):
                c = cw * self.epi_wg + wg
                for e in cutlass.range_constexpr(nfrag):
                    col = n0 + c * self.epi_n + e
                    v = accf[cw * nfrag + e]
                    if cutlass.const_expr(self.has_bias):
                        if cutlass.const_expr(self.bias_on_a):
                            v = add_rn(v, b_a)
                        else:
                            v = add_rn(v, mBias[cutlass.min(col, Rb - 1)].to(Float32))
                    if i_ok:
                        if col < Rb:
                            mY[row, col] = v.to(mY.element_type)
            # all epilogue warps done with TMEM -> free
            cute.arch.barrier(barrier_id=2, number_of_threads=self.n_epi)
            tmem.free(tmem_ptr)


# ---------------------------------------------------------------- host side
_C = {}         # static config -> compiled kernel (shapes and strides are dynamic)
_ZERO = {}      # device -> fp32 [1] placeholder bias


def _t(x, lead):
    return from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=lead)


def aligned(*ts):
    """TMA needs 16-byte aligned bases and row strides (K % 16 == 0 is checked by the caller)"""
    return all(t.data_ptr() % 16 == 0 for t in ts)


def gemm(xh, xm, xl, xe, en, y, bias, cfg):
    """y [M, N] (bf16) = bal8(x planes [M, K], weight planes of registry entry en [N, K]) (+ bias [N]).
    Weights are the MMA A operand (128 weight rows per CTA), tokens the B operand (cfg[0] tokens per CTA); y is written
    through y.t(). cfg = (bn, acc_stages, ab_stages, epi_wg, c64): speed only."""
    bn, acs, abs_, wg, c64 = cfg
    yt = y.t()
    has_bias = bias is not None
    if not has_bias:
        if y.device not in _ZERO:
            _ZERO[y.device] = torch.zeros(1, device=y.device, dtype=torch.float32)
        bias = _ZERO[y.device]
    key = (bn, abs_, acs, wg, bool(c64), has_bias, y.dtype, bias.dtype)
    args = [_t(en.h, 1), _t(en.m, 1), _t(en.l, 1), _t(en.e, 1), _t(xh, 1), _t(xm, 1), _t(xl, 1), _t(xe, 1), _t(yt, 0),
            from_dlpack(bias, assumed_align=2).mark_layout_dynamic()]
    st = cuda.CUstream(torch.cuda.current_stream(y.device).cuda_stream)
    f = _C.get(key)
    if f is None:
        k = Bal8Tc05(bn=bn, ab_stages=abs_, acc_stages=acs, epi_n=16, has_bias=has_bias, bias_on_a=True, epi_wg=wg, c64=bool(c64))
        f = _C[key] = cute.compile(k, *args, st)
    f(*args, st)
    return y
