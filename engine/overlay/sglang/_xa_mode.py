"""Architecture-independent mode for every Triton tl.dot on floating-point inputs (SGLANG_DET_XA_DOT=1).

Floating-point tensor-core MMAs round differently on Ampere/Ada and Hopper/Blackwell (8 vs 16 products per fused add,
1 vs 2 extra alignment bits), and differently again on AMD. With this switch every tl.dot whose inputs are fp16 / bf16
/ fp32 is compiled as fp32 IEEE FMAs on CUDA cores (inputs upcast to fp32, products exact for 16-bit inputs, k in
increasing order), so the bits do not depend on the GPU. int8 dots (XA21) keep the tensor cores. Triton's compile
cache does not key on this patch, so the switch moves TRITON_CACHE_DIR to a separate subdirectory.

Datacenter Blackwell (sm_100 / sm_103): Triton 3.7 lowers an fp32 "ieee" dot of >= 64 rows whose operands were loaded
as 16-bit data to tcgen05 kind::tf32 MMAs (products exact for bf16 inputs, but the tensor-core accumulation is not the
k-ordered FMA chain), so B200 gave different bits than H100 / MI325X. There every such
dot is issued as a batched dot of row blocks of XA_DOT_ROWS rows ([M, K] -> [M/R, R, K]; Triton keeps blocks of <= 32
rows on FMAs). Each output element is still the same k-ordered FMA chain, so the bits equal the sm_90 / CDNA3 ones.
SGLANG_DET_XA_DOT_ROWS: auto (default: 32 on compute capability 10.x, else off) | 0 (off) | R (force R rows)."""
import os

_installed = False


def _split_rows():
    """Row-block size for XA dots on this host's GPUs (see the module docstring), decided without initializing CUDA."""
    v = os.environ.get("SGLANG_DET_XA_DOT_ROWS", "auto")
    if v != "auto":
        return int(v)
    try:
        import pynvml

        pynvml.nvmlInit()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        idx = int(vis) if vis.isdigit() else 0
        major, _ = pynvml.nvmlDeviceGetCudaComputeCapability(pynvml.nvmlDeviceGetHandleByIndex(idx))
        return 32 if major == 10 else 0
    except Exception:  # no NVIDIA driver (AMD, CPU): keep the plain FMA dot
        return 0


def install():
    global _installed
    if _installed or os.environ.get("SGLANG_DET_XA_DOT", "0") != "1":
        return
    rows = _split_rows()
    sub = "xa_dot" if not rows else f"xa_dot_r{rows}_v2"   # bump the suffix whenever the row-block rewrite changes
    base = os.environ.get("TRITON_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".triton", "cache")
    if not base.rstrip("/").endswith(sub):
        os.environ["TRITON_CACHE_DIR"] = os.path.join(base, sub)
    import triton.language as tl
    from triton.language.semantic import TritonSemantic

    orig = TritonSemantic.dot
    floats = (tl.float16, tl.bfloat16, tl.float32)
    _int = lambda x: int(getattr(x, "value", x))

    def fma_dot(self, lhs, rhs, acc, max_num_imprecise_acc):
        """fp32 IEEE dot; on sm_100 as row blocks of `rows` (same k-ordered FMA chain per output element)."""
        if rows and len(lhs.shape) == 2:
            M, K, N = _int(lhs.shape[0]), _int(lhs.shape[1]), _int(rhs.shape[1])
            if M >= 64 and M % rows == 0:
                B = M // rows
                lhs3 = self.reshape(lhs, [B, rows, K], False)
                rhs3 = self.broadcast_impl_shape(self.expand_dims(rhs, 0), [B, K, N])
                acc3 = None if acc is None else self.reshape(acc, [B, rows, N], False)
                res3 = orig(self, lhs3, rhs3, acc3, "ieee", max_num_imprecise_acc, tl.float32)
                res = self.reshape(res3, [M, N], False)
                if acc is None:   # see add() below
                    res._xa_split = (lhs3, rhs3, B, N, max_num_imprecise_acc)
                return res
        res = orig(self, lhs, rhs, acc, "ieee", max_num_imprecise_acc, tl.float32)
        if rows:
            res._xa_plain = True  # a dot Triton's own CombineDotAddPattern sees
        return res

    # Triton's CombineDotAddPattern<AddFOp> rewrites addf(x, dot(a, b, 0)) into dot(a, b, x) (the dot on the right is
    # tried first, then the one on the left; the dot must have a zero accumulator and one use), so `acc += tl.dot(a, b)`
    # is one FMA chain that starts from acc. The reshape around a row-block dot hides the dot from that pattern, so
    # add() redoes the same rewrite for row-block dot results: the dot is re-issued with the other operand as its
    # accumulator (the first issue becomes dead code). Only active when row blocks are (sm_100).
    orig_add = TritonSemantic.add

    def add(self, input, other, sanitize_overflow):
        if rows and (getattr(input, "_xa_split", None) is not None or getattr(other, "_xa_split", None) is not None):
            # the add Triton's pattern sees is the one after type promotion / broadcasting
            a2, b2 = self.binary_op_type_checking_impl(input, other, True, True)
            for d0, d, x in ((other, b2, a2), (input, a2, b2)):
                meta = getattr(d0, "_xa_split", None)
                if meta is None:
                    if d0 is other and getattr(d0, "_xa_plain", False):
                        break   # the right operand is a plain dot: Triton's own pattern handles (or rejects) it
                    continue
                if d is d0 and x.dtype == tl.float32 and [_int(s) for s in x.shape] == [_int(s) for s in d.shape]:
                    lhs3, rhs3, B, N, mnia = meta
                    M = _int(d.shape[0])
                    res3 = orig(self, lhs3, rhs3, self.reshape(x, [B, M // B, N], False), "ieee", mnia, tl.float32)
                    return self.reshape(res3, [M, N], False)
                break
        return orig_add(self, input, other, sanitize_overflow)

    TritonSemantic.add = add

    def dot(self, lhs, rhs, acc, input_precision, max_num_imprecise_acc, out_dtype):
        if lhs.dtype in floats and rhs.dtype in floats:
            lhs = self.cast(lhs, tl.float32); rhs = self.cast(rhs, tl.float32)
            want = acc.dtype if acc is not None else out_dtype
            if acc is not None and acc.dtype != tl.float32:
                acc = self.cast(acc, tl.float32)
            res = fma_dot(self, lhs, rhs, acc, max_num_imprecise_acc)
            return res if want == tl.float32 else self.cast(res, want)
        return orig(self, lhs, rhs, acc, input_precision, max_num_imprecise_acc, out_dtype)

    TritonSemantic.dot = dot

    # FMA dots stage more data in shared memory than MMA dots; on 99 KB parts (Ampere GA10x, sm_120) some launches no
    # longer fit. Retry any kernel launch with fewer pipeline stages (execution only: tiles and k order unchanged).
    from triton.runtime.errors import OutOfResources
    from triton.runtime.jit import JITFunction

    orig_run = JITFunction.run

    def run(self, *args, grid, warmup, **kwargs):
        try:
            return orig_run(self, *args, grid=grid, warmup=warmup, **dict(kwargs))
        except OutOfResources:
            st = kwargs.get("num_stages") or 3
            while st > 1:
                st -= 1
                try:
                    return orig_run(self, *args, grid=grid, warmup=warmup, **dict(kwargs, num_stages=st))
                except OutOfResources:
                    continue
            raise

    JITFunction.run = run
    _installed = True
