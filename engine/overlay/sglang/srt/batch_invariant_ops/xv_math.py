"""xv_math.py: vendor-independent fp32 math for the cross-vendor variant (SGLANG_DET_XV=1).

Hardware transcendental instructions differ between GPU vendors (NVIDIA ex2.approx / rsqrt.approx / MUFU vs AMD v_exp_f32 /
v_rsq_f32), and so do the trees Triton uses for in-block reductions (32-lane warps vs 64-lane wavefronts). Every function here
uses only operations IEEE 754 pins down bit for bit on any GPU -- fp32 add, multiply and explicit fused multiply-add (tl.fma),
floor, integer arithmetic, bit casts, comparisons, max / min -- in a fixed order, so a kernel built from them gives the same
bits on NVIDIA and AMD. Accuracy is about 1-2 ulp, like the hardware approximations they replace.

Reductions (xv_sum) convert every term to a 64-bit fixed-point integer on a scale set by the exact maximum magnitude, add the
integers (exact, so any order gives the same total), and convert back once: the result does not depend on the summation tree.
Kernels must not let the compiler contract other mul + add pairs differently on the two vendors: the XV kernels are launched with
enable_fp_fusion=False and write every intended fma explicitly.
"""
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)
LN2 = tl.constexpr(0.6931471805599453)

# 2**f for f in [-0.5, 0.5]: Taylor coefficients ln2**k / k!, k = 0..8 (truncation error < 3e-10 relative)
_E0 = tl.constexpr(1.0)
_E1 = tl.constexpr(0.6931471805599453)
_E2 = tl.constexpr(0.2402265069591007)
_E3 = tl.constexpr(0.05550410866482158)
_E4 = tl.constexpr(0.009618129107628477)
_E5 = tl.constexpr(0.0013333558146428443)
_E6 = tl.constexpr(0.00015403530393381606)
_E7 = tl.constexpr(1.525273380405984e-05)
_E8 = tl.constexpr(1.3215486790144307e-06)


@triton.jit
def xv_exp2(x):
    """2**x for fp32 x; 0 below -126 (flush), inf above 127."""
    x = tl.minimum(tl.maximum(x, -150.0), 128.0)
    n = tl.floor(x + 0.5)
    f = x - n                      # exact, in [-0.5, 0.5]
    p = tl.fma(f, _E8, _E7)
    p = tl.fma(p, f, _E6)
    p = tl.fma(p, f, _E5)
    p = tl.fma(p, f, _E4)
    p = tl.fma(p, f, _E3)
    p = tl.fma(p, f, _E2)
    p = tl.fma(p, f, _E1)
    p = tl.fma(p, f, _E0)
    ni = n.to(tl.int32)
    nc = tl.minimum(tl.maximum(ni, -126), 127)
    scale = ((nc + 127) << 23).to(tl.float32, bitcast=True)   # exact power of two
    r = p * scale                                            # exact scaling
    r = tl.where(ni < -126, 0.0, r)
    r = tl.where(ni > 127, float("inf"), r)
    return r


@triton.jit
def xv_exp(x):
    return xv_exp2(x * LOG2E)


@triton.jit
def xv_rcp(x):
    """1 / x for finite nonzero normal fp32 x (sign kept): bit-trick start + 4 Newton steps with explicit fma."""
    ax = tl.abs(x)
    bits = ax.to(tl.int32, bitcast=True)
    y = (0x7EF311C3 - bits).to(tl.float32, bitcast=True)
    e = tl.fma(-ax, y, 1.0)
    y = tl.fma(y, e, y)
    e = tl.fma(-ax, y, 1.0)
    y = tl.fma(y, e, y)
    e = tl.fma(-ax, y, 1.0)
    y = tl.fma(y, e, y)
    e = tl.fma(-ax, y, 1.0)
    y = tl.fma(y, e, y)
    return tl.where(x < 0, -y, y)


@triton.jit
def xv_div(a, b):
    """a / b as a * (1 / b) refined once: q = a*r; q += r*(a - b*q)."""
    r = xv_rcp(b)
    q = a * r
    e = tl.fma(-b, q, a)
    return tl.fma(r, e, q)


@triton.jit
def xv_rsqrt(x):
    """1 / sqrt(x) for positive normal fp32 x: bit-trick start + 3 Newton steps (y *= 1.5 - 0.5 x y y) with explicit fma."""
    bits = x.to(tl.int32, bitcast=True)
    y = (0x5F3759DF - (bits >> 1)).to(tl.float32, bitcast=True)
    h = 0.5 * x
    t = y * y
    y = y * tl.fma(-h, t, 1.5)
    t = y * y
    y = y * tl.fma(-h, t, 1.5)
    t = y * y
    y = y * tl.fma(-h, t, 1.5)
    return y


@triton.jit
def xv_sqrt(x):
    """sqrt(x) for x >= 0: x * rsqrt(x), refined once (s += 0.5 r (x - s s)); 0 at 0."""
    xs = tl.maximum(x, 1.1754943508222875e-38)
    r = xv_rsqrt(xs)
    s = xs * r
    e = tl.fma(-s, s, xs)
    s = tl.fma(0.5 * r, e, s)
    return tl.where(x > 0, s, 0.0)


# log2(1 + t) for t in [sqrt(0.5) - 1, sqrt(2) - 1] via s = t / (2 + t): log2(1+t) = (2/ln2) * atanh(s), odd series in s
_L1 = tl.constexpr(2.8853900817779268)
_L3 = tl.constexpr(0.9617966939259756)
_L5 = tl.constexpr(0.5770780163555853)
_L7 = tl.constexpr(0.4121985831111324)
_L9 = tl.constexpr(0.3205988979753252)
_L11 = tl.constexpr(0.2623081892525388)
_L13 = tl.constexpr(0.22195308321368667)


@triton.jit
def xv_log2(x):
    """log2(x) for positive normal fp32 x (|s| <= 0.1716, series truncation < 2e-11)."""
    bits = x.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 127
    m = ((bits & 0x7FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)   # [1, 2)
    big = m > 1.4142135623730951
    m = tl.where(big, m * 0.5, m)                                        # exact
    e = tl.where(big, e + 1, e)
    t = m - 1.0                                                          # exact (Sterbenz)
    s = xv_div(t, t + 2.0)
    s2 = s * s
    p = tl.fma(s2, _L13, _L11)
    p = tl.fma(p, s2, _L9)
    p = tl.fma(p, s2, _L7)
    p = tl.fma(p, s2, _L5)
    p = tl.fma(p, s2, _L3)
    p = tl.fma(p, s2, _L1)
    return tl.fma(p, s, e.to(tl.float32))


@triton.jit
def xv_log(x):
    return xv_log2(x) * LN2


@triton.jit
def xv_sigmoid(x):
    xc = tl.minimum(tl.maximum(x, -80.0), 80.0)
    return xv_rcp(1.0 + xv_exp(-xc))


@triton.jit
def xv_silu(x):
    return x * xv_sigmoid(x)


@triton.jit
def xv_softplus(x):
    """log(1 + exp(x)); x above 20 returns x (as the usual thresholded softplus)."""
    xc = tl.minimum(x, 20.0)
    return tl.where(x > 20.0, x, xv_log(1.0 + xv_exp(xc)))


@triton.jit
def xv_sum(x, axis: tl.constexpr):
    """Sum of fp32 x along `axis`, independent of the reduction tree: terms go to int64 fixed point on a scale set by the
    exact maximum magnitude (42 fraction bits below it, room for 2**20 terms), the integers are summed exactly, the total is
    converted back once."""
    m = tl.max(tl.abs(x), axis=axis)                                     # exact in any order
    mb = m.to(tl.int32, bitcast=True)
    em = ((mb >> 23) & 0xFF) - 127                                       # exponent of the largest term
    k = tl.minimum(tl.maximum(42 - em, -126), 126)                       # scale 2**k
    sc = ((k + 127) << 23).to(tl.float32, bitcast=True)
    isc = ((127 - k) << 23).to(tl.float32, bitcast=True)
    q = (x * tl.expand_dims(sc, axis)).to(tl.int64)                     # exact scaling, truncation toward zero
    t = tl.sum(q, axis=axis)                                             # exact integer sum
    return tl.where(m > 0, t.to(tl.float32) * isc, 0.0)


@triton.jit
def xv_cumsum(x, axis: tl.constexpr):
    """Inclusive prefix sum of fp32 x along `axis`, independent of the scan tree: the same int64 fixed point as xv_sum
    (scale from the exact maximum magnitude along the axis), exact integer prefix sums, each converted back once."""
    m = tl.max(tl.abs(x), axis=axis)
    mb = m.to(tl.int32, bitcast=True)
    em = ((mb >> 23) & 0xFF) - 127
    k = tl.minimum(tl.maximum(42 - em, -126), 126)
    sc = ((k + 127) << 23).to(tl.float32, bitcast=True)
    isc = ((127 - k) << 23).to(tl.float32, bitcast=True)
    q = (x * tl.expand_dims(sc, axis)).to(tl.int64)
    t = tl.cumsum(q, axis=axis)
    return tl.where(tl.expand_dims(m, axis) > 0, t.to(tl.float32) * tl.expand_dims(isc, axis), 0.0)


@triton.jit
def xv_safe_exp(x):
    """exp(x) for x <= 0, 0 for x > 0 (fla.op.safe_exp with xv_exp)."""
    return xv_exp(tl.where(x <= 0, x, float("-inf")))
