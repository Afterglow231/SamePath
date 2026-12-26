// xv_math.h: the fp32 arithmetic every XV operator is built from. Shared by core.cpp and gdn.cpp.
//
// Only operations that IEEE 754 fixes bit for bit are used: add, multiply, explicit fused multiply-add, floor, comparison, exact
// conversions and integer arithmetic, in the order written here. The file must be compiled with -ffp-contract=off, otherwise
// the compiler may fuse a separate multiply and add and change the last bit. std::fma is the hardware instruction where the
// target has one and a correctly rounded library call where it has not: same bits, only slower.
//
// Where the plan defines no result, a function here returns NaN, and the operators count the NaNs among their results. A NaN must
// therefore never turn into an ordinary number on the way.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

typedef uint16_t u16;                        // a bf16 value, held as its 16 bits
#define XV_FN static inline __attribute__((always_inline))

static const float INF = std::numeric_limits<float>::infinity();
static const float UNDEFINED = std::numeric_limits<float>::quiet_NaN();

XV_FN float as_float(uint32_t i) { float f; memcpy(&f, &i, 4); return f; }
XV_FN uint32_t as_bits(float f) { uint32_t i; memcpy(&i, &f, 4); return i; }
XV_FN int exponent(float x) { return (int)((as_bits(x) >> 23) & 0xFF) - 127; }      // floor(log2 |x|) for normal x
XV_FN float pow2(int e) { return as_float((uint32_t)(e + 127) << 23); }             // 2^e, exact for e in [-126, 127]
XV_FN float fma32(float a, float b, float c) { return std::fma(a, b, c); }

XV_FN float to_f32(u16 x) { return as_float((uint32_t)x << 16); }                   // exact
XV_FN u16 to_bf16(float x) {                                                        // round to nearest, ties to even
    uint32_t b = as_bits(x), r = (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
    return (u16)(x != x ? (b >> 16) | 0x40u : r);                                   // a NaN stays a NaN
}
XV_FN float round_bf16(float x) { return to_f32(to_bf16(x)); }

// 2^x: 2^round(x) times a degree-8 polynomial on [-0.5, 0.5]. 0 below 2^-126, infinity above 2^127.
XV_FN float xv_exp2(float x) {
    x = x < -150.f ? -150.f : x;
    x = x > 128.f ? 128.f : x;
    float n = floorf(x + 0.5f), f = x - n;
    float p = fma32(f, 1.3215486790144307e-06f, 1.525273380405984e-05f);
    p = fma32(p, f, 0.00015403530393381606f);
    p = fma32(p, f, 0.0013333558146428443f);
    p = fma32(p, f, 0.009618129107628477f);
    p = fma32(p, f, 0.05550410866482158f);
    p = fma32(p, f, 0.2402265069591007f);
    p = fma32(p, f, 0.6931471805599453f);
    p = fma32(p, f, 1.0f);
    int e = x == x ? (int)n : 0;                                 // C++ does not define (int)NaN; with 0 the NaN in p gets through
    float r = p * pow2(e < -126 ? -126 : e > 127 ? 127 : e);
    r = e < -126 ? 0.f : r;
    return e > 127 ? INF : r;
}
XV_FN float xv_exp(float x) { return xv_exp2(x * 1.4426950408889634f); }

static const float SMALLEST = 1.1754943508222875e-38f;           // 2^-126, the smallest normal number
XV_FN float normal_or_undefined(float a, float result) { return a >= SMALLEST && a < INF ? result : UNDEFINED; }

// 1 / x for |x| from 2^-126 to 2^126: a start value from the bits of x, then four Newton steps. For larger x the start value is too small
// for the steps to converge, or its bits wrap around.
XV_FN float xv_rcp(float x) {
    float a = fabsf(x), y = as_float(0x7EF311C3u - as_bits(a));
    for (int i = 0; i < 4; i++) { float e = fma32(-a, y, 1.f); y = fma32(y, e, y); }
    return a >= SMALLEST && a <= 1.f / SMALLEST ? (x < 0 ? -y : y) : UNDEFINED;
}
// a / b: a times xv_rcp(b), corrected once by the remainder. Not always the IEEE quotient. +0 for a = +0 or -0 and b > 0.
XV_FN float xv_div(float a, float b) {
    float r = xv_rcp(b), q = a * r, e = fma32(-b, q, a);
    return fma32(r, e, q);
}
// 1 / sqrt(x) for positive normal x: a start value from the bits, then three Newton steps
XV_FN float xv_rsqrt(float x) {
    float y = as_float(0x5F3759DFu - (as_bits(x) >> 1)), h = 0.5f * x;
    for (int i = 0; i < 3; i++) { float t = y * y; y = y * fma32(-h, t, 1.5f); }
    return normal_or_undefined(x, y);
}
XV_FN float xv_sqrt(float x) {
    float a = x < SMALLEST ? SMALLEST : x;
    float r = xv_rsqrt(a), s = a * r, e = fma32(-s, s, a);
    s = fma32(0.5f * r, e, s);
    return x <= 0 ? 0.f : s;
}
// log2 of positive normal x: exponent plus an odd series in s = (m - 1) / (m + 1) for the significand m in [0.71, 1.41]
XV_FN float xv_log2(float x) {
    uint32_t b = as_bits(x);
    int e = (int)((b >> 23) & 0xFF) - 127;
    float m = as_float((b & 0x7FFFFFu) | 0x3F800000u);
    bool big = m > 1.4142135623730951f;
    m = big ? m * 0.5f : m;
    e = big ? e + 1 : e;
    float t = m - 1.f, s = xv_div(t, t + 2.f), s2 = s * s;
    float p = fma32(s2, 0.22195308321368667f, 0.2623081892525388f);
    p = fma32(p, s2, 0.3205988979753252f);
    p = fma32(p, s2, 0.4121985831111324f);
    p = fma32(p, s2, 0.5770780163555853f);
    p = fma32(p, s2, 0.9617966939259756f);
    p = fma32(p, s2, 2.8853900817779268f);
    return normal_or_undefined(x, fma32(p, s, (float)e));
}
XV_FN float xv_log(float x) { return xv_log2(x) * 0.6931471805599453f; }

XV_FN float xv_sigmoid(float x) {
    x = x < -80.f ? -80.f : x;
    x = x > 80.f ? 80.f : x;
    return xv_rcp(1.f + xv_exp(-x));
}
XV_FN float xv_silu(float x) { return x * xv_sigmoid(x); }

XV_FN float ref_tanh(float x) {                                   // polynomial below 0.55, 1 - 2 / (exp(2|x|) + 1) above
    float a = fabsf(x), s = a * a, p = fma32(s, 0.0023960883263498545f, -0.008414180018007755f);
    p = fma32(p, s, 0.02178289368748665f);
    p = fma32(p, s, -0.05395966023206711f);
    p = fma32(p, s, 0.13333293795585632f);
    p = fma32(p, s, -0.3333333134651184f);
    float small = fma32(a * s, p, a);
    float big = 1.f - 2.f * xv_rcp(xv_exp(2.f * (a > 10.f ? 10.f : a)) + 1.f);
    float r = a < 0.55f ? small : big;
    return x < 0.f ? -r : r;
}
XV_FN float ref_erf(float x) {                                    // polynomial below 0.921875, 1 - exp(polynomial) above
    float a = fabsf(x), s = a * a, p = fma32(s, 8.370669092983007e-05f, -0.000814284139778465f);
    p = fma32(p, s, 0.005201044492423534f);
    p = fma32(p, s, -0.026859402656555176f);
    p = fma32(p, s, 0.11283695697784424f);
    p = fma32(p, s, -0.37612634897232056f);
    p = fma32(p, s, 0.12837916612625122f);
    float small = fma32(a, p, a), b = a > 3.92f ? 3.92f : a;
    float q = fma32(b, -3.595829412006424e-07f, 7.525438832090003e-06f);
    q = fma32(q, b, -6.825198215665296e-05f);
    q = fma32(q, b, 0.0003329666506033391f);
    q = fma32(q, b, -0.0007313265232369304f);
    q = fma32(q, b, -0.0016206331783905625f);
    q = fma32(q, b, 0.021358538419008255f);
    q = fma32(q, b, -0.10458312183618546f);
    q = fma32(q, b, -0.6356688737869263f);
    q = fma32(q, b, -1.1286723613739014f);
    q = fma32(q, b, 4.0337930840905756e-05f);
    float big = a > 3.92f ? 1.f : 1.f - xv_exp(q);
    float r = a < 0.921875f ? small : big;
    return x < 0.f ? -r : r;
}
XV_FN float ref_gelu_tanh(float x) {
    float u = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
    return 0.5f * x * (1.f + ref_tanh(u));
}
XV_FN float ref_gelu_erf(float x) { return 0.5f * x * (1.f + ref_erf(x * 0.7071067811865476f)); }

XV_FN float xv_softplus(float x) {                               // log(1 + exp(x)); x itself above 20
    return x > 20.f ? x : xv_log(1.f + xv_exp(x > 20.f ? 20.f : x));
}

// The scale 2^k of the fixed-point sums: k = 42 minus the exponent of the largest magnitude. `defined` is false if a value is infinite
// or NaN: chips convert those to different integers. The bits of |x| have the order of |x|, with infinity and NaN on top.
struct FixedPoint {
    float scale, back;
    bool zero, defined;
    FixedPoint(const float* x, long n) {
        uint32_t m = 0;
        for (long i = 0; i < n; i++) m = std::max(m, as_bits(x[i]) & 0x7FFFFFFFu);
        const int k = std::min(std::max(42 - exponent(as_float(m)), -126), 126);
        scale = pow2(k), back = pow2(-k);
        zero = m == 0, defined = m < as_bits(INF) && n <= 1L << 20;                 // more terms could leave the 64-bit range
    }
};

// Sum of n fp32 values that does not depend on the order of addition. The largest magnitude sets a power-of-two scale (42
// fraction bits below it, room for 2^20 terms); every term is truncated to a 64-bit integer; the integers are added exactly; the
// total is rounded to fp32 once.
static float xv_sum(const float* x, long n) {
    const FixedPoint f(x, n);
    if (!f.defined) return UNDEFINED;
    if (f.zero) return 0.f;
    int64_t total = 0;
    for (long i = 0; i < n; i++) total += (int64_t)(x[i] * f.scale);
    return (float)total * f.back;
}

// The K-grid tree: c0, c0 + c1, or (c0 + c1) + (c2 + c3), in fp32. Every sum over grid cells or over GPUs uses this order.
XV_FN float tree_sum(const float* c, int n) { return n == 1 ? c[0] : n == 2 ? c[0] + c[1] : (c[0] + c[1]) + (c[2] + c[3]); }

// ------------------------------------------------------------------------------------------------ what every library exports
XV_FN bool is_undefined(float x) { return x != x; }
XV_FN bool is_undefined(u16 x) { return (x & 0x7FFF) > 0x7F80; }
// Results without a definition among the n values of y. An operator returns this number and its caller raises an error.
template <class T>
static long count_undefined(const T* y, long n) {
    long bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (long i = 0; i < n; i++) bad += is_undefined(y[i]);
    return bad;
}

// 0 if the calling thread does IEEE fp32 arithmetic and the compiler left it alone: subnormals kept, round to nearest, no
// contraction, and a correctly rounded fma. Otherwise the number of the first failed test.
static long arithmetic_fault() {
    volatile float tiny = SMALLEST, half = 0.5f, one = 1.f, eps = 5.9604644775390625e-08f, a = 1.f + 1.1920929e-07f;
    volatile float product = a * a, subnormal = tiny * half;
    float x = a, y = a, z = -product;
    if (as_bits(subnormal) != 0x00400000u || subnormal == 0.f || subnormal + subnormal != tiny) return 1;
    if (one + eps != 1.f || a + eps == a) return 2;
    if (x * y + z != 0.f) return 3;
    if (fma32(x, y, z) != 1.4210854715202004e-14f) return 4;
    return 0;
}

// The same for all threads that the operators run on. The rounding mode and the flush-to-zero mode belong to a thread: any library in the
// process can change them for the thread that calls us, and a thread of the OpenMP pool keeps the mode it was created with.
extern "C" long selfcheck() {
    long fault = 0;
#pragma omp parallel reduction(max : fault)
    fault = arithmetic_fault();
    return fault;
}
