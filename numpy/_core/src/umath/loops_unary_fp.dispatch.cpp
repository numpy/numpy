#include "numpy/npy_math.h"
#include "loops_utils.h"
#include "loops.h"
#include "simd_loops.hpp"

#if defined(_MSC_VER) && defined(_M_IX86) && !NPY_HWY
#include <emmintrin.h>
#endif

/**
 * Unary floating-point ufuncs: rint, floor, ceil, trunc, sqrt, absolute,
 * square and reciprocal for float32 and float64.
 *
 * These use 128-bit vectors (np::simd128) even when wider ones are available:
 * the ops are so cheap that on x86 the gather/scatter needed for strided
 * arrays with AVX2/AVX-512 costs more than it saves compared with SSE.
 */

namespace {

#if defined(_MSC_VER) && defined(_M_IX86) && !NPY_HWY
/**
 * MSVC (32-bit mode) needs an explicit SSE square root; otherwise it uses a
 * soft version that doesn't raise a domain error.
 */
NPY_FINLINE float
scalar_sqrt(float a)
{
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_load_ss(&a)));
}
NPY_FINLINE double
scalar_sqrt(double a)
{
    return _mm_cvtsd_f64(_mm_sqrt_pd(_mm_load_sd(&a)));
}
#else
NPY_FINLINE float
scalar_sqrt(float a)
{
    return npy_sqrtf(a);
}
NPY_FINLINE double
scalar_sqrt(double a)
{
    return npy_sqrt(a);
}
#endif

/**
 * Shared traits. Where SIMD supports the type, elements the vector loop can't
 * take (unsupported strides, overlapping memory) still go through the vector
 * op one lane at a time, so precision and FP/domain errors never depend on
 * the memory layout. Scalar() is only used when SIMD doesn't support the type
 * at all.
 */
struct UnaryFPOp : np::loops::UnaryOpBase {
    static constexpr bool kFallbackUsesVector = true;
    static constexpr int kUnroll = 4;
    static constexpr int kUnrollStridedOut = 2;
};

// Rint/Floor/Ceil/Trunc clear the FP status: targets without native
// rounding (x86 before SSE4.1, ARMv7) emulate it with float<->int
// conversions and ordered compares that raise 'invalid' on NaN.
// The emulation also loses the sign of zero in Round, Floor and Ceil
// (e.g. ceil(-0.5) gives +0). Their result always has the sign of the
// input, so CopySign restores it exactly; Trunc already does this.
#if NPY_HWY
// Targets known to round natively (x86 SSE4.1 and later, AArch64) keep the
// sign of zero already, so the CopySign is skipped there. Every other target
// keeps it. Highway target bits are shared across architectures, hence the
// architecture test before comparing HWY_TARGET.
constexpr bool kNativeRounding =
        (HWY_ARCH_X86 && HWY_TARGET < HWY_SSSE3) || HWY_ARCH_ARM_A64;

template <typename V>
HWY_ATTR NPY_FINLINE V
RestoreZeroSign(V rounded, V input)
{
    if constexpr (kNativeRounding) {
        return rounded;
    }
    else {
        return np::simd128::CopySign(rounded, input);
    }
}
#endif

struct Rint : UnaryFPOp {
    static constexpr bool kClearFPStatus = true;
    static float Scalar(float a) { return npy_rintf(a); }
    static double Scalar(double a) { return npy_rint(a); }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a) { return RestoreZeroSign(np::simd128::Round(a), a); }
#endif
};

struct Floor : UnaryFPOp {
    static constexpr bool kClearFPStatus = true;
    static float Scalar(float a) { return npy_floorf(a); }
    static double Scalar(double a) { return npy_floor(a); }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a) { return RestoreZeroSign(np::simd128::Floor(a), a); }
#endif
};

struct Ceil : UnaryFPOp {
    static constexpr bool kClearFPStatus = true;
    static float Scalar(float a) { return npy_ceilf(a); }
    static double Scalar(double a) { return npy_ceil(a); }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a) { return RestoreZeroSign(np::simd128::Ceil(a), a); }
#endif
};

struct Trunc : UnaryFPOp {
    static constexpr bool kClearFPStatus = true;
    static float Scalar(float a) { return npy_truncf(a); }
    static double Scalar(double a) { return npy_trunc(a); }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a) { return np::simd128::Trunc(a); }
#endif
};

struct Sqrt : UnaryFPOp {
    template <typename T>
    static T Scalar(T a) { return scalar_sqrt(a); }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a) { return np::simd128::Sqrt(a); }
#endif
};

struct Absolute : UnaryFPOp {
    static constexpr bool kClearFPStatus = true;
    static float Scalar(float a) { return npy_fabsf(a); }
    static double Scalar(double a) { return npy_fabs(a); }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a) { return np::simd128::Abs(a); }
#endif
};

struct Square : UnaryFPOp {
    template <typename T>
    static T Scalar(T a) { return a * a; }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a) { return np::simd128::Mul(a, a); }
#endif
};

struct Reciprocal : UnaryFPOp {
    // the unused lanes of the last vector hold 1.0, not 0.0, so they raise
    // no divide-by-zero
    static constexpr double kTailFill = 1.0;
    template <typename T>
    static T Scalar(T a) { return T(1) / a; }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a)
    {
        using T = hwy::HWY_NAMESPACE::TFromV<V>;
        return np::simd128::Div(np::simd128::Set(T(1)), a);
    }
#endif
};

}  // namespace

#define DEFINE_UNARY_FP_LOOPS(KIND, OP)                                        \
    NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(FLOAT_##KIND)(                   \
            char **args, npy_intp const *dimensions, npy_intp const *steps,   \
            void *NPY_UNUSED(func))                                           \
    {                                                                         \
        np::simd128::UnaryLoop<OP, npy_float>(args, dimensions, steps);       \
    }                                                                         \
    NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(DOUBLE_##KIND)(                  \
            char **args, npy_intp const *dimensions, npy_intp const *steps,   \
            void *NPY_UNUSED(func))                                           \
    {                                                                         \
        np::simd128::UnaryLoop<OP, npy_double>(args, dimensions, steps);      \
    }

DEFINE_UNARY_FP_LOOPS(rint, Rint)
DEFINE_UNARY_FP_LOOPS(floor, Floor)
DEFINE_UNARY_FP_LOOPS(ceil, Ceil)
DEFINE_UNARY_FP_LOOPS(trunc, Trunc)
DEFINE_UNARY_FP_LOOPS(sqrt, Sqrt)
DEFINE_UNARY_FP_LOOPS(absolute, Absolute)
DEFINE_UNARY_FP_LOOPS(square, Square)
DEFINE_UNARY_FP_LOOPS(reciprocal, Reciprocal)

#undef DEFINE_UNARY_FP_LOOPS
