#include <cmath>

#include "numpy/npy_math.h"
#include "loops_utils.h"
#include "loops.h"
#include "simd_loops.hpp"

/**
 * isnan, isinf, isfinite and signbit for float32 and float64.
 *
 * Like loops_unary_fp, these use 128-bit vectors (np::simd128): on x86 the
 * gather needed for strided input with AVX2/AVX-512 costs more than it saves
 * for such cheap ops.
 */

namespace {

struct FPClassOp : np::loops::UnaryOpBase {
    // The npyv version of this file was disabled on big-endian targets
    // because its bit tricks misbehaved there; keep the scalar loop on them
    // until the Highway version has been tested on one.
#if NPY_HWY && HWY_IS_BIG_ENDIAN
    static constexpr bool kSimd = false;
#endif
    static constexpr bool kClearFPStatus = true;
};

struct IsNan : FPClassOp {
    template <typename T>
    static bool Scalar(T a) { return std::isnan(a); }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static auto Vector(V a) { return np::simd128::IsNaN(a); }
#endif
};

struct IsInf : FPClassOp {
    template <typename T>
    static bool Scalar(T a) { return std::isinf(a); }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static auto Vector(V a) { return np::simd128::IsInf(a); }
#endif
};

struct IsFinite : FPClassOp {
    template <typename T>
    static bool Scalar(T a) { return std::isfinite(a); }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static auto Vector(V a) { return np::simd128::IsFinite(a); }
#endif
};

struct SignBit : FPClassOp {
    template <typename T>
    static bool Scalar(T a) { return std::signbit(a); }
#if NPY_HWY
    // IsNegative tests the sign bit, so it is true for -0.0 and negative NaNs
    template <typename V>
    HWY_ATTR static auto Vector(V a) { return np::simd128::IsNegative(a); }
#endif
};

}  // namespace

#define DEFINE_FPCLASS_LOOPS(KIND, OP)                                         \
    NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(FLOAT_##KIND)(                   \
            char **args, npy_intp const *dimensions, npy_intp const *steps,   \
            void *NPY_UNUSED(func))                                           \
    {                                                                         \
        np::simd128::UnaryToBoolLoop<OP, npy_float>(args, dimensions, steps); \
    }                                                                         \
    NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(DOUBLE_##KIND)(                  \
            char **args, npy_intp const *dimensions, npy_intp const *steps,   \
            void *NPY_UNUSED(func))                                           \
    {                                                                         \
        np::simd128::UnaryToBoolLoop<OP, npy_double>(args, dimensions, steps); \
    }

DEFINE_FPCLASS_LOOPS(isnan, IsNan)
DEFINE_FPCLASS_LOOPS(isinf, IsInf)
DEFINE_FPCLASS_LOOPS(isfinite, IsFinite)
DEFINE_FPCLASS_LOOPS(signbit, SignBit)

#undef DEFINE_FPCLASS_LOOPS
