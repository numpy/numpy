#include <type_traits>

#include "numpy/npy_math.h"
#include "loops_utils.h"
#include "loops.h"
#include "simd_loops.hpp"

/**
 * numpy.negative for all integer types, float, double and long double.
 */

namespace {

#if NPY_HWY && HWY_MAX_BYTES > 16
// avoid a memory bandwidth bottleneck with vectors wider than 128 bits
constexpr int kNegativeUnroll = 2;
#else
constexpr int kNegativeUnroll = 4;
#endif

struct Negative : np::loops::UnaryOpBase {
    static constexpr bool kClearFPStatus = true;  // only for float types
    static constexpr int kUnroll = kNegativeUnroll;
    static constexpr int kUnrollStridedOut = 2;
#ifdef NPY_HAVE_SSE2
    // x86 does better with the unrolled scalar loop when both input and
    // output are strided
    static constexpr bool kStridedBoth = false;
#endif
    static constexpr int kScalarUnroll = 8;

    template <typename T>
    static T Scalar(T a)
    {
        if constexpr (std::is_floating_point_v<T>) {
            return -a;
        }
        else {
            // negate in the unsigned type, so INT_MIN wraps without overflow
            using U = std::make_unsigned_t<T>;
            return static_cast<T>(U(0) - static_cast<U>(a));
        }
    }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a)
    {
        namespace hn = hwy::HWY_NAMESPACE;
        if constexpr (hwy::IsSigned<hn::TFromV<V>>()) {
            return hn::Neg(a);
        }
        else {
            const hn::DFromV<V> d;
            const hn::RebindToSigned<decltype(d)> di;
            return hn::BitCast(d, hn::Neg(hn::BitCast(di, a)));
        }
    }
#endif
};

}  // namespace

#define DEFINE_NEGATIVE_LOOP(TYPE, T)                                          \
    NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(TYPE##_negative)(                \
            char **args, npy_intp const *dimensions, npy_intp const *steps,   \
            void *NPY_UNUSED(func))                                           \
    {                                                                         \
        np::simd::UnaryLoop<Negative, T>(args, dimensions, steps);            \
    }

DEFINE_NEGATIVE_LOOP(UBYTE, npy_ubyte)
DEFINE_NEGATIVE_LOOP(USHORT, npy_ushort)
DEFINE_NEGATIVE_LOOP(UINT, npy_uint)
DEFINE_NEGATIVE_LOOP(ULONG, npy_ulong)
DEFINE_NEGATIVE_LOOP(ULONGLONG, npy_ulonglong)
DEFINE_NEGATIVE_LOOP(BYTE, npy_byte)
DEFINE_NEGATIVE_LOOP(SHORT, npy_short)
DEFINE_NEGATIVE_LOOP(INT, npy_int)
DEFINE_NEGATIVE_LOOP(LONG, npy_long)
DEFINE_NEGATIVE_LOOP(LONGLONG, npy_longlong)
DEFINE_NEGATIVE_LOOP(FLOAT, npy_float)
DEFINE_NEGATIVE_LOOP(DOUBLE, npy_double)
DEFINE_NEGATIVE_LOOP(LONGDOUBLE, npy_longdouble)

#undef DEFINE_NEGATIVE_LOOP
