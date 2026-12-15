#ifndef NUMPY__CORE_SRC_UMATH_SIMD_LOOPS_HPP_
#define NUMPY__CORE_SRC_UMATH_SIMD_LOOPS_HPP_
/**
 * Generic ufunc inner loops built on the Highway wrapper (simd/simd.hpp).
 *
 * A kernel describes one operation as a small struct (an "op") with a scalar
 * and a vector form; the loop drivers below take care of everything else that
 * every ufunc inner loop needs: contiguous and strided inputs and outputs,
 * the partial last vector, memory overlap, and FP status.
 *
 * Unary op contract:
 *
 *   struct MyOp : np::loops::UnaryOpBase {
 *       template <typename T> static T Scalar(T a);   // or one overload per type
 *   #if NPY_HWY
 *       template <typename V> HWY_ATTR static V Vector(V a);
 *   #endif
 *       // optionally override any trait from UnaryOpBase
 *   };
 *
 *   NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(FLOAT_myop)(
 *       char **args, npy_intp const *dimensions, npy_intp const *steps, void *)
 *   {
 *       np::simd::UnaryLoop<MyOp, npy_float>(args, dimensions, steps);
 *   }
 *
 * Drivers:
 *
 *   UnaryLoop<Op, T>        out[i] = Op(in[i]), T -> T.
 *   UnaryToBoolLoop<Op, T>  out[i] = Op(in[i]), T -> npy_bool; Scalar returns
 *                           bool and Vector returns a mask.
 *
 * T may be any numpy scalar C type (npy_long, npy_ulonglong, ...): the drivers
 * map it to the fixed-width lane type of the same size and signedness, see
 * LaneOf. Scalar and Vector are called with that lane type.
 *
 * The drivers exist in both np::simd (widest vectors) and np::simd128
 * (128-bit vectors), matching the wrapper's namespaces.
 */
#include "numpy/npy_common.h"
#include "numpy/npy_math.h"
#include "loops_utils.h"
#include "simd/simd.hpp"

#include <cstdint>
#include <type_traits>

namespace np { namespace loops {

/// Default traits for unary ops; ops derive from this and override as needed.
struct UnaryOpBase {
    /// Set to false to always use the scalar loop, e.g. on targets where the
    /// vector form is known not to work.
    static constexpr bool kSimd = true;
    /// Value for the unused lanes of the last, partial vector. Pick a value
    /// for which the op raises no FP exception (e.g. 1.0 for reciprocal).
    static constexpr double kTailFill = 0.0;
    /// Clear the FP status flags after the loop (npy_clear_floatstatus_barrier).
    /// Only applies to floating-point input types.
    static constexpr bool kClearFPStatus = false;
    /// Vectors per loop iteration when the output is contiguous: 1, 2 or 4.
    /// UnaryToBoolLoop ignores this and always packs sizeof(T) vectors.
    static constexpr int kUnroll = 1;
    /// Vectors per loop iteration when the output is strided: 1, 2 or 4.
    static constexpr int kUnrollStridedOut = 1;
    /// Use the vector loop when both input and output are strided. Strided
    /// access needs 32- or 64-bit lanes; narrower types only vectorize when
    /// both sides are contiguous, whatever this says.
    static constexpr bool kStridedBoth = true;
    /// Elements per iteration of the scalar loop.
    static constexpr int kScalarUnroll = 1;
    /// When the strides or memory overlap rule out the vector loop, still
    /// compute each element with the vector op on a one-lane load instead of
    /// with Scalar(), so results and FP/domain errors are identical whichever
    /// path runs. Only applies where the lane type is supported by SIMD.
    static constexpr bool kFallbackUsesVector = false;
};

namespace detail {
template <size_t kSize, bool kSigned>
struct IntOfSize;
template <> struct IntOfSize<1, true>  { using type = int8_t; };
template <> struct IntOfSize<1, false> { using type = uint8_t; };
template <> struct IntOfSize<2, true>  { using type = int16_t; };
template <> struct IntOfSize<2, false> { using type = uint16_t; };
template <> struct IntOfSize<4, true>  { using type = int32_t; };
template <> struct IntOfSize<4, false> { using type = uint32_t; };
template <> struct IntOfSize<8, true>  { using type = int64_t; };
template <> struct IntOfSize<8, false> { using type = uint64_t; };

template <typename T, typename = void>
struct LaneOf {
    using type = T;
};
template <typename T>
struct LaneOf<T, std::enable_if_t<std::is_integral_v<T>>> {
    using type = typename IntOfSize<sizeof(T), std::is_signed_v<T>>::type;
};
template <>
struct LaneOf<long double> {
    using type = std::conditional_t<sizeof(long double) == sizeof(double), double,
                                    long double>;
};
}  // namespace detail

/// The fixed-width lane type for a numpy scalar C type: integers map to the
/// (u)intN_t of the same size and signedness (Highway has no lanes of
/// `long` or `long long` as such), and long double maps to double where the
/// two are the same type in all but name.
template <typename T>
using LaneOf = typename detail::LaneOf<T>::type;

}}  // namespace np::loops

namespace np {
namespace simd {
#include "simd_loops.inc.hpp"
}  // namespace simd
namespace simd128 {
#include "simd_loops.inc.hpp"
}  // namespace simd128
}  // namespace np

#endif  // NUMPY__CORE_SRC_UMATH_SIMD_LOOPS_HPP_
