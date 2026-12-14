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
 *       static float  Scalar(float a);     // one overload per supported type
 *       static double Scalar(double a);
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
 * The drivers exist in both np::simd (widest vectors) and np::simd128
 * (128-bit vectors), matching the wrapper's namespaces.
 */
#include "numpy/npy_common.h"
#include "numpy/npy_math.h"
#include "loops_utils.h"
#include "simd/simd.hpp"

namespace np { namespace loops {

/// Default traits for unary ops; ops derive from this and override as needed.
struct UnaryOpBase {
    /// Value for the unused lanes of the last, partial vector. Pick a value
    /// for which the op raises no FP exception (e.g. 1.0 for reciprocal).
    static constexpr double kTailFill = 0.0;
    /// Clear the FP status flags after the loop (npy_clear_floatstatus_barrier).
    static constexpr bool kClearFPStatus = false;
    /// Vectors per loop iteration when the output is contiguous: 1, 2 or 4.
    static constexpr int kUnroll = 1;
    /// Vectors per loop iteration when the output is strided: 1, 2 or 4.
    static constexpr int kUnrollStridedOut = 1;
    /// When the strides or memory overlap rule out the vector loop, still
    /// compute each element with the vector op on a one-lane load instead of
    /// with Scalar(), so results and FP/domain errors are identical whichever
    /// path runs. Only applies where the lane type is supported by SIMD.
    static constexpr bool kFallbackUsesVector = false;
};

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
