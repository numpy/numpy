#ifndef NUMPY_SRC_COMMON_NPYSORT_X86_SIMD_QSORT_HPP
#define NUMPY_SRC_COMMON_NPYSORT_X86_SIMD_QSORT_HPP

#include "common.hpp"
#include "npy_cpu_features.h"

namespace np { namespace qsort_simd {

// The AVX-512 kernels for 32 and 64 bit values partition with compress
// stores. Where those are slow the AVX2 kernels are used instead.
inline bool cpu_have(int feature_id)
{
    if (feature_id == NPY_CPU_FEATURE_X86_V4 && npy_cpu_avx512_compress_store_is_slow()) {
        return false;
    }
    return npy_cpu_have(feature_id) != 0;
}
#define NPY_QSORT_SIMD_CPU_HAVE(FEATURE_NAME) \
    np::qsort_simd::cpu_have(NPY_CPU_FEATURE_##FEATURE_NAME)
// NPY_CPU_DISPATCH_CALL_XB with cpu_have() in place of npy_cpu_have()
#define NPY_QSORT_SIMD_DISPATCH_CALL_XB(...) \
    NPY_MTARGETS_CONF_DISPATCH(NPY_QSORT_SIMD_CPU_HAVE, NPY_CPU_DISPATCH_CALL_XB_CB_, __VA_ARGS__) \
    ((void) 0)

// ``reverse`` selects descending order; NaNs sort last either way.
#include "x86_simd_qsort.dispatch.h"
NPY_CPU_DISPATCH_DECLARE(template <typename T> void QSort, (T *arr, npy_intp size, bool reverse))
NPY_CPU_DISPATCH_DECLARE(template <typename T> void QSelect, (T* arr, npy_intp num, npy_intp kth, bool reverse))

#include "x86_simd_argsort.dispatch.h"
NPY_CPU_DISPATCH_DECLARE(template <typename T> void ArgQSort, (T *arr, npy_intp* arg, npy_intp size, bool reverse))
NPY_CPU_DISPATCH_DECLARE(template <typename T> void ArgQSelect, (T *arr, npy_intp* arg, npy_intp kth, npy_intp size, bool reverse))

#include "x86_simd_qsort_16bit.dispatch.h"
NPY_CPU_DISPATCH_DECLARE(template <typename T> void QSort, (T *arr, npy_intp size, bool reverse))
NPY_CPU_DISPATCH_DECLARE(template <typename T> void QSelect, (T* arr, npy_intp num, npy_intp kth, bool reverse))

} } // np::qsort_simd

#endif // NUMPY_SRC_COMMON_NPYSORT_X86_SIMD_QSORT_HPP
