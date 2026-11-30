#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE

#include <Python.h>

#include "npy_sort_kernel.h"

#include "npy_cpu_dispatch.h"
#include "x86_simd_qsort.hpp"
#include "highway_qsort.hpp"

// Follows quicksort_dispatch in quicksort.hpp.
NPY_NO_EXPORT npy_sort_kernel
npy_sort_kernel_for(size_t itemsize)
{
#if defined(__CYGWIN__)
    return NPY_SORT_KERNEL_SCALAR;
#else
    // the name of the dispatched target, empty if there is none
    const char *target = "";
#if defined(NPY_CPU_AMD64) || defined(NPY_CPU_X86)
    npy_sort_kernel found = NPY_SORT_KERNEL_X86_SIMD;
    if (itemsize == 2) {
        #include "x86_simd_qsort_16bit.dispatch.h"
        target = NPY_MTARGETS_CONF_DISPATCH(NPY_CPU_HAVE, NPY_CPU_DISPATCH_INFO_HIGH_CB_, DUMMY) "";
    }
    else if (itemsize == 4 || itemsize == 8) {
        #include "x86_simd_qsort.dispatch.h"
        target = NPY_MTARGETS_CONF_DISPATCH(NPY_QSORT_SIMD_CPU_HAVE, NPY_CPU_DISPATCH_INFO_HIGH_CB_, DUMMY) "";
    }
#else
    npy_sort_kernel found = NPY_SORT_KERNEL_HIGHWAY;
    if (itemsize == 2) {
        #include "highway_qsort_16bit.dispatch.h"
        target = NPY_MTARGETS_CONF_DISPATCH(NPY_CPU_HAVE, NPY_CPU_DISPATCH_INFO_HIGH_CB_, DUMMY) "";
    }
    else if (itemsize == 4 || itemsize == 8) {
        #include "highway_qsort.dispatch.h"
        target = NPY_MTARGETS_CONF_DISPATCH(NPY_CPU_HAVE, NPY_CPU_DISPATCH_INFO_HIGH_CB_, DUMMY) "";
    }
#endif
    return target[0] == '\0' ? NPY_SORT_KERNEL_SCALAR : found;
#endif
}
