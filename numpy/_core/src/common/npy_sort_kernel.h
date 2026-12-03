#ifndef NUMPY_CORE_SRC_COMMON_NPY_SORT_KERNEL_H_
#define NUMPY_CORE_SRC_COMMON_NPY_SORT_KERNEL_H_

#include "numpy/ndarraytypes.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NPY_SORT_KERNEL_SCALAR,
    NPY_SORT_KERNEL_HIGHWAY,
    NPY_SORT_KERNEL_X86_SIMD,
} npy_sort_kernel;

/*
 * The kernel that np.sort uses on this CPU for integers and floats of
 * `itemsize` bytes, for code that has to know how fast sorting is.
 */
NPY_NO_EXPORT npy_sort_kernel
npy_sort_kernel_for(size_t itemsize);

#ifdef __cplusplus
}
#endif

#endif  /* NUMPY_CORE_SRC_COMMON_NPY_SORT_KERNEL_H_ */
