#ifndef NUMPY_CORE_SRC_MULTIARRAY_BFLOAT16_CASTS_H_
#define NUMPY_CORE_SRC_MULTIARRAY_BFLOAT16_CASTS_H_

#include <Python.h>
#include "numpy/dtype_api.h"

#ifdef __cplusplus
extern "C" {
#endif

NPY_NO_EXPORT PyArrayMethod_Spec **
get_bfloat16_casts(void);

#ifdef __cplusplus
}
#endif

#endif  /* NUMPY_CORE_SRC_MULTIARRAY_BFLOAT16_CASTS_H_ */
