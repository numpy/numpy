#ifndef NUMPY_CORE_SRC_UMATH_BFLOAT16_UFUNCS_H_
#define NUMPY_CORE_SRC_UMATH_BFLOAT16_UFUNCS_H_

#include <Python.h>
#include "numpy/ndarraytypes.h"

#ifdef __cplusplus
extern "C" {
#endif

NPY_NO_EXPORT int
init_bfloat16_ufuncs(PyObject *umath);

#ifdef __cplusplus
}
#endif

#endif  /* NUMPY_CORE_SRC_UMATH_BFLOAT16_UFUNCS_H_ */
