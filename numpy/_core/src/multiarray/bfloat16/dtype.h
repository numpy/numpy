#ifndef NUMPY_CORE_SRC_MULTIARRAY_BFLOAT16_DTYPE_H_
#define NUMPY_CORE_SRC_MULTIARRAY_BFLOAT16_DTYPE_H_

#include <Python.h>
#include "numpy/ndarraytypes.h"
#include "numpy/arrayscalars.h"
#include "bfloat16_math.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    PyObject_HEAD
    npy_bfloat16 obval;
} PyBFloat16ScalarObject;

NPY_NO_EXPORT int
init_bfloat16_dtype(void);

NPY_NO_EXPORT PyObject *
PyBFloat16_FromBFloat16(npy_bfloat16 val);

NPY_NO_EXPORT int
PyBFloat16_FromPyObject(PyObject *obj, npy_bfloat16 *out);

NPY_NO_EXPORT PyArray_Descr *
bfloat16_newbyteorder(PyArray_Descr *self, char newendian);

NPY_NO_EXPORT PyObject *
bfloat16_format_str(npy_bfloat16 val);

#ifdef __cplusplus
}
#endif

#endif  /* NUMPY_CORE_SRC_MULTIARRAY_BFLOAT16_DTYPE_H_ */
