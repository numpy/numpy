#ifndef NUMPY_CORE_SRC_MULTIARRAY_UNIQUE_AXIS_HASH_H_
#define NUMPY_CORE_SRC_MULTIARRAY_UNIQUE_AXIS_HASH_H_

#include <Python.h>
#include <numpy/npy_common.h>

#ifdef __cplusplus
extern "C" {
#endif

NPY_NO_EXPORT PyObject *
array__unique_axis_hash(PyObject *NPY_UNUSED(module),
                        PyObject *const *args, Py_ssize_t len_args,
                        PyObject *kwnames);

#ifdef __cplusplus
}
#endif

#endif  // NUMPY_CORE_SRC_MULTIARRAY_UNIQUE_AXIS_HASH_H_
