#ifndef NUMPY_CORE_SRC_MULTIARRAY_USERTYPES_H_
#define NUMPY_CORE_SRC_MULTIARRAY_USERTYPES_H_

#include "array_method.h"

#define NPY_MAX_USERTYPES (NPY_VSTRING - NPY_USERDEF)

extern NPY_NO_EXPORT _PyArray_LegacyDescr *userdescrs[NPY_MAX_USERTYPES];

NPY_NO_EXPORT int
npy_num_usertypes(void);

NPY_NO_EXPORT void
npy_lock_usertypes(void);

NPY_NO_EXPORT void
npy_unlock_usertypes(void);

NPY_NO_EXPORT void
npy_publish_usertype(_PyArray_LegacyDescr *descr);

NPY_NO_EXPORT _PyArray_LegacyDescr *
_PyArray_LegacyDescrNewFromPrototype(
        PyTypeObject *descr_type, PyArray_DescrProto *descr_proto,
        npy_bool copy_metadata);

NPY_NO_EXPORT void
PyArray_InitArrFuncs(PyArray_ArrFuncs *f);

NPY_NO_EXPORT void
_default_copyswapn(void *dst, npy_intp dstride, void *src,
                   npy_intp sstride, npy_intp n, int swap, void *arr);

NPY_NO_EXPORT int
PyArray_RegisterCanCast(PyArray_Descr *descr, int totype,
                        NPY_SCALARKIND scalar);

NPY_NO_EXPORT int
PyArray_RegisterDataType(PyArray_DescrProto *descr);

NPY_NO_EXPORT int
PyArray_RegisterCastFunc(PyArray_Descr *descr, int totype,
                         PyArray_VectorUnaryFunc *castfunc);

NPY_NO_EXPORT PyArray_DTypeMeta *
legacy_userdtype_common_dtype_function(
        PyArray_DTypeMeta *cls, PyArray_DTypeMeta *other);

NPY_NO_EXPORT int
PyArray_AddLegacyWrapping_CastingImpl(
        PyArray_DTypeMeta *from, PyArray_DTypeMeta *to, NPY_CASTING casting);

#endif  /* NUMPY_CORE_SRC_MULTIARRAY_USERTYPES_H_ */
