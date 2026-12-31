/*
 * This file implements assignment from a scalar to an ndarray.
 *
 * Written by Mark Wiebe (mwwiebe@gmail.com)
 * Copyright (c) 2011 by Enthought, Inc.
 *
 * See LICENSE.txt for the license.
 */
#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
#define _UMATHMODULE

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>

#include <numpy/ndarraytypes.h>
#include "numpy/npy_math.h"

#include "npy_config.h"

#include "alloc.h"
#include "array_coercion.h"
#include "convert_datatype.h"
#include "dtypemeta.h"
#include "methods.h"
#include "refcount.h"
#include "shape.h"
#include "lowlevel_strided_loops.h"

#include "array_assign.h"
#include "dtype_transfer.h"

#include "umathmodule.h"

/*
 * Assigns the scalar value to every element of the destination raw array.
 *
 * Returns 0 on success, -1 on failure.
 */
NPY_NO_EXPORT int
raw_array_assign_scalar(int ndim, npy_intp const *shape,
        PyArray_Descr *dst_dtype, char *dst_data, npy_intp const *dst_strides,
        PyArray_Descr *src_dtype, char *src_data, NPY_CASTING casting)
{
    int idim;
    npy_intp shape_it[NPY_MAXDIMS], dst_strides_it[NPY_MAXDIMS];
    npy_intp coord[NPY_MAXDIMS];

    int aligned;

    NPY_BEGIN_THREADS_DEF;

    /* Check both uint and true alignment */
    aligned = raw_array_is_aligned(ndim, shape, dst_data, dst_strides,
                                   npy_uint_alignment(dst_dtype->elsize)) &&
              raw_array_is_aligned(ndim, shape, dst_data, dst_strides,
                                   dst_dtype->alignment) &&
              npy_is_aligned(src_data, npy_uint_alignment(src_dtype->elsize)) &&
              npy_is_aligned(src_data, src_dtype->alignment);

    /* Use raw iteration with no heap allocation */
    if (PyArray_PrepareOneRawArrayIter(
                    ndim, shape,
                    dst_data, dst_strides,
                    &ndim, shape_it,
                    &dst_data, dst_strides_it) < 0) {
        return -1;
    }

    /* Get the function to do the casting */
    NPY_cast_info cast_info;
    if (PyArray_GetDTypeTransferFunction(aligned,
                        0, dst_strides_it[0],
                        src_dtype, dst_dtype,
                        0,
                        &cast_info) < 0) {
        return -1;
    }
    NPY_ARRAYMETHOD_FLAGS flags = cast_info.method_flags;

    if (!(flags & NPY_METH_NO_FLOATINGPOINT_ERRORS)) {
        npy_clear_floatstatus_barrier(src_data);
    }
    if (!(flags & NPY_METH_REQUIRES_PYAPI)) {
        npy_intp nitems = 1, i;
        for (i = 0; i < ndim; i++) {
            nitems *= shape_it[i];
        }
        NPY_BEGIN_THREADS_THRESHOLDED(nitems);
    }

    if (((int)casting & NPY_SAME_VALUE_CASTING_FLAG) > 0) {
        cast_info.context.flags |= NPY_SAME_VALUE_CONTEXT_FLAG;
    }

    npy_intp strides[2] = {0, dst_strides_it[0]};

    int result = 0;
    NPY_RAW_ITER_START(idim, ndim, coord, shape_it) {
        /* Process the innermost dimension */
        char *args[2] = {src_data, dst_data};
        result = cast_info.func(&cast_info.context,
                args, &shape_it[0], strides, cast_info.auxdata);
        if (result < 0) {
            goto fail;
        }
    } NPY_RAW_ITER_ONE_NEXT(idim, ndim, coord,
                            shape_it, dst_data, dst_strides_it);

    NPY_END_THREADS;
    NPY_cast_info_xfree(&cast_info);

    if (!(flags & NPY_METH_NO_FLOATINGPOINT_ERRORS)) {
        int fpes = npy_get_floatstatus_barrier(src_data);
        if (fpes && PyUFunc_GiveFloatingpointErrors("cast", fpes) < 0) {
            return -1;
        }
    }

    return 0;
fail:
    NPY_END_THREADS;
    NPY_cast_info_xfree(&cast_info);
    return -1;
}

/*
 * Assigns the scalar value to every element of the destination raw array
 * where the 'wheremask' value is True.
 *
 * Returns 0 on success, -1 on failure.
 */
NPY_NO_EXPORT int
raw_array_wheremasked_assign_scalar(int ndim, npy_intp const *shape,
        PyArray_Descr *dst_dtype, char *dst_data, npy_intp const *dst_strides,
        PyArray_Descr *src_dtype, char *src_data,
        PyArray_Descr *wheremask_dtype, char *wheremask_data,
        npy_intp const *wheremask_strides, NPY_CASTING casting)
{
    int idim;
    npy_intp shape_it[NPY_MAXDIMS], dst_strides_it[NPY_MAXDIMS];
    npy_intp wheremask_strides_it[NPY_MAXDIMS];
    npy_intp coord[NPY_MAXDIMS];

    int aligned;

    NPY_BEGIN_THREADS_DEF;

    /* Check both uint and true alignment */
    aligned = raw_array_is_aligned(ndim, shape, dst_data, dst_strides,
                                   npy_uint_alignment(dst_dtype->elsize)) &&
              raw_array_is_aligned(ndim, shape, dst_data, dst_strides,
                                   dst_dtype->alignment) &&
              npy_is_aligned(src_data, npy_uint_alignment(src_dtype->elsize)) &&
              npy_is_aligned(src_data, src_dtype->alignment);

    /* Use raw iteration with no heap allocation */
    if (PyArray_PrepareTwoRawArrayIter(
                    ndim, shape,
                    dst_data, dst_strides,
                    wheremask_data, wheremask_strides,
                    &ndim, shape_it,
                    &dst_data, dst_strides_it,
                    &wheremask_data, wheremask_strides_it) < 0) {
        return -1;
    }

    /* Get the function to do the casting */
    NPY_cast_info cast_info;
    if (PyArray_GetMaskedDTypeTransferFunction(aligned,
                        0, dst_strides_it[0], wheremask_strides_it[0],
                        src_dtype, dst_dtype, wheremask_dtype,
                        0,
                        &cast_info) < 0) {
        return -1;
    }
    NPY_ARRAYMETHOD_FLAGS flags = cast_info.method_flags;

    if (!(flags & NPY_METH_NO_FLOATINGPOINT_ERRORS)) {
        npy_clear_floatstatus_barrier(src_data);
    }
    if (!(flags & NPY_METH_REQUIRES_PYAPI)) {
        npy_intp nitems = 1, i;
        for (i = 0; i < ndim; i++) {
            nitems *= shape_it[i];
        }
        NPY_BEGIN_THREADS_THRESHOLDED(nitems);
    }
    if (((int)casting & NPY_SAME_VALUE_CASTING_FLAG) != 0) {
        cast_info.context.flags |= NPY_SAME_VALUE_CONTEXT_FLAG;
    }

    npy_intp strides[2] = {0, dst_strides_it[0]};
    int result = 0;

    NPY_RAW_ITER_START(idim, ndim, coord, shape_it) {
        /* Process the innermost dimension */
        PyArray_MaskedStridedUnaryOp *stransfer;
        stransfer = (PyArray_MaskedStridedUnaryOp *)cast_info.func;

        char *args[2] = {src_data, dst_data};
        result = stransfer(&cast_info.context,
                args, &shape_it[0], strides,
                (npy_bool *)wheremask_data, wheremask_strides_it[0],
                cast_info.auxdata);
        if (result < 0) {
            goto fail;
        }
    } NPY_RAW_ITER_TWO_NEXT(idim, ndim, coord, shape_it,
                            dst_data, dst_strides_it,
                            wheremask_data, wheremask_strides_it);

    NPY_END_THREADS;
    NPY_cast_info_xfree(&cast_info);

    if (!(flags & NPY_METH_NO_FLOATINGPOINT_ERRORS)) {
        int fpes = npy_get_floatstatus_barrier(src_data);
        if (fpes && PyUFunc_GiveFloatingpointErrors("cast", fpes) < 0) {
            return -1;
        }
    }

    return 0;

fail:
    NPY_END_THREADS;
    NPY_cast_info_xfree(&cast_info);
    return -1;
}

static int
assign_scalar_to_array(PyArrayObject *dst,
        PyArray_Descr *src_dtype, char *src_data,
        PyArrayObject *wheremask, NPY_CASTING casting)
{
    if (wheremask == NULL) {
        return raw_array_assign_scalar(PyArray_NDIM(dst), PyArray_DIMS(dst),
                PyArray_DESCR(dst), PyArray_DATA(dst), PyArray_STRIDES(dst),
                src_dtype, src_data, casting);
    }

    npy_intp wheremask_strides[NPY_MAXDIMS];
    if (broadcast_strides(PyArray_NDIM(dst), PyArray_DIMS(dst),
                PyArray_NDIM(wheremask), PyArray_DIMS(wheremask),
                PyArray_STRIDES(wheremask), "where mask",
                wheremask_strides) < 0) {
        return -1;
    }

    return raw_array_wheremasked_assign_scalar(
            PyArray_NDIM(dst), PyArray_DIMS(dst),
            PyArray_DESCR(dst), PyArray_DATA(dst), PyArray_STRIDES(dst),
            src_dtype, src_data,
            PyArray_DESCR(wheremask), PyArray_DATA(wheremask),
            wheremask_strides, casting);
}

/*
 * Convert the scalar once, then broadcast the result.  ndarray.fill passes a
 * Python object to pack using scalar coercion rules.  For a raw scalar,
 * obj is NULL and we cast from src_dtype using the requested casting rule.
 */
static int
assign_scalar_with_temp(PyArrayObject *dst, PyObject *obj,
        PyArray_Descr *src_dtype, char *src_data,
        PyArrayObject *wheremask, NPY_CASTING casting)
{
    /* Finalize the descriptor so StringDType gets a separate arena. */
    PyArray_Descr *dst_dtype = PyArray_DESCR(dst);
    PyArrayDTypeMeta_FinalizeDescriptor *finalize =
            NPY_DT_SLOTS(NPY_DTYPE(dst_dtype))->finalize_descr;
    PyArray_Descr *tmp_dtype = finalize != NULL
            ? finalize(dst_dtype) : (PyArray_Descr *)Py_NewRef(dst_dtype);
    if (tmp_dtype == NULL) {
        return -1;
    }

    /* Use long double to align the stack buffer. */
    size_t n = (tmp_dtype->elsize + sizeof(long double) - 1)
            / sizeof(long double);
    NPY_ALLOC_WORKSPACE(value, long double, 2, n);
    if (value == NULL) {
        Py_DECREF(tmp_dtype);
        return -1;
    }
    if (PyDataType_FLAGCHK(tmp_dtype, NPY_NEEDS_INIT)) {
        memset(value, 0, tmp_dtype->elsize);
    }

    char *tmp_data = (char *)value;
    int res;
    if (obj != NULL) {
        res = PyArray_Pack(tmp_dtype, tmp_data, obj);
    }
    else {
        res = raw_array_assign_scalar(0, NULL, tmp_dtype, tmp_data, NULL,
                src_dtype, src_data, casting);
    }
    if (res == 0) {
        res = assign_scalar_to_array(
                dst, tmp_dtype, tmp_data, wheremask, casting);
    }

    /* A failed conversion can leave some fields holding references. */
    if (PyDataType_REFCHK(tmp_dtype) &&
            PyArray_ClearBuffer(tmp_dtype, tmp_data, 0, 1, 1) < 0) {
        res = -1;
    }
    npy_free_workspace(value);
    Py_DECREF(tmp_dtype);
    return res;
}

/*NUMPY_API*/
NPY_NO_EXPORT int
PyArray_FillWithScalar(PyArrayObject *arr, PyObject *obj)
{
    if (PyArray_FailUnlessWriteable(arr, "assignment destination") < 0) {
        return -1;
    }
    return assign_scalar_with_temp(
            arr, obj, NULL, NULL, NULL, NPY_UNSAFE_CASTING);
}

/*
 * Assigns a scalar value specified by 'src_dtype' and 'src_data'
 * to elements of 'dst'.
 *
 * dst: The destination array.
 * src_dtype: The data type of the source scalar.
 * src_data: The memory element of the source scalar.
 * wheremask: If non-NULL, a boolean mask specifying where to copy.
 * casting: An exception is raised if the assignment violates this
 *          casting rule.
 *
 * This function is implemented in array_assign_scalar.c.
 *
 * Returns 0 on success, -1 on failure.
 */
NPY_NO_EXPORT int
PyArray_AssignRawScalar(PyArrayObject *dst,
                        PyArray_Descr *src_dtype, char *src_data,
                        PyArrayObject *wheremask,
                        NPY_CASTING casting)
{
    npy_intp view_offset = NPY_MIN_INTP;

    if (PyArray_FailUnlessWriteable(dst, "assignment destination") < 0) {
        return -1;
    }

    /* Check the casting rule */
    if (!PyArray_CanCastTypeTo(src_dtype, PyArray_DESCR(dst), casting)) {
        npy_set_invalid_cast_error(
                src_dtype, PyArray_DESCR(dst), casting, NPY_TRUE);
        return -1;
    }

    /*
     * Make a copy of the src data if it isn't a view of the 'dst' dtype
     * or isn't aligned, and the destination we're copying to has
     * more than one element.
     */
    int src_is_view = PyArray_SafeCast(src_dtype, PyArray_DESCR(dst), &view_offset,
                                       NPY_NO_CASTING, 1) && view_offset == 0;
    int src_is_aligned = (npy_is_aligned(src_data, npy_uint_alignment(src_dtype->elsize)) &&
                          npy_is_aligned(src_data, src_dtype->alignment));
    if ((src_is_view && src_is_aligned) || PyArray_SIZE(dst) <= 1) {
        return assign_scalar_to_array(
                dst, src_dtype, src_data, wheremask, casting);
    }

    return assign_scalar_with_temp(
            dst, NULL, src_dtype, src_data, wheremask, casting);
}
