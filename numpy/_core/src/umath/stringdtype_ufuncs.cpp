/* Ufunc implementations for the StringDType class */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
#define _UMATHMODULE

#include "numpy/arrayobject.h"
#include "numpy/ndarraytypes.h"
#include "numpy/npy_math.h"
#include "numpy/ufuncobject.h"

#include "numpyos.h"
#include "gil_utils.h"
#include "dtypemeta.h"
#include "abstractdtypes.h"
#include "dispatching.h"
#include "string_ufuncs.h"
#include "stringdtype_ufuncs.h"
#include "string_buffer.h"
#include "string_fastsearch.h"
#include "templ_common.h" /* for npy_mul_size_with_overflow_size_t */
#include "npy_extint128.h" /* for safe_add, safe_mul */

#include "stringdtype/static_string.h"
#include "stringdtype/dtype.h"
#include "stringdtype/utf8_utils.h"

#include <cstdio>

#define LOAD_TWO_INPUT_STRINGS(CONTEXT)                                            \
        const npy_packed_static_string *ps1 = (npy_packed_static_string *)in1;     \
        npy_static_string s1 = {0, NULL};                                          \
        int s1_isnull = NpyString_load(s1allocator, ps1, &s1);                     \
        const npy_packed_static_string *ps2 = (npy_packed_static_string *)in2;     \
        npy_static_string s2 = {0, NULL};                                          \
        int s2_isnull = NpyString_load(s2allocator, ps2, &s2);                     \
        if (s1_isnull == -1 || s2_isnull == -1) {                                  \
            npy_gil_error(PyExc_MemoryError, "Failed to load string in %s",        \
                          CONTEXT);                                                \
            goto fail;                                                             \
        }                                                                          \


static NPY_CASTING
multiply_resolve_descriptors(
        struct PyArrayMethodObject_tag *NPY_UNUSED(method),
        PyArray_DTypeMeta *const dtypes[], PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[], npy_intp *NPY_UNUSED(view_offset))
{
    PyArray_Descr *ldescr = given_descrs[0];
    PyArray_Descr *rdescr = given_descrs[1];
    PyArray_StringDTypeObject *odescr = NULL;
    PyArray_Descr *out_descr = NULL;

    if (dtypes[0] == &PyArray_StringDType) {
        odescr = (PyArray_StringDTypeObject *)ldescr;
    }
    else {
        odescr = (PyArray_StringDTypeObject *)rdescr;
    }

    if (given_descrs[2] == NULL) {
        out_descr = (PyArray_Descr *)new_stringdtype_instance(
                odescr->na_object, odescr->coerce);
        if (out_descr == NULL) {
            return (NPY_CASTING)-1;
        }
    }
    else {
        Py_INCREF(given_descrs[2]);
        out_descr = given_descrs[2];
    }

    Py_INCREF(ldescr);
    loop_descrs[0] = ldescr;
    Py_INCREF(rdescr);
    loop_descrs[1] = rdescr;
    loop_descrs[2] = out_descr;

    return NPY_NO_CASTING;
}

template <typename T>
static int multiply_loop_core(
        npy_intp N, char *sin, char *iin, char *out,
        npy_intp s_stride, npy_intp i_stride, npy_intp o_stride,
        PyArray_StringDTypeObject *idescr, PyArray_StringDTypeObject *odescr)
{
    PyArray_Descr *descrs[2] =
            {(PyArray_Descr *)idescr, (PyArray_Descr *)odescr};
    npy_string_allocator *allocators[2] = {};
    NpyString_acquire_allocators(2, descrs, allocators);
    npy_string_allocator *iallocator = allocators[0];
    npy_string_allocator *oallocator = allocators[1];
    int has_null = idescr->na_object != NULL;
    int has_nan_na = idescr->has_nan_na;
    int has_string_na = idescr->has_string_na;
    const npy_static_string *default_string = &idescr->default_string;

    while (N--) {
        const npy_packed_static_string *ips =
                (npy_packed_static_string *)sin;
        npy_static_string is = {0, NULL};
        npy_packed_static_string *ops = (npy_packed_static_string *)out;
        int is_isnull = NpyString_load(iallocator, ips, &is);
        if (is_isnull == -1) {
            npy_gil_error(PyExc_MemoryError,
                      "Failed to load string in multiply");
            goto fail;
        }
        else if (is_isnull) {
            if (has_nan_na) {
                if (NpyString_pack_null(oallocator, ops) < 0) {
                    npy_gil_error(PyExc_MemoryError,
                              "Failed to deallocate string in multiply");
                    goto fail;
                }

                sin += s_stride;
                iin += i_stride;
                out += o_stride;
                continue;
            }
            else if (has_string_na || !has_null) {
                is = *(npy_static_string *)default_string;
            }
            else {
                npy_gil_error(PyExc_TypeError,
                          "Cannot multiply null that is not a nan-like "
                          "value");
                goto fail;
            }
        }
        T factor = *(T *)iin;
        size_t cursize = is.size;
        // the overflow check below passes for an empty input regardless of
        // factor, but the copy loop still runs factor times
        if (factor < 1 || cursize == 0) {
            factor = 0;
        }
        // on 32-bit platforms size_t truncates a 64-bit factor
        else if ((npy_uint64)factor > (npy_uint64)PY_SSIZE_T_MAX) {
            npy_gil_error(PyExc_OverflowError,
                      "Overflow encountered in string multiply");
            goto fail;
        }
        size_t newsize;
        int overflowed = npy_mul_with_overflow_size_t(
                &newsize, cursize, factor);
        if (overflowed || newsize > PY_SSIZE_T_MAX) {
            npy_gil_error(PyExc_OverflowError,
                      "Overflow encountered in string multiply");
            goto fail;
        }

        char *buf = NULL;
        npy_static_string os = {0, NULL};
        // in-place
        if (descrs[0] == descrs[1]) {
            buf = (char *)PyMem_RawMalloc(newsize);
            if (buf == NULL) {
                npy_gil_error(PyExc_MemoryError,
                              "Failed to allocate string in multiply");
                goto fail;
            }
        }
        else {
            if (load_new_string(
                        ops, &os, newsize,
                        oallocator, "multiply") == -1) {
                goto fail;
            }
            /* explicitly discard const; initializing new buffer */
            buf = (char *)os.buf;
        }

        for (size_t i = 0; i < (size_t)factor; i++) {
            /* multiply can't overflow because cursize * factor */
            /* has already been checked and doesn't overflow */
            memcpy((char *)buf + i * cursize, is.buf, cursize);
        }

        // clean up temp buffer for in-place operations
        if (descrs[0] == descrs[1]) {
            if (NpyString_pack(oallocator, ops, buf, newsize) < 0) {
                npy_gil_error(PyExc_MemoryError,
                              "Failed to pack string in multiply");
                PyMem_RawFree(buf);
                goto fail;
            }

            PyMem_RawFree(buf);
        }

        sin += s_stride;
        iin += i_stride;
        out += o_stride;
    }
    NpyString_release_allocators(2, allocators);
    return 0;

fail:
    NpyString_release_allocators(2, allocators);
    return -1;
}

template <typename T>
static int multiply_right_strided_loop(
        PyArrayMethod_Context *context, char *const data[],
        npy_intp const dimensions[], npy_intp const strides[],
        NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *idescr =
            (PyArray_StringDTypeObject *)context->descriptors[0];
    PyArray_StringDTypeObject *odescr =
            (PyArray_StringDTypeObject *)context->descriptors[2];
    npy_intp N = dimensions[0];
    char *sin = data[0];
    char *iin = data[1];
    char *out = data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    return multiply_loop_core<T>(
            N, sin, iin, out, in1_stride, in2_stride, out_stride,
            idescr, odescr);
}

template <typename T>
static int multiply_left_strided_loop(
        PyArrayMethod_Context *context, char *const data[],
        npy_intp const dimensions[], npy_intp const strides[],
        NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *idescr =
            (PyArray_StringDTypeObject *)context->descriptors[1];
    PyArray_StringDTypeObject *odescr =
            (PyArray_StringDTypeObject *)context->descriptors[2];
    npy_intp N = dimensions[0];
    char *iin = data[0];
    char *sin = data[1];
    char *out = data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    return multiply_loop_core<T>(
            N, sin, iin, out, in2_stride, in1_stride, out_stride,
            idescr, odescr);
}

static NPY_CASTING
binary_resolve_descriptors(struct PyArrayMethodObject_tag *method,
                           PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
                           PyArray_Descr *const given_descrs[],
                           PyArray_Descr *loop_descrs[],
                           npy_intp *NPY_UNUSED(view_offset))
{
    PyObject *out_na_object = NULL;
    int out_coerce = 1;

    if (stringdtype_common_na_coerce(method->nin, given_descrs,
                                     &out_na_object, &out_coerce) == -1) {
        return (NPY_CASTING)-1;
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    Py_INCREF(given_descrs[1]);
    loop_descrs[1] = given_descrs[1];

    for (int i = method->nin; i < method->nin + method->nout; i++) {
        if (given_descrs[i] == NULL) {
            loop_descrs[i] = (PyArray_Descr *)new_stringdtype_instance(
                    out_na_object, out_coerce);

            if (loop_descrs[i] == NULL) {
                for (int j = 0; j < i; j++) {
                    Py_CLEAR(loop_descrs[j]);
                }
                return (NPY_CASTING)-1;
            }
        }
        else {
            Py_INCREF(given_descrs[i]);
            loop_descrs[i] = given_descrs[i];
        }
    }

    return NPY_NO_CASTING;
}

static int
add_strided_loop(PyArrayMethod_Context *context, char *const data[],
                 npy_intp const dimensions[], npy_intp const strides[],
                 NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *s1descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    PyArray_StringDTypeObject *s2descr = (PyArray_StringDTypeObject *)context->descriptors[1];
    PyArray_StringDTypeObject *odescr = (PyArray_StringDTypeObject *)context->descriptors[2];
    PyArray_StringDTypeObject *nadescr = stringdtype_effective_na_descr(
            context->method->nin, context->descriptors);
    int has_null = nadescr->na_object != NULL;
    int has_nan_na = nadescr->has_nan_na;
    int has_string_na = nadescr->has_string_na;
    const npy_static_string *default_string = &nadescr->default_string;
    npy_intp N = dimensions[0];
    char *in1 = data[0];
    char *in2 = data[1];
    char *out = data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    npy_string_allocator *allocators[3] = {};
    NpyString_acquire_allocators(3, context->descriptors, allocators);
    npy_string_allocator *s1allocator = allocators[0];
    npy_string_allocator *s2allocator = allocators[1];
    npy_string_allocator *oallocator = allocators[2];

    while (N--) {
        LOAD_TWO_INPUT_STRINGS("add")
        char *buf = NULL;
        npy_static_string os = {0, NULL};
        size_t newsize = 0;
        npy_packed_static_string *ops = (npy_packed_static_string *)out;
        if (NPY_UNLIKELY(s1_isnull || s2_isnull)) {
            if (has_nan_na) {
                if (NpyString_pack_null(oallocator, ops) < 0) {
                    npy_gil_error(PyExc_MemoryError,
                                  "Failed to deallocate string in add");
                    goto fail;
                }
                goto next_step;
            }
            else if (has_string_na || !has_null) {
                if (s1_isnull) {
                    s1 = *default_string;
                }
                if (s2_isnull) {
                    s2 = *default_string;
                }
            }
            else {
                npy_gil_error(PyExc_ValueError,
                              "Cannot add null that is not a nan-like value");
                goto fail;
            }
        }

        // check for overflow
        newsize = s1.size + s2.size;
        if (newsize < s1.size) {
            npy_gil_error(PyExc_MemoryError, "Failed to allocate string in add");
            goto fail;
        }

        // in-place
        if (s1descr == odescr || s2descr == odescr) {
            buf = (char *)PyMem_RawMalloc(newsize);

            if (buf == NULL) {
                npy_gil_error(PyExc_MemoryError,
                          "Failed to allocate string in add");
                goto fail;
            }
        }
        else {
            if (load_new_string(ops, &os, newsize, oallocator, "add") == -1) {
                goto fail;
            }
            // explicitly discard const; initializing new buffer
            buf = (char *)os.buf;
        }

        memcpy(buf, s1.buf, s1.size);
        memcpy(buf + s1.size, s2.buf, s2.size);

        // clean up temporary in-place buffer
        if (s1descr == odescr || s2descr == odescr) {
            if (NpyString_pack(oallocator, ops, buf, newsize) < 0) {
                npy_gil_error(PyExc_MemoryError,
                          "Failed to pack output string in add");
                PyMem_RawFree(buf);
                goto fail;
            }

            PyMem_RawFree(buf);
        }

    next_step:
        in1 += in1_stride;
        in2 += in2_stride;
        out += out_stride;
    }
    NpyString_release_allocators(3, allocators);
    return 0;

fail:
    NpyString_release_allocators(3, allocators);
    return -1;
}

static int
add_get_reduction_initial(PyArrayMethod_Context *context,
                          npy_bool NPY_UNUSED(reduction_is_empty),
                          void *initial)
{
    // a zero-filled packed string is the empty string
    memset(initial, 0, context->descriptors[0]->elsize);
    return 1;
}


static int
minimum_maximum_strided_loop(PyArrayMethod_Context *context, char *const data[],
                     npy_intp const dimensions[], npy_intp const strides[],
                     NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ufunc_name = ((PyUFuncObject *)context->caller)->name;
    npy_bool invert = *(npy_bool *)context->method->static_data; // true for maximum
    PyArray_StringDTypeObject *in1_descr =
            ((PyArray_StringDTypeObject *)context->descriptors[0]);
    PyArray_StringDTypeObject *in2_descr =
            ((PyArray_StringDTypeObject *)context->descriptors[1]);
    npy_intp N = dimensions[0];
    char *in1 = data[0];
    char *in2 = data[1];
    char *out = data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    npy_string_allocator *allocators[3] = {};
    NpyString_acquire_allocators(3, context->descriptors, allocators);
    npy_string_allocator *in1_allocator = allocators[0];
    npy_string_allocator *in2_allocator = allocators[1];
    npy_string_allocator *out_allocator = allocators[2];

    while (N--) {
        const npy_packed_static_string *sin1 = (npy_packed_static_string *)in1;
        const npy_packed_static_string *sin2 = (npy_packed_static_string *)in2;
        npy_packed_static_string *sout = (npy_packed_static_string *)out;
        int cmp;
        if (_compare(in1, in2, in1_descr, in2_descr, &cmp) < 0) {
            goto fail;
        }
        if (cmp == 0 && (in1 == out || in2 == out)) {
            goto next_step;
        }
        if ((cmp < 0) ^ invert) {
            // if in and out are the same address, do nothing to avoid a
            // use-after-free
            if (in1 != out) {
                if (copy_string(in1_allocator, out_allocator, sin1, sout,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
        }
        else {
            if (in2 != out) {
                if (copy_string(in2_allocator, out_allocator, sin2, sout,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
        }

      next_step:
        in1 += in1_stride;
        in2 += in2_stride;
        out += out_stride;
    }

    NpyString_release_allocators(3, allocators);
    return 0;

fail:
    NpyString_release_allocators(3, allocators);
    return -1;
}

static int
minimummaximum_strided_loop(PyArrayMethod_Context *context, char *const data[],
                     npy_intp const dimensions[], npy_intp const strides[],
                     NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ufunc_name = ((PyUFuncObject *)context->caller)->name;
    PyArray_StringDTypeObject *in1_descr =
            ((PyArray_StringDTypeObject *)context->descriptors[0]);
    PyArray_StringDTypeObject *in2_descr =
            ((PyArray_StringDTypeObject *)context->descriptors[1]);
    npy_intp N = dimensions[0];
    char *in1 = data[0];
    char *in2 = data[1];
    char *out1 = data[2];
    char *out2 = data[3];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out1_stride = strides[2];
    npy_intp out2_stride = strides[3];

    npy_string_allocator *allocators[4] = {};
    NpyString_acquire_allocators(4, context->descriptors, allocators);
    npy_string_allocator *in1_allocator = allocators[0];
    npy_string_allocator *in2_allocator = allocators[1];
    npy_string_allocator *out1_allocator = allocators[2];
    npy_string_allocator *out2_allocator = allocators[3];

    while (N--) {
        const npy_packed_static_string *sin1 = (npy_packed_static_string *)in1;
        const npy_packed_static_string *sin2 = (npy_packed_static_string *)in2;
        npy_packed_static_string *sout1 = (npy_packed_static_string *)out1;
        npy_packed_static_string *sout2 = (npy_packed_static_string *)out2;
        int cmp;
        if (_compare(in1, in2, in1_descr, in2_descr, &cmp) < 0) {
            goto fail;
        }
        if (cmp == 0 && (in1 == out1 || in2 == out1) && (in1 == out2 || in2 == out2)) {
            goto next_step;
        }
        if (cmp < 0) {
            if (in1 != out1) {
                if (copy_string(in1_allocator, out1_allocator, sin1, sout1,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
            if (in2 != out2) {
                if (copy_string(in2_allocator, out2_allocator, sin2, sout2,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
        }
        else {
            if (in2 != out1) {
                if (copy_string(in2_allocator, out1_allocator, sin2, sout1,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
            if (in1 != out2) {
                if (copy_string(in1_allocator, out2_allocator, sin1, sout2,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
        }

      next_step:
        in1 += in1_stride;
        in2 += in2_stride;
        out1 += out1_stride;
        out2 += out2_stride;
    }

    NpyString_release_allocators(4, allocators);
    return 0;

fail:
    NpyString_release_allocators(4, allocators);
    return -1;
}

static int
minimummaximum_reduce_strided_loop(PyArrayMethod_Context *context, char *const data[],
                     npy_intp const dimensions[], npy_intp const strides[],
                     NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ufunc_name = ((PyUFuncObject *)context->caller)->name;
    PyArray_StringDTypeObject *acc_min_descr =
            ((PyArray_StringDTypeObject *)context->descriptors[0]);
    PyArray_StringDTypeObject *acc_max_descr =
            ((PyArray_StringDTypeObject *)context->descriptors[1]);
    PyArray_StringDTypeObject *in_descr =
            ((PyArray_StringDTypeObject *)context->descriptors[2]);
    npy_intp N = dimensions[0];
    char *acc_min = data[0];
    char *acc_max = data[1];
    char *in = data[2];
    char *out_min = data[3];
    char *out_max = data[4];
    npy_intp acc_min_stride = strides[0];
    npy_intp acc_max_stride = strides[1];
    npy_intp in_stride = strides[2];
    npy_intp out_min_stride = strides[3];
    npy_intp out_max_stride = strides[4];

    npy_string_allocator *allocators[5] = {};
    NpyString_acquire_allocators(5, context->descriptors, allocators);
    npy_string_allocator *acc_min_allocator = allocators[0];
    npy_string_allocator *acc_max_allocator = allocators[1];
    npy_string_allocator *in_allocator = allocators[2];
    npy_string_allocator *out_min_allocator = allocators[3];
    npy_string_allocator *out_max_allocator = allocators[4];

    // In a reduce, order each pair of elements first, then only the smaller
    // one needs comparing with the minimum and the larger one with the
    // maximum: three comparisons for two elements instead of four
    if (acc_min == out_min && acc_max == out_max && acc_min_stride == 0 &&
            acc_max_stride == 0 && out_min_stride == 0 && out_max_stride == 0) {
        for (; N >= 2; N -= 2) {
            char *x = in;
            char *y = in + in_stride;
            in += 2 * in_stride;
            int cmp;
            if (_compare(x, y, in_descr, in_descr, &cmp) < 0) {
                goto fail;
            }
            // on ties keep the first one, like the loop below
            char *lo = cmp <= 0 ? x : y;
            char *hi = cmp < 0 ? y : x;
            int pair_equal = cmp == 0;
            if (_compare(acc_min, lo, acc_min_descr, in_descr, &cmp) < 0) {
                goto fail;
            }
            // both equal the minimum, so they can't change the maximum either
            if (cmp == 0 && pair_equal) {
                continue;
            }
            if (cmp > 0) {
                if (copy_string(in_allocator, out_min_allocator,
                                (npy_packed_static_string *)lo,
                                (npy_packed_static_string *)out_min, ufunc_name) == -1) {
                    goto fail;
                }
            }
            if (_compare(acc_max, hi, acc_max_descr, in_descr, &cmp) < 0) {
                goto fail;
            }
            if (cmp < 0) {
                if (copy_string(in_allocator, out_max_allocator,
                                (npy_packed_static_string *)hi,
                                (npy_packed_static_string *)out_max, ufunc_name) == -1) {
                    goto fail;
                }
            }
        }
    }

    while (N--) {
        const npy_packed_static_string *sacc_min = (npy_packed_static_string *)acc_min;
        const npy_packed_static_string *sacc_max = (npy_packed_static_string *)acc_max;
        const npy_packed_static_string *sin = (npy_packed_static_string *)in;
        npy_packed_static_string *sout_min = (npy_packed_static_string *)out_min;
        npy_packed_static_string *sout_max = (npy_packed_static_string *)out_max;
        int cmp;
        if (_compare(acc_min, in, acc_min_descr, in_descr, &cmp) < 0) {
            goto fail;
        }
        // x equals the minimum, so it can't change the maximum either
        if (cmp == 0 && acc_min == out_min && acc_max == out_max) {
            goto next_step;
        }
        if (cmp < 0) {
            if (acc_min != out_min) {
                if (copy_string(acc_min_allocator, out_min_allocator, sacc_min, sout_min,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
        }
        else {
            if (in != out_min) {
                if (copy_string(in_allocator, out_min_allocator, sin, sout_min,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
        }
        if (_compare(acc_max, in, acc_max_descr, in_descr, &cmp) < 0) {
            goto fail;
        }
        if (cmp < 0) {
            if (in != out_max) {
                if (copy_string(in_allocator, out_max_allocator, sin, sout_max,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
        }
        else {
            if (acc_max != out_max) {
                if (copy_string(acc_max_allocator, out_max_allocator, sacc_max, sout_max,
                                ufunc_name) == -1) {
                    goto fail;
                }
            }
        }

      next_step:
        acc_min += acc_min_stride;
        acc_max += acc_max_stride;
        in += in_stride;
        out_min += out_min_stride;
        out_max += out_max_stride;
    }

    NpyString_release_allocators(5, allocators);
    return 0;

fail:
    NpyString_release_allocators(5, allocators);
    return -1;
}

static int
minimummaximum_get_reduction_loop(PyArrayMethod_Context *context,
                                  int NPY_UNUSED(aligned),
                                  int NPY_UNUSED(move_references),
                                  const npy_intp *NPY_UNUSED(strides),
                                  PyArrayMethod_StridedLoop **out_loop,
                                  NpyAuxData **out_transferdata,
                                  NPY_ARRAYMETHOD_FLAGS *flags)
{
    *out_loop = &minimummaximum_reduce_strided_loop;
    *out_transferdata = NULL;
    *flags = (NPY_ARRAYMETHOD_FLAGS)(context->method->flags & NPY_METH_RUNTIME_FLAGS);
    return 0;
}

static int
string_comparison_strided_loop(PyArrayMethod_Context *context, char *const data[],
                            npy_intp const dimensions[],
                            npy_intp const strides[],
                            NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ufunc_name = ((PyUFuncObject *)context->caller)->name;
    npy_bool res_for_eq = ((npy_bool *)context->method->static_data)[0];
    npy_bool res_for_lt = ((npy_bool *)context->method->static_data)[1];
    npy_bool res_for_gt = ((npy_bool *)context->method->static_data)[2];
    npy_bool res_for_ne = !res_for_eq;
    npy_bool eq_or_ne = res_for_lt == res_for_gt;
    PyArray_StringDTypeObject *nadescr = stringdtype_effective_na_descr(
            context->method->nin, context->descriptors);
    int has_null = nadescr->na_object != NULL;
    int has_nan_na = nadescr->has_nan_na;
    int has_string_na = nadescr->has_string_na;
    const npy_static_string *default_string = &nadescr->default_string;
    npy_intp N = dimensions[0];
    char *in1 = data[0];
    char *in2 = data[1];
    npy_bool *out = (npy_bool *)data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    npy_string_allocator *allocators[2] = {};
    NpyString_acquire_allocators(2, context->descriptors, allocators);
    npy_string_allocator *s1allocator = allocators[0];
    npy_string_allocator *s2allocator = allocators[1];

    while (N--) {
        int cmp;
        LOAD_TWO_INPUT_STRINGS(ufunc_name);
        if (NPY_UNLIKELY(s1_isnull || s2_isnull)) {
            if (has_nan_na) {
                // Like floating-point NaN, only not_equal is true for NA.
                *out = eq_or_ne && res_for_ne;
                goto next_step;
            }
            else if (has_null && !has_string_na) {
                if (eq_or_ne) {
                    if (s1_isnull && s2_isnull) {
                        *out = res_for_eq;
                    }
                    else {
                        *out = res_for_ne;
                    }
                    goto next_step;
                }
                else {
                    npy_gil_error(PyExc_ValueError,
                                  "'%s' not supported for null values that are not "
                                  "nan-like or strings.", ufunc_name);
                    goto fail;
                }
            }
            else {
                if (s1_isnull) {
                    s1 = *default_string;
                }
                if (s2_isnull) {
                    s2 = *default_string;
                }
            }
        }
        cmp = NpyString_cmp(&s1, &s2);
        if (cmp == 0) {
            *out = res_for_eq;
        }
        else if (cmp < 0) {
            *out = res_for_lt;
        }
        else {
            *out = res_for_gt;
        }

    next_step:
        in1 += in1_stride;
        in2 += in2_stride;
        out += out_stride;
    }

    NpyString_release_allocators(2, allocators);

    return 0;

fail:
    NpyString_release_allocators(2, allocators);

    return -1;
}

static NPY_CASTING
string_comparison_resolve_descriptors(
        struct PyArrayMethodObject_tag *method,
        PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
        PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[], npy_intp *NPY_UNUSED(view_offset))
{
    if (stringdtype_common_na_coerce(
                method->nin, given_descrs, NULL, NULL) == -1) {
        return (NPY_CASTING)-1;
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    Py_INCREF(given_descrs[1]);
    loop_descrs[1] = given_descrs[1];
    loop_descrs[2] = PyArray_DescrFromType(NPY_BOOL);  // cannot fail

    return NPY_NO_CASTING;
}

static int
string_isnan_strided_loop(PyArrayMethod_Context *context, char *const data[],
                          npy_intp const dimensions[],
                          npy_intp const strides[],
                          NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    int has_nan_na = descr->has_nan_na;

    npy_intp N = dimensions[0];
    char *in = data[0];
    npy_bool *out = (npy_bool *)data[1];
    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        const npy_packed_static_string *s = (npy_packed_static_string *)in;
        if (has_nan_na && NpyString_isnull(s)) {
            *out = NPY_TRUE;
        }
        else {
            *out = NPY_FALSE;
        }

        in += in_stride;
        out += out_stride;
    }

    return 0;
}

static NPY_CASTING
string_bool_output_resolve_descriptors(
        struct PyArrayMethodObject_tag *NPY_UNUSED(method),
        PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
        PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[], npy_intp *NPY_UNUSED(view_offset))
{
    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    loop_descrs[1] = PyArray_DescrFromType(NPY_BOOL);  // cannot fail

    return NPY_NO_CASTING;
}

static NPY_CASTING
string_intp_output_resolve_descriptors(
        struct PyArrayMethodObject_tag *NPY_UNUSED(method),
        PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
        PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[], npy_intp *NPY_UNUSED(view_offset))
{
    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    loop_descrs[1] = PyArray_DescrFromType(NPY_INTP);  // cannot fail

    return NPY_NO_CASTING;
}

template <ENCODING enc>
using buffer_method = bool (Buffer<enc>::*)();

using utf8_buffer_method = buffer_method<ENCODING::UTF8>;

template <ENCODING enc>
static int
string_bool_output_unary_strided_loop(
        PyArrayMethod_Context *context, char *const data[],
        npy_intp const dimensions[],
        npy_intp const strides[],
        NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ufunc_name = ((PyUFuncObject *)context->caller)->name;
    buffer_method<enc> is_it =
            *(buffer_method<enc> *)(context->method->static_data);
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_string_na = descr->has_string_na;
    int has_nan_na = descr->has_nan_na;
    const npy_static_string *default_string = &descr->default_string;
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];
    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        const npy_packed_static_string *ps = (npy_packed_static_string *)in;

        npy_static_string s = {0, NULL};
        const char *buffer = NULL;
        size_t size = 0;
        Buffer<enc> buf;

        int is_null = NpyString_load(allocator, ps, &s);

        if (is_null == -1) {
            npy_gil_error(PyExc_MemoryError, "Failed to load string in %s", ufunc_name);
            goto fail;
        }

        if (is_null) {
            if (has_nan_na) {
                // NA values are always falsy
                *out = NPY_FALSE;
                goto next_step;
            }
            else if (!has_string_na) {
                npy_gil_error(PyExc_ValueError,
                              "Cannot use the %s function with a null that is "
                              "not a nan-like value", ufunc_name);
                goto fail;
            }
            buffer = default_string->buf;
            size = default_string->size;
        }
        else {
            buffer = s.buf;
            size = s.size;
        }
        buf = Buffer<enc>((char *)buffer, size);
        *(npy_bool *)out = (buf.*is_it)();

      next_step:
        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);

    return 0;
fail:
    NpyString_release_allocator(allocator);

    return -1;
}

template <ENCODING enc>
static int
string_strlen_strided_loop(PyArrayMethod_Context *context, char *const data[],
                           npy_intp const dimensions[],
                           npy_intp const strides[],
                           NpyAuxData *auxdata)
{
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_string_na = descr->has_string_na;
    const npy_static_string *default_string = &descr->default_string;

    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];
    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        const npy_packed_static_string *ps = (npy_packed_static_string *)in;

        npy_static_string s = {0, NULL};
        const char *buffer = NULL;
        size_t size = 0;
        Buffer<enc> buf;
        int is_null = NpyString_load(allocator, ps, &s);

        if (is_null == -1) {
            npy_gil_error(PyExc_MemoryError, "Failed to load string in str_len");
            goto fail;
        }

        if (is_null) {
            if (!has_string_na) {
                npy_gil_error(PyExc_ValueError,
                              "The length of a null string is undefined");
                goto next_step;
            }
            buffer = default_string->buf;
            size = default_string->size;
        }
        else {
            buffer = s.buf;
            size = s.size;
        }
        buf = Buffer<enc>((char *)buffer, size);
        *(npy_intp *)out = buf.num_codepoints();

      next_step:
        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);

    return 0;
fail:
    NpyString_release_allocator(allocator);

    return -1;
}

static int
string_findlike_promoter(PyObject *NPY_UNUSED(ufunc),
        PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    new_op_dtypes[0] = NPY_DT_NewRef(&PyArray_StringDType);
    new_op_dtypes[1] = NPY_DT_NewRef(&PyArray_StringDType);
    new_op_dtypes[2] = NPY_DT_NewRef(&PyArray_Int64DType);
    new_op_dtypes[3] = NPY_DT_NewRef(&PyArray_Int64DType);
    new_op_dtypes[4] = PyArray_DTypeFromTypeNum(NPY_DEFAULT_INT);
    return 0;
}

static NPY_CASTING
string_findlike_resolve_descriptors(
        struct PyArrayMethodObject_tag *method,
        PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
        PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[],
        npy_intp *NPY_UNUSED(view_offset))
{
    if (stringdtype_common_na_coerce(
                method->nin, given_descrs, NULL, NULL) == -1) {
        return (NPY_CASTING)-1;
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    Py_INCREF(given_descrs[1]);
    loop_descrs[1] = given_descrs[1];
    Py_INCREF(given_descrs[2]);
    loop_descrs[2] = given_descrs[2];
    Py_INCREF(given_descrs[3]);
    loop_descrs[3] = given_descrs[3];
    if (given_descrs[4] == NULL) {
        loop_descrs[4] = PyArray_DescrFromType(NPY_DEFAULT_INT);
    }
    else {
        Py_INCREF(given_descrs[4]);
        loop_descrs[4] = given_descrs[4];
    }

    return NPY_NO_CASTING;
}

static int
string_startswith_endswith_promoter(
        PyObject *NPY_UNUSED(ufunc),
        PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    new_op_dtypes[0] = NPY_DT_NewRef(&PyArray_StringDType);
    new_op_dtypes[1] = NPY_DT_NewRef(&PyArray_StringDType);
    new_op_dtypes[2] = NPY_DT_NewRef(&PyArray_Int64DType);
    new_op_dtypes[3] = NPY_DT_NewRef(&PyArray_Int64DType);
    new_op_dtypes[4] = PyArray_DTypeFromTypeNum(NPY_BOOL);
    return 0;
}

static NPY_CASTING
string_startswith_endswith_resolve_descriptors(
        struct PyArrayMethodObject_tag *method,
        PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
        PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[],
        npy_intp *NPY_UNUSED(view_offset))
{
    if (stringdtype_common_na_coerce(
                method->nin, given_descrs, NULL, NULL) == -1) {
        return (NPY_CASTING)-1;
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    Py_INCREF(given_descrs[1]);
    loop_descrs[1] = given_descrs[1];
    Py_INCREF(given_descrs[2]);
    loop_descrs[2] = given_descrs[2];
    Py_INCREF(given_descrs[3]);
    loop_descrs[3] = given_descrs[3];
    if (given_descrs[4] == NULL) {
        loop_descrs[4] = PyArray_DescrFromType(NPY_BOOL);
    }
    else {
        Py_INCREF(given_descrs[4]);
        loop_descrs[4] = given_descrs[4];
    }

    return NPY_NO_CASTING;
}

template <ENCODING enc>
using find_like_function = npy_intp (Buffer<enc>, Buffer<enc>, npy_int64, npy_int64);

template <ENCODING enc>
static int
string_findlike_strided_loop(PyArrayMethod_Context *context,
                         char *const data[],
                         npy_intp const dimensions[],
                         npy_intp const strides[],
                         NpyAuxData *auxdata)
{
    const char *ufunc_name = ((PyUFuncObject *)context->caller)->name;
    find_like_function<enc> *function =
            *(find_like_function<enc> *)(context->method->static_data);
    PyArray_StringDTypeObject *nadescr = stringdtype_effective_na_descr(
            context->method->nin, context->descriptors);

    int has_null = nadescr->na_object != NULL;
    int has_string_na = nadescr->has_string_na;
    const npy_static_string *default_string = &nadescr->default_string;

    npy_string_allocator *allocators[2] = {};
    NpyString_acquire_allocators(2, context->descriptors, allocators);
    npy_string_allocator *s1allocator = allocators[0];
    npy_string_allocator *s2allocator = allocators[1];

    char *in1 = data[0];
    char *in2 = data[1];
    char *in3 = data[2];
    char *in4 = data[3];
    char *out = data[4];

    npy_intp N = dimensions[0];

    while (N--) {
        LOAD_TWO_INPUT_STRINGS(ufunc_name);
        if (NPY_UNLIKELY(s1_isnull || s2_isnull)) {
            if (has_null && !has_string_na) {
                npy_gil_error(PyExc_ValueError,
                              "'%s' not supported for null values that are not "
                              "strings.", ufunc_name);
                goto fail;
            }
            else {
                if (s1_isnull) {
                    s1 = *default_string;
                }
                if (s2_isnull) {
                    s2 = *default_string;
                }
            }
        }

        npy_int64 start = *(npy_int64 *)in3;
        npy_int64 end = *(npy_int64 *)in4;

        Buffer<enc> buf1((char *)s1.buf, s1.size);
        Buffer<enc> buf2((char *)s2.buf, s2.size);

        npy_intp pos = function(buf1, buf2, start, end);
        if (pos == -2) {
            goto fail;
        }
        *(npy_intp *)out = pos;

        in1 += strides[0];
        in2 += strides[1];
        in3 += strides[2];
        in4 += strides[3];
        out += strides[4];
    }

    NpyString_release_allocators(2, allocators);

    return 0;

fail:
    NpyString_release_allocators(2, allocators);

    return -1;
}

static int
string_startswith_endswith_strided_loop(PyArrayMethod_Context *context,
                               char *const data[],
                               npy_intp const dimensions[],
                               npy_intp const strides[],
                               NpyAuxData *auxdata)
{
    const char *ufunc_name = ((PyUFuncObject *)context->caller)->name;
    STARTPOSITION startposition = *(STARTPOSITION *)context->method->static_data;
    PyArray_StringDTypeObject *nadescr = stringdtype_effective_na_descr(
            context->method->nin, context->descriptors);

    int has_null = nadescr->na_object != NULL;
    int has_string_na = nadescr->has_string_na;
    int has_nan_na = nadescr->has_nan_na;
    const npy_static_string *default_string = &nadescr->default_string;

    npy_string_allocator *allocators[2] = {};
    NpyString_acquire_allocators(2, context->descriptors, allocators);
    npy_string_allocator *s1allocator = allocators[0];
    npy_string_allocator *s2allocator = allocators[1];

    char *in1 = data[0];
    char *in2 = data[1];
    char *in3 = data[2];
    char *in4 = data[3];
    char *out = data[4];

    npy_intp N = dimensions[0];

    while (N--) {
        LOAD_TWO_INPUT_STRINGS(ufunc_name);
        if (NPY_UNLIKELY(s1_isnull || s2_isnull)) {
            if (has_null && !has_string_na) {
                if (has_nan_na) {
                    // nulls are always falsey for this operation.
                    *(npy_bool *)out = 0;
                    goto next_step;
                }
                else {
                    npy_gil_error(PyExc_ValueError,
                                  "'%s' not supported for null values that "
                                  "are not nan-like or strings.", ufunc_name);
                    goto fail;
                }
            }
            else {
                if (s1_isnull) {
                    s1 = *default_string;
                }
                if (s2_isnull) {
                    s2 = *default_string;
                }
            }
        }
        {
            npy_int64 start = *(npy_int64 *)in3;
            npy_int64 end = *(npy_int64 *)in4;

            Buffer<ENCODING::UTF8> buf1((char *)s1.buf, s1.size);
            Buffer<ENCODING::UTF8> buf2((char *)s2.buf, s2.size);

            npy_bool match = tailmatch<ENCODING::UTF8>(buf1, buf2, start, end,
                                                       startposition);
            *(npy_bool *)out = match;
        }

      next_step:

        in1 += strides[0];
        in2 += strides[1];
        in3 += strides[2];
        in4 += strides[3];
        out += strides[4];
    }

    NpyString_release_allocators(2, allocators);

    return 0;

fail:
    NpyString_release_allocators(2, allocators);

    return -1;
}

static int
all_strings_promoter(PyObject *ufunc,
                     PyArray_DTypeMeta *const op_dtypes[],
                     PyArray_DTypeMeta *const signature[],
                     PyArray_DTypeMeta *new_op_dtypes[])
{
    int nargs = ((PyUFuncObject *)ufunc)->nargs;
    int has_string = 0;
    int unicode_forced = 1;
    for (int i = 0; i < nargs; i++) {
        has_string |= op_dtypes[i] == &PyArray_StringDType;
        unicode_forced &= signature[i] == &PyArray_UnicodeDType;
    }
    if (!has_string) {
        /*
         * This promoter was triggered with only unicode arguments, so use
         * unicode.  This can happen due to `dtype=` support which sets the
         * output DType/signature.
         */
        for (int i = 0; i < nargs; i++) {
            new_op_dtypes[i] = NPY_DT_NewRef(&PyArray_UnicodeDType);
        }
        return 0;
    }
    if (unicode_forced) {
        /* Unicode forced, but didn't override a string input: invalid */
        return -1;
    }
    for (int i = 0; i < nargs; i++) {
        new_op_dtypes[i] = NPY_DT_NewRef(&PyArray_StringDType);
    }
    return 0;
}

NPY_NO_EXPORT int
string_lrstrip_chars_strided_loop(
        PyArrayMethod_Context *context, char *const data[],
        npy_intp const dimensions[],
        npy_intp const strides[],
        NpyAuxData *auxdata)
{
    const char *ufunc_name = ((PyUFuncObject *)context->caller)->name;
    STRIPTYPE striptype = *(STRIPTYPE *)context->method->static_data;
    PyArray_StringDTypeObject *nadescr = stringdtype_effective_na_descr(
            context->method->nin, context->descriptors);
    int has_null = nadescr->na_object != NULL;
    int has_string_na = nadescr->has_string_na;
    int has_nan_na = nadescr->has_nan_na;

    const npy_static_string *default_string = &nadescr->default_string;
    npy_intp N = dimensions[0];
    char *in1 = data[0];
    char *in2 = data[1];
    char *out = data[2];

    npy_string_allocator *allocators[3] = {};
    NpyString_acquire_allocators(3, context->descriptors, allocators);
    npy_string_allocator *s1allocator = allocators[0];
    npy_string_allocator *s2allocator = allocators[1];
    npy_string_allocator *oallocator = allocators[2];

    while (N--) {
        LOAD_TWO_INPUT_STRINGS(ufunc_name);
        npy_packed_static_string *ops = (npy_packed_static_string *)out;

        if (NPY_UNLIKELY(s1_isnull || s2_isnull)) {
            if (has_string_na || !has_null) {
                if (s1_isnull) {
                    s1 = *default_string;
                }
                if (s2_isnull) {
                    s2 = *default_string;
                }
            }
            else if (has_nan_na) {
                if (s2_isnull) {
                    npy_gil_error(PyExc_ValueError,
                                  "Cannot use a null string that is not a "
                                  "string as the %s delimiter", ufunc_name);
                }
                if (s1_isnull) {
                    if (NpyString_pack_null(oallocator, ops) < 0) {
                        npy_gil_error(PyExc_MemoryError,
                                      "Failed to deallocate string in %s",
                                      ufunc_name);
                        goto fail;
                    }
                    goto next_step;
                }
            }
            else {
                npy_gil_error(PyExc_ValueError,
                              "Can only strip null values that are strings "
                              "or NaN-like values");
                goto fail;
            }
        }
        {
            char *new_buf = (char *)PyMem_RawMalloc(s1.size);
            if (new_buf == NULL) {
                npy_gil_error(PyExc_MemoryError,
                              "Failed to allocate string in %s", ufunc_name);
                goto fail;
            }
            Buffer<ENCODING::UTF8> buf1((char *)s1.buf, s1.size);
            Buffer<ENCODING::UTF8> buf2((char *)s2.buf, s2.size);
            Buffer<ENCODING::UTF8> outbuf(new_buf, s1.size);
            size_t new_buf_size = string_lrstrip_chars
                    (buf1, buf2, outbuf, striptype);

            if (NpyString_pack(oallocator, ops, new_buf, new_buf_size) < 0) {
                npy_gil_error(PyExc_MemoryError, "Failed to pack string in %s",
                              ufunc_name);
                PyMem_RawFree(new_buf);
                goto fail;
            }

            PyMem_RawFree(new_buf);
        }
      next_step:

        in1 += strides[0];
        in2 += strides[1];
        out += strides[2];
    }

    NpyString_release_allocators(3, allocators);
    return 0;

fail:
    NpyString_release_allocators(3, allocators);
    return -1;

}

static NPY_CASTING
strip_whitespace_resolve_descriptors(
        struct PyArrayMethodObject_tag *NPY_UNUSED(method),
        PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
        PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[],
        npy_intp *NPY_UNUSED(view_offset))
{
    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];

    PyArray_Descr *out_descr = NULL;

    if (given_descrs[1] == NULL) {
        out_descr = (PyArray_Descr *)new_stringdtype_instance(
                ((PyArray_StringDTypeObject *)given_descrs[0])->na_object,
                ((PyArray_StringDTypeObject *)given_descrs[0])->coerce);

        if (out_descr == NULL) {
            return (NPY_CASTING)-1;
        }
    }
    else {
        Py_INCREF(given_descrs[1]);
        out_descr = given_descrs[1];
    }

    loop_descrs[1] = out_descr;

    return NPY_NO_CASTING;
}

template <ENCODING enc>
static int
string_lrstrip_whitespace_strided_loop(
        PyArrayMethod_Context *context,
        char *const data[], npy_intp const dimensions[],
        npy_intp const strides[], NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ufunc_name = ((PyUFuncObject *)context->caller)->name;
    STRIPTYPE striptype = *(STRIPTYPE *)context->method->static_data;
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    int has_null = descr->na_object != NULL;
    int has_string_na = descr->has_string_na;
    int has_nan_na = descr->has_nan_na;
    const npy_static_string *default_string = &descr->default_string;

    npy_string_allocator *allocators[2] = {};
    NpyString_acquire_allocators(2, context->descriptors, allocators);
    npy_string_allocator *allocator = allocators[0];
    npy_string_allocator *oallocator = allocators[1];

    char *in = data[0];
    char *out = data[1];

    npy_intp N = dimensions[0];

    while (N--) {
        const npy_packed_static_string *ps = (npy_packed_static_string *)in;
        npy_static_string s = {0, NULL};
        int s_isnull = NpyString_load(allocator, ps, &s);

        if (s_isnull == -1) {
            npy_gil_error(PyExc_MemoryError, "Failed to load string in %s",
                          ufunc_name);
            goto fail;
        }

        npy_packed_static_string *ops = (npy_packed_static_string *)out;

        if (NPY_UNLIKELY(s_isnull)) {
            if (has_string_na || !has_null) {
                s = *default_string;
            }
            else if (has_nan_na) {
                if (NpyString_pack_null(oallocator, ops) < 0) {
                    npy_gil_error(PyExc_MemoryError,
                                  "Failed to deallocate string in %s",
                                  ufunc_name);
                    goto fail;
                }
                goto next_step;
            }
            else {
                npy_gil_error(PyExc_ValueError,
                              "Can only strip null values that are strings or "
                              "NaN-like values");
                goto fail;
            }
        }
        {
            char *new_buf = (char *)PyMem_RawMalloc(s.size);
            if (new_buf == NULL) {
                npy_gil_error(PyExc_MemoryError,
                              "Failed to allocate string in %s", ufunc_name);
                goto fail;
            }
            Buffer<enc> buf((char *)s.buf, s.size);
            Buffer<enc> outbuf(new_buf, s.size);
            size_t new_buf_size = string_lrstrip_whitespace(
                    buf, outbuf, striptype);

            if (NpyString_pack(oallocator, ops, new_buf, new_buf_size) < 0) {
                npy_gil_error(PyExc_MemoryError, "Failed to pack string in %s",
                              ufunc_name);
                PyMem_RawFree(new_buf);
                goto fail;
            }

            PyMem_RawFree(new_buf);
        }

      next_step:

        in += strides[0];
        out += strides[1];
    }

    NpyString_release_allocators(2, allocators);

    return 0;

  fail:
    NpyString_release_allocators(2, allocators);

    return -1;

}

static int
string_replace_promoter(PyObject *NPY_UNUSED(ufunc),
                        PyArray_DTypeMeta *const op_dtypes[],
                        PyArray_DTypeMeta *const signature[],
                        PyArray_DTypeMeta *new_op_dtypes[])
{
    new_op_dtypes[0] = NPY_DT_NewRef(&PyArray_StringDType);
    new_op_dtypes[1] = NPY_DT_NewRef(&PyArray_StringDType);
    new_op_dtypes[2] = NPY_DT_NewRef(&PyArray_StringDType);
    new_op_dtypes[3] = NPY_DT_NewRef(&PyArray_Int64DType);
    new_op_dtypes[4] = NPY_DT_NewRef(&PyArray_StringDType);
    return 0;
}

static NPY_CASTING
replace_resolve_descriptors(struct PyArrayMethodObject_tag *method,
                            PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
                            PyArray_Descr *const given_descrs[],
                            PyArray_Descr *loop_descrs[],
                            npy_intp *NPY_UNUSED(view_offset))
{
    PyObject *out_na_object = NULL;
    int out_coerce = 1;

    if (stringdtype_common_na_coerce(method->nin, given_descrs,
                                     &out_na_object, &out_coerce) == -1) {
        return (NPY_CASTING)-1;
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    Py_INCREF(given_descrs[1]);
    loop_descrs[1] = given_descrs[1];
    Py_INCREF(given_descrs[2]);
    loop_descrs[2] = given_descrs[2];
    Py_INCREF(given_descrs[3]);
    loop_descrs[3] = given_descrs[3];

    PyArray_Descr *out_descr = NULL;

    if (given_descrs[4] == NULL) {
        out_descr = (PyArray_Descr *)new_stringdtype_instance(
                out_na_object, out_coerce);

        if (out_descr == NULL) {
            return (NPY_CASTING)-1;
        }
    }
    else {
        Py_INCREF(given_descrs[4]);
        out_descr = given_descrs[4];
    }

    loop_descrs[4] = out_descr;

    return NPY_NO_CASTING;
}


template <ENCODING enc>
static int
write_replacement(Buffer<enc> buf1, Buffer<enc> buf2, Buffer<enc> buf3,
                  npy_int64 in_count, bool shares_allocator, npy_packed_static_string *ops,
                  npy_string_allocator *oallocator)
{
    if (in_count < 0) {
        in_count = NPY_MAX_INT64;
    }
    npy_intp max_count = (npy_intp)Py_MIN(in_count, PY_SSIZE_T_MAX);
    size_t count = buffer_count(buf1, buf2, max_count);

    // matches don't overlap, so count * size2 <= size1
    size_t size1 = buf1.after - buf1.buf;
    size_t size2 = buf2.after - buf2.buf;
    size_t added;
    int overflow = npy_mul_with_overflow_size_t(&added, count, buf3.after - buf3.buf);
    size_t new_size = size1 - count * size2 + added;
    if (overflow || new_size < added) {
        npy_gil_error(PyExc_MemoryError, "Failed to allocate string in replace");
        return -1;
    }

    char *new_buf = NULL;
    if (shares_allocator) {
        new_buf = (char *)PyMem_RawMalloc(new_size);
        if (new_buf == NULL) {
            npy_gil_error(PyExc_MemoryError, "Failed to allocate string in replace");
            return -1;
        }
    }
    else {
        npy_static_string os = {0, NULL};
        if (load_new_string(ops, &os, new_size, oallocator, "replace") < 0) {
            return -1;
        }
        /* explicitly discard const; initializing new buffer */
        new_buf = (char *)os.buf;
    }

    if (count == 0) {
        memcpy(new_buf, buf1.buf, size1);
    }
    else {
        string_replace(buf1, buf2, buf3, count, Buffer<enc>(new_buf, new_size));
    }

    if (shares_allocator) {
        int res = NpyString_pack(oallocator, ops, new_buf, new_size);
        PyMem_RawFree(new_buf);
        if (res < 0) {
            npy_gil_error(PyExc_MemoryError, "Failed to pack string in replace");
            return -1;
        }
    }
    return 0;
}

template <ENCODING enc>
static int
string_replace_strided_loop(
        PyArrayMethod_Context *context,
        char *const data[], npy_intp const dimensions[],
        npy_intp const strides[], NpyAuxData *NPY_UNUSED(auxdata))
{
    char *in1 = data[0];
    char *in2 = data[1];
    char *in3 = data[2];
    char *in4 = data[3];
    char *out = data[4];

    npy_intp N = dimensions[0];

    PyArray_StringDTypeObject *nadescr = stringdtype_effective_na_descr(
            context->method->nin, context->descriptors);
    int has_null = nadescr->na_object != NULL;
    int has_string_na = nadescr->has_string_na;
    int has_nan_na = nadescr->has_nan_na;
    const npy_static_string *default_string = &nadescr->default_string;


    npy_string_allocator *allocators[5] = {};
    NpyString_acquire_allocators(5, context->descriptors, allocators);
    npy_string_allocator *i1allocator = allocators[0];
    npy_string_allocator *i2allocator = allocators[1];
    npy_string_allocator *i3allocator = allocators[2];
    // allocators[3] is NULL
    npy_string_allocator *oallocator = allocators[4];

    // The output shares an input's arena, and allocating the output
    // can reallocate the arena, leaving the loaded input buffers dangling
    bool shares_allocator = (context->descriptors[0] == context->descriptors[4] ||
                     context->descriptors[1] == context->descriptors[4] ||
                     context->descriptors[2] == context->descriptors[4]);

    while (N--) {
        const npy_packed_static_string *i1ps = (npy_packed_static_string *)in1;
        npy_static_string i1s = {0, NULL};
        const npy_packed_static_string *i2ps = (npy_packed_static_string *)in2;
        npy_static_string i2s = {0, NULL};
        const npy_packed_static_string *i3ps = (npy_packed_static_string *)in3;
        npy_static_string i3s = {0, NULL};
        npy_packed_static_string *ops = (npy_packed_static_string *)out;

        int i1_isnull = NpyString_load(i1allocator, i1ps, &i1s);
        int i2_isnull = NpyString_load(i2allocator, i2ps, &i2s);
        int i3_isnull = NpyString_load(i3allocator, i3ps, &i3s);

        if (i1_isnull == -1 || i2_isnull == -1 || i3_isnull == -1) {
            npy_gil_error(PyExc_MemoryError, "Failed to load string in replace");
            goto fail;
        }
        else if (i1_isnull || i2_isnull || i3_isnull) {
            if (has_null && !has_string_na) {
                if (i2_isnull || i3_isnull) {
                    npy_gil_error(PyExc_ValueError,
                                  "Null values are not supported as search "
                                  "patterns or replacement strings for "
                                  "replace");
                    goto fail;
                }
                else if (i1_isnull) {
                    if (has_nan_na) {
                        if (NpyString_pack_null(oallocator, ops) < 0) {
                            npy_gil_error(PyExc_MemoryError,
                                          "Failed to deallocate string in replace");
                            goto fail;
                        }
                        goto next_step;
                    }
                    else {
                        npy_gil_error(PyExc_ValueError,
                                      "Only string or NaN-like null strings can "
                                      "be used as search strings for replace");
                        goto fail;
                    }
                }
            }
            else {
                if (i1_isnull) {
                    i1s = *default_string;
                }
                if (i2_isnull) {
                    i2s = *default_string;
                }
                if (i3_isnull) {
                    i3s = *default_string;
                }
            }
        }

        if (write_replacement(Buffer<enc>((char *)i1s.buf, i1s.size),
                              Buffer<enc>((char *)i2s.buf, i2s.size),
                              Buffer<enc>((char *)i3s.buf, i3s.size),
                              *(npy_int64 *)in4, shares_allocator, ops, oallocator) < 0) {
            goto fail;
        }
      next_step:

        in1 += strides[0];
        in2 += strides[1];
        in3 += strides[2];
        in4 += strides[3];
        out += strides[4];
    }

    NpyString_release_allocators(5, allocators);
    return 0;

  fail:
    NpyString_release_allocators(5, allocators);
    return -1;
}


static NPY_CASTING expandtabs_resolve_descriptors(
        struct PyArrayMethodObject_tag *NPY_UNUSED(method),
        PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
        PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[],
        npy_intp *NPY_UNUSED(view_offset))
{
    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    Py_INCREF(given_descrs[1]);
    loop_descrs[1] = given_descrs[1];
    PyArray_Descr *out_descr = NULL;
    PyArray_StringDTypeObject *idescr =
            (PyArray_StringDTypeObject *)given_descrs[0];

    if (given_descrs[2] == NULL) {
        out_descr = (PyArray_Descr *)new_stringdtype_instance(
                idescr->na_object, idescr->coerce);
        if (out_descr == NULL) {
            return (NPY_CASTING)-1;
        }
    }
    else {
        Py_INCREF(given_descrs[2]);
        out_descr = given_descrs[2];
    }
    loop_descrs[2] = out_descr;
    return NPY_NO_CASTING;
}


static int
string_expandtabs_strided_loop(PyArrayMethod_Context *context,
                               char *const data[],
                               npy_intp const dimensions[],
                               npy_intp const strides[],
                               NpyAuxData *NPY_UNUSED(auxdata))
{
    char *in1 = data[0];
    char *in2 = data[1];
    char *out = data[2];

    npy_intp N = dimensions[0];

    PyArray_StringDTypeObject *descr0 =
            (PyArray_StringDTypeObject *)context->descriptors[0];
    int has_string_na = descr0->has_string_na;
    const npy_static_string *default_string = &descr0->default_string;


    npy_string_allocator *allocators[3] = {};
    NpyString_acquire_allocators(3, context->descriptors, allocators);
    npy_string_allocator *iallocator = allocators[0];
    // allocators[1] is NULL
    npy_string_allocator *oallocator = allocators[2];

    while (N--) {
        const npy_packed_static_string *ips = (npy_packed_static_string *)in1;
        npy_packed_static_string *ops = (npy_packed_static_string *)out;
        npy_static_string is = {0, NULL};
        npy_int64 tabsize = *(npy_int64 *)in2;

        int isnull = NpyString_load(iallocator, ips, &is);

        if (isnull == -1) {
            npy_gil_error(
                    PyExc_MemoryError, "Failed to load string in expandtabs");
            goto fail;
        }
        else if (isnull) {
            if (!has_string_na) {
                npy_gil_error(PyExc_ValueError,
                              "Null values are not supported arguments for "
                              "expandtabs");
                goto fail;
            }
            else {
                is = *default_string;
            }
        }

        Buffer<ENCODING::UTF8> buf((char *)is.buf, is.size);
        npy_intp new_buf_size = string_expandtabs_length(buf, tabsize);

        if (new_buf_size < 0) {
            goto fail;
        }

        char *new_buf = (char *)PyMem_RawCalloc(new_buf_size, 1);
        if (new_buf == NULL) {
            npy_gil_error(PyExc_MemoryError,
                          "Failed to allocate string in expandtabs");
            goto fail;
        }
        Buffer<ENCODING::UTF8> outbuf(new_buf, new_buf_size);

        string_expandtabs(buf, tabsize, outbuf);

        if (NpyString_pack(oallocator, ops, new_buf, new_buf_size) < 0) {
            npy_gil_error(
                    PyExc_MemoryError, "Failed to pack string in expandtabs");
            PyMem_RawFree(new_buf);
            goto fail;
        }

        PyMem_RawFree(new_buf);

        in1 += strides[0];
        in2 += strides[1];
        out += strides[2];
    }

    NpyString_release_allocators(3, allocators);
    return 0;

  fail:
    NpyString_release_allocators(3, allocators);
    return -1;
}

static int
string_center_ljust_rjust_promoter(
        PyObject *NPY_UNUSED(ufunc),
        PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    new_op_dtypes[0] = NPY_DT_NewRef(&PyArray_StringDType);
    new_op_dtypes[1] = NPY_DT_NewRef(&PyArray_Int64DType);
    new_op_dtypes[2] = NPY_DT_NewRef(&PyArray_StringDType);
    new_op_dtypes[3] = NPY_DT_NewRef(&PyArray_StringDType);
    return 0;
}

static NPY_CASTING
center_ljust_rjust_resolve_descriptors(
        struct PyArrayMethodObject_tag *method,
        PyArray_DTypeMeta *const dtypes[], PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[], npy_intp *NPY_UNUSED(view_offset))
{
    PyObject *out_na_object = NULL;
    int out_coerce = 1;

    if (stringdtype_common_na_coerce(method->nin, given_descrs,
                                     &out_na_object, &out_coerce) == -1) {
        return (NPY_CASTING)-1;
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    Py_INCREF(given_descrs[1]);
    loop_descrs[1] = given_descrs[1];
    Py_INCREF(given_descrs[2]);
    loop_descrs[2] = given_descrs[2];

    PyArray_Descr *out_descr = NULL;

    if (given_descrs[3] == NULL) {
        out_descr = (PyArray_Descr *)new_stringdtype_instance(
                out_na_object, out_coerce);

        if (out_descr == NULL) {
            return (NPY_CASTING)-1;
        }
    }
    else {
        Py_INCREF(given_descrs[3]);
        out_descr = given_descrs[3];
    }

    loop_descrs[3] = out_descr;

    return NPY_NO_CASTING;
}


static int
center_ljust_rjust_strided_loop(PyArrayMethod_Context *context,
                                char *const data[],
                                npy_intp const dimensions[],
                                npy_intp const strides[],
                                NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *nadescr = stringdtype_effective_na_descr(
            context->method->nin, context->descriptors);
    int has_null = nadescr->na_object != NULL;
    int has_nan_na = nadescr->has_nan_na;
    int has_string_na = nadescr->has_string_na;
    const npy_static_string *default_string = &nadescr->default_string;
    npy_intp N = dimensions[0];
    char *in1 = data[0];
    char *in2 = data[1];
    char *in3 = data[2];
    char *out = data[3];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp in3_stride = strides[2];
    npy_intp out_stride = strides[3];

    npy_string_allocator *allocators[4] = {};
    NpyString_acquire_allocators(4, context->descriptors, allocators);
    npy_string_allocator *s1allocator = allocators[0];
    // allocators[1] is NULL
    npy_string_allocator *s2allocator = allocators[2];
    npy_string_allocator *oallocator = allocators[3];

    JUSTPOSITION pos = *(JUSTPOSITION *)(context->method->static_data);
    const char* ufunc_name = ((PyUFuncObject *)context->caller)->name;

    while (N--) {
        const npy_packed_static_string *ps1 = (npy_packed_static_string *)in1;
        npy_static_string s1 = {0, NULL};
        int s1_isnull = NpyString_load(s1allocator, ps1, &s1);
        const npy_packed_static_string *ps2 = (npy_packed_static_string *)in3;
        npy_static_string s2 = {0, NULL};
        int s2_isnull = NpyString_load(s2allocator, ps2, &s2);
        npy_static_string os = {0, NULL};
        npy_packed_static_string *ops = (npy_packed_static_string *)out;
        if (s1_isnull == -1 || s2_isnull == -1) {
            npy_gil_error(PyExc_MemoryError, "Failed to load string in %s",
                          ufunc_name);
            goto fail;
        }
        if (NPY_UNLIKELY(s1_isnull || s2_isnull)) {
            if (has_nan_na) {
                if (NpyString_pack_null(oallocator, ops) < 0) {
                    npy_gil_error(PyExc_MemoryError,
                                  "Failed to deallocate string in %s",
                                  ufunc_name);
                    goto fail;
                }
                goto next_step;
            }
            else if (has_string_na || !has_null) {
                if (s1_isnull) {
                    s1 = *default_string;
                }
                if (s2_isnull) {
                    s2 = *default_string;
                }
            }
            else {
                npy_gil_error(PyExc_ValueError,
                              "Cannot %s null that is not a nan-like value",
                              ufunc_name);
                goto fail;
            }
        }
        {
            Buffer<ENCODING::UTF8> inbuf((char *)s1.buf, s1.size);
            Buffer<ENCODING::UTF8> fill((char *)s2.buf, s2.size);

            size_t num_codepoints = inbuf.num_codepoints();
            npy_int64 width = *(npy_int64 *)in2;

            if ((npy_int64)num_codepoints > width) {
                width = (npy_int64)num_codepoints;
            }

            char *buf = NULL;
            char overflowed = 0;
            // size the pad with the same encoded length buffer_memset writes
            char fill_utf8[4];
            npy_int64 fill_nbytes =
                    (npy_int64)ucs4_code_to_utf8_char(*fill, fill_utf8);
            npy_int64 pad_nbytes = safe_mul(
                    fill_nbytes, width - (npy_int64)num_codepoints, &overflowed);
            npy_int64 newsize = safe_add(pad_nbytes, (npy_int64)s1.size,
                                         &overflowed);
            // also bounds width: the fill is at least one byte per pad
            // character and s1.size >= num_codepoints, so width <= newsize
            if (overflowed || newsize > NPY_MAX_INTP) {
                npy_gil_error(PyExc_OverflowError,
                              "Overflow encountered in %s", ufunc_name);
                goto fail;
            }

            int in_place = context->descriptors[0] == context->descriptors[3] ||
                           context->descriptors[2] == context->descriptors[3];
            if (in_place) {
                buf = (char *)PyMem_RawMalloc(newsize);
                if (buf == NULL) {
                    npy_gil_error(PyExc_MemoryError,
                                  "Failed to allocate string in %s", ufunc_name);
                    goto fail;
                }
            }
            else {
                if (load_new_string(ops, &os, newsize, oallocator, ufunc_name) < 0) {
                    goto fail;
                }
                /* explicitly discard const; initializing new buffer */
                buf = (char *)os.buf;
            }

            Buffer<ENCODING::UTF8> outbuf(buf, newsize);

            npy_intp len = string_pad(inbuf, width, *fill, pos, outbuf);

            if (len < 0) {
                if (in_place) {
                    PyMem_RawFree(buf);
                }
                goto fail;
            }

            // in-place operations need to clean up temp buffer
            if (in_place) {
                if (NpyString_pack(oallocator, ops, buf, newsize) < 0) {
                    npy_gil_error(PyExc_MemoryError,
                                  "Failed to pack string in %s", ufunc_name);
                    PyMem_RawFree(buf);
                    goto fail;
                }

                PyMem_RawFree(buf);
            }
        }
      next_step:

        in1 += in1_stride;
        in2 += in2_stride;
        in3 += in3_stride;
        out += out_stride;
    }

    NpyString_release_allocators(4, allocators);
    return 0;

 fail:
    NpyString_release_allocators(4, allocators);
    return -1;
}

static int
zfill_strided_loop(PyArrayMethod_Context *context,
                   char *const data[], npy_intp const dimensions[],
                   npy_intp const strides[], NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *idescr =
            (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_intp N = dimensions[0];
    char *in1 = data[0];
    char *in2 = data[1];
    char *out = data[2];
    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out_stride = strides[2];

    npy_string_allocator *allocators[3] = {};
    NpyString_acquire_allocators(3, context->descriptors, allocators);
    npy_string_allocator *iallocator = allocators[0];
    // allocators[1] is NULL
    npy_string_allocator *oallocator = allocators[2];
    int has_null = idescr->na_object != NULL;
    int has_nan_na = idescr->has_nan_na;
    int has_string_na = idescr->has_string_na;
    const npy_static_string *default_string = &idescr->default_string;

    while (N--) {
        npy_static_string is = {0, NULL};
        const npy_packed_static_string *ips =
                (npy_packed_static_string *)in1;
        npy_static_string os = {0, NULL};
        npy_packed_static_string *ops = (npy_packed_static_string *)out;
        int is_isnull = NpyString_load(iallocator, ips, &is);
        if (is_isnull == -1) {
            npy_gil_error(PyExc_MemoryError,
                          "Failed to load string in zfill");
            goto fail;
        }
        else if (is_isnull) {
            if (has_nan_na) {
                if (NpyString_pack_null(oallocator, ops) < 0) {
                    npy_gil_error(PyExc_MemoryError,
                                  "Failed to deallocate string in zfill");
                    goto fail;
                }

                goto next_step;
            }
            else if (has_string_na || !has_null) {
                is = *(npy_static_string *)default_string;
            }
            else {
                npy_gil_error(PyExc_TypeError,
                          "Cannot zfill null string that is not a nan-like "
                          "value");
                goto fail;
            }
        }
        {
            Buffer<ENCODING::UTF8> inbuf((char *)is.buf, is.size);
            size_t in_codepoints = inbuf.num_codepoints();
            npy_int64 width = *(npy_int64 *)in2;
            if ((npy_int64)in_codepoints > width) {
                width = (npy_int64)in_codepoints;
            }
            // number of leading one-byte characters plus the size of the
            // original string
            char overflowed = 0;
            npy_int64 outsize = safe_add(width - (npy_int64)in_codepoints,
                                         (npy_int64)is.size, &overflowed);
            // also bounds width: is.size >= in_codepoints, so width <= outsize
            if (overflowed || outsize > NPY_MAX_INTP) {
                npy_gil_error(PyExc_OverflowError,
                              "Overflow encountered in zfill");
                goto fail;
            }
            char *buf = NULL;
            if (context->descriptors[0] == context->descriptors[2]) {
                // in-place
                buf = (char *)PyMem_RawMalloc(outsize);
                if (buf == NULL) {
                    npy_gil_error(PyExc_MemoryError,
                                  "Failed to allocate string in zfill");
                    goto fail;
                }
            }
            else {
                if (load_new_string(ops, &os, outsize, oallocator, "zfill") < 0) {
                    goto fail;
                }
                /* explicitly discard const; initializing new buffer */
                buf = (char *)os.buf;
            }

            Buffer<ENCODING::UTF8> outbuf(buf, outsize);
            if (string_zfill(inbuf, width, outbuf) < 0) {
                if (context->descriptors[0] == context->descriptors[2]) {
                    PyMem_RawFree(buf);
                }
                goto fail;
            }

            // in-place operations need to clean up temp buffer
            if (context->descriptors[0] == context->descriptors[2]) {
                if (NpyString_pack(oallocator, ops, buf, outsize) < 0) {
                    npy_gil_error(PyExc_MemoryError,
                                  "Failed to pack string in zfill");
                    PyMem_RawFree(buf);
                    goto fail;
                }

                PyMem_RawFree(buf);
            }

        }

      next_step:

        in1 += in1_stride;
        in2 += in2_stride;
        out += out_stride;
    }

    NpyString_release_allocators(3, allocators);
    return 0;

fail:
    NpyString_release_allocators(3, allocators);
    return -1;
}


static NPY_CASTING
string_partition_resolve_descriptors(
        PyArrayMethodObject *self,
        PyArray_DTypeMeta *const NPY_UNUSED(dtypes[5]),
        PyArray_Descr *const given_descrs[5],
        PyArray_Descr *loop_descrs[5],
        npy_intp *NPY_UNUSED(view_offset))
{
    if (given_descrs[2] || given_descrs[3] || given_descrs[4]) {
        PyErr_Format(PyExc_TypeError, "The StringDType '%s' ufunc does not "
                     "currently support the 'out' keyword", self->name);
        return (NPY_CASTING)-1;
    }

    PyObject *out_na_object = NULL;
    int out_coerce = 1;

    if (stringdtype_common_na_coerce(self->nin, given_descrs,
                                     &out_na_object, &out_coerce) == -1) {
        return (NPY_CASTING)-1;
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];
    Py_INCREF(given_descrs[1]);
    loop_descrs[1] = given_descrs[1];

    for (int i=2; i<5; i++) {
        loop_descrs[i] = (PyArray_Descr *)new_stringdtype_instance(
                out_na_object, out_coerce);
        if (loop_descrs[i] == NULL) {
            return (NPY_CASTING)-1;
        }
    }

    return NPY_NO_CASTING;
}

NPY_NO_EXPORT int
string_partition_strided_loop(
        PyArrayMethod_Context *context,
        char *const data[],
        npy_intp const dimensions[],
        npy_intp const strides[],
        NpyAuxData *NPY_UNUSED(auxdata))
{
    STARTPOSITION startposition = *(STARTPOSITION *)(context->method->static_data);
    int fastsearch_direction =
            startposition == STARTPOSITION::FRONT ? FAST_SEARCH : FAST_RSEARCH;

    npy_intp N = dimensions[0];

    char *in1 = data[0];
    char *in2 = data[1];
    char *out1 = data[2];
    char *out2 = data[3];
    char *out3 = data[4];

    npy_intp in1_stride = strides[0];
    npy_intp in2_stride = strides[1];
    npy_intp out1_stride = strides[2];
    npy_intp out2_stride = strides[3];
    npy_intp out3_stride = strides[4];

    npy_string_allocator *allocators[5] = {};
    NpyString_acquire_allocators(5, context->descriptors, allocators);
    npy_string_allocator *in1allocator = allocators[0];
    npy_string_allocator *in2allocator = allocators[1];
    npy_string_allocator *out1allocator = allocators[2];
    npy_string_allocator *out2allocator = allocators[3];
    npy_string_allocator *out3allocator = allocators[4];

    PyArray_StringDTypeObject *nadescr = stringdtype_effective_na_descr(
            context->method->nin, context->descriptors);
    int has_string_na = nadescr->has_string_na;
    const npy_static_string *default_string = &nadescr->default_string;

    while (N--) {
        const npy_packed_static_string *i1ps = (npy_packed_static_string *)in1;
        npy_static_string i1s = {0, NULL};
        const npy_packed_static_string *i2ps = (npy_packed_static_string *)in2;
        npy_static_string i2s = {0, NULL};

        int i1_isnull = NpyString_load(in1allocator, i1ps, &i1s);
        int i2_isnull = NpyString_load(in2allocator, i2ps, &i2s);

        if (i1_isnull == -1 || i2_isnull == -1) {
            npy_gil_error(PyExc_MemoryError, "Failed to load string in %s",
                          ((PyUFuncObject *)context->caller)->name);
            goto fail;
        }
        else if (NPY_UNLIKELY(i1_isnull || i2_isnull)) {
            if (!has_string_na) {
                npy_gil_error(PyExc_ValueError,
                              "Null values are not supported in %s",
                              ((PyUFuncObject *)context->caller)->name);
                goto fail;
            }
            else {
                if (i1_isnull) {
                    i1s = *default_string;
                }
                if (i2_isnull) {
                    i2s = *default_string;
                }
            }
        }

        if (i2s.size == 0) {
            npy_gil_error(PyExc_ValueError, "empty separator");
            goto fail;
        }

        npy_intp idx = fastsearch((char *)i1s.buf, i1s.size, (char *)i2s.buf, i2s.size, -1,
                                  fastsearch_direction);

        npy_intp out1_size, out2_size, out3_size;

        if (idx == -1) {
            if (startposition == STARTPOSITION::FRONT) {
                out1_size = i1s.size;
                out2_size = out3_size = 0;
            }
            else {
                out1_size = out2_size = 0;
                out3_size = i1s.size;
            }
        }
        else {
            out1_size = idx;
            out2_size = i2s.size;
            out3_size = i1s.size - out2_size - out1_size;
        }

        npy_packed_static_string *o1ps = (npy_packed_static_string *)out1;
        npy_static_string o1s = {0, NULL};
        npy_packed_static_string *o2ps = (npy_packed_static_string *)out2;
        npy_static_string o2s = {0, NULL};
        npy_packed_static_string *o3ps = (npy_packed_static_string *)out3;
        npy_static_string o3s = {0, NULL};

        if (load_new_string(o1ps, &o1s, out1_size, out1allocator,
                            ((PyUFuncObject *)context->caller)->name) == -1) {
            goto fail;
        }
        if (load_new_string(o2ps, &o2s, out2_size, out2allocator,
                            ((PyUFuncObject *)context->caller)->name) == -1) {
            goto fail;
        }
        if (load_new_string(o3ps, &o3s, out3_size, out3allocator,
                            ((PyUFuncObject *)context->caller)->name) == -1) {
            goto fail;
        }

        if (idx == -1) {
            if (startposition == STARTPOSITION::FRONT) {
                memcpy((char *)o1s.buf, i1s.buf, out1_size);
            }
            else {
                memcpy((char *)o3s.buf, i1s.buf, out3_size);
            }
        }
        else {
            memcpy((char *)o1s.buf, i1s.buf, out1_size);
            memcpy((char *)o2s.buf, i2s.buf, out2_size);
            memcpy((char *)o3s.buf, i1s.buf + out1_size + out2_size, out3_size);
        }

        in1 += in1_stride;
        in2 += in2_stride;
        out1 += out1_stride;
        out2 += out2_stride;
        out3 += out3_stride;
    }

    NpyString_release_allocators(5, allocators);
    return 0;

  fail:

    NpyString_release_allocators(5, allocators);
    return -1;
}

NPY_NO_EXPORT int
string_inputs_promoter(
        PyObject *ufunc_obj, PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[],
        PyArray_DTypeMeta *final_dtype,
        PyArray_DTypeMeta *result_dtype)
{
    PyUFuncObject *ufunc = (PyUFuncObject *)ufunc_obj;
    /* set all input operands to final_dtype */
    for (int i = 0; i < ufunc->nin; i++) {
        PyArray_DTypeMeta *tmp = final_dtype;
        if (signature[i]) {
            tmp = signature[i]; /* never replace a fixed one. */
        }
        Py_INCREF(tmp);
        new_op_dtypes[i] = tmp;
    }
    /* don't touch output dtypes if they are set */
    for (int i = ufunc->nin; i < ufunc->nargs; i++) {
        if (op_dtypes[i] != NULL) {
            Py_INCREF(op_dtypes[i]);
            new_op_dtypes[i] = op_dtypes[i];
        }
        else {
            Py_INCREF(result_dtype);
            new_op_dtypes[i] = result_dtype;
        }
    }

    return 0;
}

static int
slice_promoter(PyObject *NPY_UNUSED(ufunc),
        PyArray_DTypeMeta *const op_dtypes[], PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    Py_INCREF(op_dtypes[0]);
    new_op_dtypes[0] = op_dtypes[0];
    new_op_dtypes[1] = NPY_DT_NewRef(&PyArray_IntpDType);
    new_op_dtypes[2] = NPY_DT_NewRef(&PyArray_IntpDType);
    new_op_dtypes[3] = NPY_DT_NewRef(&PyArray_IntpDType);
    Py_INCREF(op_dtypes[0]);
    new_op_dtypes[4] = op_dtypes[0];
    return 0;
}

static NPY_CASTING
slice_resolve_descriptors(PyArrayMethodObject *self,
                          PyArray_DTypeMeta *const NPY_UNUSED(dtypes[5]),
                          PyArray_Descr *const given_descrs[5],
                          PyArray_Descr *loop_descrs[5],
                          npy_intp *NPY_UNUSED(view_offset))
{
    if (given_descrs[4]) {
        PyErr_Format(PyExc_TypeError,
                     "The StringDType '%s' ufunc does not "
                     "currently support the 'out' keyword",
                     self->name);
        return _NPY_ERROR_OCCURRED_IN_CAST;
    }

    for (int i = 0; i < 4; i++) {
        Py_INCREF(given_descrs[i]);
        loop_descrs[i] = given_descrs[i];
    }

    PyArray_StringDTypeObject *in_descr =
            (PyArray_StringDTypeObject *)loop_descrs[0];
    int out_coerce = in_descr->coerce;
    PyObject *out_na_object = in_descr->na_object;
    loop_descrs[4] = (PyArray_Descr *)new_stringdtype_instance(out_na_object,
                                                               out_coerce);
    if (loop_descrs[4] == NULL) {
        return _NPY_ERROR_OCCURRED_IN_CAST;
    }

    return NPY_NO_CASTING;
}

template <ENCODING enc>
static int
write_slice_impl(Buffer<enc> in, npy_intp lowest_idx, npy_intp slice_length, npy_intp step,
                 npy_packed_static_string *ops, npy_string_allocator *oallocator)
{
    npy_static_string os = {0, NULL};
    // an empty backwards slice can have lowest_idx == -1
    if (slice_length > 0) {
        in += lowest_idx;
    }
    char *first = in.buf;

    if (step == 1) {
        in += slice_length;
        npy_intp outsize = in.buf - first;
        if (load_new_string(ops, &os, outsize, oallocator, "slice") < 0) {
            return -1;
        }
        /* explicitly discard const; initializing new buffer */
        memcpy((char *)os.buf, first, outsize);
        return 0;
    }

    bool reverse = step < 0;
    npy_intp codepoint_stride = reverse ? -step : step;
    npy_intp outsize = slice_length;
    if (enc == ENCODING::UTF8) {
        // UTF-8 codepoints have variable byte widths. Measure the selected
        // characters before allocating exactly the final size.
        outsize = 0;
        for (npy_intp i = 0; i < slice_length; i++) {
            char *cp = in.buf;
            in++;
            outsize += in.buf - cp;
            if (i + 1 < slice_length) {
                in += codepoint_stride - 1;
            }
        }
    }
    if (outsize == 0) {
        return 0;
    }

    if (load_new_string(ops, &os, outsize, oallocator, "slice") < 0) {
        return -1;
    }
    /* explicitly discard const; initializing new buffer */
    char *dst = !reverse ? (char *)os.buf : (char *)os.buf + outsize;
    in.buf = first;
    for (npy_intp i = 0; i < slice_length; i++) {
        char *cp = in.buf;
        in++;
        npy_intp num_bytes = in.buf - cp;
        if (reverse) {
            dst -= num_bytes;
        }
        memcpy(dst, cp, num_bytes);
        if (!reverse) {
            dst += num_bytes;
        }
        // Do not advance after the last selection: ASCII advancement is not
        // bounds-checked, and an extreme step could leave the input buffer.
        if (i + 1 < slice_length) {
            in += codepoint_stride - 1;
        }
    }
    return 0;
}

static int
write_slice(npy_static_string is, npy_intp start, npy_intp stop, npy_intp step,
            npy_packed_static_string *ops, npy_string_allocator *oallocator)
{
    if (step < -NPY_MAX_INTP) {
        step = -NPY_MAX_INTP;
    }
    // UTF-8 codepoints start at non-continuation bytes.
    npy_intp num_codepoints = 0;
    for (size_t i = 0; i < is.size; i++) {
        num_codepoints += ((unsigned char)is.buf[i] & 0xC0) != 0x80;
    }
    npy_intp slice_length = PySlice_AdjustIndices(num_codepoints, &start, &stop, step);
    // walk the selected codepoints in increasing order, filling the
    // output from the back for a negative step
    npy_intp lowest_idx = start;
    if (step < 0 && slice_length > 0) {
        lowest_idx = start + (slice_length - 1) * step;
    }
    char *buf = (char *)is.buf;
    // One byte per codepoint means the entire input is ASCII.
    if ((size_t)num_codepoints == is.size) {
        return write_slice_impl(Buffer<ENCODING::ASCII>(buf, is.size), lowest_idx,
                                slice_length, step, ops, oallocator);
    }
    return write_slice_impl(Buffer<ENCODING::UTF8>(buf, is.size), lowest_idx,
                            slice_length, step, ops, oallocator);
}

static int
slice_strided_loop(PyArrayMethod_Context *context, char *const data[],
                   npy_intp const dimensions[], npy_intp const strides[],
                   NpyAuxData *NPY_UNUSED(auxdata))
{
    char *iptr = data[0];
    char *start_ptr = data[1];
    char *stop_ptr = data[2];
    char *step_ptr = data[3];
    char *optr = data[4];

    npy_intp N = dimensions[0];

    npy_string_allocator *allocators[5] = {};
    NpyString_acquire_allocators(5, context->descriptors, allocators);
    npy_string_allocator *iallocator = allocators[0];
    npy_string_allocator *oallocator = allocators[4];

    while (N--) {
        // get the slice
        npy_intp start = *(npy_intp *)start_ptr;
        npy_intp stop = *(npy_intp *)stop_ptr;
        npy_intp step = *(npy_intp *)step_ptr;

        if (step == 0) {
            npy_gil_error(PyExc_ValueError, "slice step cannot be zero");
            goto fail;
        }

        npy_static_string is = {0, NULL};
        const npy_packed_static_string *ips = (npy_packed_static_string *)iptr;
        npy_packed_static_string *ops = (npy_packed_static_string *)optr;
        int is_isnull = NpyString_load(iallocator, ips, &is);
        if (is_isnull == -1) {
            npy_gil_error(PyExc_MemoryError, "Failed to load string in slice");
            goto fail;
        }
        else if (is_isnull) {
            npy_gil_error(PyExc_TypeError, "Cannot slice null string");
            goto fail;
        }

        if (write_slice(is, start, stop, step, ops, oallocator) < 0) {
            goto fail;
        }

        // move to next step
        iptr += strides[0];
        start_ptr += strides[1];
        stop_ptr += strides[2];
        step_ptr += strides[3];
        optr += strides[4];
    }

    NpyString_release_allocators(5, allocators);
    return 0;

fail:
    NpyString_release_allocators(5, allocators);
    return -1;
}

static int
string_object_bool_output_promoter(
        PyObject *ufunc, PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    return string_inputs_promoter(
            ufunc, op_dtypes, signature,
            new_op_dtypes, &PyArray_ObjectDType, &PyArray_BoolDType);
}

static int
string_unicode_bool_output_promoter(
        PyObject *ufunc, PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    return string_inputs_promoter(
            ufunc, op_dtypes, signature,
            new_op_dtypes, &PyArray_StringDType, &PyArray_BoolDType);
}

static int
string_partition_promoter(
        PyObject *ufunc, PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    return string_inputs_promoter(
            ufunc, op_dtypes, signature,
            new_op_dtypes, &PyArray_StringDType, &PyArray_StringDType);
}

static int
is_integer_dtype(PyArray_DTypeMeta *DType)
{
    if (DType == &PyArray_PyLongDType) {
        return 1;
    }
    else if (DType == &PyArray_Int8DType) {
        return 1;
    }
    else if (DType == &PyArray_Int16DType) {
        return 1;
    }
    else if (DType == &PyArray_Int32DType) {
        return 1;
    }
    // int64 already has a loop registered for it,
    // so don't need to consider it
#if NPY_SIZEOF_BYTE == NPY_SIZEOF_SHORT
    else if (DType == &PyArray_ByteDType) {
        return 1;
    }
#endif
#if NPY_SIZEOF_SHORT == NPY_SIZEOF_INT
    else if (DType == &PyArray_ShortDType) {
        return 1;
    }
#endif
#if NPY_SIZEOF_INT == NPY_SIZEOF_LONG
    else if (DType == &PyArray_IntDType) {
        return 1;
    }
#endif
#if NPY_SIZEOF_LONGLONG == NPY_SIZEOF_LONG
    else if (DType == &PyArray_LongLongDType) {
        return 1;
    }
#endif
    else if (DType == &PyArray_UInt8DType) {
        return 1;
    }
    else if (DType == &PyArray_UInt16DType) {
        return 1;
    }
    else if (DType == &PyArray_UInt32DType) {
        return 1;
    }
    // uint64 already has a loop registered for it,
    // so don't need to consider it
#if NPY_SIZEOF_BYTE == NPY_SIZEOF_SHORT
    else if (DType == &PyArray_UByteDType) {
        return 1;
    }
#endif
#if NPY_SIZEOF_SHORT == NPY_SIZEOF_INT
    else if (DType == &PyArray_UShortDType) {
        return 1;
    }
#endif
#if NPY_SIZEOF_INT == NPY_SIZEOF_LONG
    else if (DType == &PyArray_UIntDType) {
        return 1;
    }
#endif
#if NPY_SIZEOF_LONGLONG == NPY_SIZEOF_LONG
    else if (DType == &PyArray_ULongLongDType) {
        return 1;
    }
#endif
    return 0;
}


static int
string_multiply_promoter(PyObject *ufunc_obj,
                         PyArray_DTypeMeta *const op_dtypes[],
                         PyArray_DTypeMeta *const signature[],
                         PyArray_DTypeMeta *new_op_dtypes[])
{
    PyUFuncObject *ufunc = (PyUFuncObject *)ufunc_obj;
    for (int i = 0; i < ufunc->nin; i++) {
        PyArray_DTypeMeta *tmp = NULL;
        if (signature[i]) {
            tmp = signature[i];
        }
        else if (is_integer_dtype(op_dtypes[i])) {
            tmp = &PyArray_Int64DType;
        }
        else if (op_dtypes[i]) {
            tmp = op_dtypes[i];
        }
        else {
            tmp = &PyArray_StringDType;
        }
        Py_INCREF(tmp);
        new_op_dtypes[i] = tmp;
    }
    /* don't touch output dtypes if they are set */
    for (int i = ufunc->nin; i < ufunc->nargs; i++) {
        if (op_dtypes[i]) {
            Py_INCREF(op_dtypes[i]);
            new_op_dtypes[i] = op_dtypes[i];
        }
        else {
            Py_INCREF(&PyArray_StringDType);
            new_op_dtypes[i] = &PyArray_StringDType;
        }
    }
    return 0;
}

// Register a ufunc.
//
// Pass NULL for resolve_func to use the default_resolve_descriptors.
int
init_ufunc(PyObject *umath, const char *ufunc_name, PyArray_DTypeMeta **dtypes,
           PyArrayMethod_ResolveDescriptors *resolve_func,
           PyArrayMethod_StridedLoop *loop_func, int nin, int nout,
           NPY_CASTING casting, NPY_ARRAYMETHOD_FLAGS flags,
           void *static_data,
           PyArrayMethod_GetReductionInitial *get_reduction_initial = NULL,
           PyArrayMethod_GetLoop *get_reduction_loop = NULL)
{
    PyObject *ufunc = PyObject_GetAttrString(umath, ufunc_name);
    if (ufunc == NULL) {
        return -1;
    }
    char loop_name[256] = {0};

    snprintf(loop_name, sizeof(loop_name), "string_%s", ufunc_name);

    PyArrayMethod_Spec spec;
    spec.name = loop_name;
    spec.nin = nin;
    spec.nout = nout;
    spec.casting = casting;
    spec.flags = flags;
    spec.dtypes = dtypes;
    spec.slots = NULL;

    PyType_Slot resolve_slots[] = {
            {NPY_METH_resolve_descriptors, (void *)resolve_func},
            {NPY_METH_strided_loop, (void *)loop_func},
            {_NPY_METH_static_data, static_data},
            {NPY_METH_get_reduction_initial, (void *)get_reduction_initial},
            {NPY_METH_get_reduction_loop, (void *)get_reduction_loop},
            {0, NULL}};

    spec.slots = resolve_slots;

    if (PyUFunc_AddLoopFromSpec_int(ufunc, &spec, 1) < 0) {
        Py_DECREF(ufunc);
        return -1;
    }

    Py_DECREF(ufunc);
    return 0;
}

int
add_promoter(PyObject *numpy, const char *ufunc_name,
             PyArray_DTypeMeta *dtypes[], size_t n_dtypes,
             PyArrayMethod_PromoterFunction *promoter_impl)
{
    PyObject *ufunc = PyObject_GetAttrString((PyObject *)numpy, ufunc_name);

    if (ufunc == NULL) {
        return -1;
    }

    PyObject *DType_tuple = PyTuple_New(n_dtypes);

    if (DType_tuple == NULL) {
        Py_DECREF(ufunc);
        return -1;
    }

    for (size_t i=0; i<n_dtypes; i++) {
        Py_INCREF((PyObject *)dtypes[i]);
        PyTuple_SET_ITEM(DType_tuple, i, (PyObject *)dtypes[i]);
    }

    PyObject *promoter_capsule = PyCapsule_New((void *)promoter_impl,
                                               "numpy._ufunc_promoter", NULL);

    if (promoter_capsule == NULL) {
        Py_DECREF(ufunc);
        Py_DECREF(DType_tuple);
        return -1;
    }

    if (PyUFunc_AddPromoter(ufunc, DType_tuple, promoter_capsule) < 0) {
        Py_DECREF(promoter_capsule);
        Py_DECREF(DType_tuple);
        Py_DECREF(ufunc);
        return -1;
    }

    Py_DECREF(promoter_capsule);
    Py_DECREF(DType_tuple);
    Py_DECREF(ufunc);

    return 0;
}

#define INIT_MULTIPLY(string_dtype, typename, shortname)                  \
    PyArray_DTypeMeta *multiply_right_##shortname##_types[] = {            \
        &string_dtype, &PyArray_##typename##DType,                         \
        &string_dtype};                                                    \
                                                                           \
    if (init_ufunc(umath, "multiply", multiply_right_##shortname##_types,  \
                   &multiply_resolve_descriptors,                          \
                   &multiply_right_strided_loop<npy_##shortname>, 2, 1,    \
                   NPY_NO_CASTING, (NPY_ARRAYMETHOD_FLAGS) 0, NULL) < 0) { \
        return -1;                                                         \
    }                                                                      \
                                                                           \
    PyArray_DTypeMeta *multiply_left_##shortname##_types[] = {             \
            &PyArray_##typename##DType, &string_dtype,                     \
            &string_dtype};                                                \
                                                                           \
    if (init_ufunc(umath, "multiply", multiply_left_##shortname##_types,   \
                   &multiply_resolve_descriptors,                          \
                   &multiply_left_strided_loop<npy_##shortname>, 2, 1,     \
                   NPY_NO_CASTING, (NPY_ARRAYMETHOD_FLAGS) 0, NULL) < 0) { \
        return -1;                                                         \
    }

static int
add_promoter_pair(
        PyObject *umath, const char *ufunc_name,
        PyArray_DTypeMeta *a, PyArray_DTypeMeta *b,
        PyArray_DTypeMeta *const tail[], size_t n_tail,
        PyArrayMethod_PromoterFunction *promoter)
{
    PyArray_DTypeMeta *dtypes[NPY_MAXARGS] = {a, b};
    for (size_t i = 0; i < n_tail; i++) {
        dtypes[2 + i] = tail[i];
    }
    if (add_promoter(umath, ufunc_name, dtypes, 2 + n_tail, promoter) < 0) {
        return -1;
    }
    dtypes[0] = b;
    dtypes[1] = a;
    return add_promoter(umath, ufunc_name, dtypes, 2 + n_tail, promoter);
}

// Register mixed variable-width/fixed-width inputs in their existing order.
// The all-fixed row is needed when out= selects a variable-width string loop.
static int
add_mixed_promoters(
        PyObject *umath, const char *ufunc_name, int n_string_ops,
        PyArray_DTypeMeta *vdt, PyArray_DTypeMeta *fdt,
        PyArray_DTypeMeta *const tail[], size_t n_tail,
        int include_all_fixed, PyArrayMethod_PromoterFunction *promoter)
{
    assert(n_string_ops == 2 || n_string_ops == 3);
    static const int mixed_masks[2][6] = {{2, 1}, {6, 5, 3, 4, 2, 1}};
    int n_mixed = (1 << n_string_ops) - 2;
    for (int j = 0; j < n_mixed + include_all_fixed; j++) {
        int mask = j < n_mixed ? mixed_masks[n_string_ops - 2][j] : n_mixed + 1;
        PyArray_DTypeMeta *dtypes[NPY_MAXARGS];
        for (int i = 0; i < n_string_ops; i++) {
            dtypes[i] = (mask & (1 << i)) ? fdt : vdt;
        }
        for (size_t i = 0; i < n_tail; i++) {
            dtypes[n_string_ops + i] = tail[i];
        }
        if (add_promoter(umath, ufunc_name, dtypes, n_string_ops + n_tail,
                         promoter) < 0) {
            return -1;
        }
    }
    return 0;
}

NPY_NO_EXPORT int
add_object_and_unicode_promoters(PyObject *umath, const char* ufunc_name,
                                 PyArrayMethod_PromoterFunction *unicode_promoter_wrapper,
                                 PyArrayMethod_PromoterFunction *object_promoter_wrapper)
{
    PyArray_DTypeMeta *bool_tail[] = {&PyArray_BoolDType};
    if (add_promoter_pair(umath, ufunc_name, &PyArray_StringDType,
                          &PyArray_UnicodeDType, bool_tail, 1,
                          unicode_promoter_wrapper) < 0) {
        return -1;
    }
    return add_promoter_pair(umath, ufunc_name, &PyArray_StringDType,
                             &PyArray_ObjectDType, bool_tail, 1,
                             object_promoter_wrapper);
}

static const char *const comparison_ufunc_names[6] = {
        "equal", "not_equal", "less", "less_equal", "greater_equal", "greater",
};

// eq and ne get recognized in string_cmp_strided_loop by having
// res_for_lt == res_for_gt.
static npy_bool comparison_ufunc_eq_lt_gt_results[6*3] = {
    NPY_TRUE, NPY_FALSE, NPY_FALSE, // eq: results for eq, lt, gt
    NPY_FALSE, NPY_TRUE, NPY_TRUE,  // ne
    NPY_FALSE, NPY_TRUE, NPY_FALSE, // lt
    NPY_TRUE, NPY_TRUE, NPY_FALSE,  // le
    NPY_TRUE, NPY_FALSE, NPY_TRUE,  // gt
    NPY_FALSE, NPY_FALSE, NPY_TRUE, // ge
};

NPY_NO_EXPORT int
init_stringdtype_ufuncs(PyObject *umath)
{
    PyArray_DTypeMeta *comparison_dtypes[] = {
            &PyArray_StringDType,
            &PyArray_StringDType, &PyArray_BoolDType};

    for (int i = 0; i < 6; i++) {
        if (init_ufunc(umath, comparison_ufunc_names[i], comparison_dtypes,
                       &string_comparison_resolve_descriptors,
                       &string_comparison_strided_loop, 2, 1, NPY_NO_CASTING,
                       (NPY_ARRAYMETHOD_FLAGS) 0,
                       &comparison_ufunc_eq_lt_gt_results[i*3]) < 0) {
            return -1;
        }

        if (add_object_and_unicode_promoters(
                    umath, comparison_ufunc_names[i],
                    &string_unicode_bool_output_promoter,
                    &string_object_bool_output_promoter) < 0) {
            return -1;
        }
    }

    PyArray_DTypeMeta *bool_output_dtypes[] = {
        &PyArray_StringDType,
        &PyArray_BoolDType
    };

    if (init_ufunc(umath, "isnan", bool_output_dtypes,
                   &string_bool_output_resolve_descriptors,
                   &string_isnan_strided_loop, 1, 1, NPY_NO_CASTING,
                   (NPY_ARRAYMETHOD_FLAGS) 0, NULL) < 0) {
        return -1;
    }

    const char *const unary_loop_names[] = {
        "isalpha", "isdecimal", "isdigit", "isnumeric", "isspace",
        "isalnum", "istitle", "isupper", "islower",
    };
    // Note: these are member function pointers, not regular function
    // function pointers, so we need to pass on their address, not value.
    static utf8_buffer_method unary_loop_buffer_methods[] = {
        &Buffer<ENCODING::UTF8>::isalpha,
        &Buffer<ENCODING::UTF8>::isdecimal,
        &Buffer<ENCODING::UTF8>::isdigit,
        &Buffer<ENCODING::UTF8>::isnumeric,
        &Buffer<ENCODING::UTF8>::isspace,
        &Buffer<ENCODING::UTF8>::isalnum,
        &Buffer<ENCODING::UTF8>::istitle,
        &Buffer<ENCODING::UTF8>::isupper,
        &Buffer<ENCODING::UTF8>::islower,
    };
    for (int i=0; i<9; i++) {
        if (init_ufunc(umath, unary_loop_names[i], bool_output_dtypes,
                       &string_bool_output_resolve_descriptors,
                       &string_bool_output_unary_strided_loop<ENCODING::UTF8>,
                       1, 1, NPY_NO_CASTING,
                       (NPY_ARRAYMETHOD_FLAGS) 0,
                       &unary_loop_buffer_methods[i]) < 0) {
            return -1;
        }
    }

    PyArray_DTypeMeta *intp_output_dtypes[] = {
        &PyArray_StringDType,
        &PyArray_IntpDType
    };

    if (init_ufunc(umath, "str_len", intp_output_dtypes,
                   &string_intp_output_resolve_descriptors,
                   &string_strlen_strided_loop<ENCODING::UTF8>, 1, 1, NPY_NO_CASTING,
                   (NPY_ARRAYMETHOD_FLAGS) 0, NULL) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *binary_dtypes[] = {
            &PyArray_StringDType,
            &PyArray_StringDType,
            &PyArray_StringDType,
    };

    const char* minimum_maximum_names[] = {"minimum", "maximum"};

    static npy_bool minimum_maximum_invert[2] = {NPY_FALSE, NPY_TRUE};

    for (int i = 0; i < 2; i++) {
        if (init_ufunc(umath, minimum_maximum_names[i],
                       binary_dtypes, binary_resolve_descriptors,
                       &minimum_maximum_strided_loop, 2, 1, NPY_NO_CASTING,
                       (NPY_ARRAYMETHOD_FLAGS) 0,
                       &minimum_maximum_invert[i]) < 0) {
            return -1;
        }
    }

    PyArray_DTypeMeta *binary_2out_dtypes[] = {
            &PyArray_StringDType,
            &PyArray_StringDType,
            &PyArray_StringDType,
            &PyArray_StringDType,
    };

    if (init_ufunc(umath, "minimummaximum",
                   binary_2out_dtypes, binary_resolve_descriptors,
                   &minimummaximum_strided_loop, 2, 2, NPY_NO_CASTING,
                   (NPY_ARRAYMETHOD_FLAGS) 0, NULL,
                   NULL, minimummaximum_get_reduction_loop) < 0) {
        return -1;
    }

    if (init_ufunc(umath, "add", binary_dtypes, binary_resolve_descriptors,
                   &add_strided_loop, 2, 1, NPY_NO_CASTING,
                   (NPY_ARRAYMETHOD_FLAGS) 0, NULL,
                   &add_get_reduction_initial) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *string_tail[] = {&PyArray_StringDType};

    if (add_mixed_promoters(umath, "add", 2, &PyArray_StringDType,
                            &PyArray_UnicodeDType, string_tail, 1, 1,
                            all_strings_promoter) < 0) {
        return -1;
    }

    for (int i = 0; i < 2; i++) {
        if (add_mixed_promoters(umath, minimum_maximum_names[i], 2,
                                &PyArray_StringDType, &PyArray_UnicodeDType,
                                string_tail, 1, 1, all_strings_promoter) < 0) {
            return -1;
        }
    }

    PyArray_DTypeMeta *string_2out_tail[] = {&PyArray_StringDType,
                                             &PyArray_StringDType};

    if (add_mixed_promoters(umath, "minimummaximum", 2,
                            &PyArray_StringDType, &PyArray_UnicodeDType,
                            string_2out_tail, 2, 1, all_strings_promoter) < 0) {
        return -1;
    }

    INIT_MULTIPLY(PyArray_StringDType, Int64, int64);
    INIT_MULTIPLY(PyArray_StringDType, UInt64, uint64);

    // all other integer dtypes are handled with a generic promoter

    if (add_promoter_pair(umath, "multiply", &PyArray_StringDType,
                          &PyArray_IntAbstractDType, string_tail, 1,
                          string_multiply_promoter) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *findlike_dtypes[] = {
        &PyArray_StringDType, &PyArray_StringDType,
        &PyArray_Int64DType, &PyArray_Int64DType,
        &PyArray_DefaultIntDType,
    };

    const char* findlike_names[] = {
        "find", "rfind", "index", "rindex", "count",
    };

    PyArray_DTypeMeta *findlike_tail[] = {
        &PyArray_IntAbstractDType, &PyArray_IntAbstractDType,
        &PyArray_IntAbstractDType,
    };

    find_like_function<ENCODING::UTF8> *findlike_functions[] = {
        string_find<ENCODING::UTF8>,
        string_rfind<ENCODING::UTF8>,
        string_index<ENCODING::UTF8>,
        string_rindex<ENCODING::UTF8>,
        string_count<ENCODING::UTF8>,
    };

    for (int i=0; i<5; i++) {
        if (init_ufunc(umath, findlike_names[i], findlike_dtypes,
                       &string_findlike_resolve_descriptors,
                       &string_findlike_strided_loop<ENCODING::UTF8>,
                       4, 1, NPY_NO_CASTING,
                       (NPY_ARRAYMETHOD_FLAGS) 0,
                       (void *)findlike_functions[i]) < 0) {
            return -1;
        }

        if (add_promoter_pair(umath, findlike_names[i],
                              &PyArray_StringDType, &PyArray_UnicodeDType,
                              findlike_tail, 3,
                              string_findlike_promoter) < 0) {
            return -1;
        }
    }

    PyArray_DTypeMeta *startswith_endswith_dtypes[] = {
        &PyArray_StringDType, &PyArray_StringDType,
        &PyArray_Int64DType, &PyArray_Int64DType,
        &PyArray_BoolDType,
    };

    const char* startswith_endswith_names[] = {
        "startswith", "endswith",
    };

    PyArray_DTypeMeta *startswith_endswith_tail[] = {
        &PyArray_IntAbstractDType, &PyArray_IntAbstractDType,
        &PyArray_BoolDType,
    };

    static STARTPOSITION startswith_endswith_startposition[] = {
        STARTPOSITION::FRONT,
        STARTPOSITION::BACK,
    };

    for (int i=0; i<2; i++) {
        if (init_ufunc(umath, startswith_endswith_names[i], startswith_endswith_dtypes,
                       &string_startswith_endswith_resolve_descriptors,
                       &string_startswith_endswith_strided_loop,
                       4, 1, NPY_NO_CASTING, (NPY_ARRAYMETHOD_FLAGS) 0,
                       &startswith_endswith_startposition[i]) < 0) {
            return -1;
        }

        if (add_promoter_pair(umath, startswith_endswith_names[i],
                              &PyArray_StringDType, &PyArray_UnicodeDType,
                              startswith_endswith_tail, 3,
                              string_startswith_endswith_promoter) < 0) {
            return -1;
        }
    }

    PyArray_DTypeMeta *strip_whitespace_dtypes[] = {
        &PyArray_StringDType, &PyArray_StringDType
    };

    const char *const strip_whitespace_names[] = {
        "_lstrip_whitespace", "_rstrip_whitespace", "_strip_whitespace",
    };

    static STRIPTYPE strip_types[] = {
        STRIPTYPE::LEFTSTRIP,
        STRIPTYPE::RIGHTSTRIP,
        STRIPTYPE::BOTHSTRIP,
    };

    for (int i=0; i<3; i++) {
        if (init_ufunc(umath, strip_whitespace_names[i], strip_whitespace_dtypes,
                       &strip_whitespace_resolve_descriptors,
                       &string_lrstrip_whitespace_strided_loop<ENCODING::UTF8>,
                       1, 1, NPY_NO_CASTING, (NPY_ARRAYMETHOD_FLAGS) 0,
                       &strip_types[i]) < 0) {
            return -1;
        }
    }

    PyArray_DTypeMeta *strip_chars_dtypes[] = {
        &PyArray_StringDType, &PyArray_StringDType, &PyArray_StringDType
    };

    const char *const strip_chars_names[] = {
        "_lstrip_chars", "_rstrip_chars", "_strip_chars",
    };

    for (int i=0; i<3; i++) {
        if (init_ufunc(umath, strip_chars_names[i], strip_chars_dtypes,
                       &binary_resolve_descriptors,
                       &string_lrstrip_chars_strided_loop,
                       2, 1, NPY_NO_CASTING, (NPY_ARRAYMETHOD_FLAGS) 0,
                       &strip_types[i]) < 0) {
            return -1;
        }

        if (add_promoter_pair(umath, strip_chars_names[i],
                              &PyArray_StringDType, &PyArray_UnicodeDType,
                              string_tail, 1, all_strings_promoter) < 0) {
            return -1;
        }
    }


    PyArray_DTypeMeta *replace_dtypes[] = {
        &PyArray_StringDType, &PyArray_StringDType, &PyArray_StringDType,
        &PyArray_Int64DType, &PyArray_StringDType,
    };

    if (init_ufunc(umath, "_replace", replace_dtypes,
                   &replace_resolve_descriptors,
                   &string_replace_strided_loop<ENCODING::UTF8>, 4, 1,
                   NPY_NO_CASTING,
                   (NPY_ARRAYMETHOD_FLAGS) 0, NULL) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *replace_tail[] = {
        &PyArray_IntAbstractDType, &PyArray_StringDType,
    };

    if (add_mixed_promoters(umath, "_replace", 3, &PyArray_StringDType,
                            &PyArray_UnicodeDType, replace_tail, 2, 0,
                            string_replace_promoter) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *expandtabs_dtypes[] = {
        &PyArray_StringDType,
        &PyArray_Int64DType,
        &PyArray_StringDType,
    };

    if (init_ufunc(umath, "_expandtabs", expandtabs_dtypes,
                   &expandtabs_resolve_descriptors,
                   &string_expandtabs_strided_loop, 2, 1,
                   NPY_NO_CASTING,
                   (NPY_ARRAYMETHOD_FLAGS) 0, NULL) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *expandtabs_promoter_dtypes[] = {
            &PyArray_StringDType,
            &PyArray_IntAbstractDType,
            &PyArray_StringDType
    };

    if (add_promoter(umath, "_expandtabs", expandtabs_promoter_dtypes,
                     3, string_multiply_promoter) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *center_ljust_rjust_dtypes[] = {
        &PyArray_StringDType,
        &PyArray_Int64DType,
        &PyArray_StringDType,
        &PyArray_StringDType,
    };

    static const char* center_ljust_rjust_names[3] = {
        "_center", "_ljust", "_rjust"
    };

    static JUSTPOSITION positions[3] = {
        JUSTPOSITION::CENTER, JUSTPOSITION::LEFT, JUSTPOSITION::RIGHT
    };

    for (int i=0; i<3; i++) {
        if (init_ufunc(umath, center_ljust_rjust_names[i],
                       center_ljust_rjust_dtypes,
                       &center_ljust_rjust_resolve_descriptors,
                       &center_ljust_rjust_strided_loop, 3, 1, NPY_NO_CASTING,
                       (NPY_ARRAYMETHOD_FLAGS) 0, &positions[i]) < 0) {
            return -1;
        }

        PyArray_DTypeMeta *promoter_dtypes[3][4] = {
            {
                &PyArray_StringDType,
                &PyArray_IntAbstractDType,
                &PyArray_StringDType,
                &PyArray_StringDType,
            },
            {
                &PyArray_StringDType,
                &PyArray_IntAbstractDType,
                &PyArray_UnicodeDType,
                &PyArray_StringDType,
            },
            {
                &PyArray_UnicodeDType,
                &PyArray_IntAbstractDType,
                &PyArray_StringDType,
                &PyArray_StringDType,
            },
        };

        for (int j=0; j<3; j++) {
            if (add_promoter(umath, center_ljust_rjust_names[i],
                             promoter_dtypes[j], 4,
                             string_center_ljust_rjust_promoter) < 0) {
                return -1;
            }
        }
    }

    PyArray_DTypeMeta *zfill_dtypes[] = {
        &PyArray_StringDType,
        &PyArray_Int64DType,
        &PyArray_StringDType,
    };

    if (init_ufunc(umath, "_zfill", zfill_dtypes, multiply_resolve_descriptors,
                   zfill_strided_loop, 2, 1, NPY_NO_CASTING,
                   (NPY_ARRAYMETHOD_FLAGS) 0, NULL) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *zfill_promoter_dtypes[] = {
            &PyArray_StringDType,
            &PyArray_IntAbstractDType,
            &PyArray_StringDType,
    };

    if (add_promoter(umath, "_zfill", zfill_promoter_dtypes, 3,
                     string_multiply_promoter) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *partition_dtypes[] = {
        &PyArray_StringDType,
        &PyArray_StringDType,
        &PyArray_StringDType,
        &PyArray_StringDType,
        &PyArray_StringDType
    };

    const char *const partition_names[] = {"_partition", "_rpartition"};

    static STARTPOSITION partition_startpositions[] = {
        STARTPOSITION::FRONT, STARTPOSITION::BACK
    };

    for (int i=0; i<2; i++) {
        if (init_ufunc(umath, partition_names[i], partition_dtypes,
                       string_partition_resolve_descriptors,
                       string_partition_strided_loop, 2, 3, NPY_NO_CASTING,
                       (NPY_ARRAYMETHOD_FLAGS) 0, &partition_startpositions[i]) < 0) {
            return -1;
        }
    }

    PyArray_DTypeMeta *partition_tail[] = {
        &PyArray_StringDType, &PyArray_StringDType, &PyArray_StringDType,
    };

    for (int i=0; i<2; i++) {
        if (add_promoter_pair(umath, partition_names[i],
                              &PyArray_StringDType, &PyArray_UnicodeDType,
                              partition_tail, 3,
                              string_partition_promoter) < 0) {
            return -1;
        }
    }

    PyArray_DTypeMeta *slice_dtypes[] = {
        &PyArray_StringDType,
        &PyArray_IntpDType,
        &PyArray_IntpDType,
        &PyArray_IntpDType,
        &PyArray_StringDType,
    };

    if (init_ufunc(umath, "_slice", slice_dtypes, slice_resolve_descriptors,
                   slice_strided_loop, 4, 1, NPY_NO_CASTING,
                   (NPY_ARRAYMETHOD_FLAGS) 0, NULL) < 0) {
        return -1;
    }

    PyArray_DTypeMeta *slice_promoter_dtypes[] = {
        &PyArray_StringDType,
        &PyArray_IntAbstractDType,
        &PyArray_IntAbstractDType,
        &PyArray_IntAbstractDType,
        &PyArray_StringDType,
    };

    if (add_promoter(umath, "_slice", slice_promoter_dtypes, 5,
                     slice_promoter) < 0) {
        return -1;
    }

    return 0;
}
