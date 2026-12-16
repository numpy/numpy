/**
 * This module provides the inner loops for the searchsorted gufuncs
 */

#define _UMATHMODULE
#define _MULTIARRAYMODULE
#define NPY_NO_DEPRECATED_API NPY_API_VERSION

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "numpy/arrayobject.h"
#include "numpy/ndarraytypes.h"
#include "numpy/npy_common.h"
#include "numpy/npy_math.h"

#include "array_method.h"
#include "dispatching.h"
#include "dtypemeta.h"
#include "ufunc_object.h"

#include "npy_binsearch.h"
#include "common.h"
#include "gil_utils.h"
#include "stringdtype/dtype.h"


#include "searchsorted.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof(a[0]))


/*
 * Comparing against a NaN key raises FE_INVALID, which searchsorted has never
 * reported.  NPY_METH_NO_FLOATINGPOINT_ERRORS does not help: for a gufunc it
 * is combined with the iterator transfer flags, which are zero when nothing
 * is buffered, and the combination only keeps the flag if both sides have it.
 * So drop what the searches raise and put back what the caller had pending.
 */
static inline int
searchsorted_save_floatstatus(char *param)
{
    return npy_clear_floatstatus_barrier(param);
}

static inline void
searchsorted_restore_floatstatus(char *param, int saved)
{
    npy_clear_floatstatus_barrier(param);
    if (saved & NPY_FPE_DIVIDEBYZERO) {
        npy_set_floatstatus_divbyzero();
    }
    if (saved & NPY_FPE_OVERFLOW) {
        npy_set_floatstatus_overflow();
    }
    if (saved & NPY_FPE_UNDERFLOW) {
        npy_set_floatstatus_underflow();
    }
    if (saved & NPY_FPE_INVALID) {
        npy_set_floatstatus_invalid();
    }
}


/*
 * How a loop compares: with the dedicated kernels from binsearch.cpp, with
 * the legacy comparison function, or with StringDType's, which needs the
 * allocators of both operands held.
 */
enum class searchsorted_cmp { typed, legacy, string };


static int
searchsorted_compare(const void *a, const void *b, PyArrayObject *arr_a,
                     PyArrayObject *NPY_UNUSED(arr_b))
{
    PyArray_CompareFunc *compare =
            PyDataType_GetArrFuncs(PyArray_DESCR(arr_a))->compare;
    return compare(a, b, arr_a);
}


template <searchsorted_cmp cmp>
static PyArray_BinSearchCompareFunc *
searchsorted_compare_func()
{
    if constexpr (cmp == searchsorted_cmp::legacy) {
        return &searchsorted_compare;
    }
    else if constexpr (cmp == searchsorted_cmp::string) {
        return &stringdtype_binsearch_compare;
    }
    return NULL;
}


/*
 * The comparison functions only read the descriptor off the array they are
 * handed, so a stack array carrying just that is enough.
 */
static inline PyArrayObject_fields
searchsorted_dummy_array(PyArray_Descr *descr)
{
    PyArrayObject_fields arr = {};
    arr.descr = descr;
    return arr;
}


/*
 * StringDType searches without the GIL and its comparison only sets an
 * error, so take the GIL to look for one once the search is done.
 */
static int
searchsorted_error_occurred(void)
{
    NPY_ALLOW_C_API_DEF;
    NPY_ALLOW_C_API;
    int occurred = PyErr_Occurred() != NULL;
    NPY_DISABLE_C_API;
    return occurred;
}


template <searchsorted_cmp cmp, NPY_SEARCHSIDE side>
static int
searchsorted_loop(PyArrayMethod_Context *context, char *const data[],
                  npy_intp const dimensions[], npy_intp const strides[],
                  NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_Descr *const *descrs = context->descriptors;
    PyArray_BinSearchFunc *bs = get_binsearch_func(descrs[0], side);
    if (bs == NULL) {
        /* Unreachable, but the typed loop may run without the GIL. */
        npy_gil_error(PyExc_TypeError, "compare not supported for type");
        return -1;
    }
    PyArrayObject_fields arr_a = searchsorted_dummy_array(descrs[0]);
    PyArrayObject_fields arr_v = searchsorted_dummy_array(descrs[1]);
    int needs_api = cmp == searchsorted_cmp::legacy
                    && PyDataType_FLAGCHK(descrs[0], NPY_NEEDS_PYAPI);
    npy_string_allocator *allocators[2] = {NULL, NULL};
    if constexpr (cmp == searchsorted_cmp::string) {
        NpyString_acquire_allocators(2, descrs, allocators);
    }

    npy_intp n_outer = dimensions[0];
    npy_intp n = dimensions[1];
    npy_intp m = dimensions[2];

    /* outer strides for a, v, out, then their core strides */
    npy_intp s_a = strides[0], s_v = strides[1], s_out = strides[2];
    npy_intp a_str = strides[3], v_str = strides[4], out_str = strides[5];

    char *a_o = data[0], *v_o = data[1], *out_o = data[2];

    int ret = 0;
    int saved = searchsorted_save_floatstatus((char *)&n_outer);
    for (npy_intp k = 0; k < n_outer; k++,
                                      a_o += s_a, v_o += s_v, out_o += s_out) {
        bs(a_o, v_o, out_o, n, m, a_str, v_str, out_str,
           (PyArrayObject *)&arr_v, (PyArrayObject *)&arr_a,
           searchsorted_compare_func<cmp>());
        /* A comparison holding the GIL may have raised; do not keep
         * searching on top of a pending error. */
        if (needs_api && PyErr_Occurred()) {
            ret = -1;
            break;
        }
    }
    searchsorted_restore_floatstatus((char *)&n_outer, saved);
    if constexpr (cmp == searchsorted_cmp::string) {
        NpyString_release_allocators(2, allocators);
        if (searchsorted_error_occurred()) {
            ret = -1;
        }
    }
    return ret;
}


template <searchsorted_cmp cmp, NPY_SEARCHSIDE side>
static int
searchsorted_sorter_loop(PyArrayMethod_Context *context, char *const data[],
                         npy_intp const dimensions[], npy_intp const strides[],
                         NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_Descr *const *descrs = context->descriptors;
    PyArray_ArgBinSearchFunc *bs = get_argbinsearch_func(descrs[0], side);
    if (bs == NULL) {
        /* Unreachable, but the typed loop may run without the GIL. */
        npy_gil_error(PyExc_TypeError, "compare not supported for type");
        return -1;
    }
    PyArrayObject_fields arr_a = searchsorted_dummy_array(descrs[0]);
    PyArrayObject_fields arr_v = searchsorted_dummy_array(descrs[1]);
    int needs_api = cmp == searchsorted_cmp::legacy
                    && PyDataType_FLAGCHK(descrs[0], NPY_NEEDS_PYAPI);
    npy_string_allocator *allocators[2] = {NULL, NULL};
    if constexpr (cmp == searchsorted_cmp::string) {
        NpyString_acquire_allocators(2, descrs, allocators);
    }

    npy_intp n_outer = dimensions[0];
    npy_intp n = dimensions[1];
    npy_intp m = dimensions[2];

    /* outer strides for a, v, sorter, out, then their core strides */
    npy_intp s_a = strides[0], s_v = strides[1];
    npy_intp s_sort = strides[2], s_out = strides[3];
    npy_intp a_str = strides[4], v_str = strides[5];
    npy_intp sort_str = strides[6], out_str = strides[7];

    char *a_o = data[0], *v_o = data[1], *sort_o = data[2], *out_o = data[3];

    int ret = 0;
    int saved = searchsorted_save_floatstatus((char *)&n_outer);
    for (npy_intp k = 0; k < n_outer; k++, a_o += s_a, v_o += s_v,
                                          sort_o += s_sort, out_o += s_out) {
        if (bs(a_o, v_o, sort_o, out_o, n, m, a_str, v_str, sort_str, out_str,
               (PyArrayObject *)&arr_v, (PyArrayObject *)&arr_a,
               searchsorted_compare_func<cmp>()) < 0) {
            /* The kernel reports an out of bounds sorter entry but does not
             * set an error itself. */
            npy_gil_error(PyExc_ValueError, "Sorter index out of range.");
            ret = -1;
            break;
        }
        /* A comparison holding the GIL may have raised; do not keep
         * searching on top of a pending error. */
        if (needs_api && PyErr_Occurred()) {
            ret = -1;
            break;
        }
    }
    searchsorted_restore_floatstatus((char *)&n_outer, saved);
    if constexpr (cmp == searchsorted_cmp::string) {
        NpyString_release_allocators(2, allocators);
        if (searchsorted_error_occurred()) {
            ret = -1;
        }
    }
    return ret;
}


/*
 * The legacy comparisons read both searched operands through
 * `descriptors[0]`, so they have to end up on one canonical descriptor.  The
 * loop only pins the DType, leaving `a` and `v` free to arrive with different
 * units, itemsizes or byte orders, so promote them here and let the machinery
 * cast.  StringDType compares each operand through its own descriptor.
 */
static NPY_CASTING
searchsorted_resolve_descriptors(
        PyArrayMethodObject *method,
        PyArray_DTypeMeta *const NPY_UNUSED(dtypes[]),
        PyArray_Descr *const given_descrs[],
        PyArray_Descr *loop_descrs[],
        npy_intp *NPY_UNUSED(view_offset))
{
    if (NPY_DTYPE(given_descrs[0]) == &PyArray_StringDType) {
        loop_descrs[0] = (PyArray_Descr *)Py_NewRef(given_descrs[0]);
        loop_descrs[1] = (PyArray_Descr *)Py_NewRef(given_descrs[1]);
    }
    else {
        if (PyArray_EquivTypes(given_descrs[0], given_descrs[1])) {
            /* Equivalent is not enough, the kernels need native byte order. */
            loop_descrs[0] = NPY_DT_CALL_ensure_canonical(given_descrs[0]);
        }
        else {
            loop_descrs[0] = PyArray_PromoteTypes(given_descrs[0],
                                                  given_descrs[1]);
        }
        if (loop_descrs[0] == NULL) {
            return (NPY_CASTING)-1;
        }
        loop_descrs[1] = (PyArray_Descr *)Py_NewRef(loop_descrs[0]);
    }

    /* The sorter, if any, and the result are always intp. */
    for (int i = 2; i < method->nin + method->nout; i++) {
        loop_descrs[i] = PyArray_DescrFromType(NPY_INTP);
    }
    return NPY_NO_CASTING;
}


template <searchsorted_cmp cmp>
static void *
searchsorted_loop_for(int with_sorter, NPY_SEARCHSIDE side)
{
    if (side == NPY_SEARCHLEFT) {
        return with_sorter
                ? (void *)searchsorted_sorter_loop<cmp, NPY_SEARCHLEFT>
                : (void *)searchsorted_loop<cmp, NPY_SEARCHLEFT>;
    }
    return with_sorter
            ? (void *)searchsorted_sorter_loop<cmp, NPY_SEARCHRIGHT>
            : (void *)searchsorted_loop<cmp, NPY_SEARCHRIGHT>;
}


static int
add_searchsorted_loop(PyObject *ufunc, PyArray_DTypeMeta *dt, int with_sorter,
                      NPY_SEARCHSIDE side, searchsorted_cmp cmp)
{
    /* {a, v, out} or {a, v, sorter, out} */
    PyArray_DTypeMeta *dtypes[4] = {
            dt, dt, &PyArray_IntpDType, &PyArray_IntpDType};

    void *loop = NULL;
    switch (cmp) {
        case searchsorted_cmp::typed:
            loop = searchsorted_loop_for<searchsorted_cmp::typed>(
                    with_sorter, side);
            break;
        case searchsorted_cmp::legacy:
            loop = searchsorted_loop_for<searchsorted_cmp::legacy>(
                    with_sorter, side);
            break;
        case searchsorted_cmp::string:
            loop = searchsorted_loop_for<searchsorted_cmp::string>(
                    with_sorter, side);
            break;
    }
    PyType_Slot slots[] = {
        {NPY_METH_strided_loop, loop},
        {NPY_METH_resolve_descriptors,
         (void *)&searchsorted_resolve_descriptors},
        {0, NULL}
    };

    PyArrayMethod_Spec spec = {};
    spec.name = with_sorter ? "searchsorted_sorter_loop" : "searchsorted_loop";
    spec.nin = with_sorter ? 3 : 2;
    spec.nout = 1;
    spec.casting = NPY_NO_CASTING;
    /* Discarded by the gufunc machinery, see searchsorted_restore_floatstatus */
    spec.flags = NPY_METH_NO_FLOATINGPOINT_ERRORS;
    /*
     * Only the legacy comparisons that reach Python need the GIL: object
     * always does, and VOID_compare does even without object fields.
     */
    if (dt->type_num == NPY_OBJECT || dt->type_num == NPY_VOID) {
        spec.flags = (NPY_ARRAYMETHOD_FLAGS)(spec.flags
                                             | NPY_METH_REQUIRES_PYAPI);
    }
    spec.dtypes = dtypes;
    spec.slots = slots;

    return PyUFunc_AddLoopFromSpec_int(ufunc, &spec, 1);
}


static int
add_searchsorted_loop_for_typenum(PyObject *ufunc, int typenum,
                                  int with_sorter, NPY_SEARCHSIDE side,
                                  searchsorted_cmp cmp)
{
    PyArray_DTypeMeta *dt = PyArray_DTypeFromTypeNum(typenum);
    if (dt == NULL) {
        return -1;
    }
    int ret = add_searchsorted_loop(ufunc, dt, with_sorter, side, cmp);
    Py_DECREF(dt);
    return ret;
}


/*
 * The sorter and the result are always intp, so correct them, for instance
 * for a direct call with a sorter of another integer dtype.  The wrapper
 * casts both searched operands to one descriptor.
 */
static int
searchsorted_promoter(PyObject *ufunc, PyArray_DTypeMeta *const op_dtypes[],
                      PyArray_DTypeMeta *const NPY_UNUSED(signature[]),
                      PyArray_DTypeMeta *new_op_dtypes[])
{
    PyUFuncObject *ufunc_obj = (PyUFuncObject *)ufunc;
    PyArray_DTypeMeta *dt = op_dtypes[0];

    if (dt == NULL || op_dtypes[1] != dt) {
        return -1;
    }
    new_op_dtypes[0] = NPY_DT_NewRef(dt);
    new_op_dtypes[1] = NPY_DT_NewRef(dt);
    for (int i = 2; i < ufunc_obj->nargs; i++) {
        new_op_dtypes[i] = NPY_DT_NewRef(&PyArray_IntpDType);
    }
    return 0;
}


static int
add_searchsorted_promoter(PyObject *ufunc)
{
    PyUFuncObject *ufunc_obj = (PyUFuncObject *)ufunc;
    PyObject *dtypes[4];

    for (int i = 0; i < ufunc_obj->nargs; i++) {
        dtypes[i] = (PyObject *)&PyArrayDescr_Type;
    }
    PyObject *info = PyArray_TupleFromItems(ufunc_obj->nargs, dtypes, 0);
    if (info == NULL) {
        return -1;
    }
    PyObject *promoter = PyCapsule_New((void *)&searchsorted_promoter,
                                       "numpy._ufunc_promoter", NULL);
    if (promoter == NULL) {
        Py_DECREF(info);
        return -1;
    }
    int res = PyUFunc_AddPromoter(ufunc, info, promoter);
    Py_DECREF(info);
    Py_DECREF(promoter);
    return res;
}


NPY_NO_EXPORT int
init_searchsorted_ufuncs(PyObject *umath)
{
    /* Keep in sync with the tag list in npysort/binsearch.cpp. */
    static const int typed_typenums[] = {
        NPY_BOOL,
        NPY_BYTE, NPY_UBYTE, NPY_SHORT, NPY_USHORT,
        NPY_INT, NPY_UINT, NPY_LONG, NPY_ULONG,
        NPY_LONGLONG, NPY_ULONGLONG,
        NPY_HALF, NPY_FLOAT, NPY_DOUBLE, NPY_LONGDOUBLE,
        NPY_CFLOAT, NPY_CDOUBLE, NPY_CLONGDOUBLE,
        NPY_DATETIME, NPY_TIMEDELTA,
    };

    /* Searched through the legacy comparison function. */
    static const int legacy_typenums[] = {
        NPY_OBJECT, NPY_STRING, NPY_UNICODE, NPY_VOID,
    };

    static const struct {
        const char *name;
        int with_sorter;
        NPY_SEARCHSIDE side;
    } ufuncs[] = {
        {"_searchsorted_left", 0, NPY_SEARCHLEFT},
        {"_searchsorted_right", 0, NPY_SEARCHRIGHT},
        {"_searchsorted_left_sorter", 1, NPY_SEARCHLEFT},
        {"_searchsorted_right_sorter", 1, NPY_SEARCHRIGHT},
    };

    for (size_t u = 0; u < ARRAY_SIZE(ufuncs); u++) {
        PyObject *name = PyUnicode_FromString(ufuncs[u].name);
        if (name == NULL) {
            return -1;
        }
        PyObject *ufunc = PyObject_GetItem(umath, name);
        Py_DECREF(name);
        if (ufunc == NULL) {
            return -1;
        }
        int res = 0;
        for (size_t i = 0;
                res == 0 && i < ARRAY_SIZE(typed_typenums); i++) {
            res = add_searchsorted_loop_for_typenum(
                    ufunc, typed_typenums[i], ufuncs[u].with_sorter,
                    ufuncs[u].side, searchsorted_cmp::typed);
        }
        for (size_t i = 0;
                res == 0 && i < ARRAY_SIZE(legacy_typenums); i++) {
            res = add_searchsorted_loop_for_typenum(
                    ufunc, legacy_typenums[i], ufuncs[u].with_sorter,
                    ufuncs[u].side, searchsorted_cmp::legacy);
        }
        if (res == 0) {
            res = add_searchsorted_loop(
                    ufunc, &PyArray_StringDType, ufuncs[u].with_sorter,
                    ufuncs[u].side, searchsorted_cmp::string);
        }
        if (res == 0) {
            res = add_searchsorted_promoter(ufunc);
        }
        Py_DECREF(ufunc);
        if (res < 0) {
            return -1;
        }
    }
    return 0;
}
