/* numpy static data structs and initialization */
#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _UMATHMODULE
#define _MULTIARRAYMODULE

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>

#include "numpy/ndarraytypes.h"
#include "numpy/npy_common.h"
#include "numpy/arrayobject.h"
#include "npy_import.h"
#include "npy_static_data.h"
#include "extobj.h"
#include "module_state.h"

#define INTERN_STRING(struct_member, string)                              \
    assert(interned_str->struct_member == NULL);                         \
    interned_str->struct_member = PyUnicode_InternFromString(string);    \
    if (interned_str->struct_member == NULL) {                           \
        return -1;                                                       \
    }                                                                    \

NPY_NO_EXPORT int
intern_strings(void)
{
    npy_interned_str_struct *interned_str = &_npy_module_state->interned_str;

    INTERN_STRING(current_allocator, "current_allocator");
    INTERN_STRING(array, "__array__");
    INTERN_STRING(array_function, "__array_function__");
    INTERN_STRING(array_struct, "__array_struct__");
    INTERN_STRING(array_priority, "__array_priority__");
    INTERN_STRING(array_interface, "__array_interface__");
    INTERN_STRING(array_ufunc, "__array_ufunc__");
    INTERN_STRING(array_wrap, "__array_wrap__");
    INTERN_STRING(array_finalize, "__array_finalize__");
    INTERN_STRING(numpy_dtype, "__numpy_dtype__");
    INTERN_STRING(implementation, "_implementation");
    INTERN_STRING(axis1, "axis1");
    INTERN_STRING(axis2, "axis2");
    INTERN_STRING(item, "item");
    INTERN_STRING(like, "like");
    INTERN_STRING(numpy, "numpy");
    INTERN_STRING(where, "where");
    INTERN_STRING(convert, "convert");
    INTERN_STRING(preserve, "preserve");
    INTERN_STRING(convert_if_no_array, "convert_if_no_array");
    INTERN_STRING(cpu, "cpu");
    INTERN_STRING(dtype, "dtype");
    INTERN_STRING(order, "order");
    INTERN_STRING(C, "C");
    INTERN_STRING(
            array_err_msg_substr,
            "__array__() got an unexpected keyword argument 'copy'");
    INTERN_STRING(out, "out");
    INTERN_STRING(errmode_strings[0], "ignore");
    INTERN_STRING(errmode_strings[1], "warn");
    INTERN_STRING(errmode_strings[2], "raise");
    INTERN_STRING(errmode_strings[3], "call");
    INTERN_STRING(errmode_strings[4], "print");
    INTERN_STRING(errmode_strings[5], "log");
    INTERN_STRING(__dlpack__, "__dlpack__");
    INTERN_STRING(pyvals_name, "UFUNC_PYVALS_NAME");
    INTERN_STRING(legacy, "legacy");
    INTERN_STRING(__doc__, "__doc__");
    INTERN_STRING(__signature__, "__signature__");
    INTERN_STRING(copy, "copy");
    INTERN_STRING(dl_device, "dl_device");
    INTERN_STRING(max_version, "max_version");
    INTERN_STRING(array_dealloc, "array_dealloc");
    INTERN_STRING(real, "real");
    INTERN_STRING(imag, "imag");
    INTERN_STRING(sort, "sort");
    INTERN_STRING(argsort, "argsort");
    INTERN_STRING(as_arrays, "as_arrays");
    INTERN_STRING(wrap, "wrap");
    INTERN_STRING(subok, "subok");
    INTERN_STRING(to_scalar, "to_scalar");
    INTERN_STRING(partition, "partition");
    INTERN_STRING(argpartition, "argpartition");
    INTERN_STRING(_set_dtype, "_set_dtype");
    INTERN_STRING(conjugate, "conjugate");
    INTERN_STRING(astimezone, "astimezone");
    INTERN_STRING(value, "value");
    INTERN_STRING(year, "year");
    INTERN_STRING(month, "month");
    INTERN_STRING(day, "day");
    INTERN_STRING(hour, "hour");
    INTERN_STRING(minute, "minute");
    INTERN_STRING(second, "second");
    INTERN_STRING(microsecond, "microsecond");
    INTERN_STRING(tzinfo, "tzinfo");
    INTERN_STRING(utcoffset, "utcoffset");
    INTERN_STRING(total_seconds, "total_seconds");
    INTERN_STRING(days, "days");
    INTERN_STRING(seconds, "seconds");
    INTERN_STRING(microseconds, "microseconds");
    INTERN_STRING(reduce, "reduce");
    INTERN_STRING(_set_call_args, "_set_call_args");
    INTERN_STRING(ufunc, "ufunc");
    INTERN_STRING(accumulate, "accumulate");

    static const char *const method_name_strings[] = {
#define NPY_SCALAR_METHOD_NAME_STRING(name) #name,
        NPY_SCALAR_METHOD_NAMES(NPY_SCALAR_METHOD_NAME_STRING)
#undef NPY_SCALAR_METHOD_NAME_STRING
    };
    for (int i = 0; i < NPY_SCALAR_METHOD_COUNT; i++) {
        INTERN_STRING(scalar_method_names[i], method_name_strings[i]);
    }
    return 0;
}

#define IMPORT_GLOBAL(base_path, name, object)  \
    assert(object == NULL);                     \
    object = npy_import(base_path, name);       \
    if (object == NULL) {                       \
        return -1;                              \
    }


/*
 * Initializes global constants.
 *
 * All global constants should live inside the npy_static_pydata
 * struct.
 *
 * Not all entries in the struct are initialized here, some are
 * initialized later but care must be taken in those cases to initialize
 * the constant in a thread-safe manner, ensuring it is initialized
 * exactly once.
 *
 * Anything initialized here is initialized during module import which
 * the python interpreter ensures is done in a single thread.
 *
 * Anything imported here should not need the C-layer at all and will be
 * imported before anything on the C-side is initialized.
 */
NPY_NO_EXPORT int
initialize_static_globals(void)
{
    multiarray_umath_state *state = _npy_module_state;
    /*
     * Initialize contents of npy_static_pydata struct
     *
     * This struct holds cached references to python objects
     * that we want to keep alive for the lifetime of the
     * module for performance reasons
     */
    npy_static_pydata_struct *static_pydata = &state->static_pydata;

    IMPORT_GLOBAL("math", "floor",
                  static_pydata->math_floor_func);

    IMPORT_GLOBAL("math", "ceil",
                  static_pydata->math_ceil_func);

    IMPORT_GLOBAL("math", "trunc",
                  static_pydata->math_trunc_func);

    IMPORT_GLOBAL("math", "gcd",
                  static_pydata->math_gcd_func);

    IMPORT_GLOBAL("numpy.exceptions", "AxisError",
                  static_pydata->AxisError);

    IMPORT_GLOBAL("numpy.exceptions", "ComplexWarning",
                  static_pydata->ComplexWarning);

    IMPORT_GLOBAL("numpy.exceptions", "DTypePromotionError",
                  static_pydata->DTypePromotionError);

    IMPORT_GLOBAL("numpy.exceptions", "TooHardError",
                  static_pydata->TooHardError);

    IMPORT_GLOBAL("numpy.exceptions", "VisibleDeprecationWarning",
                  static_pydata->VisibleDeprecationWarning);

    IMPORT_GLOBAL("numpy._globals", "_CopyMode",
                  static_pydata->_CopyMode);

    IMPORT_GLOBAL("numpy._globals", "_NoValue",
                  static_pydata->_NoValue);
#if defined(Py_GIL_DISABLED) && PY_VERSION_HEX >= 0x030e0000
    /*
     * _NoValue is the default of many Python-level functions, so each call
     * copies it into the new frame. Deferred reference counting avoids
     * contention on its reference count between threads.
     */
    PyUnstable_Object_EnableDeferredRefcount(static_pydata->_NoValue);
#endif

    IMPORT_GLOBAL("numpy._core._exceptions", "_ArrayMemoryError",
                  static_pydata->_ArrayMemoryError);

    IMPORT_GLOBAL("numpy._core._exceptions", "_UFuncBinaryResolutionError",
                  static_pydata->_UFuncBinaryResolutionError);

    IMPORT_GLOBAL("numpy._core._exceptions", "_UFuncInputCastingError",
                  static_pydata->_UFuncInputCastingError);

    IMPORT_GLOBAL("numpy._core._exceptions", "_UFuncNoLoopError",
                  static_pydata->_UFuncNoLoopError);

    IMPORT_GLOBAL("numpy._core._exceptions", "_UFuncNoReductionLoopError",
                  static_pydata->_UFuncNoReductionLoopError);

    IMPORT_GLOBAL("numpy._core._exceptions", "_UFuncOutputCastingError",
                  static_pydata->_UFuncOutputCastingError);

    IMPORT_GLOBAL("numpy._core.printoptions", "format_options",
                  static_pydata->format_options);

    IMPORT_GLOBAL("os", "fspath",
                  static_pydata->os_fspath);

    IMPORT_GLOBAL("os", "PathLike",
                  static_pydata->os_PathLike);

    // default_truediv_type_tup
    PyArray_Descr *tmp = PyArray_DescrFromType(NPY_DOUBLE);
    static_pydata->default_truediv_type_tup =
            PyTuple_Pack(3, tmp, tmp, tmp);
    Py_DECREF(tmp);
    if (static_pydata->default_truediv_type_tup == NULL) {
        return -1;
    }

    static_pydata->legacy_resolver_promoting =
            PyContextVar_New("numpy._legacy_resolver_promoting", Py_False);
    if (static_pydata->legacy_resolver_promoting == NULL) {
        return -1;
    }

    npy_interned_str_struct *interned_str = &state->interned_str;

    static_pydata->kwnames_is_copy = PyTuple_Pack(1, interned_str->copy);
    if (static_pydata->kwnames_is_copy == NULL) {
        return -1;
    }

    static_pydata->wrapit_kwnames_subok = PyTuple_Pack(1, interned_str->subok);
    if (static_pydata->wrapit_kwnames_subok == NULL) {
        return -1;
    }

    static_pydata->wrapit_kwnames_to_scalar = PyTuple_Pack(1, interned_str->to_scalar);
    if (static_pydata->wrapit_kwnames_to_scalar == NULL) {
        return -1;
    }

    static_pydata->kwnames_dtype = PyTuple_Pack(1, interned_str->dtype);
    if (static_pydata->kwnames_dtype == NULL) {
        return -1;
    }

    static_pydata->kwnames_out = PyTuple_Pack(1, interned_str->out);
    if (static_pydata->kwnames_out == NULL) {
        return -1;
    }

    static_pydata->kwnames_dtype_out = PyTuple_Pack(
            2, interned_str->dtype, interned_str->out);
    if (static_pydata->kwnames_dtype_out == NULL) {
        return -1;
    }

    static_pydata->kwnames_dtype_order_out = PyTuple_Pack(
            3, interned_str->dtype, interned_str->order, interned_str->out);
    if (static_pydata->kwnames_dtype_order_out == NULL) {
        return -1;
    }

    static_pydata->one_obj = PyLong_FromLong((long) 1);
    if (static_pydata->one_obj == NULL) {
        return -1;
    }

    static_pydata->zero_obj = PyLong_FromLong((long) 0);
    if (static_pydata->zero_obj == NULL) {
        return -1;
    }

    static_pydata->dl_call_kwnames =
            PyTuple_Pack(3, interned_str->dl_device,
                            interned_str->copy,
                            interned_str->max_version);
    if (static_pydata->dl_call_kwnames == NULL) {
        return -1;
    }

    static_pydata->dl_cpu_device_tuple = Py_BuildValue("(i,i)", 1, 0);
    if (static_pydata->dl_cpu_device_tuple == NULL) {
        return -1;
    }

    static_pydata->dl_max_version = Py_BuildValue("(i,i)", 1, 0);
    if (static_pydata->dl_max_version == NULL) {
        return -1;
    }

    static_pydata->dlpack_dtype_registry = PyDict_New();
    if (static_pydata->dlpack_dtype_registry == NULL) {
        return -1;
    }

    static_pydata->dlpack_export_registry = PyDict_New();
    if (static_pydata->dlpack_export_registry == NULL) {
        return -1;
    }

    /*
     * Initialize contents of npy_static_cdata struct
     *
     * Note that some entries are initialized elsewhere. Care
     * must be taken to ensure all entries are initialized during
     * module initialization and immutable thereafter.
     *
     * This struct holds global static caches. These are set
     * up this way for performance reasons.
     */
    npy_static_cdata_struct *cdata = &state->static_cdata;

    PyObject *flags = PySys_GetObject("flags");  /* borrowed object */
    if (flags == NULL) {
        PyErr_SetString(PyExc_AttributeError, "cannot get sys.flags");
        return -1;
    }
    PyObject *level = PyObject_GetAttrString(flags, "optimize");
    if (level == NULL) {
        return -1;
    }
    cdata->optimize = PyLong_AsLong(level);
    Py_DECREF(level);

    /*
     * see unpack_bits for how this table is used.
     *
     * LUT for bigendian bitorder, littleendian is handled via
     * byteswapping in the loop.
     *
     * 256 8 byte blocks representing 8 bits expanded to 1 or 0 bytes
     */
    npy_intp j;
    for (j=0; j < 256; j++) {
        npy_intp k;
        for (k=0; k < 8; k++) {
            npy_uint8 v = (j & (1 << k)) == (1 << k);
            cdata->unpack_lookup_big[j].bytes[7 - k] = v;
        }
    }

    return 0;
}


/*
 * Verifies all entries in npy_interned_str and npy_static_pydata are
 * non-NULL.
 *
 * Called at the end of initialization for _multiarray_umath. Some
 * entries are initialized outside of this file because they depend on
 * items that are initialized late in module initialization but they
 * should all be initialized by the time this function is called.
 */
NPY_NO_EXPORT int
verify_static_structs_initialized(void) {
    multiarray_umath_state *state = _npy_module_state;
    // verify all entries in npy_interned_str are filled in
    npy_interned_str_struct *interned_str = &state->interned_str;
    for (int i=0; i < (sizeof(npy_interned_str_struct)/sizeof(PyObject *)); i++) {
        if (*(((PyObject **)interned_str) + i) == NULL) {
            PyErr_Format(
                    PyExc_SystemError,
                    "NumPy internal error: NULL entry detected in "
                    "npy_interned_str at index %d", i);
            return -1;
        }
    }

    // verify all entries in npy_static_pydata are filled in
    npy_static_pydata_struct *static_pydata = &state->static_pydata;
    for (int i=0; i < (sizeof(npy_static_pydata_struct)/sizeof(PyObject *)); i++) {
        if (*(((PyObject **)static_pydata) + i) == NULL) {
            PyErr_Format(
                    PyExc_SystemError,
                    "NumPy internal error: NULL entry detected in "
                    "npy_static_pydata at index %d", i);
            return -1;
        }
    }
    return 0;
}
