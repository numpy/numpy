#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>

#include "numpy/ndarraytypes.h"
#include "numpy/arrayobject.h"

#include "dtypemeta.h"
#include "usertypes.h"
#include "abstractdtypes.h"
#include "convert_datatype.h"
#include "array_coercion.h"
#include "common.h"
#include "npy_static_data.h"


/*
 * Use static types for the numerical hierarchy.  Static types are immortal
 * on free-threaded CPython, avoiding contention on their reference counts
 * during dtype discovery (gh-33739).
 */
#define ABSTRACT_DTYPE(symbol, name, base) \
    static NPY_DType_Slots symbol##_slots; \
    NPY_NO_EXPORT PyArray_DTypeMeta symbol = {{{ \
            PyVarObject_HEAD_INIT(&PyArrayDTypeMeta_Type, 0) \
            .tp_name = "numpy.dtypes." name, \
            .tp_base = (PyTypeObject *)&base, \
            .tp_basicsize = sizeof(PyArray_Descr), \
            .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE \
                        | Py_TPFLAGS_DISALLOW_INSTANTIATION, \
        }}, \
        .type_num = -1, \
        .flags = NPY_DT_ABSTRACT | NPY_DT_NUMERIC, \
        .dt_slots = &symbol##_slots, \
    }

ABSTRACT_DTYPE(PyArray_NumberAbstractDType, "NumberAbstractDType",
               PyArrayDescr_Type);
ABSTRACT_DTYPE(PyArray_IntAbstractDType, "IntegerAbstractDType",
               PyArray_NumberAbstractDType);
ABSTRACT_DTYPE(PyArray_SignedIntegerAbstractDType, "SignedIntegerAbstractDType",
               PyArray_IntAbstractDType);
ABSTRACT_DTYPE(PyArray_UnsignedIntegerAbstractDType, "UnsignedIntegerAbstractDType",
               PyArray_IntAbstractDType);
ABSTRACT_DTYPE(PyArray_InexactAbstractDType, "InexactAbstractDType",
               PyArray_NumberAbstractDType);
ABSTRACT_DTYPE(PyArray_FloatAbstractDType, "FloatingAbstractDType",
               PyArray_InexactAbstractDType);
ABSTRACT_DTYPE(PyArray_ComplexAbstractDType, "ComplexFloatingAbstractDType",
               PyArray_InexactAbstractDType);

#undef ABSTRACT_DTYPE


static inline PyArray_Descr *
int_default_descriptor(PyArray_DTypeMeta* NPY_UNUSED(cls))
{
    return PyArray_DescrFromType(NPY_INTP);
}

static PyArray_Descr *
discover_descriptor_from_pylong(
        PyArray_DTypeMeta *NPY_UNUSED(cls), PyObject *obj)
{
    assert(PyLong_Check(obj));
    /*
     * We check whether long is good enough. If not, check longlong and
     * unsigned long before falling back to `object`.
     */
    long long value = PyLong_AsLongLong(obj);
    if (error_converting(value)) {
        PyErr_Clear();
    }
    else {
        if (NPY_MIN_INTP <= value && value <= NPY_MAX_INTP) {
            return PyArray_DescrFromType(NPY_INTP);
        }
        return PyArray_DescrFromType(NPY_LONGLONG);
    }

    unsigned long long uvalue = PyLong_AsUnsignedLongLong(obj);
    if (uvalue == (unsigned long long)-1 && PyErr_Occurred()){
        PyErr_Clear();
    }
    else {
        return PyArray_DescrFromType(NPY_ULONGLONG);
    }

    return PyArray_DescrFromType(NPY_OBJECT);
}


static inline PyArray_Descr *
float_default_descriptor(PyArray_DTypeMeta* NPY_UNUSED(cls))
{
    return PyArray_DescrFromType(NPY_DOUBLE);
}


static PyArray_Descr*
discover_descriptor_from_pyfloat(
        PyArray_DTypeMeta* NPY_UNUSED(cls), PyObject *obj)
{
    assert(PyFloat_CheckExact(obj));
    return PyArray_DescrFromType(NPY_DOUBLE);
}

static inline PyArray_Descr *
complex_default_descriptor(PyArray_DTypeMeta* NPY_UNUSED(cls))
{
    return PyArray_DescrFromType(NPY_CDOUBLE);
}

static PyArray_Descr*
discover_descriptor_from_pycomplex(
        PyArray_DTypeMeta* NPY_UNUSED(cls), PyObject *obj)
{
    assert(PyComplex_CheckExact(obj));
    return PyArray_DescrFromType(NPY_COMPLEX128);
}


NPY_NO_EXPORT int
initialize_abstract_dtypes(multiarray_umath_state *state)
{
    /*
     * Initialize the abstract DType classes that mirror the array-API "kind"
     * hierarchy (NumberAbstractDType -> IntegerAbstractDType ->
     * SignedIntegerAbstractDType / UnsignedIntegerAbstractDType, and
     * NumberAbstractDType -> InexactAbstractDType -> FloatingAbstractDType /
     * ComplexFloatingAbstractDType) and expose them on ``numpy.dtypes``.
     * This must run before ``set_typeinfo`` so the legacy concrete DType
     * classes can use these abstracts as ``tp_base``.
     */
    if (npy_cache_import_runtime("numpy.dtypes", "_add_dtype_helper",
                                 &state->runtime_imports._add_dtype_helper) < 0) {
        return -1;
    }
    PyArray_DTypeMeta *abstract_dtypes[] = {
        &PyArray_NumberAbstractDType,
        &PyArray_IntAbstractDType,
        &PyArray_SignedIntegerAbstractDType,
        &PyArray_UnsignedIntegerAbstractDType,
        &PyArray_InexactAbstractDType,
        &PyArray_FloatAbstractDType,
        &PyArray_ComplexAbstractDType,
    };
    for (size_t i = 0; i < Py_ARRAY_LENGTH(abstract_dtypes); ++i) {
        PyArray_DTypeMeta *dt = abstract_dtypes[i];
        if (PyType_Ready((PyTypeObject *)dt) < 0) {
            return -1;
        }
        PyObject *res = PyObject_CallFunctionObjArgs(
                NPY_ATOMIC_LOAD_PTR_RELAXED(state->runtime_imports._add_dtype_helper),
                (PyObject *)dt, Py_None, NULL);
        if (res == NULL) {
            return -1;
        }
        Py_DECREF(res);
    }

    /*
     * Set the scalar types at runtime since their addresses are not
     * compile-time constants on Windows.
     */
    struct {
        PyArray_DTypeMeta *dtype;
        PyTypeObject *scalar_type;
    } pyscalar_specs[] = {
        {&PyArray_PyLongDType, &PyLong_Type},
        {&PyArray_PyFloatDType, &PyFloat_Type},
        {&PyArray_PyComplexDType, &PyComplex_Type},
    };
    for (size_t i = 0; i < Py_ARRAY_LENGTH(pyscalar_specs); ++i) {
        PyArray_DTypeMeta *dt = pyscalar_specs[i].dtype;
        dt->scalar_type = pyscalar_specs[i].scalar_type;
        if (PyType_Ready((PyTypeObject *)dt) < 0) {
            return -1;
        }
        if (_PyArray_MapPyTypeToDType(dt, dt->scalar_type, NPY_FALSE) < 0) {
            return -1;
        }
    }
    return 0;
}


/*
 * Map ``str``, ``bytes``, and ``bool`` (for which we do not need abstract
 * versions) to their NumPy DTypes.  Must run after ``set_typeinfo`` because
 * it looks up the legacy DType classes via ``typenum_to_dtypemeta``.
 *
 * TODO: The ``is_known_scalar_type`` function is considered preliminary,
 *       the same could be achieved e.g. with additional abstract DTypes.
 */
NPY_NO_EXPORT int
map_legacy_pytypes_to_dtypes(void)
{
    PyArray_DTypeMeta *dtype;
    dtype = typenum_to_dtypemeta(NPY_UNICODE);
    if (_PyArray_MapPyTypeToDType(dtype, &PyUnicode_Type, NPY_FALSE) < 0) {
        return -1;
    }
    dtype = typenum_to_dtypemeta(NPY_STRING);
    if (_PyArray_MapPyTypeToDType(dtype, &PyBytes_Type, NPY_FALSE) < 0) {
        return -1;
    }
    dtype = typenum_to_dtypemeta(NPY_BOOL);
    if (_PyArray_MapPyTypeToDType(dtype, &PyBool_Type, NPY_FALSE) < 0) {
        return -1;
    }
    return 0;
}


/*
 * The following functions define the "common DType" for the abstract dtypes.
 *
 * Note that the logic with respect to the "higher" dtypes such as floats
 * could likely be more logically defined for them, but since NumPy dtypes
 * largely "know" each other, that is not necessary.
 */
static PyArray_DTypeMeta *
int_common_dtype(PyArray_DTypeMeta *NPY_UNUSED(cls), PyArray_DTypeMeta *other)
{
    if (NPY_DT_is_legacy(other) && other->type_num < NPY_NTYPES_LEGACY) {
        if (other->type_num == NPY_BOOL) {
            /* Use the default integer for bools: */
            return NPY_DT_NewRef(&PyArray_IntpDType);
        }
    }
    else if (NPY_DT_SLOTS(other)->common_dtype ==
            legacy_userdtype_common_dtype_function) {
        /* This is a back-compat fallback to usually do the right thing... */
        PyArray_DTypeMeta *uint8_dt = &PyArray_UInt8DType;
        PyArray_DTypeMeta *res = NPY_DT_CALL_common_dtype(other, uint8_dt);
        if (res == NULL) {
            PyErr_Clear();
        }
        else if (res == (PyArray_DTypeMeta *)Py_NotImplemented) {
            Py_DECREF(res);
        }
        else {
            return res;
        }
        /* Try again with `int8`, an error may have been set, though */
        PyArray_DTypeMeta *int8_dt = &PyArray_Int8DType;
        res = NPY_DT_CALL_common_dtype(other, int8_dt);
        if (res == NULL) {
            PyErr_Clear();
        }
        else if (res == (PyArray_DTypeMeta *)Py_NotImplemented) {
            Py_DECREF(res);
        }
        else {
            return res;
        }
        /* And finally, we will try the default integer, just for sports... */
        PyArray_DTypeMeta *default_int = &PyArray_IntpDType;
        res = NPY_DT_CALL_common_dtype(other, default_int);
        if (res == NULL) {
            PyErr_Clear();
        }
        return res;
    }
    Py_INCREF(Py_NotImplemented);
    return (PyArray_DTypeMeta *)Py_NotImplemented;
}


static PyArray_DTypeMeta *
float_common_dtype(PyArray_DTypeMeta *cls, PyArray_DTypeMeta *other)
{
    if (NPY_DT_is_legacy(other) && other->type_num < NPY_NTYPES_LEGACY) {
        if (other->type_num == NPY_BOOL || PyTypeNum_ISINTEGER(other->type_num)) {
            /* Use the default integer for bools and ints: */
            return NPY_DT_NewRef(&PyArray_DoubleDType);
        }
    }
    else if (other == &PyArray_PyLongDType) {
        Py_INCREF(cls);
        return cls;
    }
    else if (NPY_DT_SLOTS(other)->common_dtype ==
            legacy_userdtype_common_dtype_function) {
        /* This is a back-compat fallback to usually do the right thing... */
        PyArray_DTypeMeta *half_dt = &PyArray_HalfDType;
        PyArray_DTypeMeta *res = NPY_DT_CALL_common_dtype(other, half_dt);
        if (res == NULL) {
            PyErr_Clear();
        }
        else if (res == (PyArray_DTypeMeta *)Py_NotImplemented) {
            Py_DECREF(res);
        }
        else {
            return res;
        }
        /* Retry with double (the default float) */
        PyArray_DTypeMeta *double_dt = &PyArray_DoubleDType;
        res = NPY_DT_CALL_common_dtype(other, double_dt);
        return res;
    }
    Py_INCREF(Py_NotImplemented);
    return (PyArray_DTypeMeta *)Py_NotImplemented;
}


static PyArray_DTypeMeta *
complex_common_dtype(PyArray_DTypeMeta *cls, PyArray_DTypeMeta *other)
{
    if (NPY_DT_is_legacy(other) && other->type_num < NPY_NTYPES_LEGACY) {
        if (other->type_num == NPY_BOOL ||
                PyTypeNum_ISINTEGER(other->type_num)) {
            /* Use the default integer for bools and ints: */
            return NPY_DT_NewRef(&PyArray_CDoubleDType);
        }
    }
    else if (NPY_DT_SLOTS(other)->common_dtype ==
            legacy_userdtype_common_dtype_function) {
        /* This is a back-compat fallback to usually do the right thing... */
        PyArray_DTypeMeta *cfloat_dt = &PyArray_CFloatDType;
        PyArray_DTypeMeta *res = NPY_DT_CALL_common_dtype(other, cfloat_dt);
        if (res == NULL) {
            PyErr_Clear();
        }
        else if (res == (PyArray_DTypeMeta *)Py_NotImplemented) {
            Py_DECREF(res);
        }
        else {
            return res;
        }
        /* Retry with cdouble (the default complex) */
        PyArray_DTypeMeta *cdouble_dt = &PyArray_CDoubleDType;
        res = NPY_DT_CALL_common_dtype(other, cdouble_dt);
        return res;

    }
    else if (other == &PyArray_PyLongDType ||
             other == &PyArray_PyFloatDType) {
        Py_INCREF(cls);
        return cls;
    }
    Py_INCREF(Py_NotImplemented);
    return (PyArray_DTypeMeta *)Py_NotImplemented;
}


/* Implicit DTypes for value-based promotion of Python scalars. */
static NPY_DType_Slots pylongdtype_slots = {
    .discover_descr_from_pyobject = discover_descriptor_from_pylong,
    .default_descr = int_default_descriptor,
    .common_dtype = int_common_dtype,
};

NPY_NO_EXPORT PyArray_DTypeMeta PyArray_PyLongDType = {{{
        PyVarObject_HEAD_INIT(&PyArrayDTypeMeta_Type, 0)
        .tp_name = "numpy.dtypes._PyLongDType",
        .tp_base = (PyTypeObject *)&PyArray_IntAbstractDType,
        .tp_basicsize = sizeof(PyArray_Descr),
        .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    }},
    .type_num = -1,
    .flags = NPY_DT_NUMERIC,
    .dt_slots = &pylongdtype_slots,
};

static NPY_DType_Slots pyfloatdtype_slots = {
    .discover_descr_from_pyobject = discover_descriptor_from_pyfloat,
    .default_descr = float_default_descriptor,
    .common_dtype = float_common_dtype,
};

NPY_NO_EXPORT PyArray_DTypeMeta PyArray_PyFloatDType = {{{
        PyVarObject_HEAD_INIT(&PyArrayDTypeMeta_Type, 0)
        .tp_name = "numpy.dtypes._PyFloatDType",
        .tp_base = (PyTypeObject *)&PyArray_FloatAbstractDType,
        .tp_basicsize = sizeof(PyArray_Descr),
        .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    }},
    .type_num = -1,
    .flags = NPY_DT_NUMERIC,
    .dt_slots = &pyfloatdtype_slots,
};

static NPY_DType_Slots pycomplexdtype_slots = {
    .discover_descr_from_pyobject = discover_descriptor_from_pycomplex,
    .default_descr = complex_default_descriptor,
    .common_dtype = complex_common_dtype,
};

NPY_NO_EXPORT PyArray_DTypeMeta PyArray_PyComplexDType = {{{
        PyVarObject_HEAD_INIT(&PyArrayDTypeMeta_Type, 0)
        .tp_name = "numpy.dtypes._PyComplexDType",
        .tp_base = (PyTypeObject *)&PyArray_ComplexAbstractDType,
        .tp_basicsize = sizeof(PyArray_Descr),
        .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    }},
    .type_num = -1,
    .flags = NPY_DT_NUMERIC,
    .dt_slots = &pycomplexdtype_slots,
};


/*
 * Additional functions to deal with Python literal int, float, complex
 */
/*
 * This function takes an existing array operand and if the new descr does
 * not match, replaces it with a new array that has the correct descriptor
 * and holds exactly the scalar value.
 */
NPY_NO_EXPORT int
npy_update_operand_for_scalar(
    PyArrayObject **operand, PyObject *scalar, PyArray_Descr *descr,
    NPY_CASTING casting)
{
    if (PyArray_EquivTypes(PyArray_DESCR(*operand), descr)) {
        /*
         * Python integers require replacement for legacy type resolvers
         * (see `convert_ufunc_arguments` in `ufunc_object.c`). Opted-in
         * DTypes also need their own descriptor even when it is equivalent
         * to the temporary's descriptor.
         */
        if (!(PyArray_FLAGS(*operand) & NPY_ARRAY_WAS_PYTHON_INT) &&
                !(NPY_DTYPE(descr)->flags & NPY_DT_REPACK_PYSCALARS)) {
            return 0;
        }
    }
    else if (NPY_UNLIKELY(casting <= NPY_EQUIV_CASTING) &&
             descr->type_num != NPY_OBJECT) {
        const char *name = (scalar != NULL) ? Py_TYPE(scalar)->tp_name :
                ((PyArray_FLAGS(*operand) & NPY_ARRAY_WAS_PYTHON_INT) ? "int" :
                 ((PyArray_FLAGS(*operand) & NPY_ARRAY_WAS_PYTHON_FLOAT) ? "float" : "complex"));
        PyErr_Format(PyExc_TypeError,
            "cannot cast Python %s to %S under the casting rule %s",
            name, descr, npy_casting_to_string(casting));
        return -1;
    }

    Py_INCREF(descr);
    PyArrayObject *new = (PyArrayObject *)PyArray_NewFromDescr(
            &PyArray_Type, descr, 0, NULL, NULL, NULL, 0, NULL);
    if (new == NULL) {
        return -1;
    }
    Py_SETREF(*operand, new);
    if (scalar == NULL) {
        /* The ufunc.resolve_dtypes paths can go here.  Anything should go. */
        return 0;
    }
    return PyArray_SETITEM(new, PyArray_BYTES(*operand), scalar);
}


/*
 * If `*operand` (converted from item `i` of sequence `op`) is marked as a
 * Python int, float, complex or str, convert it again from the original
 * object once the operation's target descriptor is known, with the same
 * rules as ufuncs and `copyto`.
 */
NPY_NO_EXPORT int
npy_update_operand_if_pyscalar(
    PyArrayObject **operand, PyObject *op, Py_ssize_t i,
    PyArray_Descr *target, NPY_CASTING casting)
{
    if (!(PyArray_FLAGS(*operand) &
            (NPY_ARRAY_WAS_PYTHON_LITERAL | NPY_ARRAY_WAS_PYTHON_STR))) {
        return 0;
    }
    PyObject *scalar = PySequence_GetItem(op, i);
    if (scalar == NULL) {
        return -1;
    }
    /* Borrowed from the operand or replaced with a Python-scalar DType. */
    PyArray_DTypeMeta *DType = NPY_DTYPE(PyArray_DESCR(*operand));
    npy_mark_tmp_array_if_pyscalar(scalar, *operand, &DType);
    PyArray_Descr *descr = npy_find_descr_for_scalar(
            scalar, PyArray_DESCR(*operand), DType, NPY_DTYPE(target));
    if (descr == NULL) {
        Py_DECREF(scalar);
        return -1;
    }
    int res = npy_update_operand_for_scalar(operand, scalar, descr, casting);
    Py_DECREF(scalar);
    Py_DECREF(descr);
    return res;
}


/*
 * When a user passed a Python literal (int, float, complex), special promotion
 * rules mean that we don't know the exact descriptor that should be used.
 *
 * Typically, this just doesn't really matter.  Unfortunately, there are two
 * exceptions:
 * 1. The user might have passed `signature=` which may not be compatible.
 *    In that case, we cannot really assume "safe" casting.
 * 2. It is at least fathomable that a DType doesn't deal with this directly.
 *    or that using the original int64/object is wrong in the type resolution.
 *
 * The solution is to assume that we can use the common DType of the signature
 * and the Python scalar DType (`in_DT`) as a safe intermediate.
 */
NPY_NO_EXPORT PyArray_Descr *
npy_find_descr_for_scalar(
    PyObject *scalar, PyArray_Descr *original_descr,
    PyArray_DTypeMeta *in_DT, PyArray_DTypeMeta *op_DT)
{
    PyArray_Descr *res;
    /* There is a good chance, descriptors already match... */
    if (NPY_DTYPE(original_descr) == op_DT) {
        Py_INCREF(original_descr);
        return original_descr;
    }

    PyArray_DTypeMeta *common = PyArray_CommonDType(in_DT, op_DT);
    if (common == NULL) {
        PyErr_Clear();
        /* This is fine.  We simply assume the original descr is viable. */
        Py_INCREF(original_descr);
        return original_descr;
    }
    /* A very likely case is that there is nothing to do: */
    if (NPY_DTYPE(original_descr) == common) {
        Py_DECREF(common);
        Py_INCREF(original_descr);
        return original_descr;
    }
    if (!NPY_DT_is_parametric(common) ||
            /* In some paths we only have a scalar type, can't discover */
            scalar == NULL ||
            /* If the DType doesn't know the scalar type, guess at default. */
            !NPY_DT_CALL_is_known_scalar_type(common, Py_TYPE(scalar))) {
        if (common->singleton != NULL) {
            res = common->singleton;
            Py_INCREF(res);
        }
        else {
            res = NPY_DT_CALL_default_descr(common);
        }
    }
    else {
        res = NPY_DT_CALL_discover_descr_from_pyobject(common, scalar);
    }

    Py_DECREF(common);
    return res;
}
