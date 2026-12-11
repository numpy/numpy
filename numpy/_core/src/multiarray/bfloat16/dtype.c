/* Implementation of the native NumPy BFloat16 DType and np.bfloat16 scalar */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
/* Needed so PyUFunc_GiveFloatingpointErrors links directly instead of via PyUFunc_API. */
#define _UMATHMODULE

#include "numpy/arrayobject.h"
#include "numpy/arrayscalars.h"
#include "numpy/ndarraytypes.h"
#include "numpy/npy_math.h"
#include "numpy/halffloat.h"
#include "numpy/ufuncobject.h"

#include "abstractdtypes.h"
#include "array_method.h"
#include "common.h"
#include "conversion_utils.h"
#include "dragon4.h"
#include "dtypemeta.h"
#include "module_state.h"
#include "multiarraymodule.h"
#include "npy_import.h"
#include "npy_pycompat.h"
#include "npy_sort.h"
#include "npy_static_data.h"
#include "numpyos.h"
#include "scalartypes.h"

#include "bfloat16/bfloat16_math.h"
#include "bfloat16/casts.h"
#include "bfloat16/dtype.h"


static PyArray_Descr *bfloat16_swapped_singleton = NULL;

static PyObject *
bfloat16_alloc_scalar(PyTypeObject *subtype, npy_bfloat16 val)
{
    PyBFloat16ScalarObject *obj =
            (PyBFloat16ScalarObject *)subtype->tp_alloc(subtype, 0);
    if (obj == NULL) {
        return NULL;
    }
    obj->obval = val;
    return (PyObject *)obj;
}

NPY_NO_EXPORT PyObject *
PyBFloat16_FromBFloat16(npy_bfloat16 val)
{
    return bfloat16_alloc_scalar(&PyBFloat16ArrType_Type, val);
}

/*
 * Convert an arbitrarily large Python int (overflow != 0) to double using
 * round-to-odd so a subsequent float32 -> bfloat16 conversion rounds once.
 */
static int
pylong_to_bfloat16_overflow(PyObject *arg, int is_negative, npy_bfloat16 *out)
{
    /*
     * Use PyLong's C number methods directly so int subclasses with overridden
     * __neg__/__rshift__/__lshift__ cannot return non-PyLong objects to
     * _PyLong_NumBits.
     */
    PyObject *mag = is_negative
            ? PyLong_Type.tp_as_number->nb_negative(arg)
            : Py_NewRef(arg);
    if (mag == NULL) {
        return -1;
    }
    Py_ssize_t nbits = _PyLong_NumBits(mag);
    if (nbits == (Py_ssize_t)-1 && PyErr_Occurred()) {
        Py_DECREF(mag);
        return -1;
    }
    /* Anything >= 2^128 overflows bfloat16 to +-inf. */
    if (nbits > 128) {
        Py_DECREF(mag);
        npy_set_floatstatus_overflow();
        *out = is_negative ? NPY_BFLOAT16_NINF : NPY_BFLOAT16_PINF;
        return 0;
    }
    /*
     * Shift down to fit in 53 bits with sticky LSB (round-to-odd in double),
     * then scale back and convert via npy_double_to_bfloat16.
     * Caller guarantees |arg| >= 2^63, so nbits >= 64 and shift >= 11.
     */
    Py_ssize_t shift = nbits - 53;
    PyObject *shift_obj = PyLong_FromSsize_t(shift);
    if (shift_obj == NULL) {
        Py_DECREF(mag);
        return -1;
    }
    PyObject *top_obj = PyLong_Type.tp_as_number->nb_rshift(mag, shift_obj);
    if (top_obj == NULL) {
        Py_DECREF(shift_obj);
        Py_DECREF(mag);
        return -1;
    }
    uint64_t top = PyLong_AsUnsignedLongLong(top_obj);
    if (top == (uint64_t)-1 && PyErr_Occurred()) {
        Py_DECREF(top_obj);
        Py_DECREF(shift_obj);
        Py_DECREF(mag);
        return -1;
    }
    /* Check if any shifted-out bits were non-zero. */
    if ((top & 1u) == 0u) {
        PyObject *reconstructed = PyLong_Type.tp_as_number->nb_lshift(top_obj, shift_obj);
        if (reconstructed == NULL) {
            Py_DECREF(top_obj);
            Py_DECREF(shift_obj);
            Py_DECREF(mag);
            return -1;
        }
        int ne = PyObject_RichCompareBool(reconstructed, mag, Py_NE);
        Py_DECREF(reconstructed);
        if (ne < 0) {
            Py_DECREF(top_obj);
            Py_DECREF(shift_obj);
            Py_DECREF(mag);
            return -1;
        }
        if (ne) {
            top |= 1u;
        }
    }
    Py_DECREF(top_obj);
    Py_DECREF(shift_obj);
    Py_DECREF(mag);

    double d = ldexp((double)top, (int)shift);
    if (is_negative) {
        d = -d;
    }
    *out = npy_double_to_bfloat16_checked(d);
    return 0;
}

static int
bfloat16_check_cast_overflow(char *param)
{
    int fpe = npy_get_floatstatus_barrier(param);
    if (fpe & NPY_FPE_OVERFLOW) {
        return PyUFunc_GiveFloatingpointErrors("cast", NPY_FPE_OVERFLOW);
    }
    return 0;
}

NPY_NO_EXPORT int
PyBFloat16_FromPyObject(PyObject *obj, npy_bfloat16 *out)
{
    if (Py_IS_TYPE(obj, &PyBFloat16ArrType_Type)) {
        *out = ((PyBFloat16ScalarObject *)obj)->obval;
        return 0;
    }
    if (PyFloat_Check(obj)) {
        *out = npy_double_to_bfloat16_checked(PyFloat_AS_DOUBLE(obj));
        return 0;
    }
    if (PyBool_Check(obj)) {
        *out = (obj == Py_True) ? NPY_BFLOAT16_ONE : NPY_BFLOAT16_PZERO;
        return 0;
    }
    if (PyLong_Check(obj)) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (v == -1 && PyErr_Occurred()) {
            return -1;
        }
        if (overflow != 0) {
            return pylong_to_bfloat16_overflow(obj, overflow < 0, out);
        }
        *out = npy_int64_to_bfloat16((int64_t)v);
        return 0;
    }
    if (PyUnicode_Check(obj) || PyBytes_Check(obj)) {
        PyObject *fobj = PyFloat_FromString(obj);
        if (fobj == NULL) {
            return -1;
        }
        double d = PyFloat_AS_DOUBLE(fobj);
        Py_DECREF(fobj);
        *out = npy_double_to_bfloat16_checked(d);
        return 0;
    }
    if (PyComplex_Check(obj)) {
        PyErr_SetString(PyExc_TypeError,
                        "float() argument must be a string or a real number, not 'complex'");
        return -1;
    }
    if (PyArray_IsScalar(obj, Generic)) {
        if (PyArray_IsScalar(obj, Half)) {
            float f = npy_half_to_float(PyArrayScalar_VAL(obj, Half));
            *out = npy_float_to_bfloat16(f);
            return 0;
        }
        if (PyArray_IsScalar(obj, Float)) {
            *out = npy_float_to_bfloat16_checked(PyArrayScalar_VAL(obj, Float));
            return 0;
        }
        if (PyArray_IsScalar(obj, Double)) {
            *out = npy_double_to_bfloat16_checked(PyArrayScalar_VAL(obj, Double));
            return 0;
        }
        if (PyArray_IsScalar(obj, LongDouble)) {
            *out = npy_longdouble_to_bfloat16_checked(PyArrayScalar_VAL(obj, LongDouble));
            return 0;
        }
        if (PyArray_IsScalar(obj, UnsignedInteger)) {
            PyArray_Descr *descr = PyArray_DescrFromType(NPY_ULONGLONG);
            if (descr == NULL) {
                return -1;
            }
            npy_ulonglong val = 0;
            PyArray_CastScalarToCtype(obj, &val, descr);
            Py_DECREF(descr);
            if (PyErr_Occurred()) {
                return -1;
            }
            *out = npy_uint64_to_bfloat16((uint64_t)val);
            return 0;
        }
        if (PyArray_IsScalar(obj, Integer)) {
            PyArray_Descr *descr = PyArray_DescrFromType(NPY_LONGLONG);
            if (descr == NULL) {
                return -1;
            }
            npy_longlong val = 0;
            PyArray_CastScalarToCtype(obj, &val, descr);
            Py_DECREF(descr);
            if (PyErr_Occurred()) {
                return -1;
            }
            *out = npy_int64_to_bfloat16((int64_t)val);
            return 0;
        }
        if (PyArray_IsScalar(obj, Bool)) {
            *out = PyArrayScalar_VAL(obj, Bool) ? NPY_BFLOAT16_ONE : NPY_BFLOAT16_PZERO;
            return 0;
        }
        if (PyArray_IsScalar(obj, ComplexFloating)) {
            PyObject *real_part = PyObject_GetAttrString(obj, "real");
            if (real_part == NULL) {
                return -1;
            }
            if (PyErr_WarnEx(
                    _npy_module_state->static_pydata.ComplexWarning,
                    "Casting complex values to real discards the imaginary part",
                    1) < 0) {
                Py_DECREF(real_part);
                return -1;
            }
            int res = PyBFloat16_FromPyObject(real_part, out);
            Py_DECREF(real_part);
            return res;
        }
    }
    if (PyArray_Check(obj) && PyArray_NDIM((PyArrayObject *)obj) == 0) {
        PyArrayObject *arr = (PyArrayObject *)obj;
        if (PyArray_TYPE(arr) == NPY_BFLOAT16) {
            npy_bfloat16 val;
            memcpy(&val, PyArray_DATA(arr), sizeof(val));
            if (!PyArray_ISNOTSWAPPED(arr)) {
                val = npy_bfloat16_byteswap(val);
            }
            *out = val;
            return 0;
        }
        PyObject *casted = PyArray_CastToType(
                arr, PyArray_DescrFromType(NPY_BFLOAT16), 0);
        if (casted == NULL) {
            return -1;
        }
        memcpy(out, PyArray_DATA((PyArrayObject *)casted), sizeof(*out));
        Py_DECREF(casted);
        return 0;
    }

    /* Fallback to Python's __float__ / __index__ protocol */
    double d = PyFloat_AsDouble(obj);
    if (d == -1.0 && PyErr_Occurred()) {
        return -1;
    }
    *out = npy_double_to_bfloat16_checked(d);
    return 0;
}

static PyObject *
bfloat16_scalar_new(PyTypeObject *subtype, PyObject *args, PyObject *kwds)
{
    if (kwds != NULL && PyDict_GET_SIZE(kwds) != 0) {
        PyErr_SetString(PyExc_TypeError,
                        "bfloat16() takes no keyword arguments");
        return NULL;
    }
    PyObject *obj = NULL;
    if (!PyArg_ParseTuple(args, "|O:bfloat16", &obj)) {
        return NULL;
    }
    if (obj == NULL) {
        return bfloat16_alloc_scalar(subtype, NPY_BFLOAT16_PZERO);
    }
    if (Py_IS_TYPE(obj, &PyBFloat16ArrType_Type) && subtype == &PyBFloat16ArrType_Type) {
        return Py_NewRef(obj);
    }
    if (obj == Py_None) {
        return bfloat16_alloc_scalar(subtype, NPY_BFLOAT16_NAN);
    }
    /* Non-0d arrays, non-string sequences, buffers, and __array__ objects -> ndarray (matches np.float16). */
    if ((PyArray_Check(obj) && PyArray_NDIM((PyArrayObject *)obj) > 0) ||
        (!PyUnicode_Check(obj) && !PyBytes_Check(obj) && !PyArray_IsScalar(obj, Generic) &&
         !PyArray_Check(obj) &&
         (PySequence_Check(obj) || PyObject_CheckBuffer(obj) ||
          PyObject_HasAttrString(obj, "__array__")))) {
        PyArray_Descr *descr = PyArray_DescrFromType(NPY_BFLOAT16);
        if (descr == NULL) {
            return NULL;
        }
        PyObject *arr = PyArray_FromAny(obj, descr, 0, 0, NPY_ARRAY_FORCECAST, NULL);
        if (arr == NULL) {
            return NULL;
        }
        if (PyArray_NDIM((PyArrayObject *)arr) == 0) {
            npy_bfloat16 val;
            memcpy(&val, PyArray_DATA((PyArrayObject *)arr), sizeof(val));
            if (!PyArray_ISNOTSWAPPED((PyArrayObject *)arr)) {
                val = npy_bfloat16_byteswap(val);
            }
            Py_DECREF(arr);
            return bfloat16_alloc_scalar(subtype, val);
        }
        return arr;
    }

    npy_bfloat16 val;
    npy_clear_floatstatus_barrier((char *)&val);
    if (PyBFloat16_FromPyObject(obj, &val) < 0) {
        return NULL;
    }
    if (bfloat16_check_cast_overflow((char *)&val) < 0) {
        return NULL;
    }
    return bfloat16_alloc_scalar(subtype, val);
}

NPY_NO_EXPORT PyObject *
bfloat16_format_str(npy_bfloat16 val)
{
    if (npy_bfloat16_isnan(val)) {
        return PyUnicode_FromString("nan");
    }
    if (npy_bfloat16_isinf(val)) {
        return PyUnicode_FromString(npy_bfloat16_signbit(val) ? "-inf" : "inf");
    }
    /* Match float16/float32 shortest Dragon4 formatting */
    float f = npy_bfloat16_to_float(val);
    float af = fabsf(f);
    if (af != 0.0f && (af < 1e-4f || af >= 1e5f)) {
        return Dragon4_Scientific_BFloat16(
                &val, DigitMode_Unique, -1, -1, 0, TrimMode_DptZeros, 0, 2);
    }
    return Dragon4_Positional_BFloat16(
            &val, DigitMode_Unique, CutoffMode_TotalLength,
            -1, -1, 0, TrimMode_LeaveOneZero, 0, -1);
}

static PyObject *
bfloat16_scalar_str(PyObject *self)
{
    npy_bfloat16 val = ((PyBFloat16ScalarObject *)self)->obval;
    return bfloat16_format_str(val);
}

static PyObject *
bfloat16_scalar_repr(PyObject *self)
{
    PyObject *s = bfloat16_scalar_str(self);
    if (s == NULL) {
        return NULL;
    }
    int legacy_print_mode = get_legacy_print_mode();
    if (legacy_print_mode == -1) {
        Py_DECREF(s);
        return NULL;
    }
    if (legacy_print_mode <= 125) {
        return s;
    }
    PyObject *res = PyUnicode_FromFormat("np.bfloat16(%U)", s);
    Py_DECREF(s);
    return res;
}

static Py_hash_t
bfloat16_scalar_hash(PyObject *self)
{
    npy_bfloat16 val = ((PyBFloat16ScalarObject *)self)->obval;
    return Npy_HashDouble(self, npy_bfloat16_to_double(val));
}

static PyObject *
bfloat16_scalar_richcompare(PyObject *a, PyObject *b, int op)
{
    if (Py_IS_TYPE(a, &PyBFloat16ArrType_Type) &&
        Py_IS_TYPE(b, &PyBFloat16ArrType_Type)) {
        npy_bfloat16 va = ((PyBFloat16ScalarObject *)a)->obval;
        npy_bfloat16 vb = ((PyBFloat16ScalarObject *)b)->obval;
        int res;
        switch (op) {
            case Py_EQ: res = npy_bfloat16_eq(va, vb); break;
            case Py_NE: res = npy_bfloat16_ne(va, vb); break;
            case Py_LT: res = npy_bfloat16_lt(va, vb); break;
            case Py_LE: res = npy_bfloat16_le(va, vb); break;
            case Py_GT: res = npy_bfloat16_gt(va, vb); break;
            case Py_GE: res = npy_bfloat16_ge(va, vb); break;
            default: Py_RETURN_NOTIMPLEMENTED;
        }
        PyArrayScalar_RETURN_BOOL_FROM_LONG(res);
    }
    /* Delegate mixed comparisons to generic scalar (which uses ufuncs) */
    return PyGenericArrType_Type.tp_richcompare(a, b, op);
}

/* Number protocol for np.bfloat16 scalar */

static PyObject *
bfloat16_nb_float(PyObject *self)
{
    npy_bfloat16 val = ((PyBFloat16ScalarObject *)self)->obval;
    return PyFloat_FromDouble(npy_bfloat16_to_double(val));
}

static PyObject *
bfloat16_nb_int(PyObject *self)
{
    npy_bfloat16 val = ((PyBFloat16ScalarObject *)self)->obval;
    return PyLong_FromDouble(npy_bfloat16_to_double(val));
}

static int
bfloat16_nb_bool(PyObject *self)
{
    npy_bfloat16 val = ((PyBFloat16ScalarObject *)self)->obval;
    return !npy_bfloat16_iszero(val);
}

static PyObject *
bfloat16_nb_negative(PyObject *self)
{
    npy_bfloat16 val = ((PyBFloat16ScalarObject *)self)->obval;
    return PyBFloat16_FromBFloat16(npy_bfloat16_neg(val));
}

static PyObject *
bfloat16_nb_positive(PyObject *self)
{
    npy_bfloat16 val = ((PyBFloat16ScalarObject *)self)->obval;
    return PyBFloat16_FromBFloat16(val);
}

static PyObject *
bfloat16_nb_absolute(PyObject *self)
{
    npy_bfloat16 val = ((PyBFloat16ScalarObject *)self)->obval;
    return PyBFloat16_FromBFloat16(npy_bfloat16_abs(val));
}

/* Binary arithmetic slots are left NULL to inherit from PyFloatingArrType_Type. */
static PyNumberMethods bfloat16_as_number = {
    .nb_negative = bfloat16_nb_negative,
    .nb_positive = bfloat16_nb_positive,
    .nb_absolute = bfloat16_nb_absolute,
    .nb_bool = bfloat16_nb_bool,
    .nb_int = bfloat16_nb_int,
    .nb_float = bfloat16_nb_float,
};

/* Scalar methods matching np.floating / float */

static PyObject *
bfloat16_is_integer(PyObject *self, PyObject *NPY_UNUSED(args))
{
    double d = npy_bfloat16_to_double(((PyBFloat16ScalarObject *)self)->obval);
    if (!isfinite(d)) {
        Py_RETURN_FALSE;
    }
    return PyBool_FromLong(floor(d) == d);
}

static PyObject *
bfloat16_as_integer_ratio(PyObject *self, PyObject *NPY_UNUSED(args))
{
    PyObject *f = PyFloat_FromDouble(
            npy_bfloat16_to_double(((PyBFloat16ScalarObject *)self)->obval));
    if (f == NULL) {
        return NULL;
    }
    PyObject *res = PyObject_CallMethod(f, "as_integer_ratio", NULL);
    Py_DECREF(f);
    return res;
}

static PyObject *
bfloat16_hex(PyObject *self, PyObject *NPY_UNUSED(args))
{
    PyObject *f = PyFloat_FromDouble(
            npy_bfloat16_to_double(((PyBFloat16ScalarObject *)self)->obval));
    if (f == NULL) {
        return NULL;
    }
    PyObject *res = PyObject_CallMethod(f, "hex", NULL);
    Py_DECREF(f);
    return res;
}

static PyObject *
bfloat16_fromhex(PyObject *cls, PyObject *arg)
{
    PyObject *f = PyObject_CallMethod((PyObject *)&PyFloat_Type, "fromhex", "O", arg);
    if (f == NULL) {
        return NULL;
    }
    double d = PyFloat_AS_DOUBLE(f);
    Py_DECREF(f);
    npy_bfloat16 val;
    npy_clear_floatstatus_barrier((char *)&val);
    val = npy_double_to_bfloat16_checked(d);
    if (bfloat16_check_cast_overflow((char *)&val) < 0) {
        return NULL;
    }
    return bfloat16_alloc_scalar((PyTypeObject *)cls, val);
}

static PyObject *
bfloat16_trunc(PyObject *self, PyObject *NPY_UNUSED(args))
{
    double d = npy_bfloat16_to_double(((PyBFloat16ScalarObject *)self)->obval);
    return PyLong_FromDouble(trunc(d));
}

static PyObject *
bfloat16_floor(PyObject *self, PyObject *NPY_UNUSED(args))
{
    double d = npy_bfloat16_to_double(((PyBFloat16ScalarObject *)self)->obval);
    return PyLong_FromDouble(floor(d));
}

static PyObject *
bfloat16_ceil(PyObject *self, PyObject *NPY_UNUSED(args))
{
    double d = npy_bfloat16_to_double(((PyBFloat16ScalarObject *)self)->obval);
    return PyLong_FromDouble(ceil(d));
}

static PyObject *
bfloat16_round(PyObject *self, PyObject *args)
{
    PyObject *ndigits = Py_None;
    if (!PyArg_ParseTuple(args, "|O:__round__", &ndigits)) {
        return NULL;
    }
    double d = npy_bfloat16_to_double(((PyBFloat16ScalarObject *)self)->obval);
    PyObject *f = PyFloat_FromDouble(d);
    if (f == NULL) {
        return NULL;
    }
    if (ndigits == Py_None) {
        PyObject *res = PyObject_CallMethod(f, "__round__", NULL);
        Py_DECREF(f);
        return res;
    }
    PyObject *res = PyObject_CallMethod(f, "__round__", "O", ndigits);
    Py_DECREF(f);
    if (res == NULL) {
        return NULL;
    }
    npy_bfloat16 bf;
    npy_clear_floatstatus_barrier((char *)&bf);
    if (PyBFloat16_FromPyObject(res, &bf) < 0) {
        Py_DECREF(res);
        return NULL;
    }
    Py_DECREF(res);
    if (bfloat16_check_cast_overflow((char *)&bf) < 0) {
        return NULL;
    }
    return PyBFloat16_FromBFloat16(bf);
}

static PyObject *
bfloat16_format(PyObject *self, PyObject *args)
{
    PyObject *format_spec;
    if (!PyArg_ParseTuple(args, "O:__format__", &format_spec)) {
        return NULL;
    }
    if (PyUnicode_Check(format_spec) && PyUnicode_GET_LENGTH(format_spec) == 0) {
        return bfloat16_scalar_str(self);
    }
    PyObject *f = PyFloat_FromDouble(
            npy_bfloat16_to_double(((PyBFloat16ScalarObject *)self)->obval));
    if (f == NULL) {
        return NULL;
    }
    PyObject *res = PyObject_Format(f, format_spec);
    Py_DECREF(f);
    return res;
}

static PyObject *
bfloat16_scalar_reduce(PyObject *self, PyObject *NPY_UNUSED(args))
{
    npy_bfloat16 val = ((PyBFloat16ScalarObject *)self)->obval;
    uint8_t le_bytes[2] = {
        (uint8_t)(val & 0xffu),
        (uint8_t)((val >> 8) & 0xffu)
    };
    PyObject *ma = PyImport_ImportModule("numpy._core.multiarray");
    if (ma == NULL) {
        return NULL;
    }
    PyObject *scalar_fn = PyObject_GetAttrString(ma, "scalar");
    Py_DECREF(ma);
    if (scalar_fn == NULL) {
        return NULL;
    }
    PyObject *raw = PyBytes_FromStringAndSize((const char *)le_bytes, sizeof(le_bytes));
    if (raw == NULL) {
        Py_DECREF(scalar_fn);
        return NULL;
    }
    PyArray_Descr *le_descr = bfloat16_newbyteorder(PyArray_BFloat16DType.singleton, '<');
    if (le_descr == NULL) {
        Py_DECREF(scalar_fn);
        Py_DECREF(raw);
        return NULL;
    }
    PyObject *res = Py_BuildValue("(O(OO))", scalar_fn, le_descr, raw);
    Py_DECREF(le_descr);
    Py_DECREF(scalar_fn);
    Py_DECREF(raw);
    return res;
}

static PyObject *
bfloat16_class_getitem(PyObject *cls, PyObject *NPY_UNUSED(args))
{
    PyErr_Format(PyExc_TypeError,
                 "There are no type variables left in %s",
                 ((PyTypeObject *)cls)->tp_name);
    return NULL;
}

static PyMethodDef bfloat16_scalar_methods[] = {
    {"__class_getitem__", bfloat16_class_getitem, METH_CLASS | METH_O, NULL},
    {"is_integer", bfloat16_is_integer, METH_NOARGS,
     "is_integer($self, /)\n--\n\n"
     "Return True if the bfloat16 value is an integer."},
    {"as_integer_ratio", bfloat16_as_integer_ratio, METH_NOARGS,
     "as_integer_ratio($self, /)\n--\n\n"
     "Return integer ratio whose value is exactly equal to the bfloat16."},
    {"hex", bfloat16_hex, METH_NOARGS,
     "hex($self, /)\n--\n\n"
     "Return a hexadecimal representation of a bfloat16 number."},
    {"fromhex", bfloat16_fromhex, METH_O | METH_CLASS,
     "fromhex($type, string, /)\n--\n\n"
     "Create a bfloat16 number from a hexadecimal string."},
    {"__trunc__", bfloat16_trunc, METH_NOARGS, NULL},
    {"__floor__", bfloat16_floor, METH_NOARGS, NULL},
    {"__ceil__", bfloat16_ceil, METH_NOARGS, NULL},
    {"__round__", bfloat16_round, METH_VARARGS, NULL},
    {"__format__", bfloat16_format, METH_VARARGS, NULL},
    {"__reduce__", bfloat16_scalar_reduce, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static int
bfloat16_scalar_getbuffer(PyObject *self, Py_buffer *view, int flags)
{
    if ((flags & PyBUF_WRITEABLE) == PyBUF_WRITEABLE) {
        PyErr_SetString(PyExc_BufferError, "scalar buffer is readonly");
        return -1;
    }
    if ((flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
        PyErr_SetString(PyExc_ValueError,
                        "cannot include dtype 'numpy.dtypes.BFloat16DType' in a buffer");
        return -1;
    }
    view->buf = &((PyBFloat16ScalarObject *)self)->obval;
    view->obj = Py_NewRef(self);
    view->len = sizeof(npy_bfloat16);
    view->itemsize = sizeof(npy_bfloat16);
    view->readonly = 1;
    view->ndim = 0;
    view->format = NULL;
    view->shape = NULL;
    view->strides = NULL;
    view->suboffsets = NULL;
    view->internal = NULL;
    return 0;
}

static PyBufferProcs bfloat16_as_buffer = {
    .bf_getbuffer = bfloat16_scalar_getbuffer,
};

NPY_NO_EXPORT PyTypeObject PyBFloat16ArrType_Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "numpy.bfloat16",
    .tp_basicsize = sizeof(PyBFloat16ScalarObject),
    .tp_repr = bfloat16_scalar_repr,
    .tp_as_number = &bfloat16_as_number,
    .tp_as_buffer = &bfloat16_as_buffer,
    .tp_hash = bfloat16_scalar_hash,
    .tp_str = bfloat16_scalar_str,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "bfloat16(x=0, /)\n--\n\n"
              "Brain floating-point 16-bit scalar type (bfloat16).\n"
              "\n"
              "1 sign bit, 8 exponent bits, 7 mantissa bits.",
    .tp_richcompare = bfloat16_scalar_richcompare,
    .tp_methods = bfloat16_scalar_methods,
    .tp_new = bfloat16_scalar_new,
};

static PyArray_Descr *
new_bfloat16_descr(char byteorder)
{
    PyArray_Descr *descr = (PyArray_Descr *)
            PyArrayDescr_Type.tp_new((PyTypeObject *)&PyArray_BFloat16DType, NULL, NULL);
    if (descr == NULL) {
        return NULL;
    }
    /* PyArrayDescr_Type.tp_new already set and INCREF'd descr->typeobj */
    descr->kind = 'f';
    descr->type = '\0';
    descr->byteorder = byteorder;
    descr->flags = 0;
    descr->type_num = NPY_BFLOAT16;
    descr->elsize = sizeof(npy_bfloat16);
    descr->alignment = _Alignof(npy_bfloat16);
    return descr;
}

NPY_NO_EXPORT PyArray_Descr *
bfloat16_newbyteorder(PyArray_Descr *self, char newendian)
{
    char target = self->byteorder;
    if (newendian == NPY_SWAP) {
        target = PyArray_ISNBO(target) ? NPY_OPPBYTE : NPY_NATBYTE;
    }
    else if (newendian != NPY_IGNORE) {
        target = newendian;
    }
    if (self->metadata != NULL) {
        PyArray_Descr *copy = PyArray_DescrNew(self);
        if (copy == NULL) {
            return NULL;
        }
        copy->byteorder = PyArray_ISNBO(target) ? NPY_NATIVE : NPY_OPPBYTE;
        return copy;
    }
    if (PyArray_ISNBO(target)) {
        Py_INCREF(PyArray_BFloat16DType.singleton);
        return PyArray_BFloat16DType.singleton;
    }
    Py_INCREF(bfloat16_swapped_singleton);
    return bfloat16_swapped_singleton;
}

static PyObject *
bfloat16_dtype_new(PyTypeObject *NPY_UNUSED(cls), PyObject *args, PyObject *kwds)
{
    if (PyTuple_GET_SIZE(args) != 0 || (kwds != NULL && PyDict_GET_SIZE(kwds) != 0)) {
        PyErr_SetString(PyExc_TypeError,
                        "BFloat16DType() takes no arguments");
        return NULL;
    }
    Py_INCREF(PyArray_BFloat16DType.singleton);
    return (PyObject *)PyArray_BFloat16DType.singleton;
}

static PyObject *
bfloat16_dtype_str(PyObject *self)
{
    PyArray_Descr *descr = (PyArray_Descr *)self;
    if (PyDataType_ISNOTSWAPPED(descr)) {
        return PyUnicode_FromString("bfloat16");
    }
    return PyUnicode_FromFormat("%cbfloat16", descr->byteorder);
}

static PyObject *
bfloat16_dtype_repr(PyObject *self)
{
    PyArray_Descr *descr = (PyArray_Descr *)self;
    if (PyDataType_ISNOTSWAPPED(descr)) {
        return PyUnicode_FromString("dtype('bfloat16')");
    }
    return PyUnicode_FromFormat("dtype('%cbfloat16')", descr->byteorder);
}

static Py_hash_t
bfloat16_dtype_hash(PyObject *self)
{
    PyArray_Descr *descr = (PyArray_Descr *)self;
    int native = PyDataType_ISNOTSWAPPED(descr) ? 1 : 0;
    PyObject *tup = Py_BuildValue("(si)", "bfloat16", native);
    if (tup == NULL) {
        return -1;
    }
    Py_hash_t h = PyObject_Hash(tup);
    Py_DECREF(tup);
    return h;
}

static PyObject *
bfloat16_dtype_richcompare(PyObject *self, PyObject *other, int op)
{
    if (Py_IS_TYPE(other, (PyTypeObject *)&PyArray_BFloat16DType)) {
        int eq = (PyDataType_ISNOTSWAPPED((PyArray_Descr *)self) ==
                  PyDataType_ISNOTSWAPPED((PyArray_Descr *)other));
        if (op == Py_EQ) {
            return PyBool_FromLong(eq);
        }
        if (op == Py_NE) {
            return PyBool_FromLong(!eq);
        }
    }
    return PyArrayDescr_Type.tp_richcompare(self, other, op);
}

static PyObject *
bfloat16_dtype_reduce(PyObject *self, PyObject *NPY_UNUSED(args))
{
    PyArray_Descr *descr = (PyArray_Descr *)self;
    PyObject *np_mod = PyImport_ImportModule("numpy");
    if (np_mod == NULL) {
        return NULL;
    }
    PyObject *dtype_fn = PyObject_GetAttrString(np_mod, "dtype");
    Py_DECREF(np_mod);
    if (dtype_fn == NULL) {
        return NULL;
    }
    char bo = PyDataType_ISNOTSWAPPED(descr) ? NPY_NATBYTE : NPY_OPPBYTE;
    PyObject *arg_str = PyUnicode_FromFormat("%cbfloat16", bo);
    if (arg_str == NULL) {
        Py_DECREF(dtype_fn);
        return NULL;
    }
    PyObject *res;
    if (descr->metadata != NULL) {
        res = Py_BuildValue("(O(OOOO))", dtype_fn, arg_str,
                            Py_False, Py_True, descr->metadata);
    }
    else {
        res = Py_BuildValue("(O(OOO))", dtype_fn, arg_str, Py_False, Py_True);
    }
    Py_DECREF(dtype_fn);
    Py_DECREF(arg_str);
    return res;
}

static PyMethodDef PyArray_BFloat16DType_methods[] = {
    {"__reduce__", bfloat16_dtype_reduce, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

/* DType slots */

static PyArray_Descr *
bfloat16_default_descr(PyArray_DTypeMeta *cls)
{
    Py_INCREF(cls->singleton);
    return cls->singleton;
}

static PyArray_Descr *
bfloat16_ensure_canonical(PyArray_Descr *self)
{
    if (PyDataType_ISNOTSWAPPED(self)) {
        Py_INCREF(self);
        return self;
    }
    if (self->metadata != NULL) {
        return bfloat16_newbyteorder(self, NPY_NATIVE);
    }
    Py_INCREF(PyArray_BFloat16DType.singleton);
    return PyArray_BFloat16DType.singleton;
}

static PyArray_DTypeMeta *
bfloat16_common_dtype(PyArray_DTypeMeta *cls, PyArray_DTypeMeta *other)
{
    if (cls == other) {
        Py_INCREF(cls);
        return cls;
    }
    /* Python abstract scalars defer to bfloat16 (NEP 50) */
    if (other == &PyArray_PyLongDType || other == &PyArray_PyFloatDType) {
        Py_INCREF(cls);
        return cls;
    }
    if (other == &PyArray_PyComplexDType) {
        Py_INCREF(&PyArray_CFloatDType);
        return &PyArray_CFloatDType;
    }
    if (PyTypeNum_ISINTEGER(other->type_num)) {
        /* int8 and uint8 fit losslessly in bfloat16 */
        if (other->type_num == NPY_BYTE || other->type_num == NPY_UBYTE) {
            Py_INCREF(cls);
            return cls;
        }
        /* Wider integers promote via float32 rules (int16->f32, int32/64->f64) */
        return PyArray_CommonDType(&PyArray_FloatDType, other);
    }
    switch (other->type_num) {
        case NPY_BOOL:
            Py_INCREF(cls);
            return cls;
        case NPY_HALF:
            /* float16 and bfloat16 are incomparable -> promote to float32 */
            Py_INCREF(&PyArray_FloatDType);
            return &PyArray_FloatDType;
        case NPY_FLOAT:
        case NPY_DOUBLE:
        case NPY_LONGDOUBLE:
        case NPY_CFLOAT:
        case NPY_CDOUBLE:
        case NPY_CLONGDOUBLE:
        case NPY_STRING:
        case NPY_UNICODE:
            Py_INCREF(other);
            return other;
        default:
            break;
    }
    Py_INCREF(Py_NotImplemented);
    return (PyArray_DTypeMeta *)Py_NotImplemented;
}

static PyObject *
bfloat16_getitem(PyArray_Descr *descr, char *dataptr)
{
    npy_bfloat16 val;
    memcpy(&val, dataptr, sizeof(val));
    if (!PyDataType_ISNOTSWAPPED(descr)) {
        val = npy_bfloat16_byteswap(val);
    }
    return PyFloat_FromDouble(npy_bfloat16_to_double(val));
}

static int
bfloat16_setitem(PyArray_Descr *descr, PyObject *obj, char *dataptr)
{
    npy_bfloat16 val;
    if (obj == Py_None) {
        val = NPY_BFLOAT16_NAN;
    }
    else {
        npy_clear_floatstatus_barrier((char *)&val);
        if (PyBFloat16_FromPyObject(obj, &val) < 0) {
            return -1;
        }
        if (bfloat16_check_cast_overflow((char *)&val) < 0) {
            return -1;
        }
    }
    if (!PyDataType_ISNOTSWAPPED(descr)) {
        val = npy_bfloat16_byteswap(val);
    }
    memcpy(dataptr, &val, sizeof(val));
    return 0;
}

static int
bfloat16_get_constant(PyArray_Descr *descr, int constant_id, void *data)
{
    npy_bfloat16 val;
    switch (constant_id) {
        case NPY_CONSTANT_zero:
            val = NPY_BFLOAT16_PZERO;
            break;
        case NPY_CONSTANT_one:
            val = NPY_BFLOAT16_ONE;
            break;
        case NPY_CONSTANT_all_bits_set:
            val = (npy_bfloat16)0xffffu;
            break;
        case NPY_CONSTANT_maximum_finite:
            val = NPY_BFLOAT16_MAX;
            break;
        case NPY_CONSTANT_minimum_finite:
            val = NPY_BFLOAT16_MIN;
            break;
        case NPY_CONSTANT_inf:
            val = NPY_BFLOAT16_PINF;
            break;
        case NPY_CONSTANT_ninf:
            val = NPY_BFLOAT16_NINF;
            break;
        case NPY_CONSTANT_nan:
            val = NPY_BFLOAT16_NAN;
            break;
        case NPY_CONSTANT_finfo_radix:
            val = NPY_BFLOAT16_TWO;
            break;
        case NPY_CONSTANT_finfo_eps:
            val = NPY_BFLOAT16_EPS;
            break;
        case NPY_CONSTANT_finfo_smallest_normal:
            val = NPY_BFLOAT16_SMALLEST_NORMAL;
            break;
        case NPY_CONSTANT_finfo_smallest_subnormal:
            val = NPY_BFLOAT16_SMALLEST_SUBNORMAL;
            break;
        case NPY_CONSTANT_finfo_nmant:
            *(npy_intp *)data = 7;
            return 1;
        case NPY_CONSTANT_finfo_min_exp:
            *(npy_intp *)data = -126;
            return 1;
        case NPY_CONSTANT_finfo_max_exp:
            *(npy_intp *)data = 128;
            return 1;
        case NPY_CONSTANT_finfo_decimal_digits:
            *(npy_intp *)data = 2;
            return 1;
        default:
            return 0;
    }
    if (!PyDataType_ISNOTSWAPPED(descr)) {
        val = npy_bfloat16_byteswap(val);
    }
    memcpy(data, &val, sizeof(val));
    return 1;
}

/* ArrFuncs slots for legacy/generic algorithms (argmax, argmin, dot, nonzero, etc.) */

static int
bfloat16_compare_func(const void *pa, const void *pb, void *arr)
{
    npy_bfloat16 a, b;
    memcpy(&a, pa, sizeof(a));
    memcpy(&b, pb, sizeof(b));
    if (arr != NULL && !PyArray_ISNOTSWAPPED((PyArrayObject *)arr)) {
        a = npy_bfloat16_byteswap(a);
        b = npy_bfloat16_byteswap(b);
    }
    return npy_bfloat16_compare(a, b);
}

static npy_bool
bfloat16_nonzero(void *data, void *arr)
{
    npy_bfloat16 val;
    memcpy(&val, data, sizeof(val));
    if (arr != NULL && !PyArray_ISNOTSWAPPED((PyArrayObject *)arr)) {
        val = npy_bfloat16_byteswap(val);
    }
    return !npy_bfloat16_iszero(val);
}

static int
bfloat16_argextrema(void *data, npy_intp n, npy_intp *out_ind, void *arr, int find_max)
{
    if (n == 0) {
        return 0;
    }
    const char *p = (const char *)data;
    int swap = (arr != NULL && !PyArray_ISNOTSWAPPED((PyArrayObject *)arr));
    npy_bfloat16 best;
    memcpy(&best, p, sizeof(best));
    if (swap) {
        best = npy_bfloat16_byteswap(best);
    }
    *out_ind = 0;
    if (npy_bfloat16_isnan(best)) {
        return 0;
    }
    float best_f = npy_bfloat16_to_float(best);
    for (npy_intp i = 1; i < n; i++) {
        npy_bfloat16 cur;
        memcpy(&cur, p + i * sizeof(npy_bfloat16), sizeof(cur));
        if (swap) {
            cur = npy_bfloat16_byteswap(cur);
        }
        if (npy_bfloat16_isnan(cur)) {
            *out_ind = i;
            return 0;
        }
        float cur_f = npy_bfloat16_to_float(cur);
        if (find_max ? (cur_f > best_f) : (cur_f < best_f)) {
            best_f = cur_f;
            *out_ind = i;
        }
    }
    return 0;
}

static int
bfloat16_argmax(void *data, npy_intp n, npy_intp *max_ind, void *arr)
{
    return bfloat16_argextrema(data, n, max_ind, arr, 1);
}

static int
bfloat16_argmin(void *data, npy_intp n, npy_intp *min_ind, void *arr)
{
    return bfloat16_argextrema(data, n, min_ind, arr, 0);
}

static void
bfloat16_dotfunc(void *ip1, npy_intp is1, void *ip2, npy_intp is2,
                 void *op, npy_intp n, void *NPY_UNUSED(arr))
{
    float acc = 0.0f;
    const char *p1 = (const char *)ip1;
    const char *p2 = (const char *)ip2;
    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 a, b;
        memcpy(&a, p1, sizeof(a));
        memcpy(&b, p2, sizeof(b));
        acc += npy_bfloat16_to_float(a) * npy_bfloat16_to_float(b);
        p1 += is1;
        p2 += is2;
    }
    npy_bfloat16 res = npy_float_to_bfloat16_checked(acc);
    memcpy(op, &res, sizeof(res));
}

static int
bfloat16_fill(void *data, npy_intp length, void *arr)
{
    if (length < 2) {
        return 0;
    }
    char *p = (char *)data;
    int swap = (arr != NULL && !PyArray_ISNOTSWAPPED((PyArrayObject *)arr));
    npy_bfloat16 a, b;
    memcpy(&a, p, sizeof(a));
    memcpy(&b, p + sizeof(npy_bfloat16), sizeof(b));
    if (swap) {
        a = npy_bfloat16_byteswap(a);
        b = npy_bfloat16_byteswap(b);
    }
    float fa = npy_bfloat16_to_float(a);
    float delta = npy_bfloat16_to_float(b) - fa;
    for (npy_intp i = 2; i < length; i++) {
        npy_bfloat16 v = npy_float_to_bfloat16(fa + (float)i * delta);
        if (swap) {
            v = npy_bfloat16_byteswap(v);
        }
        memcpy(p + i * sizeof(npy_bfloat16), &v, sizeof(v));
    }
    return 0;
}

static int
bfloat16_fillwithscalar(void *buffer, npy_intp length, void *value, void *NPY_UNUSED(arr))
{
    npy_bfloat16 val;
    memcpy(&val, value, sizeof(val));
    char *p = (char *)buffer;
    for (npy_intp i = 0; i < length; i++) {
        memcpy(p + i * sizeof(npy_bfloat16), &val, sizeof(val));
    }
    return 0;
}

static void
bfloat16_copyswap(void *dst, void *src, int swap, void *NPY_UNUSED(arr))
{
    npy_bfloat16 val;
    if (src != NULL) {
        memcpy(&val, src, sizeof(val));
    }
    else {
        memcpy(&val, dst, sizeof(val));
    }
    if (swap) {
        val = npy_bfloat16_byteswap(val);
    }
    memcpy(dst, &val, sizeof(val));
}

static void
bfloat16_copyswapn(void *dst, npy_intp dstride, void *src, npy_intp sstride,
                   npy_intp n, int swap, void *NPY_UNUSED(arr))
{
    char *d = (char *)dst;
    char *s = (char *)src;
    if (s == NULL) {
        if (!swap) {
            return;
        }
        for (npy_intp i = 0; i < n; i++) {
            npy_bfloat16 val;
            memcpy(&val, d, sizeof(val));
            val = npy_bfloat16_byteswap(val);
            memcpy(d, &val, sizeof(val));
            d += dstride;
        }
        return;
    }
    if (!swap && dstride == (npy_intp)sizeof(npy_bfloat16) &&
            sstride == (npy_intp)sizeof(npy_bfloat16)) {
        if (n > 0) {
            memmove(d, s, (size_t)n * sizeof(npy_bfloat16));
        }
        return;
    }
    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 val;
        memcpy(&val, s, sizeof(val));
        if (swap) {
            val = npy_bfloat16_byteswap(val);
        }
        memcpy(d, &val, sizeof(val));
        s += sstride;
        d += dstride;
    }
}

static int
bfloat16_scan(FILE *fp, void *ip, void *NPY_UNUSED(ignore),
              PyArray_Descr *descr)
{
    double result = 0.0;
    int ret = NumPyOS_ascii_ftolf(fp, &result);
    npy_bfloat16 val = npy_double_to_bfloat16(result);
    if (descr != NULL && !PyDataType_ISNOTSWAPPED(descr)) {
        val = npy_bfloat16_byteswap(val);
    }
    memcpy(ip, &val, sizeof(val));
    return ret;
}

static int
bfloat16_fromstr(char *str, void *ip, char **endptr,
                 PyArray_Descr *descr)
{
    double result = NumPyOS_ascii_strtod(str, endptr);
    npy_bfloat16 val = npy_double_to_bfloat16(result);
    if (descr != NULL && !PyDataType_ISNOTSWAPPED(descr)) {
        val = npy_bfloat16_byteswap(val);
    }
    memcpy(ip, &val, sizeof(val));
    return 0;
}

/* Sort and argsort methods (new-style DType sort API) */

static int
bfloat16_sort_compare(const void *pa, const void *pb, void *NPY_UNUSED(context))
{
    npy_bfloat16 a, b;
    memcpy(&a, pa, sizeof(a));
    memcpy(&b, pb, sizeof(b));
    return npy_bfloat16_compare(a, b);
}

static int
bfloat16_sort_compare_descending(const void *pa, const void *pb, void *NPY_UNUSED(context))
{
    npy_bfloat16 a, b;
    memcpy(&a, pa, sizeof(a));
    memcpy(&b, pb, sizeof(b));
    int a_nan = npy_bfloat16_isnan(a);
    int b_nan = npy_bfloat16_isnan(b);
    if (a_nan) {
        return b_nan ? 0 : 1;
    }
    if (b_nan) {
        return -1;
    }
    return -npy_bfloat16_compare(a, b);
}

static PyArray_CompareFunc *bfloat16_sort_compares[2] = {
    &bfloat16_sort_compare, &bfloat16_sort_compare_descending
};

static NPY_CASTING
bfloat16_sort_resolve_descriptors(
        struct PyArrayMethodObject_tag *NPY_UNUSED(method),
        PyArray_DTypeMeta *const *NPY_UNUSED(dtypes),
        PyArray_Descr *const *given_descrs,
        PyArray_Descr **loop_descrs,
        npy_intp *NPY_UNUSED(view_offset))
{
    loop_descrs[0] = NPY_DT_CALL_ensure_canonical(given_descrs[0]);
    if (loop_descrs[0] == NULL) {
        return (NPY_CASTING)-1;
    }
    loop_descrs[1] = (PyArray_Descr *)Py_NewRef(loop_descrs[0]);
    return NPY_NO_CASTING;
}

static int
bfloat16_get_sort_or_argsort_loop(
        PyArrayMethod_Context *context,
        PyArrayMethod_StridedLoop *loop,
        PyArrayMethod_StridedLoop **out_loop,
        NPY_ARRAYMETHOD_FLAGS *flags)
{
    PyArrayMethod_SortParameters *parameters =
            (PyArrayMethod_SortParameters *)context->parameters;
    *flags |= NPY_METH_NO_FLOATINGPOINT_ERRORS;

    NPY_SORTKIND kind = parameters->flags & ~NPY_SORT_DESCENDING;
    if (kind == NPY_SORT_STABLE ||
        kind == NPY_SORT_DEFAULT ||
        kind == _NPY_SORT_HEAPSORT) {
        *out_loop = loop;
        return 0;
    }
    PyErr_SetString(PyExc_RuntimeError, "unsupported sort kind");
    return -1;
}

static int
bfloat16_get_sort_loop(
        PyArrayMethod_Context *context,
        int NPY_UNUSED(aligned), int NPY_UNUSED(move_references),
        const npy_intp *NPY_UNUSED(strides),
        PyArrayMethod_StridedLoop **out_loop,
        NpyAuxData **NPY_UNUSED(out_transferdata),
        NPY_ARRAYMETHOD_FLAGS *flags)
{
    return bfloat16_get_sort_or_argsort_loop(
            context, (PyArrayMethod_StridedLoop *)npy_default_sort_loop, out_loop, flags);
}

static int
bfloat16_get_argsort_loop(
        PyArrayMethod_Context *context,
        int NPY_UNUSED(aligned), int NPY_UNUSED(move_references),
        const npy_intp *NPY_UNUSED(strides),
        PyArrayMethod_StridedLoop **out_loop,
        NpyAuxData **NPY_UNUSED(out_transferdata),
        NPY_ARRAYMETHOD_FLAGS *flags)
{
    return bfloat16_get_sort_or_argsort_loop(
            context, (PyArrayMethod_StridedLoop *)npy_default_argsort_loop, out_loop, flags);
}

static int
init_bfloat16_sorts(void)
{
    PyArray_DTypeMeta *bf16 = &PyArray_BFloat16DType;

    PyArray_DTypeMeta *sort_dtypes[2] = {bf16, bf16};
    PyType_Slot sort_slots[4] = {
        {NPY_METH_resolve_descriptors, &bfloat16_sort_resolve_descriptors},
        {NPY_METH_get_loop, &bfloat16_get_sort_loop},
        {_NPY_METH_static_data, bfloat16_sort_compares},
        {0, NULL}
    };
    PyArrayMethod_Spec sort_spec = {
        .name = "bfloat16_sort",
        .nin = 1,
        .nout = 1,
        .dtypes = sort_dtypes,
        .slots = sort_slots,
        .flags = NPY_METH_NO_FLOATINGPOINT_ERRORS,
    };

    PyBoundArrayMethodObject *sort_method = PyArrayMethod_FromSpec_int(&sort_spec, 1);
    if (sort_method == NULL) {
        return -1;
    }
    NPY_DT_SLOTS(bf16)->sort_meth = sort_method->method;
    Py_INCREF(sort_method->method);
    Py_DECREF(sort_method);

    PyArray_DTypeMeta *argsort_dtypes[2] = {bf16, &PyArray_IntpDType};
    PyType_Slot argsort_slots[3] = {
        {NPY_METH_get_loop, &bfloat16_get_argsort_loop},
        {_NPY_METH_static_data, bfloat16_sort_compares},
        {0, NULL}
    };
    PyArrayMethod_Spec argsort_spec = {
        .name = "bfloat16_argsort",
        .nin = 1,
        .nout = 1,
        .dtypes = argsort_dtypes,
        .slots = argsort_slots,
        .flags = NPY_METH_NO_FLOATINGPOINT_ERRORS,
    };

    PyBoundArrayMethodObject *argsort_method = PyArrayMethod_FromSpec_int(&argsort_spec, 1);
    if (argsort_method == NULL) {
        return -1;
    }
    NPY_DT_SLOTS(bf16)->argsort_meth = argsort_method->method;
    Py_INCREF(argsort_method->method);
    Py_DECREF(argsort_method);
    return 0;
}

static PyType_Slot PyArray_BFloat16DType_Slots[] = {
    {NPY_DT_default_descr, &bfloat16_default_descr},
    {NPY_DT_common_dtype, &bfloat16_common_dtype},
    {NPY_DT_ensure_canonical, &bfloat16_ensure_canonical},
    {NPY_DT_getitem, &bfloat16_getitem},
    {NPY_DT_setitem, &bfloat16_setitem},
    {NPY_DT_get_constant, &bfloat16_get_constant},
    {NPY_DT_PyArray_ArrFuncs_compare, &bfloat16_compare_func},
    {NPY_DT_PyArray_ArrFuncs_nonzero, &bfloat16_nonzero},
    {NPY_DT_PyArray_ArrFuncs_argmax, &bfloat16_argmax},
    {NPY_DT_PyArray_ArrFuncs_argmin, &bfloat16_argmin},
    {NPY_DT_PyArray_ArrFuncs_dotfunc, &bfloat16_dotfunc},
    {NPY_DT_PyArray_ArrFuncs_fill, &bfloat16_fill},
    {NPY_DT_PyArray_ArrFuncs_fillwithscalar, &bfloat16_fillwithscalar},
    {NPY_DT_PyArray_ArrFuncs_scanfunc, &bfloat16_scan},
    {NPY_DT_PyArray_ArrFuncs_fromstr, &bfloat16_fromstr},
    {0, NULL}
};

NPY_NO_EXPORT PyArray_DTypeMeta *_BFloat16_dtype = NULL;

NPY_NO_EXPORT int
init_bfloat16_dtype(void)
{
    /* Ready the np.bfloat16 scalar type inheriting from np.floating */
    PyBFloat16ArrType_Type.tp_base = &PyFloatingArrType_Type;
    if (PyType_Ready(&PyBFloat16ArrType_Type) < 0) {
        return -1;
    }

    PyArrayMethod_Spec **casts = get_bfloat16_casts();
    if (casts == NULL) {
        return -1;
    }

    PyArrayDTypeMeta_Spec spec = {
        .typeobj = &PyBFloat16ArrType_Type,
        .flags = NPY_DT_NUMERIC,
        .casts = casts,
        .slots = PyArray_BFloat16DType_Slots,
    };

    PyType_Slot type_slots[] = {
        {Py_tp_repr, (void *)bfloat16_dtype_repr},
        {Py_tp_hash, (void *)bfloat16_dtype_hash},
        {Py_tp_str, (void *)bfloat16_dtype_str},
        {Py_tp_doc, (void *)"BFloat16DType()\n--\n\n"
                            "DType class for 16-bit brain floating-point (bfloat16) values."},
        {Py_tp_richcompare, (void *)bfloat16_dtype_richcompare},
        {Py_tp_methods, (void *)PyArray_BFloat16DType_methods},
        {Py_tp_new, (void *)bfloat16_dtype_new},
        {Py_tp_base, (void *)&PyArray_FloatAbstractDType},
        {0, NULL},
    };
    PyType_Spec type_spec = {
        .name = "numpy.dtypes.BFloat16DType",
        .basicsize = sizeof(PyArray_Descr),
        .itemsize = 0,
        .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
        .slots = type_slots,
    };
    _BFloat16_dtype = (PyArray_DTypeMeta *)PyType_FromMetaclass(
            &PyArrayDTypeMeta_Type, NULL, &type_spec, NULL);
    if (_BFloat16_dtype == NULL) {
        return -1;
    }

    if (dtypemeta_initialize_struct_from_spec(
                &PyArray_BFloat16DType, &spec, 1) < 0) {
        return -1;
    }
    /* PyArrayDTypeMeta_Spec has no slot IDs for copyswap/copyswapn. */
    NPY_DT_SLOTS(&PyArray_BFloat16DType)->f.copyswap = bfloat16_copyswap;
    NPY_DT_SLOTS(&PyArray_BFloat16DType)->f.copyswapn = bfloat16_copyswapn;

    PyArray_Descr *singleton = new_bfloat16_descr(NPY_NATIVE);
    if (singleton == NULL) {
        return -1;
    }
    PyArray_BFloat16DType.singleton = singleton;
    PyArray_BFloat16DType.type_num = NPY_BFLOAT16;

    bfloat16_swapped_singleton = new_bfloat16_descr(NPY_OPPBYTE);
    if (bfloat16_swapped_singleton == NULL) {
        return -1;
    }

    if (init_bfloat16_sorts() < 0) {
        return -1;
    }

    return 0;
}
