#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>

#include "numpy/arrayobject.h"

#include "npy_config.h"
#include "npy_pycompat.h"
#include "npy_import.h"
#include "common.h"
#include "module_state.h"
#include "number.h"
#include "temp_elide.h"

#include "binop_override.h"
#include "ufunc_override.h"
#include "abstractdtypes.h"
#include "convert_datatype.h"

/*************************************************************************
 ****************   Implement Number Protocol ****************************
 *************************************************************************/

/*
 * Forward declarations. Might want to move functions around instead
 */
static PyObject *
array_inplace_add(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_subtract(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_multiply(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_true_divide(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_floor_divide(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_bitwise_and(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_bitwise_or(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_bitwise_xor(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_left_shift(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_right_shift(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_remainder(PyObject *m1, PyObject *m2);
static PyObject *
array_inplace_power(PyObject *a1, PyObject *o2, PyObject *NPY_UNUSED(modulo));
static PyObject *
array_inplace_matrix_multiply(PyObject *self_obj, PyObject *other);

/*
 * Dictionary can contain any of the numeric operations, by name.
 * Those not present will not be changed
 */

/* FIXME - macro contains returns  */
#define SET(op) \
    res = PyDict_GetItemStringRef(dict, #op, &temp); \
    if (res == -1) { \
        return -1; \
    } \
    else if (res == 1) { \
        if (!(PyCallable_Check(temp))) { \
            Py_DECREF(temp); \
            return -1; \
        } \
        Py_XSETREF(n_ops->op, temp); \
    }

NPY_NO_EXPORT int
_PyArray_SetNumericOps(PyObject *dict)
{
    multiarray_umath_state *state = _npy_module_state;
    PyObject *temp = NULL;
    int res;

    NumericOps *n_ops = &state->n_ops;
    SET(add);
    SET(subtract);
    SET(multiply);
    SET(divide);
    SET(remainder);
    SET(divmod);
    SET(power);
    SET(square);
    SET(reciprocal);
    SET(_ones_like);
    SET(sqrt);
    SET(cbrt);
    SET(negative);
    SET(positive);
    SET(absolute);
    SET(invert);
    SET(left_shift);
    SET(right_shift);
    SET(bitwise_and);
    SET(bitwise_or);
    SET(bitwise_xor);
    SET(less);
    SET(less_equal);
    SET(equal);
    SET(not_equal);
    SET(greater);
    SET(greater_equal);
    SET(floor_divide);
    SET(true_divide);
    SET(logical_or);
    SET(logical_and);
    SET(floor);
    SET(ceil);
    SET(maximum);
    SET(minimum);
    SET(rint);
    SET(conjugate);
    SET(matmul);
    SET(vecdot);
    SET(clip);
    SET(real);
    SET(imag);

    // initialize static globals needed for matmul
    npy_static_pydata_struct *static_pydata = &state->static_pydata;
    static_pydata->axes_1d_obj_kwargs = Py_BuildValue(
            "{s, [(i), (i, i), (i)]}", "axes", -1, -2, -1, -1);
    if (static_pydata->axes_1d_obj_kwargs == NULL) {
        return -1;
    }

    static_pydata->axes_2d_obj_kwargs = Py_BuildValue(
            "{s, [(i, i), (i, i), (i, i)]}", "axes", -2, -1, -2, -1, -2, -1);
    if (static_pydata->axes_2d_obj_kwargs == NULL) {
        return -1;
    }

    return 0;
}


/* Call `op.<method_name>(m1, axis, [dtype=rtype], [out=out])` via vectorcall */
static PyObject *
_call_reduce_like(PyObject *method_name, PyArrayObject *m1, PyObject *op,
                  int axis, int rtype, PyArrayObject *out)
{
    multiarray_umath_state *state = _npy_module_state;
    PyObject *args[5];
    PyObject *kwnames = NULL;
    PyObject *descr = NULL;
    Py_ssize_t nargs = 3;

    PyObject *axis_obj = PyLong_FromLong(axis);
    if (axis_obj == NULL) {
        return NULL;
    }
    args[0] = op;
    args[1] = (PyObject *)m1;
    args[2] = axis_obj;

    if (rtype != NPY_NOTYPE) {
        descr = (PyObject *)PyArray_DescrFromType(rtype);
        if (descr == NULL) {
            Py_DECREF(axis_obj);
            return NULL;
        }
        args[nargs++] = descr;
        if (out != NULL) {
            args[nargs++] = (PyObject *)out;
            kwnames = state->static_pydata.kwnames_dtype_out;
        }
        else {
            kwnames = state->static_pydata.kwnames_dtype;
        }
    }
    else if (out != NULL) {
        args[nargs++] = (PyObject *)out;
        kwnames = state->static_pydata.kwnames_out;
    }

    PyObject *ret = PyObject_VectorcallMethod(
            method_name, args, 3 | PY_VECTORCALL_ARGUMENTS_OFFSET, kwnames);
    Py_DECREF(axis_obj);
    Py_XDECREF(descr);
    return ret;
}

NPY_NO_EXPORT PyObject *
PyArray_GenericReduceFunction(PyArrayObject *m1, PyObject *op, int axis,
                              int rtype, PyArrayObject *out)
{
    return _call_reduce_like(_npy_module_state->interned_str.reduce,
                             m1, op, axis, rtype, out);
}


NPY_NO_EXPORT PyObject *
PyArray_GenericAccumulateFunction(PyArrayObject *m1, PyObject *op, int axis,
                                  int rtype, PyArrayObject *out)
{
    return _call_reduce_like(_npy_module_state->interned_str.accumulate,
                             m1, op, axis, rtype, out);
}


NPY_NO_EXPORT PyObject *
PyArray_GenericBinaryFunction(PyObject *m1, PyObject *m2, PyObject *op)
{
    PyObject *args[2] = {m1, m2};
    return PyObject_Vectorcall(op, args, 2, NULL);
}

NPY_NO_EXPORT PyObject *
PyArray_GenericUnaryFunction(PyArrayObject *m1, PyObject *op)
{
    PyObject *arg = (PyObject *)m1;
    return PyObject_Vectorcall(op, &arg, 1, NULL);
}

static PyObject *
PyArray_GenericInplaceBinaryFunction(PyObject *m1,
                                     PyObject *m2, PyObject *op)
{
    PyObject *args[3] = {m1, m2, m1};
    return PyObject_Vectorcall(op, args, 3, NULL);
}

static PyObject *
PyArray_GenericInplaceUnaryFunction(PyArrayObject *m1, PyObject *op)
{
    PyObject *args[2] = {(PyObject *)m1, (PyObject *)m1};
    return PyObject_Vectorcall(op, args, 2, NULL);
}

static PyObject *
array_add(PyObject *m1, PyObject *m2)
{
    PyObject *res;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_add, array_add);
    if (try_binary_elide(m1, m2, &array_inplace_add, &res, 1)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.add);
}

static PyObject *
array_subtract(PyObject *m1, PyObject *m2)
{
    PyObject *res;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_subtract, array_subtract);
    if (try_binary_elide(m1, m2, &array_inplace_subtract, &res, 0)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.subtract);
}

static PyObject *
array_multiply(PyObject *m1, PyObject *m2)
{
    PyObject *res;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_multiply, array_multiply);
    if (try_binary_elide(m1, m2, &array_inplace_multiply, &res, 1)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.multiply);
}

static PyObject *
array_remainder(PyObject *m1, PyObject *m2)
{
    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_remainder, array_remainder);
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.remainder);
}

static PyObject *
array_divmod(PyObject *m1, PyObject *m2)
{
    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_divmod, array_divmod);
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.divmod);
}

static PyObject *
array_matrix_multiply(PyObject *m1, PyObject *m2)
{
    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_matrix_multiply, array_matrix_multiply);
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.matmul);
}

static PyObject *
array_inplace_matrix_multiply(PyObject *self_obj, PyObject *other)
{
    PyArrayObject *self = (PyArrayObject *)self_obj;
    multiarray_umath_state *state = _npy_module_state;
    INPLACE_GIVE_UP_IF_NEEDED(self_obj, other,
            nb_inplace_matrix_multiply, array_inplace_matrix_multiply);

    PyObject *args = PyTuple_Pack(3, self_obj, other, self_obj);
    if (args == NULL) {
        return NULL;
    }
    PyObject *kwargs;

    /*
     * Unlike `matmul(a, b, out=a)` we ensure that the result is not broadcast
     * if the result without `out` would have less dimensions than `a`.
     * Since the signature of matmul is '(n?,k),(k,m?)->(n?,m?)' this is the
     * case exactly when the second operand has both core dimensions.
     *
     * The error here will be confusing, but for now, we enforce this by
     * passing the correct `axes=`.
     */
    if (PyArray_NDIM(self) == 1) {
        kwargs = state->static_pydata.axes_1d_obj_kwargs;
    }
    else {
        kwargs = state->static_pydata.axes_2d_obj_kwargs;
    }
    PyObject *res = PyObject_Call(state->n_ops.matmul, args, kwargs);
    Py_DECREF(args);

    if (res == NULL) {
        /*
         * AxisError should indicate that the axes argument didn't work out
         * which should mean the second operand not being 2 dimensional.
         */
        if (PyErr_ExceptionMatches(state->static_pydata.AxisError)) {
            PyErr_SetString(PyExc_ValueError,
                "inplace matrix multiplication requires the first operand to "
                "have at least one and the second at least two dimensions.");
        }
    }

    return res;
}

static int
fast_scalar_power(PyObject *o1, PyObject *o2, int inplace, PyObject **result)
{
    multiarray_umath_state *state = _npy_module_state;
    PyObject *fastop = NULL;

    if (PyLong_CheckExact(o2)) {
        int overflow = 0;
        long exp = PyLong_AsLongAndOverflow(o2, &overflow);
        if (overflow != 0) {
            return -1;
        }

        if (exp == -1) {
            fastop = state->n_ops.reciprocal;
        }
        else if (exp == 2) {
            fastop = state->n_ops.square;
        }
        else {
            return 1;
        }
    }
    else if (PyFloat_CheckExact(o2)) {
        double exp = PyFloat_AsDouble(o2);
        if (exp == 0.5) {
            fastop = state->n_ops.sqrt;
        }
        else {
            return 1;
        }
    }
    else {
        return 1;
    }

    PyArrayObject *a1 = (PyArrayObject *)o1;
    if (PyArray_ISOBJECT(a1)) {
        return 1;
    }
    if (fastop != state->n_ops.square && !PyArray_ISFLOAT(a1) &&
            !PyArray_ISCOMPLEX(a1)) {
        // we special-case squaring for any array type
        // gh-29388
        return 1;
    }

    if (inplace || can_elide_temp_unary(a1)) {
        *result = PyArray_GenericInplaceUnaryFunction(a1, fastop);
    }
    else {
        *result = PyArray_GenericUnaryFunction(a1, fastop);
    }

    return 0;
}

static PyObject *
array_power(PyObject *a1, PyObject *o2, PyObject *modulo)
{
    PyObject *value = NULL;

    if (modulo != Py_None) {
        /* modular exponentiation is not implemented (gh-8804) */
        Py_INCREF(Py_NotImplemented);
        return Py_NotImplemented;
    }

    BINOP_GIVE_UP_IF_NEEDED(a1, o2, nb_power, array_power);
    if (fast_scalar_power(a1, o2, 0, &value) != 0) {
        value = PyArray_GenericBinaryFunction(a1, o2, _npy_module_state->n_ops.power);
    }
    return value;
}

static PyObject *
array_positive(PyObject *m1_obj)
{
    PyArrayObject *m1 = (PyArrayObject *)m1_obj;
    multiarray_umath_state *state = _npy_module_state;
    if (can_elide_temp_unary(m1)) {
        return PyArray_GenericInplaceUnaryFunction(m1, state->n_ops.positive);
    }
    return PyArray_GenericUnaryFunction(m1, state->n_ops.positive);
}

static PyObject *
array_negative(PyObject *m1_obj)
{
    PyArrayObject *m1 = (PyArrayObject *)m1_obj;
    multiarray_umath_state *state = _npy_module_state;
    if (can_elide_temp_unary(m1)) {
        return PyArray_GenericInplaceUnaryFunction(m1, state->n_ops.negative);
    }
    return PyArray_GenericUnaryFunction(m1, state->n_ops.negative);
}

static PyObject *
array_absolute(PyObject *m1_obj)
{
    PyArrayObject *m1 = (PyArrayObject *)m1_obj;
    multiarray_umath_state *state = _npy_module_state;
    if (can_elide_temp_unary(m1) && !PyArray_ISCOMPLEX(m1)) {
        return PyArray_GenericInplaceUnaryFunction(m1, state->n_ops.absolute);
    }
    return PyArray_GenericUnaryFunction(m1, state->n_ops.absolute);
}

static PyObject *
array_invert(PyObject *m1_obj)
{
    PyArrayObject *m1 = (PyArrayObject *)m1_obj;
    multiarray_umath_state *state = _npy_module_state;
    if (can_elide_temp_unary(m1)) {
        return PyArray_GenericInplaceUnaryFunction(m1, state->n_ops.invert);
    }
    return PyArray_GenericUnaryFunction(m1, state->n_ops.invert);
}

static PyObject *
array_left_shift(PyObject *m1, PyObject *m2)
{
    PyObject *res;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_lshift, array_left_shift);
    if (try_binary_elide(m1, m2, &array_inplace_left_shift, &res, 0)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.left_shift);
}

static PyObject *
array_right_shift(PyObject *m1, PyObject *m2)
{
    PyObject *res;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_rshift, array_right_shift);
    if (try_binary_elide(m1, m2, &array_inplace_right_shift, &res, 0)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.right_shift);
}

static PyObject *
array_bitwise_and(PyObject *m1, PyObject *m2)
{
    PyObject *res;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_and, array_bitwise_and);
    if (try_binary_elide(m1, m2, &array_inplace_bitwise_and, &res, 1)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.bitwise_and);
}

static PyObject *
array_bitwise_or(PyObject *m1, PyObject *m2)
{
    PyObject *res;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_or, array_bitwise_or);
    if (try_binary_elide(m1, m2, &array_inplace_bitwise_or, &res, 1)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.bitwise_or);
}

static PyObject *
array_bitwise_xor(PyObject *m1, PyObject *m2)
{
    PyObject *res;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_xor, array_bitwise_xor);
    if (try_binary_elide(m1, m2, &array_inplace_bitwise_xor, &res, 1)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.bitwise_xor);
}

static PyObject *
array_inplace_add(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_add, array_inplace_add);
    return PyArray_GenericInplaceBinaryFunction(m1, m2, _npy_module_state->n_ops.add);
}

static PyObject *
array_inplace_subtract(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_subtract, array_inplace_subtract);
    return PyArray_GenericInplaceBinaryFunction(m1, m2, _npy_module_state->n_ops.subtract);
}

static PyObject *
array_inplace_multiply(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_multiply, array_inplace_multiply);
    return PyArray_GenericInplaceBinaryFunction(m1, m2, _npy_module_state->n_ops.multiply);
}

static PyObject *
array_inplace_remainder(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_remainder, array_inplace_remainder);
    return PyArray_GenericInplaceBinaryFunction(m1, m2, _npy_module_state->n_ops.remainder);
}

static PyObject *
array_inplace_power(PyObject *a1, PyObject *o2, PyObject *NPY_UNUSED(modulo))
{
    /* modulo is ignored! */
    PyObject *value = NULL;

    INPLACE_GIVE_UP_IF_NEEDED(
            a1, o2, nb_inplace_power, array_inplace_power);

    if (fast_scalar_power(a1, o2, 1, &value) != 0) {
        value = PyArray_GenericInplaceBinaryFunction(a1, o2, _npy_module_state->n_ops.power);
    }
    return value;
}

static PyObject *
array_inplace_left_shift(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_lshift, array_inplace_left_shift);
    return PyArray_GenericInplaceBinaryFunction(m1, m2, _npy_module_state->n_ops.left_shift);
}

static PyObject *
array_inplace_right_shift(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_rshift, array_inplace_right_shift);
    return PyArray_GenericInplaceBinaryFunction(m1, m2, _npy_module_state->n_ops.right_shift);
}

static PyObject *
array_inplace_bitwise_and(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_and, array_inplace_bitwise_and);
    return PyArray_GenericInplaceBinaryFunction(m1, m2, _npy_module_state->n_ops.bitwise_and);
}

static PyObject *
array_inplace_bitwise_or(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_or, array_inplace_bitwise_or);
    return PyArray_GenericInplaceBinaryFunction(m1, m2, _npy_module_state->n_ops.bitwise_or);
}

static PyObject *
array_inplace_bitwise_xor(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_xor, array_inplace_bitwise_xor);
    return PyArray_GenericInplaceBinaryFunction(m1, m2, _npy_module_state->n_ops.bitwise_xor);
}

static PyObject *
array_floor_divide(PyObject *m1, PyObject *m2)
{
    PyObject *res;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_floor_divide, array_floor_divide);
    if (try_binary_elide(m1, m2, &array_inplace_floor_divide, &res, 0)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.floor_divide);
}

static PyObject *
array_true_divide(PyObject *m1, PyObject *m2)
{
    PyObject *res;
    PyArrayObject *a1 = (PyArrayObject *)m1;

    BINOP_GIVE_UP_IF_NEEDED(m1, m2, nb_true_divide, array_true_divide);
    if (PyArray_CheckExact(m1) &&
            (PyArray_ISFLOAT(a1) || PyArray_ISCOMPLEX(a1)) &&
            try_binary_elide(m1, m2, &array_inplace_true_divide, &res, 0)) {
        return res;
    }
    return PyArray_GenericBinaryFunction(m1, m2, _npy_module_state->n_ops.true_divide);
}

static PyObject *
array_inplace_floor_divide(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_floor_divide, array_inplace_floor_divide);
    return PyArray_GenericInplaceBinaryFunction(m1, m2,
                                                _npy_module_state->n_ops.floor_divide);
}

static PyObject *
array_inplace_true_divide(PyObject *m1, PyObject *m2)
{
    INPLACE_GIVE_UP_IF_NEEDED(
            m1, m2, nb_inplace_true_divide, array_inplace_true_divide);
    return PyArray_GenericInplaceBinaryFunction(m1, m2,
                                                _npy_module_state->n_ops.true_divide);
}


static int
_array_nonzero(PyObject *mp_obj)
{
    PyArrayObject *mp = (PyArrayObject *)mp_obj;
    npy_intp n;

    n = PyArray_SIZE(mp);
    if (n == 1) {
        int res;
        if (Py_EnterRecursiveCall(" while converting array to bool")) {
            return -1;
        }
        res = PyDataType_GetArrFuncs(PyArray_DESCR(mp))->nonzero(PyArray_DATA(mp), mp);
        /* nonzero has no way to indicate an error, but one can occur */
        if (PyErr_Occurred()) {
            res = -1;
        }
        Py_LeaveRecursiveCall();
        return res;
    }
    else if (n == 0) {
        PyErr_SetString(PyExc_ValueError,
                "The truth value of an empty array is ambiguous. "
                "Use `array.size > 0` to check that an array is not empty.");
        return -1;
    }
    else {
        PyErr_SetString(PyExc_ValueError,
                        "The truth value of an array "
                        "with more than one element is ambiguous. "
                        "Use a.any() or a.all()");
        return -1;
    }
}

/*
 * Convert the array to a scalar if allowed, and apply the builtin function
 * to it. The where argument is passed onto Py_EnterRecursiveCall when the
 * array contains python objects.
 */
NPY_NO_EXPORT PyObject *
array_scalar_forward(PyArrayObject *v,
                     PyObject *(*builtin_func)(PyObject *),
                     const char *where)
{
    if (check_is_convertible_to_scalar(v) < 0) {
        return NULL;
    }

    PyObject *scalar;
    scalar = PyArray_GETITEM(v, PyArray_DATA(v));
    if (scalar == NULL) {
        return NULL;
    }

    /* Need to guard against recursion if our array holds references */
    if (PyDataType_REFCHK(PyArray_DESCR(v))) {
        PyObject *res;
        if (Py_EnterRecursiveCall(where) != 0) {
            Py_DECREF(scalar);
            return NULL;
        }
        res = builtin_func(scalar);
        Py_DECREF(scalar);
        Py_LeaveRecursiveCall();
        return res;
    }
    else {
        PyObject *res;
        res = builtin_func(scalar);
        Py_DECREF(scalar);
        return res;
    }
}


NPY_NO_EXPORT PyObject *
array_float(PyObject *v_obj)
{
    return array_scalar_forward((PyArrayObject *)v_obj, &PyNumber_Float,
                                " in ndarray.__float__");
}

NPY_NO_EXPORT PyObject *
array_int(PyObject *v_obj)
{
    return array_scalar_forward((PyArrayObject *)v_obj, &PyNumber_Long,
                                " in ndarray.__int__");
}

static PyObject *
array_index(PyObject *v_obj)
{
    PyArrayObject *v = (PyArrayObject *)v_obj;
    if (!PyArray_ISINTEGER(v) || PyArray_NDIM(v) != 0) {
        PyErr_SetString(PyExc_TypeError,
            "only integer scalar arrays can be converted to a scalar index");
        return NULL;
    }
    return PyArray_GETITEM(v, PyArray_DATA(v));
}


NPY_NO_EXPORT PyNumberMethods array_as_number = {
    .nb_add = array_add,
    .nb_subtract = array_subtract,
    .nb_multiply = array_multiply,
    .nb_remainder = array_remainder,
    .nb_divmod = array_divmod,
    .nb_power = (ternaryfunc)array_power,
    .nb_negative = array_negative,
    .nb_positive = array_positive,
    .nb_absolute = array_absolute,
    .nb_bool = _array_nonzero,
    .nb_invert = array_invert,
    .nb_lshift = array_left_shift,
    .nb_rshift = array_right_shift,
    .nb_and = array_bitwise_and,
    .nb_xor = array_bitwise_xor,
    .nb_or = array_bitwise_or,

    .nb_int = array_int,
    .nb_float = array_float,

    .nb_inplace_add = array_inplace_add,
    .nb_inplace_subtract = array_inplace_subtract,
    .nb_inplace_multiply = array_inplace_multiply,
    .nb_inplace_remainder = array_inplace_remainder,
    .nb_inplace_power = array_inplace_power,
    .nb_inplace_lshift = array_inplace_left_shift,
    .nb_inplace_rshift = array_inplace_right_shift,
    .nb_inplace_and = array_inplace_bitwise_and,
    .nb_inplace_xor = array_inplace_bitwise_xor,
    .nb_inplace_or = array_inplace_bitwise_or,

    .nb_floor_divide = array_floor_divide,
    .nb_true_divide = array_true_divide,
    .nb_inplace_floor_divide = array_inplace_floor_divide,
    .nb_inplace_true_divide = array_inplace_true_divide,

    .nb_index = array_index,

    .nb_matrix_multiply = array_matrix_multiply,
    .nb_inplace_matrix_multiply = array_inplace_matrix_multiply,
};
