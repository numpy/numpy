/* Cast implementations for the native NumPy BFloat16 DType */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE

extern "C" {
#include "numpy/arrayobject.h"
#include "numpy/ndarraytypes.h"
#include "numpy/halffloat.h"
#include "numpy/npy_math.h"
#include "numpy/dtype_api.h"

#include "gil_utils.h"
#include "dtypemeta.h"
#include "module_state.h"
#include "npy_static_data.h"
#include "stringdtype/dtype.h"
#include "bfloat16/bfloat16_math.h"
#include "bfloat16/casts.h"
#include "bfloat16/dtype.h"
}

namespace {

static NPY_CASTING
bfloat16_to_bfloat16_resolve_descriptors(
        struct PyArrayMethodObject_tag *NPY_UNUSED(method),
        PyArray_DTypeMeta *const *NPY_UNUSED(dtypes),
        PyArray_Descr *const *given_descrs,
        PyArray_Descr **loop_descrs,
        npy_intp *view_offset)
{
    loop_descrs[0] = (PyArray_Descr *)Py_NewRef(given_descrs[0]);
    if (given_descrs[1] == NULL) {
        loop_descrs[1] = NPY_DT_CALL_ensure_canonical(given_descrs[0]);
        if (loop_descrs[1] == NULL) {
            Py_DECREF(loop_descrs[0]);
            return (NPY_CASTING)-1;
        }
    }
    else {
        loop_descrs[1] = (PyArray_Descr *)Py_NewRef(given_descrs[1]);
    }

    if (PyDataType_ISNOTSWAPPED(loop_descrs[0]) ==
        PyDataType_ISNOTSWAPPED(loop_descrs[1])) {
        *view_offset = 0;
        return NPY_NO_CASTING;
    }
    return NPY_EQUIV_CASTING;
}

static int
bfloat16_to_bfloat16_strided_loop(
        PyArrayMethod_Context *context,
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];
    npy_intp src_stride = strides[0];
    npy_intp dst_stride = strides[1];

    int need_swap = (PyDataType_ISNOTSWAPPED(context->descriptors[0]) !=
                     PyDataType_ISNOTSWAPPED(context->descriptors[1]));

    if (!need_swap) {
        if (src_stride == sizeof(npy_bfloat16) && dst_stride == sizeof(npy_bfloat16)) {
            if (n > 0) {
                memmove(dst, src, (size_t)n * sizeof(npy_bfloat16));
            }
            return 0;
        }
        for (npy_intp i = 0; i < n; i++) {
            npy_bfloat16 v;
            memcpy(&v, src, sizeof(v));
            memcpy(dst, &v, sizeof(v));
            src += src_stride;
            dst += dst_stride;
        }
    }
    else {
        for (npy_intp i = 0; i < n; i++) {
            npy_bfloat16 v;
            memcpy(&v, src, sizeof(v));
            v = npy_bfloat16_byteswap(v);
            memcpy(dst, &v, sizeof(v));
            src += src_stride;
            dst += dst_stride;
        }
    }
    return 0;
}

/* Bool and Half need explicit tags because npy_bool==npy_ubyte and npy_half==npy_uint16 */
struct BoolTag {};
struct HalfTag {};

template <typename T>
static inline npy_bfloat16
to_bfloat16(T x)
{
    if constexpr (std::is_same_v<T, float>) {
        return npy_float_to_bfloat16_checked(x);
    }
    else if constexpr (std::is_same_v<T, double>) {
        return npy_double_to_bfloat16_checked(x);
    }
    else if constexpr (std::is_same_v<T, npy_longdouble>) {
        return npy_longdouble_to_bfloat16_checked(x);
    }
    else if constexpr (std::is_signed_v<T>) {
        if constexpr (sizeof(T) <= 2) {
            return npy_float_to_bfloat16(static_cast<float>(x));
        }
        else {
            return npy_int64_to_bfloat16(static_cast<int64_t>(x));
        }
    }
    else {
        if constexpr (sizeof(T) <= 2) {
            return npy_float_to_bfloat16(static_cast<float>(x));
        }
        else {
            return npy_uint64_to_bfloat16(static_cast<uint64_t>(x));
        }
    }
}

template <typename T>
static inline constexpr double
int_lo_bound()
{
    return static_cast<double>(std::numeric_limits<T>::min());
}

template <typename T>
static inline constexpr double
int_hi_bound()
{
    return std::is_signed_v<T>
        ? (sizeof(T) == 8 ? 9223372036854775808.0
                          : static_cast<double>(std::numeric_limits<T>::max()) + 1.0)
        : (sizeof(T) == 8 ? 18446744073709551616.0
                          : static_cast<double>(std::numeric_limits<T>::max()) + 1.0);
}

template <typename T>
static inline T
from_bfloat16(npy_bfloat16 bf)
{
    if constexpr (std::is_same_v<T, float>) {
        return npy_bfloat16_to_float(bf);
    }
    else if constexpr (std::is_same_v<T, double>) {
        return npy_bfloat16_to_double(bf);
    }
    else if constexpr (std::is_same_v<T, npy_longdouble>) {
        return static_cast<npy_longdouble>(npy_bfloat16_to_float(bf));
    }
    else {
        /* Guard integer casts against NaN/inf/out-of-range to avoid UB. */
        double d = npy_bfloat16_to_double(bf);
        constexpr double lo = int_lo_bound<T>();
        constexpr double hi = int_hi_bound<T>();
        if (!std::isfinite(d)) {
            npy_set_floatstatus_invalid();
            return std::is_signed_v<T> ? std::numeric_limits<T>::min() : static_cast<T>(0);
        }
        double td = std::trunc(d);
        if (td < lo || td >= hi) {
            npy_set_floatstatus_invalid();
            return std::is_signed_v<T> ? std::numeric_limits<T>::min() : static_cast<T>(0);
        }
        return static_cast<T>(td);
    }
}

template <typename T>
static int
cast_to_bfloat16_loop(
        PyArrayMethod_Context *context,
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];
    const bool same_value =
            (context->flags & NPY_SAME_VALUE_CONTEXT_FLAG) == NPY_SAME_VALUE_CONTEXT_FLAG;

    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 out;
        if constexpr (std::is_same_v<T, BoolTag>) {
            npy_bool b;
            memcpy(&b, src, sizeof(b));
            out = b ? NPY_BFLOAT16_ONE : NPY_BFLOAT16_PZERO;
        }
        else if constexpr (std::is_same_v<T, HalfTag>) {
            npy_half h;
            memcpy(&h, src, sizeof(h));
            float f = npy_half_to_float(h);
            out = npy_float_to_bfloat16(f);
            if (same_value && std::isfinite(f) && npy_bfloat16_to_float(out) != f) {
                npy_gil_error(PyExc_ValueError, "could not cast 'same_value' float16 to bfloat16");
                return -1;
            }
        }
        else if constexpr (std::is_same_v<T, npy_cfloat> ||
                           std::is_same_v<T, npy_cdouble> ||
                           std::is_same_v<T, npy_clongdouble>) {
            T c;
            memcpy(&c, src, sizeof(c));
            auto re = [&]() {
                if constexpr (std::is_same_v<T, npy_cfloat>) return npy_crealf(c);
                else if constexpr (std::is_same_v<T, npy_cdouble>) return npy_creal(c);
                else return npy_creall(c);
            }();
            out = to_bfloat16(re);
            if (same_value && std::isfinite(re) &&
                static_cast<decltype(re)>(npy_bfloat16_to_float(out)) != re) {
                npy_gil_error(PyExc_ValueError, "could not cast 'same_value' complex to bfloat16");
                return -1;
            }
        }
        else if constexpr (std::is_floating_point_v<T>) {
            T v;
            memcpy(&v, src, sizeof(v));
            out = to_bfloat16<T>(v);
            if (same_value && std::isfinite(v) &&
                static_cast<T>(npy_bfloat16_to_float(out)) != v) {
                npy_gil_error(PyExc_ValueError, "could not cast 'same_value' float to bfloat16");
                return -1;
            }
        }
        else {
            T v;
            memcpy(&v, src, sizeof(v));
            out = to_bfloat16<T>(v);
            if (same_value) {
                double d = npy_bfloat16_to_double(out);
                if (d < int_lo_bound<T>() || d >= int_hi_bound<T>() ||
                    static_cast<T>(d) != v) {
                    npy_gil_error(PyExc_ValueError, "could not cast 'same_value' integer to bfloat16");
                    return -1;
                }
            }
        }
        memcpy(dst, &out, sizeof(out));
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

template <typename T>
static int
cast_from_bfloat16_loop(
        PyArrayMethod_Context *context,
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];
    const bool same_value =
            (context->flags & NPY_SAME_VALUE_CONTEXT_FLAG) == NPY_SAME_VALUE_CONTEXT_FLAG;

    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 bf;
        memcpy(&bf, src, sizeof(bf));
        if constexpr (std::is_same_v<T, BoolTag>) {
            npy_bool out = !npy_bfloat16_iszero(bf);
            memcpy(dst, &out, sizeof(out));
        }
        else if constexpr (std::is_same_v<T, HalfTag>) {
            npy_half out = npy_float_to_half(npy_bfloat16_to_float(bf));
            if (npy_bfloat16_isfinite(bf) && npy_half_isinf(out)) {
                npy_set_floatstatus_overflow();
            }
            if (same_value && npy_bfloat16_isfinite(bf) &&
                (!npy_half_isfinite(out) ||
                 npy_half_to_float(out) != npy_bfloat16_to_float(bf))) {
                npy_gil_error(PyExc_ValueError, "could not cast 'same_value' bfloat16 to float16");
                return -1;
            }
            memcpy(dst, &out, sizeof(out));
        }
        else if constexpr (std::is_same_v<T, npy_cfloat>) {
            npy_cfloat out = npy_cpackf(npy_bfloat16_to_float(bf), 0.0f);
            memcpy(dst, &out, sizeof(out));
        }
        else if constexpr (std::is_same_v<T, npy_cdouble>) {
            npy_cdouble out = npy_cpack(npy_bfloat16_to_double(bf), 0.0);
            memcpy(dst, &out, sizeof(out));
        }
        else if constexpr (std::is_same_v<T, npy_clongdouble>) {
            npy_clongdouble out = npy_cpackl(
                    static_cast<npy_longdouble>(npy_bfloat16_to_float(bf)), 0.0L);
            memcpy(dst, &out, sizeof(out));
        }
        else if constexpr (std::is_integral_v<T>) {
            T out = from_bfloat16<T>(bf);
            if (same_value) {
                double d = npy_bfloat16_to_double(bf);
                if (!std::isfinite(d) || d != std::trunc(d) ||
                    d < int_lo_bound<T>() || d >= int_hi_bound<T>()) {
                    npy_gil_error(PyExc_ValueError, "could not cast 'same_value' bfloat16 to integer");
                    return -1;
                }
            }
            memcpy(dst, &out, sizeof(out));
        }
        else {
            T out = from_bfloat16<T>(bf);
            memcpy(dst, &out, sizeof(out));
        }
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

template <typename ComplexT>
static int
complex_to_bfloat16_get_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        int NPY_UNUSED(aligned), int NPY_UNUSED(move_references),
        const npy_intp *NPY_UNUSED(strides),
        PyArrayMethod_StridedLoop **out_loop,
        NpyAuxData **out_transferdata,
        NPY_ARRAYMETHOD_FLAGS *flags)
{
    if (PyErr_WarnEx(
            _npy_module_state->static_pydata.ComplexWarning,
            "Casting complex values to real discards the imaginary part",
            1) < 0) {
        return -1;
    }
    *out_loop = &cast_to_bfloat16_loop<ComplexT>;
    *out_transferdata = NULL;
    *flags = NPY_METH_SUPPORTS_UNALIGNED;
    return 0;
}

static int
bfloat16_to_object_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];

    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 bf;
        memcpy(&bf, src, sizeof(bf));
        PyObject *obj = PyFloat_FromDouble(npy_bfloat16_to_double(bf));
        if (obj == NULL) {
            return -1;
        }
        PyObject *old;
        memcpy(&old, dst, sizeof(old));
        memcpy(dst, &obj, sizeof(obj));
        Py_XDECREF(old);
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

static int
object_to_bfloat16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];

    for (npy_intp i = 0; i < n; i++) {
        PyObject *obj;
        memcpy(&obj, src, sizeof(obj));
        npy_bfloat16 out;
        if (obj == NULL || obj == Py_None) {
            out = NPY_BFLOAT16_NAN;
        }
        else if (PyBFloat16_FromPyObject(obj, &out) < 0) {
            return -1;
        }
        memcpy(dst, &out, sizeof(out));
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

template <int TypeNum, int DefaultElsz>
static NPY_CASTING
bfloat16_to_str_resolve_descriptors(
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
    if (given_descrs[1] == NULL) {
        PyArray_Descr *d = PyArray_DescrNewFromType(TypeNum);
        if (d == NULL) {
            Py_DECREF(loop_descrs[0]);
            return (NPY_CASTING)-1;
        }
        d->elsize = DefaultElsz;
        loop_descrs[1] = d;
        return NPY_SAFE_CASTING;
    }
    loop_descrs[1] = NPY_DT_CALL_ensure_canonical(given_descrs[1]);
    if (loop_descrs[1] == NULL) {
        Py_DECREF(loop_descrs[0]);
        return (NPY_CASTING)-1;
    }
    return given_descrs[1]->elsize < DefaultElsz
            ? NPY_SAME_KIND_CASTING : NPY_SAFE_CASTING;
}

static int
bfloat16_to_unicode_loop(
        PyArrayMethod_Context *context,
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];
    npy_intp max_chars = context->descriptors[1]->elsize / 4;

    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 bf;
        memcpy(&bf, src, sizeof(bf));
        PyObject *s = bfloat16_format_str(bf);
        if (s == NULL) {
            return -1;
        }
        Py_ssize_t slen = PyUnicode_GET_LENGTH(s);
        npy_intp copy_len = slen < max_chars ? slen : max_chars;
        memset(dst, 0, (size_t)context->descriptors[1]->elsize);
        for (npy_intp j = 0; j < copy_len; j++) {
            Py_UCS4 ch = PyUnicode_READ_CHAR(s, j);
            memcpy(dst + j * 4, &ch, sizeof(ch));
        }
        Py_DECREF(s);
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

static int
unicode_to_bfloat16_loop(
        PyArrayMethod_Context *context,
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];
    npy_intp max_chars = context->descriptors[0]->elsize / 4;

    for (npy_intp i = 0; i < n; i++) {
        npy_intp len = max_chars;
        while (len > 0) {
            Py_UCS4 ch;
            memcpy(&ch, src + (len - 1) * 4, sizeof(ch));
            if (ch != 0) {
                break;
            }
            len--;
        }
        PyObject *u = PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, src, len);
        if (u == NULL) {
            return -1;
        }
        npy_bfloat16 out;
        int res = PyBFloat16_FromPyObject(u, &out);
        Py_DECREF(u);
        if (res < 0) {
            return -1;
        }
        memcpy(dst, &out, sizeof(out));
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

static int
bfloat16_to_bytes_loop(
        PyArrayMethod_Context *context,
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];
    npy_intp max_bytes = context->descriptors[1]->elsize;

    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 bf;
        memcpy(&bf, src, sizeof(bf));
        PyObject *s = bfloat16_format_str(bf);
        if (s == NULL) {
            return -1;
        }
        Py_ssize_t slen = 0;
        const char *utf8 = PyUnicode_AsUTF8AndSize(s, &slen);
        if (utf8 == NULL) {
            Py_DECREF(s);
            return -1;
        }
        npy_intp copy_len = slen < max_bytes ? slen : max_bytes;
        memset(dst, 0, (size_t)max_bytes);
        if (copy_len > 0) {
            memcpy(dst, utf8, (size_t)copy_len);
        }
        Py_DECREF(s);
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

static int
bytes_to_bfloat16_loop(
        PyArrayMethod_Context *context,
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];
    npy_intp max_bytes = context->descriptors[0]->elsize;

    for (npy_intp i = 0; i < n; i++) {
        npy_intp len = max_bytes;
        while (len > 0 && src[len - 1] == '\0') {
            len--;
        }
        PyObject *b = PyBytes_FromStringAndSize(src, len);
        if (b == NULL) {
            return -1;
        }
        npy_bfloat16 out;
        int res = PyBFloat16_FromPyObject(b, &out);
        Py_DECREF(b);
        if (res < 0) {
            return -1;
        }
        memcpy(dst, &out, sizeof(out));
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

static NPY_CASTING
bfloat16_to_stringdtype_resolve_descriptors(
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
    if (given_descrs[1] == NULL) {
        loop_descrs[1] = (PyArray_Descr *)new_stringdtype_instance(NULL, 1);
        if (loop_descrs[1] == NULL) {
            Py_DECREF(loop_descrs[0]);
            return (NPY_CASTING)-1;
        }
    }
    else {
        loop_descrs[1] = (PyArray_Descr *)Py_NewRef(given_descrs[1]);
    }
    return NPY_SAFE_CASTING;
}

static int
bfloat16_to_stringdtype_loop(
        PyArrayMethod_Context *context,
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *descr =
            (PyArray_StringDTypeObject *)context->descriptors[1];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];

    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 bf;
        memcpy(&bf, src, sizeof(bf));
        PyObject *s = bfloat16_format_str(bf);
        if (s == NULL) {
            goto fail;
        }
        Py_ssize_t slen = 0;
        const char *utf8 = PyUnicode_AsUTF8AndSize(s, &slen);
        if (utf8 == NULL) {
            Py_DECREF(s);
            goto fail;
        }
        int pack_res = NpyString_pack(
                allocator, (npy_packed_static_string *)dst, utf8, (size_t)slen);
        Py_DECREF(s);
        if (pack_res < 0) {
            PyErr_NoMemory();
            goto fail;
        }
        src += strides[0];
        dst += strides[1];
    }
    NpyString_release_allocator(allocator);
    return 0;

fail:
    NpyString_release_allocator(allocator);
    return -1;
}

static int
stringdtype_to_bfloat16_loop(
        PyArrayMethod_Context *context,
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *descr =
            (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_null = (descr->na_object != NULL);
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];

    for (npy_intp i = 0; i < n; i++) {
        npy_static_string s = {0, NULL};
        int is_null = NpyString_load(
                allocator, (const npy_packed_static_string *)src, &s);
        if (is_null < 0) {
            PyErr_SetString(PyExc_MemoryError, "Failed to load string in cast to bfloat16");
            goto fail;
        }
        if (is_null) {
            if (has_null) {
                PyErr_SetString(
                        PyExc_ValueError,
                        "Arrays with missing data cannot be converted to a non-nullable type");
                goto fail;
            }
            s = descr->default_string;
        }
        PyObject *u = PyUnicode_FromStringAndSize(s.buf, (Py_ssize_t)s.size);
        if (u == NULL) {
            goto fail;
        }
        npy_bfloat16 out;
        int res = PyBFloat16_FromPyObject(u, &out);
        Py_DECREF(u);
        if (res < 0) {
            goto fail;
        }
        memcpy(dst, &out, sizeof(out));
        src += strides[0];
        dst += strides[1];
    }
    NpyString_release_allocator(allocator);
    return 0;

fail:
    NpyString_release_allocator(allocator);
    return -1;
}

static int
timedelta_to_bfloat16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];
    for (npy_intp i = 0; i < n; i++) {
        npy_timedelta td;
        memcpy(&td, src, sizeof(td));
        npy_bfloat16 out = (td == NPY_DATETIME_NAT)
                ? NPY_BFLOAT16_NAN
                : npy_int64_to_bfloat16((int64_t)td);
        memcpy(dst, &out, sizeof(out));
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

static NPY_CASTING
bfloat16_to_timedelta_resolve_descriptors(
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
    if (given_descrs[1] == NULL) {
        loop_descrs[1] = PyArray_DescrNewFromType(NPY_TIMEDELTA);
    }
    else {
        loop_descrs[1] = NPY_DT_CALL_ensure_canonical(given_descrs[1]);
    }
    if (loop_descrs[1] == NULL) {
        Py_DECREF(loop_descrs[0]);
        return (NPY_CASTING)-1;
    }
    return NPY_UNSAFE_CASTING;
}

static int
bfloat16_to_timedelta_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *src = data[0];
    char *dst = data[1];
    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 bf;
        memcpy(&bf, src, sizeof(bf));
        npy_timedelta out = npy_bfloat16_isnan(bf)
                ? NPY_DATETIME_NAT
                : (npy_timedelta)from_bfloat16<npy_int64>(bf);
        memcpy(dst, &out, sizeof(out));
        src += strides[0];
        dst += strides[1];
    }
    return 0;
}

template <typename T, int Tag = 0>
static PyArrayMethod_Spec *
to_bf16_spec(const char *name, PyArray_DTypeMeta *from_dt, NPY_CASTING casting)
{
    static PyType_Slot slots[] = {
        {NPY_METH_strided_loop, (void *)&cast_to_bfloat16_loop<T>},
        {NPY_METH_unaligned_strided_loop, (void *)&cast_to_bfloat16_loop<T>},
        {0, NULL}
    };
    static PyArray_DTypeMeta *dtypes[2];
    dtypes[0] = from_dt;
    dtypes[1] = NULL;
    constexpr NPY_ARRAYMETHOD_FLAGS flags =
            (std::is_same_v<T, float> || std::is_same_v<T, double> ||
             std::is_same_v<T, npy_longdouble>)
                    ? NPY_METH_SUPPORTS_UNALIGNED
                    : (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_NO_FLOATINGPOINT_ERRORS |
                                              NPY_METH_SUPPORTS_UNALIGNED);
    static PyArrayMethod_Spec spec;
    spec = {name, 1, 1, (NPY_CASTING)(casting | NPY_SAME_VALUE_CASTING_FLAG),
            flags, dtypes, slots};
    return &spec;
}

template <typename T, int Tag = 0>
static PyArrayMethod_Spec *
from_bf16_spec(const char *name, PyArray_DTypeMeta *to_dt, NPY_CASTING casting)
{
    static PyType_Slot slots[] = {
        {NPY_METH_strided_loop, (void *)&cast_from_bfloat16_loop<T>},
        {NPY_METH_unaligned_strided_loop, (void *)&cast_from_bfloat16_loop<T>},
        {0, NULL}
    };
    static PyArray_DTypeMeta *dtypes[2];
    dtypes[0] = NULL;
    dtypes[1] = to_dt;
    constexpr NPY_ARRAYMETHOD_FLAGS flags =
            (std::is_same_v<T, HalfTag> || std::is_integral_v<T>)
                    ? NPY_METH_SUPPORTS_UNALIGNED
                    : (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_NO_FLOATINGPOINT_ERRORS |
                                              NPY_METH_SUPPORTS_UNALIGNED);
    NPY_CASTING spec_casting = std::is_same_v<T, BoolTag>
            ? casting
            : (NPY_CASTING)(casting | NPY_SAME_VALUE_CASTING_FLAG);
    static PyArrayMethod_Spec spec;
    spec = {name, 1, 1, spec_casting, flags, dtypes, slots};
    return &spec;
}

template <typename ComplexT, int Tag = 0>
static PyArrayMethod_Spec *
complex_to_bf16_spec(const char *name, PyArray_DTypeMeta *from_dt)
{
    static PyType_Slot slots[] = {
        {NPY_METH_get_loop, (void *)&complex_to_bfloat16_get_loop<ComplexT>},
        {0, NULL}
    };
    static PyArray_DTypeMeta *dtypes[2];
    dtypes[0] = from_dt;
    dtypes[1] = NULL;
    static PyArrayMethod_Spec spec;
    spec = {name, 1, 1, (NPY_CASTING)(NPY_UNSAFE_CASTING | NPY_SAME_VALUE_CASTING_FLAG),
            NPY_METH_SUPPORTS_UNALIGNED, dtypes, slots};
    return &spec;
}

}  // namespace

extern "C" NPY_NO_EXPORT PyArrayMethod_Spec **
get_bfloat16_casts(void)
{
    static PyType_Slot self_slots[] = {
        {NPY_METH_resolve_descriptors, (void *)&bfloat16_to_bfloat16_resolve_descriptors},
        {NPY_METH_strided_loop, (void *)&bfloat16_to_bfloat16_strided_loop},
        {NPY_METH_unaligned_strided_loop, (void *)&bfloat16_to_bfloat16_strided_loop},
        {0, NULL}
    };
    static PyArray_DTypeMeta *self_dtypes[2] = {NULL, NULL};
    static PyArrayMethod_Spec self_spec = {
        "bfloat16_to_bfloat16", 1, 1, NPY_EQUIV_CASTING,
        (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_NO_FLOATINGPOINT_ERRORS |
                                NPY_METH_SUPPORTS_UNALIGNED),
        self_dtypes, self_slots
    };

    static PyType_Slot bf16_to_obj_slots[] = {
        {NPY_METH_strided_loop, (void *)&bfloat16_to_object_loop}, {0, NULL}};
    static PyType_Slot obj_to_bf16_slots[] = {
        {NPY_METH_strided_loop, (void *)&object_to_bfloat16_loop}, {0, NULL}};
    static PyArray_DTypeMeta *bf_obj_dt[2] = {NULL, &PyArray_ObjectDType};
    static PyArray_DTypeMeta *obj_bf_dt[2] = {&PyArray_ObjectDType, NULL};
    static PyArrayMethod_Spec bf_obj_spec = {
        "bfloat16_to_object", 1, 1, NPY_SAFE_CASTING,
        (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_REQUIRES_PYAPI | NPY_METH_NO_FLOATINGPOINT_ERRORS),
        bf_obj_dt, bf16_to_obj_slots};
    static PyArrayMethod_Spec obj_bf_spec = {
        "object_to_bfloat16", 1, 1, NPY_UNSAFE_CASTING,
        NPY_METH_REQUIRES_PYAPI, obj_bf_dt, obj_to_bf16_slots};

    static PyType_Slot bf16_to_uni_slots[] = {
        {NPY_METH_resolve_descriptors, (void *)&bfloat16_to_str_resolve_descriptors<NPY_UNICODE, 32 * 4>},
        {NPY_METH_strided_loop, (void *)&bfloat16_to_unicode_loop}, {0, NULL}};
    static PyType_Slot uni_to_bf16_slots[] = {
        {NPY_METH_strided_loop, (void *)&unicode_to_bfloat16_loop}, {0, NULL}};
    static PyArray_DTypeMeta *bf_uni_dt[2] = {NULL, &PyArray_UnicodeDType};
    static PyArray_DTypeMeta *uni_bf_dt[2] = {&PyArray_UnicodeDType, NULL};
    static PyArrayMethod_Spec bf_uni_spec = {
        "bfloat16_to_unicode", 1, 1, NPY_SAME_KIND_CASTING,
        (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_REQUIRES_PYAPI | NPY_METH_NO_FLOATINGPOINT_ERRORS),
        bf_uni_dt, bf16_to_uni_slots};
    static PyArrayMethod_Spec uni_bf_spec = {
        "unicode_to_bfloat16", 1, 1, NPY_UNSAFE_CASTING,
        NPY_METH_REQUIRES_PYAPI, uni_bf_dt, uni_to_bf16_slots};

    static PyType_Slot bf16_to_bytes_slots[] = {
        {NPY_METH_resolve_descriptors, (void *)&bfloat16_to_str_resolve_descriptors<NPY_STRING, 32>},
        {NPY_METH_strided_loop, (void *)&bfloat16_to_bytes_loop}, {0, NULL}};
    static PyType_Slot bytes_to_bf16_slots[] = {
        {NPY_METH_strided_loop, (void *)&bytes_to_bfloat16_loop}, {0, NULL}};
    static PyArray_DTypeMeta *bf_bytes_dt[2] = {NULL, &PyArray_BytesDType};
    static PyArray_DTypeMeta *bytes_bf_dt[2] = {&PyArray_BytesDType, NULL};
    static PyArrayMethod_Spec bf_bytes_spec = {
        "bfloat16_to_bytes", 1, 1, NPY_SAME_KIND_CASTING,
        (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_REQUIRES_PYAPI | NPY_METH_NO_FLOATINGPOINT_ERRORS),
        bf_bytes_dt, bf16_to_bytes_slots};
    static PyArrayMethod_Spec bytes_bf_spec = {
        "bytes_to_bfloat16", 1, 1, NPY_UNSAFE_CASTING,
        NPY_METH_REQUIRES_PYAPI, bytes_bf_dt, bytes_to_bf16_slots};

    static PyType_Slot bf16_to_sd_slots[] = {
        {NPY_METH_resolve_descriptors, (void *)&bfloat16_to_stringdtype_resolve_descriptors},
        {NPY_METH_strided_loop, (void *)&bfloat16_to_stringdtype_loop}, {0, NULL}};
    static PyType_Slot sd_to_bf16_slots[] = {
        {NPY_METH_strided_loop, (void *)&stringdtype_to_bfloat16_loop}, {0, NULL}};
    static PyArray_DTypeMeta *bf_sd_dt[2] = {NULL, &PyArray_StringDType};
    static PyArray_DTypeMeta *sd_bf_dt[2] = {&PyArray_StringDType, NULL};
    static PyArrayMethod_Spec bf_sd_spec = {
        "bfloat16_to_stringdtype", 1, 1, NPY_SAFE_CASTING,
        (NPY_ARRAYMETHOD_FLAGS)(NPY_METH_REQUIRES_PYAPI | NPY_METH_NO_FLOATINGPOINT_ERRORS),
        bf_sd_dt, bf16_to_sd_slots};
    static PyArrayMethod_Spec sd_bf_spec = {
        "stringdtype_to_bfloat16", 1, 1, NPY_UNSAFE_CASTING,
        NPY_METH_REQUIRES_PYAPI, sd_bf_dt, sd_to_bf16_slots};

    static PyType_Slot bf16_to_td_slots[] = {
        {NPY_METH_resolve_descriptors, (void *)&bfloat16_to_timedelta_resolve_descriptors},
        {NPY_METH_strided_loop, (void *)&bfloat16_to_timedelta_loop}, {0, NULL}};
    static PyType_Slot td_to_bf16_slots[] = {
        {NPY_METH_strided_loop, (void *)&timedelta_to_bfloat16_loop}, {0, NULL}};
    static PyArray_DTypeMeta *bf_td_dt[2] = {NULL, &PyArray_TimedeltaDType};
    static PyArray_DTypeMeta *td_bf_dt[2] = {&PyArray_TimedeltaDType, NULL};
    static PyArrayMethod_Spec bf_td_spec = {
        "bfloat16_to_timedelta", 1, 1, NPY_UNSAFE_CASTING,
        (NPY_ARRAYMETHOD_FLAGS)0, bf_td_dt, bf16_to_td_slots};
    static PyArrayMethod_Spec td_bf_spec = {
        "timedelta_to_bfloat16", 1, 1, NPY_UNSAFE_CASTING,
        NPY_METH_NO_FLOATINGPOINT_ERRORS, td_bf_dt, td_to_bf16_slots};

    /*
     * to_bf16_spec<T>/from_bf16_spec<T> hold function-local static specs, so T
     * must be unique per entry (hence BoolTag/HalfTag above).
     */
    static PyArrayMethod_Spec *casts[] = {
        &self_spec,
        to_bf16_spec<BoolTag>("bool_to_bfloat16", &PyArray_BoolDType, NPY_SAFE_CASTING),
        from_bf16_spec<BoolTag>("bfloat16_to_bool", &PyArray_BoolDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_byte>("byte_to_bfloat16", &PyArray_ByteDType, NPY_SAFE_CASTING),
        from_bf16_spec<npy_byte>("bfloat16_to_byte", &PyArray_ByteDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_ubyte>("ubyte_to_bfloat16", &PyArray_UByteDType, NPY_SAFE_CASTING),
        from_bf16_spec<npy_ubyte>("bfloat16_to_ubyte", &PyArray_UByteDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_short>("short_to_bfloat16", &PyArray_ShortDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<npy_short>("bfloat16_to_short", &PyArray_ShortDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_ushort>("ushort_to_bfloat16", &PyArray_UShortDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<npy_ushort>("bfloat16_to_ushort", &PyArray_UShortDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_int>("int_to_bfloat16", &PyArray_IntDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<npy_int>("bfloat16_to_int", &PyArray_IntDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_uint>("uint_to_bfloat16", &PyArray_UIntDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<npy_uint>("bfloat16_to_uint", &PyArray_UIntDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_long>("long_to_bfloat16", &PyArray_LongDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<npy_long>("bfloat16_to_long", &PyArray_LongDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_ulong>("ulong_to_bfloat16", &PyArray_ULongDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<npy_ulong>("bfloat16_to_ulong", &PyArray_ULongDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_longlong>("longlong_to_bfloat16", &PyArray_LongLongDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<npy_longlong>("bfloat16_to_longlong", &PyArray_LongLongDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<npy_ulonglong>("ulonglong_to_bfloat16", &PyArray_ULongLongDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<npy_ulonglong>("bfloat16_to_ulonglong", &PyArray_ULongLongDType, NPY_UNSAFE_CASTING),
        to_bf16_spec<HalfTag>("half_to_bfloat16", &PyArray_HalfDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<HalfTag>("bfloat16_to_half", &PyArray_HalfDType, NPY_SAME_KIND_CASTING),
        to_bf16_spec<float>("float_to_bfloat16", &PyArray_FloatDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<float>("bfloat16_to_float", &PyArray_FloatDType, NPY_SAFE_CASTING),
        to_bf16_spec<double>("double_to_bfloat16", &PyArray_DoubleDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<double>("bfloat16_to_double", &PyArray_DoubleDType, NPY_SAFE_CASTING),
        to_bf16_spec<npy_longdouble, NPY_LONGDOUBLE>("longdouble_to_bfloat16", &PyArray_LongDoubleDType, NPY_SAME_KIND_CASTING),
        from_bf16_spec<npy_longdouble, NPY_LONGDOUBLE>("bfloat16_to_longdouble", &PyArray_LongDoubleDType, NPY_SAFE_CASTING),
        complex_to_bf16_spec<npy_cfloat>("cfloat_to_bfloat16", &PyArray_CFloatDType),
        from_bf16_spec<npy_cfloat>("bfloat16_to_cfloat", &PyArray_CFloatDType, NPY_SAFE_CASTING),
        complex_to_bf16_spec<npy_cdouble>("cdouble_to_bfloat16", &PyArray_CDoubleDType),
        from_bf16_spec<npy_cdouble>("bfloat16_to_cdouble", &PyArray_CDoubleDType, NPY_SAFE_CASTING),
        complex_to_bf16_spec<npy_clongdouble, NPY_CLONGDOUBLE>("clongdouble_to_bfloat16", &PyArray_CLongDoubleDType),
        from_bf16_spec<npy_clongdouble, NPY_CLONGDOUBLE>("bfloat16_to_clongdouble", &PyArray_CLongDoubleDType, NPY_SAFE_CASTING),
        &bf_obj_spec, &obj_bf_spec,
        &bf_uni_spec, &uni_bf_spec,
        &bf_bytes_spec, &bytes_bf_spec,
        &bf_sd_spec, &sd_bf_spec,
        &bf_td_spec, &td_bf_spec,
        NULL
    };
    return casts;
}
