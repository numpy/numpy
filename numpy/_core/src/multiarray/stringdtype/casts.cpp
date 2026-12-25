#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "numpy/npy_common.h"
#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
#define _UMATHMODULE

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <type_traits>

#include "numpy/ndarraytypes.h"
#include "numpy/arrayobject.h"
#include "numpy/halffloat.h"
#include "numpy/npy_math.h"
#include "numpy/ufuncobject.h"

#include "common.h"
#include "numpyos.h"
#include "umathmodule.h"
#include "gil_utils.h"
#include "raii_utils.hpp"
#include "static_string.h"
#include "dtypemeta.h"
#include "dtype.h"
#include "utf8_utils.h"

#include "casts.h"

// Get a c string representation of a type number.
static const char *
typenum_to_cstr(NPY_TYPES typenum) {
    switch (typenum) {
        case NPY_BOOL:
            return "bool";
        case NPY_BYTE:
            return "byte";
        case NPY_UBYTE:
            return "unsigned byte";
        case NPY_SHORT:
            return "short";
        case NPY_USHORT:
            return "unsigned short";
        case NPY_INT:
            return "int";
        case NPY_UINT:
            return "unsigned int";
        case NPY_LONG:
            return "long";
        case NPY_ULONG:
            return "unsigned long";
        case NPY_LONGLONG:
            return "long long";
        case NPY_ULONGLONG:
            return "unsigned long long";
        case NPY_HALF:
            return "half";
        case NPY_FLOAT:
            return "float";
        case NPY_DOUBLE:
            return "double";
        case NPY_LONGDOUBLE:
            return "long double";
        case NPY_CFLOAT:
            return "complex float";
        case NPY_CDOUBLE:
            return "complex double";
        case NPY_CLONGDOUBLE:
            return "complex long double";
        case NPY_OBJECT:
            return "object";
        case NPY_STRING:
            return "string";
        case NPY_UNICODE:
            return "unicode";
        case NPY_VOID:
            return "void";
        case NPY_DATETIME:
            return "datetime";
        case NPY_TIMEDELTA:
            return "timedelta";
        case NPY_CHAR:
            return "char";
        case NPY_NOTYPE:
            return "no type";
        case NPY_USERDEF:
            return "user defined";
        case NPY_VSTRING:
            return "vstring";
        default:
            return "unknown";
    }
}

static PyArray_DTypeMeta **
get_dtypes(PyArray_DTypeMeta *dt1, PyArray_DTypeMeta *dt2)
{
    // If either argument is NULL, an error has happened; return NULL.
    if ((dt1 == NULL) || (dt2 == NULL)) {
        return NULL;
    }
    PyArray_DTypeMeta **ret = (PyArray_DTypeMeta **)PyMem_Malloc(2 * sizeof(PyArray_DTypeMeta *));
    if (ret == NULL) {
        return reinterpret_cast<PyArray_DTypeMeta **>(PyErr_NoMemory());
    }

    ret[0] = dt1;
    ret[1] = dt2;

    return ret;
}


template<NPY_CASTING safety>
static NPY_CASTING
any_to_string_resolve_descriptors(
        PyObject *NPY_UNUSED(self),
        PyArray_DTypeMeta *NPY_UNUSED(dtypes[2]),
        PyArray_Descr *given_descrs[2], PyArray_Descr *loop_descrs[2],
        npy_intp *NPY_UNUSED(view_offset))
{
    if (given_descrs[1] == NULL) {
        PyArray_Descr *new_instance =
                (PyArray_Descr *)new_stringdtype_instance(NULL, 1);
        if (new_instance == NULL) {
            return (NPY_CASTING)-1;
        }
        loop_descrs[1] = new_instance;
    }
    else {
        Py_INCREF(given_descrs[1]);
        loop_descrs[1] = given_descrs[1];
    }

    loop_descrs[0] = NPY_DT_CALL_ensure_canonical(given_descrs[0]);
    if (loop_descrs[0] == NULL) {
        Py_DECREF(loop_descrs[1]);
        return (NPY_CASTING)-1;
    }

    return safety;
}


static NPY_CASTING
string_to_string_resolve_descriptors(PyObject *NPY_UNUSED(self),
                                     PyArray_DTypeMeta *NPY_UNUSED(dtypes[2]),
                                     PyArray_Descr *given_descrs[2],
                                     PyArray_Descr *loop_descrs[2],
                                     npy_intp *view_offset)
{
    if (given_descrs[1] == NULL) {
        loop_descrs[1] = stringdtype_finalize_descr(given_descrs[0]);
        if (loop_descrs[1] == NULL) {
            return (NPY_CASTING)-1;
        }
    }
    else {
        Py_INCREF(given_descrs[1]);
        loop_descrs[1] = given_descrs[1];
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];

    PyArray_StringDTypeObject *descr0 = (PyArray_StringDTypeObject *)loop_descrs[0];
    PyArray_StringDTypeObject *descr1 = (PyArray_StringDTypeObject *)loop_descrs[1];

    if ((descr0->na_object != NULL) && (descr1->na_object == NULL)) {
        // Cast from a dtype with an NA to one without, so it's a lossy
        // unsafe cast. The other way around is still safe, because
        // there isn't an NA in the source to lossily convert.
        return NPY_UNSAFE_CASTING;
    }

    // views are only legal between descriptors that share allocators (e.g. the same object)
    if (descr0->allocator == descr1->allocator) {
        *view_offset = 0;
    };

    return NPY_NO_CASTING;
}

static int
string_to_string(PyArrayMethod_Context *context, char *const data[],
                 npy_intp const dimensions[], npy_intp const strides[],
                 NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *idescr = (PyArray_StringDTypeObject *)context->descriptors[0];
    PyArray_StringDTypeObject *odescr = (PyArray_StringDTypeObject *)context->descriptors[1];
    int in_has_null = idescr->na_object != NULL;
    int out_has_null = odescr->na_object != NULL;
    const npy_static_string *in_na_name = &idescr->na_name;
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];
    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    npy_string_allocator *allocators[2] = {NULL, NULL};
    NpyString_acquire_allocators(2, context->descriptors, allocators);
    npy_string_allocator *iallocator = allocators[0];
    npy_string_allocator *oallocator = allocators[1];


    while (N--) {
        const npy_packed_static_string *s = (npy_packed_static_string *)in;
        npy_packed_static_string *os = (npy_packed_static_string *)out;
        if (!NpyString_share_memory(s, iallocator, os, oallocator)) {
            if (in_has_null && !out_has_null && NpyString_isnull(s)) {
                // lossy but this is an unsafe cast so this is OK
                if (NpyString_pack(oallocator, os, in_na_name->buf,
                                   in_na_name->size) < 0) {
                    npy_gil_error(PyExc_MemoryError,
                              "Failed to pack string in string to string "
                              "cast.");
                    goto fail;
                }
            }
            else if (copy_string(iallocator, oallocator, s, os,
                                 "string to string cast") < 0) {
                goto fail;
            }
        }

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocators(2, allocators);

    return 0;

fail:

    NpyString_release_allocators(2, allocators);

    return -1;
}

static PyType_Slot s2s_slots[] = {
        {NPY_METH_resolve_descriptors, (void *)&string_to_string_resolve_descriptors},
        {NPY_METH_strided_loop, (void *)&string_to_string},
        {NPY_METH_unaligned_strided_loop, (void *)&string_to_string},
        {0, NULL}};

// unicode to string

static int
unicode_to_string(PyArrayMethod_Context *context, char *const data[],
                  npy_intp const dimensions[], npy_intp const strides[],
                  NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_Descr *const *descrs = context->descriptors;
    PyArray_StringDTypeObject *sdescr = (PyArray_StringDTypeObject *)descrs[1];

    npy_string_allocator *allocator = NpyString_acquire_allocator(sdescr);

    long max_in_size = (descrs[0]->elsize) / sizeof(Py_UCS4);

    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        size_t out_num_bytes = 0;
        size_t num_codepoints = 0;
        if (utf8_size(in, max_in_size, &num_codepoints, &out_num_bytes) ==
            -1) {
            npy_gil_error(PyExc_TypeError, "Invalid unicode code point found");
            goto fail;
        }
        npy_static_string out_ss = {0, NULL};
        if (load_new_string((npy_packed_static_string *)out,
                            &out_ss, out_num_bytes, allocator,
                            "unicode to string cast") == -1) {
            goto fail;
        }
        // ignores const to fill in the buffer
        char *out_buf = (char *)out_ss.buf;
        for (size_t i = 0; i < num_codepoints; i++) {
            // get code point
            Py_UCS4 code = read_ucs4(in, i);

            // will be filled with UTF-8 bytes
            char utf8_c[4] = {0};

            // we already checked for invalid code points above,
            // so no need to do error checking here
            size_t num_bytes = ucs4_code_to_utf8_char(code, utf8_c);

            // copy utf8_c into out_buf
            strncpy(out_buf, utf8_c, num_bytes);

            // increment out_buf by the size of the character
            out_buf += num_bytes;
        }

        // reset out_buf -- and thus out.buf -- to the beginning of the string
        out_buf -= out_num_bytes;

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);

    return 0;

fail:

    NpyString_release_allocator(allocator);

    return -1;
}

static PyType_Slot u2s_slots[] = {{NPY_METH_resolve_descriptors,
                                   (void *)&any_to_string_resolve_descriptors<NPY_SAFE_CASTING>},
                                  {NPY_METH_strided_loop, (void *)&unicode_to_string},
                                  {NPY_METH_unaligned_strided_loop, (void *)&unicode_to_string},
                                  {0, NULL}};

// string to unicode

static NPY_CASTING
string_to_fixed_width_resolve_descriptors(
        PyObject *NPY_UNUSED(self),
        PyArray_DTypeMeta *NPY_UNUSED(dtypes[2]),
        PyArray_Descr *given_descrs[2],
        PyArray_Descr *loop_descrs[2],
        npy_intp *NPY_UNUSED(view_offset))
{
    if (given_descrs[1] == NULL) {
        // the correct output size can only be discovered by inspecting the
        // values of an array being cast, which happens in
        // stringdtype_find_fixed_width_descr before descriptor resolution
        PyErr_SetString(
                PyExc_TypeError,
                "Casting from StringDType to a fixed-width dtype with an "
                "unspecified size is only supported when the widths can be "
                "inferred from the values of an array being cast, specify "
                "an explicit size for the output dtype instead.");
        return (NPY_CASTING)-1;
    }
    else {
        loop_descrs[1] = NPY_DT_CALL_ensure_canonical(given_descrs[1]);
        if (loop_descrs[1] == NULL) {
            return (NPY_CASTING)-1;
        }
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];

    return NPY_SAME_KIND_CASTING;
}

// The caller must hold *allocator*, acquired from *descr*.
NPY_NO_EXPORT int
load_nullable_string(const PyArray_StringDTypeObject *descr,
                     const npy_packed_static_string *ps,
                     npy_static_string *s,
                     npy_string_allocator *allocator,
                     const char *context)
{
    int is_null = NpyString_load(allocator, ps, s);
    if (is_null == -1) {
        npy_gil_error(PyExc_MemoryError,
                      "Failed to load string in %s", context);
        return -1;
    }
    else if (is_null) {
        if (descr->na_object != NULL && !descr->has_string_na) {
            // lossy but not much else we can do
            *s = descr->na_name;
        }
        else {
            *s = descr->default_string;
        }
    }
    return 0;
}

// Find a fixed-width string or unicode descriptor wide enough to store every
// entry of *arr*, a StringDType array, without truncation.  Entries convert
// exactly as in the corresponding cast loops: missing entries count with the
// width of the string load_nullable_string substitutes for them and embedded
// and trailing NULs count as data.  The result is at least "S1" or "U1",
// including for empty arrays and arrays that only hold empty strings.
//
// For NPY_UNICODE the entries must be counted in code points, which also
// validates them: NpyString_pack does not check its input, so C API users
// can store invalid UTF-8, which raises a UnicodeDecodeError here.  For
// NPY_STRING the width is the UTF-8 byte length; non-ASCII entries are not
// rejected here, the cast loop raises a UnicodeEncodeError for them.
//
// Returns NULL with an error set on failure.
NPY_NO_EXPORT PyArray_Descr *
stringdtype_find_fixed_width_descr(PyArrayObject *arr, int type_num)
{
    assert(PyTypeNum_ISFLEXIBLE(type_num));
    assert(PyArray_TYPE(arr) == NPY_VSTRING);

    PyArray_StringDTypeObject *descr =
            (PyArray_StringDTypeObject *)PyArray_DESCR(arr);

    // Create the iterator before acquiring the allocator
    PyArrayIterObject *iter =
            (PyArrayIterObject *)PyArray_IterNew((PyObject *)arr);
    if (iter == NULL) {
        return NULL;
    }

    npy_uint64 max_width = 1;
    char *bad_buf = NULL;
    size_t bad_size = 0;
    PyArray_Descr *ret = NULL;
    int succeeded = 0;

    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);

    while (iter->index < iter->size) {
        const npy_packed_static_string *ps =
                (const npy_packed_static_string *)iter->dataptr;
        npy_static_string s = {0, NULL};
        if (load_nullable_string(descr, ps, &s, allocator,
                                 "fixed-width width discovery") == -1) {
            goto finish;
        }
        npy_uint64 width;
        if (type_num == NPY_UNICODE) {
            size_t num_codepoints = 0;
            if (num_codepoints_for_utf8_bytes(
                        (const unsigned char *)s.buf, &num_codepoints,
                        s.size) != 0) {
                // defer raising error until after the allocator is dropped
                bad_buf = (char *)PyMem_RawMalloc(s.size);
                if (bad_buf == NULL) {
                    PyErr_NoMemory();
                    goto finish;
                }
                memcpy(bad_buf, s.buf, s.size);
                bad_size = s.size;
                goto finish;
            }
            width = (npy_uint64)num_codepoints;
        }
        else {
            width = (npy_uint64)s.size;
        }
        if (width > max_width) {
            max_width = width;
        }
        PyArray_ITER_NEXT(iter);
    }
    succeeded = 1;

finish:

    NpyString_release_allocator(allocator);
    Py_DECREF(iter);

    if (bad_buf != NULL) {
        // decode to construct a UnicodeDecodeError with positional information
        PyObject *decoded = PyUnicode_Decode(bad_buf, bad_size, "utf-8",
                                             "strict");
        PyMem_RawFree(bad_buf);
        if (decoded != NULL) {
            Py_DECREF(decoded);
            PyErr_SetString(PyExc_RuntimeError,
                            "Invalid UTF-8 bytes found in %s that the Python "
                            "UTF-8 decoder accepted. If you did not set a "
                            "custom 'strict' codec, this could indicate memory "
                            "corruption or a race.");
        }
    }
    if (!succeeded) {
        // another error raised during the loop
        return NULL;
    }
    if (max_width > (type_num == NPY_UNICODE ? NPY_MAX_INT / 4 : NPY_MAX_INT)) {
        PyErr_SetString(PyExc_TypeError,
                        "string too large to store inside array.");
        return NULL;
    }

    ret = PyArray_DescrNewFromType(type_num);

    if (ret != NULL) {
        ret->elsize = (int)(type_num == NPY_UNICODE ? 4 * max_width : max_width);
    }

    return ret;
}

static int
string_to_unicode(PyArrayMethod_Context *context, char *const data[],
                  npy_intp const dimensions[], npy_intp const strides[],
                  NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];
    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];
    // max number of UCS4 characters that can fit in the output
    size_t max_out_size = (context->descriptors[1]->elsize) / sizeof(Py_UCS4);

    while (N--) {
        const npy_packed_static_string *ps = (npy_packed_static_string *)in;
        npy_static_string s = {0, NULL};
        if (load_nullable_string(descr, ps, &s, allocator,
                                 "string to unicode cast") == -1) {
            goto fail;
        }

        unsigned char *this_string = (unsigned char *)(s.buf);
        size_t tot_n_bytes = 0;

        size_t i = 0;
        for (; i < max_out_size && tot_n_bytes < s.size; i++) {
            Py_UCS4 code;
            int num_bytes = utf8_char_to_ucs4_code(this_string, &code);
            memcpy(out + i * sizeof(Py_UCS4), &code, sizeof(Py_UCS4));

            // move to next character
            this_string += num_bytes;
            tot_n_bytes += num_bytes;
        }
        if (i < max_out_size) {
            memset(out + i * sizeof(Py_UCS4), 0, (max_out_size - i) * sizeof(Py_UCS4));
        }

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);

    return 0;

fail:
    NpyString_release_allocator(allocator);

    return -1;
}

static PyType_Slot s2u_slots[] = {
        {NPY_METH_resolve_descriptors, (void *)&string_to_fixed_width_resolve_descriptors},
        {NPY_METH_strided_loop, (void *)&string_to_unicode},
        {NPY_METH_unaligned_strided_loop, (void *)&string_to_unicode},
        {0, NULL}};

// string to bool

static NPY_CASTING
string_to_bool_resolve_descriptors(PyObject *NPY_UNUSED(self),
                                   PyArray_DTypeMeta *NPY_UNUSED(dtypes[2]),
                                   PyArray_Descr *given_descrs[2],
                                   PyArray_Descr *loop_descrs[2],
                                   npy_intp *NPY_UNUSED(view_offset))
{
    if (given_descrs[1] == NULL) {
        loop_descrs[1] = PyArray_DescrNewFromType(NPY_BOOL);
    }
    else {
        loop_descrs[1] = NPY_DT_CALL_ensure_canonical(given_descrs[1]);
        if (loop_descrs[1] == NULL) {
            return (NPY_CASTING)-1;
        }
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];

    return NPY_UNSAFE_CASTING;
}

static int
string_to_bool(PyArrayMethod_Context *context, char *const data[],
               npy_intp const dimensions[], npy_intp const strides[],
               NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);

    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        const npy_packed_static_string *ps = (npy_packed_static_string *)in;
        npy_static_string s = {0, NULL};
        int is_null = NpyString_load(allocator, ps, &s);
        if (is_null == -1) {
            npy_gil_error(PyExc_MemoryError,
                          "Failed to load string in string to bool cast");
            goto fail;
        }
        else if (is_null) {
            *out = stringdtype_null_is_truthy(descr);
        }
        else {
            *out = (npy_bool)(s.size != 0);
        }

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);

    return 0;

fail:

    NpyString_release_allocator(allocator);

    return -1;
}

static PyType_Slot s2b_slots[] = {
        {NPY_METH_resolve_descriptors, (void *)&string_to_bool_resolve_descriptors},
        {NPY_METH_strided_loop, (void *)&string_to_bool},
        {0, NULL}};

// bool to string

static int
bool_to_string(PyArrayMethod_Context *context, char *const data[],
               npy_intp const dimensions[], npy_intp const strides[],
               NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[1];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);

    while (N--) {
        npy_packed_static_string *out_pss = (npy_packed_static_string *)out;
        const char *ret_val = NULL;
        size_t size = 0;
        if ((npy_bool)(*in) == NPY_TRUE) {
            ret_val = "True";
            size = 4;
        }
        else if ((npy_bool)(*in) == NPY_FALSE) {
            ret_val = "False";
            size = 5;
        }
        else {
            npy_gil_error(PyExc_RuntimeError,
                          "invalid value encountered in bool to string cast");
            goto fail;
        }
        if (NpyString_pack(allocator, out_pss, ret_val, size) < 0) {
            npy_gil_error(PyExc_MemoryError,
                          "Failed to pack string in bool to string cast");
            goto fail;
        }
        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);

    return 0;

fail:

    NpyString_release_allocator(allocator);

    return -1;
}

static PyType_Slot b2s_slots[] = {{NPY_METH_resolve_descriptors,
                                   (void *)&any_to_string_resolve_descriptors<NPY_SAFE_CASTING>},
                                  {NPY_METH_strided_loop, (void *)&bool_to_string},
                                  {0, NULL}};

// casts between string and (u)int dtypes


// Load the string at `in` for conversion to a numeric type. A missing
// element sets *is_nan_na if the na object is NaN-like, errors if there is
// some other na object, and loads the default string if there is none.
static int
load_numeric_string(char *in, int has_null, int has_nan_na,
                    const npy_static_string *default_string,
                    npy_static_string *string_to_load, int *is_nan_na,
                    npy_string_allocator *allocator, int has_gil)
{
    *is_nan_na = 0;
    const npy_packed_static_string *ps = (npy_packed_static_string *)in;
    int isnull = NpyString_load(allocator, ps, string_to_load);
    if (isnull == -1) {
        const char msg[] = "Failed to load string during cast";
        if (has_gil)
        {
            PyErr_SetString(PyExc_MemoryError, msg);
        }
        else {
            npy_gil_error(PyExc_MemoryError, msg);
        }
        return -1;
    }
    else if (isnull) {
        if (has_nan_na) {
            *is_nan_na = 1;
            return 0;
        }
        if (has_null) {
            const char msg[] = "Arrays with missing data cannot be converted to a non-nullable type";
            if (has_gil)
            {
                PyErr_SetString(PyExc_ValueError, msg);
            }
            else {
                npy_gil_error(PyExc_ValueError, msg);
            }
            return -1;
        }
        *string_to_load = *default_string;
    }
    return 0;
}

// note that this is only used to convert to numeric types; a NaN-like
// missing element becomes "nan" so the numeric parsers produce NaN
static PyObject *
string_to_pystring(char *in, int has_null, int has_nan_na,
                   const npy_static_string *default_string,
                   npy_string_allocator *allocator)
{
    npy_static_string s = {0, NULL};
    int is_nan_na = 0;
    if (load_numeric_string(in, has_null, has_nan_na, default_string, &s,
                            &is_nan_na, allocator, 1) == -1) {
        return NULL;
    }
    if (is_nan_na) {
        return PyUnicode_FromString("nan");
    }
    PyObject *val_obj = PyUnicode_FromStringAndSize(s.buf, s.size);
    if (val_obj == NULL) {
        return NULL;
    }
    return val_obj;
}

static PyObject *
string_to_pylong(char *in, int has_null,
                 const npy_static_string *default_string,
                 npy_string_allocator *allocator)
{
    // integers cannot represent NaN, so a missing value is always an error
    PyObject *val_obj = string_to_pystring(
            in, has_null, 0, default_string, allocator);
    if (val_obj == NULL) {
        return NULL;
    }
    // interpret as an integer in base 10
    PyObject *pylong_value = PyLong_FromUnicodeObject(val_obj, 10);
    Py_DECREF(val_obj);
    return pylong_value;
}

template<typename NpyLongType>
static npy_longlong
stringbuf_to_int(char *in, NpyLongType *value, int has_null,
                 const npy_static_string *default_string,
                 npy_string_allocator *allocator)
{
    PyObject *pylong_value =
            string_to_pylong(in, has_null, default_string, allocator);
    if (pylong_value == NULL) {
        return -1;
    }

    if constexpr (std::is_same_v<NpyLongType, npy_ulonglong>) {
        *value = PyLong_AsUnsignedLongLong(pylong_value);
        if (*value == (unsigned long long)-1 && PyErr_Occurred()) {
            goto fail;
        }
    } else {
        *value = PyLong_AsLongLong(pylong_value);
        if (*value == -1 && PyErr_Occurred()) {
            goto fail;
        }
    }
    Py_DECREF(pylong_value);
    return 0;

fail:
    Py_DECREF(pylong_value);
    return -1;
}

// steals reference to obj
static int
pyobj_to_string(PyObject *obj, char *out, npy_string_allocator *allocator)
{
    if (obj == NULL) {
        return -1;
    }
    PyObject *pystr_val = PyObject_Str(obj);
    Py_DECREF(obj);

    if (pystr_val == NULL) {
        return -1;
    }
    Py_ssize_t length;
    const char *cstr_val = PyUnicode_AsUTF8AndSize(pystr_val, &length);
    if (cstr_val == NULL) {
        Py_DECREF(pystr_val);
        return -1;
    }
    npy_packed_static_string *out_ss = (npy_packed_static_string *)out;
    if (NpyString_pack(allocator, out_ss, cstr_val, length) < 0) {
        npy_gil_error(PyExc_MemoryError,
                      "Failed to pack string while converting from python "
                      "string");
        Py_DECREF(pystr_val);
        return -1;
    }
    // implicitly deallocates cstr_val as well
    Py_DECREF(pystr_val);
    return 0;
}

template<NPY_TYPES typenum>
static NPY_CASTING
string_to_int_resolve_descriptors(
    PyObject *NPY_UNUSED(self),
    PyArray_DTypeMeta *NPY_UNUSED(dtypes[2]),
    PyArray_Descr *given_descrs[2],
    PyArray_Descr *loop_descrs[2],
    npy_intp *NPY_UNUSED(view_offset)
) {
    if (given_descrs[1] == NULL) {
        loop_descrs[1] = PyArray_DescrNewFromType(typenum);
    }
    else {
        loop_descrs[1] = NPY_DT_CALL_ensure_canonical(given_descrs[1]);
        if (loop_descrs[1] == NULL) {
            return (NPY_CASTING)-1;
        }
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];

    return NPY_UNSAFE_CASTING;
}

// Example template parameters:
// NpyType: npy_int8
// NpyLongType: npy_longlong
// typenum: NPY_BYTE
template <typename NpyType, typename NpyLongType, NPY_TYPES typenum>
static int
string_to_int(
    PyArrayMethod_Context * context,
    char *const data[],
    npy_intp const dimensions[],
    npy_intp const strides[],
    NpyAuxData *NPY_UNUSED(auxdata)
) {
    // load-bearing for the format codes used in error cases below
    static_assert(std::is_same_v<NpyLongType, npy_longlong> ||
                  std::is_same_v<NpyLongType, npy_ulonglong>);
    PyArray_StringDTypeObject *descr =
            ((PyArray_StringDTypeObject *)context->descriptors[0]);
    npy_string_allocator *allocator =
            NpyString_acquire_allocator(descr);
    int has_null = descr->na_object != NULL;
    const npy_static_string *default_string = &descr->default_string;

    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        NpyLongType value;
        if (stringbuf_to_int<NpyLongType>(in, &value, has_null, default_string, allocator) != 0) {
            goto fail;
        }
        NpyType narrowed = (NpyType)value;

        // Cast back to NpyLongType to check for out-of-bounds errors
        if (static_cast<NpyLongType>(narrowed) != value) {
            // out of bounds, raise error following NEP 50 behavior
            const char *errmsg = NULL;
            if constexpr (std::is_same_v<NpyLongType, npy_ulonglong>) {
                errmsg = "Python integer %llu out of bounds for %S";
            } else {
                errmsg = "Python integer %lli out of bounds for %S";
            }
            npy_gil_error(PyExc_OverflowError, errmsg, value,
                          context->descriptors[1]);
            goto fail;
        }
        *(NpyType *)out = narrowed;
        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;

  fail:
    NpyString_release_allocator(allocator);
    return -1;
}

template<typename NpyType, typename NpyLongType, NPY_TYPES typenum>
static PyType_Slot s2int_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&string_to_int_resolve_descriptors<typenum>},
    {NPY_METH_strided_loop, (void *)&string_to_int<NpyType, NpyLongType, typenum>},
    {0, NULL}
};

static const char *
make_cast_name(const char *from, const char *to)
{
    size_t size = strlen(from) + strlen(to) + sizeof("cast__to_");
    char *buf = (char *)PyMem_RawMalloc(size);
    if (buf == NULL) {
        npy_gil_error(PyExc_MemoryError, "Failed allocate memory for cast");
        return NULL;
    }
    snprintf(buf, size, "cast_%s_to_%s", from, to);
    return buf;
}

static const char *
make_s2type_name(NPY_TYPES typenum) {
    return make_cast_name("StringDType", typenum_to_cstr(typenum));
}

static const char *
make_type2s_name(NPY_TYPES typenum) {
    return make_cast_name(typenum_to_cstr(typenum), "StringDType");
}


static int
int_to_stringbuf(long long in, char *out, npy_string_allocator *allocator)
{
    PyObject *pylong_val = PyLong_FromLongLong(in);
    // steals reference to pylong_val
    return pyobj_to_string(pylong_val, out, allocator);
}

static int
int_to_stringbuf(unsigned long long in, char *out, npy_string_allocator *allocator)
{
    PyObject *pylong_val = PyLong_FromUnsignedLongLong(in);
    // steals reference to pylong_val
    return pyobj_to_string(pylong_val, out, allocator);
}

template<typename NpyType, typename TClongType, NPY_TYPES typenum>
static int
type_to_string(
    PyArrayMethod_Context *context,
    char *const data[],
    npy_intp const dimensions[],
    npy_intp const strides[],
    NpyAuxData *NPY_UNUSED(auxdata)
) {
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    PyArray_StringDTypeObject *descr =
            (PyArray_StringDTypeObject *)context->descriptors[1];
    npy_string_allocator *allocator =
            NpyString_acquire_allocator(descr);

    while (N--) {
        if (int_to_stringbuf((TClongType)*(NpyType *)in, out, allocator) != 0) {
            goto fail;
        }

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;

  fail:
    NpyString_release_allocator(allocator);
    return -1;
}

template<typename NpyType, typename TClongType, NPY_TYPES typenum>
static PyType_Slot int2s_slots[] = {
        {NPY_METH_resolve_descriptors,
         (void *)&any_to_string_resolve_descriptors<NPY_SAFE_CASTING>},
        {NPY_METH_strided_loop, (void *)&type_to_string<NpyType, TClongType, typenum>},
        {0, NULL}};

static PyArray_DTypeMeta **
get_s2type_dtypes(NPY_TYPES typenum) {
    return get_dtypes(&PyArray_StringDType, typenum_to_dtypemeta(typenum));
}

template<typename NpyType, typename NpyLongType, NPY_TYPES typenum>
static PyArrayMethod_Spec *
getStringToIntCastSpec() {
    return get_cast_spec(
        make_s2type_name(typenum),
        NPY_UNSAFE_CASTING,
        NPY_METH_REQUIRES_PYAPI,
        get_s2type_dtypes(typenum),
        s2int_slots<NpyType, NpyLongType, typenum>
    );
}


static PyArray_DTypeMeta **
get_type2s_dtypes(NPY_TYPES typenum) {
    return get_dtypes(typenum_to_dtypemeta(typenum), &PyArray_StringDType);
}

template<typename NpyType, typename TClongType, NPY_TYPES typenum>
static PyArrayMethod_Spec *
getIntToStringCastSpec() {
    return get_cast_spec(
        make_type2s_name(typenum),
        NPY_SAFE_CASTING,
        NPY_METH_REQUIRES_PYAPI,
        get_type2s_dtypes(typenum),
        int2s_slots<NpyType, TClongType, typenum>
    );
}

static PyObject *
string_to_pyfloat(
    char *in,
    int has_null,
    int has_nan_na,
    const npy_static_string *default_string,
    npy_string_allocator *allocator
) {
    PyObject *val_obj = string_to_pystring(
            in, has_null, has_nan_na, default_string, allocator);
    if (val_obj == NULL) {
        return NULL;
    }
    PyObject *pyfloat_value = PyFloat_FromString(val_obj);
    Py_DECREF(val_obj);
    return pyfloat_value;
}

template<
    typename NpyType,
    NPY_TYPES typenum,
    bool (*npy_is_inf)(NpyType) = nullptr,
    bool (*double_is_inf)(double) = nullptr,
    NpyType (*double_to_float)(double) = nullptr
>
static int
string_to_float(
    PyArrayMethod_Context * context,
    char *const data[],
    npy_intp const dimensions[],
    npy_intp const strides[],
    NpyAuxData *NPY_UNUSED(auxdata)
) {
    PyArray_StringDTypeObject *descr =
            (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_null = (descr->na_object != NULL);
    const npy_static_string *default_string = &descr->default_string;

    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        PyObject *pyfloat_value = string_to_pyfloat(
            in, has_null, descr->has_nan_na, default_string, allocator
        );
        if (pyfloat_value == NULL) {
            goto fail;
        }
        double dval = PyFloat_AS_DOUBLE(pyfloat_value);
        Py_DECREF(pyfloat_value);
        NpyType fval = (double_to_float)(dval);

        if (NPY_UNLIKELY(npy_is_inf(fval) && !(double_is_inf(dval)))) {
            if (PyUFunc_GiveFloatingpointErrors("cast",
                                                NPY_FPE_OVERFLOW) < 0) {
                goto fail;
            }
        }

        *(NpyType *)out = fval;

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;
fail:
    NpyString_release_allocator(allocator);
    return -1;
}

// Since PyFloat is already 64bit, there's no way it can overflow, making
// that check unnecessary - which is why we have a specialized template
// for this case and not the others.
template<>
int
string_to_float<npy_float64, NPY_DOUBLE>(
    PyArrayMethod_Context * context,
    char *const data[],
    npy_intp const dimensions[],
    npy_intp const strides[],
    NpyAuxData *NPY_UNUSED(auxdata)
) {
    PyArray_StringDTypeObject *descr =
            (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_null = (descr->na_object != NULL);
    const npy_static_string *default_string = &descr->default_string;

    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        PyObject *pyfloat_value = string_to_pyfloat(
            in, has_null, descr->has_nan_na, default_string, allocator
        );
        if (pyfloat_value == NULL) {
            goto fail;
        }
        *(npy_float64 *)out = (npy_float64)PyFloat_AS_DOUBLE(pyfloat_value);
        Py_DECREF(pyfloat_value);

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;
fail:
    NpyString_release_allocator(allocator);
    return -1;
}

// Long double types do not fit in a (64-bit) PyFloat, so we handle this
// case specially here.
template<>
int
string_to_float<npy_longdouble, NPY_LONGDOUBLE>(
    PyArrayMethod_Context *context,
    char *const data[],
    npy_intp const dimensions[],
    npy_intp const strides[],
    NpyAuxData *NPY_UNUSED(auxdata)
) {
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_null = descr->na_object != NULL;
    int has_nan_na = descr->has_nan_na;
    const npy_static_string *default_string = &descr->default_string;
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        npy_static_string s = {0, NULL};
        int is_nan_na = 0;
        if (load_numeric_string(in, has_null, has_nan_na, default_string,
                                &s, &is_nan_na, allocator, 0) == -1) {
            goto fail;
        }
        if (is_nan_na) {
            *(npy_longdouble *)out = (npy_longdouble)NPY_NAN;
            in += in_stride;
            out += out_stride;
            continue;
        }

        // allocate temporary null-terminated copy
        char *buf = (char *)PyMem_RawMalloc(s.size + 1);
        if (buf == NULL) {
            npy_gil_error(PyExc_MemoryError,
                          "Failed to allocate string buffer while converting "
                          "to a long double.");
            goto fail;
        }
        memcpy(buf, s.buf, s.size);
        buf[s.size] = '\0';

        char *end = NULL;
        errno = 0;
        npy_longdouble longdouble_value = NumPyOS_ascii_strtold(buf, &end);

        if (end == buf || end != buf + s.size ||
                (errno != 0 && errno != ERANGE)) {
            npy_gil_error(PyExc_ValueError,
                         "invalid literal for long double: %s (%s)",
                         buf,
                         strerror(errno));
            PyMem_RawFree(buf);
            goto fail;
        }
        if (errno == ERANGE) {
            /* strtold returns INFINITY of the correct sign. */
            if (
                npy_gil_warning(
                    PyExc_RuntimeWarning,
                    1,
                    "overflow encountered in conversion from string"
                ) < 0
            ) {
                PyMem_RawFree(buf);
                goto fail;
            }
        }
        PyMem_RawFree(buf);
        *(npy_longdouble *)out = longdouble_value;

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;

fail:
    NpyString_release_allocator(allocator);
    return -1;
}

template<NPY_TYPES typenum>
static NPY_CASTING
string_to_float_resolve_descriptors(
    PyObject *NPY_UNUSED(self),
    PyArray_DTypeMeta *NPY_UNUSED(dtypes[2]),
    PyArray_Descr *given_descrs[2],
    PyArray_Descr *loop_descrs[2],
    npy_intp *NPY_UNUSED(view_offset)
) {
    if (given_descrs[1] == NULL) {
        loop_descrs[1] = PyArray_DescrNewFromType(typenum);
    }
    else {
        loop_descrs[1] = NPY_DT_CALL_ensure_canonical(given_descrs[1]);
        if (loop_descrs[1] == NULL) {
            return (NPY_CASTING)-1;
        }
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];

    return NPY_UNSAFE_CASTING;
}

template<
    typename NpyType,
    NPY_TYPES typenum,
    bool (*npy_is_inf)(NpyType) = nullptr,
    bool (*double_is_inf)(double) = nullptr,
    NpyType (*double_to_float)(double) = nullptr
>
static PyType_Slot s2float_slots[] = {
        {NPY_METH_resolve_descriptors, (void *)&string_to_float_resolve_descriptors<typenum>},
        {NPY_METH_strided_loop, (void *)&string_to_float<NpyType, typenum, npy_is_inf, double_is_inf, double_to_float>},
        {0, NULL}};

// complex values follow np.isnan: NaN if either component is NaN
template <typename NpyType>
static inline bool
float_is_nan_na(NpyType val)
{
    if constexpr (std::is_same_v<NpyType, npy_half>) {
        return npy_half_isnan(val);
    }
    else if constexpr (std::is_same_v<NpyType, npy_cfloat>) {
        return npy_isnan(npy_crealf(val)) || npy_isnan(npy_cimagf(val));
    }
    else if constexpr (std::is_same_v<NpyType, npy_cdouble>) {
        return npy_isnan(npy_creal(val)) || npy_isnan(npy_cimag(val));
    }
    else if constexpr (std::is_same_v<NpyType, npy_clongdouble>) {
        return npy_isnan(npy_creall(val)) || npy_isnan(npy_cimagl(val));
    }
    else {
        return npy_isnan(val);
    }
}

NPY_NO_EXPORT int
pyobj_is_nan_na(PyObject *obj)
{
    if (PyFloat_Check(obj) || PyArray_IsScalar(obj, Floating)) {
        double value = PyFloat_AsDouble(obj);
        if (value == -1.0 && PyErr_Occurred()) {
            return -1;
        }
        return float_is_nan_na<npy_double>(value) ? 1 : 0;
    }
    if (PyComplex_Check(obj) || PyArray_IsScalar(obj, ComplexFloating)) {
        Py_complex value = PyComplex_AsCComplex(obj);
        if (value.real == -1.0 && PyErr_Occurred()) {
            return -1;
        }
        return (npy_isnan(value.real) || npy_isnan(value.imag)) ? 1 : 0;
    }
    return 0;
}

template<typename NpyType>
static int
float_to_string(
    PyArrayMethod_Context *context,
    char *const data[],
    npy_intp const dimensions[],
    npy_intp const strides[],
    NpyAuxData *NPY_UNUSED(auxdata)
) {
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];
    PyArray_Descr *float_descr = context->descriptors[0];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    PyArray_StringDTypeObject *descr =
            (PyArray_StringDTypeObject *)context->descriptors[1];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);

    while (N--) {
        if (descr->has_nan_na && float_is_nan_na(*(NpyType *)in)) {
            if (NpyString_pack_null(allocator, (npy_packed_static_string *)out) < 0) {
                npy_gil_error(PyExc_MemoryError,
                              "Failed to pack null string during float "
                              "to string cast");
                goto fail;
            }
        }
        else {
            PyObject *scalar_val = PyArray_Scalar(in, float_descr, NULL);
            // steals reference to scalar_val
            if (pyobj_to_string(scalar_val, out, allocator) == -1) {
                goto fail;
            }
        }

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;
fail:
    NpyString_release_allocator(allocator);
    return -1;
}

template <typename NpyType>
static PyType_Slot float2s_slots [] = {
    {NPY_METH_resolve_descriptors, (void *)&any_to_string_resolve_descriptors<NPY_SAFE_CASTING>},
    {NPY_METH_strided_loop, (void *)&float_to_string<NpyType>},
    {0, NULL}
};

static PyObject*
string_to_pycomplex(char *in, int has_null, int has_nan_na,
                    const npy_static_string *default_string,
                    npy_string_allocator *allocator)
{
    PyObject *val_obj = string_to_pystring(
            in, has_null, has_nan_na, default_string, allocator);
    if (val_obj == NULL) {
        return NULL;
    }
    PyObject *pycomplex_value = PyObject_Vectorcall(
            (PyObject *)&PyComplex_Type, &val_obj, 1, NULL);
    Py_DECREF(val_obj);
    return pycomplex_value;
}

template <
    typename NpyComplexType,
    typename NpyFloatType,
    void npy_csetrealfunc(NpyComplexType*, NpyFloatType),
    void npy_csetimagfunc(NpyComplexType*, NpyFloatType)
>
static int
string_to_complex_float(
    PyArrayMethod_Context *context,
    char *const data[],
    npy_intp const dimensions[],
    npy_intp const strides[],
    NpyAuxData *NPY_UNUSED(auxdata)
) {
    PyArray_StringDTypeObject *descr =
            (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_null = descr->na_object != NULL;
    const npy_static_string *default_string = &descr->default_string;
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        PyObject *pycomplex_value = string_to_pycomplex(
                in, has_null, descr->has_nan_na, default_string, allocator);

        if (pycomplex_value == NULL) {
            goto fail;
        }

        Py_complex complex_value = PyComplex_AsCComplex(pycomplex_value);
        Py_DECREF(pycomplex_value);

        if (error_converting(complex_value.real)) {
            goto fail;
        }

        npy_csetrealfunc((NpyComplexType *)out, (NpyFloatType) complex_value.real);
        npy_csetimagfunc((NpyComplexType *)out, (NpyFloatType) complex_value.imag);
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
parse_complex_long_double(char *buf, size_t size,
                          npy_longdouble *real_out, npy_longdouble *imag_out)
{
    char *start = buf;
    char *end;
    const char *p;
    npy_longdouble real = 0;
    npy_longdouble imag = 0;
    npy_bool has_brackets = NPY_FALSE;

    while (NumPyOS_ascii_isspace(*buf)) {
        ++buf;
    }
    if (*buf == '(') {
        has_brackets = NPY_TRUE;
        buf++;
    }

    errno = 0;
    real = NumPyOS_ascii_strtold(buf, &end);
    if (errno == ERANGE) {
        if (npy_gil_warning(PyExc_RuntimeWarning, 1,
                "overflow encountered in conversion from string") < 0) {
            return -1;
        }
    }
    else if (errno) {
        goto parse_failure;
    }
    if (end == buf) {
        goto parse_failure;
    }

    p = end;
    if (*p != '+' && *p != '-') {
        if (*p == 'j' || *p == 'J') {
            p++;
            imag = real;
            real = 0;
        }
        end = (char *)p;
    }
    else {
        errno = 0;
        imag = NumPyOS_ascii_strtold(p, &end);
        if (errno == ERANGE) {
            if (npy_gil_warning(PyExc_RuntimeWarning, 1,
                    "overflow encountered in conversion from string") < 0) {
                return -1;
            }
        }
        else if (errno) {
            goto parse_failure;
        }
        if (end == p) {
            goto parse_failure;
        }
        if (*end != 'j' && *end != 'J') {
            goto parse_failure;
        }
        end++;
    }

    while (*end != '\0' && NumPyOS_ascii_isspace(*end)) {
        end++;
    }
    if (has_brackets) {
        if (*end != ')') {
            goto parse_failure;
        }
        end++;
        while (NumPyOS_ascii_isspace(*end)) {
            end++;
        }
    }
    if (end != start + size) {
        goto parse_failure;
    }

    *real_out = real;
    *imag_out = imag;
    return 0;

parse_failure:
    npy_gil_error(PyExc_ValueError,
                  "invalid literal for complex long double: %s", start);
    return -1;
}

template <>
int
string_to_complex_float<npy_clongdouble, npy_longdouble, npy_csetreall, npy_csetimagl>(
    PyArrayMethod_Context *context,
    char *const data[],
    npy_intp const dimensions[],
    npy_intp const strides[],
    NpyAuxData *NPY_UNUSED(auxdata)
) {
    PyArray_StringDTypeObject *descr =
            (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_null = descr->na_object != NULL;
    int has_nan_na = descr->has_nan_na;
    const npy_static_string *default_string = &descr->default_string;
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    while (N--) {
        npy_static_string s = {0, NULL};
        int is_nan_na = 0;
        if (load_numeric_string(in, has_null, has_nan_na, default_string,
                                &s, &is_nan_na, allocator, 1) == -1) {
            goto fail;
        }

        npy_longdouble real = 0;
        npy_longdouble imag = 0;
        if (is_nan_na) {
            real = (npy_longdouble) NPY_NAN;
        }
        else {
            char *buf = (char *)PyMem_RawMalloc(s.size + 1);
            if (buf == NULL) {
                npy_gil_error(PyExc_MemoryError,
                              "Failed to allocate string buffer while converting "
                              "to a complex long double.");
                goto fail;
            }
            memcpy(buf, s.buf, s.size);
            buf[s.size] = '\0';

            int parse_status = parse_complex_long_double(
                    buf, s.size, &real, &imag);
            PyMem_RawFree(buf);
            if (parse_status == -1) {
                goto fail;
            }
        }

        npy_csetreall((npy_clongdouble *)out, real);
        npy_csetimagl((npy_clongdouble *)out, imag);
        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;

fail:
    NpyString_release_allocator(allocator);
    return -1;
}

template <
    typename NpyComplexType,
    typename NpyFloatType,
    NPY_TYPES typenum,
    void npy_csetrealfunc(NpyComplexType*, NpyFloatType),
    void npy_csetimagfunc(NpyComplexType*, NpyFloatType)
>
static PyType_Slot s2ctype_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&string_to_float_resolve_descriptors<typenum>},
    {NPY_METH_strided_loop, (void *)&string_to_complex_float<NpyComplexType, NpyFloatType, npy_csetrealfunc, npy_csetimagfunc>},
    {0, NULL}
};


template <
    typename NpyComplexType,
    typename NpyFloatType,
    NPY_TYPES typenum,
    void npy_csetrealfunc(NpyComplexType*, NpyFloatType),
    void npy_csetimagfunc(NpyComplexType*, NpyFloatType)
>
static PyArrayMethod_Spec *
getStringToComplexCastSpec() {
    return get_cast_spec(
        make_s2type_name(typenum),
        NPY_UNSAFE_CASTING,
        NPY_METH_REQUIRES_PYAPI,
        get_s2type_dtypes(typenum),
        s2ctype_slots<NpyComplexType, NpyFloatType, typenum, npy_csetrealfunc, npy_csetimagfunc>
    );
}

template<
    typename NpyType,
    NPY_TYPES typenum,
    bool (*npy_is_inf)(NpyType) = nullptr,
    bool (*double_is_inf)(double) = nullptr,
    NpyType (*double_to_float)(double) = nullptr,
    NPY_ARRAYMETHOD_FLAGS flags = NPY_METH_REQUIRES_PYAPI
>
static PyArrayMethod_Spec *
getStringToFloatCastSpec(
) {
    return get_cast_spec(
        make_s2type_name(typenum),
        NPY_UNSAFE_CASTING,
        flags,
        get_s2type_dtypes(typenum),
        s2float_slots<NpyType, typenum, npy_is_inf, double_is_inf, double_to_float>
    );
}

template<
    typename NpyType,
    NPY_TYPES typenum,
    NPY_ARRAYMETHOD_FLAGS flags = NPY_METH_REQUIRES_PYAPI
>
static PyArrayMethod_Spec *
getFloatToStringCastSpec() {
    return get_cast_spec(
        make_type2s_name(typenum),
        NPY_SAFE_CASTING,
        flags,
        get_type2s_dtypes(typenum),
        float2s_slots<NpyType>
    );
}

// string to datetime

static NPY_CASTING
string_to_datetime_timedelta_resolve_descriptors(
        PyObject *NPY_UNUSED(self), PyArray_DTypeMeta *NPY_UNUSED(dtypes[2]),
        PyArray_Descr *given_descrs[2], PyArray_Descr *loop_descrs[2],
        npy_intp *NPY_UNUSED(view_offset))
{
    if (given_descrs[1] == NULL) {
        PyErr_SetString(PyExc_TypeError,
                        "Casting from StringDType to datetimes without a unit "
                        "is not currently supported");
        return (NPY_CASTING)-1;
    }
    else {
        loop_descrs[1] = NPY_DT_CALL_ensure_canonical(given_descrs[1]);
        if (loop_descrs[1] == NULL) {
            return (NPY_CASTING)-1;
        }
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];

    return NPY_UNSAFE_CASTING;
}

// numpy interprets empty strings and any case combination of the string
// 'nat' as equivalent to NaT in string casts
static int
is_nat_string(const npy_static_string *s) {
    return s->size == 0 || (s->size == 3 &&
             NumPyOS_ascii_tolower(s->buf[0]) == 'n' &&
             NumPyOS_ascii_tolower(s->buf[1]) == 'a' &&
             NumPyOS_ascii_tolower(s->buf[2]) == 't');
}

static int
string_to_datetime(PyArrayMethod_Context *context, char *const data[],
                   npy_intp const dimensions[], npy_intp const strides[],
                   NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_null = descr->na_object != NULL;
    int has_string_na = descr->has_string_na;
    const npy_static_string *default_string = &descr->default_string;

    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    npy_datetimestruct dts;
    NPY_DATETIMEUNIT in_unit = NPY_FR_ERROR;
    PyArray_DatetimeMetaData in_meta = {NPY_FR_Y, 1};
    npy_bool out_special;

    _PyArray_LegacyDescr *dt_descr = (_PyArray_LegacyDescr *)context->descriptors[1];
    PyArray_DatetimeMetaData *dt_meta =
            &(((PyArray_DatetimeDTypeMetaData *)dt_descr->c_metadata)->meta);

    while (N--) {
        const npy_packed_static_string *ps = (npy_packed_static_string *)in;
        npy_static_string s = {0, NULL};
        int is_null = NpyString_load(allocator, ps, &s);
        if (is_null == -1) {
            PyErr_SetString(
                    PyExc_MemoryError,
                    "Failed to load string in string to datetime cast");
            goto fail;
        }
        if (is_null) {
            if (has_null && !has_string_na) {
                *(npy_datetime *)out = NPY_DATETIME_NAT;
                goto next_step;
            }
            s = *default_string;
        }
        if (is_nat_string(&s)) {
            *(npy_datetime *)out = NPY_DATETIME_NAT;
            goto next_step;
        }

        // actually parse the datetime string
        if (NpyDatetime_ParseISO8601Datetime(
                    (const char *)s.buf, s.size, in_unit, NPY_UNSAFE_CASTING,
                    &dts, &in_meta.base, &out_special) < 0) {
            goto fail;
        }
        if (NpyDatetime_ConvertDatetimeStructToDatetime64(
                    dt_meta, &dts, (npy_datetime *)out) < 0) {
            goto fail;
        }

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

static PyType_Slot s2dt_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&string_to_datetime_timedelta_resolve_descriptors},
    {NPY_METH_strided_loop, (void *)&string_to_datetime},
    {0, NULL}
};

// datetime to string

static int
datetime_to_string(PyArrayMethod_Context *context, char *const data[],
                   npy_intp const dimensions[], npy_intp const strides[],
                   NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    _PyArray_LegacyDescr *dt_descr = (_PyArray_LegacyDescr *)context->descriptors[0];
    PyArray_DatetimeMetaData *dt_meta =
            &(((PyArray_DatetimeDTypeMetaData *)dt_descr->c_metadata)->meta);
    // buffer passed to numpy to build datetime string
    char datetime_buf[NPY_DATETIME_MAX_ISO8601_STRLEN];

    PyArray_StringDTypeObject *sdescr = (PyArray_StringDTypeObject *)context->descriptors[1];
    int has_null = sdescr->na_object != NULL;
    npy_string_allocator *allocator = NpyString_acquire_allocator(sdescr);

    while (N--) {
        npy_packed_static_string *out_pss = (npy_packed_static_string *)out;
        if (*(npy_datetime *)in == NPY_DATETIME_NAT)
        {
            if (!has_null) {
                npy_static_string os = {3, "NaT"};
                if (NpyString_pack(allocator, out_pss, os.buf, os.size) < 0) {
                    npy_gil_error(
                            PyExc_MemoryError,
                            "Failed to pack string in datetime to string "
                            "cast");
                    goto fail;
                }
            }
            else if (NpyString_pack_null(allocator, out_pss) < 0) {
                npy_gil_error(
                        PyExc_MemoryError,
                        "Failed to pack string in datetime to string cast");
                goto fail;
            }
        }
        else {
            npy_datetimestruct dts;
            if (NpyDatetime_ConvertDatetime64ToDatetimeStruct(
                        dt_meta, *(npy_datetime *)in, &dts) < 0) {
                goto fail;
            }

            // zero out buffer
            memset(datetime_buf, 0, NPY_DATETIME_MAX_ISO8601_STRLEN);

            if (NpyDatetime_MakeISO8601Datetime(
                        &dts, datetime_buf, NPY_DATETIME_MAX_ISO8601_STRLEN, 0,
                        0, dt_meta->base, -1, NPY_UNSAFE_CASTING) < 0) {
                goto fail;
            }

            if (NpyString_pack(allocator, out_pss, datetime_buf,
                               strlen(datetime_buf)) < 0) {
                PyErr_SetString(PyExc_MemoryError,
                                "Failed to pack string while converting "
                                "from a datetime.");
                goto fail;
            }
        }

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;

fail:
    NpyString_release_allocator(allocator);
    return -1;
}

static PyType_Slot dt2s_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&any_to_string_resolve_descriptors<NPY_SAFE_CASTING>},
    {NPY_METH_strided_loop, (void *)&datetime_to_string},
    {0, NULL}
};

// string to timedelta

static int
string_to_timedelta(PyArrayMethod_Context *context, char *const data[],
                    npy_intp const dimensions[], npy_intp const strides[],
                    NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    npy_string_allocator *allocator = NpyString_acquire_allocator(descr);
    int has_null = descr->na_object != NULL;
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
        int is_null = NpyString_load(allocator, ps, &s);
        if (is_null == -1) {
            PyErr_SetString(
                    PyExc_MemoryError,
                    "Failed to load string in string to datetime cast");
            goto fail;
        }
        if (is_null) {
            if (has_null && !has_string_na) {
                *(npy_timedelta *)out = NPY_DATETIME_NAT;
                in += in_stride;
                out += out_stride;
                continue;
            }
            s = *default_string;
        }
        if (is_nat_string(&s)) {
            *(npy_timedelta *)out = NPY_DATETIME_NAT;
            in += in_stride;
            out += out_stride;
            continue;
        }

        PyObject *pystr = PyUnicode_FromStringAndSize(s.buf, s.size);
        if (pystr == NULL) {
            goto fail;
        }

        // interpret as integer in base 10
        PyObject *pylong_value = PyLong_FromUnicodeObject(pystr, 10);
        Py_DECREF(pystr);
        if (pylong_value == NULL) {
            goto fail;
        }

        npy_longlong value = PyLong_AsLongLong(pylong_value);
        Py_DECREF(pylong_value);
        if (value == -1 && PyErr_Occurred()) {
            goto fail;
        }

        *(npy_timedelta *)out = (npy_timedelta)value;

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;

fail:
    NpyString_release_allocator(allocator);
    return -1;
}

static PyType_Slot s2td_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&string_to_datetime_timedelta_resolve_descriptors},
    {NPY_METH_strided_loop, (void *)&string_to_timedelta},
    {0, NULL}
};

// timedelta to string

static int
timedelta_to_string(PyArrayMethod_Context *context, char *const data[],
                   npy_intp const dimensions[], npy_intp const strides[],
                   NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    PyArray_StringDTypeObject *sdescr = (PyArray_StringDTypeObject *)context->descriptors[1];
    int has_null = sdescr->na_object != NULL;
    npy_string_allocator *allocator = NpyString_acquire_allocator(sdescr);

    while (N--) {
        npy_packed_static_string *out_pss = (npy_packed_static_string *)out;
        if (*(npy_timedelta *)in == NPY_DATETIME_NAT)
        {
            if (!has_null) {
                npy_static_string os = {3, "NaT"};
                if (NpyString_pack(allocator, out_pss, os.buf, os.size) < 0) {
                    npy_gil_error(
                            PyExc_MemoryError,
                            "Failed to pack string in timedelta to string "
                            "cast");
                    goto fail;
                }
            }
            else if (NpyString_pack_null(allocator, out_pss) < 0) {
                npy_gil_error(
                        PyExc_MemoryError,
                        "Failed to pack string in timedelta to string cast");
                goto fail;
            }
        }
        else if (int_to_stringbuf((long long)*(npy_timedelta *)in, out, allocator) < 0) {
            goto fail;
        }

        in += in_stride;
        out += out_stride;
    }

    NpyString_release_allocator(allocator);
    return 0;

fail:
    NpyString_release_allocator(allocator);
    return -1;
}

static PyType_Slot td2s_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&any_to_string_resolve_descriptors<NPY_SAFE_CASTING>},
    {NPY_METH_strided_loop, (void *)&timedelta_to_string},
    {0, NULL}
};

// string to void

static NPY_CASTING
string_to_void_resolve_descriptors(PyObject *NPY_UNUSED(self),
                                   PyArray_DTypeMeta *NPY_UNUSED(dtypes[2]),
                                   PyArray_Descr *given_descrs[2],
                                   PyArray_Descr *loop_descrs[2],
                                   npy_intp *NPY_UNUSED(view_offset))
{
    if (given_descrs[1] == NULL) {
        PyErr_SetString(
                PyExc_TypeError,
                "Casting from StringDType to a fixed-width dtype with an "
                "unspecified size is only supported with the widths can be "
                "inferred from the values of an array being cast, specify "
                "an explicit size for the output dtype instead.");
        return (NPY_CASTING)-1;
    }
    else {
        // reject structured voids
        if (PyDataType_NAMES(given_descrs[1]) != NULL || PyDataType_SUBARRAY(given_descrs[1]) != NULL) {
            PyErr_Format(
                    PyExc_TypeError,
                    "Only casts from StringDType to unstructured void dtypes "
                    "are supported, but %R is a structured or subarray dtype.",
                    given_descrs[1]);
            return (NPY_CASTING)-1;
        }
        Py_INCREF(given_descrs[1]);
        loop_descrs[1] = given_descrs[1];
    }

    Py_INCREF(given_descrs[0]);
    loop_descrs[0] = given_descrs[0];

    return NPY_UNSAFE_CASTING;
}

// void to string

static NPY_CASTING
void_to_string_resolve_descriptors(PyObject *self,
                                   PyArray_DTypeMeta *dtypes[2],
                                   PyArray_Descr *given_descrs[2],
                                   PyArray_Descr *loop_descrs[2],
                                   npy_intp *view_offset)
{
    if (PyDataType_NAMES(given_descrs[0]) != NULL || PyDataType_SUBARRAY(given_descrs[0]) != NULL) {
        PyErr_Format(
                PyExc_TypeError,
                "Only casts from unstructured void dtypes to StringDType are "
                "supported, but %R is a structured or subarray dtype.",
                given_descrs[0]);
        return (NPY_CASTING)-1;
    }
    return any_to_string_resolve_descriptors<NPY_SAME_KIND_CASTING>(
            self, dtypes, given_descrs, loop_descrs, view_offset);
}

// void to string and bytes to string
static int
fixed_width_bytes_to_string(PyArrayMethod_Context *context, char *const data[],
                            npy_intp const dimensions[], npy_intp const strides[],
                            NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_Descr *const *descrs = context->descriptors;
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)descrs[1];
    const char *context_name = descrs[0]->type_num == NPY_VOID ?
            "void to string cast" : "bytes to string cast";

    size_t max_in_size = descrs[0]->elsize;

    npy_intp N = dimensions[0];
    unsigned char *in = (unsigned char *)data[0];
    char *out = data[1];

    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];

    np::raii::NpyStringAcquireAllocator alloc(descr);

    while (N--) {
        size_t out_num_bytes = max_in_size;

        // ignore trailing nulls
        while (out_num_bytes > 0 && in[out_num_bytes - 1] == 0) {
            out_num_bytes--;
        }

        size_t num_codepoints = 0;
        if (num_codepoints_for_utf8_bytes(in, &num_codepoints,
                                          out_num_bytes) != 0) {
            // Building the UnicodeDecodeError needs the GIL but we have to copy
            // the bytes before releasing the allocator and acquiring the GIL
            char *bad = (char *)PyMem_RawMalloc(out_num_bytes);
            if (bad == NULL) {
                alloc.release();
                npy_gil_error(PyExc_MemoryError,
                              "Failed to allocate memory for unicode "
                              "decoding error");
                return -1;
            }
            memcpy(bad, in, out_num_bytes);
            size_t bad_size = out_num_bytes;
            alloc.release();

            np::raii::EnsureGIL ensure_gil{};

            // decode only to construct a UnicodeDecodeError with positional information
            PyObject *decoded = PyUnicode_Decode(bad, bad_size, "utf-8",
                                                 "strict");
            PyMem_RawFree(bad);
            if (decoded != NULL) {
                Py_DECREF(decoded);
                PyErr_Format(PyExc_RuntimeError,
                             "Invalid UTF-8 bytes found in %s that the Python "
                             "UTF-8 decoder accepted. If you did not set a "
                             "custom 'strict' codec, this could indicate memory "
                             "corruption or a race.", context_name);
            }
            return -1;
        }

        npy_static_string out_ss = {0, NULL};
        if (load_new_string((npy_packed_static_string *)out,
                            &out_ss, out_num_bytes, alloc.allocator(),
                            context_name) == -1) {
            return -1;
        }
        // ignores const to fill in the buffer
        memcpy((char *)out_ss.buf, in, out_num_bytes);

        in += in_stride;
        out += out_stride;
    }

    return 0;
}

static PyType_Slot v2s_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&void_to_string_resolve_descriptors},
    {NPY_METH_strided_loop, (void *)&fixed_width_bytes_to_string},
    {NPY_METH_unaligned_strided_loop, (void *)&fixed_width_bytes_to_string},
    {0, NULL}
};

// string to fixed-width bytes or void

template <bool reject_non_ascii>
static int
string_to_fixed_width_bytes(PyArrayMethod_Context *context, char *const data[],
                           npy_intp const dimensions[], npy_intp const strides[],
                           NpyAuxData *NPY_UNUSED(auxdata))
{
    PyArray_StringDTypeObject *descr = (PyArray_StringDTypeObject *)context->descriptors[0];
    const char *context_name = context->descriptors[1]->type_num == NPY_VOID ?
            "string to void cast" : "string to bytes cast";
    npy_intp N = dimensions[0];
    char *in = data[0];
    char *out = data[1];
    npy_intp in_stride = strides[0];
    npy_intp out_stride = strides[1];
    size_t max_out_size = context->descriptors[1]->elsize;

    np::raii::NpyStringAcquireAllocator alloc(descr);

    while (N--) {
        const npy_packed_static_string *ps = (npy_packed_static_string *)in;
        npy_static_string s = {0, NULL};
        if (load_nullable_string(descr, ps, &s, alloc.allocator(),
                                 context_name) == -1) {
            return -1;
        }

        for (size_t i = 0; reject_non_ascii && i < s.size; i++) {
            if (((unsigned char *)s.buf)[i] > 127) {
                // Building the UnicodeEncodeError needs the GIL and must not
                // run while the allocator is held (re-entrant Python could
                // deadlock on it), so copy the offending bytes out, release the
                // allocator, then raise.
                char *bad = (char *)PyMem_RawMalloc(s.size);
                if (bad == NULL) {
                    alloc.release();
                    npy_gil_error(PyExc_MemoryError,
                                  "Failed to allocate memory for unicode "
                                  "encoding error");
                    return -1;
                }
                memcpy(bad, s.buf, s.size);
                size_t bad_size = s.size;
                size_t bad_pos = i;
                alloc.release();

                np::raii::EnsureGIL ensure_gil{};

                PyObject *str = PyUnicode_FromStringAndSize(bad, bad_size);
                PyMem_RawFree(bad);

                if (str == NULL) {
                    return -1;
                }

                PyObject *exc = PyObject_CallFunction(
                    PyExc_UnicodeEncodeError,
                    "sOnns",
                    "ascii",
                    str,
                    (Py_ssize_t)bad_pos,
                    (Py_ssize_t)(bad_pos + 1),
                    "ordinal not in range(128)"
                );

                if (exc == NULL) {
                    Py_DECREF(str);
                    return -1;
                }

                PyErr_SetObject(PyExceptionInstance_Class(exc), exc);
                Py_DECREF(exc);
                Py_DECREF(str);
                return -1;
            }
        }

        // Void casts can truncate a UTF-8 character; StringDType to bytes casts
        // validate the full input above before truncating.
        memcpy(out, s.buf, s.size > max_out_size ? max_out_size : s.size);
        if (s.size < max_out_size) {
            memset(out + s.size, 0, (max_out_size - s.size));
        }

        in += in_stride;
        out += out_stride;
    }

    return 0;
}

static PyType_Slot s2v_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&string_to_void_resolve_descriptors},
    {NPY_METH_strided_loop, (void *)&string_to_fixed_width_bytes<false>},
    {NPY_METH_unaligned_strided_loop, (void *)&string_to_fixed_width_bytes<false>},
    {0, NULL}
};

static PyType_Slot s2bytes_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&string_to_fixed_width_resolve_descriptors},
    {NPY_METH_strided_loop, (void *)&string_to_fixed_width_bytes<true>},
    {NPY_METH_unaligned_strided_loop, (void *)&string_to_fixed_width_bytes<true>},
    {0, NULL}
};

// bytes to string

static PyType_Slot bytes2s_slots[] = {
    {NPY_METH_resolve_descriptors, (void *)&any_to_string_resolve_descriptors<NPY_SAFE_CASTING>},
    {NPY_METH_strided_loop, (void *)&fixed_width_bytes_to_string},
    {NPY_METH_unaligned_strided_loop, (void *)&fixed_width_bytes_to_string},
    {0, NULL}
};

static PyArrayMethod_Spec *
get_cast_spec(
    const char *name,
    NPY_CASTING casting,
    NPY_ARRAYMETHOD_FLAGS flags,
    PyArray_DTypeMeta **dtypes,
    PyType_Slot *slots
) {
    // If dtypes or slots are NULL, an error has happened; return NULL.
    if ((slots == NULL) || (dtypes == NULL)) {
        return NULL;
    }

    PyArrayMethod_Spec *ret = (PyArrayMethod_Spec *)PyMem_Malloc(sizeof(PyArrayMethod_Spec));
    if (ret == NULL) {
        return reinterpret_cast<PyArrayMethod_Spec *>(PyErr_NoMemory());
    }

    ret->name = name;
    ret->nin = 1;
    ret->nout = 1;
    ret->casting = casting;
    ret->flags = flags;
    ret->dtypes = dtypes;
    ret->slots = slots;

    return ret;
}

// Check if the argument is inf using `isinf_func`, and cast the result
// to a bool; if `isinf_func` is unspecified, use std::isinf.
// Needed to ensure the right return type for getStringToFloatCastSpec.
template<typename T>
static bool
is_inf(T x) {
    return std::isinf(x);
}
template<typename T, int (*isinf_func)(T)>
static bool
is_inf(T x) {
    return static_cast<bool>(isinf_func(x));
}

// Cast the argument to the given type.
// Needed because getStringToFloatCastSpec takes a function rather than
// a type (for casting) as its double_to_float template parameter
template<typename NpyType>
static NpyType
to_float(double x) {
    return static_cast<NpyType>(x);
}

NPY_NO_EXPORT PyArrayMethod_Spec **
get_casts() {
    PyArray_DTypeMeta **t2t_dtypes = get_dtypes(
        &PyArray_StringDType,
        &PyArray_StringDType
    );

    PyArrayMethod_Spec *ThisToThisCastSpec = get_cast_spec(
        make_s2type_name(NPY_VSTRING),
        NPY_UNSAFE_CASTING,
        NPY_METH_SUPPORTS_UNALIGNED,
        t2t_dtypes,
        s2s_slots
    );

    int num_casts = 43;

#if NPY_SIZEOF_BYTE == NPY_SIZEOF_SHORT
    num_casts += 4;
#endif
#if NPY_SIZEOF_SHORT == NPY_SIZEOF_INT
    num_casts += 4;
#endif
#if NPY_SIZEOF_INT == NPY_SIZEOF_LONG
    num_casts += 4;
#endif
#if NPY_SIZEOF_LONGLONG == NPY_SIZEOF_LONG
    num_casts += 4;
#endif

    constexpr auto fixed_width_flags = static_cast<NPY_ARRAYMETHOD_FLAGS>(
            NPY_METH_NO_FLOATINGPOINT_ERRORS | NPY_METH_SUPPORTS_UNALIGNED);

    PyArray_DTypeMeta **u2s_dtypes = get_dtypes(
            &PyArray_UnicodeDType, &PyArray_StringDType);

    PyArrayMethod_Spec *UnicodeToStringCastSpec = get_cast_spec(
        make_type2s_name(NPY_UNICODE),
        NPY_SAFE_CASTING,
        fixed_width_flags,
        u2s_dtypes,
        u2s_slots
    );

    PyArray_DTypeMeta **s2u_dtypes = get_dtypes(
            &PyArray_StringDType, &PyArray_UnicodeDType);

    PyArrayMethod_Spec *StringToUnicodeCastSpec = get_cast_spec(
        make_s2type_name(NPY_UNICODE),
        NPY_SAME_KIND_CASTING,
        fixed_width_flags,
        s2u_dtypes,
        s2u_slots
    );

    PyArray_DTypeMeta **s2b_dtypes =
            get_dtypes(&PyArray_StringDType, &PyArray_BoolDType);

    PyArrayMethod_Spec *StringToBoolCastSpec = get_cast_spec(
        make_s2type_name(NPY_BOOL),
        NPY_SAME_KIND_CASTING,
        NPY_METH_NO_FLOATINGPOINT_ERRORS,
        s2b_dtypes,
        s2b_slots
    );

    PyArray_DTypeMeta **b2s_dtypes =
            get_dtypes(&PyArray_BoolDType, &PyArray_StringDType);

    PyArrayMethod_Spec *BoolToStringCastSpec = get_cast_spec(
        make_type2s_name(NPY_BOOL),
        NPY_SAME_KIND_CASTING,
        NPY_METH_NO_FLOATINGPOINT_ERRORS,
        b2s_dtypes,
        b2s_slots
    );

    PyArray_DTypeMeta **s2dt_dtypes = get_dtypes(
            &PyArray_StringDType, &PyArray_DatetimeDType);

    PyArrayMethod_Spec *StringToDatetimeCastSpec = get_cast_spec(
        make_s2type_name(NPY_DATETIME),
        NPY_UNSAFE_CASTING,
        static_cast<NPY_ARRAYMETHOD_FLAGS>(NPY_METH_NO_FLOATINGPOINT_ERRORS | NPY_METH_REQUIRES_PYAPI),
        s2dt_dtypes,
        s2dt_slots
    );

    PyArray_DTypeMeta **dt2s_dtypes = get_dtypes(
            &PyArray_DatetimeDType, &PyArray_StringDType);

    PyArrayMethod_Spec *DatetimeToStringCastSpec = get_cast_spec(
        make_type2s_name(NPY_DATETIME),
        NPY_SAFE_CASTING,
        static_cast<NPY_ARRAYMETHOD_FLAGS>(NPY_METH_NO_FLOATINGPOINT_ERRORS | NPY_METH_REQUIRES_PYAPI),
        dt2s_dtypes,
        dt2s_slots
    );

    PyArray_DTypeMeta **s2td_dtypes = get_dtypes(
            &PyArray_StringDType, &PyArray_TimedeltaDType);

    PyArrayMethod_Spec *StringToTimedeltaCastSpec = get_cast_spec(
        make_s2type_name(NPY_TIMEDELTA),
        NPY_UNSAFE_CASTING,
        static_cast<NPY_ARRAYMETHOD_FLAGS>(NPY_METH_NO_FLOATINGPOINT_ERRORS | NPY_METH_REQUIRES_PYAPI),
        s2td_dtypes,
        s2td_slots
    );

    PyArray_DTypeMeta **td2s_dtypes = get_dtypes(
            &PyArray_TimedeltaDType, &PyArray_StringDType);

    PyArrayMethod_Spec *TimedeltaToStringCastSpec = get_cast_spec(
        make_type2s_name(NPY_TIMEDELTA),
        NPY_SAFE_CASTING,
        static_cast<NPY_ARRAYMETHOD_FLAGS>(NPY_METH_NO_FLOATINGPOINT_ERRORS | NPY_METH_REQUIRES_PYAPI),
        td2s_dtypes,
        td2s_slots
    );

    PyArray_DTypeMeta **s2v_dtypes = get_dtypes(
            &PyArray_StringDType, &PyArray_VoidDType);

    PyArrayMethod_Spec *StringToVoidCastSpec = get_cast_spec(
        make_s2type_name(NPY_VOID),
        NPY_SAME_KIND_CASTING,
        fixed_width_flags,
        s2v_dtypes,
        s2v_slots
    );

    PyArray_DTypeMeta **v2s_dtypes = get_dtypes(
            &PyArray_VoidDType, &PyArray_StringDType);

    PyArrayMethod_Spec *VoidToStringCastSpec = get_cast_spec(
        make_type2s_name(NPY_VOID),
        NPY_SAME_KIND_CASTING,
        fixed_width_flags,
        v2s_dtypes,
        v2s_slots
    );

    PyArray_DTypeMeta **s2bytes_dtypes = get_dtypes(
            &PyArray_StringDType, &PyArray_BytesDType);

    PyArrayMethod_Spec *StringToBytesCastSpec = get_cast_spec(
        make_s2type_name(NPY_STRING),
        NPY_SAME_KIND_CASTING,
        fixed_width_flags,
        s2bytes_dtypes,
        s2bytes_slots
    );

    PyArray_DTypeMeta **bytes2s_dtypes = get_dtypes(
            &PyArray_BytesDType, &PyArray_StringDType);

    PyArrayMethod_Spec *BytesToStringCastSpec = get_cast_spec(
        make_type2s_name(NPY_STRING),
        NPY_SAFE_CASTING,
        fixed_width_flags,
        bytes2s_dtypes,
        bytes2s_slots
    );

    PyArrayMethod_Spec **casts = (PyArrayMethod_Spec **)PyMem_Malloc(
        (num_casts + 1) * sizeof(PyArrayMethod_Spec *)
    );
    if (casts == NULL) {
        return reinterpret_cast<PyArrayMethod_Spec **>(PyErr_NoMemory());
    }

    int cast_i = 0;

    casts[cast_i++] = ThisToThisCastSpec;
    casts[cast_i++] = UnicodeToStringCastSpec;
    casts[cast_i++] = StringToUnicodeCastSpec;
    casts[cast_i++] = StringToBoolCastSpec;
    casts[cast_i++] = BoolToStringCastSpec;

    casts[cast_i++] = getStringToIntCastSpec<npy_int8,  npy_longlong, NPY_INT8>();
    casts[cast_i++] = getStringToIntCastSpec<npy_int16, npy_longlong, NPY_INT16>();
    casts[cast_i++] = getStringToIntCastSpec<npy_int32, npy_longlong, NPY_INT32>();
    casts[cast_i++] = getStringToIntCastSpec<npy_int64, npy_longlong, NPY_INT64>();
    casts[cast_i++] = getIntToStringCastSpec<npy_int8,  long long, NPY_INT8>();
    casts[cast_i++] = getIntToStringCastSpec<npy_int16, long long, NPY_INT16>();
    casts[cast_i++] = getIntToStringCastSpec<npy_int32, long long, NPY_INT32>();
    casts[cast_i++] = getIntToStringCastSpec<npy_int64, long long, NPY_INT64>();

    casts[cast_i++] = getStringToIntCastSpec<npy_uint8,  npy_ulonglong, NPY_UINT8>();
    casts[cast_i++] = getStringToIntCastSpec<npy_uint16, npy_ulonglong, NPY_UINT16>();
    casts[cast_i++] = getStringToIntCastSpec<npy_uint32, npy_ulonglong, NPY_UINT32>();
    casts[cast_i++] = getStringToIntCastSpec<npy_uint64, npy_ulonglong, NPY_UINT64>();
    casts[cast_i++] = getIntToStringCastSpec<npy_uint8,  unsigned long long, NPY_UINT8>();
    casts[cast_i++] = getIntToStringCastSpec<npy_uint16, unsigned long long, NPY_UINT16>();
    casts[cast_i++] = getIntToStringCastSpec<npy_uint32, unsigned long long, NPY_UINT32>();
    casts[cast_i++] = getIntToStringCastSpec<npy_uint64, unsigned long long, NPY_UINT64>();

#if NPY_SIZEOF_BYTE == NPY_SIZEOF_SHORT
    casts[cast_i++] = getStringToIntCastSpec<npy_byte,  npy_longlong,  NPY_BYTE>();
    casts[cast_i++] = getStringToIntCastSpec<npy_ubyte, npy_ulonglong, NPY_UBYTE>();
    casts[cast_i++] = getIntToStringCastSpec<npy_byte,  long long,          NPY_BYTE>();
    casts[cast_i++] = getIntToStringCastSpec<npy_ubyte, unsigned long long, NPY_UBYTE>();
#endif
#if NPY_SIZEOF_SHORT == NPY_SIZEOF_INT
    casts[cast_i++] = getStringToIntCastSpec<npy_short,  npy_longlong,  NPY_SHORT>();
    casts[cast_i++] = getStringToIntCastSpec<npy_ushort, npy_ulonglong, NPY_USHORT>();
    casts[cast_i++] = getIntToStringCastSpec<npy_short,  long long,          NPY_SHORT>();
    casts[cast_i++] = getIntToStringCastSpec<npy_ushort, unsigned long long, NPY_USHORT>();
#endif
#if NPY_SIZEOF_INT == NPY_SIZEOF_LONG
    casts[cast_i++] = getStringToIntCastSpec<npy_int,  npy_longlong,  NPY_INT>();
    casts[cast_i++] = getStringToIntCastSpec<npy_uint, npy_ulonglong, NPY_UINT>();
    casts[cast_i++] = getIntToStringCastSpec<npy_int,  long long,          NPY_INT>();
    casts[cast_i++] = getIntToStringCastSpec<npy_uint, unsigned long long, NPY_UINT>();
#endif
#if NPY_SIZEOF_LONGLONG == NPY_SIZEOF_LONG
    casts[cast_i++] = getStringToIntCastSpec<npy_longlong, npy_longlong,  NPY_LONGLONG>();
    casts[cast_i++] = getStringToIntCastSpec<npy_longlong, npy_ulonglong, NPY_ULONGLONG>();
    casts[cast_i++] = getIntToStringCastSpec<npy_longlong, long long,          NPY_LONGLONG>();
    casts[cast_i++] = getIntToStringCastSpec<npy_longlong, unsigned long long, NPY_ULONGLONG>();
#endif

    casts[cast_i++] = getStringToFloatCastSpec<npy_float16, NPY_HALF,  is_inf<npy_half, npy_half_isinf>, is_inf<double>, npy_double_to_half>();
    casts[cast_i++] = getStringToFloatCastSpec<npy_float32, NPY_FLOAT, is_inf<npy_float32>, is_inf<double>, to_float<npy_float32>>();
    casts[cast_i++] = getFloatToStringCastSpec<npy_float16, NPY_HALF>();
    casts[cast_i++] = getFloatToStringCastSpec<npy_float32, NPY_FLOAT>();

    // Special handling for f64 and longdouble types because they don't fit in a PyFloat
    casts[cast_i++] = getStringToFloatCastSpec<npy_float64,    NPY_DOUBLE>();
    casts[cast_i++] = getFloatToStringCastSpec<npy_float64,    NPY_DOUBLE>();

    // TODO: this is incorrect. The longdouble to unicode cast is also broken in
    // the same way. To fix this we'd need an ldtoa implementation in NumPy. It's
    // not in the standard library. Another option would be to use `snprintf` but we'd
    // need to somehow pre-calculate the size of the result string.
    //
    // TODO: Add a concrete implementation to properly handle 80-bit long doubles on Linux.
    casts[cast_i++] = getStringToFloatCastSpec<npy_longdouble, NPY_LONGDOUBLE, nullptr, nullptr, nullptr, static_cast<NPY_ARRAYMETHOD_FLAGS>(NPY_METH_NO_FLOATINGPOINT_ERRORS | NPY_METH_REQUIRES_PYAPI)>();
    casts[cast_i++] = getFloatToStringCastSpec<npy_longdouble, NPY_LONGDOUBLE, static_cast<NPY_ARRAYMETHOD_FLAGS>(NPY_METH_NO_FLOATINGPOINT_ERRORS | NPY_METH_REQUIRES_PYAPI)>();

    casts[cast_i++] = getStringToComplexCastSpec<npy_cfloat,      npy_float,      NPY_CFLOAT,      npy_csetrealf, npy_csetimagf>();
    casts[cast_i++] = getStringToComplexCastSpec<npy_cdouble,     npy_double,     NPY_CDOUBLE,     npy_csetreal,  npy_csetimag>();
    casts[cast_i++] = getStringToComplexCastSpec<npy_clongdouble, npy_longdouble, NPY_CLONGDOUBLE, npy_csetreall, npy_csetimagl>();
    casts[cast_i++] = getFloatToStringCastSpec<npy_cfloat,      NPY_CFLOAT>();
    casts[cast_i++] = getFloatToStringCastSpec<npy_cdouble,     NPY_CDOUBLE>();
    casts[cast_i++] = getFloatToStringCastSpec<npy_clongdouble, NPY_CLONGDOUBLE>();

    casts[cast_i++] = StringToDatetimeCastSpec;
    casts[cast_i++] = DatetimeToStringCastSpec;
    casts[cast_i++] = StringToTimedeltaCastSpec;
    casts[cast_i++] = TimedeltaToStringCastSpec;
    casts[cast_i++] = StringToVoidCastSpec;
    casts[cast_i++] = VoidToStringCastSpec;
    casts[cast_i++] = StringToBytesCastSpec;
    casts[cast_i++] = BytesToStringCastSpec;
    casts[cast_i++] = NULL;

    // Check that every cast spec is valid
    if (PyErr_Occurred() != NULL) {
        return NULL;
    }
    for (int i = 0; i<num_casts; i++) {
        assert(casts[i] != NULL);
    }

    assert(casts[num_casts] == NULL);
    assert(cast_i == num_casts + 1);

    return casts;
}
