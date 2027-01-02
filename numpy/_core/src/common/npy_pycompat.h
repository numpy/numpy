#ifndef NUMPY_CORE_SRC_COMMON_NPY_PYCOMPAT_H_
#define NUMPY_CORE_SRC_COMMON_NPY_PYCOMPAT_H_

#include "numpy/npy_3kcompat.h"
#include "pythoncapi-compat/pythoncapi_compat.h"

#ifdef Py_LIMITED_API
/* Checked functions in place of the macros missing from the Limited API. */
#define PyTuple_GET_SIZE(op) PyTuple_Size(op)
#define PyTuple_GET_ITEM(op, i) PyTuple_GetItem(op, i)
#define PyTuple_SET_ITEM(op, i, v) PyTuple_SetItem(op, i, v)
#define PyList_GET_SIZE(op) PyList_Size(op)
#define PyList_GET_ITEM(op, i) PyList_GetItem(op, i) // noqa: borrowed-ref OK
#define PyList_SET_ITEM(op, i, v) PyList_SetItem(op, i, v)
/* Python.h defines these before 3.14 */
#ifndef PySequence_Fast_GET_SIZE
#define PySequence_Fast_GET_SIZE(o)                                     \
    (PyList_Check(o) ? PyList_GET_SIZE(o) : PyTuple_GET_SIZE(o))
#define PySequence_Fast_GET_ITEM(o, i)                                  \
    (PyList_Check(o) ?                                                  \
     PyList_GET_ITEM(o, i) : PyTuple_GET_ITEM(o, i)) // noqa: borrowed-ref OK
#endif
#define PyBytes_AS_STRING(op) PyBytes_AsString(op)
#define PyBytes_GET_SIZE(op) PyBytes_Size(op)
#define PyFloat_AS_DOUBLE(op) PyFloat_AsDouble(op)
#define PyDict_GET_SIZE(op) PyDict_Size(op)

/*
 * No-ops with the GIL, as CPython defines them. From 3.15 the Limited API
 * versions call functions that are not in the stable ABI before 3.15.
 */
#ifndef Py_GIL_DISABLED
#undef Py_BEGIN_CRITICAL_SECTION
#undef Py_END_CRITICAL_SECTION
#define Py_BEGIN_CRITICAL_SECTION(op) {
#define Py_END_CRITICAL_SECTION() }
#endif
#endif  /* Py_LIMITED_API */

/*
 * Move a reference between aligned slots. A finalizer must see the new
 * destination and the cleared source when the old destination is released.
 * Use Py_XMOVEREF if CPython adopts it
 * (https://github.com/python/cpython/issues/163341).
 */
static inline void
npy_xmoveref(PyObject **dst, PyObject **src)
{
    PyObject *old = *dst;
    *dst = *src;
    *src = NULL;
    Py_XDECREF(old);
}

/* Like Py_XSETREF, but the destination slot may be unaligned. Steals *ref.* */
static inline void
npy_xsetref_unaligned(void *dst, PyObject *ref)
{
    PyObject *old;
    memcpy(&old, dst, sizeof(old));
    memcpy(dst, &ref, sizeof(ref));
    Py_XDECREF(old);
}

/* Copy a reference between possibly unaligned slots, retaining the source. */
static inline void
npy_xcopyref_unaligned(void *dst, const void *src)
{
    PyObject *ref;
    memcpy(&ref, src, sizeof(ref));
    npy_xsetref_unaligned(dst, Py_XNewRef(ref));
}

#define Npy_HashDouble _Py_HashDouble

#ifdef Py_GIL_DISABLED
// Specialized version of critical section locking to safely use
// PySequence_Fast APIs without the GIL. For performance, the argument *to*
// PySequence_Fast() is provided to the macro, not the *result* of
// PySequence_Fast(), which would require an extra test to determine if the
// lock must be acquired.
//
// These are tweaked versions of macros defined in CPython in
// pycore_critical_section.h, originally added in CPython commit baf347d91643.
// They should behave identically to the versions in CPython. Once the
// macros are expanded, the only difference relative to those versions is the
// use of public C API symbols that are equivalent to the ones used in the
// corresponding CPython definitions.
#define NPY_BEGIN_CRITICAL_SECTION_SEQUENCE_FAST(original)              \
    {                                                                   \
        PyObject *_orig_seq = (PyObject *)(original);                   \
        const int _should_lock_cs =                                     \
                PyList_CheckExact(_orig_seq);                           \
        PyCriticalSection _cs_fast;                                     \
        if (_should_lock_cs) {                                          \
            PyCriticalSection_Begin(&_cs_fast, _orig_seq);              \
        }
#define NPY_END_CRITICAL_SECTION_SEQUENCE_FAST()                        \
        if (_should_lock_cs) {                                          \
            PyCriticalSection_End(&_cs_fast);                           \
        }                                                               \
    }
#else
#define NPY_BEGIN_CRITICAL_SECTION_SEQUENCE_FAST(original) { do { (void)(original); } while (0)
#define NPY_END_CRITICAL_SECTION_SEQUENCE_FAST() }
#endif


#endif  /* NUMPY_CORE_SRC_COMMON_NPY_PYCOMPAT_H_ */
