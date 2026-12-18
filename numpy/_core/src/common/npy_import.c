#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE

#include "numpy/ndarraytypes.h"
#include "npy_import.h"
#include "npy_pycompat.h"
#include "npy_atomic_helpers.h"
#include <string.h>


/*! \brief Import a Python object from an entry point string.

 * The name should be of the form "(module ':')? (object '.')* attr".
 * If no module is present, it is assumed to be "numpy".
 * On error, returns NULL.
 */
NPY_NO_EXPORT PyObject*
npy_import_entry_point(const char *entry_point) {
    PyObject *result;
    const char *item;

    const char *colon = strchr(entry_point, ':');
    if (colon) { // there is a module.
        result = PyUnicode_FromStringAndSize(entry_point, colon - entry_point);
        if (result != NULL) {
            Py_SETREF(result, PyImport_Import(result));
        }
        item = colon + 1;
    }
    else {
        result = PyImport_ImportModule("numpy");
        item = entry_point;
    }

    const char *dot = item - 1;
    while (result != NULL && dot != NULL) {
        item = dot + 1;
        dot = strchr(item, '.');
        PyObject *string = PyUnicode_FromStringAndSize(
            item, dot ? dot - item : strlen(item));
        if (string == NULL) {
            Py_DECREF(result);
            return NULL;
        }
        Py_SETREF(result, PyObject_GetAttr(result, string));
        Py_DECREF(string);
    }
    return result;
}


NPY_NO_EXPORT int
npy_cache_import_runtime(const char *module, const char *attr, PyObject **obj) {
    if (!NPY_ATOMIC_LOAD_PTR_ACQUIRE(*obj)) {
        PyObject* value = npy_import(module, attr);
        if (value == NULL) {
            return -1;
        }
        if (npy_publish_once(obj, value) != NULL) {
            Py_DECREF(value);
        }
    }
    return 0;
}
