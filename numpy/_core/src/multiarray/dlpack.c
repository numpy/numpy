#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "dlpack/dlpack.h"
#include "numpy/arrayobject.h"
#include "scalartypes.h"
#include "npy_pycompat.h"
#include "npy_argparse.h"
#include "npy_dlpack.h"
#include "npy_static_data.h"
#include "module_state.h"
#include "common.h"
#include "conversion_utils.h"
#include "descriptor.h"


/*
 * Find user-registered DLPack dtype mapping (1 if found, -1 on error).
 */
static int
dlpack_export_registry_lookup(PyArray_Descr *dtype,
        uint8_t *out_code, uint8_t *out_bits)
{
    PyObject *val = NULL;
    int gres = PyDict_GetItemRef(
            _npy_module_state->static_pydata.dlpack_export_registry,
            (PyObject *)dtype,
            &val);
    if (gres <= 0) {
        return gres;
    }
    if (!PyTuple_Check(val) || PyTuple_GET_SIZE(val) != 2) {
        PyErr_SetString(PyExc_RuntimeError,
                "internal: dlpack export_registry values must be length-2 tuples");
        Py_DECREF(val);
        return -1;
    }
    long c = PyLong_AsLong(PyTuple_GET_ITEM(val, 0));
    if (error_converting(c)) {
        Py_DECREF(val);
        return -1;
    }
    long b = PyLong_AsLong(PyTuple_GET_ITEM(val, 1));
    if (error_converting(b)) {
        Py_DECREF(val);
        return -1;
    }
    *out_code = (uint8_t)c;
    *out_bits = (uint8_t)b;
    Py_DECREF(val);
    return 1;
}


/*
 * Return a registered dtype or raise an error if none is found.
 */
static PyArray_Descr *
dlpack_dtype_registry_lookup(uint8_t code, uint8_t bits)
{
    npy_intp key_vals[2] = {code, bits};
    PyObject *key = PyArray_IntTupleFromIntp(2, key_vals);
    if (key == NULL) {
        return NULL;
    }
    PyObject *reg_val = NULL;
    int gres = PyDict_GetItemRef(
            _npy_module_state->static_pydata.dlpack_dtype_registry, key, &reg_val);
    Py_DECREF(key);
    if (gres < 0) {
        return NULL;
    }
    if (gres == 0) {
        PyErr_SetString(PyExc_BufferError,
                "Unsupported dtype in DLTensor.");
        return NULL;
    }
    if (!PyArray_DescrCheck(reg_val)) {
        Py_DECREF(reg_val);
        PyErr_SetString(PyExc_TypeError,
                "from_dlpack(): DLPack dtype registry must only contain "
                "numpy.dtype instances; see numpy.dtypes.register_dlpack_dtype.");
        return NULL;
    }
    return (PyArray_Descr *)reg_val;
}


/*
 * Deleter for a NumPy exported dlpack DLManagedTensor(Versioned).
 */
static void
array_dlpack_deleter(DLManagedTensorVersioned *self)
{
    /*
     * Leak the pyobj if not initialized.  This can happen if we are running
     * exit handlers that are destructing c++ objects with residual (owned)
     * PyObjects stored in them after the Python runtime has already been
     * terminated.
     */
    if (!Py_IsInitialized()) {
        return;
    }

    PyGILState_STATE state = PyGILState_Ensure();

    PyObject *array = self->manager_ctx;
    // This will also free the shape and strides as it's one allocation.
    PyMem_Free(self);
    Py_XDECREF(array);

    PyGILState_Release(state);
}

/* TODO: Basically same as above until dlpack v0 is removed: */
static void
array_dlpack_deleter_unversioned(DLManagedTensor *self)
{
    if (!Py_IsInitialized()) {
        return;
    }

    PyGILState_STATE state = PyGILState_Ensure();

    PyArrayObject *array = (PyArrayObject *)self->manager_ctx;
    PyMem_Free(self);
    Py_XDECREF(array);

    PyGILState_Release(state);
}

/*
 * Deleter for a DLPack capsule wrapping a DLManagedTensor(Versioned).
 *
 * This is exactly as mandated by dlpack
 */
static void
dlpack_capsule_deleter(PyObject *self) {
    if (PyCapsule_IsValid(self, NPY_DLPACK_VERSIONED_USED_CAPSULE_NAME)) {
        return;
    }

    DLManagedTensorVersioned *managed =
        (DLManagedTensorVersioned *)PyCapsule_GetPointer(
            self, NPY_DLPACK_VERSIONED_CAPSULE_NAME);
    if (managed == NULL) {
        PyErr_WriteUnraisable(NULL);
        return;
    }
    /*
     * The spec says the deleter can be NULL if there is no way for the caller
     * to provide a reasonable destructor.
     */
    if (managed->deleter) {
        managed->deleter(managed);
    }
}

/* TODO: Basically same as above until dlpack v0 is removed: */
static void
dlpack_capsule_deleter_unversioned(PyObject *self) {
    if (PyCapsule_IsValid(self, NPY_DLPACK_USED_CAPSULE_NAME)) {
        return;
    }

    DLManagedTensor *managed =
        (DLManagedTensor *)PyCapsule_GetPointer(self, NPY_DLPACK_CAPSULE_NAME);
    if (managed == NULL) {
        PyErr_WriteUnraisable(NULL);
        return;
    }

    if (managed->deleter) {
        managed->deleter(managed);
    }
}


/*
 * Deleter for the capsule used as a `base` in `from_dlpack`.
 *
 * This is almost identical to the above used internally as the base for our array
 * so that we can consume (rename) the original capsule.
 */
static void
array_dlpack_internal_capsule_deleter(PyObject *self)
{
    DLManagedTensorVersioned *managed =
        (DLManagedTensorVersioned *)PyCapsule_GetPointer(
            self, NPY_DLPACK_VERSIONED_INTERNAL_CAPSULE_NAME);
    if (managed == NULL) {
        PyErr_WriteUnraisable(NULL);
        return;
    }
    /*
     *  the spec says the deleter can be NULL if there is no way for the caller
     * to provide a reasonable destructor.
     */
    if (managed->deleter) {
        managed->deleter(managed);
        /* TODO: is the deleter allowed to set a python exception? */
        assert(!PyErr_Occurred());
    }
}

/* TODO: Basically same as above until dlpack v0 is removed: */
static void
array_dlpack_internal_capsule_deleter_unversioned(PyObject *self)
{
    DLManagedTensor *managed =
        (DLManagedTensor *)PyCapsule_GetPointer(
            self, NPY_DLPACK_INTERNAL_CAPSULE_NAME);
    if (managed == NULL) {
        PyErr_WriteUnraisable(NULL);
        return;
    }

    if (managed->deleter) {
        managed->deleter(managed);
        assert(!PyErr_Occurred());
    }
}


// This function cannot return NULL, but it can fail,
// So call PyErr_Occurred to check if it failed after
// calling it.
static DLDevice
array_get_dl_device(PyArrayObject *self) {
    DLDevice ret;
    ret.device_type = kDLCPU;
    ret.device_id = 0;
    PyObject *base = PyArray_BASE(self);

    // walk the bases (see gh-20340)
    while (base != NULL && PyArray_Check(base)) {
        base = PyArray_BASE((PyArrayObject *)base);
    }

    // The outer if is due to the fact that NumPy arrays are on the CPU
    // by default (if not created from DLPack).
    if (PyCapsule_IsValid(base, NPY_DLPACK_INTERNAL_CAPSULE_NAME)) {
        DLManagedTensor *managed = (DLManagedTensor *)PyCapsule_GetPointer(
                base, NPY_DLPACK_INTERNAL_CAPSULE_NAME);
        if (managed == NULL) {
            return ret;
        }
        return managed->dl_tensor.device;
    }
    else if (PyCapsule_IsValid(base, NPY_DLPACK_VERSIONED_INTERNAL_CAPSULE_NAME)) {
        DLManagedTensorVersioned *managed = (DLManagedTensorVersioned *)PyCapsule_GetPointer(
                base, NPY_DLPACK_VERSIONED_INTERNAL_CAPSULE_NAME);
        if (managed == NULL) {
            return ret;
        }
        return managed->dl_tensor.device;
    }
    return ret;
}


/*
 * Fill the dl_tensor struct from array or scalar details.
 * This struct could be versioned, but as of now is not.
 */
static int
fill_dl_tensor_information(
    DLTensor *dl_tensor, DLDevice *result_device,
    npy_intp itemsize, int ndim, npy_intp *strides, npy_intp *shape,
    PyArray_Descr *dtype, void *data)
{
    DLDataType managed_dtype;

    if (PyDataType_ISBYTESWAPPED(dtype)) {
        PyErr_SetString(PyExc_BufferError,
                "DLPack only supports native byte order.");
            return -1;
    }

    managed_dtype.bits = 8 * itemsize;
    managed_dtype.lanes = 1;

    if (PyDataType_ISBOOL(dtype)) {
        managed_dtype.code = kDLBool;
    }
    else if (PyDataType_ISSIGNED(dtype)) {
        managed_dtype.code = kDLInt;
    }
    else if (PyDataType_ISUNSIGNED(dtype)) {
        managed_dtype.code = kDLUInt;
    }
    else if (PyDataType_TYPENUM(dtype) == NPY_BFLOAT16) {
        managed_dtype.code = kDLBfloat;
    }
    else if (PyDataType_ISFLOAT(dtype)) {
        // We can't be sure that the dtype is
        // IEEE or padded.
        if (itemsize > 8) {
            PyErr_SetString(PyExc_BufferError,
                    "DLPack only supports IEEE floating point types "
                    "without padding (longdouble typically is not IEEE).");
            return -1;
        }
        managed_dtype.code = kDLFloat;
    }
    else if (PyDataType_ISCOMPLEX(dtype)) {
        // We can't be sure that the dtype is
        // IEEE or padded.
        if (itemsize > 16) {
            PyErr_SetString(PyExc_BufferError,
                    "DLPack only supports IEEE floating point types "
                    "without padding (longdouble typically is not IEEE).");
            return -1;
        }
        managed_dtype.code = kDLComplex;
    }
    else {
        int reg_res = dlpack_export_registry_lookup(dtype,
                &managed_dtype.code, &managed_dtype.bits);
        if (reg_res < 0) {
            return -1;
        }
        if (!reg_res) {
            PyErr_SetString(PyExc_BufferError,
                    "DLPack only supports signed/unsigned integers, float "
                    "and complex dtypes (or dtypes registered by third-party "
                    "packages).");
            return -1;
        }
    }

    /*
     * Note: the `dlpack.h` header suggests/standardizes that `data` must be
     * 256-byte aligned.  We ignore this intentionally, because `__dlpack__`
     * standardizes that `byte_offset` must be 0 (for now) to not break pytorch:
     * https://github.com/data-apis/array-api/issues/293#issuecomment-964111413
     *
     * We further assume that exporting fully unaligned data is OK even without
     * `byte_offset` since the standard does not reject it.
     * Presumably, pytorch will support importing `byte_offset != 0` and NumPy
     * can choose to use it starting about 2023.  At that point, it may be
     * that NumPy MUST use `byte_offset` to adhere to the standard (as
     * specified in the header)!
     */
    dl_tensor->data = data;
    dl_tensor->byte_offset = 0;
    dl_tensor->device = *result_device;
    dl_tensor->dtype = managed_dtype;

    for (int i = 0; i < ndim; ++i) {
        dl_tensor->shape[i] = shape[i];
        // Strides in DLPack are items; in NumPy are bytes.
        dl_tensor->strides[i] = strides[i] / itemsize;
    }
    dl_tensor->ndim = ndim;

    return 0;
}


/*
 * Fill the dl_tensor struct from a `self` array.
 */
static int
fill_dl_tensor_information_from_array(
    DLTensor *dl_tensor, PyArrayObject *self, DLDevice *result_device)
{
    npy_intp itemsize = PyArray_ITEMSIZE(self);
    int ndim = PyArray_NDIM(self);
    npy_intp *strides = PyArray_STRIDES(self);
    npy_intp *shape = PyArray_SHAPE(self);

    if (!PyArray_IS_C_CONTIGUOUS(self) && PyArray_SIZE(self) != 1) {
        for (int i = 0; i < ndim; ++i) {
            if (shape[i] != 1 && strides[i] % itemsize != 0) {
                PyErr_SetString(PyExc_BufferError,
                        "DLPack only supports strides which are a multiple of "
                        "itemsize.");
                return -1;
            }
        }
    }

    PyArray_Descr *dtype = PyArray_DESCR(self);
    void *data = PyArray_DATA(self);

    return fill_dl_tensor_information(dl_tensor, result_device,
            itemsize, ndim, strides, shape, dtype, data);
}


/*
 * Fill the dl_tensor struct from a `self` scalar.
 */
static int
fill_dl_tensor_information_from_scalar(
    DLTensor *dl_tensor, PyObject *self, DLDevice *result_device)
{
    PyArray_Descr *dtype = PyArray_DescrFromScalar(self);
    if (dtype == NULL) {
        return -1;
    }

    void *data = scalar_value(self, dtype);
    if (data == NULL) {
        Py_DECREF(dtype);
        return -1;
    }

    int ret = fill_dl_tensor_information(dl_tensor, result_device,
        dtype->elsize, 0, NULL, NULL, dtype, data);
    Py_DECREF(dtype);
    return ret;
}


static PyObject *
create_dlpack_capsule(PyObject *scalar, PyArrayObject *array,
    int versioned, DLDevice *result_device, int copied)
{
    int ndim = array == NULL ? 0 : PyArray_NDIM(array);
    PyObject *self = array == NULL ? scalar : (PyObject *)array;

    /* Scalars are exported read-only, which only versioned capsules can signal. */
    assert(array != NULL || versioned);

    /*
     * We align shape and strides at the end but need to align them, offset
     * gives the offset of the shape (and strides) including the struct size.
     */
    size_t align = sizeof(int64_t);
    size_t struct_size = (
        versioned ? sizeof(DLManagedTensorVersioned) : sizeof(DLManagedTensor));

    size_t offset = (struct_size + align - 1) / align * align;
    void *ptr = PyMem_Malloc(offset + (sizeof(int64_t) * ndim * 2));
    if (ptr == NULL) {
        PyErr_NoMemory();
        return NULL;
    }

    DLTensor *dl_tensor;
    PyCapsule_Destructor capsule_deleter;
    const char *capsule_name;

    if (versioned) {
        DLManagedTensorVersioned *managed = (DLManagedTensorVersioned *)ptr;
        capsule_name = NPY_DLPACK_VERSIONED_CAPSULE_NAME;
        capsule_deleter = (PyCapsule_Destructor)dlpack_capsule_deleter;
        managed->deleter = array_dlpack_deleter;
        managed->manager_ctx = self;

        dl_tensor = &managed->dl_tensor;

        /* The versioned tensor has additional fields that we need to set */
        managed->version.major = 1;
        managed->version.minor = 0;

        managed->flags = 0;
        if (array != NULL) {
            if (!PyArray_CHKFLAGS(array, NPY_ARRAY_WRITEABLE)) {
                managed->flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
            }
            if (copied) {
                managed->flags |= DLPACK_FLAG_BITMASK_IS_COPIED;
            }
        }
        else {
            managed->flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
        }
    }
    else {
        DLManagedTensor *managed = (DLManagedTensor *)ptr;
        capsule_name = NPY_DLPACK_CAPSULE_NAME;
        capsule_deleter = (PyCapsule_Destructor)dlpack_capsule_deleter_unversioned;
        managed->deleter = array_dlpack_deleter_unversioned;
        managed->manager_ctx = self;

        dl_tensor = &managed->dl_tensor;
    }

    dl_tensor->shape = (ndim > 0) ? (int64_t *)((char *)ptr + offset) : NULL;
    dl_tensor->strides = (ndim > 0) ? dl_tensor->shape + ndim : NULL;

    int ret;
    if (array == NULL) {
        ret = fill_dl_tensor_information_from_scalar(dl_tensor,
            scalar, result_device);
    }
    else {
        ret = fill_dl_tensor_information_from_array(dl_tensor,
            array, result_device);
    }
    if (ret < 0) {
        PyMem_Free(ptr);
        return NULL;
    }

    PyObject *capsule = PyCapsule_New(ptr, capsule_name, capsule_deleter);
    if (capsule == NULL) {
        PyMem_Free(ptr);
        return NULL;
    }

    // the capsule holds a reference
    Py_INCREF(self);

    return capsule;
}


static int
device_converter(PyObject *obj, DLDevice *result_device)
{
    int type, id;
    if (obj == Py_None) {
        return NPY_SUCCEED;
    }
    if (!PyTuple_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "dl_device must be a tuple");
        return NPY_FAIL;
    }
    if (!PyArg_ParseTuple(obj, "ii", &type, &id)) {
        return NPY_FAIL;
    }
    /* We can honor the request if matches the existing one or is CPU */
    if (type == result_device->device_type && id == result_device->device_id) {
        return NPY_SUCCEED;
    }
    if (type == kDLCPU && id == 0) {
        result_device->device_type = type;
        result_device->device_id = id;
        return NPY_SUCCEED;
    }

    /* Must be a BufferError */
    PyErr_SetString(PyExc_BufferError, "unsupported device requested");
    return NPY_FAIL;
}


NPY_NO_EXPORT PyObject *
array_dlpack(PyArrayObject *self,
        PyObject *const *args, Py_ssize_t len_args, PyObject *kwnames)
{
    PyObject *stream = Py_None;
    PyObject *max_version = Py_None;
    NPY_COPYMODE copy_mode = NPY_COPY_IF_NEEDED;
    long major_version = 0;
    /* We allow the user to request a result device in principle. */
    DLDevice result_device = array_get_dl_device(self);
    if (PyErr_Occurred()) {
        return NULL;
    }

    NPY_PREPARE_ARGPARSER;
    if (npy_parse_arguments("__dlpack__", args, len_args, kwnames,
            {"$stream", NULL, &stream},
            {"$max_version", NULL, &max_version},
            {"$dl_device", &device_converter, &result_device},
            {"$copy", &PyArray_CopyConverter, &copy_mode}) < 0) {
        return NULL;
    }

    if (max_version != Py_None) {
        if (!PyTuple_Check(max_version) || PyTuple_GET_SIZE(max_version) != 2) {
            PyErr_SetString(PyExc_TypeError,
                    "max_version must be None or a tuple with two elements.");
            return NULL;
        }
        major_version = PyLong_AsLong(PyTuple_GET_ITEM(max_version, 0));
        if (major_version == -1 && PyErr_Occurred()) {
            return NULL;
        }
    }

    if (stream != Py_None) {
        PyErr_SetString(PyExc_ValueError,
                "NumPy only supports stream=None.");
        return NULL;
    }

    /* If the user requested a copy be made, honor that here already */
    if (copy_mode == NPY_COPY_ALWAYS) {
        /* TODO: It may be good to check ability to export dtype first. */
        self = (PyArrayObject *)PyArray_NewCopy(self, NPY_KEEPORDER);
        if (self == NULL) {
            return NULL;
        }
    }
    else {
        Py_INCREF(self);
    }

    if (major_version < 1 && !(PyArray_FLAGS(self) & NPY_ARRAY_WRITEABLE)) {
        PyErr_SetString(PyExc_BufferError,
            "Cannot export readonly array since signalling readonly "
            "is unsupported by DLPack (supported by newer DLPack version).");
        Py_DECREF(self);
        return NULL;
    }

    /*
     * TODO: The versioned and non-versioned structs of DLPack are very
     * similar but not ABI compatible so that the function called here requires
     * branching (templating didn't seem worthwhile).
     *
     * Version 0 support should be deprecated in NumPy 2.1 and the branches
     * can then be removed again.
     */
    PyObject *res = create_dlpack_capsule(
            NULL, self, major_version >= 1, &result_device,
            copy_mode == NPY_COPY_ALWAYS);
    Py_DECREF(self);

    return res;
}

NPY_NO_EXPORT PyObject *
array_dlpack_device(PyArrayObject *self, PyObject *NPY_UNUSED(args))
{
    DLDevice device = array_get_dl_device(self);
    if (PyErr_Occurred()) {
        return NULL;
    }
    return Py_BuildValue("ii", device.device_type, device.device_id);
}

NPY_NO_EXPORT PyObject *
gentype_dlpack(PyObject *self,
        PyObject *const *args, Py_ssize_t len_args, PyObject *kwnames)
{
    PyObject *stream = Py_None;
    PyObject *max_version = Py_None;
    NPY_COPYMODE copy_mode = NPY_COPY_IF_NEEDED;
    long major_version = 0;
    /* We allow the user to request a result device in principle. */
    DLDevice result_device = {kDLCPU, 0};

    NPY_PREPARE_ARGPARSER;
    if (npy_parse_arguments("__dlpack__", args, len_args, kwnames,
            {"$stream", NULL, &stream},
            {"$max_version", NULL, &max_version},
            {"$dl_device", &device_converter, &result_device},
            {"$copy", &PyArray_CopyConverter, &copy_mode}) < 0) {
        return NULL;
    }

    if (max_version != Py_None) {
        if (!PyTuple_Check(max_version) || PyTuple_GET_SIZE(max_version) != 2) {
            PyErr_SetString(PyExc_TypeError,
                    "max_version must be None or a tuple with two elements.");
            return NULL;
        }
        major_version = PyLong_AsLong(PyTuple_GET_ITEM(max_version, 0));
        if (major_version == -1 && PyErr_Occurred()) {
            return NULL;
        }
    }

    if (stream != Py_None) {
        PyErr_SetString(PyExc_ValueError,
                "NumPy only supports stream=None.");
        return NULL;
    }

    if ((copy_mode != NPY_COPY_NEVER && major_version < 1)
        || (copy_mode == NPY_COPY_ALWAYS)) {
        /* Export a fresh 0-d array that owns the copied data. */
        PyArrayObject *arr = (PyArrayObject *)PyArray_FromScalar(self, NULL);
        if (arr == NULL) {
            return NULL;
        }
        /* Ensure the array is not a view */
        assert(PyArray_BASE(arr) == NULL);

        PyObject *res = create_dlpack_capsule(
                NULL, arr, major_version >= 1, &result_device, 1);
        Py_DECREF(arr);
        return res;
    }

    if (major_version < 1) {
        PyErr_SetString(PyExc_BufferError,
            "Cannot export scalars since signalling readonly "
            "is unsupported by DLPack (supported by newer DLPack version). "
            "Consider using `copy=True` if possible.");
        return NULL;
    }

    return create_dlpack_capsule(
            self, NULL, major_version >= 1, &result_device, 0);
}

NPY_NO_EXPORT PyObject *
gentype_dlpack_device(PyObject *NPY_UNUSED(self), PyObject *NPY_UNUSED(args))
{
    return Py_BuildValue("ii", kDLCPU, 0);
}

NPY_NO_EXPORT PyObject *
from_dlpack(PyObject *self,
        PyObject *const *args, Py_ssize_t len_args, PyObject *kwnames)
{
    PyObject *obj, *copy = Py_None, *device = Py_None;
    NPY_PREPARE_ARGPARSER;
    if (npy_parse_arguments("from_dlpack", args, len_args, kwnames,
            {"obj", NULL, &obj},
            {"$copy", NULL, &copy},
            {"$device", NULL, &device}) < 0) {
        return NULL;
    }

    /*
     * Prepare arguments for the full call. We always forward copy and pass
     * our max_version. `device` is always passed as `None`, but if the user
     * provided a device, we will replace it with the "cpu": (1, 0).
     */
    multiarray_umath_state *state = get_module_state(self);
    PyObject *call_args[] = {obj, Py_None, copy, state->static_pydata.dl_max_version};
    Py_ssize_t nargsf = 1 | PY_VECTORCALL_ARGUMENTS_OFFSET;

    /* If device is passed it must be "cpu" and replace it with (1, 0) */
    if (device != Py_None) {
        /* test that device is actually CPU */
        NPY_DEVICE device_request = NPY_DEVICE_CPU;
        if (!PyArray_DeviceConverterOptional(device, &device_request)) {
            return NULL;
        }
        assert(device_request == NPY_DEVICE_CPU);
        call_args[1] = state->static_pydata.dl_cpu_device_tuple;
    }


    PyObject *dlpack_str = state->interned_str.__dlpack__;
    PyObject *capsule = PyObject_VectorcallMethod(
            dlpack_str, call_args, nargsf,
            state->static_pydata.dl_call_kwnames);
    if (capsule == NULL) {
        /*
         * TODO: This path should be deprecated in NumPy 2.1.  Once deprecated
         * the below code can be simplified w.r.t. to versioned/unversioned.
         *
         * We try without any arguments if both device and copy are None,
         * since the exporter may not support older versions of the protocol.
         */
        if (PyErr_ExceptionMatches(PyExc_TypeError)
                && device == Py_None && copy == Py_None) {
            /* max_version may be unsupported, try without kwargs */
            PyErr_Clear();
            capsule = PyObject_VectorcallMethod(
                dlpack_str, call_args, nargsf, NULL);
        }
        if (capsule == NULL) {
            return NULL;
        }
    }

    void *managed_ptr;
    DLTensor dl_tensor;
    int readonly;
    int versioned = PyCapsule_IsValid(capsule, NPY_DLPACK_VERSIONED_CAPSULE_NAME);
    if (versioned) {
        managed_ptr = PyCapsule_GetPointer(capsule, NPY_DLPACK_VERSIONED_CAPSULE_NAME);
        DLManagedTensorVersioned *managed = (DLManagedTensorVersioned *)managed_ptr;
        if (managed == NULL) {
            Py_DECREF(capsule);
            return NULL;
        }

        if (managed->version.major > 1) {
            PyErr_SetString(PyExc_BufferError,
                "from_dlpack(): the exported DLPack major version is too "
                "high to be imported by this version of NumPy.");
            Py_DECREF(capsule);
            return NULL;
        }

        dl_tensor = managed->dl_tensor;
        readonly = (managed->flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0;
    }
    else {
        managed_ptr = PyCapsule_GetPointer(capsule, NPY_DLPACK_CAPSULE_NAME);
        DLManagedTensor *managed = (DLManagedTensor *)managed_ptr;
        if (managed == NULL) {
            Py_DECREF(capsule);
            return NULL;
        }
        dl_tensor = managed->dl_tensor;
        readonly = 1;
    }

    const int ndim = dl_tensor.ndim;
    if (ndim > NPY_MAXDIMS) {
        PyErr_SetString(PyExc_BufferError,
                "maxdims of DLPack tensor is higher than the supported "
                "maxdims.");
        Py_DECREF(capsule);
        return NULL;
    }

    DLDeviceType device_type = dl_tensor.device.device_type;
    if (device_type != kDLCPU &&
            device_type != kDLCUDAHost &&
            device_type != kDLROCMHost &&
            device_type != kDLCUDAManaged) {
        PyErr_SetString(PyExc_BufferError,
                "Unsupported device in DLTensor.");
        Py_DECREF(capsule);
        return NULL;
    }

    if (dl_tensor.dtype.lanes != 1) {
        PyErr_SetString(PyExc_BufferError,
                "Unsupported lanes in DLTensor dtype.");
        Py_DECREF(capsule);
        return NULL;
    }

    int typenum = -1;
    const uint8_t bits = dl_tensor.dtype.bits;
    switch (dl_tensor.dtype.code) {
    case kDLBool:
        if (bits == 8) {
            typenum = NPY_BOOL;
        }
        break;
    case kDLInt:
        switch (bits)
        {
            case 8: typenum = NPY_INT8; break;
            case 16: typenum = NPY_INT16; break;
            case 32: typenum = NPY_INT32; break;
            case 64: typenum = NPY_INT64; break;
        }
        break;
    case kDLUInt:
        switch (bits)
        {
            case 8: typenum = NPY_UINT8; break;
            case 16: typenum = NPY_UINT16; break;
            case 32: typenum = NPY_UINT32; break;
            case 64: typenum = NPY_UINT64; break;
        }
        break;
    case kDLFloat:
        switch (bits)
        {
            case 16: typenum = NPY_FLOAT16; break;
            case 32: typenum = NPY_FLOAT32; break;
            case 64: typenum = NPY_FLOAT64; break;
        }
        break;
    case kDLComplex:
        switch (bits)
        {
            case 64: typenum = NPY_COMPLEX64; break;
            case 128: typenum = NPY_COMPLEX128; break;
        }
        break;
    }

    PyArray_Descr *descr = NULL;
    if (typenum != -1) {
        descr = PyArray_DescrFromType(typenum);
        if (descr == NULL) {
            Py_DECREF(capsule);
            return NULL;
        }
    }
    else {
        /* Check registry first so third-party dtypes (e.g. ml_dtypes) can override kDLBfloat -> fallback to native bfloat16. */
        descr = dlpack_dtype_registry_lookup(
                (uint8_t)dl_tensor.dtype.code, bits);
        if (descr == NULL &&
                dl_tensor.dtype.code == kDLBfloat && bits == 16 &&
                PyErr_ExceptionMatches(PyExc_BufferError)) {
            PyErr_Clear();
            descr = PyArray_DescrFromType(NPY_BFLOAT16);
        }
        if (descr == NULL) {
            Py_DECREF(capsule);
            return NULL;
        }
    }

    npy_intp itemsize = descr->elsize;

    npy_intp shape[NPY_MAXDIMS];
    npy_intp strides[NPY_MAXDIMS];

    for (int i = 0; i < ndim; ++i) {
        shape[i] = dl_tensor.shape[i];
        // DLPack has elements as stride units, NumPy has bytes.
        if (dl_tensor.strides != NULL) {
            strides[i] = dl_tensor.strides[i] * itemsize;
        }
    }

    char *data = (char *)dl_tensor.data + dl_tensor.byte_offset;

    PyObject *ret = PyArray_NewFromDescr(&PyArray_Type, descr, ndim, shape,
            dl_tensor.strides != NULL ? strides : NULL, data, readonly ? 0 :
            NPY_ARRAY_WRITEABLE, NULL);

    if (ret == NULL) {
        Py_DECREF(capsule);
        return NULL;
    }

    PyObject *new_capsule;
    if (versioned) {
        new_capsule = PyCapsule_New(managed_ptr,
            NPY_DLPACK_VERSIONED_INTERNAL_CAPSULE_NAME,
            (PyCapsule_Destructor)array_dlpack_internal_capsule_deleter);
    }
    else {
        new_capsule = PyCapsule_New(managed_ptr,
            NPY_DLPACK_INTERNAL_CAPSULE_NAME,
            (PyCapsule_Destructor)array_dlpack_internal_capsule_deleter_unversioned);
    }

    if (new_capsule == NULL) {
        Py_DECREF(capsule);
        Py_DECREF(ret);
        return NULL;
    }

    if (PyArray_SetBaseObject((PyArrayObject *)ret, new_capsule) < 0) {
        Py_DECREF(capsule);
        Py_DECREF(ret);
        return NULL;
    }

    const char *new_name = (
        versioned ? NPY_DLPACK_VERSIONED_USED_CAPSULE_NAME
                  : NPY_DLPACK_USED_CAPSULE_NAME);
    if (PyCapsule_SetName(capsule, new_name) < 0) {
        Py_DECREF(capsule);
        Py_DECREF(ret);
        return NULL;
    }

    Py_DECREF(capsule);
    return ret;
}


NPY_NO_EXPORT PyObject *
_register_dlpack_dtype(PyObject *self, PyObject *args)
{
    multiarray_umath_state *state = get_module_state(self);
    PyObject *ret = NULL;
    PyArray_Descr *descr = NULL;
    PyObject *dlpack_tuple = NULL;
    PyObject *original_tuple = NULL;  // Existing dlpack tuple for export
    PyObject *original_descr = NULL;  // Existing dtype for import

    long code = 0;
    long bits_l = 0;
    if (!PyArg_ParseTuple(args, "(ll)O!:register_dlpack_dtype", &code, &bits_l,
            &PyArrayDescr_Type, &descr)) {
        goto finish;
    }

    /* Sanity check code and bits, if DLPack relaxes this we can do this also. */
    if (code < 0 || code > 255) {
        PyErr_SetString(PyExc_ValueError,
                "register_dlpack_dtype: DLPack code must be in 0..255.");
        goto finish;
    }
    // Check bits fit into 255 bytes via elsize to avoid elsize * 8 overflow.
    if (descr->elsize > 255/8 || descr->elsize * 8 != bits_l) {
        PyErr_SetString(PyExc_ValueError,
                "register_dlpack_dtype: number of bits must match the "
                "dtype's elsize and be <=255.");
        goto finish;
    }

    dlpack_tuple = Py_BuildValue("(ll)", code, bits_l);
    if (dlpack_tuple == NULL) {
        goto finish;
    }

    int set_res = PyDict_SetDefaultRef(
            state->static_pydata.dlpack_export_registry, (PyObject *)descr, dlpack_tuple,
            &original_tuple);
    if (set_res < 0) {
        goto finish;
    }
    else if (set_res == 1) {
        /* Key was present, allow if the value is equal: */
        int exp_same = PyObject_RichCompareBool(original_tuple, dlpack_tuple, Py_EQ);
        if (exp_same < 0) {
            goto finish;
        }
        if (exp_same == 0) {
            PyErr_Format(PyExc_ValueError,
                    "register_dlpack_dtype: this NumPy dtype is already exported "
                    "with a different DLPack (code, bits).");
            goto finish;
        }
    }

    if (PyDict_SetDefaultRef(
            state->static_pydata.dlpack_dtype_registry, dlpack_tuple, (PyObject *)descr,
            &original_descr) < 0) {
        goto finish;
    }
    if ((PyObject *)descr != original_descr) {
        PyErr_Format(PyExc_ValueError,
            "register_dlpack_dtype: the same (code, bits) already maps to a "
            "%R which is not identical (it may be equal). "
            "The dtype->(code, bits) was, however, established.",
            original_descr);
        goto finish;
    }

    ret = Py_NewRef(Py_None);

finish:
    Py_XDECREF(dlpack_tuple);
    Py_XDECREF(original_tuple);
    Py_XDECREF(original_descr);
    return ret;
}


/* Swap out the registry dicts for testing purposes. */
NPY_NO_EXPORT PyObject *
_dlpack_registry_replace(PyObject *self, PyObject *args)
{
    multiarray_umath_state *state = get_module_state(self);
    PyObject *imp, *exp;
    if (!PyArg_ParseTuple(args, "O!O!: _dlpack_registry_replace",
            &PyDict_Type, &imp, &PyDict_Type, &exp)) {
        return NULL;
    }

    PyObject *ret = PyTuple_Pack(2,
        state->static_pydata.dlpack_dtype_registry,
        state->static_pydata.dlpack_export_registry);
    if (ret == NULL) {
        return ret;
    }

    /* Replace the currently used dicts in place. */
    Py_SETREF(state->static_pydata.dlpack_dtype_registry, Py_NewRef(imp));
    Py_SETREF(state->static_pydata.dlpack_export_registry, Py_NewRef(exp));
    return ret;
}

