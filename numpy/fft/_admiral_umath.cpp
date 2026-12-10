/*
 * FFT gufunc loops for numpy, running on the Admiral FFT engine.
 */
#define NPY_NO_DEPRECATED_API NPY_API_VERSION

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <assert.h>

#include <type_traits>
#include <vector>

#include "numpy/arrayobject.h"
#include "numpy/ufuncobject.h"

#include "npy_config.h"

#include <admiral/admiral.hpp>

// nthreads = 0 lets Admiral pick the worker count from its cost model.
// effort::fast adds the plan build to the route choice: each call builds
// its plan and runs it once.
static const admiral::options adm_options{
    /*nthreads=*/0, admiral::effort::fast};

/*
 * C++ exceptions must become Python errors before they reach the C
 * machinery, so the wrapper catches them.
 * This template can be used to wrap a C++ written ufunc to do this via:
 *      wrap_legacy_cpp_ufunc<cpp_ufunc>
 */
template<PyUFuncGenericFunction cpp_ufunc>
static void
wrap_legacy_cpp_ufunc(char **args, npy_intp const *dimensions,
                      npy_intp const *steps, void *func)
{
    NPY_ALLOW_C_API_DEF
    try {
        cpp_ufunc(args, dimensions, steps, func);
    }
    catch (std::bad_alloc& e) {
        NPY_ALLOW_C_API;
        PyErr_NoMemory();
        NPY_DISABLE_C_API;
    }
    catch (const std::exception& e) {
        NPY_ALLOW_C_API;
        PyErr_SetString(PyExc_RuntimeError, e.what());
        NPY_DISABLE_C_API;
    }
}

/*
 * Transfer to and from a contiguous buffer.
 * copy_input: copy min(nin, n) elements from input to buffer and zero rest.
 * copy_output: copy n elements from buffer to output.
 */
template <typename T>
static inline void
copy_input(char *in, npy_intp step_in, size_t nin,
           T buff[], size_t n)
{
    size_t ncopy = nin <= n ? nin : n;
    char *ip = in;
    size_t i;
    for (i = 0; i < ncopy; i++, ip += step_in) {
      buff[i] = *(T *)ip;
    }
    for (; i < n; i++) {
      buff[i] = 0;
    }
}

template <typename T>
static inline void
copy_output(T buff[], char *out, npy_intp step_out, size_t n)
{
    char *op = out;
    for (size_t i = 0; i < n; i++, op += step_out) {
        *(T *)op = buff[i];
    }
}

/*
 * Gufunc loops calling the Admiral engine.
 */
template <typename T>
static void
fft_loop(char **args, npy_intp const *dimensions, npy_intp const *steps,
         void *func)
{
    char *ip = args[0], *fp = args[1], *op = args[2];
    size_t n_outer = (size_t)dimensions[0];
    npy_intp si = steps[0], sf = steps[1], so = steps[2];
    size_t nin = (size_t)dimensions[1], nout = (size_t)dimensions[2];
    npy_intp step_in = steps[3], step_out = steps[4];
    bool direction = *((bool *)func); /* FORWARD or BACKWARD */

    assert (nout > 0);

    /*
     * Full-length lines at positive whole-element strides with one scale
     * factor (sf == 0): one strides_plan transforms every line, and strided
     * columns run as batched SIMD passes. strides_plan takes float and double.
     * One line (n_outer == 1) reads no outer step, and numpy passes 0 there.
     */
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        const npy_intp cs = (npy_intp)sizeof(std::complex<T>);
        const bool one = n_outer == 1;
        if (nin == nout && n_outer > 0 &&
                (one || (sf == 0 && si > 0 && so > 0 &&
                         si % cs == 0 && so % cs == 0)) &&
                step_in > 0 && step_out > 0 &&
                step_in % cs == 0 && step_out % cs == 0) {
            admiral::strides_plan<T> lines(
                    nout, n_outer, (size_t)(step_in / cs), one ? 0 : (size_t)(si / cs),
                    (size_t)(step_out / cs), one ? 0 : (size_t)(so / cs), adm_options);
            if (direction) {
                lines.forward((std::complex<T> *)ip, (std::complex<T> *)op, *(T *)fp);
            }
            else {
                lines.inverse((std::complex<T> *)ip, (std::complex<T> *)op, *(T *)fp);
            }
            return;
        }
    }

    /*
     * One line at a time, transformed in the output when it is contiguous,
     * else in a buffer.
     */
    admiral::plan<T> plan(nout, adm_options);
    auto buffered = (step_out != sizeof(std::complex<T>));
    std::vector<std::complex<T>> buff(buffered ? nout : 0);
    for (size_t i = 0; i < n_outer; i++, ip += si, fp += sf, op += so) {
        std::complex<T> *op_or_buff = buffered ? buff.data() : (std::complex<T> *)op;
        if (ip != (char*)op_or_buff) {
            copy_input(ip, step_in, nin, op_or_buff, nout);
        }
        if (direction) {
            plan.forward(op_or_buff, *(T *)fp);
        }
        else {
            plan.inverse(op_or_buff, *(T *)fp);
        }
        if (buffered) {
            copy_output(op_or_buff, op, step_out, nout);
        }
    }
    return;
}

template <typename T>
static void
rfft_impl(char **args, npy_intp const *dimensions, npy_intp const *steps,
          void *func, size_t npts)
{
    char *ip = args[0], *fp = args[1], *op = args[2];
    size_t n_outer = (size_t)dimensions[0];
    npy_intp si = steps[0], sf = steps[1], so = steps[2];
    size_t nin = (size_t)dimensions[1], nout = (size_t)dimensions[2];
    npy_intp step_in = steps[3], step_out = steps[4];

    assert (nout > 0 && nout == npts / 2 + 1);

    /*
     * Admiral reads a contiguous real input line and writes the spectrum to
     * a contiguous complex line. Stage the input when it is strided or short,
     * and the output when it is strided.
     */
    auto buffered = (step_out != sizeof(std::complex<T>));
    auto staged = !(step_in == sizeof(T) && nin >= npts);
    /*
     * Contiguous lines at whole-element distances with one scale factor, no
     * two of them overlapping: one batch plan, and the engine runs the row
     * loop.
     */
    const npy_intp rs = (npy_intp)sizeof(T), cs = (npy_intp)sizeof(std::complex<T>);
    if (!staged && !buffered && sf == 0 && si >= 0 && si % rs == 0 &&
            so >= 0 && so % cs == 0 &&
            (n_outer == 1 ||
             (si >= (npy_intp)npts * rs && so >= (npy_intp)nout * cs))) {
        admiral::plan_r2c<T> batch(npts, n_outer, (size_t)(si / rs),
                                   (size_t)(so / cs), adm_options);
        batch.forward((const T *)ip, (std::complex<T> *)op, *(T *)fp);
        return;
    }
    admiral::plan_r2c<T> plan(npts, adm_options);
    std::vector<std::complex<T>> obuff(buffered ? nout : 0);
    std::vector<T> ibuff(staged ? npts : 0);
    auto nin_used = nin <= npts ? nin : npts;
    for (size_t i = 0; i < n_outer; i++, ip += si, fp += sf, op += so) {
        const T *src = (T *)ip;
        if (staged) {
            copy_input(ip, step_in, nin_used, ibuff.data(), npts);
            src = ibuff.data();
        }
        std::complex<T> *op_or_buff = buffered ? obuff.data() : (std::complex<T> *)op;
        plan.forward(src, op_or_buff, *(T *)fp);
        if (buffered) {
            copy_output(op_or_buff, op, step_out, nout);
        }
    }
    return;
}

/*
 * The complex output length does not fix the real input length (10 and 11
 * real points both give 6 complex points), so there is one loop for even
 * and one for odd lengths.
 */
template <typename T>
static void
rfft_n_even_loop(char **args, npy_intp const *dimensions, npy_intp const *steps, void *func)
{
    size_t nout = (size_t)dimensions[2];
    assert (nout > 0);
    size_t npts = 2 * nout - 2;
    rfft_impl<T>(args, dimensions, steps, func, npts);
}

template <typename T>
static void
rfft_n_odd_loop(char **args, npy_intp const *dimensions, npy_intp const *steps, void *func)
{
    size_t nout = (size_t)dimensions[2];
    assert (nout > 0);
    size_t npts = 2 * nout - 1;
    rfft_impl<T>(args, dimensions, steps, func, npts);
}

template <typename T>
static void
irfft_loop(char **args, npy_intp const *dimensions, npy_intp const *steps, void *func)
{
    char *ip = args[0], *fp = args[1], *op = args[2];
    size_t n_outer = (size_t)dimensions[0];
    ptrdiff_t si = steps[0], sf = steps[1], so = steps[2];
    size_t nin = (size_t)dimensions[1], nout = (size_t)dimensions[2];
    ptrdiff_t step_in = steps[3], step_out = steps[4];

    assert(nout > 0);

    /*
     * The imaginary components of the zero-frequency item and of the Nyquist
     * frequency (even nout) cannot contribute to the real output. At rank 1,
     * the float and double inverse of Admiral ignores them, reads the
     * spectrum and leaves it unchanged. Contiguous spectra at whole-element
     * distances with one scale factor, no two of them overlapping: one batch
     * plan reads them in place, and the engine runs the row loop.
     */
    size_t nspec = nout / 2 + 1;
    const npy_intp rs = (npy_intp)sizeof(T), cs = (npy_intp)sizeof(std::complex<T>);
    if (!std::is_same<T, npy_longdouble>::value && step_in == cs && nin >= nspec &&
            step_out == rs && sf == 0 && si >= 0 && si % cs == 0 && so >= 0 &&
            so % rs == 0 &&
            (n_outer == 1 ||
             (si >= (npy_intp)nspec * cs && so >= (npy_intp)nout * rs))) {
        admiral::plan_r2c<T> batch(nout, n_outer, (size_t)(so / rs),
                                   (size_t)(si / cs), adm_options);
        batch.inverse((std::complex<T> *)ip, (T *)op, *(T *)fp);
        return;
    }
    /*
     * Otherwise stage each spectrum and drop the two imaginary parts.
     */
    admiral::plan_r2c<T> plan(nout, adm_options);
    auto buffered = (step_out != sizeof(T));
    std::vector<T> buff(buffered ? nout : 0);
    std::vector<std::complex<T>> spec(nspec);
    for (size_t i = 0; i < n_outer; i++, ip += si, fp += sf, op += so) {
        copy_input(ip, step_in, nin, spec.data(), nspec);
        spec[0].imag(0);
        if (nout % 2 == 0) {
            spec[nspec - 1].imag(0);
        }
        T *op_or_buff = buffered ? buff.data() : (T *)op;
        plan.inverse(spec.data(), op_or_buff, *(T *)fp);
        if (buffered) {
            copy_output(op_or_buff, op, step_out, nout);
        }
    }
    return;
}

static PyUFuncGenericFunction fft_functions[] = {
    wrap_legacy_cpp_ufunc<fft_loop<npy_double>>,
    wrap_legacy_cpp_ufunc<fft_loop<npy_float>>,
    wrap_legacy_cpp_ufunc<fft_loop<npy_longdouble>>
};
static const char fft_types[] = {
    NPY_CDOUBLE, NPY_DOUBLE, NPY_CDOUBLE,
    NPY_CFLOAT, NPY_FLOAT, NPY_CFLOAT,
    NPY_CLONGDOUBLE, NPY_LONGDOUBLE, NPY_CLONGDOUBLE
};
static bool fft_forward_data = true;
static bool fft_backward_data = false;
static void *const fft_data[] = {
    (void*)&fft_forward_data,
    (void*)&fft_forward_data,
    (void*)&fft_forward_data
};
static void *const ifft_data[] = {
    (void*)&fft_backward_data,
    (void*)&fft_backward_data,
    (void*)&fft_backward_data
};

static PyUFuncGenericFunction rfft_n_even_functions[] = {
    wrap_legacy_cpp_ufunc<rfft_n_even_loop<npy_double>>,
    wrap_legacy_cpp_ufunc<rfft_n_even_loop<npy_float>>,
    wrap_legacy_cpp_ufunc<rfft_n_even_loop<npy_longdouble>>
};
static PyUFuncGenericFunction rfft_n_odd_functions[] = {
    wrap_legacy_cpp_ufunc<rfft_n_odd_loop<npy_double>>,
    wrap_legacy_cpp_ufunc<rfft_n_odd_loop<npy_float>>,
    wrap_legacy_cpp_ufunc<rfft_n_odd_loop<npy_longdouble>>
};
static const char rfft_types[] = {
    NPY_DOUBLE, NPY_DOUBLE, NPY_CDOUBLE,
    NPY_FLOAT, NPY_FLOAT, NPY_CFLOAT,
    NPY_LONGDOUBLE, NPY_LONGDOUBLE, NPY_CLONGDOUBLE
};

static PyUFuncGenericFunction irfft_functions[] = {
    wrap_legacy_cpp_ufunc<irfft_loop<npy_double>>,
    wrap_legacy_cpp_ufunc<irfft_loop<npy_float>>,
    wrap_legacy_cpp_ufunc<irfft_loop<npy_longdouble>>
};
static const char irfft_types[] = {
    NPY_CDOUBLE, NPY_DOUBLE, NPY_DOUBLE,
    NPY_CFLOAT, NPY_FLOAT, NPY_FLOAT,
    NPY_CLONGDOUBLE, NPY_LONGDOUBLE, NPY_LONGDOUBLE
};

static int
add_gufuncs(PyObject *dictionary) {
    PyObject *f;

    f = PyUFunc_FromFuncAndDataAndSignature(
        fft_functions, fft_data, fft_types, 3, 2, 1, PyUFunc_None,
        "fft", "complex forward FFT\n", 0, "(n),()->(m)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "fft", f);
    Py_DECREF(f);
    f = PyUFunc_FromFuncAndDataAndSignature(
        fft_functions, ifft_data, fft_types, 3, 2, 1, PyUFunc_None,
        "ifft", "complex backward FFT\n", 0, "(m),()->(n)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "ifft", f);
    Py_DECREF(f);
    f = PyUFunc_FromFuncAndDataAndSignature(
        rfft_n_even_functions, NULL, rfft_types, 3, 2, 1, PyUFunc_None,
        "rfft_n_even", "real forward FFT for even n\n", 0, "(n),()->(m)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "rfft_n_even", f);
    Py_DECREF(f);
    f = PyUFunc_FromFuncAndDataAndSignature(
        rfft_n_odd_functions, NULL, rfft_types, 3, 2, 1, PyUFunc_None,
        "rfft_n_odd", "real forward FFT for odd n\n", 0, "(n),()->(m)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "rfft_n_odd", f);
    Py_DECREF(f);
    f = PyUFunc_FromFuncAndDataAndSignature(
        irfft_functions, NULL, irfft_types, 3, 2, 1, PyUFunc_None,
        "irfft", "real backward FFT\n", 0, "(m),()->(n)");
    if (f == NULL) {
        return -1;
    }
    PyDict_SetItemString(dictionary, "irfft", f);
    Py_DECREF(f);
    return 0;
}

static int module_loaded = 0;

static int
_admiral_umath_exec(PyObject *m)
{
    // https://docs.python.org/3/howto/isolating-extensions.html#opt-out-limiting-to-one-module-object-per-process
    if (module_loaded) {
        PyErr_SetString(PyExc_ImportError,
                        "cannot load module more than once per process");
        return -1;
    }
    module_loaded = 1;

    /* Import the array and ufunc objects */
    if (PyArray_ImportNumPyAPI() < 0) {
        return -1;
    }
    if (PyUFunc_ImportUFuncAPI() < 0) {
        return -1;
    }

    PyObject *d = PyModule_GetDict(m);
    if (add_gufuncs(d) < 0) {
        Py_DECREF(d);
        return -1;
    }

    return 0;
}

static struct PyModuleDef_Slot _admiral_umath_slots[] = {
    {Py_mod_exec, (void*)_admiral_umath_exec},
#if PY_VERSION_HEX >= 0x030c00f0  // Python 3.12+
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
#endif
#if PY_VERSION_HEX >= 0x030d00f0 && (!defined(Py_LIMITED_API) || Py_LIMITED_API+0 >= 0x030d0000) // Python 3.13+
    // signal that this module supports running without an active GIL
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,  /* m_base */
    "_admiral_umath",     /* m_name */
    NULL,                   /* m_doc */
    0,                      /* m_size */
    NULL,                   /* m_methods */
    _admiral_umath_slots, /* m_slots */
};

PyMODINIT_FUNC PyInit__admiral_umath(void) {
    return PyModuleDef_Init(&moduledef);
}
