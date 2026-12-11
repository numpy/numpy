/* Ufunc implementations and promoters for the native NumPy BFloat16 DType */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
#define _UMATHMODULE

extern "C" {
#include "numpy/arrayobject.h"
#include "numpy/ndarraytypes.h"
#include "numpy/npy_math.h"
#include "numpy/ufuncobject.h"

#include "abstractdtypes.h"
#include "dispatching.h"
#include "dtypemeta.h"
#include "bfloat16/bfloat16_math.h"
#include "bfloat16_ufuncs.h"
}

namespace {

static inline npy_bfloat16
load_bf16(const char *p)
{
    npy_bfloat16 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void
store_bf16(char *p, npy_bfloat16 v)
{
    memcpy(p, &v, sizeof(v));
}

static int
add_get_reduction_initial(
        PyArrayMethod_Context *NPY_UNUSED(context),
        npy_bool reduction_is_empty,
        void *initial)
{
    /* Empty sum -> +0.0; non-empty identity -> -0.0 so sum([-0.0]) preserves -0.0. */
    npy_bfloat16 val = reduction_is_empty ? NPY_BFLOAT16_PZERO : NPY_BFLOAT16_NZERO;
    memcpy(initial, &val, sizeof(val));
    return 1;
}

static int
multiply_get_reduction_initial(
        PyArrayMethod_Context *NPY_UNUSED(context),
        npy_bool NPY_UNUSED(reduction_is_empty),
        void *initial)
{
    npy_bfloat16 val = NPY_BFLOAT16_ONE;
    memcpy(initial, &val, sizeof(val));
    return 1;
}

template <npy_bfloat16 (*Fn)(npy_bfloat16)>
static int
unary_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip = data[0];
    char *op = data[1];
    for (npy_intp i = 0; i < n; i++) {
        store_bf16(op, Fn(load_bf16(ip)));
        ip += strides[0];
        op += strides[1];
    }
    return 0;
}

template <float (*Fn)(float), bool CheckOverflow = false>
static int
unary_float_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip = data[0];
    char *op = data[1];
    for (npy_intp i = 0; i < n; i++) {
        float res = Fn(npy_bfloat16_to_float(load_bf16(ip)));
        store_bf16(op, CheckOverflow ? npy_float_to_bfloat16_checked(res)
                                     : npy_float_to_bfloat16(res));
        ip += strides[0];
        op += strides[1];
    }
    return 0;
}

template <int (*Fn)(npy_bfloat16)>
static int
unary_bf16_to_bool_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip = data[0];
    char *op = data[1];
    for (npy_intp i = 0; i < n; i++) {
        *(npy_bool *)op = (npy_bool)(Fn(load_bf16(ip)) != 0);
        ip += strides[0];
        op += strides[1];
    }
    return 0;
}

static float
pairwise_sum_bf16(const char *ip, npy_intp n, npy_intp stride)
{
    if (n <= 8) {
        /* Start at -0.0f so summing all -0.0 elements preserves negative zero. */
        float acc = -0.0f;
        for (npy_intp i = 0; i < n; i++) {
            acc += npy_bfloat16_to_float(load_bf16(ip + i * stride));
        }
        return acc;
    }
    if (n <= 128) {
        float r[8] = {-0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f};
        npy_intp i = 0;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; k++) {
                r[k] += npy_bfloat16_to_float(load_bf16(ip + (i + k) * stride));
            }
        }
        float acc = ((r[0] + r[1]) + (r[2] + r[3])) +
                    ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) {
            acc += npy_bfloat16_to_float(load_bf16(ip + i * stride));
        }
        return acc;
    }
    npy_intp half = n / 2;
    return pairwise_sum_bf16(ip, half, stride) +
           pairwise_sum_bf16(ip + half * stride, n - half, stride);
}

static int
add_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip1 = data[0];
    const char *ip2 = data[1];
    char *op = data[2];
    /* NumPy reduction fast-path: accumulate in float32 to avoid bfloat16 precision loss. */
    if (strides[0] == 0 && strides[2] == 0 && ip1 == op) {
        if (n > 0) {
            float acc = npy_bfloat16_to_float(load_bf16(op));
            acc += pairwise_sum_bf16(ip2, n, strides[1]);
            store_bf16(op, npy_float_to_bfloat16_checked(acc));
        }
        return 0;
    }
    for (npy_intp i = 0; i < n; i++) {
        store_bf16(op, npy_float_to_bfloat16_checked(
                npy_bfloat16_to_float(load_bf16(ip1)) +
                npy_bfloat16_to_float(load_bf16(ip2))));
        ip1 += strides[0];
        ip2 += strides[1];
        op += strides[2];
    }
    return 0;
}

static int
multiply_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip1 = data[0];
    const char *ip2 = data[1];
    char *op = data[2];
    /* NumPy reduction fast-path: accumulate in float32 to avoid bfloat16 precision loss. */
    if (strides[0] == 0 && strides[2] == 0 && ip1 == op) {
        if (n > 0) {
            float acc = npy_bfloat16_to_float(load_bf16(op));
            for (npy_intp i = 0; i < n; i++) {
                acc *= npy_bfloat16_to_float(load_bf16(ip2));
                ip2 += strides[1];
            }
            store_bf16(op, npy_float_to_bfloat16_checked(acc));
        }
        return 0;
    }
    for (npy_intp i = 0; i < n; i++) {
        store_bf16(op, npy_float_to_bfloat16_checked(
                npy_bfloat16_to_float(load_bf16(ip1)) *
                npy_bfloat16_to_float(load_bf16(ip2))));
        ip1 += strides[0];
        ip2 += strides[1];
        op += strides[2];
    }
    return 0;
}

template <npy_bfloat16 (*Fn)(npy_bfloat16, npy_bfloat16)>
static int
binary_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip1 = data[0];
    const char *ip2 = data[1];
    char *op = data[2];
    for (npy_intp i = 0; i < n; i++) {
        store_bf16(op, Fn(load_bf16(ip1), load_bf16(ip2)));
        ip1 += strides[0];
        ip2 += strides[1];
        op += strides[2];
    }
    return 0;
}

template <float (*Fn)(float, float), bool CheckOverflow = false>
static int
binary_float_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip1 = data[0];
    const char *ip2 = data[1];
    char *op = data[2];
    for (npy_intp i = 0; i < n; i++) {
        float res = Fn(npy_bfloat16_to_float(load_bf16(ip1)),
                       npy_bfloat16_to_float(load_bf16(ip2)));
        store_bf16(op, CheckOverflow ? npy_float_to_bfloat16_checked(res)
                                     : npy_float_to_bfloat16(res));
        ip1 += strides[0];
        ip2 += strides[1];
        op += strides[2];
    }
    return 0;
}

template <int (*Fn)(npy_bfloat16, npy_bfloat16)>
static int
binary_bf16_to_bool_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip1 = data[0];
    const char *ip2 = data[1];
    char *op = data[2];
    for (npy_intp i = 0; i < n; i++) {
        *(npy_bool *)op = (npy_bool)(Fn(load_bf16(ip1), load_bf16(ip2)) != 0);
        ip1 += strides[0];
        ip2 += strides[1];
        op += strides[2];
    }
    return 0;
}

static inline npy_bfloat16 op_identity(npy_bfloat16 a) { return a; }
static inline npy_bfloat16 op_sign(npy_bfloat16 a) {
    if (npy_bfloat16_isnan(a)) return a;
    if (npy_bfloat16_iszero(a)) return NPY_BFLOAT16_PZERO;
    return npy_bfloat16_signbit(a) ? NPY_BFLOAT16_NEGONE : NPY_BFLOAT16_ONE;
}
static inline npy_bfloat16 op_square(npy_bfloat16 a) {
    float f = npy_bfloat16_to_float(a);
    return npy_float_to_bfloat16_checked(f * f);
}
static inline npy_bfloat16 op_reciprocal(npy_bfloat16 a) {
    return npy_float_to_bfloat16_checked(1.0f / npy_bfloat16_to_float(a));
}
static inline npy_bfloat16 op_deg2rad(npy_bfloat16 a) {
    constexpr float kDegToRad = static_cast<float>(NPY_PI / 180.0);
    return npy_float_to_bfloat16(npy_bfloat16_to_float(a) * kDegToRad);
}
static inline npy_bfloat16 op_rad2deg(npy_bfloat16 a) {
    constexpr float kRadToDeg = static_cast<float>(180.0 / NPY_PI);
    return npy_float_to_bfloat16_checked(npy_bfloat16_to_float(a) * kRadToDeg);
}
static inline npy_bfloat16 op_spacing(npy_bfloat16 a) {
    if (npy_bfloat16_abs(a) == NPY_BFLOAT16_MAX) {
        npy_set_floatstatus_overflow();
    }
    return npy_bfloat16_spacing(a);
}

static inline npy_bfloat16 op_subtract(npy_bfloat16 a, npy_bfloat16 b) {
    return npy_float_to_bfloat16_checked(npy_bfloat16_to_float(a) - npy_bfloat16_to_float(b));
}
static inline npy_bfloat16 op_divide(npy_bfloat16 a, npy_bfloat16 b) {
    return npy_float_to_bfloat16_checked(npy_bfloat16_to_float(a) / npy_bfloat16_to_float(b));
}

static inline void
bf16_divmod_f(float fa, float fb, float *out_q, float *out_r)
{
    if (std::isnan(fa) || std::isnan(fb)) {
        float nan_val = fa + fb;
        if (out_q != nullptr) *out_q = nan_val;
        if (out_r != nullptr) *out_r = nan_val;
        return;
    }
    if (fb == 0.0f) {
        if (out_q != nullptr) *out_q = fa / fb;
        if (out_r != nullptr) *out_r = std::fmod(fa, fb);
        return;
    }
    float mod = std::fmod(fa, fb);
    float div = (fa - mod) / fb;
    if (mod != 0.0f) {
        if ((fb < 0.0f) != (mod < 0.0f)) {
            mod += fb;
            div -= 1.0f;
        }
    }
    else {
        mod = std::copysign(0.0f, fb);
    }
    float floordiv;
    if (div != 0.0f) {
        floordiv = std::floor(div);
        if (std::isfinite(div) && div - floordiv > 0.5f) {
            floordiv += 1.0f;
        }
    }
    else {
        floordiv = std::copysign(0.0f, fa / fb);
    }
    if (out_q != nullptr) *out_q = floordiv;
    if (out_r != nullptr) *out_r = mod;
}

static inline npy_bfloat16 op_floor_divide(npy_bfloat16 a, npy_bfloat16 b) {
    float q;
    bf16_divmod_f(npy_bfloat16_to_float(a), npy_bfloat16_to_float(b), &q, nullptr);
    return npy_float_to_bfloat16_checked(q);
}
static inline npy_bfloat16 op_remainder(npy_bfloat16 a, npy_bfloat16 b) {
    float r;
    bf16_divmod_f(npy_bfloat16_to_float(a), npy_bfloat16_to_float(b), nullptr, &r);
    return npy_float_to_bfloat16(r);
}
static inline npy_bfloat16 op_heaviside(npy_bfloat16 x1, npy_bfloat16 x2) {
    if (npy_bfloat16_isnan(x1)) return x1;
    if (npy_bfloat16_iszero(x1)) return x2;
    return npy_bfloat16_signbit(x1) ? NPY_BFLOAT16_PZERO : NPY_BFLOAT16_ONE;
}
static inline npy_bfloat16 op_logaddexp(npy_bfloat16 a, npy_bfloat16 b) {
    float fa = npy_bfloat16_to_float(a);
    float fb = npy_bfloat16_to_float(b);
    if (fa == fb) return npy_float_to_bfloat16(fa + static_cast<float>(NPY_LOGE2));
    float tmp = fa - fb;
    if (tmp > 0.0f) return npy_float_to_bfloat16(fa + std::log1p(std::exp(-tmp)));
    if (tmp <= 0.0f) return npy_float_to_bfloat16(fb + std::log1p(std::exp(tmp)));
    return npy_float_to_bfloat16(tmp);
}
static inline npy_bfloat16 op_logaddexp2(npy_bfloat16 a, npy_bfloat16 b) {
    float fa = npy_bfloat16_to_float(a);
    float fb = npy_bfloat16_to_float(b);
    if (fa == fb) return npy_float_to_bfloat16(fa + 1.0f);
    float tmp = fa - fb;
    if (tmp > 0.0f) return npy_float_to_bfloat16(fa + std::log2(1.0f + std::exp2(-tmp)));
    if (tmp <= 0.0f) return npy_float_to_bfloat16(fb + std::log2(1.0f + std::exp2(tmp)));
    return npy_float_to_bfloat16(tmp);
}
static inline npy_bfloat16 op_maximum(npy_bfloat16 a, npy_bfloat16 b) {
    if (npy_bfloat16_isnan(a)) return a;
    if (npy_bfloat16_isnan(b)) return b;
    return (npy_bfloat16_to_float(a) >= npy_bfloat16_to_float(b)) ? a : b;
}
static inline npy_bfloat16 op_minimum(npy_bfloat16 a, npy_bfloat16 b) {
    if (npy_bfloat16_isnan(a)) return a;
    if (npy_bfloat16_isnan(b)) return b;
    return (npy_bfloat16_to_float(a) <= npy_bfloat16_to_float(b)) ? a : b;
}
static inline npy_bfloat16 op_fmax(npy_bfloat16 a, npy_bfloat16 b) {
    if (npy_bfloat16_isnan(b)) return a;
    if (npy_bfloat16_isnan(a)) return b;
    return (npy_bfloat16_to_float(a) >= npy_bfloat16_to_float(b)) ? a : b;
}
static inline npy_bfloat16 op_fmin(npy_bfloat16 a, npy_bfloat16 b) {
    if (npy_bfloat16_isnan(b)) return a;
    if (npy_bfloat16_isnan(a)) return b;
    return (npy_bfloat16_to_float(a) <= npy_bfloat16_to_float(b)) ? a : b;
}
static inline int op_logical_and(npy_bfloat16 a, npy_bfloat16 b) {
    return !npy_bfloat16_iszero(a) && !npy_bfloat16_iszero(b);
}
static inline int op_logical_or(npy_bfloat16 a, npy_bfloat16 b) {
    return !npy_bfloat16_iszero(a) || !npy_bfloat16_iszero(b);
}
static inline int op_logical_xor(npy_bfloat16 a, npy_bfloat16 b) {
    return (!npy_bfloat16_iszero(a)) != (!npy_bfloat16_iszero(b));
}

static int
minimummaximum_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip1 = data[0], *ip2 = data[1];
    char *op1 = data[2], *op2 = data[3];
    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 a = load_bf16(ip1);
        npy_bfloat16 b = load_bf16(ip2);
        store_bf16(op1, op_minimum(a, b));
        store_bf16(op2, op_maximum(a, b));
        ip1 += strides[0]; ip2 += strides[1];
        op1 += strides[2]; op2 += strides[3];
    }
    return 0;
}

static int
minimummaximum_bf16_reduce_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *acc_min = data[0], *acc_max = data[1], *x = data[2];
    char *out_min = data[3], *out_max = data[4];
    for (npy_intp i = 0; i < n; i++) {
        npy_bfloat16 val = load_bf16(x);
        npy_bfloat16 amin = load_bf16(acc_min);
        npy_bfloat16 amax = load_bf16(acc_max);
        store_bf16(out_min, op_minimum(amin, val));
        store_bf16(out_max, op_maximum(amax, val));
        acc_min += strides[0]; acc_max += strides[1]; x += strides[2];
        out_min += strides[3]; out_max += strides[4];
    }
    return 0;
}

static int
minimummaximum_bf16_get_reduction_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        int NPY_UNUSED(aligned), int NPY_UNUSED(move_references),
        const npy_intp *NPY_UNUSED(strides),
        PyArrayMethod_StridedLoop **out_loop,
        NpyAuxData **out_transferdata,
        NPY_ARRAYMETHOD_FLAGS *flags)
{
    *out_loop = &minimummaximum_bf16_reduce_loop;
    *out_transferdata = NULL;
    *flags = NPY_METH_NO_FLOATINGPOINT_ERRORS;
    return 0;
}

static int
divmod_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip1 = data[0], *ip2 = data[1];
    char *op1 = data[2], *op2 = data[3];
    for (npy_intp i = 0; i < n; i++) {
        float q, r;
        bf16_divmod_f(npy_bfloat16_to_float(load_bf16(ip1)),
                      npy_bfloat16_to_float(load_bf16(ip2)), &q, &r);
        store_bf16(op1, npy_float_to_bfloat16_checked(q));
        store_bf16(op2, npy_float_to_bfloat16(r));
        ip1 += strides[0]; ip2 += strides[1];
        op1 += strides[2]; op2 += strides[3];
    }
    return 0;
}

static int
modf_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip = data[0];
    char *op1 = data[1], *op2 = data[2];
    for (npy_intp i = 0; i < n; i++) {
        float intpart;
        float fracpart = std::modf(npy_bfloat16_to_float(load_bf16(ip)), &intpart);
        store_bf16(op1, npy_float_to_bfloat16(fracpart));
        store_bf16(op2, npy_float_to_bfloat16(intpart));
        ip += strides[0]; op1 += strides[1]; op2 += strides[2];
    }
    return 0;
}

static int
frexp_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip = data[0];
    char *op1 = data[1], *op2 = data[2];
    for (npy_intp i = 0; i < n; i++) {
        int exp = 0;
        float m = std::frexp(npy_bfloat16_to_float(load_bf16(ip)), &exp);
        store_bf16(op1, npy_float_to_bfloat16(m));
        memcpy(op2, &exp, sizeof(exp));
        ip += strides[0]; op1 += strides[1]; op2 += strides[2];
    }
    return 0;
}

template <typename ExpT>
static int
ldexp_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip1 = data[0], *ip2 = data[1];
    char *op = data[2];
    for (npy_intp i = 0; i < n; i++) {
        ExpT exp_val;
        memcpy(&exp_val, ip2, sizeof(exp_val));
        int clamped_exp = exp_val > 1024 ? 1024 : (exp_val < -1024 ? -1024 : static_cast<int>(exp_val));
        float res = std::ldexp(npy_bfloat16_to_float(load_bf16(ip1)), clamped_exp);
        store_bf16(op, npy_float_to_bfloat16_checked(res));
        ip1 += strides[0]; ip2 += strides[1]; op += strides[2];
    }
    return 0;
}

static int
clip_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    const char *ip1 = data[0], *ip_min = data[1], *ip_max = data[2];
    char *op = data[3];
    for (npy_intp i = 0; i < n; i++) {
        store_bf16(op, op_minimum(op_maximum(load_bf16(ip1), load_bf16(ip_min)),
                                  load_bf16(ip_max)));
        ip1 += strides[0]; ip_min += strides[1]; ip_max += strides[2]; op += strides[3];
    }
    return 0;
}

static inline npy_bfloat16
dot_bf16(const char *p1, npy_intp s1, const char *p2, npy_intp s2, npy_intp n)
{
    float acc = 0.0f;
    for (npy_intp k = 0; k < n; k++) {
        acc += npy_bfloat16_to_float(load_bf16(p1 + k * s1)) *
               npy_bfloat16_to_float(load_bf16(p2 + k * s2));
    }
    return npy_float_to_bfloat16_checked(acc);
}

/* matmul: (n?,k),(k,m?)->(n?,m?) */
static int
matmul_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ip1 = data[0], *ip2 = data[1];
    char *op = data[2];
    for (npy_intp o = 0; o < dimensions[0]; o++) {
        for (npy_intp i = 0; i < dimensions[1]; i++) {
            for (npy_intp j = 0; j < dimensions[3]; j++) {
                store_bf16(op + i * strides[7] + j * strides[8],
                           dot_bf16(ip1 + i * strides[3], strides[4],
                                    ip2 + j * strides[6], strides[5], dimensions[2]));
            }
        }
        ip1 += strides[0]; ip2 += strides[1]; op += strides[2];
    }
    return 0;
}

/* vecdot: (n),(n)->() */
static int
vecdot_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ip1 = data[0], *ip2 = data[1];
    char *op = data[2];
    for (npy_intp o = 0; o < dimensions[0]; o++) {
        store_bf16(op, dot_bf16(ip1, strides[3], ip2, strides[4], dimensions[1]));
        ip1 += strides[0]; ip2 += strides[1]; op += strides[2];
    }
    return 0;
}

/* matvec: (m,n),(n)->(m) */
static int
matvec_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ip1 = data[0], *ip2 = data[1];
    char *op = data[2];
    for (npy_intp o = 0; o < dimensions[0]; o++) {
        for (npy_intp i = 0; i < dimensions[1]; i++) {
            store_bf16(op + i * strides[6],
                       dot_bf16(ip1 + i * strides[3], strides[4],
                                ip2, strides[5], dimensions[2]));
        }
        ip1 += strides[0]; ip2 += strides[1]; op += strides[2];
    }
    return 0;
}

/* vecmat: (n),(n,m)->(m) */
static int
vecmat_bf16_loop(
        PyArrayMethod_Context *NPY_UNUSED(context),
        char *const *data, const npy_intp *dimensions, const npy_intp *strides,
        NpyAuxData *NPY_UNUSED(auxdata))
{
    const char *ip1 = data[0], *ip2 = data[1];
    char *op = data[2];
    for (npy_intp o = 0; o < dimensions[0]; o++) {
        for (npy_intp j = 0; j < dimensions[2]; j++) {
            store_bf16(op + j * strides[6],
                       dot_bf16(ip1, strides[3],
                                ip2 + j * strides[5], strides[4], dimensions[1]));
        }
        ip1 += strides[0]; ip2 += strides[1]; op += strides[2];
    }
    return 0;
}

static int
bf16_unary_promoter(
        PyObject *ufunc,
        PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    int nargs = ((PyUFuncObject *)ufunc)->nargs;
    PyArray_DTypeMeta *dt = NULL;
    for (int i = 1; i < nargs; i++) {
        if (signature[i] != NULL) {
            dt = signature[i];
            break;
        }
    }
    if (dt == NULL) {
        dt = signature[0] != NULL ? signature[0] : op_dtypes[0];
    }
    for (int i = 0; i < nargs; i++) {
        new_op_dtypes[i] = NPY_DT_NewRef(signature[i] != NULL ? signature[i] : dt);
    }
    return 0;
}

static int
bf16_frexp_promoter(
        PyObject *NPY_UNUSED(ufunc),
        PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    PyArray_DTypeMeta *flt_dt = signature[1] != NULL ? signature[1]
                              : (signature[0] != NULL ? signature[0] : op_dtypes[0]);
    new_op_dtypes[0] = NPY_DT_NewRef(signature[0] != NULL ? signature[0] : flt_dt);
    new_op_dtypes[1] = NPY_DT_NewRef(signature[1] != NULL ? signature[1] : flt_dt);
    new_op_dtypes[2] = NPY_DT_NewRef(signature[2] != NULL ? signature[2] : &PyArray_IntDType);
    return 0;
}

static int
bf16_float_power_promoter(
        PyObject *NPY_UNUSED(ufunc),
        PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    PyArray_DTypeMeta *common = NULL;
    if (signature[2] != NULL) {
        common = NPY_DT_NewRef(signature[2]);
    }
    else {
        PyArray_DTypeMeta *in0 = signature[0] != NULL ? signature[0]
                               : (op_dtypes[0] != NULL ? op_dtypes[0] : op_dtypes[1]);
        PyArray_DTypeMeta *in1 = signature[1] != NULL ? signature[1] : op_dtypes[1];
        PyArray_DTypeMeta *in_common = PyArray_CommonDType(in0, in1);
        if (in_common == NULL) {
            return -1;
        }
        common = PyArray_CommonDType(in_common, &PyArray_DoubleDType);
        Py_DECREF(in_common);
        if (common == NULL) {
            return -1;
        }
    }
    new_op_dtypes[0] = NPY_DT_NewRef(signature[0] != NULL ? signature[0] : common);
    new_op_dtypes[1] = NPY_DT_NewRef(signature[1] != NULL ? signature[1] : common);
    new_op_dtypes[2] = NPY_DT_NewRef(signature[2] != NULL ? signature[2] : common);
    Py_DECREF(common);
    return 0;
}

static int
bf16_ldexp_promoter(
        PyObject *NPY_UNUSED(ufunc),
        PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    PyArray_DTypeMeta *flt_dt = signature[2] != NULL ? signature[2]
                              : (signature[0] != NULL ? signature[0] : op_dtypes[0]);
    PyArray_DTypeMeta *exp_dt = signature[1] != NULL ? signature[1] : op_dtypes[1];
    PyArray_DTypeMeta *target_exp = exp_dt;
    if (exp_dt == &PyArray_PyLongDType || exp_dt == &PyArray_BoolDType ||
        exp_dt == &PyArray_ByteDType || exp_dt == &PyArray_UByteDType ||
        exp_dt == &PyArray_ShortDType || exp_dt == &PyArray_UShortDType ||
        exp_dt == &PyArray_IntDType) {
        target_exp = &PyArray_IntDType;
    }
    else if (exp_dt == &PyArray_UIntDType || exp_dt == &PyArray_LongDType ||
             exp_dt == &PyArray_LongLongDType || exp_dt == &PyArray_Int64DType) {
        target_exp = &PyArray_Int64DType;
    }
    new_op_dtypes[0] = NPY_DT_NewRef(signature[0] != NULL ? signature[0] : flt_dt);
    new_op_dtypes[1] = NPY_DT_NewRef(signature[1] != NULL ? signature[1] : target_exp);
    new_op_dtypes[2] = NPY_DT_NewRef(signature[2] != NULL ? signature[2] : flt_dt);
    return 0;
}

static int
bf16_nary_promoter(
        PyObject *ufunc,
        PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    PyUFuncObject *ufunc_obj = (PyUFuncObject *)ufunc;
    int nin = ufunc_obj->nin;
    int nargs = ufunc_obj->nargs;

    PyArray_DTypeMeta *common = NULL;
    bool all_out_agree = true;
    for (int i = nin; i < nargs; i++) {
        if (signature[i] != NULL) {
            if (common == NULL) {
                common = signature[i];
            }
            else if (common != signature[i]) {
                all_out_agree = false;
                break;
            }
        }
    }
    if (common != NULL && all_out_agree) {
        Py_INCREF(common);
    }
    else {
        PyArray_DTypeMeta *first = signature[0] != NULL ? signature[0]
                                 : (op_dtypes[0] != NULL ? op_dtypes[0] : op_dtypes[1]);
        common = NPY_DT_NewRef(first);
        for (int i = 1; i < nin; i++) {
            PyArray_DTypeMeta *cur = signature[i] != NULL ? signature[i] : op_dtypes[i];
            PyArray_DTypeMeta *next = PyArray_CommonDType(common, cur);
            Py_DECREF(common);
            if (next == NULL) {
                return -1;
            }
            common = next;
        }
    }
    for (int i = 0; i < nargs; i++) {
        new_op_dtypes[i] = NPY_DT_NewRef(signature[i] != NULL ? signature[i] : common);
    }
    Py_DECREF(common);
    return 0;
}

static int
bf16_comparison_promoter(
        PyObject *NPY_UNUSED(ufunc),
        PyArray_DTypeMeta *const op_dtypes[],
        PyArray_DTypeMeta *const signature[],
        PyArray_DTypeMeta *new_op_dtypes[])
{
    if (signature[2] == &PyArray_ObjectDType) {
        new_op_dtypes[0] = NPY_DT_NewRef(signature[0] != NULL ? signature[0] : &PyArray_ObjectDType);
        new_op_dtypes[1] = NPY_DT_NewRef(signature[1] != NULL ? signature[1] : &PyArray_ObjectDType);
        new_op_dtypes[2] = NPY_DT_NewRef(&PyArray_ObjectDType);
        return 0;
    }
    PyArray_DTypeMeta *in0 = signature[0] != NULL ? signature[0]
                           : (op_dtypes[0] != NULL ? op_dtypes[0] : op_dtypes[1]);
    PyArray_DTypeMeta *in1 = signature[1] != NULL ? signature[1] : op_dtypes[1];
    PyArray_DTypeMeta *common = PyArray_CommonDType(in0, in1);
    if (common == NULL) {
        return -1;
    }
    new_op_dtypes[0] = NPY_DT_NewRef(signature[0] != NULL ? signature[0] : common);
    new_op_dtypes[1] = NPY_DT_NewRef(signature[1] != NULL ? signature[1] : common);
    new_op_dtypes[2] = NPY_DT_NewRef(signature[2] != NULL ? signature[2] : &PyArray_BoolDType);
    Py_DECREF(common);
    return 0;
}

static int
register_bf16_loop(
        PyObject *umath,
        const char *ufunc_name,
        int nin, int nout,
        PyArray_DTypeMeta **dtypes,
        PyArrayMethod_StridedLoop *loop,
        PyArrayMethod_GetReductionInitial *get_initial,
        NPY_ARRAYMETHOD_FLAGS flags,
        PyArrayMethod_GetLoop *get_reduction_loop = NULL)
{
    PyObject *ufunc = PyObject_GetAttrString(umath, ufunc_name);
    if (ufunc == NULL) {
        return -1;
    }
    PyType_Slot slots[4];
    int sidx = 0;
    slots[sidx++] = {NPY_METH_strided_loop, (void *)loop};
    if (get_initial != NULL) {
        slots[sidx++] = {NPY_METH_get_reduction_initial, (void *)get_initial};
    }
    if (get_reduction_loop != NULL) {
        slots[sidx++] = {NPY_METH_get_reduction_loop, (void *)get_reduction_loop};
    }
    slots[sidx] = {0, NULL};

    PyArrayMethod_Spec spec = {
        ufunc_name, nin, nout, NPY_NO_CASTING, flags, dtypes, slots
    };
    int res = PyUFunc_AddLoopFromSpec_int(ufunc, &spec, 1);
    Py_DECREF(ufunc);
    return res;
}

static int
register_bf16_promoters(
        PyObject *umath,
        const char *ufunc_name,
        int nin, int nout,
        PyArrayMethod_PromoterFunction *promoter,
        bool first_input_only = false)
{
    PyObject *ufunc = PyObject_GetAttrString(umath, ufunc_name);
    if (ufunc == NULL) {
        return -1;
    }
    int nargs = nin + nout;
    PyObject *capsule = PyCapsule_New((void *)promoter, "numpy._ufunc_promoter", NULL);
    if (capsule == NULL) {
        Py_DECREF(ufunc);
        return -1;
    }

    auto register_mask = [&](int mask) -> int {
        PyObject *tup = PyTuple_New(nargs);
        if (tup == NULL) {
            return -1;
        }
        for (int j = 0; j < nargs; j++) {
            PyObject *item = (j < nin && (mask & (1 << j)))
                    ? (PyObject *)&PyArray_BFloat16DType
                    : Py_None;
            Py_INCREF(item);
            PyTuple_SET_ITEM(tup, j, item);
        }
        int res = PyUFunc_AddPromoter(ufunc, tup, capsule);
        Py_DECREF(tup);
        return res;
    };

    int res = 0;
    if (first_input_only) {
        res = register_mask(1);
    }
    else {
        /* Register most-specific masks first (decreasing popcount) for NumPy's greedy promoter scan. */
        for (int pop = nin; pop >= 1 && res == 0; pop--) {
            for (int mask = (1 << nin) - 1; mask >= 1 && res == 0; mask--) {
                int count = 0;
                for (int b = 0; b < nin; b++) {
                    count += (mask >> b) & 1;
                }
                if (count == pop) {
                    res = register_mask(mask);
                }
            }
        }
    }

    Py_DECREF(capsule);
    Py_DECREF(ufunc);
    return res;
}

}  // namespace

extern "C" NPY_NO_EXPORT int
init_bfloat16_ufuncs(PyObject *umath)
{
    PyArray_DTypeMeta *u_bf_bf[] = {&PyArray_BFloat16DType, &PyArray_BFloat16DType};
    PyArray_DTypeMeta *u_bf_bool[] = {&PyArray_BFloat16DType, &PyArray_BoolDType};
    PyArray_DTypeMeta *b_bf_bf_bf[] = {
        &PyArray_BFloat16DType, &PyArray_BFloat16DType, &PyArray_BFloat16DType
    };
    PyArray_DTypeMeta *b_bf_bf_bool[] = {
        &PyArray_BFloat16DType, &PyArray_BFloat16DType, &PyArray_BoolDType
    };
    PyArray_DTypeMeta *divmod_dtypes[] = {
        &PyArray_BFloat16DType, &PyArray_BFloat16DType,
        &PyArray_BFloat16DType, &PyArray_BFloat16DType
    };
    PyArray_DTypeMeta *modf_dtypes[] = {
        &PyArray_BFloat16DType, &PyArray_BFloat16DType, &PyArray_BFloat16DType
    };
    PyArray_DTypeMeta *frexp_dtypes[] = {
        &PyArray_BFloat16DType, &PyArray_BFloat16DType, &PyArray_IntDType
    };
    PyArray_DTypeMeta *ldexp_int_dtypes[] = {
        &PyArray_BFloat16DType, &PyArray_IntDType, &PyArray_BFloat16DType
    };
    PyArray_DTypeMeta *ldexp_i64_dtypes[] = {
        &PyArray_BFloat16DType, &PyArray_Int64DType, &PyArray_BFloat16DType
    };
    PyArray_DTypeMeta *clip_dtypes[] = {
        &PyArray_BFloat16DType, &PyArray_BFloat16DType,
        &PyArray_BFloat16DType, &PyArray_BFloat16DType
    };

    const NPY_ARRAYMETHOD_FLAGS kDefaultFlags = (NPY_ARRAYMETHOD_FLAGS)0;
    const NPY_ARRAYMETHOD_FLAGS kReorderFlags = NPY_METH_IS_REORDERABLE;
    const NPY_ARRAYMETHOD_FLAGS kNoFpErrFlags = NPY_METH_NO_FLOATINGPOINT_ERRORS;

    struct UnaryEntry {
        const char *name;
        PyArrayMethod_StridedLoop *loop;
        NPY_ARRAYMETHOD_FLAGS flags;
    };
    UnaryEntry unary_ops[] = {
        {"negative", &unary_bf16_loop<npy_bfloat16_neg>, kNoFpErrFlags},
        {"positive", &unary_bf16_loop<op_identity>, kNoFpErrFlags},
        {"absolute", &unary_bf16_loop<npy_bfloat16_abs>, kNoFpErrFlags},
        {"fabs", &unary_bf16_loop<npy_bfloat16_abs>, kNoFpErrFlags},
        {"conjugate", &unary_bf16_loop<op_identity>, kNoFpErrFlags},
        {"rint", &unary_float_bf16_loop<std::nearbyintf>, kDefaultFlags},
        {"sign", &unary_bf16_loop<op_sign>, kNoFpErrFlags},
        {"square", &unary_bf16_loop<op_square>, kDefaultFlags},
        {"reciprocal", &unary_bf16_loop<op_reciprocal>, kDefaultFlags},
        {"sqrt", &unary_float_bf16_loop<std::sqrt>, kDefaultFlags},
        {"cbrt", &unary_float_bf16_loop<std::cbrt>, kDefaultFlags},
        {"exp", &unary_float_bf16_loop<std::exp, true>, kDefaultFlags},
        {"exp2", &unary_float_bf16_loop<std::exp2, true>, kDefaultFlags},
        {"expm1", &unary_float_bf16_loop<std::expm1, true>, kDefaultFlags},
        {"log", &unary_float_bf16_loop<std::log>, kDefaultFlags},
        {"log2", &unary_float_bf16_loop<std::log2>, kDefaultFlags},
        {"log10", &unary_float_bf16_loop<std::log10>, kDefaultFlags},
        {"log1p", &unary_float_bf16_loop<std::log1p>, kDefaultFlags},
        {"sin", &unary_float_bf16_loop<std::sin>, kDefaultFlags},
        {"cos", &unary_float_bf16_loop<std::cos>, kDefaultFlags},
        {"tan", &unary_float_bf16_loop<std::tan>, kDefaultFlags},
        {"arcsin", &unary_float_bf16_loop<std::asin>, kDefaultFlags},
        {"arccos", &unary_float_bf16_loop<std::acos>, kDefaultFlags},
        {"arctan", &unary_float_bf16_loop<std::atan>, kDefaultFlags},
        {"sinh", &unary_float_bf16_loop<std::sinh, true>, kDefaultFlags},
        {"cosh", &unary_float_bf16_loop<std::cosh, true>, kDefaultFlags},
        {"tanh", &unary_float_bf16_loop<std::tanh>, kDefaultFlags},
        {"arcsinh", &unary_float_bf16_loop<std::asinh>, kDefaultFlags},
        {"arccosh", &unary_float_bf16_loop<std::acosh>, kDefaultFlags},
        {"arctanh", &unary_float_bf16_loop<std::atanh>, kDefaultFlags},
        {"deg2rad", &unary_bf16_loop<op_deg2rad>, kDefaultFlags},
        {"rad2deg", &unary_bf16_loop<op_rad2deg>, kDefaultFlags},
        {"radians", &unary_bf16_loop<op_deg2rad>, kDefaultFlags},
        {"degrees", &unary_bf16_loop<op_rad2deg>, kDefaultFlags},
        {"floor", &unary_float_bf16_loop<std::floor>, kNoFpErrFlags},
        {"ceil", &unary_float_bf16_loop<std::ceil>, kNoFpErrFlags},
        {"trunc", &unary_float_bf16_loop<std::trunc>, kNoFpErrFlags},
        {"spacing", &unary_bf16_loop<op_spacing>, kDefaultFlags},
    };
    for (const auto &e : unary_ops) {
        if (register_bf16_loop(umath, e.name, 1, 1, u_bf_bf, e.loop, NULL, e.flags) < 0 ||
            register_bf16_promoters(umath, e.name, 1, 1, &bf16_unary_promoter) < 0) {
            return -1;
        }
    }

    UnaryEntry unary_bool_ops[] = {
        {"isfinite", &unary_bf16_to_bool_loop<npy_bfloat16_isfinite>, kNoFpErrFlags},
        {"isinf", &unary_bf16_to_bool_loop<npy_bfloat16_isinf>, kNoFpErrFlags},
        {"isnan", &unary_bf16_to_bool_loop<npy_bfloat16_isnan>, kNoFpErrFlags},
        {"signbit", &unary_bf16_to_bool_loop<npy_bfloat16_signbit>, kNoFpErrFlags},
        {"logical_not", &unary_bf16_to_bool_loop<npy_bfloat16_iszero>, kNoFpErrFlags},
    };
    for (const auto &e : unary_bool_ops) {
        if (register_bf16_loop(umath, e.name, 1, 1, u_bf_bool, e.loop, NULL, e.flags) < 0) {
            return -1;
        }
    }

    struct BinaryEntry {
        const char *name;
        PyArrayMethod_StridedLoop *loop;
        PyArrayMethod_GetReductionInitial *get_initial;
        NPY_ARRAYMETHOD_FLAGS flags;
    };
    BinaryEntry binary_ops[] = {
        {"add", &add_bf16_loop, &add_get_reduction_initial, kReorderFlags},
        {"subtract", &binary_bf16_loop<op_subtract>, NULL, kDefaultFlags},
        {"multiply", &multiply_bf16_loop, &multiply_get_reduction_initial, kReorderFlags},
        {"divide", &binary_bf16_loop<op_divide>, NULL, kDefaultFlags},
        {"floor_divide", &binary_bf16_loop<op_floor_divide>, NULL, kDefaultFlags},
        {"remainder", &binary_bf16_loop<op_remainder>, NULL, kDefaultFlags},
        {"fmod", &binary_float_bf16_loop<std::fmod>, NULL, kDefaultFlags},
        {"power", &binary_float_bf16_loop<std::pow, true>, NULL, kDefaultFlags},
        {"heaviside", &binary_bf16_loop<op_heaviside>, NULL, kNoFpErrFlags},
        {"logaddexp", &binary_bf16_loop<op_logaddexp>, NULL, kDefaultFlags},
        {"logaddexp2", &binary_bf16_loop<op_logaddexp2>, NULL, kDefaultFlags},
        {"maximum", &binary_bf16_loop<op_maximum>, NULL, kReorderFlags},
        {"minimum", &binary_bf16_loop<op_minimum>, NULL, kReorderFlags},
        {"fmax", &binary_bf16_loop<op_fmax>, NULL, kReorderFlags},
        {"fmin", &binary_bf16_loop<op_fmin>, NULL, kReorderFlags},
        {"arctan2", &binary_float_bf16_loop<std::atan2>, NULL, kDefaultFlags},
        {"hypot", &binary_float_bf16_loop<std::hypot, true>, NULL, kDefaultFlags},
        {"copysign", &binary_bf16_loop<npy_bfloat16_copysign>, NULL, kNoFpErrFlags},
        {"nextafter", &binary_bf16_loop<npy_bfloat16_nextafter>, NULL, kDefaultFlags},
        {"matmul", &matmul_bf16_loop, NULL, kDefaultFlags},
        {"vecdot", &vecdot_bf16_loop, NULL, kDefaultFlags},
        {"matvec", &matvec_bf16_loop, NULL, kDefaultFlags},
        {"vecmat", &vecmat_bf16_loop, NULL, kDefaultFlags},
    };
    for (const auto &e : binary_ops) {
        if (register_bf16_loop(umath, e.name, 2, 1, b_bf_bf_bf,
                          e.loop, e.get_initial, e.flags) < 0 ||
            register_bf16_promoters(umath, e.name, 2, 1, &bf16_nary_promoter) < 0) {
            return -1;
        }
    }
    /* float_power always promotes to at least float64. */
    if (register_bf16_promoters(umath, "float_power", 2, 1, &bf16_float_power_promoter) < 0) {
        return -1;
    }

    BinaryEntry cmp_ops[] = {
        {"equal", &binary_bf16_to_bool_loop<npy_bfloat16_eq>, NULL, kNoFpErrFlags},
        {"not_equal", &binary_bf16_to_bool_loop<npy_bfloat16_ne>, NULL, kNoFpErrFlags},
        {"less", &binary_bf16_to_bool_loop<npy_bfloat16_lt>, NULL, kNoFpErrFlags},
        {"less_equal", &binary_bf16_to_bool_loop<npy_bfloat16_le>, NULL, kNoFpErrFlags},
        {"greater", &binary_bf16_to_bool_loop<npy_bfloat16_gt>, NULL, kNoFpErrFlags},
        {"greater_equal", &binary_bf16_to_bool_loop<npy_bfloat16_ge>, NULL, kNoFpErrFlags},
    };
    for (const auto &e : cmp_ops) {
        if (register_bf16_loop(umath, e.name, 2, 1, b_bf_bf_bool, e.loop, NULL, e.flags) < 0 ||
            register_bf16_promoters(umath, e.name, 2, 1, &bf16_comparison_promoter) < 0) {
            return -1;
        }
    }

    BinaryEntry logical_ops[] = {
        {"logical_and", &binary_bf16_to_bool_loop<op_logical_and>, NULL, kNoFpErrFlags},
        {"logical_or", &binary_bf16_to_bool_loop<op_logical_or>, NULL, kNoFpErrFlags},
        {"logical_xor", &binary_bf16_to_bool_loop<op_logical_xor>, NULL, kNoFpErrFlags},
    };
    for (const auto &e : logical_ops) {
        if (register_bf16_loop(umath, e.name, 2, 1, b_bf_bf_bool, e.loop, NULL, e.flags) < 0) {
            return -1;
        }
    }

    if (register_bf16_loop(umath, "divmod", 2, 2, divmod_dtypes,
                      &divmod_bf16_loop, NULL, kDefaultFlags) < 0 ||
        register_bf16_promoters(umath, "divmod", 2, 2, &bf16_nary_promoter) < 0 ||
        register_bf16_loop(umath, "minimummaximum", 2, 2, divmod_dtypes,
                      &minimummaximum_bf16_loop, NULL, kReorderFlags,
                      &minimummaximum_bf16_get_reduction_loop) < 0 ||
        register_bf16_promoters(umath, "minimummaximum", 2, 2, &bf16_nary_promoter) < 0 ||
        register_bf16_loop(umath, "modf", 1, 2, modf_dtypes,
                      &modf_bf16_loop, NULL, kNoFpErrFlags) < 0 ||
        register_bf16_promoters(umath, "modf", 1, 2, &bf16_unary_promoter) < 0 ||
        register_bf16_loop(umath, "frexp", 1, 2, frexp_dtypes,
                      &frexp_bf16_loop, NULL, kNoFpErrFlags) < 0 ||
        register_bf16_promoters(umath, "frexp", 1, 2, &bf16_frexp_promoter) < 0 ||
        register_bf16_loop(umath, "ldexp", 2, 1, ldexp_int_dtypes,
                      &ldexp_bf16_loop<npy_int>, NULL, kDefaultFlags) < 0 ||
        (&PyArray_IntDType != &PyArray_Int64DType &&
         register_bf16_loop(umath, "ldexp", 2, 1, ldexp_i64_dtypes,
                       &ldexp_bf16_loop<npy_int64>, NULL, kDefaultFlags) < 0) ||
        register_bf16_promoters(umath, "ldexp", 2, 1, &bf16_ldexp_promoter,
                           /*first_input_only=*/true) < 0 ||
        register_bf16_loop(umath, "clip", 3, 1, clip_dtypes,
                      &clip_bf16_loop, NULL, kNoFpErrFlags) < 0 ||
        register_bf16_promoters(umath, "clip", 3, 1, &bf16_nary_promoter) < 0) {
        return -1;
    }

    return 0;
}
