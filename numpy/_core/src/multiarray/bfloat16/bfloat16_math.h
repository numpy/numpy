#ifndef NUMPY_CORE_SRC_MULTIARRAY_BFLOAT16_BFLOAT16_MATH_H_
#define NUMPY_CORE_SRC_MULTIARRAY_BFLOAT16_BFLOAT16_MATH_H_

#include "numpy/npy_common.h"
#include "numpy/npy_math.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef npy_uint16 npy_bfloat16;

/* BFloat16 constants (1 sign, 8 exponent bias 127, 7 mantissa) */
#define NPY_BFLOAT16_PZERO               ((npy_bfloat16)0x0000u)
#define NPY_BFLOAT16_NZERO               ((npy_bfloat16)0x8000u)
#define NPY_BFLOAT16_ONE                 ((npy_bfloat16)0x3f80u)
#define NPY_BFLOAT16_NEGONE              ((npy_bfloat16)0xbf80u)
#define NPY_BFLOAT16_TWO                 ((npy_bfloat16)0x4000u)
#define NPY_BFLOAT16_PINF                ((npy_bfloat16)0x7f80u)
#define NPY_BFLOAT16_NINF                ((npy_bfloat16)0xff80u)
#define NPY_BFLOAT16_NAN                 ((npy_bfloat16)0x7fc0u)
#define NPY_BFLOAT16_MAX                 ((npy_bfloat16)0x7f7fu)  /* 0x1.fep+127 */
#define NPY_BFLOAT16_MIN                 ((npy_bfloat16)0xff7fu)  /* -0x1.fep+127 */
#define NPY_BFLOAT16_EPS                 ((npy_bfloat16)0x3c00u)  /* 2^-7 = 0.0078125 */
#define NPY_BFLOAT16_SMALLEST_NORMAL     ((npy_bfloat16)0x0080u)  /* 2^-126 */
#define NPY_BFLOAT16_SMALLEST_SUBNORMAL  ((npy_bfloat16)0x0001u)  /* 2^-133 */

static inline npy_bfloat16
npy_bfloat16_byteswap(npy_bfloat16 bf)
{
    return (npy_bfloat16)((bf >> 8) | (bf << 8));
}

static inline int
npy_bfloat16_isnan(npy_bfloat16 bf)
{
    return (bf & 0x7fffu) > 0x7f80u;
}

static inline int
npy_bfloat16_isinf(npy_bfloat16 bf)
{
    return (bf & 0x7fffu) == 0x7f80u;
}

static inline int
npy_bfloat16_isfinite(npy_bfloat16 bf)
{
    return (bf & 0x7f80u) != 0x7f80u;
}

static inline int
npy_bfloat16_iszero(npy_bfloat16 bf)
{
    return (bf & 0x7fffu) == 0;
}

static inline int
npy_bfloat16_signbit(npy_bfloat16 bf)
{
    return (bf & 0x8000u) != 0;
}

static inline npy_bfloat16
npy_bfloat16_neg(npy_bfloat16 bf)
{
    return (npy_bfloat16)(bf ^ 0x8000u);
}

static inline npy_bfloat16
npy_bfloat16_abs(npy_bfloat16 bf)
{
    return (npy_bfloat16)(bf & 0x7fffu);
}

static inline npy_bfloat16
npy_bfloat16_copysign(npy_bfloat16 x, npy_bfloat16 y)
{
    return (npy_bfloat16)((x & 0x7fffu) | (y & 0x8000u));
}

static inline float
npy_bfloat16_to_float(npy_bfloat16 bf)
{
    uint32_t bits = ((uint32_t)bf) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline double
npy_bfloat16_to_double(npy_bfloat16 bf)
{
    return (double)npy_bfloat16_to_float(bf);
}

/*
 * Round-to-nearest-even float32 -> bfloat16, preserving NaN sign as qNaN.
 */
static inline npy_bfloat16
npy_float_to_bfloat16(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t abs_u = u & 0x7fffffffu;
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounded = (u + (0x7fffu + lsb)) >> 16;
    uint32_t nan_val = ((u & 0x80000000u) >> 16) | 0x7fc0u;
    return (npy_bfloat16)(abs_u > 0x7f800000u ? nan_val : rounded);
}

static inline npy_bfloat16
npy_float_to_bfloat16_checked(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    npy_bfloat16 res = npy_float_to_bfloat16(f);
    if (npy_bfloat16_isinf(res) && (u & 0x7f800000u) != 0x7f800000u) {
        npy_set_floatstatus_overflow();
    }
    return res;
}

static inline float
npy_float_round_to_odd(float f, int moved_away_from_zero)
{
    uint32_t fbits;
    memcpy(&fbits, &f, sizeof(fbits));
    if ((fbits & 1u) == 0u) {
        fbits += moved_away_from_zero ? (uint32_t)-1 : 1u;
        memcpy(&f, &fbits, sizeof(f));
    }
    return f;
}

/* Single-rounded double -> bfloat16 via round-to-odd narrowing to float32. */
static inline npy_bfloat16
npy_double_to_bfloat16(double d)
{
    if (isnan(d)) {
        uint64_t dbits;
        memcpy(&dbits, &d, sizeof(dbits));
        return (npy_bfloat16)(((dbits >> 48) & 0x8000u) | 0x7fc0u);
    }
    float f = (float)d;
    if (isfinite(f) && (double)f != d) {
        f = npy_float_round_to_odd(f, ((double)f > d) == (d > 0.0));
    }
    return npy_float_to_bfloat16(f);
}

static inline npy_bfloat16
npy_double_to_bfloat16_checked(double d)
{
    uint64_t dbits;
    memcpy(&dbits, &d, sizeof(dbits));
    npy_bfloat16 res = npy_double_to_bfloat16(d);
    if (npy_bfloat16_isinf(res) &&
        (dbits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL) {
        npy_set_floatstatus_overflow();
    }
    return res;
}

/* Single-rounded long double -> bfloat16 via round-to-odd narrowing to float32. */
static inline npy_bfloat16
npy_longdouble_to_bfloat16(long double ld)
{
    if (isnan(ld)) {
        return signbit(ld) ? (npy_bfloat16)0xffc0u : NPY_BFLOAT16_NAN;
    }
    float f = (float)ld;
    if (isfinite(f) && (long double)f != ld) {
        f = npy_float_round_to_odd(f, ((long double)f > ld) == (ld > 0.0L));
    }
    return npy_float_to_bfloat16(f);
}

static inline npy_bfloat16
npy_longdouble_to_bfloat16_checked(long double ld)
{
    npy_bfloat16 res = npy_longdouble_to_bfloat16(ld);
    if (npy_bfloat16_isinf(res) && isfinite(ld)) {
        npy_set_floatstatus_overflow();
    }
    return res;
}

/* Single-rounded uint64 -> bfloat16 via round-to-odd narrowing to float32. */
static inline npy_bfloat16
npy_uint64_to_bfloat16(uint64_t v)
{
    float f = (float)v;
    /* If f == 2^64, it rounded up from v <= 2^64-1, so step down by 1 ULP. */
    if (f >= 18446744073709551616.0f) {
        f = npy_float_round_to_odd(f, 1);
    }
    else {
        uint64_t back = (uint64_t)f;
        if (back != v) {
            f = npy_float_round_to_odd(f, back > v);
        }
    }
    return npy_float_to_bfloat16(f);
}

/*
 * Single-rounded int64 -> bfloat16.
 */
static inline npy_bfloat16
npy_int64_to_bfloat16(int64_t v)
{
    if (v < 0) {
        uint64_t mag = (uint64_t)(-(v + 1)) + 1u;
        return npy_bfloat16_neg(npy_uint64_to_bfloat16(mag));
    }
    return npy_uint64_to_bfloat16((uint64_t)v);
}

static inline int
npy_bfloat16_eq(npy_bfloat16 a, npy_bfloat16 b)
{
    if (npy_bfloat16_isnan(a) || npy_bfloat16_isnan(b)) {
        return 0;
    }
    return (a == b) || (((a | b) & 0x7fffu) == 0);
}

static inline int
npy_bfloat16_ne(npy_bfloat16 a, npy_bfloat16 b)
{
    return !npy_bfloat16_eq(a, b);
}

static inline int
npy_bfloat16_lt(npy_bfloat16 a, npy_bfloat16 b)
{
    return npy_bfloat16_to_float(a) < npy_bfloat16_to_float(b);
}

static inline int
npy_bfloat16_le(npy_bfloat16 a, npy_bfloat16 b)
{
    return npy_bfloat16_to_float(a) <= npy_bfloat16_to_float(b);
}

static inline int
npy_bfloat16_gt(npy_bfloat16 a, npy_bfloat16 b)
{
    return npy_bfloat16_to_float(a) > npy_bfloat16_to_float(b);
}

static inline int
npy_bfloat16_ge(npy_bfloat16 a, npy_bfloat16 b)
{
    return npy_bfloat16_to_float(a) >= npy_bfloat16_to_float(b);
}

/*
 * Total ordering for sorting (NaNs sort to the end).
 */
static inline int
npy_bfloat16_compare(npy_bfloat16 a, npy_bfloat16 b)
{
    int a_nan = npy_bfloat16_isnan(a);
    int b_nan = npy_bfloat16_isnan(b);
    if (a_nan) {
        return b_nan ? 0 : 1;
    }
    if (b_nan) {
        return -1;
    }
    float fa = npy_bfloat16_to_float(a);
    float fb = npy_bfloat16_to_float(b);
    if (fa < fb) {
        return -1;
    }
    if (fa > fb) {
        return 1;
    }
    return 0;
}

static inline npy_bfloat16
npy_bfloat16_nextafter(npy_bfloat16 x, npy_bfloat16 y)
{
    if (npy_bfloat16_isnan(x)) {
        return x;
    }
    if (npy_bfloat16_isnan(y)) {
        return y;
    }
    if (npy_bfloat16_eq(x, y)) {
        return y;
    }
    if (npy_bfloat16_iszero(x)) {
        return npy_bfloat16_signbit(y) ? (npy_bfloat16)0x8001u
                                       : (npy_bfloat16)0x0001u;
    }
    float fx = npy_bfloat16_to_float(x);
    float fy = npy_bfloat16_to_float(y);
    if ((fx < fy) == (fx > 0.0f)) {
        return (npy_bfloat16)(x + 1u);
    }
    else {
        return (npy_bfloat16)(x - 1u);
    }
}

static inline npy_bfloat16
npy_bfloat16_spacing(npy_bfloat16 x)
{
    if (npy_bfloat16_isnan(x) || npy_bfloat16_isinf(x)) {
        return NPY_BFLOAT16_NAN;
    }
    if (npy_bfloat16_iszero(x)) {
        return NPY_BFLOAT16_SMALLEST_SUBNORMAL;
    }
    npy_bfloat16 ax = npy_bfloat16_abs(x);
    if (ax == NPY_BFLOAT16_MAX) {
        return npy_bfloat16_signbit(x) ? NPY_BFLOAT16_NINF : NPY_BFLOAT16_PINF;
    }
    npy_bfloat16 next = npy_bfloat16_nextafter(ax, NPY_BFLOAT16_PINF);
    float diff = npy_bfloat16_to_float(next) - npy_bfloat16_to_float(ax);
    npy_bfloat16 res = npy_float_to_bfloat16(diff);
    return npy_bfloat16_signbit(x) ? npy_bfloat16_neg(res) : res;
}

#ifdef __cplusplus
}
#endif

#endif  /* NUMPY_CORE_SRC_MULTIARRAY_BFLOAT16_BFLOAT16_MATH_H_ */
