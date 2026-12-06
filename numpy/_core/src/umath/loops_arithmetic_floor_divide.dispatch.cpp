/*
 * Floor division of contiguous integer blocks with Highway.
 *
 * The kernels are only built for dispatch targets that have native integer
 * vector division (currently SVE), see numpy/_core/meson.build. On all other
 * targets, and when the CPU doesn't support any of them, the entry points
 * return 0 and the caller falls back to its scalar loops.
 *
 * Corner cases follow the scalar loops in loops_arithmetic.dispatch.c.src:
 * dividing by zero yields 0 and raises the divide-by-zero flag, and
 * INT_MIN // -1 yields INT_MIN and raises the overflow flag.
 */
#define _UMATHMODULE
#define _MULTIARRAYMODULE
#define NPY_NO_DEPRECATED_API NPY_API_VERSION

#include "numpy/ndarraytypes.h"
#include "numpy/npy_math.h"

#include "npy_cpu_dispatch.h"
#include "loops_arithmetic_floor_divide.dispatch.h"

#ifdef NPY_MTARGETS_CURRENT

#include <hwy/highway.h>
#include <limits>

namespace hn = hwy::HWY_NAMESPACE;

// Turns a truncated quotient into a floored one: subtract one when the signs
// differ and there is a remainder.
template <typename V>
static HWY_INLINE V
floor_adjust(V quo, V a, V b, V vzero, V vone)
{
    const auto rem = hn::Sub(a, hn::Mul(quo, b));
    const auto diff_sign = hn::Xor(hn::Gt(a, vzero), hn::Gt(b, vzero));
    return hn::Sub(quo, hn::IfThenElse(hn::And(diff_sign, hn::Ne(rem, vzero)),
                                       vone, vzero));
}

// Floor-divides a contiguous block of len elements; args holds (src1, src2,
// dst) in ufunc inner-loop layout. When kScalarDivisor is set, src2 holds a
// single element that divides every element of src1.
template <typename T, bool kScalarDivisor>
static HWY_ATTR int
floor_divide_contig(char **args, npy_intp len)
{
    const hn::ScalableTag<T> d;
    const npy_intp vstep = (npy_intp)hn::Lanes(d);
    const T *HWY_RESTRICT src1 = reinterpret_cast<const T *>(args[0]);
    const T *HWY_RESTRICT src2 = reinterpret_cast<const T *>(args[1]);
    T *HWY_RESTRICT dst = reinterpret_cast<T *>(args[2]);
    constexpr bool kSigned = T(-1) < T(0);
    constexpr T kMin = std::numeric_limits<T>::min();
    const T scalar = kScalarDivisor ? *src2 : T(0);
    const auto vzero = hn::Zero(d);
    const auto vone = hn::Set(d, T(1));
    const auto vneg_one = hn::Set(d, T(-1));
    const auto vmin = hn::Set(d, kMin);
    const auto vs = hn::Set(d, scalar);
    const auto no_lanes = hn::Eq(vzero, vone);

    npy_intp i = 0;
    if (kScalarDivisor && scalar != T(0) && !(kSigned && scalar == T(-1))) {
        // Common case: the divisor can neither be zero nor cause an overflow
        for (; i + vstep <= len; i += vstep) {
            const auto a = hn::LoadU(d, src1 + i);
            auto quo = hn::Div(a, vs);
            if constexpr (kSigned) {
                quo = floor_adjust(quo, a, vs, vzero, vone);
            }
            hn::StoreU(quo, d, dst + i);
        }
    }
    else {
        // Some divisors may be zero or INT_MIN // -1 may overflow. Keep those
        // lanes out of the division, fix up their results and only raise the
        // floating point flags once, after the loop.
        auto any_zero = no_lanes;
        auto any_overflow = no_lanes;
        for (; i + vstep <= len; i += vstep) {
            const auto a = hn::LoadU(d, src1 + i);
            const auto b = kScalarDivisor ? vs : hn::LoadU(d, src2 + i);
            const auto bzero = hn::Eq(b, vzero);
            auto overflow = no_lanes;
            if constexpr (kSigned) {
                overflow = hn::And(hn::Eq(a, vmin), hn::Eq(b, vneg_one));
            }
            any_zero = hn::Or(any_zero, bzero);
            any_overflow = hn::Or(any_overflow, overflow);
            const auto safe_b = hn::IfThenElse(hn::Or(bzero, overflow), vone, b);
            auto quo = hn::Div(a, safe_b);
            if constexpr (kSigned) {
                quo = floor_adjust(quo, a, safe_b, vzero, vone);
            }
            quo = hn::IfThenZeroElse(bzero, quo);  // x // 0 == 0
            if constexpr (kSigned) {
                quo = hn::IfThenElse(overflow, vmin, quo);  // INT_MIN // -1 == INT_MIN
            }
            hn::StoreU(quo, d, dst + i);
        }
        if (!hn::AllFalse(d, any_zero)) {
            npy_set_floatstatus_divbyzero();
        }
        if (!hn::AllFalse(d, any_overflow)) {
            npy_set_floatstatus_overflow();
        }
    }

    for (; i < len; ++i) {
        const T a = src1[i];
        const T b = kScalarDivisor ? scalar : src2[i];
        if (b == 0) {
            npy_set_floatstatus_divbyzero();
            dst[i] = 0;
        }
        else if (kSigned && a == kMin && b == T(-1)) {
            npy_set_floatstatus_overflow();
            dst[i] = kMin;
        }
        else {
            T r = a / b;
            if ((a > 0) != (b > 0) && r * b != a) {
                --r;
            }
            dst[i] = r;
        }
    }
    return 1;
}

extern "C" {

#define NPY_HWY_FLOOR_DIVIDE_ENTRY(NAME, T8, T16, T32, T64)                     \
    NPY_VISIBILITY_HIDDEN int NPY_CPU_DISPATCH_CURFX(NAME)(                     \
            int elem_size, int scalar_divisor, char **args, npy_intp len)       \
    {                                                                           \
        if (scalar_divisor) {                                                   \
            /* 8/16-bit scalars keep the caller's npyv path */                  \
            switch (elem_size) {                                                \
            case 4: return floor_divide_contig<T32, true>(args, len);           \
            case 8: return floor_divide_contig<T64, true>(args, len);           \
            }                                                                   \
        }                                                                       \
        else {                                                                  \
            switch (elem_size) {                                                \
            case 1: return floor_divide_contig<T8, false>(args, len);           \
            case 2: return floor_divide_contig<T16, false>(args, len);          \
            case 4: return floor_divide_contig<T32, false>(args, len);          \
            case 8: return floor_divide_contig<T64, false>(args, len);          \
            }                                                                   \
        }                                                                       \
        return 0;                                                               \
    }

NPY_HWY_FLOOR_DIVIDE_ENTRY(npy_hwy_floor_divide_contig,
                           int8_t, int16_t, int32_t, int64_t)
NPY_HWY_FLOOR_DIVIDE_ENTRY(npy_hwy_floor_divide_unsigned_contig,
                           uint8_t, uint16_t, uint32_t, uint64_t)

}  // extern "C"

#else  // baseline build: only dispatch to the target-specific kernels

extern "C" {

NPY_CPU_DISPATCH_DECLARE_XB(int npy_hwy_floor_divide_contig,
        (int elem_size, int scalar_divisor, char **args, npy_intp len))
NPY_CPU_DISPATCH_DECLARE_XB(int npy_hwy_floor_divide_unsigned_contig,
        (int elem_size, int scalar_divisor, char **args, npy_intp len))

#define NPY_HWY_FLOOR_DIVIDE_TRAMPOLINE(NAME)                                   \
    NPY_VISIBILITY_HIDDEN int NAME(                                             \
            int elem_size, int scalar_divisor, char **args, npy_intp len)       \
    {                                                                           \
        int handled = 0;                                                        \
        NPY_CPU_DISPATCH_CALL_XB(handled = NAME, (elem_size, scalar_divisor,   \
                                                  args, len));                  \
        return handled;                                                         \
    }

NPY_HWY_FLOOR_DIVIDE_TRAMPOLINE(npy_hwy_floor_divide_contig)
NPY_HWY_FLOOR_DIVIDE_TRAMPOLINE(npy_hwy_floor_divide_unsigned_contig)

}  // extern "C"

#endif  // NPY_MTARGETS_CURRENT
