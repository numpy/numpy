/*
 * Vectorized ldexp with Highway.
 *
 * On x86-64 this ufunc already has an AVX-512 path in
 * loops_exponent_log.dispatch.c.src. Everywhere else, including all AArch64
 * CPUs, it runs through scalar libc calls. The kernels below give the dispatch
 * targets listed in numpy/_core/meson.build the same coverage, for float32 and
 * float64.
 *
 * The kernel is exact, it returns the same values as the scalar loop:
 * ldexp(x, n) is computed with multiplications by powers of two only, so the
 * result is rounded once, by the last multiplication. That multiplication also
 * raises the underflow and overflow flags, as scalar ldexp does. Zero,
 * infinity and NaN are passed through unchanged.
 *
 * This file only provides the dispatch variants, there is no baseline build.
 * The caller in loops_exponent_log.dispatch.c.src dispatches to them when the
 * CPU supports one of the targets and keeps using its scalar loop otherwise.
 */
#define _UMATHMODULE
#define _MULTIARRAYMODULE
#define NPY_NO_DEPRECATED_API NPY_API_VERSION

#include "numpy/ndarraytypes.h"
#include "numpy/npy_math.h"

#include "npy_cpu_dispatch.h"
#include "loops_ldexp.dispatch.h"

#ifdef NPY_MTARGETS_CURRENT

#include <hwy/highway.h>
#include <cstdint>

namespace hn = hwy::HWY_NAMESPACE;

// Format constants of the two floating-point types the kernels support.
template <class T>
struct fp_format;

template <>
struct fp_format<float> {
    static constexpr int mant_bits = 23;
    static constexpr int bias = 127;
    static constexpr float max_power = 0x1p127f;   // 2**127
    static constexpr float sub_scale = 0x1p-102f;  // 2**(mant_bits + 2 - bias)
    static constexpr uint32_t exp_bits = 0xFF;
};

template <>
struct fp_format<double> {
    static constexpr int mant_bits = 52;
    static constexpr int bias = 1023;
    static constexpr double max_power = 0x1p1023;  // 2**1023
    static constexpr double sub_scale = 0x1p-969;  // 2**(mant_bits + 2 - bias)
    static constexpr uint64_t exp_bits = 0x7FF;
};

// The cases the fast path of ldexp_vec does not cover: x or the result is zero,
// subnormal, infinite or NaN, or the result overflows or underflows. Same
// sequence as musl's scalbn: scale x with exact powers of two while n is
// outside the range of the exponent field, then multiply by a power of two
// built from the exponent field. All intermediate products are exact, so only
// the last multiplication rounds. It raises the overflow and underflow flags,
// as scalar ldexp does, and no other flags for any input.
// n is clamped to +-4096 first, which does not change the result, because
// x * 2**4096 overflows and x * 2**-4096 underflows for every finite nonzero x.
template <class D>
static HWY_INLINE hn::Vec<D>
ldexp_slow(D d, hn::Vec<D> x, hn::Vec<hn::Rebind<int32_t, D>> n32)
{
    using TF = hn::TFromD<D>;
    using TI = hwy::MakeSigned<TF>;
    using F = fp_format<TF>;
    const hn::Rebind<TI, D> di;
    const hn::Rebind<int32_t, D> di32;

    const auto limit = hn::Set(di32, 4096);
    n32 = hn::Min(hn::Max(n32, hn::Neg(limit)), limit);
    hn::Vec<hn::Rebind<TI, D>> n;
    if constexpr (sizeof(TF) == 8) {
        n = hn::PromoteTo(di, n32);
    }
    else {
        n = n32;
    }

    const auto one = hn::Set(d, TF(1));
    const auto bias = hn::Set(di, TI(F::bias));
    const auto bias_m1 = hn::Set(di, TI(F::bias - 1));

    // n above the largest exponent: shrink x by 2**bias, at most twice
    const auto up = hn::Set(d, F::max_power);
    for (int i = 0; i < 2; ++i) {
        const auto too_big = hn::Gt(n, bias);
        x = hn::Mul(x, hn::IfThenElse(hn::RebindMask(d, too_big), up, one));
        n = hn::Sub(n, hn::IfThenElseZero(too_big, bias));
    }
    n = hn::Min(n, bias);
    // n below the smallest normal exponent: grow x by 2**(mant_bits + 2 - bias),
    // at most twice, the same factor musl's scalbn uses. It leaves mant_bits + 1
    // spare bits, which keeps the intermediate products exact for every x whose
    // result is not zero, so the last multiplication rounds only once.
    const auto down = hn::Set(d, F::sub_scale);
    const auto step = hn::Set(di, TI(F::bias - 2 - F::mant_bits));
    for (int i = 0; i < 2; ++i) {
        const auto too_small = hn::Lt(n, hn::Neg(bias_m1));
        x = hn::Mul(x, hn::IfThenElse(hn::RebindMask(d, too_small), down, one));
        n = hn::Add(n, hn::IfThenElseZero(too_small, step));
    }
    n = hn::Max(n, hn::Neg(bias_m1));

    // the exponent field of 2**n is n + bias, the fraction is zero
    const auto power = hn::BitCast(d, hn::Shl(hn::Add(n, bias), hn::Set(di, TI(F::mant_bits))));
    return hn::Mul(x, power);
}

// x * 2**n, correctly rounded. A normal x with a normal result only needs its
// exponent field incremented, which is exact. Everything else goes through
// ldexp_slow. The slow path is also computed for lanes that do not need it,
// which is harmless because it raises no flags for them.
template <class D>
static HWY_INLINE hn::Vec<D>
ldexp_vec(D d, hn::Vec<D> x, hn::Vec<hn::Rebind<int32_t, D>> n32)
{
    using TF = hn::TFromD<D>;
    using TU = hwy::MakeUnsigned<TF>;
    using F = fp_format<TF>;
    const hn::Rebind<TU, D> du;

    // Any |n| of emax - 1 or more overflows or underflows every normal x, so
    // clamping first cannot change the fast path result and keeps the shifted n
    // below the width of the exponent field. Subnormal inputs can give a
    // finite result for such n, so the slow path gets the unclamped n.
    const auto n_in = n32;
    const auto limit = hn::Set(hn::Rebind<int32_t, D>(), F::exp_bits - 1);
    n32 = hn::Min(hn::Max(n32, hn::Neg(limit)), limit);
    hn::Vec<hn::Rebind<TU, D>> n;
    if constexpr (sizeof(TF) == 8) {
        n = hn::BitCast(du, hn::PromoteTo(hn::Rebind<hwy::MakeSigned<TF>, D>(), n32));
    }
    else {
        n = hn::BitCast(du, n32);
    }

    const TU emax = static_cast<TU>(F::exp_bits);
    const auto min_exponent = hn::Set(du, static_cast<TU>(1) << F::mant_bits);
    const auto max_exponent = hn::Set(du, static_cast<TU>(emax - 1) << F::mant_bits);
    const auto shift = hn::Shl(n, hn::Set(du, TU(F::mant_bits)));
    const auto bits = hn::BitCast(du, x);
    const auto exponent = hn::And(bits, hn::Set(du, emax << F::mant_bits));
    const auto result_exponent = hn::Add(exponent, shift);
    // unsigned wraparound puts the values below the smallest and above the
    // largest valid exponent field out of range as well
    const auto x_is_normal = hn::Lt(hn::Sub(exponent, min_exponent), max_exponent);
    const auto in_range = hn::Lt(hn::Sub(result_exponent, min_exponent), max_exponent);
    const auto fast = hn::And(x_is_normal, in_range);
    const auto fast_result = hn::BitCast(d, hn::Add(bits, shift));
    if (HWY_UNLIKELY(!hn::AllTrue(d, hn::RebindMask(d, fast)))) {
        return hn::IfThenElse(hn::RebindMask(d, fast), fast_result, ldexp_slow(d, x, n_in));
    }
    return fast_result;
}

// The caller only dispatches to this loop for contiguous inputs. The output may
// be strided, it is stored with ScatterIndexN then, using index vectors built
// once before the loop.
template <class D>
static HWY_INLINE void
store_strided(hn::Vec<D> v, D d, hn::TFromD<D> *p, npy_intp stride,
              hn::Vec<hn::RebindToSigned<D>> index, npy_intp n)
{
    if (stride == 1) {
        hn::StoreN(v, d, p, n);
    }
    else {
        hn::ScatterIndexN(v, d, p, index, n);
    }
}

template <class D>
static HWY_ATTR void
ldexp_loop(D d, const hn::TFromD<D> *x, const int32_t *n, bool n_is_scalar,
           hn::TFromD<D> *out, npy_intp so, npy_intp len)
{
    using TI = hwy::MakeSigned<hn::TFromD<D>>;
    const hn::Rebind<TI, D> di;
    const hn::Rebind<int32_t, D> di32;
    const npy_intp lanes = hn::Lanes(d);
    const auto index_out = hn::Mul(hn::Iota(di, 0), hn::Set(di, TI(so)));
    // a scalar exponent is broadcast, otherwise it is loaded from the array
    const auto scalar_n = hn::Set(di32, n_is_scalar ? n[0] : 0);
    for (; len > 0; len -= lanes, x += lanes, n += n_is_scalar ? 0 : lanes, out += so * lanes) {
        const auto vn = n_is_scalar ? scalar_n : hn::LoadN(di32, n, len);
        store_strided(ldexp_vec(d, hn::LoadN(d, x, len), vn), d, out, so, index_out, len);
    }
}

extern "C" {

#define NPY_HWY_LDEXP_ENTRY(NAME, T)                                           \
    NPY_VISIBILITY_HIDDEN int NPY_CPU_DISPATCH_CURFX(NAME)(                     \
            char **args, npy_intp len, npy_intp const *steps)                   \
    {                                                                           \
        const hn::ScalableTag<T> d;                                             \
        ldexp_loop(d, (const T *)args[0], (const int32_t *)args[1],             \
                   steps[1] == 0, (T *)args[2],                               \
                   steps[2] / (npy_intp)sizeof(T), len);                        \
        return 1;                                                               \
    }

NPY_HWY_LDEXP_ENTRY(npy_hwy_ldexp_f32, float)
NPY_HWY_LDEXP_ENTRY(npy_hwy_ldexp_f64, double)

}  // extern "C"

#endif  // NPY_MTARGETS_CURRENT
