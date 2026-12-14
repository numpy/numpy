#include <limits>

#include "numpy/npy_math.h"
#include "loops_utils.h"
#include "loops.h"
#include "simd/simd.hpp"

/**
 * numpy.absolute for complex64 and complex128: |re + j*im|, computed as
 * max(|re|, |im|) * sqrt(1 + (min/max)^2) to avoid overflow, with the
 * inf/nan rules of npy_hypot.
 *
 * Complex in, real out doesn't fit the T -> T loop drivers, so this file has
 * its own loop built from the same wrapper helpers.
 */

namespace {

#if NPY_HWY
using namespace np::simd;

template <typename T>
HWY_ATTR Vec<T>
CAbsolute(Vec<T> re, Vec<T> im)
{
    const Vec<T> inf = Set(std::numeric_limits<T>::infinity());
    const Vec<T> nan = Set(std::numeric_limits<T>::quiet_NaN());
    const Vec<T> one = Set(T(1));

    re = Abs(re);
    im = Abs(im);
    // if either part is inf, the result is inf, even if the other is nan
    const Mask<T> re_inf = Eq(re, inf);
    const Mask<T> im_inf = Eq(im, inf);
    im = IfThenElse(re_inf, inf, im);
    re = IfThenElse(im_inf, inf, re);
    // otherwise, if either part is nan, the result is nan
    const Mask<T> re_nan = IsNaN(re);
    const Mask<T> im_nan = IsNaN(im);
    im = IfThenElse(re_nan, nan, im);
    re = IfThenElse(im_nan, nan, re);

    const Vec<T> larger = Max(re, im);
    const Vec<T> smaller = Min(im, re);
    // ratio = smaller / larger, or 0 where that would be 0/0 or inf/inf;
    // those lanes divide by 1 instead so they raise no FP exception
    const Mask<T> no_div = Or(Eq(larger, Zero<T>()), Eq(smaller, inf));
    const Vec<T> ratio = hn::IfThenZeroElse(
            no_div, Div(smaller, IfThenElse(no_div, one, larger)));
    const Vec<T> hypot = Sqrt(MulAdd(ratio, ratio, one));
    return Mul(hypot, larger);
}

/// `ssrc` is in elements of T, so 2 for contiguous complex input.
template <typename T>
HWY_ATTR void
CAbsoluteLoop(const T *src, ptrdiff_t ssrc, T *dst, ptrdiff_t sdst, npy_intp len)
{
    const npy_intp vstep = static_cast<npy_intp>(Lanes<T>());

    if (ssrc == 2 && sdst == 1) {
        for (; len >= vstep; len -= vstep, src += 2 * vstep, dst += vstep) {
            Vec<T> re, im;
            LoadInterleaved2(src, re, im);
            StoreU(CAbsolute<T>(re, im), dst);
        }
    }
    else {
        for (; len >= vstep; len -= vstep, src += ssrc * vstep, dst += sdst * vstep) {
            const Vec<T> re = LoadStrided(src, ssrc);
            const Vec<T> im = LoadStrided(src + 1, ssrc);
            StoreStrided(CAbsolute<T>(re, im), dst, sdst);
        }
    }
    if (len > 0) {
        const size_t n = static_cast<size_t>(len);
        const Vec<T> re = LoadStridedN(src, ssrc, n);
        const Vec<T> im = LoadStridedN(src + 1, ssrc, n);
        StoreStridedN(CAbsolute<T>(re, im), dst, sdst, n);
    }
}
#endif  // NPY_HWY

template <typename T>
void
CAbsoluteUfunc(char **args, npy_intp const *dimensions, npy_intp const *steps)
{
    npy_intp len = dimensions[0];
#if NPY_HWY
    if constexpr (kSupportLane<T>) {
        if (!is_mem_overlap(args[0], steps[0], args[1], steps[1], len) &&
            IsLoadableStride<T>(steps[0]) && IsStorableStride<T>(steps[1])) {
            const ptrdiff_t ssrc = steps[0] / static_cast<ptrdiff_t>(sizeof(T));
            const ptrdiff_t sdst = steps[1] / static_cast<ptrdiff_t>(sizeof(T));
            CAbsoluteLoop<T>(reinterpret_cast<const T *>(args[0]), ssrc,
                             reinterpret_cast<T *>(args[1]), sdst, len);
            npy_clear_floatstatus_barrier((char *)&len);
            return;
        }
    }
#endif
    const char *ip = args[0];
    char *op = args[1];
    for (npy_intp i = 0; i < len; ++i, ip += steps[0], op += steps[1]) {
        const T re = ((const T *)ip)[0];
        const T im = ((const T *)ip)[1];
        if constexpr (sizeof(T) == sizeof(npy_float)) {
            *(T *)op = npy_hypotf(re, im);
        }
        else {
            *(T *)op = npy_hypot(re, im);
        }
    }
}

}  // namespace

NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(CFLOAT_absolute)(
        char **args, npy_intp const *dimensions, npy_intp const *steps,
        void *NPY_UNUSED(func))
{
    CAbsoluteUfunc<npy_float>(args, dimensions, steps);
}

NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(CDOUBLE_absolute)(
        char **args, npy_intp const *dimensions, npy_intp const *steps,
        void *NPY_UNUSED(func))
{
    CAbsoluteUfunc<npy_double>(args, dimensions, steps);
}
