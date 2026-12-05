#include "fast_loop_macros.h"
#include "loops.h"
#include "loops_utils.h"

#include "simd/simd.h"
#include "simd/simd.hpp"
#include <hwy/highway.h>

#include "numpy/halffloat.h"

#include <cmath>
#include <iterator>

namespace hn = hwy::HWY_NAMESPACE;

/*
 * Normalized sinc, sin(pi*x) / (pi*x).
 *
 * |x| = n + r is split exactly with n = rint(|x|) and |r| <= 1/2, and the
 * sign (-1)**n is folded into r as sgn*|x| - sgn*n, which is +0 rather than
 * -0 at odd integers. With t = r*r, sin(pi*r) / (pi*r) = 1 + t*Q(t) where Q
 * is a truncated Taylor series, so that sinc(x) = 1 + t*Q(t) for n == 0 and
 * (r + r*t*Q(t)) / |x| otherwise. All values above int_min are integers, so
 * |x| is clamped to it to avoid overflow, which also maps +-inf to +0.
 */
template <typename T>
struct sinc_data;

template <>
struct sinc_data<npy_float> {
    static constexpr npy_float int_min = 0x1.0p+24f;
    // (-1)**k * pi**(2k) / (2k+1)!, highest degree first
    static constexpr npy_float coef[] = {
        0x1.37471ap-13f, -0x1.33816ap-9f, 0x1.ac6806p-6f,
        -0x1.86a8e4p-3f, 0x1.9f9cb4p-1f, -0x1.a51a66p+0f,
    };
};

template <>
struct sinc_data<npy_double> {
    static constexpr npy_double int_min = 0x1.0p+53;
    // (-1)**k * pi**(2k) / (2k+1)!, highest degree first
    static constexpr npy_double coef[] = {
        0x1.79788684225eap-33, -0x1.f5f9d970ca6dfp-28, 0x1.0fc992ff39e13p-22,
        -0x1.d42498d1ce099p-18, 0x1.374719fab3915p-13, -0x1.33816aa4607abp-9,
        0x1.ac6805cf350a6p-6, -0x1.86a8e4720db67p-3, 0x1.9f9cb402bc46cp-1,
        -0x1.a51a6625307d3p+0,
    };
};

template <typename T>
static inline T
scalar_sinc(T x)
{
    using D = sinc_data<T>;
    const T ax = std::isgreater(std::fabs(x), D::int_min) ?
                 D::int_min : std::fabs(x);
    const T n = std::rint(ax);
    const T half_n = T(0.5) * n;
    const T sgn = 1 - 4 * (half_n - std::floor(half_n));
    const T r = sgn * ax - sgn * n;
    const T t = r * r;
    T q = D::coef[0];
    for (size_t i = 1; i < std::size(D::coef); i++) {
        q = q * t + D::coef[i];
    }
    const T tq = t * q;
    return n == 0 ? 1 + tq : (r + r * tq) / ax;
}

#if NPY_SIMD_FMA3
template <typename T>
static void HWY_ATTR SIMD_MSVC_NOINLINE
simd_sinc(const T *src, npy_intp ssrc, T *dst, npy_intp sdst, npy_intp len)
{
    using D = sinc_data<T>;
    const hn::ScalableTag<T> d;
    const hn::RebindToSigned<decltype(d)> di;
    using vec_t = hn::Vec<decltype(d)>;
    using TI = hn::TFromD<decltype(di)>;

    const vec_t zeros = hn::Zero(d);
    const vec_t ones = hn::Set(d, T(1));
    const vec_t halfs = hn::Set(d, T(0.5));
    const vec_t fours = hn::Set(d, T(4));
    const vec_t int_min = hn::Set(d, D::int_min);

    const int lanes = hn::Lanes(d);
    const auto src_index = hn::Mul(hn::Iota(di, 0), hn::Set(di, (TI)ssrc));
    const auto dst_index = hn::Mul(hn::Iota(di, 0), hn::Set(di, (TI)sdst));

    for (; len > 0; len -= lanes, src += ssrc * lanes, dst += sdst * lanes) {
        vec_t x;
        if (ssrc == 1) {
            x = hn::LoadN(d, src, len);
        }
        else {
            x = hn::GatherIndexN(d, src, src_index, len);
        }
        // Eliminate NaN to avoid FP invalid exception
        const auto nan_mask = hn::IsNaN(x);
        const vec_t ax = hn::Min(hn::Abs(hn::IfThenZeroElse(nan_mask, x)),
                                 int_min);
        const vec_t n = hn::Round(ax);
        const vec_t half_n = hn::Mul(n, halfs);
        const vec_t sgn = hn::NegMulAdd(
                fours, hn::Sub(half_n, hn::Floor(half_n)), ones);
        const vec_t r = hn::Sub(hn::Mul(sgn, ax), hn::Mul(sgn, n));
        const vec_t t = hn::Mul(r, r);
        vec_t q = hn::Set(d, D::coef[0]);
        for (size_t i = 1; i < std::size(D::coef); i++) {
            q = hn::MulAdd(q, t, hn::Set(d, D::coef[i]));
        }
        const vec_t tq = hn::Mul(t, q);
        // n == 0 includes x == 0 and the unused lanes of the tail
        const auto n_zero = hn::Eq(n, zeros);
        vec_t out = hn::Div(hn::MulAdd(r, tq, r),
                            hn::IfThenElse(n_zero, ones, ax));
        out = hn::IfThenElse(n_zero, hn::Add(ones, tq), out);
        out = hn::IfThenElse(nan_mask, x, out);

        if (sdst == 1) {
            hn::StoreN(out, d, dst, len);
        }
        else {
            hn::ScatterIndexN(out, d, dst, dst_index, len);
        }
        npyv_cleanup();
    }
}
#endif  // NPY_SIMD_FMA3

/*
 * Normalized sinc, sin(pi*x) / (pi*x), evaluated as sin(pi*r) / (pi*|x|)
 * with the exact reduction r = (-1)**n * (|x| - n), n = rint(|x|), for longdouble.
 */
static npy_longdouble
longdouble_sinc(npy_longdouble x)
{
    if (x == 0) {
        return 1;
    }
    const npy_longdouble int_min = 1.329227995784915872903807060280344576e36L;
    const npy_longdouble ax = std::isgreater(npy_fabsl(x), int_min) ?
                              int_min : npy_fabsl(x);
    const npy_longdouble n = npy_rintl(ax);
    const npy_longdouble half_n = 0.5l * n;
    const npy_longdouble sgn = 1 - 4 * (half_n - npy_floorl(half_n));
    const npy_longdouble r = sgn * ax - sgn * n;
    return npy_sinl(NPY_PIl * r) / (NPY_PIl * ax);
}

/*
 * Taylor coefficients (-1)**k / (2k+1)! of sin(u) / u in u**2 up to the first
 * one below machine epsilon (IEEE quad for longdouble), highest degree first.
 */
template <typename T>
struct sinc_complex_data;

template <>
struct sinc_complex_data<npy_float> {
    static constexpr npy_float pi = NPY_PIf;
    static constexpr npy_float inv_pi = NPY_1_PIf;
    static constexpr npy_float coef[] = {
        -2.50521084e-8f, 2.75573192e-6f, -1.98412698e-4f, 8.33333333e-3f,
        -1.66666667e-1f, 1.0f,
    };
    static void csin(npy_float re, npy_float im, npy_float *s)
    {
        const npy_cfloat z = npy_csinf(npy_cpackf(re, im));
        s[0] = npy_crealf(z);
        s[1] = npy_cimagf(z);
    }
};

template <>
struct sinc_complex_data<npy_double> {
    static constexpr npy_double pi = NPY_PI;
    static constexpr npy_double inv_pi = NPY_1_PI;
    static constexpr npy_double coef[] = {
        -8.2206352466243297e-18, 2.8114572543455208e-15, -7.6471637318198165e-13,
        1.6059043836821615e-10, -2.5052108385441719e-8, 2.7557319223985891e-6,
        -1.9841269841269841e-4, 8.3333333333333333e-3, -1.6666666666666667e-1,
        1.0,
    };
    static void csin(npy_double re, npy_double im, npy_double *s)
    {
        const npy_cdouble z = npy_csin(npy_cpack(re, im));
        s[0] = npy_creal(z);
        s[1] = npy_cimag(z);
    }
};

template <>
struct sinc_complex_data<long double> {
    static constexpr long double pi = NPY_PIl;
    static constexpr long double inv_pi = NPY_1_PIl;
    static constexpr long double coef[] = {
        -1.21612504155351794962997468569229215e-34L,
        1.13099628864477169315587645769383170e-31L,
        -9.18368986379554614842571683647391340e-29L,
        6.44695028438447339619485321920468721e-26L,
        -3.86817017063068403771691193152281232e-23L,
        1.95729410633912612308475743735054304e-20L,
        -8.22063524662432971695598123687228075e-18L,
        2.81145725434552076319894558301032002e-15L,
        -7.64716373181981647590113198578807044e-13L,
        1.60590438368216145993923771701549479e-10L,
        -2.50521083854417187750521083854417188e-8L,
        2.75573192239858906525573192239858907e-6L,
        -1.98412698412698412698412698412698413e-4L,
        8.33333333333333333333333333333333333e-3L,
        -1.66666666666666666666666666666666667e-1L,
        1.0L,
    };
    static void csin(long double re, long double im, long double *s)
    {
        const npy_clongdouble z = npy_csinl(npy_cpackl(re, im));
        s[0] = npy_creall(z);
        s[1] = npy_cimagl(z);
    }
};

/*
 * Normalized sinc, sin(pi*z) / (pi*z), using the exact reduction
 * sin(pi*z) = (-1)**n * sin(pi*(z - n)) with n = rint(Re(z)), and the
 * Taylor series in (pi*z)**2 for |pi*z| < 1.
 */
template <typename T>
static inline void
complex_sinc(const T *x, T *r)
{
    using D = sinc_complex_data<T>;
    const T xr = x[0];
    const T xi = x[1];
    if (std::hypot(xr, xi) < D::inv_pi) {
        const T ur = D::pi * xr;
        const T ui = D::pi * xi;
        const T wr = ur * ur - ui * ui;
        const T wi = 2 * ur * ui;
        const size_t n = std::size(D::coef);
        T sr = D::coef[0], si = 0;
        for (size_t k = 1; k < n; k++) {
            const T tr = sr * wr - si * wi + D::coef[k];
            si = sr * wi + si * wr;
            sr = tr;
        }
        /* +0 for real z */
        r[0] = sr;
        r[1] = si + 0;
        return;
    }
    if (std::isinf(xr) && std::isfinite(xi)) {
        r[0] = 0;
        r[1] = 0;
        return;
    }
    const T n = std::rint(xr);
    const T half_n = T(0.5) * n;
    const T sgn = 1 - 4 * (half_n - std::floor(half_n));
    T s[2];
    D::csin(D::pi * (xr - n), D::pi * xi, s);
    /* (s / pi) / z, using the same algorithm as complex division */
    const T ar = sgn * D::inv_pi * s[0];
    const T ai = sgn * D::inv_pi * s[1];
    if (std::fabs(xr) >= std::fabs(xi)) {
        const T rat = xi / xr;
        const T scl = T(1) / (xr + xi * rat);
        r[0] = (ar + ai * rat) * scl;
        r[1] = (ai - ar * rat) * scl;
    }
    else {
        const T rat = xr / xi;
        const T scl = T(1) / (xi + xr * rat);
        r[0] = (ar * rat + ai) * scl;
        r[1] = (ai * rat - ar) * scl;
    }
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(HALF_sinc)(char **args, npy_intp const *dimensions,
                                  npy_intp const *steps,
                                  void *NPY_UNUSED(data))
{
    UNARY_LOOP
    {
        const npy_float in1 = npy_half_to_float(*(npy_half *)ip1);
        *(npy_half *)op1 = npy_float_to_half(scalar_sinc(in1));
    }
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(FLOAT_sinc)(char **args, npy_intp const *dimensions,
                                   npy_intp const *steps,
                                   void *NPY_UNUSED(data))
{
#if NPY_SIMD_FMA3
    npy_intp len = dimensions[0];

    if (is_mem_overlap(args[0], steps[0], args[1], steps[1], len) ||
        !npyv_loadable_stride_f32(steps[0]) ||
        !npyv_storable_stride_f32(steps[1])) {
        UNARY_LOOP
        {
            simd_sinc((npy_float *)ip1, 1, (npy_float *)op1, 1, 1);
        }
    }
    else {
        const npy_float *src = (npy_float *)args[0];
        npy_float *dst = (npy_float *)args[1];
        const npy_intp ssrc = steps[0] / (npy_intp)sizeof(npy_float);
        const npy_intp sdst = steps[1] / (npy_intp)sizeof(npy_float);

        simd_sinc(src, ssrc, dst, sdst, len);
    }
#else
    UNARY_LOOP
    {
        *(npy_float *)op1 = scalar_sinc(*(npy_float *)ip1);
    }
#endif
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(DOUBLE_sinc)(char **args, npy_intp const *dimensions,
                                    npy_intp const *steps,
                                    void *NPY_UNUSED(data))
{
#if NPY_SIMD_FMA3 && NPY_SIMD_F64
    npy_intp len = dimensions[0];

    if (is_mem_overlap(args[0], steps[0], args[1], steps[1], len) ||
        !npyv_loadable_stride_f64(steps[0]) ||
        !npyv_storable_stride_f64(steps[1])) {
        UNARY_LOOP
        {
            simd_sinc((npy_double *)ip1, 1, (npy_double *)op1, 1, 1);
        }
    }
    else {
        const npy_double *src = (npy_double *)args[0];
        npy_double *dst = (npy_double *)args[1];
        const npy_intp ssrc = steps[0] / (npy_intp)sizeof(npy_double);
        const npy_intp sdst = steps[1] / (npy_intp)sizeof(npy_double);

        simd_sinc(src, ssrc, dst, sdst, len);
    }
#else
    UNARY_LOOP
    {
        *(npy_double *)op1 = scalar_sinc(*(npy_double *)ip1);
    }
#endif
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(LONGDOUBLE_sinc)(char **args, npy_intp const *dimensions,
                                        npy_intp const *steps,
                                        void *NPY_UNUSED(data))
{
    UNARY_LOOP
    {
        *(npy_longdouble *)op1 = longdouble_sinc(*(npy_longdouble *)ip1);
    }
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(CFLOAT_sinc)(char **args, npy_intp const *dimensions,
                                    npy_intp const *steps,
                                    void *NPY_UNUSED(data))
{
    UNARY_LOOP
    {
        complex_sinc((npy_float *)ip1, (npy_float *)op1);
    }
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(CDOUBLE_sinc)(char **args, npy_intp const *dimensions,
                                     npy_intp const *steps,
                                     void *NPY_UNUSED(data))
{
    UNARY_LOOP
    {
        complex_sinc((npy_double *)ip1, (npy_double *)op1);
    }
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(CLONGDOUBLE_sinc)(char **args, npy_intp const *dimensions,
                                         npy_intp const *steps,
                                         void *NPY_UNUSED(data))
{
    UNARY_LOOP
    {
        complex_sinc((npy_longdouble *)ip1, (npy_longdouble *)op1);
    }
}
