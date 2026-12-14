#include "fast_loop_macros.h"
#include "loops.h"
#include "loops_utils.h"

#include "common.hpp"
#include "simd/simd.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iterator>
#include <type_traits>
#include <utility>

// anonymous namespace for ODR since this source is compiled multiple times
// based on the dispatch targets
namespace {
using namespace np::simd;

/*
 * Normalized sinc, sin(pi*x) / (pi*x).
 *
 * |x| = n + r is split exactly with n = rint(|x|) and |r| <= 1/2, and the
 * sign (-1)**n is folded into r as sgn*|x| - sgn*n, which is +0 rather than
 * -0 at odd integers. With t = r*r, sin(pi*r) / (pi*r) = 1 + t*Q(t) where Q
 * is a truncated Taylor series, so that sinc(x) = 1 + t*Q(t) for n == 0 and
 * (r + r*t*Q(t)) / |x| otherwise. All values above kIntMin are integers, so
 * |x| is clamped to it to avoid overflow, which also maps +-inf to +0.
 * For long double, sin(pi*r) is evaluated with std::sin instead.
 */
template <typename T>
struct SincData;

template <>
struct SincData<float> {
    static constexpr float kIntMin = 0x1.0p+23f;
    // (-1)**k * pi**(2k) / (2k+1)!, highest degree first
    static constexpr float kCoef[] = {
        0x1.37471ap-13f, -0x1.33816ap-9f, 0x1.ac6806p-6f,
        -0x1.86a8e4p-3f, 0x1.9f9cb4p-1f, -0x1.a51a66p+0f,
    };
};

template <>
struct SincData<double> {
    static constexpr double kIntMin = 0x1.0p+52;
    // (-1)**k * pi**(2k) / (2k+1)!, highest degree first
    static constexpr double kCoef[] = {
        0x1.79788684225eap-33, -0x1.f5f9d970ca6dfp-28, 0x1.0fc992ff39e13p-22,
        -0x1.d42498d1ce099p-18, 0x1.374719fab3915p-13, -0x1.33816aa4607abp-9,
        0x1.ac6805cf350a6p-6, -0x1.86a8e4720db67p-3, 0x1.9f9cb402bc46cp-1,
        -0x1.a51a6625307d3p+0,
    };
};

#if NPY_SIZEOF_LONGDOUBLE != NPY_SIZEOF_DOUBLE
template <>
struct SincData<long double> {
    static constexpr long double kIntMin =
            1.329227995784915872903807060280344576e36L;
    static constexpr long double kPi = NPY_PIl;
};
#endif

#if NPY_HWY
// Horner's method, unrolled at compile time
template <typename V, typename T, size_t N, size_t... I>
NPY_FINLINE V
horner(const V &t, const T (&coef)[N], std::index_sequence<I...>)
{
    V q = Set(coef[0]);
    ((q = hn::MulAdd(q, t, Set(coef[I + 1]))), ...);
    return q;
}
#endif

template <typename T>
struct Sinc {
    using LaneType = T;

    NPY_FINLINE T operator()(T x) const
    {
        using D = SincData<T>;
        if (std::isnan(x)) {
            return x;
        }
        const T ax =
                std::isgreater(std::fabs(x), D::kIntMin) ? D::kIntMin : std::fabs(x);
        const T n = std::rint(ax);
        const T half_n = T(0.5) * n;
        const T sgn = 1 - 4 * (half_n - std::floor(half_n));
        const T r = sgn * ax - sgn * n;
        if constexpr (std::is_same_v<T, long double>) {
            return ax == 0 ? 1 : std::sin(D::kPi * r) / (D::kPi * ax);
        }
        else {
            const T t = r * r;
            T q = D::kCoef[0];
            for (size_t i = 1; i < std::size(D::kCoef); i++) {
                q = q * t + D::kCoef[i];
            }
            const T tq = t * q;
            return n == 0 ? 1 + tq : (r + r * tq) / ax;
        }
    }

#if NPY_HWY
    template <class X = T, typename = std::enable_if_t<kSupportLane<X>>>
    NPY_FINLINE Vec<X> operator()(const Vec<X> &x) const
    {
        using D = SincData<X>;
        using U = hwy::MakeUnsigned<X>;
        using V = Vec<X>;
        constexpr X kOne = 1;
        const V zeros = Zero<X>();
        const V ones = Set(kOne);
        const V int_min = Set(D::kIntMin);
        // Eliminate NaN to avoid FP invalid exception
        const Mask<X> nan_mask = hn::IsNaN(x);
        const V ax = Min(Abs(hn::IfThenZeroElse(nan_mask, x)), int_min);
        // ax + kIntMin rounds to the nearest even integer, and its lowest
        // mantissa bit is the parity of n
        const V big = Add(ax, int_min);
        const V n = Sub(big, int_min);
        const V odd = BitCast<X>(hn::ShiftLeft<sizeof(X) * 8 - 1>(BitCast<U>(big)));
        // + 0 turns -0 at odd integers into +0
        const V r = Add(Xor(Sub(ax, n), odd), zeros);
        const V t = Mul(r, r);
        constexpr size_t kDeg = std::size(D::kCoef) - 1;
        const V q = horner(t, D::kCoef, std::make_index_sequence<kDeg>());
        const V tq = Mul(t, q);
        // n == 0 includes x == 0 and the unused lanes of the tail
        const Mask<X> n_zero = Eq(n, zeros);
        const V out = Div(hn::MulAdd(r, tq, r), hn::IfThenElse(n_zero, ones, ax));
        return hn::IfThenElse(nan_mask, x, hn::MaskedAddOr(out, n_zero, ones, tq));
    }
#endif
};

/*
 * Taylor coefficients (-1)**k / (2k+1)! of sin(u) / u in u**2 up to the first
 * one below machine epsilon (IEEE quad for longdouble), highest degree first.
 */
template <>
struct SincData<std::complex<float>> {
    static constexpr float kPi = NPY_PIf;
    static constexpr float kInvPi = NPY_1_PIf;
    static constexpr float kCoef[] = {
        -2.50521084e-8f, 2.75573192e-6f, -1.98412698e-4f, 8.33333333e-3f,
        -1.66666667e-1f, 1.0f,
    };
};

template <>
struct SincData<std::complex<double>> {
    static constexpr double kPi = NPY_PI;
    static constexpr double kInvPi = NPY_1_PI;
    static constexpr double kCoef[] = {
        -8.2206352466243297e-18, 2.8114572543455208e-15, -7.6471637318198165e-13,
        1.6059043836821615e-10, -2.5052108385441719e-8, 2.7557319223985891e-6,
        -1.9841269841269841e-4, 8.3333333333333333e-3, -1.6666666666666667e-1,
        1.0,
    };
};

#if NPY_SIZEOF_LONGDOUBLE != NPY_SIZEOF_DOUBLE
template <>
struct SincData<std::complex<long double>> {
    static constexpr long double kPi = NPY_PIl;
    static constexpr long double kInvPi = NPY_1_PIl;
    static constexpr long double kCoef[] = {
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
};
#endif

/*
 * Normalized sinc, sin(pi*z) / (pi*z), using the exact reduction
 * sin(pi*z) = (-1)**n * sin(pi*(z - n)) with n = rint(Re(z)), and the
 * Taylor series in (pi*z)**2 for |pi*z| < 1.
 */
template <typename T>
inline void
complex_sinc(const T *x, T *r)
{
    using D = SincData<std::complex<T>>;
    const T xr = x[0];
    const T xi = x[1];
    if (std::isnan(xr) || std::isnan(xi)) {
        r[0] = xr + xi;
        r[1] = xr + xi;
        return;
    }
    if (std::fabs(xr) < D::kInvPi && std::fabs(xi) < D::kInvPi &&
        xr * xr + xi * xi < D::kInvPi * D::kInvPi) {
        const T ur = D::kPi * xr;
        const T ui = D::kPi * xi;
        const T wr = ur * ur - ui * ui;
        const T wi = 2 * ur * ui;
        const size_t n = std::size(D::kCoef);
        T sr = D::kCoef[0], si = 0;
        for (size_t k = 1; k < n; k++) {
            const T tr = sr * wr - si * wi + D::kCoef[k];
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
    const std::complex<T> s = std::sin(std::complex<T>(D::kPi * (xr - n), D::kPi * xi));
    /* (s / pi) / z, using the same algorithm as complex division */
    const T ar = sgn * D::kInvPi * s.real();
    const T ai = sgn * D::kInvPi * s.imag();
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

template <typename OP, typename T = typename OP::LaneType>
NPY_NOINLINE void
unary_contig(const OP &op, const T *src, T *dst, npy_intp len)
{
#if NPY_HWY
    if constexpr (kSupportLane<T>) {
        const npy_intp nlanes = Lanes<T>();
        for (; len >= nlanes; len -= nlanes, src += nlanes, dst += nlanes) {
            StoreU(op(LoadU(src)), dst);
        }
        if (len > 0) {
            StoreN(op(LoadN(src, len)), dst, len);
        }
        return;
    }
#endif
    for (npy_intp i = 0; i < len; ++i) {
        dst[i] = op(src[i]);
    }
}

template <typename OP, typename T = typename OP::LaneType>
NPY_FINLINE void
unary_op(const OP &op, char **args, npy_intp const *dimensions, npy_intp const *steps)
{
    npy_intp len = dimensions[0];
    npy_intp sin = steps[0], sout = steps[1];
    char *in = args[0], *out = args[1];
    const bool overlap = is_mem_overlap(args[0], sin, args[1], sout, len);
    const bool contig_in = !overlap && sin == sizeof(T);
    const bool contig_out = !overlap && sout == sizeof(T);
    if (NPY_LIKELY(contig_in && contig_out)) {
        unary_contig(op, (const T *)in, (T *)out, len);
        return;
    }
    // only the non-contiguous or overlapping sides go through a contiguous buffer
    constexpr npy_intp kBufferLen = 4096 / sizeof(T);
#if NPY_HWY
    HWY_ALIGN
#endif
    T buffer[kBufferLen];
    for (npy_intp processed = 0; processed < len;) {
        npy_intp chunk = std::min(kBufferLen, len - processed);
        const T *src = buffer;
        T *dst = contig_out ? reinterpret_cast<T *>(out) : buffer;
        if (contig_in) {
            src = reinterpret_cast<const T *>(in);
            in += chunk * sin;
        }
        else {
            for (npy_intp i = 0; i < chunk; ++i, in += sin) {
                buffer[i] = *reinterpret_cast<const T *>(in);
            }
        }
        unary_contig(op, src, dst, chunk);
        if (contig_out) {
            out += chunk * sout;
        }
        else {
            for (npy_intp i = 0; i < chunk; ++i, out += sout) {
                *reinterpret_cast<T *>(out) = buffer[i];
            }
        }
        processed += chunk;
    }
}
}  // namespace

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(HALF_sinc)(char **args, npy_intp const *dimensions,
                                  npy_intp const *steps, void *NPY_UNUSED(data))
{
    // convert to float in blocks and reuse the float kernel
    const npy_intp len = dimensions[0];
    const npy_intp sin = steps[0], sout = steps[1];
    char *in = args[0], *out = args[1];
    constexpr npy_intp kBufferLen = 4096 / sizeof(float);
#if NPY_HWY
    HWY_ALIGN
#endif
    float buffer[kBufferLen];
    for (npy_intp processed = 0; processed < len;) {
        const npy_intp chunk = std::min(kBufferLen, len - processed);
        for (npy_intp i = 0; i < chunk; ++i, in += sin) {
            buffer[i] = float(*(np::Half *)in);
        }
        unary_contig(Sinc<float>(), buffer, buffer, chunk);
        for (npy_intp i = 0; i < chunk; ++i, out += sout) {
            *(np::Half *)out = np::Half(buffer[i]);
        }
        processed += chunk;
    }
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(FLOAT_sinc)(char **args, npy_intp const *dimensions,
                                   npy_intp const *steps, void *NPY_UNUSED(data))
{
    unary_op(Sinc<float>(), args, dimensions, steps);
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(DOUBLE_sinc)(char **args, npy_intp const *dimensions,
                                    npy_intp const *steps, void *NPY_UNUSED(data))
{
    unary_op(Sinc<double>(), args, dimensions, steps);
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(LONGDOUBLE_sinc)(char **args, npy_intp const *dimensions,
                                        npy_intp const *steps, void *NPY_UNUSED(data))
{
    unary_op(Sinc<npy_longdouble>(), args, dimensions, steps);
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(CFLOAT_sinc)(char **args, npy_intp const *dimensions,
                                    npy_intp const *steps, void *NPY_UNUSED(data))
{
    UNARY_LOOP
    {
        complex_sinc((float *)ip1, (float *)op1);
    }
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(CDOUBLE_sinc)(char **args, npy_intp const *dimensions,
                                     npy_intp const *steps, void *NPY_UNUSED(data))
{
    UNARY_LOOP
    {
        complex_sinc((double *)ip1, (double *)op1);
    }
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(CLONGDOUBLE_sinc)(char **args, npy_intp const *dimensions,
                                         npy_intp const *steps, void *NPY_UNUSED(data))
{
    UNARY_LOOP
    {
        complex_sinc((npy_longdouble *)ip1, (npy_longdouble *)op1);
    }
}
