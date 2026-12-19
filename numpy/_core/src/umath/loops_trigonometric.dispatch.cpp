#include "fast_loop_macros.h"
#include "loops.h"
#include "loops_utils.h"

#include "simd/simd.h"
#include "simd/simd.hpp" 
#include <hwy/highway.h>

namespace hn = hwy::HWY_NAMESPACE;

/*
 * Vectorized sine/cosine for binary32 (float32):
 * (1) Range-reduce modulo pi using Cody-Waite (3-part FP32 constant) for
 *     |x| <= 2^17 (131072.0f), mapping both sin and cos to a single odd
 *     degree-9 Horner polynomial on [-pi/2, pi/2] instead of evaluating both
 *     sine and cosine polynomials and blending by quadrant.
 * (2) Sign parity comes from the LSB of the rounded quotient index (and the
 *     input sign bit for sin, preserving -0.0f).
 * (3) Per-lane deterministic fallback for |x| > 2^17:
 *       - 2^17 < |x| <= 2^27: vectorized FP64 modulo-pi path (when available)
 *       - |x| > 2^27 (incl. +-inf): scalar npy_sinf / npy_cosf
 *     Each lane selects the same path regardless of adjacent lanes or SIMD
 *     width. NaN inputs are zeroed before arithmetic to avoid spurious FP
 *     invalid exceptions and restored to NPY_NANF.
 */

#if NPY_SIMD_FMA3  // native support
typedef enum {
    SIMD_COMPUTE_SIN,
    SIMD_COMPUTE_COS
} SIMD_TRIG_OP;

const hn::ScalableTag<float> f32;
const hn::ScalableTag<int32_t> s32;
using vec_f32 = hn::Vec<decltype(f32)>;
using vec_s32 = hn::Vec<decltype(s32)>;
using opmask_t = hn::Mask<decltype(f32)>;

static constexpr float TRIG_F32_MAX_ARG = 0x1p17f;  // 131,072
static constexpr float TRIG_F64_MAX_ARG = 0x1p27f;  // 134,217,728

template <bool IS_COS>
HWY_INLINE HWY_ATTR vec_f32
simd_trig_fast_f32(vec_f32 x)
{
    const vec_f32 inv_pi = hn::Set(f32, 0x1.45f306p-2f);
    const vec_f32 magic = hn::Set(f32, 0x1.8p23f);
    const vec_f32 half = hn::Set(f32, 0.5f);
    const vec_f32 pi1 = hn::Set(f32, -0x1.921fb6p1f);
    const vec_f32 pi2 = hn::Set(f32, 0x1.777a5cp-24f);
    const vec_f32 pi3 = hn::Set(f32, 0x1.ee59dap-49f);

    const vec_f32 ax = hn::Abs(x);
    vec_f32 idx, n;
    if constexpr (IS_COS) {
        idx = hn::Add(hn::MulAdd(ax, inv_pi, half), magic);
        n = hn::Sub(hn::Sub(idx, magic), half);
    }
    else {
        idx = hn::MulAdd(ax, inv_pi, magic);
        n = hn::Sub(idx, magic);
    }

    vec_f32 r = hn::MulAdd(n, pi1, ax);
    r = hn::MulAdd(n, pi2, r);
    r = hn::MulAdd(n, pi3, r);

    const vec_f32 z = hn::Mul(r, r);
    const vec_f32 c9 = hn::Set(f32, IS_COS ? 0x1.5b2e76p-19f : 0x1.5d38b6p-19f);
    const vec_f32 c7 = hn::Set(f32, IS_COS ? -0x1.9f42eap-13f : -0x1.9f6446p-13f);
    const vec_f32 c5 = hn::Set(f32, IS_COS ? 0x1.110df4p-7f : 0x1.110e7cp-7f);
    const vec_f32 c3 = hn::Set(f32, -0x1.555548p-3f);

    vec_f32 p = hn::MulAdd(c9, z, c7);
    p = hn::MulAdd(p, z, c5);
    p = hn::MulAdd(p, z, c3);
    vec_f32 y = hn::MulAdd(hn::Mul(r, z), p, r);

    vec_s32 parity = hn::ShiftLeft<31>(hn::BitCast(s32, idx));
    if constexpr (!IS_COS) {
        const vec_s32 sgn_m = hn::Set(s32, static_cast<int32_t>(0x80000000u));
        parity = hn::Xor(parity, hn::And(hn::BitCast(s32, x), sgn_m));
    }
    return hn::BitCast(f32, hn::Xor(hn::BitCast(s32, y), parity));
}

#if HWY_HAVE_FLOAT64
template <bool IS_COS, class D64>
HWY_INLINE HWY_ATTR hn::Vec<D64>
simd_trig_f64_vec(D64 d64, hn::Vec<D64> x)
{
    using V64 = hn::Vec<D64>;
    const hn::RebindToUnsigned<D64> u64;
    const V64 inv_pi = hn::Set(d64, 0.31830988618379067154);
    const V64 magic = hn::Set(d64, 0x1.8p52);
    const V64 half = hn::Set(d64, 0.5);
    const V64 pi1 = hn::Set(d64, -3.1415926535897931160e+00);
    const V64 pi2 = hn::Set(d64, -1.2246467991473531772e-16);

    const V64 ax = hn::Abs(x);
    V64 idx, n;
    if constexpr (IS_COS) {
        idx = hn::Add(hn::MulAdd(ax, inv_pi, half), magic);
        n = hn::Sub(hn::Sub(idx, magic), half);
    }
    else {
        idx = hn::MulAdd(ax, inv_pi, magic);
        n = hn::Sub(idx, magic);
    }

    V64 r = hn::MulAdd(n, pi1, ax);
    r = hn::MulAdd(n, pi2, r);
    const V64 z = hn::Mul(r, r);
    const V64 p = hn::MulAdd(hn::Set(d64, 8.33301855357311549e-03), z,
                             hn::Set(d64, -1.66666572699356724e-01));
    const V64 q = hn::MulAdd(hn::Set(d64, 2.59983053702040608e-06), z,
                             hn::Set(d64, -1.98065859015858020e-04));
    const V64 corr = hn::MulAdd(q, hn::Mul(z, z), p);
    const V64 y = hn::MulAdd(hn::Mul(r, z), corr, r);

    auto parity = hn::ShiftLeft<63>(hn::BitCast(u64, idx));
    if constexpr (!IS_COS) {
        const auto sgn_m = hn::Set(u64, 0x8000000000000000ULL);
        parity = hn::Xor(parity, hn::And(hn::BitCast(u64, x), sgn_m));
    }
    return hn::BitCast(d64, hn::Xor(hn::BitCast(u64, y), parity));
}

template <bool IS_COS>
HWY_INLINE HWY_ATTR vec_f32
simd_trig_f64_f32(vec_f32 x)
{
    const hn::Repartition<double, decltype(f32)> d64;
    const auto lo = simd_trig_f64_vec<IS_COS>(d64, hn::PromoteLowerTo(d64, x));
    const auto hi = simd_trig_f64_vec<IS_COS>(d64, hn::PromoteUpperTo(d64, x));
    const hn::Half<decltype(f32)> hf32;
    return hn::Combine(f32, hn::DemoteTo(hf32, hi), hn::DemoteTo(hf32, lo));
}
#endif  // HWY_HAVE_FLOAT64

template <bool IS_COS>
static HWY_NOINLINE HWY_ATTR vec_f32
simd_trig_fallback_f32(vec_f32 x_in, opmask_t oob)
{
    const vec_f32 zerosf = hn::Zero(f32);
    const vec_f32 ax = hn::Abs(x_in);
#if HWY_HAVE_FLOAT64
    const opmask_t huge = hn::Gt(ax, hn::Set(f32, TRIG_F64_MAX_ARG));
    const opmask_t mid = hn::AndNot(huge, oob);
    if (hn::AllTrue(f32, mid)) {
        return simd_trig_f64_f32<IS_COS>(x_in);
    }
#else
    const opmask_t huge = oob;
#endif

    vec_f32 y = zerosf;
    if (!hn::AllTrue(f32, oob)) {
        y = simd_trig_fast_f32<IS_COS>(hn::IfThenElseZero(hn::Not(oob), x_in));
    }
#if HWY_HAVE_FLOAT64
    if (!hn::AllFalse(f32, mid)) {
        const vec_f32 safe = hn::IfThenElseZero(mid, x_in);
        y = hn::IfThenElse(mid, simd_trig_f64_f32<IS_COS>(safe), y);
    }
#endif
    if (!hn::AllFalse(f32, huge)) {
        static_assert(hn::MaxLanes(f32) <= 64,
                      "Fallback supports SIMD widths up to 2048 bits.");
        float NPY_DECL_ALIGNED(NPY_SIMD_WIDTH) in_buf[hn::MaxLanes(f32)];
        float NPY_DECL_ALIGNED(NPY_SIMD_WIDTH) out_buf[hn::MaxLanes(f32)];
        npy_uint64 huge_bits = 0;
        hn::StoreMaskBits(f32, huge, reinterpret_cast<uint8_t *>(&huge_bits));
#if HWY_IS_BIG_ENDIAN
        static_assert(hn::MaxLanes(f32) <= 8,
                      "Big-endian mask extraction limited to 256-bit SIMD.");
        huge_bits = reinterpret_cast<uint8_t *>(&huge_bits)[0];
#endif
        hn::Store(x_in, f32, in_buf);
        hn::Store(y, f32, out_buf);
        for (size_t i = 0; i < hn::Lanes(f32); ++i) {
            if ((huge_bits >> i) & 1ULL) {
                out_buf[i] = IS_COS ? npy_cosf(in_buf[i]) : npy_sinf(in_buf[i]);
            }
        }
        y = hn::Load(f32, out_buf);
    }
    return y;
}

template <bool IS_COS>
static void HWY_ATTR SIMD_MSVC_NOINLINE
simd_sincos_f32_impl(const float *src, npy_intp ssrc, float *dst,
                     npy_intp sdst, npy_intp len)
{
    const vec_f32 zerosf = hn::Zero(f32);
    const vec_f32 nanf = hn::Set(f32, NPY_NANF);
    const vec_f32 max_f32 = hn::Set(f32, TRIG_F32_MAX_ARG);

    const npy_intp lanes = hn::Lanes(f32);
    const vec_s32 src_index = hn::Mul(hn::Iota(s32, 0), hn::Set(s32, ssrc));
    const vec_s32 dst_index = hn::Mul(hn::Iota(s32, 0), hn::Set(s32, sdst));

    for (; len > 0; len -= lanes, src += ssrc * lanes, dst += sdst * lanes) {
        vec_f32 x_in = (ssrc == 1)
                ? hn::LoadN(f32, src, len)
                : hn::GatherIndexN(f32, src, src_index, len);

        const opmask_t nnan_mask = hn::Not(hn::IsNaN(x_in));
        // Zero NaN lanes before arithmetic to avoid spurious FP invalid flags.
        const vec_f32 x_safe = hn::IfThenElse(nnan_mask, x_in, zerosf);
        const opmask_t oob = hn::Gt(hn::Abs(x_safe), max_f32);

        vec_f32 y = HWY_LIKELY(hn::AllFalse(f32, oob))
                ? simd_trig_fast_f32<IS_COS>(x_safe)
                : simd_trig_fallback_f32<IS_COS>(x_safe, oob);
        y = hn::IfThenElse(nnan_mask, y, nanf);

        if (sdst == 1) {
            hn::StoreN(y, f32, dst, len);
        }
        else {
            hn::ScatterIndexN(y, f32, dst, dst_index, len);
        }
        npyv_cleanup();
    }
}

static void HWY_ATTR SIMD_MSVC_NOINLINE
simd_sincos_f32(const float *src, npy_intp ssrc, float *dst, npy_intp sdst,
                npy_intp len, SIMD_TRIG_OP trig_op)
{
    if (trig_op == SIMD_COMPUTE_COS) {
        simd_sincos_f32_impl<true>(src, ssrc, dst, sdst, len);
    }
    else {
        simd_sincos_f32_impl<false>(src, ssrc, dst, sdst, len);
    }
}
#endif  // NPY_SIMD_FMA3

/* Disable SIMD code sin/cos f64 and revert to libm: see
 * https://mail.python.org/archives/list/numpy-discussion@python.org/thread/C6EYZZSR4EWGVKHAZXLE7IBILRMNVK7L/
 * for detailed discussion on this*/
#define DISPATCH_DOUBLE_FUNC(func)                                          \
    NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(DOUBLE_##func)(               \
            char **args, npy_intp const *dimensions, npy_intp const *steps, \
            void *NPY_UNUSED(data))                                         \
    {                                                                       \
        UNARY_LOOP                                                          \
        {                                                                   \
            const npy_double in1 = *(npy_double *)ip1;                      \
            *(npy_double *)op1 = npy_##func(in1);                           \
        }                                                                   \
    }

DISPATCH_DOUBLE_FUNC(sin)
DISPATCH_DOUBLE_FUNC(cos)

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(FLOAT_sin)(char **args, npy_intp const *dimensions,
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
            simd_sincos_f32((npy_float *)ip1, 1, (npy_float *)op1, 1, 1,
                            SIMD_COMPUTE_SIN);
        }
    }
    else {
        const npy_float *src = (npy_float *)args[0];
        npy_float *dst = (npy_float *)args[1];
        const npy_intp ssrc = steps[0] / sizeof(npy_float);
        const npy_intp sdst = steps[1] / sizeof(npy_float);

        simd_sincos_f32(src, ssrc, dst, sdst, len, SIMD_COMPUTE_SIN);
    }
#else
    UNARY_LOOP
    {
        const npy_float in1 = *(npy_float *)ip1;
        *(npy_float *)op1 = npy_sinf(in1);
    }
#endif
}

NPY_NO_EXPORT void
NPY_CPU_DISPATCH_CURFX(FLOAT_cos)(char **args, npy_intp const *dimensions,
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
            simd_sincos_f32((npy_float *)ip1, 1, (npy_float *)op1, 1, 1,
                            SIMD_COMPUTE_COS);
        }
    }
    else {
        const npy_float *src = (npy_float *)args[0];
        npy_float *dst = (npy_float *)args[1];
        const npy_intp ssrc = steps[0] / sizeof(npy_float);
        const npy_intp sdst = steps[1] / sizeof(npy_float);

        simd_sincos_f32(src, ssrc, dst, sdst, len, SIMD_COMPUTE_COS);
    }
#else
    UNARY_LOOP
    {
        const npy_float in1 = *(npy_float *)ip1;
        *(npy_float *)op1 = npy_cosf(in1);
    }
#endif
}
