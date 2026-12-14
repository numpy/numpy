#ifndef NUMPY__CORE_SRC_UMATH_SIMD_LOOPS_HPP_
#error "This is not a standalone header. Include simd_loops.hpp instead."
#endif

// NOTE: This file is included by simd_loops.hpp once per wrapper namespace
// (np::simd, np::simd128), so it must not include any headers itself.

// Anonymous namespace for the same reason as simd.inc.hpp: each translation
// unit is compiled for its own dispatch target and needs its own copy.
namespace {

template <typename Op, typename T>
void
_UnaryScalarLoop(const char *src, npy_intp src_step, char *dst, npy_intp dst_step,
                 npy_intp len)
{
    for (; len > 0; --len, src += src_step, dst += dst_step) {
        *(T *)dst = Op::Scalar(*(const T *)src);
    }
}

#if NPY_HWY
template <bool kContig, typename T>
HWY_INLINE HWY_ATTR Vec<T>
_LoadAt(const T *ptr, ptrdiff_t stride)
{
    if constexpr (kContig) {
        return LoadU(ptr);
    }
    else {
        return LoadStrided(ptr, stride);
    }
}

template <bool kContig, typename T>
HWY_INLINE HWY_ATTR Vec<T>
_LoadNOrAt(const Vec<T> &fill, const T *ptr, ptrdiff_t stride, size_t n)
{
    if constexpr (kContig) {
        return LoadNOr(fill, ptr, n);
    }
    else {
        return LoadStridedNOr(fill, ptr, stride, n);
    }
}

template <bool kContig, typename T>
HWY_INLINE HWY_ATTR void
_StoreAt(const Vec<T> &v, T *ptr, ptrdiff_t stride)
{
    if constexpr (kContig) {
        StoreU(v, ptr);
    }
    else {
        StoreStrided(v, ptr, stride);
    }
}

template <bool kContig, typename T>
HWY_INLINE HWY_ATTR void
_StoreNAt(const Vec<T> &v, T *ptr, ptrdiff_t stride, size_t n)
{
    if constexpr (kContig) {
        StoreN(v, ptr, n);
    }
    else {
        StoreStridedN(v, ptr, stride, n);
    }
}

/// The vector loop for one combination of input/output contiguity.
/// Strides are in elements; they are ignored (taken as 1) for a contiguous side.
template <typename Op, typename T, bool kSrcContig, bool kDstContig>
HWY_ATTR void
_UnaryKernel(const T *src, ptrdiff_t ssrc, T *dst, ptrdiff_t sdst, npy_intp len)
{
    constexpr int kU = kDstContig ? Op::kUnroll : Op::kUnrollStridedOut;
    static_assert(kU == 1 || kU == 2 || kU == 4, "unroll must be 1, 2 or 4");

    const ptrdiff_t ss = kSrcContig ? 1 : ssrc;
    const ptrdiff_t ds = kDstContig ? 1 : sdst;
    const npy_intp vstep = static_cast<npy_intp>(Lanes<T>());

    // unrolled iterations: all loads before any store, as the npyv kernels did
    for (; len >= vstep * kU; len -= vstep * kU, src += ss * vstep * kU,
                              dst += ds * vstep * kU) {
        const Vec<T> r0 = Op::Vector(_LoadAt<kSrcContig>(src, ss));
        if constexpr (kU == 1) {
            _StoreAt<kDstContig>(r0, dst, ds);
        }
        else if constexpr (kU == 2) {
            const Vec<T> r1 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep, ss));
            _StoreAt<kDstContig>(r0, dst, ds);
            _StoreAt<kDstContig>(r1, dst + ds * vstep, ds);
        }
        else {
            const Vec<T> r1 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep, ss));
            const Vec<T> r2 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep * 2, ss));
            const Vec<T> r3 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep * 3, ss));
            _StoreAt<kDstContig>(r0, dst, ds);
            _StoreAt<kDstContig>(r1, dst + ds * vstep, ds);
            _StoreAt<kDstContig>(r2, dst + ds * vstep * 2, ds);
            _StoreAt<kDstContig>(r3, dst + ds * vstep * 3, ds);
        }
    }
    // whole vectors left over from the unrolled loop
    if constexpr (kU > 1) {
        for (; len >= vstep; len -= vstep, src += ss * vstep, dst += ds * vstep) {
            _StoreAt<kDstContig>(Op::Vector(_LoadAt<kSrcContig>(src, ss)), dst, ds);
        }
    }
    // last partial vector
    if (len > 0) {
        const Vec<T> fill = Set(static_cast<T>(Op::kTailFill));
        const size_t n = static_cast<size_t>(len);
        const Vec<T> r = Op::Vector(_LoadNOrAt<kSrcContig>(fill, src, ss, n));
        _StoreNAt<kDstContig>(r, dst, ds, n);
    }
}
#endif  // NPY_HWY

/// A complete unary ufunc inner loop: `out[i] = Op(in[i])` for T -> T.
template <typename Op, typename T>
void
UnaryLoop(char **args, npy_intp const *dimensions, npy_intp const *steps)
{
    const char *src = args[0];
    char *dst = args[1];
    const npy_intp src_step = steps[0];
    const npy_intp dst_step = steps[1];
    const npy_intp len = dimensions[0];

#if NPY_HWY
    if constexpr (kSupportLane<T>) {
        if (!is_mem_overlap(src, src_step, dst, dst_step, len) &&
            IsLoadableStride<T>(src_step) && IsStorableStride<T>(dst_step)) {
            const ptrdiff_t ssrc = src_step / static_cast<ptrdiff_t>(sizeof(T));
            const ptrdiff_t sdst = dst_step / static_cast<ptrdiff_t>(sizeof(T));
            const T *s = reinterpret_cast<const T *>(src);
            T *d = reinterpret_cast<T *>(dst);
            if (ssrc == 1 && sdst == 1) {
                _UnaryKernel<Op, T, true, true>(s, 1, d, 1, len);
            }
            else if (sdst == 1) {
                _UnaryKernel<Op, T, false, true>(s, ssrc, d, 1, len);
            }
            else if (ssrc == 1) {
                _UnaryKernel<Op, T, true, false>(s, 1, d, sdst, len);
            }
            else {
                _UnaryKernel<Op, T, false, false>(s, ssrc, d, sdst, len);
            }
        }
        else if (Op::kFallbackUsesVector) {
            const char *ip = src;
            char *op = dst;
            for (npy_intp i = 0; i < len; ++i, ip += src_step, op += dst_step) {
                _UnaryKernel<Op, T, true, true>(reinterpret_cast<const T *>(ip), 1,
                                                reinterpret_cast<T *>(op), 1, 1);
            }
        }
        else {
            _UnaryScalarLoop<Op, T>(src, src_step, dst, dst_step, len);
        }
        if (Op::kClearFPStatus) {
            npy_clear_floatstatus_barrier((char *)dimensions);
        }
        return;
    }
#endif  // NPY_HWY
    _UnaryScalarLoop<Op, T>(src, src_step, dst, dst_step, len);
    if (Op::kClearFPStatus) {
        npy_clear_floatstatus_barrier((char *)dimensions);
    }
}

}  // namespace
