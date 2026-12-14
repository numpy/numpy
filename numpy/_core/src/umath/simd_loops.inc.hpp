#ifndef NUMPY__CORE_SRC_UMATH_SIMD_LOOPS_HPP_
#error "This is not a standalone header. Include simd_loops.hpp instead."
#endif

// NOTE: This file is included by simd_loops.hpp once per wrapper namespace
// (np::simd, np::simd128), so it must not include any headers itself.

// Anonymous namespace for the same reason as simd.inc.hpp: each translation
// unit is compiled for its own dispatch target and needs its own copy.
namespace {

/// Clears the FP status flags if the op asks for it and T is floating point.
template <typename Op, typename T>
void
_ClearFPStatus(npy_intp const *dimensions)
{
    if constexpr (Op::kClearFPStatus && std::is_floating_point_v<T>) {
        npy_clear_floatstatus_barrier((char *)dimensions);
    }
}

/// Scalar loop shared by all drivers: `*(TOut *)dst = Op::Scalar(*(T *)src)`.
template <typename Op, typename T, typename TOut>
void
_UnaryScalarLoop(const char *src, npy_intp src_step, char *dst, npy_intp dst_step,
                 npy_intp len)
{
    constexpr int kU = Op::kScalarUnroll;
    if constexpr (kU > 1) {
        for (; len >= kU; len -= kU, src += src_step * kU, dst += dst_step * kU) {
            for (int u = 0; u < kU; ++u) {
                *(TOut *)(dst + u * dst_step) =
                        static_cast<TOut>(Op::Scalar(*(const T *)(src + u * src_step)));
            }
        }
    }
    for (; len > 0; --len, src += src_step, dst += dst_step) {
        *(TOut *)dst = static_cast<TOut>(Op::Scalar(*(const T *)src));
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

/// The T -> T vector loop for one combination of input/output contiguity.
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

/// Runs the T -> T vector loop if the memory layout allows it; returns false
/// (having done nothing) if not.
template <typename Op, typename T>
HWY_ATTR bool
_UnaryVector(const char *src, npy_intp src_step, char *dst, npy_intp dst_step,
             npy_intp len)
{
    if (is_mem_overlap(src, src_step, dst, dst_step, len)) {
        return false;
    }
    const T *s = reinterpret_cast<const T *>(src);
    T *d = reinterpret_cast<T *>(dst);
    constexpr npy_intp kSize = static_cast<npy_intp>(sizeof(T));
    // With at most one element the strides don't matter, and numpy may pass 0
    // for them; treat that as contiguous rather than rejecting a zero store
    // stride and taking a fallback that might round differently.
    if (len <= 1 || (src_step == kSize && dst_step == kSize)) {
        _UnaryKernel<Op, T, true, true>(s, 1, d, 1, len);
        return true;
    }
    if constexpr (sizeof(T) >= 4) {
        if (!IsLoadableStride<T>(src_step) || !IsStorableStride<T>(dst_step)) {
            return false;
        }
        const ptrdiff_t ssrc = src_step / kSize;
        const ptrdiff_t sdst = dst_step / kSize;
        if (sdst == 1) {
            _UnaryKernel<Op, T, false, true>(s, ssrc, d, 1, len);
            return true;
        }
        if (ssrc == 1) {
            _UnaryKernel<Op, T, true, false>(s, 1, d, sdst, len);
            return true;
        }
        if constexpr (Op::kStridedBoth) {
            _UnaryKernel<Op, T, false, false>(s, ssrc, d, sdst, len);
            return true;
        }
    }
    return false;
}

/// Writes `n` bools from `v` to `dst`, `stride` bytes apart. Bytes can't be
/// scattered, so a strided output goes through a buffer.
template <bool kContig, typename D>
HWY_INLINE HWY_ATTR void
_StoreBools(D d8, const hn::VFromD<D> &v, npy_bool *dst, ptrdiff_t stride, size_t n)
{
    if constexpr (kContig) {
        hn::StoreN(v, d8, reinterpret_cast<uint8_t *>(dst), n);
    }
    else {
        HWY_ALIGN uint8_t buf[hn::MaxLanes(D())];
        hn::Store(v, d8, buf);
        for (size_t i = 0; i < n; ++i) {
            dst[static_cast<ptrdiff_t>(i) * stride] = buf[i];
        }
    }
}

/// The T -> bool vector loop for one combination of input/output contiguity.
/// `ssrc` is in elements of T, `sdst` in bools (bytes).
template <typename Op, typename T, bool kSrcContig, bool kDstContig>
HWY_ATTR void
_ToBoolKernel(const T *src, ptrdiff_t ssrc, npy_bool *dst, ptrdiff_t sdst, npy_intp len)
{
    constexpr int kPack = sizeof(T);
    static_assert(kPack == 4 || kPack == 8, "bool output needs 32- or 64-bit lanes");

    const _Tag<T> d;
    const hn::RebindToUnsigned<decltype(d)> du;
    const hn::Rebind<uint8_t, decltype(d)> d8q;  // one byte per lane of T
    const _Tag<uint8_t> d8;                       // a full vector of bytes
    const ptrdiff_t ss = kSrcContig ? 1 : ssrc;
    const ptrdiff_t ds = kDstContig ? 1 : sdst;
    const npy_intp vstep = static_cast<npy_intp>(Lanes<T>());
    const npy_intp wstep = vstep * kPack;  // == Lanes<uint8_t>()

    // packed iterations: kPack vectors of T make one full vector of bools
    for (; len >= wstep; len -= wstep, src += ss * wstep, dst += ds * wstep) {
        const auto m0 = Op::Vector(_LoadAt<kSrcContig>(src, ss));
        const auto m1 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep, ss));
        const auto m2 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep * 2, ss));
        const auto m3 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep * 3, ss));
        if constexpr (kPack == 4) {
            _StoreBools<kDstContig>(d8, PackMasksToBool<T>(m0, m1, m2, m3), dst, ds,
                                    static_cast<size_t>(wstep));
        }
        else {
            const auto m4 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep * 4, ss));
            const auto m5 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep * 5, ss));
            const auto m6 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep * 6, ss));
            const auto m7 = Op::Vector(_LoadAt<kSrcContig>(src + ss * vstep * 7, ss));
            _StoreBools<kDstContig>(
                    d8, PackMasksToBool<T>(m0, m1, m2, m3, m4, m5, m6, m7), dst, ds,
                    static_cast<size_t>(wstep));
        }
    }
    // one vector at a time for the rest, the last one partial
    const Vec<T> zero = Zero<T>();
    for (; len > 0; len -= vstep, src += ss * vstep, dst += ds * vstep) {
        const size_t n = static_cast<size_t>(HWY_MIN(len, vstep));
        const auto m = Op::Vector(_LoadNOrAt<kSrcContig>(zero, src, ss, n));
        const auto bytes = hn::TruncateTo(d8q, hn::BitCast(du, hn::VecFromMask(d, m)));
        _StoreBools<kDstContig>(d8q, hn::And(bytes, hn::Set(d8q, uint8_t(1))), dst, ds,
                                n);
    }
}
#endif  // NPY_HWY

/// A complete unary ufunc inner loop: `out[i] = Op(in[i])` for T -> T.
template <typename Op, typename TArg>
void
UnaryLoop(char **args, npy_intp const *dimensions, npy_intp const *steps)
{
    using T = np::loops::LaneOf<TArg>;
    const char *src = args[0];
    char *dst = args[1];
    const npy_intp src_step = steps[0];
    const npy_intp dst_step = steps[1];
    const npy_intp len = dimensions[0];

#if NPY_HWY
    if constexpr (Op::kSimd && kSupportLane<T>) {
        if (!_UnaryVector<Op, T>(src, src_step, dst, dst_step, len)) {
            if constexpr (Op::kFallbackUsesVector) {
                for (npy_intp i = 0; i < len; ++i, src += src_step, dst += dst_step) {
                    _UnaryKernel<Op, T, true, true>(reinterpret_cast<const T *>(src), 1,
                                                    reinterpret_cast<T *>(dst), 1, 1);
                }
            }
            else {
                _UnaryScalarLoop<Op, T, T>(src, src_step, dst, dst_step, len);
            }
        }
        _ClearFPStatus<Op, T>(dimensions);
        return;
    }
#endif  // NPY_HWY
    _UnaryScalarLoop<Op, T, T>(src, src_step, dst, dst_step, len);
    _ClearFPStatus<Op, T>(dimensions);
}

/// A complete unary ufunc inner loop with a bool result: `out[i] = Op(in[i])`
/// for T -> npy_bool.
template <typename Op, typename TArg>
void
UnaryToBoolLoop(char **args, npy_intp const *dimensions, npy_intp const *steps)
{
    using T = np::loops::LaneOf<TArg>;
    const char *src = args[0];
    char *dst = args[1];
    const npy_intp src_step = steps[0];
    const npy_intp dst_step = steps[1];
    const npy_intp len = dimensions[0];

#if NPY_HWY
    if constexpr (Op::kSimd && kSupportLane<T> && sizeof(T) >= 4) {
        if (!is_mem_overlap(src, src_step, dst, dst_step, len) &&
            IsLoadableStride<T>(src_step)) {
            const T *s = reinterpret_cast<const T *>(src);
            npy_bool *d = reinterpret_cast<npy_bool *>(dst);
            const ptrdiff_t ssrc = src_step / static_cast<ptrdiff_t>(sizeof(T));
            const ptrdiff_t sdst = dst_step;
            if (ssrc == 1 && sdst == 1) {
                _ToBoolKernel<Op, T, true, true>(s, 1, d, 1, len);
            }
            else if (sdst == 1) {
                _ToBoolKernel<Op, T, false, true>(s, ssrc, d, 1, len);
            }
            else if (ssrc == 1) {
                _ToBoolKernel<Op, T, true, false>(s, 1, d, sdst, len);
            }
            else {
                _ToBoolKernel<Op, T, false, false>(s, ssrc, d, sdst, len);
            }
        }
        else {
            _UnaryScalarLoop<Op, T, npy_bool>(src, src_step, dst, dst_step, len);
        }
        _ClearFPStatus<Op, T>(dimensions);
        return;
    }
#endif  // NPY_HWY
    _UnaryScalarLoop<Op, T, npy_bool>(src, src_step, dst, dst_step, len);
    _ClearFPStatus<Op, T>(dimensions);
}

}  // namespace
