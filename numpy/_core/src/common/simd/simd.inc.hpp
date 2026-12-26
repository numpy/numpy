#ifndef NPY_HWY
#error "This is not a standalone header. Include simd.hpp instead."
#define NPY_HWY 1  // Prevent editors from graying out the happy branch
#endif

// Using anonymous namespace instead of inline to ensure each translation unit
// gets its own copy of constants based on local compilation flags
namespace {

// NOTE: This file is included by simd.hpp multiple times with different namespaces
// so avoid including any headers here

/**
 * Determines whether the specified lane type is supported by the SIMD extension.
 * Always defined as false when SIMD is not enabled, so it can be used in SFINAE.
 *
 * @tparam TLane The lane type to check for support.
 */
template <typename TLane>
constexpr bool kSupportLane = NPY_HWY != 0;

#if NPY_HWY
// Define lane type support based on Highway capabilities
template <>
constexpr bool kSupportLane<hwy::float16_t> = HWY_HAVE_FLOAT16 != 0;
template <>
constexpr bool kSupportLane<double> = HWY_HAVE_FLOAT64 != 0;
template <>
constexpr bool kSupportLane<long double> =
        HWY_HAVE_FLOAT64 != 0 && sizeof(long double) == sizeof(double);

/// Maximum number of lanes supported by the SIMD extension for the specified lane type.
template <typename TLane>
constexpr size_t kMaxLanes = HWY_MAX_LANES_D(_Tag<TLane>);

/// Represents an N-lane vector based on the specified lane type.
/// @tparam TLane The scalar type for each vector lane
template <typename TLane>
using Vec = hn::Vec<_Tag<TLane>>;

/// Represents a mask vector with boolean values or as a bitmask.
/// @tparam TLane The scalar type the mask corresponds to
template <typename TLane>
using Mask = hn::Mask<_Tag<TLane>>;

/// Unaligned load of a vector from memory.
template <typename TLane>
HWY_API Vec<TLane>
LoadU(const TLane *ptr)
{
    return hn::LoadU(_Tag<TLane>(), ptr);
}

/// Unaligned store of a vector to memory.
template <typename TLane>
HWY_API void
StoreU(const Vec<TLane> &a, TLane *ptr)
{
    hn::StoreU(a, _Tag<TLane>(), ptr);
}

/// Returns the number of vector lanes based on the lane type.
template <typename TLane>
HWY_API HWY_LANES_CONSTEXPR size_t
Lanes(TLane tag = 0)
{
    return hn::Lanes(_Tag<TLane>());
}

/// Returns an uninitialized N-lane vector.
template <typename TLane>
HWY_API Vec<TLane>
Undefined(TLane tag = 0)
{
    return hn::Undefined(_Tag<TLane>());
}

/// Returns N-lane vector with all lanes equal to zero.
template <typename TLane>
HWY_API Vec<TLane>
Zero(TLane tag = 0)
{
    return hn::Zero(_Tag<TLane>());
}

/// Returns N-lane vector with all lanes equal to the given value of type `TLane`.
template <typename TLane>
HWY_API Vec<TLane>
Set(TLane val)
{
    return hn::Set(_Tag<TLane>(), val);
}

/// Converts a mask to a vector based on the specified lane type.
template <typename TLane, typename TMask>
HWY_API Vec<TLane>
VecFromMask(const TMask &m)
{
    return hn::VecFromMask(_Tag<TLane>(), m);
}

/// Convert (Reinterpret) an N-lane vector to a different type without modifying the
/// underlying data.
template <typename TLaneTo, typename TVec>
HWY_API Vec<TLaneTo>
BitCast(const TVec &v)
{
    return hn::BitCast(_Tag<TLaneTo>(), v);
}

/// Loads `min(n, Lanes())` lanes from `ptr` and zeroes the remaining lanes.
/// Does not touch memory past `ptr + n`.
template <typename TLane>
HWY_API Vec<TLane>
LoadN(const TLane *ptr, size_t n)
{
    return hn::LoadN(_Tag<TLane>(), ptr, n);
}

/// Like `LoadN`, but fills the remaining lanes from `fill` instead of zero,
/// e.g. with 1.0 so that a reciprocal of the unused lanes raises no
/// divide-by-zero.
template <typename TLane>
HWY_API Vec<TLane>
LoadNOr(const Vec<TLane> &fill, const TLane *ptr, size_t n)
{
    return hn::LoadNOr(fill, _Tag<TLane>(), ptr, n);
}

/// Stores the first `min(n, Lanes())` lanes of `v` to `ptr`.
/// Does not touch memory past `ptr + n`.
template <typename TLane>
HWY_API void
StoreN(const Vec<TLane> &v, TLane *ptr, size_t n)
{
    hn::StoreN(v, _Tag<TLane>(), ptr, n);
}

/// Largest absolute stride, in elements, accepted by the strided loads and
/// stores below. Gather/scatter indices are signed integers as wide as the
/// lane, so `stride * (Lanes() - 1)` must fit in one.
template <typename TLane>
constexpr ptrdiff_t kMaxStride = static_cast<ptrdiff_t>(HWY_MIN(
        static_cast<uint64_t>(hwy::LimitsMax<hwy::MakeSigned<TLane>>()) /
                kMaxLanes<TLane>,
        static_cast<uint64_t>(hwy::LimitsMax<ptrdiff_t>())));

/// Whether a byte stride (as found in a ufunc's `steps`) can be used with
/// `LoadStrided*`: it must be a whole number of elements within `kMaxStride`.
template <typename TLane>
HWY_API bool
IsLoadableStride(ptrdiff_t byte_stride)
{
    constexpr ptrdiff_t kSize = static_cast<ptrdiff_t>(sizeof(TLane));
    if (byte_stride % kSize != 0) {
        return false;
    }
    const ptrdiff_t stride = byte_stride / kSize;
    return stride >= -kMaxStride<TLane> && stride <= kMaxStride<TLane>;
}

/// Whether a byte stride can be used with `StoreStrided*`. Same rules as
/// `IsLoadableStride`, and additionally rejects a zero stride: every lane
/// would land on the same element, and scatter does not promise which lane
/// is written last.
template <typename TLane>
HWY_API bool
IsStorableStride(ptrdiff_t byte_stride)
{
    return byte_stride != 0 && IsLoadableStride<TLane>(byte_stride);
}

/// Gather/scatter indices for the first `min(count, Lanes())` lanes spaced
/// `stride` elements apart, plus the element offset to add to the pointer.
/// Highway leaves negative indices implementation-defined, so for a negative
/// stride the base moves to the lowest address touched and the indices count
/// down to zero from there; unused lanes are clamped to index zero.
/// Requires count > 0 and |stride| <= kMaxStride<TLane>.
template <typename TLane>
HWY_API Vec<hwy::MakeSigned<TLane>>
_StridedIndices(ptrdiff_t stride, size_t count, ptrdiff_t &offset)
{
    static_assert(sizeof(TLane) == 4 || sizeof(TLane) == 8,
                  "strided access requires 32-bit or 64-bit lanes");
    using TI = hwy::MakeSigned<TLane>;
    const _Tag<TI> di;
    const Vec<TI> idx = hn::Mul(hn::Iota(di, 0), hn::Set(di, static_cast<TI>(stride)));
    if (stride >= 0) {
        offset = 0;
        return idx;
    }
    const size_t last = HWY_MIN(count, hn::Lanes(di)) - 1;
    offset = stride * static_cast<ptrdiff_t>(last);
    return hn::Max(hn::Sub(idx, hn::Set(di, static_cast<TI>(offset))), hn::Zero(di));
}

/// Loads one vector whose lanes are `stride` elements apart: lane i is
/// `ptr[i * stride]`. The stride may be zero or negative and must satisfy
/// `IsLoadableStride`.
template <typename TLane>
HWY_API Vec<TLane>
LoadStrided(const TLane *ptr, ptrdiff_t stride)
{
    ptrdiff_t offset;
    const auto idx = _StridedIndices<TLane>(stride, Lanes<TLane>(), offset);
    return hn::GatherIndex(_Tag<TLane>(), ptr + offset, idx);
}

/// Like `LoadStrided`, but loads only `min(n, Lanes())` lanes and fills the
/// remaining lanes from `fill`.
template <typename TLane>
HWY_API Vec<TLane>
LoadStridedNOr(const Vec<TLane> &fill, const TLane *ptr, ptrdiff_t stride, size_t n)
{
    if (n == 0) {
        return fill;
    }
    ptrdiff_t offset;
    const auto idx = _StridedIndices<TLane>(stride, n, offset);
    return hn::GatherIndexNOr(fill, _Tag<TLane>(), ptr + offset, idx, n);
}

/// Like `LoadStrided`, but loads only `min(n, Lanes())` lanes and zeroes the
/// remaining lanes.
template <typename TLane>
HWY_API Vec<TLane>
LoadStridedN(const TLane *ptr, ptrdiff_t stride, size_t n)
{
    return LoadStridedNOr(Zero<TLane>(), ptr, stride, n);
}

/// Stores lane i of `v` to `ptr[i * stride]`. The stride must satisfy
/// `IsStorableStride`.
template <typename TLane>
HWY_API void
StoreStrided(const Vec<TLane> &v, TLane *ptr, ptrdiff_t stride)
{
    ptrdiff_t offset;
    const auto idx = _StridedIndices<TLane>(stride, Lanes<TLane>(), offset);
    hn::ScatterIndex(v, _Tag<TLane>(), ptr + offset, idx);
}

/// Like `StoreStrided`, but stores only the first `min(n, Lanes())` lanes.
template <typename TLane>
HWY_API void
StoreStridedN(const Vec<TLane> &v, TLane *ptr, ptrdiff_t stride, size_t n)
{
    if (n == 0) {
        return;
    }
    ptrdiff_t offset;
    const auto idx = _StridedIndices<TLane>(stride, n, offset);
    hn::ScatterIndexN(v, _Tag<TLane>(), ptr + offset, idx, n);
}

/// Loads `2 * Lanes()` elements of (a, b) pairs, e.g. complex (real, imag),
/// and splits them: `a[i] = ptr[2*i]`, `b[i] = ptr[2*i + 1]`.
template <typename TLane>
HWY_API void
LoadInterleaved2(const TLane *ptr, Vec<TLane> &a, Vec<TLane> &b)
{
    hn::LoadInterleaved2(_Tag<TLane>(), ptr, a, b);
}

#if !HWY_HAVE_SCALABLE && HWY_TARGET != HWY_SCALAR && HWY_IS_LITTLE_ENDIAN
/// Loads `MaxLanes(d) / 2` (a, b) pairs, the first at `ptr` and the next ones
/// `stride` elements apart, into one vector of interleaved pairs. Each
/// 128-bit block is built from plain loads, two pairs of 32-bit lanes or one
/// pair of 64-bit lanes, which is faster than a gather on x86.
template <class D, typename TLane>
HWY_API hn::VFromD<D>
_LoadPairs(D d, const TLane *ptr, ptrdiff_t stride)
{
    if constexpr (hn::MaxLanes(d) * sizeof(TLane) > 16) {
        const hn::Half<D> dh;
        const ptrdiff_t half_pairs = static_cast<ptrdiff_t>(hn::MaxLanes(dh) / 2);
        return hn::Combine(d, _LoadPairs(dh, ptr + half_pairs * stride, stride),
                           _LoadPairs(dh, ptr, stride));
    }
    else if constexpr (sizeof(TLane) == 8) {
        return hn::LoadU(d, ptr);
    }
    else {
        static_assert(sizeof(TLane) == 4, "pairs of 32-bit or 64-bit lanes");
        // CopyBytes: complex64 data is only guaranteed 4-byte aligned
        uint64_t lo, hi;
        hwy::CopyBytes<8>(ptr, &lo);
        hwy::CopyBytes<8>(ptr + stride, &hi);
        const hn::Repartition<uint64_t, D> du64;
        return hn::BitCast(d, hn::Dup128VecFromValues(du64, lo, hi));
    }
}
#endif

/// Loads `Lanes()` (a, b) pairs, e.g. complex (real, imag), whose first
/// elements are `stride` elements apart, and splits them:
/// `a[i] = ptr[i * stride]`, `b[i] = ptr[i * stride + 1]`. The stride may be
/// zero or negative and must satisfy `IsLoadableStride`.
template <typename TLane>
HWY_API void
LoadStridedInterleaved2(const TLane *ptr, ptrdiff_t stride, Vec<TLane> &a, Vec<TLane> &b)
{
#if !HWY_HAVE_SCALABLE && HWY_TARGET != HWY_SCALAR && HWY_IS_LITTLE_ENDIAN
    const _Tag<TLane> d;
    const ptrdiff_t half = static_cast<ptrdiff_t>(Lanes<TLane>() / 2);
    const Vec<TLane> lo = _LoadPairs(d, ptr, stride);
    const Vec<TLane> hi = _LoadPairs(d, ptr + half * stride, stride);
    a = hn::ConcatEven(d, hi, lo);
    b = hn::ConcatOdd(d, hi, lo);
#else
    a = LoadStrided(ptr, stride);
    b = LoadStrided(ptr + 1, stride);
#endif
}

/// A mask as an unsigned vector of all-ones (true) or zero (false) lanes.
template <typename TLane>
HWY_API Vec<hwy::MakeUnsigned<TLane>>
_MaskToUnsigned(const Mask<TLane> &m)
{
    return BitCast<hwy::MakeUnsigned<TLane>>(VecFromMask<TLane>(m));
}

/// Truncates two unsigned vectors to one with lanes half as wide, `a` first.
template <typename TU>
HWY_API Vec<hwy::MakeNarrow<TU>>
_TruncatePair(const Vec<TU> &a, const Vec<TU> &b)
{
    return hn::OrderedTruncate2To(_Tag<hwy::MakeNarrow<TU>>(), a, b);
}

/// Packs the masks of `sizeof(TLane)` consecutive vectors into one vector of
/// numpy bools (1 for true, 0 for false), in order: byte i of the result is
/// lane i of the concatenated masks. The overloads below take 2, 4 or 8
/// masks for 16-, 32- and 64-bit lanes; call with an explicit `TLane`.
template <typename TLane>
HWY_API Vec<uint8_t>
PackMasksToBool(const Mask<TLane> &m0, const Mask<TLane> &m1)
{
    static_assert(sizeof(TLane) == 2, "pass sizeof(TLane) masks");
    const Vec<uint8_t> r = _TruncatePair<uint16_t>(_MaskToUnsigned<TLane>(m0),
                                                   _MaskToUnsigned<TLane>(m1));
    return hn::And(r, Set(uint8_t(1)));
}

template <typename TLane>
HWY_API Vec<uint8_t>
PackMasksToBool(const Mask<TLane> &m0, const Mask<TLane> &m1, const Mask<TLane> &m2,
                const Mask<TLane> &m3)
{
    static_assert(sizeof(TLane) == 4, "pass sizeof(TLane) masks");
    const Vec<uint16_t> r01 = _TruncatePair<uint32_t>(_MaskToUnsigned<TLane>(m0),
                                                      _MaskToUnsigned<TLane>(m1));
    const Vec<uint16_t> r23 = _TruncatePair<uint32_t>(_MaskToUnsigned<TLane>(m2),
                                                      _MaskToUnsigned<TLane>(m3));
    return hn::And(_TruncatePair<uint16_t>(r01, r23), Set(uint8_t(1)));
}

template <typename TLane>
HWY_API Vec<uint8_t>
PackMasksToBool(const Mask<TLane> &m0, const Mask<TLane> &m1, const Mask<TLane> &m2,
                const Mask<TLane> &m3, const Mask<TLane> &m4, const Mask<TLane> &m5,
                const Mask<TLane> &m6, const Mask<TLane> &m7)
{
    static_assert(sizeof(TLane) == 8, "pass sizeof(TLane) masks");
    const Vec<uint32_t> r01 = _TruncatePair<uint64_t>(_MaskToUnsigned<TLane>(m0),
                                                      _MaskToUnsigned<TLane>(m1));
    const Vec<uint32_t> r23 = _TruncatePair<uint64_t>(_MaskToUnsigned<TLane>(m2),
                                                      _MaskToUnsigned<TLane>(m3));
    const Vec<uint32_t> r45 = _TruncatePair<uint64_t>(_MaskToUnsigned<TLane>(m4),
                                                      _MaskToUnsigned<TLane>(m5));
    const Vec<uint32_t> r67 = _TruncatePair<uint64_t>(_MaskToUnsigned<TLane>(m6),
                                                      _MaskToUnsigned<TLane>(m7));
    const Vec<uint16_t> r0123 = _TruncatePair<uint32_t>(r01, r23);
    const Vec<uint16_t> r4567 = _TruncatePair<uint32_t>(r45, r67);
    return hn::And(_TruncatePair<uint16_t>(r0123, r4567), Set(uint8_t(1)));
}

// Import common Highway intrinsics
using hn::Abs;
using hn::Add;
using hn::And;
using hn::AndNot;
using hn::Ceil;
using hn::CopySign;
using hn::Div;
using hn::Eq;
using hn::Floor;
using hn::Ge;
using hn::Gt;
using hn::IfThenElse;
using hn::IfThenElseZero;
using hn::IsFinite;
using hn::IsInf;
using hn::IsNaN;
using hn::IsNegative;
using hn::Le;
using hn::Lt;
using hn::Max;
using hn::Min;
using hn::Mul;
using hn::MulAdd;
using hn::Neg;
using hn::Not;
using hn::Or;
using hn::Round;
using hn::Sqrt;
using hn::Sub;
using hn::Trunc;
using hn::Xor;

#endif  // NPY_HWY

}  // namespace
