#ifndef NUMPY__CORE_SRC_COMMON_SIMD_INTDIV_HPP_
#define NUMPY__CORE_SRC_COMMON_SIMD_INTDIV_HPP_
/**
 * Scalar helpers for integer division by a run-time invariant divisor
 * (T. Granlund and P. L. Montgomery, "Division by invariant integers using
 * multiplication"): they compute the multiplier and shift counts once, before
 * a SIMD loop divides with them. These replace the scalar parts of the C
 * universal-intrinsics header intdiv.h.
 */
#include <cstdint>

#include "simd.hpp"

#if NPY_HWY
namespace np { namespace intdiv {

/// Index of the highest set bit of `a`, i.e. floor(log2(a)). `a` must not be 0.
HWY_API unsigned
BitScanReverseNonzero64(uint64_t a)
{
    HWY_DASSERT(a != 0);
    return static_cast<unsigned>(63 - hwy::Num0BitsAboveMS1Bit_Nonzero64(a));
}

/// Returns (high * 2^64) / divisor, i.e. a 128-bit dividend whose lower 64
/// bits are zero. Requires divisor > 1 and high < divisor, so that the
/// quotient fits in 64 bits.
HWY_API uint64_t
DivHigh128(uint64_t high, uint64_t divisor)
{
    HWY_DASSERT(divisor > 1 && high < divisor);
#if HWY_HAVE_DIVHIGH64
    return hwy::DivHigh64(high, divisor);
#else
    /**
     * No 128-bit division available (e.g. 32-bit targets). Minified version
     * based on Donald Knuth's Algorithm D (Division of nonnegative integers)
     * and the generic implementation in Hacker's Delight.
     *
     * See https://skanthak.homepage.t-online.de/division.html
     * with respect to the license of the Hacker's Delight book
     * (https://web.archive.org/web/20190408122508/http://www.hackersdelight.org/permissions.htm)
     */
    // shift amount for normalize
    const unsigned ldz = 63 - BitScanReverseNonzero64(divisor);
    // normalize divisor
    divisor <<= ldz;
    high <<= ldz;
    // break divisor up into two 32-bit digits
    const uint32_t divisor_hi = static_cast<uint32_t>(divisor >> 32);
    const uint32_t divisor_lo = static_cast<uint32_t>(divisor & 0xFFFFFFFF);
    // compute high quotient digit
    uint64_t quotient_hi = high / divisor_hi;
    uint64_t remainder = high - divisor_hi * quotient_hi;
    const uint64_t base32 = 1ULL << 32;
    while (quotient_hi >= base32 || quotient_hi * divisor_lo > base32 * remainder) {
        --quotient_hi;
        remainder += divisor_hi;
        if (remainder >= base32) {
            break;
        }
    }
    // compute dividend digit pairs
    const uint64_t dividend_pairs = base32 * high - divisor * quotient_hi;
    // compute second quotient digit for lower zeros
    const uint32_t quotient_lo = static_cast<uint32_t>(dividend_pairs / divisor_hi);
    return base32 * quotient_hi + quotient_lo;
#endif
}

}}  // namespace np::intdiv
#endif  // NPY_HWY

#endif  // NUMPY__CORE_SRC_COMMON_SIMD_INTDIV_HPP_
