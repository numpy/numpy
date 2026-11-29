#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE

#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <numpy/npy_common.h>
#include "numpy/arrayobject.h"
#include "numpy/halffloat.h"
#include "numpy/npy_math.h"
#include "gil_utils.h"
#include "raii_utils.hpp"
#include "unique_axis_hash.h"

extern "C" {
    #include "npy_argparse.h"
}

namespace {

// ============================================================================
// Fast hash primitives (wyhash-based, zero external dependencies)
// ============================================================================

static inline uint64_t
wymix(uint64_t a, uint64_t b) noexcept
{
#if defined(__SIZEOF_INT128__)
    __uint128_t r = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
#else
    uint64_t ha = a >> 32, hb = b >> 32;
    uint64_t la = static_cast<uint32_t>(a), lb = static_cast<uint32_t>(b);
    uint64_t rh = ha * hb;
    uint64_t rm0 = ha * lb;
    uint64_t rm1 = hb * la;
    uint64_t rl = la * lb;
    uint64_t t = rl + (rm0 << 32);
    uint64_t c = (t < rl) ? 1ULL : 0ULL;
    uint64_t lo = t + (rm1 << 32);
    c += (lo < t) ? 1ULL : 0ULL;
    uint64_t hi = rh + (rm0 >> 32) + (rm1 >> 32) + c;
    return lo ^ hi;
#endif
}

static constexpr uint64_t WY_S0 = 0xa0761d6478bd642fULL;
static constexpr uint64_t WY_S1 = 0xe7037ed1a0b428dbULL;
static constexpr uint64_t WY_S2 = 0x8ebc6af09c88c6e3ULL;
static constexpr uint64_t WY_S3 = 0x589965cc75374cc3ULL;

static inline uint64_t
hash_u64(uint64_t x) noexcept
{
    return wymix(x ^ WY_S0, WY_S1);
}

static inline uint64_t
load_u64(const uint8_t *p) noexcept
{
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t
load_u32(const uint8_t *p) noexcept
{
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t
wyhash_bytes(const uint8_t *p, size_t len) noexcept
{
    uint64_t seed = WY_S0;
    uint64_t a = 0, b = 0;
    if (len <= 16) {
        if (len >= 4) {
            a = (static_cast<uint64_t>(load_u32(p)) << 32) |
                load_u32(p + ((len >> 3) << 2));
            b = (static_cast<uint64_t>(load_u32(p + len - 4)) << 32) |
                load_u32(p + len - 4 - ((len >> 3) << 2));
        }
        else if (len > 0) {
            a = (static_cast<uint64_t>(p[0]) << 16) |
                (static_cast<uint64_t>(p[len >> 1]) << 8) |
                static_cast<uint64_t>(p[len - 1]);
            b = 0;
        }
    }
    else {
        size_t i = len;
        if (i > 48) {
            uint64_t see1 = seed, see2 = seed;
            do {
                seed = wymix(load_u64(p) ^ WY_S1, load_u64(p + 8) ^ seed);
                see1 = wymix(load_u64(p + 16) ^ WY_S2, load_u64(p + 24) ^ see1);
                see2 = wymix(load_u64(p + 32) ^ WY_S3, load_u64(p + 40) ^ see2);
                p += 48;
                i -= 48;
            } while (i > 48);
            seed ^= see1 ^ see2;
        }
        while (i > 16) {
            seed = wymix(load_u64(p) ^ WY_S1, load_u64(p + 8) ^ seed);
            i -= 16;
            p += 16;
        }
        a = load_u64(p + i - 16);
        b = load_u64(p + i - 8);
    }
    return wymix(WY_S1 ^ len, wymix(a ^ WY_S1, b ^ seed));
}

static inline size_t
next_pow2(size_t n) noexcept
{
    size_t p = 16;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

static inline uint32_t
hash_fp32(uint64_t h) noexcept
{
    return static_cast<uint32_t>(h >> 32);
}

#if defined(__GNUC__) || defined(__clang__)
#define NPY_PREFETCH_READ(addr) __builtin_prefetch((addr), 0, 1)
#else
#define NPY_PREFETCH_READ(addr) ((void)0)
#endif

// ============================================================================
// Scalar key traits (exact NumPy equality / canonicalization / sort ordering)
// ============================================================================

template <typename T>
struct ScalarTraits;

template <typename T>
struct IntTraitsBase {
    using StorageT = T;
    using KeyT = std::conditional_t<(sizeof(T) <= 4), uint32_t, uint64_t>;
    static constexpr bool has_nan = false;

    static inline bool is_nan(T) noexcept { return false; }

    static inline KeyT to_key(T v) noexcept {
        if constexpr (sizeof(T) == 1) {
            return static_cast<uint32_t>(static_cast<uint8_t>(v));
        }
        else if constexpr (sizeof(T) == 2) {
            return static_cast<uint32_t>(static_cast<uint16_t>(v));
        }
        else if constexpr (sizeof(T) == 4) {
            return static_cast<uint32_t>(v);
        }
        else {
            return static_cast<uint64_t>(v);
        }
    }

    static inline bool less(T a, T b) noexcept { return a < b; }
    static inline bool equal(T a, T b) noexcept { return a == b; }
};

template <> struct ScalarTraits<npy_byte> : IntTraitsBase<npy_byte> {};
template <> struct ScalarTraits<npy_ubyte> : IntTraitsBase<npy_ubyte> {};
template <> struct ScalarTraits<npy_short> : IntTraitsBase<npy_short> {};
template <> struct ScalarTraits<npy_ushort> : IntTraitsBase<npy_ushort> {};
template <> struct ScalarTraits<npy_int> : IntTraitsBase<npy_int> {};
template <> struct ScalarTraits<npy_uint> : IntTraitsBase<npy_uint> {};
template <> struct ScalarTraits<npy_long> : IntTraitsBase<npy_long> {};
template <> struct ScalarTraits<npy_ulong> : IntTraitsBase<npy_ulong> {};
template <> struct ScalarTraits<npy_longlong> : IntTraitsBase<npy_longlong> {};
template <> struct ScalarTraits<npy_ulonglong> : IntTraitsBase<npy_ulonglong> {};

struct BoolTag {};
template <>
struct ScalarTraits<BoolTag> {
    using StorageT = npy_bool;
    using KeyT = uint32_t;
    static constexpr bool has_nan = false;

    static inline bool is_nan(npy_bool) noexcept { return false; }
    static inline uint32_t to_key(npy_bool v) noexcept { return v != 0 ? 1u : 0u; }
    static inline bool less(npy_bool a, npy_bool b) noexcept {
        return (a != 0) < (b != 0);
    }
    static inline bool equal(npy_bool a, npy_bool b) noexcept {
        return (a != 0) == (b != 0);
    }
};

struct HalfTag {};
template <>
struct ScalarTraits<HalfTag> {
    using StorageT = npy_half;
    using KeyT = uint32_t;
    static constexpr bool has_nan = true;

    static inline bool is_nan(npy_half v) noexcept { return npy_half_isnan(v) != 0; }
    static inline uint32_t to_key(npy_half v) noexcept {
        return (v == 0x8000u) ? 0u : static_cast<uint32_t>(v);
    }
    static inline bool less(npy_half a, npy_half b) noexcept {
        if (npy_half_isnan(a)) return false;
        if (npy_half_isnan(b)) return true;
        return npy_half_lt_nonan(a, b) != 0;
    }
    static inline bool equal(npy_half a, npy_half b) noexcept {
        return npy_half_eq(a, b) != 0;
    }
};

template <>
struct ScalarTraits<npy_float> {
    using StorageT = npy_float;
    using KeyT = uint32_t;
    static constexpr bool has_nan = true;

    static inline bool is_nan(npy_float v) noexcept { return npy_isnan(v) != 0; }
    static inline uint32_t to_key(npy_float v) noexcept {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        return (bits == 0x80000000u) ? 0u : bits;
    }
    static inline bool less(npy_float a, npy_float b) noexcept {
        if (npy_isnan(a)) return false;
        if (npy_isnan(b)) return true;
        return a < b;
    }
    static inline bool equal(npy_float a, npy_float b) noexcept { return a == b; }
};

template <>
struct ScalarTraits<npy_double> {
    using StorageT = npy_double;
    using KeyT = uint64_t;
    static constexpr bool has_nan = true;

    static inline bool is_nan(npy_double v) noexcept { return npy_isnan(v) != 0; }
    static inline uint64_t to_key(npy_double v) noexcept {
        uint64_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        return (bits == 0x8000000000000000ULL) ? 0ULL : bits;
    }
    static inline bool less(npy_double a, npy_double b) noexcept {
        if (npy_isnan(a)) return false;
        if (npy_isnan(b)) return true;
        return a < b;
    }
    static inline bool equal(npy_double a, npy_double b) noexcept { return a == b; }
};

struct DatetimeTag {};
template <>
struct ScalarTraits<DatetimeTag> {
    using StorageT = npy_int64;
    using KeyT = uint64_t;
    static constexpr bool has_nan = true;

    static inline bool is_nan(npy_int64 v) noexcept { return v == NPY_DATETIME_NAT; }
    static inline uint64_t to_key(npy_int64 v) noexcept {
        return static_cast<uint64_t>(v);
    }
    static inline bool less(npy_int64 a, npy_int64 b) noexcept {
        if (a == NPY_DATETIME_NAT) return false;
        if (b == NPY_DATETIME_NAT) return true;
        return a < b;
    }
    static inline bool equal(npy_int64 a, npy_int64 b) noexcept {
        return a != NPY_DATETIME_NAT && a == b;
    }
};

// ============================================================================
// 8-byte Fingerprint-Bucket Flat Dense Hash Table (for rows, strings, complex)
// Stores full 64-bit hash per dense entry -> O(1) rehash without ever
// touching row/string memory during grow().
// ============================================================================

class FlatDenseHashTable {
public:
    struct Bucket {
        uint32_t id_plus_1;
        uint32_t fp;
    };

    std::vector<Bucket> buckets;
    std::vector<uint64_t> dense_hashes;
    size_t mask = 0;
    size_t max_count = 0;

    explicit FlatDenseHashTable(size_t n_hint) {
        size_t cap = next_pow2(std::min<size_t>(
            std::max<size_t>(16, (n_hint * 10) / 7 + 1),
            size_t(1) << 17));
        buckets.assign(cap, Bucket{0, 0});
        mask = cap - 1;
        max_count = (cap * 70) / 100;
        dense_hashes.reserve(std::min<size_t>(n_hint, 1024));
    }

    inline size_t size() const noexcept { return dense_hashes.size(); }

    template <typename EqFn>
    inline uint32_t find_or_insert(uint64_t h, EqFn &&eq, bool &inserted) {
        if (NPY_UNLIKELY(dense_hashes.size() >= max_count)) {
            grow();
        }
        uint32_t fp = hash_fp32(h);
        size_t idx = static_cast<size_t>(h) & mask;
        for (;;) {
            Bucket &b = buckets[idx];
            if (b.id_plus_1 == 0) {
                uint32_t new_id = static_cast<uint32_t>(dense_hashes.size());
                dense_hashes.push_back(h);
                b.id_plus_1 = new_id + 1;
                b.fp = fp;
                inserted = true;
                return new_id;
            }
            if (b.fp == fp && eq(b.id_plus_1 - 1)) {
                inserted = false;
                return b.id_plus_1 - 1;
            }
            idx = (idx + 1) & mask;
        }
    }

    template <typename EqFn>
    inline int64_t find(uint64_t h, EqFn &&eq) const noexcept {
        uint32_t fp = hash_fp32(h);
        size_t idx = static_cast<size_t>(h) & mask;
        for (;;) {
            const Bucket &b = buckets[idx];
            if (b.id_plus_1 == 0) {
                return -1;
            }
            if (b.fp == fp && eq(b.id_plus_1 - 1)) {
                return static_cast<int64_t>(b.id_plus_1 - 1);
            }
            idx = (idx + 1) & mask;
        }
    }

    inline void prefetch(uint64_t h) const noexcept {
        NPY_PREFETCH_READ(&buckets[static_cast<size_t>(h) & mask]);
    }

private:
    void grow() {
        size_t new_cap = buckets.size() * 2;
        size_t new_mask = new_cap - 1;
        std::vector<Bucket> new_buckets(new_cap, Bucket{0, 0});
        for (const Bucket &b : buckets) {
            if (b.id_plus_1 != 0) {
                uint64_t h = dense_hashes[b.id_plus_1 - 1];
                size_t idx = static_cast<size_t>(h) & new_mask;
                while (new_buckets[idx].id_plus_1 != 0) {
                    idx = (idx + 1) & new_mask;
                }
                new_buckets[idx] = b;
            }
        }
        buckets.swap(new_buckets);
        mask = new_mask;
        max_count = (new_cap * 70) / 100;
    }
};

// ============================================================================
// Helper: allocate 2D / 1D NumPy arrays
// ============================================================================

static inline PyArrayObject *
alloc_2d_like(PyArrayObject *arr, npy_intp nrows, npy_intp ncols)
{
    PyArray_Descr *descr = PyArray_DESCR(arr);
    Py_INCREF(descr);
    npy_intp dims[2] = {nrows, ncols};
    return reinterpret_cast<PyArrayObject *>(PyArray_NewFromDescr(
        &PyArray_Type, descr, 2, dims, NULL, NULL, 0, NULL));
}

static inline PyArrayObject *
alloc_intp_1d(npy_intp length)
{
    return reinterpret_cast<PyArrayObject *>(PyArray_NewFromDescr(
        &PyArray_Type, PyArray_DescrFromType(NPY_INTP), 1, &length, NULL, NULL,
        0, NULL));
}

// ============================================================================
// PART 1: _unique_axis_hash — 2D contiguous row deduplication in C++
// ============================================================================

template <typename Trait>
static inline bool
row_less_typed(const typename Trait::StorageT *a,
               const typename Trait::StorageT *b,
               npy_intp ncols) noexcept
{
    for (npy_intp j = 0; j < ncols; j++) {
        auto va = a[j];
        auto vb = b[j];
        if (Trait::less(va, vb)) return true;
        if (Trait::less(vb, va)) return false;
    }
    return false;
}

// Generic byte-canonical row unique (integers, fixed strings S/U)
template <typename Trait>
static PyObject *
unique_axis_raw_bytes(PyArrayObject *arr, bool return_index,
                      bool return_inverse, bool return_counts, bool do_sort)
{
    using T = typename Trait::StorageT;
    const npy_intp nrows = PyArray_DIM(arr, 0);
    const npy_intp ncols = PyArray_DIM(arr, 1);
    const size_t row_bytes = static_cast<size_t>(ncols) * sizeof(T);
    const uint8_t *base = reinterpret_cast<const uint8_t *>(PyArray_BYTES(arr));

    PyArrayObject *inv_arr = nullptr;
    npy_intp *inv_data = nullptr;
    if (return_inverse) {
        inv_arr = alloc_intp_1d(nrows);
        if (inv_arr == nullptr) return nullptr;
        inv_data = reinterpret_cast<npy_intp *>(PyArray_DATA(inv_arr));
    }

    std::vector<npy_intp> first_idx;
    std::vector<npy_intp> counts;

    {
        np::raii::SaveThreadState save_gil{};

        FlatDenseHashTable table(static_cast<size_t>(nrows));
        first_idx.reserve(std::min<size_t>(static_cast<size_t>(nrows), 1024));
        if (return_counts) {
            counts.reserve(std::min<size_t>(static_cast<size_t>(nrows), 1024));
        }

        if (row_bytes == 16) {
            // Specialized fast path for 16-byte rows (e.g. (N,2) int64, (N,4) int32)
            for (npy_intp i = 0; i < nrows; i++) {
                const uint8_t *row = base + static_cast<size_t>(i) * 16;
                uint64_t w0 = load_u64(row);
                uint64_t w1 = load_u64(row + 8);
                uint64_t h = wymix(w0 ^ WY_S0, w1 ^ WY_S1);
                bool inserted = false;
                uint32_t id = table.find_or_insert(
                    h,
                    [&](uint32_t existing_id) noexcept {
                        const uint8_t *other =
                            base + static_cast<size_t>(first_idx[existing_id]) * 16;
                        return load_u64(other) == w0 && load_u64(other + 8) == w1;
                    },
                    inserted);
                if (inserted) {
                    first_idx.push_back(i);
                    if (return_counts) counts.push_back(1);
                }
                else if (return_counts) {
                    counts[id]++;
                }
                if (return_inverse) inv_data[i] = static_cast<npy_intp>(id);
            }
        }
        else if (row_bytes == 24) {
            // Specialized fast path for 24-byte rows (e.g. (N,3) int64)
            for (npy_intp i = 0; i < nrows; i++) {
                const uint8_t *row = base + static_cast<size_t>(i) * 24;
                uint64_t w0 = load_u64(row);
                uint64_t w1 = load_u64(row + 8);
                uint64_t w2 = load_u64(row + 16);
                uint64_t h = wymix(wymix(w0 ^ WY_S0, w1 ^ WY_S1), w2 ^ WY_S2);
                bool inserted = false;
                uint32_t id = table.find_or_insert(
                    h,
                    [&](uint32_t existing_id) noexcept {
                        const uint8_t *other =
                            base + static_cast<size_t>(first_idx[existing_id]) * 24;
                        return load_u64(other) == w0 &&
                               load_u64(other + 8) == w1 &&
                               load_u64(other + 16) == w2;
                    },
                    inserted);
                if (inserted) {
                    first_idx.push_back(i);
                    if (return_counts) counts.push_back(1);
                }
                else if (return_counts) {
                    counts[id]++;
                }
                if (return_inverse) inv_data[i] = static_cast<npy_intp>(id);
            }
        }
        else if (row_bytes == 8) {
            for (npy_intp i = 0; i < nrows; i++) {
                const uint8_t *row = base + static_cast<size_t>(i) * 8;
                uint64_t w0 = load_u64(row);
                uint64_t h = hash_u64(w0);
                bool inserted = false;
                uint32_t id = table.find_or_insert(
                    h,
                    [&](uint32_t existing_id) noexcept {
                        const uint8_t *other =
                            base + static_cast<size_t>(first_idx[existing_id]) * 8;
                        return load_u64(other) == w0;
                    },
                    inserted);
                if (inserted) {
                    first_idx.push_back(i);
                    if (return_counts) counts.push_back(1);
                }
                else if (return_counts) {
                    counts[id]++;
                }
                if (return_inverse) inv_data[i] = static_cast<npy_intp>(id);
            }
        }
        else {
            for (npy_intp i = 0; i < nrows; i++) {
                const uint8_t *row = base + static_cast<size_t>(i) * row_bytes;
                uint64_t h = wyhash_bytes(row, row_bytes);
                bool inserted = false;
                uint32_t id = table.find_or_insert(
                    h,
                    [&](uint32_t existing_id) noexcept {
                        const uint8_t *other =
                            base + static_cast<size_t>(first_idx[existing_id]) * row_bytes;
                        return std::memcmp(other, row, row_bytes) == 0;
                    },
                    inserted);
                if (inserted) {
                    first_idx.push_back(i);
                    if (return_counts) counts.push_back(1);
                }
                else if (return_counts) {
                    counts[id]++;
                }
                if (return_inverse) inv_data[i] = static_cast<npy_intp>(id);
            }
        }
    }

    const npy_intp nuniq = static_cast<npy_intp>(first_idx.size());

    // Sort unique row order if requested (inline col0 key avoids random row
    // dereferences on ~99% of comparisons!)
    std::vector<uint32_t> order;
    if (do_sort && nuniq > 1) {
        np::raii::SaveThreadState save_gil{};
        const T *tbase = reinterpret_cast<const T *>(base);
        if (ncols == 2) {
            struct PairKey {
                T c0;
                T c1;
                uint32_t id;
            };
            std::vector<PairKey> keys(static_cast<size_t>(nuniq));
            for (npy_intp k = 0; k < nuniq; k++) {
                const T *r = tbase + static_cast<size_t>(first_idx[k]) * 2;
                keys[k] = PairKey{r[0], r[1], static_cast<uint32_t>(k)};
            }
            std::sort(keys.begin(), keys.end(),
                      [](const PairKey &a, const PairKey &b) noexcept {
                          if (Trait::less(a.c0, b.c0)) return true;
                          if (Trait::less(b.c0, a.c0)) return false;
                          return Trait::less(a.c1, b.c1);
                      });
            order.resize(static_cast<size_t>(nuniq));
            for (npy_intp k = 0; k < nuniq; k++) {
                order[k] = keys[k].id;
            }
        }
        else {
            struct Col0Key {
                T c0;
                uint32_t id;
            };
            std::vector<Col0Key> keys(static_cast<size_t>(nuniq));
            for (npy_intp k = 0; k < nuniq; k++) {
                keys[k] = Col0Key{
                    tbase[static_cast<size_t>(first_idx[k]) * ncols],
                    static_cast<uint32_t>(k)};
            }
            std::sort(keys.begin(), keys.end(),
                      [&](const Col0Key &a, const Col0Key &b) noexcept {
                          if (Trait::less(a.c0, b.c0)) return true;
                          if (Trait::less(b.c0, a.c0)) return false;
                          const T *ra = tbase + static_cast<size_t>(first_idx[a.id]) * ncols + 1;
                          const T *rb = tbase + static_cast<size_t>(first_idx[b.id]) * ncols + 1;
                          return row_less_typed<Trait>(ra, rb, ncols - 1);
                      });
            order.resize(static_cast<size_t>(nuniq));
            for (npy_intp k = 0; k < nuniq; k++) {
                order[k] = keys[k].id;
            }
        }
        if (return_inverse) {
            std::vector<npy_intp> remap(static_cast<size_t>(nuniq));
            for (npy_intp new_id = 0; new_id < nuniq; new_id++) {
                remap[order[new_id]] = new_id;
            }
            for (npy_intp i = 0; i < nrows; i++) {
                inv_data[i] = remap[inv_data[i]];
            }
        }
    }

    // Materialize outputs
    PyArrayObject *uniq_arr = alloc_2d_like(arr, nuniq, ncols);
    if (uniq_arr == nullptr) {
        Py_XDECREF(inv_arr);
        return nullptr;
    }
    PyArrayObject *idx_arr = nullptr;
    PyArrayObject *cnt_arr = nullptr;
    if (return_index) {
        idx_arr = alloc_intp_1d(nuniq);
        if (idx_arr == nullptr) {
            Py_DECREF(uniq_arr);
            Py_XDECREF(inv_arr);
            return nullptr;
        }
    }
    if (return_counts) {
        cnt_arr = alloc_intp_1d(nuniq);
        if (cnt_arr == nullptr) {
            Py_DECREF(uniq_arr);
            Py_XDECREF(idx_arr);
            Py_XDECREF(inv_arr);
            return nullptr;
        }
    }

    {
        np::raii::SaveThreadState save_gil{};
        uint8_t *out_base = reinterpret_cast<uint8_t *>(PyArray_BYTES(uniq_arr));
        npy_intp *idx_out = idx_arr ? reinterpret_cast<npy_intp *>(PyArray_DATA(idx_arr)) : nullptr;
        npy_intp *cnt_out = cnt_arr ? reinterpret_cast<npy_intp *>(PyArray_DATA(cnt_arr)) : nullptr;

        if (!order.empty()) {
            for (npy_intp k = 0; k < nuniq; k++) {
                uint32_t old_id = order[k];
                npy_intp src_row = first_idx[old_id];
                std::memcpy(out_base + static_cast<size_t>(k) * row_bytes,
                            base + static_cast<size_t>(src_row) * row_bytes,
                            row_bytes);
                if (idx_out) idx_out[k] = src_row;
                if (cnt_out) cnt_out[k] = counts[old_id];
            }
        }
        else {
            for (npy_intp k = 0; k < nuniq; k++) {
                npy_intp src_row = first_idx[k];
                std::memcpy(out_base + static_cast<size_t>(k) * row_bytes,
                            base + static_cast<size_t>(src_row) * row_bytes,
                            row_bytes);
                if (idx_out) idx_out[k] = src_row;
                if (cnt_out) cnt_out[k] = counts[k];
            }
        }
    }

    PyObject *ret = PyTuple_New(4);
    if (ret == nullptr) {
        Py_DECREF(uniq_arr);
        Py_XDECREF(idx_arr);
        Py_XDECREF(inv_arr);
        Py_XDECREF(cnt_arr);
        return nullptr;
    }
    PyTuple_SET_ITEM(ret, 0, reinterpret_cast<PyObject *>(uniq_arr));
    PyTuple_SET_ITEM(ret, 1, idx_arr ? reinterpret_cast<PyObject *>(idx_arr) : Py_NewRef(Py_None));
    PyTuple_SET_ITEM(ret, 2, inv_arr ? reinterpret_cast<PyObject *>(inv_arr) : Py_NewRef(Py_None));
    PyTuple_SET_ITEM(ret, 3, cnt_arr ? reinterpret_cast<PyObject *>(cnt_arr) : Py_NewRef(Py_None));
    return ret;
}

// Canonicalized row unique for bool, float16/32/64, datetime64/timedelta64
// (handles non-0/1 bools, -0.0 == +0.0, NaN/NaT != NaN/NaT)
template <typename Trait>
static PyObject *
unique_axis_canonical(PyArrayObject *arr, bool return_index,
                      bool return_inverse, bool return_counts, bool do_sort)
{
    using T = typename Trait::StorageT;
    using K = typename Trait::KeyT;
    const npy_intp nrows = PyArray_DIM(arr, 0);
    const npy_intp ncols = PyArray_DIM(arr, 1);
    const size_t row_bytes = static_cast<size_t>(ncols) * sizeof(T);
    const T *tbase = reinterpret_cast<const T *>(PyArray_BYTES(arr));

    PyArrayObject *inv_arr = nullptr;
    npy_intp *inv_data = nullptr;
    if (return_inverse) {
        inv_arr = alloc_intp_1d(nrows);
        if (inv_arr == nullptr) return nullptr;
        inv_data = reinterpret_cast<npy_intp *>(PyArray_DATA(inv_arr));
    }

    // Track dense list of unique rows; rows with any NaN/NaT are appended
    // directly without entering the hash table so NaN != NaN matches NumPy.
    std::vector<npy_intp> first_idx;
    std::vector<npy_intp> counts;
    // Maps hash-table dense_id -> output unique_id (needed when NaN rows exist)
    std::vector<uint32_t> table_to_out;

    {
        np::raii::SaveThreadState save_gil{};

        FlatDenseHashTable table(static_cast<size_t>(nrows));
        first_idx.reserve(std::min<size_t>(static_cast<size_t>(nrows), 1024));
        table_to_out.reserve(std::min<size_t>(static_cast<size_t>(nrows), 1024));
        if (return_counts) {
            counts.reserve(std::min<size_t>(static_cast<size_t>(nrows), 1024));
        }

        for (npy_intp i = 0; i < nrows; i++) {
            const T *row = tbase + static_cast<size_t>(i) * ncols;
            uint64_t h = WY_S0 ^ static_cast<uint64_t>(ncols);
            bool row_has_nan = false;

            for (npy_intp j = 0; j < ncols; j++) {
                T val = row[j];
                if constexpr (Trait::has_nan) {
                    if (NPY_UNLIKELY(Trait::is_nan(val))) {
                        row_has_nan = true;
                        break;
                    }
                }
                K ck = Trait::to_key(val);
                h = wymix(h ^ static_cast<uint64_t>(ck), WY_S1);
            }

            if (NPY_UNLIKELY(row_has_nan)) {
                uint32_t out_id = static_cast<uint32_t>(first_idx.size());
                first_idx.push_back(i);
                if (return_counts) counts.push_back(1);
                if (return_inverse) inv_data[i] = static_cast<npy_intp>(out_id);
                continue;
            }

            bool inserted = false;
            uint32_t tid = table.find_or_insert(
                h,
                [&](uint32_t existing_tid) noexcept {
                    const T *other =
                        tbase + static_cast<size_t>(first_idx[table_to_out[existing_tid]]) * ncols;
                    for (npy_intp j = 0; j < ncols; j++) {
                        if (!Trait::equal(other[j], row[j])) return false;
                    }
                    return true;
                },
                inserted);

            uint32_t out_id;
            if (inserted) {
                out_id = static_cast<uint32_t>(first_idx.size());
                table_to_out.push_back(out_id);
                first_idx.push_back(i);
                if (return_counts) counts.push_back(1);
            }
            else {
                out_id = table_to_out[tid];
                if (return_counts) counts[out_id]++;
            }
            if (return_inverse) inv_data[i] = static_cast<npy_intp>(out_id);
        }
    }

    const npy_intp nuniq = static_cast<npy_intp>(first_idx.size());

    std::vector<uint32_t> order;
    if (do_sort && nuniq > 1) {
        np::raii::SaveThreadState save_gil{};
        struct Col0Key {
            T c0;
            uint32_t id;
        };
        std::vector<Col0Key> keys(static_cast<size_t>(nuniq));
        for (npy_intp k = 0; k < nuniq; k++) {
            keys[k] = Col0Key{
                tbase[static_cast<size_t>(first_idx[k]) * ncols],
                static_cast<uint32_t>(k)};
        }
        std::sort(keys.begin(), keys.end(), [&](const Col0Key &a, const Col0Key &b) noexcept {
            if (Trait::less(a.c0, b.c0)) return true;
            if (Trait::less(b.c0, a.c0)) return false;
            const T *ra = tbase + static_cast<size_t>(first_idx[a.id]) * ncols;
            const T *rb = tbase + static_cast<size_t>(first_idx[b.id]) * ncols;
            for (npy_intp j = 1; j < ncols; j++) {
                T va = ra[j], vb = rb[j];
                if (Trait::less(va, vb)) return true;
                if (Trait::less(vb, va)) return false;
            }
            return first_idx[a.id] < first_idx[b.id];
        });
        order.resize(static_cast<size_t>(nuniq));
        for (npy_intp k = 0; k < nuniq; k++) {
            order[k] = keys[k].id;
        }
        if (return_inverse) {
            std::vector<npy_intp> remap(static_cast<size_t>(nuniq));
            for (npy_intp new_id = 0; new_id < nuniq; new_id++) {
                remap[order[new_id]] = new_id;
            }
            for (npy_intp i = 0; i < nrows; i++) {
                inv_data[i] = remap[inv_data[i]];
            }
        }
    }

    PyArrayObject *uniq_arr = alloc_2d_like(arr, nuniq, ncols);
    if (uniq_arr == nullptr) {
        Py_XDECREF(inv_arr);
        return nullptr;
    }
    PyArrayObject *idx_arr = nullptr;
    PyArrayObject *cnt_arr = nullptr;
    if (return_index) {
        idx_arr = alloc_intp_1d(nuniq);
        if (idx_arr == nullptr) {
            Py_DECREF(uniq_arr);
            Py_XDECREF(inv_arr);
            return nullptr;
        }
    }
    if (return_counts) {
        cnt_arr = alloc_intp_1d(nuniq);
        if (cnt_arr == nullptr) {
            Py_DECREF(uniq_arr);
            Py_XDECREF(idx_arr);
            Py_XDECREF(inv_arr);
            return nullptr;
        }
    }

    {
        np::raii::SaveThreadState save_gil{};
        uint8_t *out_base = reinterpret_cast<uint8_t *>(PyArray_BYTES(uniq_arr));
        const uint8_t *in_base = reinterpret_cast<const uint8_t *>(PyArray_BYTES(arr));
        npy_intp *idx_out = idx_arr ? reinterpret_cast<npy_intp *>(PyArray_DATA(idx_arr)) : nullptr;
        npy_intp *cnt_out = cnt_arr ? reinterpret_cast<npy_intp *>(PyArray_DATA(cnt_arr)) : nullptr;

        if (!order.empty()) {
            for (npy_intp k = 0; k < nuniq; k++) {
                uint32_t old_id = order[k];
                npy_intp src_row = first_idx[old_id];
                std::memcpy(out_base + static_cast<size_t>(k) * row_bytes,
                            in_base + static_cast<size_t>(src_row) * row_bytes,
                            row_bytes);
                if (idx_out) idx_out[k] = src_row;
                if (cnt_out) cnt_out[k] = counts[old_id];
            }
        }
        else {
            for (npy_intp k = 0; k < nuniq; k++) {
                npy_intp src_row = first_idx[k];
                std::memcpy(out_base + static_cast<size_t>(k) * row_bytes,
                            in_base + static_cast<size_t>(src_row) * row_bytes,
                            row_bytes);
                if (idx_out) idx_out[k] = src_row;
                if (cnt_out) cnt_out[k] = counts[k];
            }
        }
    }

    PyObject *ret = PyTuple_New(4);
    if (ret == nullptr) {
        Py_DECREF(uniq_arr);
        Py_XDECREF(idx_arr);
        Py_XDECREF(inv_arr);
        Py_XDECREF(cnt_arr);
        return nullptr;
    }
    PyTuple_SET_ITEM(ret, 0, reinterpret_cast<PyObject *>(uniq_arr));
    PyTuple_SET_ITEM(ret, 1, idx_arr ? reinterpret_cast<PyObject *>(idx_arr) : Py_NewRef(Py_None));
    PyTuple_SET_ITEM(ret, 2, inv_arr ? reinterpret_cast<PyObject *>(inv_arr) : Py_NewRef(Py_None));
    PyTuple_SET_ITEM(ret, 3, cnt_arr ? reinterpret_cast<PyObject *>(cnt_arr) : Py_NewRef(Py_None));
    return ret;
}

// ============================================================================
// Type dispatch helpers
// ============================================================================

static inline bool
fits_u32_index(npy_intp n) noexcept
{
    return n >= 0 && static_cast<uint64_t>(n) < static_cast<uint64_t>(UINT32_MAX);
}

static inline bool
is_native_byteorder(PyArrayObject *arr) noexcept
{
    return PyArray_ISNOTSWAPPED(arr) != 0;
}

}  // namespace

// ============================================================================
// Python C-API entry points
// ============================================================================

extern "C" NPY_NO_EXPORT PyObject *
array__unique_axis_hash(PyObject *NPY_UNUSED(module),
                        PyObject *const *args, Py_ssize_t len_args,
                        PyObject *kwnames)
{
    PyArrayObject *arr = NULL;
    npy_bool return_index = NPY_FALSE;
    npy_bool return_inverse = NPY_FALSE;
    npy_bool return_counts = NPY_FALSE;
    npy_bool do_sort = NPY_TRUE;

    NPY_PREPARE_ARGPARSER;
    if (npy_parse_arguments("_unique_axis_hash", args, len_args, kwnames,
            {"arr", (void *)&PyArray_Converter, &arr},
            {"|return_index", (void *)&PyArray_BoolConverter, &return_index},
            {"|return_inverse", (void *)&PyArray_BoolConverter, &return_inverse},
            {"|return_counts", (void *)&PyArray_BoolConverter, &return_counts},
            {"|sorted", (void *)&PyArray_BoolConverter, &do_sort}) < 0) {
        Py_XDECREF(arr);
        return NULL;
    }

    PyObject *result = NULL;
    try {
        if (PyArray_NDIM(arr) != 2 || !PyArray_IS_C_CONTIGUOUS(arr) ||
            !is_native_byteorder(arr) || PyArray_DIM(arr, 1) <= 0 ||
            !fits_u32_index(PyArray_DIM(arr, 0))) {
            result = Py_NewRef(Py_NotImplemented);
        }
        else {
            int t = PyArray_TYPE(arr);
            switch (t) {
                case NPY_BYTE:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_byte>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_UBYTE:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_ubyte>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_SHORT:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_short>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_USHORT:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_ushort>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_INT:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_int>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_UINT:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_uint>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_LONG:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_long>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_ULONG:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_ulong>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_LONGLONG:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_longlong>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_ULONGLONG:
                    result = unique_axis_raw_bytes<ScalarTraits<npy_ulonglong>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_BOOL:
                    result = unique_axis_canonical<ScalarTraits<BoolTag>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_HALF:
                    result = unique_axis_canonical<ScalarTraits<HalfTag>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_FLOAT:
                    result = unique_axis_canonical<ScalarTraits<npy_float>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_DOUBLE:
                    result = unique_axis_canonical<ScalarTraits<npy_double>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                case NPY_DATETIME:
                case NPY_TIMEDELTA:
                    result = unique_axis_canonical<ScalarTraits<DatetimeTag>>(
                        arr, return_index, return_inverse, return_counts, do_sort);
                    break;
                default:
                    result = Py_NewRef(Py_NotImplemented);
                    break;
            }
        }
    }
    catch (const std::bad_alloc &) {
        PyErr_NoMemory();
        result = NULL;
    }
    catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        result = NULL;
    }

    Py_DECREF(arr);
    return result;
}
