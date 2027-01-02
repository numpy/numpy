#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE

#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#include <numpy/npy_common.h>
#include "numpy/arrayobject.h"
#include "numpy/halffloat.h"
#include "numpy/npy_math.h"
#include "raii_utils.hpp"
#include "unique_axis_hash.h"

extern "C" {
    #include "npy_argparse.h"
}

namespace {

// RAII owner for PyArrayObject* (must be declared OUTSIDE SaveThreadState so
// reverse-order destruction re-acquires the GIL before Py_DECREF).
struct PyArrayDeleter {
    void operator()(PyArrayObject *p) const noexcept { Py_DECREF(p); }
};
using PyArrayRef = std::unique_ptr<PyArrayObject, PyArrayDeleter>;

// ============================================================================
// Fast hash primitives (derived from wyhash by Wang Yi, Unlicense)
// ============================================================================

inline uint64_t
wymix(uint64_t a, uint64_t b) noexcept
{
#if defined(__SIZEOF_INT128__)
    __uint128_t r = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned __int64 hi = 0;
    unsigned __int64 lo = _umul128(a, b, &hi);
    return static_cast<uint64_t>(lo ^ hi);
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

// Odd non-zero wyhash secrets (Wang Yi, Unlicense).
constexpr uint64_t WY_S0 = 0xa0761d6478bd642fULL;
constexpr uint64_t WY_S1 = 0xe7037ed1a0b428dbULL;
constexpr uint64_t WY_S2 = 0x8ebc6af09c88c6e3ULL;
constexpr uint64_t WY_S3 = 0x589965cc75374cc3ULL;

// Non-zero-annihilating mixer: second multiplicand is always a fixed odd
// constant so no input can collapse the product to 0.
inline uint64_t
mix_u64(uint64_t acc, uint64_t x, uint64_t secret = WY_S1) noexcept
{
    return wymix(acc ^ x, secret);
}

inline uint64_t
load_u64(const uint8_t *p) noexcept
{
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t
load_u32(const uint8_t *p) noexcept
{
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t
wyhash_bytes(const uint8_t *p, size_t len, uint64_t seed) noexcept
{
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
            uint64_t see1 = seed ^ WY_S1;
            uint64_t see2 = seed ^ WY_S2;
            do {
                seed = mix_u64(mix_u64(seed, load_u64(p), WY_S1),
                               load_u64(p + 8), WY_S2);
                see1 = mix_u64(mix_u64(see1, load_u64(p + 16), WY_S2),
                               load_u64(p + 24), WY_S3);
                see2 = mix_u64(mix_u64(see2, load_u64(p + 32), WY_S3),
                               load_u64(p + 40), WY_S0);
                p += 48;
                i -= 48;
            } while (i > 48);
            seed ^= see1 ^ see2;
        }
        while (i > 16) {
            seed = mix_u64(mix_u64(seed, load_u64(p), WY_S1),
                           load_u64(p + 8), WY_S2);
            i -= 16;
            p += 16;
        }
        a = load_u64(p + i - 16);
        b = load_u64(p + i - 8);
    }
    return mix_u64(mix_u64(seed ^ static_cast<uint64_t>(len), a, WY_S1), b, WY_S2);
}

// ============================================================================
// Ordering & canonical key traits (exact NumPy equality and sort ordering)
// ============================================================================

template <typename T>
struct OrderOp {
    static inline bool less(T a, T b) noexcept { return a < b; }
};

struct BoolTraits {
    using StorageT = npy_bool;
    static constexpr bool has_nan = false;

    static inline bool is_nan(npy_bool) noexcept { return false; }
    static inline uint64_t to_key(npy_bool v) noexcept { return v != 0 ? 1ULL : 0ULL; }
    static inline bool less(npy_bool a, npy_bool b) noexcept {
        return (a != 0) < (b != 0);
    }
};

struct HalfTraits {
    using StorageT = npy_half;
    static constexpr bool has_nan = true;

    static inline bool is_nan(npy_half v) noexcept { return npy_half_isnan(v) != 0; }
    static inline uint64_t to_key(npy_half v) noexcept {
        return (v == NPY_HALF_NZERO) ? 0ULL : static_cast<uint64_t>(v);
    }
    static inline bool less(npy_half a, npy_half b) noexcept {
        if (npy_half_isnan(a)) return false;
        if (npy_half_isnan(b)) return true;
        return npy_half_lt_nonan(a, b) != 0;
    }
};

template <typename T>
struct FloatTraits {
    using StorageT = T;
    using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
    static constexpr Bits SIGN_BIT = Bits(1) << (sizeof(Bits) * 8 - 1);
    static constexpr bool has_nan = true;

    static inline bool is_nan(T v) noexcept { return npy_isnan(v) != 0; }
    static inline uint64_t to_key(T v) noexcept {
        Bits bits;
        std::memcpy(&bits, &v, sizeof(bits));
        return (bits == SIGN_BIT) ? 0ULL : static_cast<uint64_t>(bits);
    }
    static inline bool less(T a, T b) noexcept {
        if (npy_isnan(a)) return false;
        if (npy_isnan(b)) return true;
        return a < b;
    }
};

struct DatetimeTraits {
    using StorageT = npy_int64;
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
};

// ============================================================================
// 8-byte Fingerprint-Bucket Flat Dense Hash Table for row deduplication.
// Stores full 64-bit hash per dense entry so grow() rehashes sequentially from
// dense_hashes without re-reading row memory.
// ============================================================================

class FlatDenseHashTable {
public:
    struct Bucket {
        uint32_t id_plus_1;
        uint32_t fp;
    };

    // Keep initial table L1-resident (2048 * 8B = 16 KiB) to avoid page-fault
    // overhead on low-cardinality inputs.
    static constexpr size_t INITIAL_MAX_BUCKETS = size_t(1) << 11;

    std::vector<Bucket> buckets;
    std::vector<uint64_t> dense_hashes;
    size_t mask = 0;
    size_t max_count = 0;

    explicit FlatDenseHashTable(size_t n_hint) {
        size_t clamped = std::min<size_t>(n_hint, INITIAL_MAX_BUCKETS);
        size_t want = (clamped * 3) / 2 + 1;
        size_t cap = 16;
        while (cap < INITIAL_MAX_BUCKETS && cap < want) {
            cap <<= 1;
        }
        buckets.assign(cap, Bucket{0, 0});
        mask = cap - 1;
        // 11/16 = 68.75% load factor; exact and overflow-free on 32-bit/64-bit.
        max_count = (cap >> 4) * 11;
        dense_hashes.reserve(std::min<size_t>(n_hint, 1024));
    }

    template <typename EqFn>
    inline uint32_t find_or_insert(uint64_t h, EqFn &&eq, bool &inserted) {
        if (NPY_UNLIKELY(dense_hashes.size() >= max_count)) {
            grow();
        }
        uint32_t fp = static_cast<uint32_t>(h >> 32);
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

private:
    void grow() {
        size_t cur_cap = buckets.size();
        if (cur_cap > (std::numeric_limits<size_t>::max() >> 1)) {
            throw std::bad_alloc();
        }
        size_t new_cap = cur_cap * 2;
        size_t new_mask = new_cap - 1;
        std::vector<Bucket> new_buckets(new_cap, Bucket{0, 0});
        for (size_t id = 0; id < dense_hashes.size(); id++) {
            uint64_t h = dense_hashes[id];
            size_t idx = static_cast<size_t>(h) & new_mask;
            while (new_buckets[idx].id_plus_1 != 0) {
                idx = (idx + 1) & new_mask;
            }
            new_buckets[idx] = Bucket{
                static_cast<uint32_t>(id + 1),
                static_cast<uint32_t>(h >> 32),
            };
        }
        buckets.swap(new_buckets);
        mask = new_mask;
        max_count = (new_cap >> 4) * 11;
    }
};

// ============================================================================
// Phase 1: Row deduplication (raw bytes for ints; canonical keys for others)
// ============================================================================

template <typename EqFn>
inline void
record_row(FlatDenseHashTable &table,
           npy_intp i,
           uint64_t h,
           EqFn &&eq_fn,
           std::vector<uint32_t> &first_idx,
           std::vector<npy_intp> &counts,
           npy_intp *inv_data,
           bool return_counts)
{
    bool inserted = false;
    uint32_t id = table.find_or_insert(h, eq_fn, inserted);
    if (inserted) {
        first_idx.push_back(static_cast<uint32_t>(i));
        if (return_counts) counts.push_back(1);
    }
    else if (return_counts) {
        counts[id]++;
    }
    if (inv_data) inv_data[i] = static_cast<npy_intp>(id);
}

template <size_t NWords>
void
dedup_raw_fixed(FlatDenseHashTable &table,
                const uint8_t *base,
                npy_intp nrows,
                uint64_t seed,
                std::vector<uint32_t> &first_idx,
                std::vector<npy_intp> &counts,
                npy_intp *inv_data,
                bool return_counts)
{
    static constexpr size_t RB = NWords * 8;
    static constexpr uint64_t SECRETS[3] = {WY_S1, WY_S2, WY_S3};

    for (npy_intp i = 0; i < nrows; i++) {
        const uint8_t *row = base + static_cast<size_t>(i) * RB;
        uint64_t w[NWords];
        uint64_t h = seed;
        for (size_t k = 0; k < NWords; k++) {
            w[k] = load_u64(row + k * 8);
            h = mix_u64(h, w[k], SECRETS[k]);
        }
        record_row(
            table, i, h,
            [&](uint32_t eid) noexcept {
                const uint8_t *other = base + static_cast<size_t>(first_idx[eid]) * RB;
                for (size_t k = 0; k < NWords; k++) {
                    if (load_u64(other + k * 8) != w[k]) return false;
                }
                return true;
            },
            first_idx, counts, inv_data, return_counts);
    }
}

void
dedup_raw_bytes(const uint8_t *base,
                npy_intp nrows,
                size_t row_bytes,
                std::vector<uint32_t> &first_idx,
                std::vector<npy_intp> &counts,
                npy_intp *inv_data,
                bool return_counts)
{
    const uint64_t seed = mix_u64(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base)),
        static_cast<uint64_t>(row_bytes),
        WY_S0);

    FlatDenseHashTable table(static_cast<size_t>(nrows));
    if (row_bytes == 16) {
        dedup_raw_fixed<2>(table, base, nrows, seed, first_idx, counts,
                           inv_data, return_counts);
    }
    else if (row_bytes == 24) {
        dedup_raw_fixed<3>(table, base, nrows, seed, first_idx, counts,
                           inv_data, return_counts);
    }
    else if (row_bytes == 8) {
        dedup_raw_fixed<1>(table, base, nrows, seed, first_idx, counts,
                           inv_data, return_counts);
    }
    else {
        for (npy_intp i = 0; i < nrows; i++) {
            const uint8_t *row = base + static_cast<size_t>(i) * row_bytes;
            uint64_t h = wyhash_bytes(row, row_bytes, seed);
            record_row(
                table, i, h,
                [&](uint32_t eid) noexcept {
                    const uint8_t *other =
                        base + static_cast<size_t>(first_idx[eid]) * row_bytes;
                    return std::memcmp(other, row, row_bytes) == 0;
                },
                first_idx, counts, inv_data, return_counts);
        }
    }
}

// Canonicalized row dedup for bool, float16/32/64, datetime64/timedelta64
// (handles non-0/1 bools, -0.0 == +0.0, and NaN/NaT != NaN/NaT).
template <typename Trait>
void
dedup_canonical(const uint8_t *base,
                npy_intp nrows,
                npy_intp ncols,
                std::vector<uint32_t> &first_idx,
                std::vector<npy_intp> &counts,
                npy_intp *inv_data,
                bool return_counts)
{
    using T = typename Trait::StorageT;
    const T *tbase = reinterpret_cast<const T *>(base);
    const uint64_t seed = mix_u64(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tbase)),
        static_cast<uint64_t>(ncols),
        WY_S0);

    FlatDenseHashTable table(static_cast<size_t>(nrows));
    // Defer NaN/NaT rows (always unique) until after table dedup so table dense
    // ids always match first_idx indices directly without an indirection map.
    std::vector<uint32_t> nan_rows;

    for (npy_intp i = 0; i < nrows; i++) {
        const T *row = tbase + static_cast<size_t>(i) * static_cast<size_t>(ncols);
        uint64_t h = seed;
        bool row_has_nan = false;

        // 4-way unrolled hashing breaks serial multiply latency on wide rows.
        npy_intp j = 0;
        if (ncols >= 8) {
            uint64_t h0 = seed ^ WY_S0;
            uint64_t h1 = seed ^ WY_S1;
            uint64_t h2 = seed ^ WY_S2;
            uint64_t h3 = seed ^ WY_S3;
            for (; j + 3 < ncols; j += 4) {
                T v0 = row[j], v1 = row[j + 1], v2 = row[j + 2], v3 = row[j + 3];
                if constexpr (Trait::has_nan) {
                    if (NPY_UNLIKELY(Trait::is_nan(v0) || Trait::is_nan(v1) ||
                                     Trait::is_nan(v2) || Trait::is_nan(v3))) {
                        row_has_nan = true;
                        break;
                    }
                }
                h0 = mix_u64(h0, Trait::to_key(v0), WY_S1);
                h1 = mix_u64(h1, Trait::to_key(v1), WY_S2);
                h2 = mix_u64(h2, Trait::to_key(v2), WY_S3);
                h3 = mix_u64(h3, Trait::to_key(v3), WY_S0);
            }
            h = mix_u64(mix_u64(h0, h1, WY_S1), mix_u64(h2, h3, WY_S2), WY_S3);
        }

        if (!row_has_nan) {
            for (; j < ncols; j++) {
                T val = row[j];
                if constexpr (Trait::has_nan) {
                    if (NPY_UNLIKELY(Trait::is_nan(val))) {
                        row_has_nan = true;
                        break;
                    }
                }
                h = mix_u64(h, Trait::to_key(val), WY_S1);
            }
        }

        if constexpr (Trait::has_nan) {
            if (NPY_UNLIKELY(row_has_nan)) {
                nan_rows.push_back(static_cast<uint32_t>(i));
                continue;
            }
        }

        // Since NaN/NaT rows never enter the table, canonical to_key equality
        // is exact for all remaining rows (bool, ±0.0 floats, finite datetimes).
        record_row(
            table, i, h,
            [&](uint32_t eid) noexcept {
                const T *other = tbase + static_cast<size_t>(first_idx[eid]) *
                                             static_cast<size_t>(ncols);
                for (npy_intp c = 0; c < ncols; c++) {
                    if constexpr (std::is_floating_point_v<T>) {
                        if (other[c] != row[c]) return false;
                    }
                    else {
                        if (Trait::to_key(other[c]) != Trait::to_key(row[c])) {
                            return false;
                        }
                    }
                }
                return true;
            },
            first_idx, counts, inv_data, return_counts);
    }

    if constexpr (Trait::has_nan) {
        for (uint32_t r : nan_rows) {
            uint32_t out_id = static_cast<uint32_t>(first_idx.size());
            first_idx.push_back(r);
            if (return_counts) counts.push_back(1);
            if (inv_data) inv_data[r] = static_cast<npy_intp>(out_id);
        }
    }
}

// ============================================================================
// Phase 2: Lexicographic sort of unique rows + inverse remap
// ============================================================================

template <typename T, typename LessOp>
void
sort_unique_rows(const uint8_t *base,
                 npy_intp ncols,
                 const std::vector<uint32_t> &first_idx,
                 std::vector<uint32_t> &order)
{
    const T *tbase = reinterpret_cast<const T *>(base);
    const size_t nuniq = first_idx.size();
    order.resize(nuniq);

    // Ties can only occur between distinct NaN/NaT rows, which were appended in
    // strictly ascending input-row order; a.id < b.id preserves first-occurrence
    // order while keeping a strict weak ordering.
    struct Col0Key {
        T c0;
        uint32_t row;
        uint32_t id;
    };
    std::vector<Col0Key> keys(nuniq);
    for (size_t k = 0; k < nuniq; k++) {
        uint32_t row = first_idx[k];
        keys[k] = Col0Key{
            tbase[static_cast<size_t>(row) * static_cast<size_t>(ncols)],
            row,
            static_cast<uint32_t>(k),
        };
    }
    std::sort(keys.begin(), keys.end(),
              [&](const Col0Key &a, const Col0Key &b) noexcept {
                  if (LessOp::less(a.c0, b.c0)) return true;
                  if (LessOp::less(b.c0, a.c0)) return false;
                  if (ncols > 1) {
                      const T *ra = tbase + static_cast<size_t>(a.row) *
                                                static_cast<size_t>(ncols);
                      const T *rb = tbase + static_cast<size_t>(b.row) *
                                                static_cast<size_t>(ncols);
                      for (npy_intp j = 1; j < ncols; j++) {
                          if (LessOp::less(ra[j], rb[j])) return true;
                          if (LessOp::less(rb[j], ra[j])) return false;
                      }
                  }
                  return a.id < b.id;
              });
    for (size_t k = 0; k < nuniq; k++) {
        order[k] = keys[k].id;
    }
}

void
sort_int_rows(int itemsize,
              bool is_signed,
              const uint8_t *base,
              npy_intp ncols,
              const std::vector<uint32_t> &first_idx,
              std::vector<uint32_t> &order)
{
    switch (itemsize) {
        case 1:
            if (is_signed) sort_unique_rows<int8_t, OrderOp<int8_t>>(base, ncols, first_idx, order);
            else sort_unique_rows<uint8_t, OrderOp<uint8_t>>(base, ncols, first_idx, order);
            break;
        case 2:
            if (is_signed) sort_unique_rows<int16_t, OrderOp<int16_t>>(base, ncols, first_idx, order);
            else sort_unique_rows<uint16_t, OrderOp<uint16_t>>(base, ncols, first_idx, order);
            break;
        case 4:
            if (is_signed) sort_unique_rows<int32_t, OrderOp<int32_t>>(base, ncols, first_idx, order);
            else sort_unique_rows<uint32_t, OrderOp<uint32_t>>(base, ncols, first_idx, order);
            break;
        case 8:
            if (is_signed) sort_unique_rows<int64_t, OrderOp<int64_t>>(base, ncols, first_idx, order);
            else sort_unique_rows<uint64_t, OrderOp<uint64_t>>(base, ncols, first_idx, order);
            break;
    }
}

void
remap_inverse(npy_intp *inv_data, npy_intp nrows,
              const std::vector<uint32_t> &order)
{
    const size_t nuniq = order.size();
    std::vector<npy_intp> remap(nuniq);
    for (size_t new_id = 0; new_id < nuniq; new_id++) {
        remap[order[new_id]] = static_cast<npy_intp>(new_id);
    }
    for (npy_intp i = 0; i < nrows; i++) {
        inv_data[i] = remap[static_cast<size_t>(inv_data[i])];
    }
}

// ============================================================================
// Phase 3: Output allocation and materialization
// ============================================================================

inline PyArrayObject *
alloc_2d_like(PyArrayObject *arr, npy_intp nrows, npy_intp ncols)
{
    PyArray_Descr *descr = PyArray_DESCR(arr);
    Py_INCREF(descr);
    npy_intp dims[2] = {nrows, ncols};
    return reinterpret_cast<PyArrayObject *>(PyArray_NewFromDescr(
        &PyArray_Type, descr, 2, dims, NULL, NULL, 0, NULL));
}

inline PyArrayObject *
alloc_intp_1d(npy_intp length)
{
    return reinterpret_cast<PyArrayObject *>(
        PyArray_EMPTY(1, &length, NPY_INTP, 0));
}

PyObject *
materialize_outputs(PyArrayObject *arr,
                    npy_intp ncols,
                    size_t row_bytes,
                    const std::vector<uint32_t> &first_idx,
                    const std::vector<npy_intp> &counts,
                    const std::vector<uint32_t> &order,
                    bool return_index,
                    PyArrayRef &inv_ref,
                    bool return_counts)
{
    const npy_intp nuniq = static_cast<npy_intp>(first_idx.size());

    PyArrayRef uniq_ref(alloc_2d_like(arr, nuniq, ncols));
    if (!uniq_ref) return nullptr;

    PyArrayRef idx_ref;
    if (return_index) {
        idx_ref.reset(alloc_intp_1d(nuniq));
        if (!idx_ref) return nullptr;
    }
    PyArrayRef cnt_ref;
    if (return_counts) {
        cnt_ref.reset(alloc_intp_1d(nuniq));
        if (!cnt_ref) return nullptr;
    }

    {
        np::raii::SaveThreadState save_gil{};
        const uint8_t *in_base = reinterpret_cast<const uint8_t *>(PyArray_BYTES(arr));
        uint8_t *out_base = reinterpret_cast<uint8_t *>(PyArray_BYTES(uniq_ref.get()));
        npy_intp *idx_out = idx_ref
            ? reinterpret_cast<npy_intp *>(PyArray_DATA(idx_ref.get())) : nullptr;
        npy_intp *cnt_out = cnt_ref
            ? reinterpret_cast<npy_intp *>(PyArray_DATA(cnt_ref.get())) : nullptr;
        const uint32_t *ord = order.empty() ? nullptr : order.data();

        for (npy_intp k = 0; k < nuniq; k++) {
            uint32_t old_id = ord ? ord[static_cast<size_t>(k)]
                                  : static_cast<uint32_t>(k);
            uint32_t src_row = first_idx[old_id];
            std::memcpy(out_base + static_cast<size_t>(k) * row_bytes,
                        in_base + static_cast<size_t>(src_row) * row_bytes,
                        row_bytes);
            if (idx_out) idx_out[k] = static_cast<npy_intp>(src_row);
            if (cnt_out) cnt_out[k] = counts[old_id];
        }
    }

    Py_ssize_t nout = 1 + (idx_ref ? 1 : 0) + (inv_ref ? 1 : 0) + (cnt_ref ? 1 : 0);
    PyObject *ret = PyTuple_New(nout);
    if (ret == nullptr) return nullptr;

    Py_ssize_t pos = 0;
    PyTuple_SET_ITEM(ret, pos++, reinterpret_cast<PyObject *>(uniq_ref.release()));
    if (idx_ref) {
        PyTuple_SET_ITEM(ret, pos++, reinterpret_cast<PyObject *>(idx_ref.release()));
    }
    if (inv_ref) {
        PyTuple_SET_ITEM(ret, pos++, reinterpret_cast<PyObject *>(inv_ref.release()));
    }
    if (cnt_ref) {
        PyTuple_SET_ITEM(ret, pos++, reinterpret_cast<PyObject *>(cnt_ref.release()));
    }
    return ret;
}

inline bool
is_supported_type(int type_num, int itemsize) noexcept
{
    if (PyTypeNum_ISINTEGER(type_num)) {
        return itemsize == 1 || itemsize == 2 || itemsize == 4 || itemsize == 8;
    }
    switch (type_num) {
        case NPY_BOOL:
        case NPY_HALF:
        case NPY_FLOAT:
        case NPY_DOUBLE:
        case NPY_DATETIME:
        case NPY_TIMEDELTA:
            return true;
        default:
            return false;
    }
}

}  // namespace

// ============================================================================
// Python C-API entry point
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
        const int type_num = PyArray_TYPE(arr);
        const int itemsize = static_cast<int>(PyArray_ITEMSIZE(arr));
        const npy_intp nrows = PyArray_NDIM(arr) == 2 ? PyArray_DIM(arr, 0) : 0;

        if (PyArray_NDIM(arr) != 2 || !PyArray_IS_C_CONTIGUOUS(arr) ||
            !PyArray_ISALIGNED(arr) || !PyArray_ISNOTSWAPPED(arr) ||
            PyArray_SIZE(arr) == 0 ||
            static_cast<uint64_t>(nrows) >= static_cast<uint64_t>(UINT32_MAX) ||
            !is_supported_type(type_num, itemsize)) {
            result = Py_NewRef(Py_NotImplemented);
        }
        else {
            const npy_intp ncols = PyArray_DIM(arr, 1);
            const size_t row_bytes =
                static_cast<size_t>(ncols) * static_cast<size_t>(itemsize);
            const uint8_t *base =
                reinterpret_cast<const uint8_t *>(PyArray_BYTES(arr));

            // Declared outside SaveThreadState so OOM unwinding re-acquires the
            // GIL before Py_DECREF.
            PyArrayRef inv_ref;
            npy_intp *inv_data = nullptr;
            if (return_inverse) {
                inv_ref.reset(alloc_intp_1d(nrows));
                if (!inv_ref) {
                    Py_DECREF(arr);
                    return NULL;
                }
                inv_data = reinterpret_cast<npy_intp *>(PyArray_DATA(inv_ref.get()));
            }

            std::vector<uint32_t> first_idx;
            std::vector<npy_intp> counts;
            std::vector<uint32_t> order;

            {
                np::raii::SaveThreadState save_gil{};

                const size_t init_res = std::min<size_t>(static_cast<size_t>(nrows), 1024);
                first_idx.reserve(init_res);
                if (return_counts) counts.reserve(init_res);

                if (PyTypeNum_ISINTEGER(type_num)) {
                    dedup_raw_bytes(base, nrows, row_bytes, first_idx, counts,
                                    inv_data, return_counts != 0);
                    if (do_sort && first_idx.size() > 1) {
                        sort_int_rows(itemsize, PyTypeNum_ISSIGNED(type_num) != 0,
                                      base, ncols, first_idx, order);
                    }
                }
                else {
                    auto run_canonical = [&](auto trait) {
                        using Trait = decltype(trait);
                        dedup_canonical<Trait>(base, nrows, ncols, first_idx,
                                               counts, inv_data, return_counts != 0);
                        if (do_sort && first_idx.size() > 1) {
                            sort_unique_rows<typename Trait::StorageT, Trait>(
                                base, ncols, first_idx, order);
                        }
                    };
                    switch (type_num) {
                        case NPY_BOOL:
                            run_canonical(BoolTraits{});
                            break;
                        case NPY_HALF:
                            run_canonical(HalfTraits{});
                            break;
                        case NPY_FLOAT:
                            run_canonical(FloatTraits<npy_float>{});
                            break;
                        case NPY_DOUBLE:
                            run_canonical(FloatTraits<npy_double>{});
                            break;
                        case NPY_DATETIME:
                        case NPY_TIMEDELTA:
                            run_canonical(DatetimeTraits{});
                            break;
                    }
                }

                if (!order.empty() && return_inverse) {
                    remap_inverse(inv_data, nrows, order);
                }
            }

            result = materialize_outputs(
                arr, ncols, row_bytes, first_idx, counts, order,
                return_index != 0, inv_ref, return_counts != 0);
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
