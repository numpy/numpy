/*
 * The float16 maximum, minimum, fmax, fmin and minimummaximum loops, using
 * np::Half inline instead of calls into npymath. Contiguous reductions run in
 * vectorized blocks, and a block that holds a NaN goes element by element.
 */
#define _UMATHMODULE
#define _MULTIARRAYMODULE
#define NPY_NO_DEPRECATED_API NPY_API_VERSION

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>

#include "numpy/ndarraytypes.h"
#include "numpy/ufuncobject.h"

#include "common.hpp"
#include "fast_loop_macros.h"
#include "loops.h"

namespace {

using np::Half;

/* Number of elements per vectorized block in contiguous reductions. */
constexpr npy_intp kBlock = 256;

template <bool is_max, bool propagates>
inline Half
Select(Half a, Half b)
{
    const bool a_nan = a.IsNaN();
    const bool b_nan = b.IsNaN();
    const uint16_t ka = a.OrderKey();
    const uint16_t kb = b.OrderKey();
    const bool a_ordered_first = is_max ? ka >= kb : ka <= kb;
    const bool keep_a = propagates ? (a_nan | (!b_nan & a_ordered_first))
                                   : (b_nan | (!a_nan & a_ordered_first));
    return keep_a ? a : b;
}

/*
 * The value in `block` with order key `key`
 * Key is invertible except for +/- zero.
 */
inline Half
WithKey(const npy_half *block, uint16_t key)
{
    if (key != 0x8000u) {
        return Half::FromBits((key & 0x8000u) ? key ^ 0x8000u
                                              : static_cast<uint16_t>(~key));
    }
    // -0 and +0 share a key, so find the zero that is in the block
    Half v;
    for (npy_intp j = 0; (v = Half::FromBits(block[j])).OrderKey() != key; j++) {
    }
    return v;
}

/* Short-circuiting vectorized reduction that propagates NaNs */
template <bool do_min, bool do_max>
void
PropagatingReduce(Half &lo, Half &hi, const char *data, npy_intp n,
                  npy_intp stride)
{
    if ((do_min && lo.IsNaN()) || (do_max && hi.IsNaN())) {
        return;
    }
    npy_intp i = 0;
    if (stride == sizeof(npy_half)) {
        const npy_half *block = (const npy_half *)data;
        uint16_t kmin = lo.OrderKey();
        uint16_t kmax = hi.OrderKey();
        for (; i + kBlock <= n; i += kBlock, block += kBlock) {
            uint16_t block_min = kmin;
            uint16_t block_max = kmax;
            uint16_t has_nan = 0;
            for (npy_intp j = 0; j < kBlock; j++) {
                const Half v = Half::FromBits(block[j]);
                const uint16_t k = v.OrderKey();
                if constexpr (do_min) {
                    block_min = std::min(block_min, k);
                }
                if constexpr (do_max) {
                    block_max = std::max(block_max, k);
                }
                has_nan = static_cast<uint16_t>(
                        has_nan | static_cast<uint16_t>(v.IsNaN()));
            }
            if (has_nan) {
                break;
            }
            if (do_min && block_min != kmin) {
                lo = WithKey(block, block_min);
                kmin = block_min;
            }
            if (do_max && block_max != kmax) {
                hi = WithKey(block, block_max);
                kmax = block_max;
            }
        }
        data = (const char *)block;
    }
    for (; i < n; i++, data += stride) {
        const Half v = Half::FromBits(*(const npy_half *)data);
        if (v.IsNaN()) {
            if constexpr (do_min) {
                lo = v;
            }
            if constexpr (do_max) {
                hi = v;
            }
            return;
        }
        if (do_min && v.Less(lo)) {
            lo = v;
        }
        if (do_max && hi.Less(v)) {
            hi = v;
        }
    }
}

/* Reduction that skips NaNs */
template <bool is_max>
Half
SkippingReduce(Half res, const char *data, npy_intp n, npy_intp stride)
{
    npy_intp i = 0;
    if (res.IsNaN()) {
        for (; i < n && Half::FromBits(*(const npy_half *)data).IsNaN();
             i++, data += stride) {
        }
        if (i < n) {
            res = Half::FromBits(*(const npy_half *)data);
        }
    }
    if (stride == sizeof(npy_half) && !res.IsNaN()) {
        const npy_half *block = (const npy_half *)data;
        uint16_t key = res.OrderKey();
        for (; i + kBlock <= n; i += kBlock, block += kBlock) {
            uint16_t block_key = key;
            for (npy_intp j = 0; j < kBlock; j++) {
                const Half v = Half::FromBits(block[j]);
                // a NaN gets a key that never wins, by masking rather than
                // selecting so the loop vectorizes
                const uint16_t nan = static_cast<uint16_t>(v.IsNaN());
                const uint16_t k = is_max
                        ? static_cast<uint16_t>(v.OrderKey() & (nan - 1u))
                        : static_cast<uint16_t>(v.OrderKey() | (0u - nan));
                block_key = is_max ? std::max(block_key, k)
                                   : std::min(block_key, k);
            }
            if (block_key != key) {
                res = WithKey(block, block_key);
                key = block_key;
            }
        }
        data = (const char *)block;
    }
    for (; i < n; i++, data += stride) {
        const Half v = Half::FromBits(*(const npy_half *)data);
        if (!v.IsNaN() &&
                (res.IsNaN() || (is_max ? res.Less(v) : v.Less(res)))) {
            res = v;
        }
    }
    return res;
}

template <bool is_max, bool propagates>
void
Loop(char **args, npy_intp const *dimensions, npy_intp const *steps)
{
    if (IS_BINARY_REDUCE) {
        Half res = Half::FromBits(*(npy_half *)args[0]);
        if constexpr (propagates) {
            PropagatingReduce<!is_max, is_max>(res, res, args[1], dimensions[0],
                                               steps[1]);
        }
        else {
            res = SkippingReduce<is_max>(res, args[1], dimensions[0], steps[1]);
        }
        *(npy_half *)args[0] = res.Bits();
        return;
    }
    BINARY_LOOP {
        const Half in1 = Half::FromBits(*(npy_half *)ip1);
        const Half in2 = Half::FromBits(*(npy_half *)ip2);
        *(npy_half *)op1 = Select<is_max, propagates>(in1, in2).Bits();
    }
}

template <bool is_max, bool propagates>
int
IndexedLoop(char *const *args, npy_intp const *dimensions, npy_intp const *steps)
{
    char *ip1 = args[0];
    char *indxp = args[1];
    char *value = args[2];
    npy_intp is1 = steps[0], isindex = steps[1], isb = steps[2];
    npy_intp shape = steps[3];
    npy_intp n = dimensions[0];
    for (npy_intp i = 0; i < n; i++, indxp += isindex, value += isb) {
        npy_intp indx = *(npy_intp *)indxp;
        if (indx < 0) {
            indx += shape;
        }
        npy_half *indexed = (npy_half *)(ip1 + is1 * indx);
        const Half v = Half::FromBits(*(npy_half *)value);
        *indexed = Select<is_max, propagates>(Half::FromBits(*indexed), v).Bits();
    }
    return 0;
}

}  // namespace

NPY_NO_EXPORT void
HALF_maximum(char **args, npy_intp const *dimensions, npy_intp const *steps,
             void *NPY_UNUSED(func))
{
    Loop<true, true>(args, dimensions, steps);
}

NPY_NO_EXPORT void
HALF_minimum(char **args, npy_intp const *dimensions, npy_intp const *steps,
             void *NPY_UNUSED(func))
{
    Loop<false, true>(args, dimensions, steps);
}

NPY_NO_EXPORT void
HALF_fmax(char **args, npy_intp const *dimensions, npy_intp const *steps,
          void *NPY_UNUSED(func))
{
    Loop<true, false>(args, dimensions, steps);
}

NPY_NO_EXPORT void
HALF_fmin(char **args, npy_intp const *dimensions, npy_intp const *steps,
          void *NPY_UNUSED(func))
{
    Loop<false, false>(args, dimensions, steps);
}

NPY_NO_EXPORT int
HALF_maximum_indexed(PyArrayMethod_Context *NPY_UNUSED(context),
                     char *const *args, npy_intp const *dimensions,
                     npy_intp const *steps, NpyAuxData *NPY_UNUSED(func))
{
    return IndexedLoop<true, true>(args, dimensions, steps);
}

NPY_NO_EXPORT int
HALF_minimum_indexed(PyArrayMethod_Context *NPY_UNUSED(context),
                     char *const *args, npy_intp const *dimensions,
                     npy_intp const *steps, NpyAuxData *NPY_UNUSED(func))
{
    return IndexedLoop<false, true>(args, dimensions, steps);
}

NPY_NO_EXPORT int
HALF_fmax_indexed(PyArrayMethod_Context *NPY_UNUSED(context),
                  char *const *args, npy_intp const *dimensions,
                  npy_intp const *steps, NpyAuxData *NPY_UNUSED(func))
{
    return IndexedLoop<true, false>(args, dimensions, steps);
}

NPY_NO_EXPORT int
HALF_fmin_indexed(PyArrayMethod_Context *NPY_UNUSED(context),
                  char *const *args, npy_intp const *dimensions,
                  npy_intp const *steps, NpyAuxData *NPY_UNUSED(func))
{
    return IndexedLoop<false, false>(args, dimensions, steps);
}

NPY_NO_EXPORT void
HALF_minimummaximum(char **args, npy_intp const *dimensions,
                    npy_intp const *steps, void *NPY_UNUSED(func))
{
    BINARY_LOOP_TWO_OUT {
        const Half in1 = Half::FromBits(*(npy_half *)ip1);
        const Half in2 = Half::FromBits(*(npy_half *)ip2);
        *(npy_half *)op1 = Select<false, true>(in1, in2).Bits();
        *(npy_half *)op2 = Select<true, true>(in1, in2).Bits();
    }
}

NPY_NO_EXPORT int
HALF_minimummaximum_reduce(PyArrayMethod_Context *NPY_UNUSED(context),
                           char *const *data, npy_intp const *dimensions,
                           npy_intp const *strides, NpyAuxData *NPY_UNUSED(auxdata))
{
    npy_intp n = dimensions[0];
    char *acc_min = data[0], *acc_max = data[1], *x = data[2];
    char *out_min = data[3], *out_max = data[4];
    if (acc_min == out_min && acc_max == out_max && strides[0] == 0 &&
            strides[1] == 0 && strides[3] == 0 && strides[4] == 0) {
        // a 1D reduction can have a single register accumulator
        Half cmin = Half::FromBits(*(npy_half *)acc_min);
        Half cmax = Half::FromBits(*(npy_half *)acc_max);
        if (cmin.IsNaN()) {
            PropagatingReduce<false, true>(cmin, cmax, x, n, strides[2]);
        }
        else if (cmax.IsNaN()) {
            PropagatingReduce<true, false>(cmin, cmax, x, n, strides[2]);
        }
        else {
            PropagatingReduce<true, true>(cmin, cmax, x, n, strides[2]);
        }
        *(npy_half *)out_min = cmin.Bits();
        *(npy_half *)out_max = cmax.Bits();
        return 0;
    }
    for (npy_intp k = 0; k < n; k++) {
        const Half v = Half::FromBits(*(npy_half *)x);
        const Half cmin = Half::FromBits(*(npy_half *)acc_min);
        const Half cmax = Half::FromBits(*(npy_half *)acc_max);
        *(npy_half *)out_min = Select<false, true>(cmin, v).Bits();
        *(npy_half *)out_max = Select<true, true>(cmax, v).Bits();
        acc_min += strides[0]; acc_max += strides[1]; x += strides[2];
        out_min += strides[3]; out_max += strides[4];
    }
    return 0;
}
