"""
Memory-layout tests for the SIMD ufunc inner loops built on the loop drivers
in numpy/_core/src/umath/simd_loops.hpp.

The drivers pick a different code path depending on the lengths and strides
they are handed: an unrolled main loop, single vectors, a partial last vector,
strided loads and stores, and a fallback for overlapping or unsupported
layouts. These tests run each converted ufunc over every length around the
vector and unroll boundaries, in contiguous, strided, negative-stride and
broadcast layouts, and check that:

- every layout gives the same result as the contiguous main loop,
- nothing is written outside the output, including between strided elements,
- the unused lanes of the last vector raise no FP exceptions.

The reference for each case is the ufunc applied once to a long contiguous
array; the elements the tests compare against all sit far from its end, so
they come from the main vector loop rather than from any of the paths under
test.
"""
import pytest

import numpy as np
from numpy.testing import assert_array_equal

# Lengths around the vector and unroll boundaries. The widest step is
# negative on int8 with AVX-512: two 64-lane vectors per unrolled iteration.
LENGTHS = sorted(set(range(70)) | {
    127, 128, 129, 130, 191, 192, 193, 255, 256, 257, 258, 383, 384, 385,
    511, 512, 513,
})
# Long enough that the elements used as references are nowhere near its end.
FULL = 4096
# Start inputs one element in, so vector loads are not aligned.
OFFSET = 1
# (input step, output step) in elements; 0 broadcasts a single input element.
LAYOUTS = [
    (1, 1), (2, 1), (-1, 1), (0, 1),
    (1, 2), (1, -1), (3, 2), (-2, -3),
]
# Sentinel elements on each side of every output buffer.
GUARD = 3
SENTINEL = 0xA5

INT_CODES = "bBhHiIlLqQ"  # one per C integer type, so each typed loop runs
UNARY_FP = ["rint", "floor", "ceil", "trunc", "sqrt", "absolute", "square",
            "reciprocal"]
FP_CLASS = ["isnan", "isinf", "isfinite", "signbit"]

CASES = (
    [("negative", c) for c in INT_CODES + "fdg"]
    + [(name, c) for name in UNARY_FP for c in "fd"]
    + [(name, c) for name in FP_CLASS for c in "fd"]
    + [("absolute", c) for c in "FD"]
)
CASE_IDS = [f"{name}-{code}" for name, code in CASES]


def _float_data(dtype, size, rng):
    finfo = np.finfo(dtype)
    specials = np.array(
        [np.nan, np.copysign(np.nan, -1), np.inf, -np.inf, 0.0, -0.0,
         0.5, -0.5, 1.5, -1.5, 2.5, -2.5],
        dtype=dtype,
    )
    specials = np.concatenate([specials, np.array(
        [finfo.smallest_subnormal, -finfo.smallest_subnormal,
         finfo.max, -finfo.max], dtype=dtype)])
    data = (rng.standard_normal(size) * 100).astype(dtype)
    # about one element in eight is special, so they land in every lane
    where = rng.random(size) < 0.125
    data[where] = rng.choice(specials, where.sum())
    return data


def _data(code, size=FULL, seed=1234):
    rng = np.random.default_rng(seed)
    dtype = np.dtype(code)
    if dtype.kind == "c":
        part = np.dtype(dtype.char.lower())
        data = np.empty(size, dtype=dtype)
        data.real = _float_data(part, size, rng)
        data.imag = _float_data(part, size, rng)
        return data
    if dtype.kind == "f":
        return _float_data(dtype, size, rng)
    info = np.iinfo(dtype)
    data = rng.integers(info.min, info.max, size, dtype=dtype, endpoint=True)
    where = rng.random(size) < 0.125
    data[where] = rng.choice(np.array([info.min, info.max, 0, 1], dtype=dtype),
                             where.sum())
    return data


def _input_view(arr, n, step):
    """n elements of arr, `step` apart, starting near OFFSET."""
    if step == 0:
        return np.broadcast_to(arr[OFFSET], (n,))
    if step > 0:
        return arr[OFFSET::step][:n]
    start = OFFSET + max(n - 1, 0) * -step
    return arr[start::step][:n]


def _output_view(dtype, n, step):
    """An output of n elements `step` apart, inside a buffer filled with
    SENTINEL bytes and padded with GUARD elements on each side.

    Returns the output view, the raw bytes and the buffer indices of the
    output's elements.
    """
    itemsize = np.dtype(dtype).itemsize
    span = (n - 1) * abs(step) + 1 if n else 0
    raw = np.full((span + 2 * GUARD) * itemsize, SENTINEL, dtype=np.uint8)
    buf = raw.view(dtype)
    out = buf[GUARD:GUARD + span][::step]
    if step > 0:
        idx = GUARD + np.arange(n) * step
    else:
        idx = GUARD + span - 1 + np.arange(n) * step
    return out, raw, idx


def _assert_untouched(raw, dtype, written, err_msg):
    items = raw.reshape(-1, np.dtype(dtype).itemsize)
    untouched = np.ones(len(items), dtype=bool)
    untouched[written] = False
    assert (items[untouched] == SENTINEL).all(), (
        f"wrote outside the output: {err_msg}")


def _assert_same(actual, desired, err_msg):
    assert_array_equal(actual, desired, err_msg=err_msg)
    if actual.dtype.kind == "f":
        # assert_array_equal treats -0.0 and 0.0 as equal; the sign matters
        notnan = ~np.isnan(desired)
        assert_array_equal(np.signbit(actual[notnan]),
                           np.signbit(desired[notnan]),
                           err_msg=f"sign of zero differs: {err_msg}")


@pytest.mark.parametrize(("name", "code"), CASES, ids=CASE_IDS)
def test_layouts(name, code):
    ufunc = getattr(np, name)
    data = _data(code)
    with np.errstate(all="ignore"):
        ref = ufunc(data)
    out_dtype = ref.dtype

    for in_step, out_step in LAYOUTS:
        for n in LENGTHS:
            err_msg = f"n={n}, in_step={in_step}, out_step={out_step}"
            inp = _input_view(data, n, in_step)
            expected = _input_view(ref, n, in_step)
            out, raw, written = _output_view(out_dtype, n, out_step)
            with np.errstate(all="ignore"):
                res = ufunc(inp, out=out)
            assert res is out
            _assert_same(out, expected, err_msg)
            _assert_untouched(raw, out_dtype, written, err_msg)
    # the input must be left alone
    assert_array_equal(data, _data(code))


@pytest.mark.parametrize(("name", "code"), CASES, ids=CASE_IDS)
def test_overlap(name, code):
    ufunc = getattr(np, name)
    data = _data(code)
    with np.errstate(all="ignore"):
        ref = ufunc(data)
    if ref.dtype != data.dtype:
        pytest.skip("output type differs from input type")

    for n in LENGTHS:
        with np.errstate(all="ignore"):
            # in place
            buf = data[OFFSET:OFFSET + n].copy()
            ufunc(buf, out=buf)
            _assert_same(buf, ref[OFFSET:OFFSET + n], f"in place, n={n}")
            # output one element behind the input: each element is read
            # before it is overwritten
            buf = data[:n + 1].copy()
            ufunc(buf[1:], out=buf[:-1])
            _assert_same(buf[:-1], ref[1:n + 1], f"output behind, n={n}")
            # output one element ahead of the input
            buf = data[:n + 1].copy()
            ufunc(buf[:-1], out=buf[1:])
            _assert_same(buf[1:], ref[:n], f"output ahead, n={n}")
            # reversed onto itself
            buf = data[:n].copy()
            ufunc(buf, out=buf[::-1])
            _assert_same(buf[::-1], ref[:n], f"reversed, n={n}")


def _safe_data(code, size):
    """Values for which none of the ufuncs under test raise an FP exception:
    finite, nonzero and small enough that square() can't overflow."""
    rng = np.random.default_rng(5678)
    dtype = np.dtype(code)
    if dtype.kind in "iu":
        return _data(code, size)
    part = np.dtype(dtype.char.lower()) if dtype.kind == "c" else dtype
    values = rng.uniform(0.5, 4.0, size).astype(part)
    if dtype.kind == "c":
        return (values + 1j * rng.uniform(0.5, 4.0, size)).astype(dtype)
    return values


@pytest.mark.parametrize(("name", "code"), CASES, ids=CASE_IDS)
def test_no_spurious_fp_exceptions(name, code):
    # The unused lanes of the last, partial vector must not raise either,
    # e.g. reciprocal fills them with 1.0 rather than 0.0.
    ufunc = getattr(np, name)
    data = _safe_data(code, FULL)
    with np.errstate(all="raise"):
        out_dtype = ufunc(data[:1]).dtype
        for in_step, out_step in LAYOUTS:
            for n in LENGTHS:
                out, _, _ = _output_view(out_dtype, n, out_step)
                ufunc(_input_view(data, n, in_step), out=out)


def test_complex_absolute_special_values():
    # 0/0 and inf/inf must not be computed, even in lanes that are discarded
    for code in "FD":
        part = np.dtype(code.lower()).type
        values = np.array([0, 0j, complex(np.inf, 0), complex(0, np.inf),
                           complex(np.inf, np.inf), complex(-np.inf, 3),
                           complex(3, 4), complex(-3, -4)], dtype=code)
        expected = np.array([0, 0, np.inf, np.inf, np.inf, np.inf, 5, 5],
                            dtype=part)
        for n in LENGTHS:
            data = np.resize(values, n)
            with np.errstate(all="raise"):
                assert_array_equal(np.absolute(data), np.resize(expected, n),
                                   err_msg=f"n={n}")


# Inputs whose rounded result is zero or near it, and the expected results.
# The sign of zero must follow the input, also where rounding is emulated.
SIGNED_ZERO_IN = [-0.0, -0.3, -0.5, 0.3, -1.5, 0.0, -0.7, 2.5]
SIGNED_ZERO_OUT = {
    "rint": [-0.0, -0.0, -0.0, 0.0, -2.0, 0.0, -1.0, 2.0],
    "floor": [-0.0, -1.0, -1.0, 0.0, -2.0, 0.0, -1.0, 2.0],
    "ceil": [-0.0, -0.0, -0.0, 1.0, -1.0, 0.0, -0.0, 3.0],
    "trunc": [-0.0, -0.0, -0.0, 0.0, -1.0, 0.0, -0.0, 2.0],
}


@pytest.mark.parametrize("code", "fd")
@pytest.mark.parametrize("name", list(SIGNED_ZERO_OUT))
def test_signed_zero_rounding(name, code):
    ufunc = getattr(np, name)
    data = np.resize(np.array(SIGNED_ZERO_IN, dtype=code), FULL)
    expected = np.resize(np.array(SIGNED_ZERO_OUT[name], dtype=code), FULL)
    for in_step, out_step in LAYOUTS:
        for n in LENGTHS:
            out, _, _ = _output_view(code, n, out_step)
            ufunc(_input_view(data, n, in_step), out=out)
            want = _input_view(expected, n, in_step)
            msg = f"n={n}, in_step={in_step}, out_step={out_step}"
            assert_array_equal(out, want, err_msg=msg)
            assert_array_equal(np.signbit(out), np.signbit(want),
                               err_msg=msg)
