import pytest

import numpy as np
from numpy.testing import assert_equal

# When an input forces a complex result, the result should use the smallest
# complex type that can hold the input without losing precision.
COMPLEX_RESULT_DTYPES = [
    (np.int8, np.complex64),
    (np.int16, np.complex64),
    (np.int32, np.complex128),
    (np.int64, np.complex128),
    (np.float16, np.complex64),
    (np.float32, np.complex64),
    (np.float64, np.complex128),
    (np.longdouble, np.clongdouble),
    (np.complex64, np.complex64),
    (np.complex128, np.complex128),
    (np.clongdouble, np.clongdouble),
]

LONGDOUBLE_IS_DOUBLE = np.finfo(np.longdouble).eps == np.finfo(np.double).eps

# `logn` and `power` also run a binary ufunc on longdouble and clongdouble.
# Where longdouble is the same as double, that ufunc picks the complex128
# loop, so the result is complex128 even though the input was kept.
BINARY_COMPLEX_RESULT_DTYPES = [
    pytest.param(dtype, expected, marks=pytest.mark.xfail(
        LONGDOUBLE_IS_DOUBLE, strict=True,
        reason="clongdouble with longdouble uses the complex128 loop "
               "when longdouble is the same as double"))
    if dtype is np.longdouble else (dtype, expected)
    for dtype, expected in COMPLEX_RESULT_DTYPES
]


def _negative_input(dtype):
    x = np.array([-4, 4], dtype=dtype)
    if dtype is np.longdouble:
        # Not exact in double, so the result changes if the input is cast
        # down to complex128 on the way.
        x[0] = -(1 + 2 * np.finfo(np.longdouble).eps)
    return x


class TestComplexResultDtype:
    # gh-28367: float16 was promoted to complex128, and longdouble and
    # clongdouble were demoted to complex128.

    @pytest.mark.parametrize("func, ufunc", [
        (np.emath.sqrt, np.sqrt),
        (np.emath.log, np.log),
        (np.emath.log2, np.log2),
        (np.emath.log10, np.log10),
    ])
    @pytest.mark.parametrize("dtype, expected", COMPLEX_RESULT_DTYPES)
    def test_negative_input(self, func, ufunc, dtype, expected):
        x = np.array([-4, 4], dtype=dtype)
        res = func(x)
        assert res.dtype.type is expected
        assert_equal(res, ufunc(x.astype(expected)))

    @pytest.mark.parametrize("func, ufunc", [
        (np.emath.arccos, np.arccos),
        (np.emath.arcsin, np.arcsin),
        (np.emath.arctanh, np.arctanh),
    ])
    @pytest.mark.parametrize("dtype, expected", COMPLEX_RESULT_DTYPES)
    def test_abs_gt_1_input(self, func, ufunc, dtype, expected):
        x = np.array([-2, 0], dtype=dtype)
        res = func(x)
        assert res.dtype.type is expected
        assert_equal(res, ufunc(x.astype(expected)))

    @pytest.mark.parametrize("dtype, expected", BINARY_COMPLEX_RESULT_DTYPES)
    def test_logn(self, dtype, expected):
        x = _negative_input(dtype)
        n = np.array(2, dtype=dtype)
        res = np.emath.logn(n, x)
        assert res.dtype.type is expected
        assert_equal(res, np.log(x.astype(expected)) / np.log(n))

    @pytest.mark.parametrize("dtype, expected", BINARY_COMPLEX_RESULT_DTYPES)
    def test_power(self, dtype, expected):
        x = _negative_input(dtype)
        p = np.array(2, dtype=dtype)
        res = np.emath.power(x, p)
        assert res.dtype.type is expected
        assert_equal(res, np.power(x.astype(expected), p))

    def test_known_values(self):
        assert_equal(np.emath.sqrt(np.float16(-4)), np.complex64(2j))
        assert_equal(np.emath.sqrt(np.longdouble(-4)), np.clongdouble(2j))
        assert_equal(np.emath.log(np.float16(-1)),
                     np.complex64(np.pi * 1j))

    @pytest.mark.parametrize("dtype, expected", [
        (np.float16, np.complex64),
        (np.longdouble, np.clongdouble),
    ])
    def test_scalar_input(self, dtype, expected):
        res = np.emath.sqrt(dtype(-4))
        assert type(res) is expected
        assert_equal(res, np.sqrt(expected(-4)))

    @pytest.mark.parametrize("dtype, expected", [
        (np.uint8, np.complex64),
        (np.uint16, np.complex64),
        (np.uint32, np.complex128),
        (np.uint64, np.complex128),
    ])
    def test_unsigned_abs_gt_1_input(self, dtype, expected):
        x = np.array([0, 2], dtype=dtype)
        res = np.emath.arccos(x)
        assert res.dtype.type is expected
        assert_equal(res, np.arccos(x.astype(expected)))

    @pytest.mark.parametrize("dtype", [
        np.float16, np.float32, np.float64, np.longdouble,
    ])
    def test_real_result_keeps_dtype(self, dtype):
        # No complex result is needed, so the input dtype is kept.
        x = np.array([1, 4], dtype=dtype)
        res = np.emath.sqrt(x)
        assert res.dtype.type is dtype
        assert_equal(res, np.sqrt(x))

    @pytest.mark.skipif(
        np.finfo(np.longdouble).eps == np.finfo(np.double).eps,
        reason="longdouble is no more precise than double")
    def test_longdouble_precision_kept(self):
        # The other tests use values that are exact in any precision. This
        # one is not exact in double, so it gives a different answer if the
        # input is cast down to complex128 on the way.
        x = -(np.longdouble(1) + 2 * np.finfo(np.longdouble).eps)
        res = np.emath.sqrt(x)
        assert res.dtype.type is np.clongdouble
        # sqrt(1 + 2*eps) is about 1 + eps, while in double it would be 1.
        assert res.imag > 1
        assert_equal(res, np.sqrt(np.clongdouble(x)))
