import copy
import gc
import io
import json
import math
import operator
import pickle
import warnings
import weakref

import pytest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


class TestBFloat16TypeAndDType:
    def test_scalar_hierarchy(self):
        assert issubclass(np.bfloat16, np.floating)
        assert issubclass(np.bfloat16, np.inexact)
        assert issubclass(np.bfloat16, np.number)
        assert issubclass(np.bfloat16, np.generic)
        assert not issubclass(np.bfloat16, np.integer)
        assert not issubclass(np.bfloat16, np.complexfloating)

        x = np.bfloat16(1.5)
        assert isinstance(x, np.bfloat16)
        assert isinstance(x, np.floating)
        assert isinstance(x, np.inexact)
        assert isinstance(x, np.number)
        assert isinstance(x, np.generic)

    def test_issubdtype_and_isdtype(self):
        assert np.issubdtype(np.bfloat16, np.floating)
        assert np.issubdtype(np.dtype("bfloat16"), np.floating)
        assert np.issubdtype(np.bfloat16, np.inexact)
        assert np.issubdtype(np.bfloat16, np.number)
        assert np.issubdtype(np.bfloat16, np.bfloat16)
        assert not np.issubdtype(np.bfloat16, np.float16)
        assert not np.issubdtype(np.bfloat16, np.float32)

        assert np.isdtype(np.bfloat16, "real floating")
        assert np.isdtype(np.dtype("bfloat16"), "real floating")
        assert np.isdtype(np.bfloat16, "numeric")
        assert np.isdtype(np.bfloat16, np.bfloat16)
        assert not np.isdtype(np.bfloat16, "integral")
        assert not np.isdtype(np.bfloat16, "complex floating")

    def test_dtype_properties(self):
        dt = np.dtype(np.bfloat16)
        assert dt == np.dtype("bfloat16")
        assert dt == np.dtypes.BFloat16DType()
        assert isinstance(dt, np.dtypes.BFloat16DType)
        assert dt.type is np.bfloat16
        assert dt.itemsize == 2
        assert dt.alignment == 2
        assert dt.kind == "f"
        assert dt.char == "\x00"
        assert dt.name == "bfloat16"
        assert dt.byteorder == "="
        assert dt.str in ("<bfloat16", ">bfloat16")
        assert str(dt) == "bfloat16"
        assert repr(dt) == "dtype('bfloat16')"
        assert hash(dt) == hash(np.dtype("bfloat16"))
        assert dt == "bfloat16"
        assert dt == np.bfloat16
        assert dt != np.float16
        assert dt != np.float32
        assert np.dtype(np.bfloat16, copy=True) is not dt

        assert "E" not in np.typecodes["Float"]
        assert "E" not in np.typecodes["AllFloat"]
        assert "E" not in np.typecodes["All"]

    def test_dtype_string_roundtrips(self):
        assert np.dtype("bfloat16") == np.dtype(np.bfloat16)
        assert np.dtype("=bfloat16") == np.dtype(np.bfloat16)
        assert np.dtype("|bfloat16") == np.dtype(np.bfloat16)
        assert np.dtype("<bfloat16") != np.dtype(">bfloat16")
        assert np.sctypeDict["bfloat16"] is np.bfloat16
        with pytest.raises(TypeError):
            np.dtype("E")

        st = np.dtype([("x", np.bfloat16), ("y", ">bfloat16")])
        assert np.dtype(eval(repr(st), {"dtype": np.dtype})) == st

    def test_byteorder_and_byteswap(self):
        dt = np.dtype("bfloat16")
        swapped = dt.newbyteorder()
        assert swapped != dt
        assert swapped.newbyteorder() == dt
        arr = np.array([1.0, -2.5, 3.5, 0.0], dtype=dt)
        arr_swapped = arr.astype(swapped)
        assert_array_equal(arr_swapped.astype(dt), arr)
        assert_array_equal(arr_swapped.astype(np.float32), arr.astype(np.float32))

        sw = arr.byteswap()
        assert sw.dtype == arr.dtype
        assert_array_equal(sw.byteswap(), arr)
        ar = np.arange(5, dtype=swapped)
        assert ar.dtype == swapped
        assert_array_equal(ar.astype(np.float32), np.arange(5, dtype=np.float32))

    def test_metadata_gc_newbyteorder_and_pickle(self):
        class Payload:
            pass

        p = Payload()
        ref = weakref.ref(p)
        dt = np.dtype(np.bfloat16, metadata={"p": p})
        del p, dt
        gc.collect()
        assert ref() is None

        dt_m = np.dtype(np.bfloat16, metadata={"unit": "m"})
        assert dt_m.metadata == {"unit": "m"}
        assert dt_m == np.dtype(np.bfloat16)
        assert dt_m.newbyteorder().metadata == {"unit": "m"}
        assert pickle.loads(pickle.dumps(dt_m)).metadata == {"unit": "m"}


class TestBFloat16Scalar:
    def test_construction(self):
        assert float(np.bfloat16()) == 0.0
        assert float(np.bfloat16(1.5)) == 1.5
        assert float(np.bfloat16(-2.25)) == -2.25
        assert float(np.bfloat16(3)) == 3.0
        assert float(np.bfloat16(True)) == 1.0
        assert float(np.bfloat16(False)) == 0.0
        assert float(np.bfloat16("1.5")) == 1.5
        assert math.isinf(float(np.bfloat16("inf")))
        assert math.isnan(float(np.bfloat16("nan")))
        assert math.isnan(float(np.bfloat16(None)))
        assert float(np.bfloat16(np.float32(1.5))) == 1.5
        assert float(np.bfloat16(np.float16(1.5))) == 1.5
        assert float(np.bfloat16(np.int32(7))) == 7.0
        assert float(np.bfloat16(np.array(2.5, dtype=np.float32))) == 2.5

        arr = np.bfloat16([1.0, 2.0, 3.0])
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.dtype("bfloat16")
        assert_array_equal(
            arr.astype(np.float32), np.array([1.0, 2.0, 3.0], dtype=np.float32)
        )
        assert_array_equal(
            np.bfloat16(range(3)), np.array([0.0, 1.0, 2.0], dtype=np.bfloat16)
        )

        with pytest.raises(TypeError):
            np.bfloat16(x=1.5)

    def test_subclassing_and_int_subclass_overflow(self):
        class MyBF16(np.bfloat16):
            pass

        x = MyBF16(1.5)
        assert type(x) is MyBF16
        assert isinstance(x, np.bfloat16)
        assert float(x) == 1.5
        assert type(MyBF16()) is MyBF16
        assert type(MyBF16.fromhex("0x1.8p+0")) is MyBF16

        class BadInt(int):
            def __neg__(self):
                return "not_an_int"

        res = np.bfloat16(BadInt(-(1 << 100)))
        assert np.isfinite(res) and res < 0

    def test_single_rounding_no_double_rounding(self):
        # 1.0 + 2^-8 is the exact midpoint between 1.0 (even) and 1.0 + 2^-7 (odd)
        below = 1.0 + 2.0**-8 - 2.0**-25
        assert float(np.bfloat16(below)) == 1.0
        mid = 1.0 + 2.0**-8
        assert float(np.bfloat16(mid)) == 1.0
        above = 1.0 + 2.0**-8 + 2.0**-25
        assert float(np.bfloat16(above)) == 1.0 + 2.0**-7

        # Large Python int overflow and rounding
        with pytest.warns(RuntimeWarning, match="overflow"):
            assert math.isinf(float(np.bfloat16(1 << 130)))
        with pytest.warns(RuntimeWarning, match="overflow"):
            assert float(np.bfloat16(-(1 << 130))) == float("-inf")
        assert float(np.bfloat16((1 << 70) + (1 << 62) - 1)) == float(1 << 70)
        assert float(np.bfloat16((1 << 70) + (1 << 62) + 1)) == float(
            (1 << 70) + (1 << 63)
        )

        # int32 / uint32 single rounding
        val = 16842753
        expected = np.bfloat16(16908288)
        assert np.array([val], dtype=np.int32).astype(np.bfloat16)[0] == expected
        assert np.array([val], dtype=np.uint32).astype(np.bfloat16)[0] == expected

    def test_bit_patterns_all_65536(self):
        all_u16 = np.arange(65536, dtype=np.uint16)
        all_bf16 = all_u16.view(np.bfloat16)
        all_f32 = all_bf16.astype(np.float32)
        expected_f32 = (all_u16.astype(np.uint32) << 16).view(np.float32)

        finite_or_inf = ~np.isnan(expected_f32)
        assert_array_equal(all_f32[finite_or_inf], expected_f32[finite_or_inf])
        assert_array_equal(np.isnan(all_f32), np.isnan(expected_f32))

        roundtrip_u16 = all_f32.astype(np.bfloat16).view(np.uint16)
        assert_array_equal(roundtrip_u16[finite_or_inf], all_u16[finite_or_inf])

    def test_hash_methods_and_formatting(self):
        for v in [0.0, -0.0, 1.0, -1.0, 2.5, 100.0, float("inf"), float("-inf")]:
            b = np.bfloat16(v)
            assert hash(b) == hash(float(b))
        assert hash(np.bfloat16(1.0)) == hash(1)
        assert hash(np.bfloat16(0.0)) == hash(np.bfloat16(-0.0))

        assert np.bfloat16(2.0).is_integer()
        assert not np.bfloat16(2.5).is_integer()
        assert not np.bfloat16("inf").is_integer()
        assert not np.bfloat16("nan").is_integer()

        assert np.bfloat16(1.5).as_integer_ratio() == (3, 2)
        assert np.bfloat16.fromhex(np.bfloat16(1.5).hex()) == np.bfloat16(1.5)
        assert math.floor(np.bfloat16(1.5)) == 1
        assert math.ceil(np.bfloat16(1.5)) == 2
        assert math.trunc(np.bfloat16(-1.5)) == -1
        assert round(np.bfloat16(2.5)) == 2
        assert round(np.bfloat16(3.5)) == 4
        assert f"{np.bfloat16(1.5):.2f}" == "1.50"
        assert str(np.bfloat16(1.5)) == "1.5"
        assert "e+" in str(np.bfloat16(1e15))
        assert repr(np.bfloat16(1.5)) == "np.bfloat16(1.5)"
        with np.printoptions(legacy="1.25"):
            assert repr(np.bfloat16(1.5)) == "1.5"

    def test_scalar_fp_warnings(self):
        with pytest.warns(RuntimeWarning, match="divide by zero"):
            res = np.bfloat16(1.0) / np.bfloat16(0.0)
        assert np.isposinf(res)

        with pytest.warns(RuntimeWarning, match="overflow"):
            np.bfloat16(1.0) + 1e300

        with pytest.warns(RuntimeWarning, match="overflow"):
            assert np.isposinf(np.bfloat16(1e39))

        with pytest.warns(RuntimeWarning, match="overflow"):
            assert np.isposinf(np.bfloat16.fromhex("0x1p+200"))

        with pytest.warns(RuntimeWarning, match="overflow"):
            assert np.isposinf(round(np.finfo(np.bfloat16).max, -37))


class TestBFloat16ArithmeticAndReductions:
    @pytest.mark.parametrize(
        "op",
        [
            operator.add,
            operator.sub,
            operator.mul,
            operator.truediv,
            operator.floordiv,
            operator.mod,
        ],
    )
    def test_binary_ops_scalar_and_array(self, op):
        vals = np.array([-3.5, -1.0, 0.5, 1.5, 4.0], dtype=np.bfloat16)
        other = np.array([2.0, -0.5, 1.0, 2.5, -2.0], dtype=np.bfloat16)

        res_arr = op(vals, other)
        assert res_arr.dtype == np.dtype("bfloat16")
        expected = op(vals.astype(np.float32), other.astype(np.float32)).astype(
            np.bfloat16
        )
        assert_array_equal(res_arr, expected)

        for a, b in zip(vals, other):
            r = op(a, b)
            assert isinstance(r, np.bfloat16)
            assert r == op(np.float32(a), np.float32(b)).astype(np.bfloat16)

    def test_unary_ops(self):
        a = np.array([-2.5, -0.0, 0.0, 1.5, 4.0], dtype=np.bfloat16)
        assert_array_equal(-a, (-a.astype(np.float32)).astype(np.bfloat16))
        assert_array_equal(+a, a)
        assert_array_equal(abs(a), abs(a.astype(np.float32)).astype(np.bfloat16))

    def test_reductions(self):
        a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.bfloat16)
        assert np.sum(a) == np.bfloat16(21.0)
        assert np.sum(a).dtype == np.dtype("bfloat16")
        assert_array_equal(
            np.sum(a, axis=0), np.array([5.0, 7.0, 9.0], dtype=np.bfloat16)
        )
        assert_array_equal(np.sum(a, axis=1), np.array([6.0, 15.0], dtype=np.bfloat16))

        assert np.prod(a) == np.bfloat16(720.0)
        assert np.prod(a).dtype == np.dtype("bfloat16")
        assert np.min(a) == np.bfloat16(1.0)
        assert np.max(a) == np.bfloat16(6.0)
        assert np.argmin(a) == 0
        assert np.argmax(a) == 5
        assert np.mean(a) == np.bfloat16(3.5)
        assert_array_equal(
            np.cumsum(a[0]), np.array([1.0, 3.0, 6.0], dtype=np.bfloat16)
        )
        assert_array_equal(
            np.cumprod(a[0]), np.array([1.0, 2.0, 6.0], dtype=np.bfloat16)
        )

        # Empty reductions and negative zero preservation
        empty = np.array([], dtype=np.bfloat16)
        assert np.sum(empty) == np.bfloat16(0.0)
        assert not np.signbit(np.sum(empty))
        assert np.prod(empty) == np.bfloat16(1.0)
        assert np.signbit(np.sum(np.array([-0.0], dtype=np.bfloat16)))

        # var / std / ptp / clip
        assert_allclose(float(np.ptp(a)), 5.0)
        assert_array_equal(
            np.clip(a, 2.0, 5.0),
            np.array([[2.0, 2.0, 3.0], [4.0, 5.0, 5.0]], dtype=np.bfloat16),
        )
        assert_allclose(
            float(np.var(a)), float(np.var(a.astype(np.float32))), rtol=1e-2
        )
        assert_allclose(
            float(np.std(a)), float(np.std(a.astype(np.float32))), rtol=1e-2
        )

    def test_large_reductions_precision(self):
        ones = np.ones(1000, dtype=np.bfloat16)
        assert np.sum(ones) == np.bfloat16(1000.0)
        assert np.mean(ones) == np.bfloat16(1.0)
        assert np.std(ones) == np.bfloat16(0.0)
        assert np.var(ones) == np.bfloat16(0.0)

        ramp = np.arange(1000).astype(np.bfloat16)
        expected_var = np.var(ramp.astype(np.float32))
        assert_allclose(float(np.var(ramp)), expected_var, rtol=2e-2)
        assert_allclose(
            float(np.var(ramp, mean=np.mean(ramp))), float(np.var(ramp)), rtol=2e-2
        )

    def test_matmul_dot_gufuncs_and_einsum(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.bfloat16)
        b = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.bfloat16)
        expected = np.array([[19.0, 22.0], [43.0, 50.0]], dtype=np.bfloat16)
        res_matmul = a @ b
        assert res_matmul.dtype == np.dtype("bfloat16")
        assert_array_equal(res_matmul, expected)

        res_dot = np.dot(a, b)
        assert res_dot.dtype == np.dtype("bfloat16")
        assert_array_equal(res_dot, expected)

        v1 = np.array([1.0, 2.0, 3.0], dtype=np.bfloat16)
        v2 = np.array([4.0, 5.0, 6.0], dtype=np.bfloat16)
        m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.bfloat16)
        assert np.dot(v1, v2) == np.bfloat16(32.0)
        assert np.vecdot(v1, v2) == np.bfloat16(32.0)
        assert np.linalg.vecdot(v1, v2) == np.bfloat16(32.0)
        assert_array_equal(np.matvec(m, v1), np.array([14.0, 32.0], dtype=np.bfloat16))
        assert_array_equal(
            np.vecmat(np.array([1.0, 2.0], dtype=np.bfloat16), m),
            np.array([9.0, 12.0, 15.0], dtype=np.bfloat16),
        )
        assert np.einsum("i,i->", v1, v2) == np.bfloat16(32.0)
        assert_array_equal(
            np.einsum("ij,j->i", m, v1), np.array([14.0, 32.0], dtype=np.bfloat16)
        )

        # bfloat16-range overflow warning in matmul (finite in float32,
        # overflows bfloat16)
        big = np.array(
            [np.finfo(np.bfloat16).max, np.bfloat16(2.0**119)], dtype=np.bfloat16
        )
        ones = np.array([1.0, 1.0], dtype=np.bfloat16)
        with pytest.warns(RuntimeWarning, match="overflow"):
            out_ovf = np.matmul(big, ones)
        assert np.isposinf(out_ovf)


class TestBFloat16Ufuncs:
    @pytest.mark.parametrize(
        "ufunc",
        [
            np.negative,
            np.positive,
            np.absolute,
            np.fabs,
            np.rint,
            np.sign,
            np.conjugate,
            np.square,
            np.reciprocal,
            np.sqrt,
            np.cbrt,
            np.exp,
            np.exp2,
            np.expm1,
            np.log,
            np.log2,
            np.log10,
            np.log1p,
            np.sin,
            np.cos,
            np.tan,
            np.arctan,
            np.sinh,
            np.cosh,
            np.tanh,
            np.arcsinh,
            np.deg2rad,
            np.rad2deg,
            np.floor,
            np.ceil,
            np.trunc,
            np.spacing,
        ],
    )
    def test_unary_math_ufuncs(self, ufunc):
        x = np.array([0.5, 1.0, 1.5, 2.0, 4.0], dtype=np.bfloat16)
        got = ufunc(x)
        assert got.dtype == np.dtype("bfloat16")
        if ufunc is np.spacing:
            assert_array_equal(
                got, np.array([2**-8, 2**-7, 2**-7, 2**-6, 2**-5], dtype=np.bfloat16)
            )
        else:
            assert_array_equal(got, ufunc(x.astype(np.float32)).astype(np.bfloat16))

    def test_predicates_and_special_ufuncs(self):
        x = np.array([-np.inf, -1.0, -0.0, 0.0, 1.0, np.inf, np.nan], dtype=np.bfloat16)
        assert_array_equal(
            np.isfinite(x), [False, True, True, True, True, False, False]
        )
        assert_array_equal(np.isinf(x), [True, False, False, False, False, True, False])
        assert_array_equal(
            np.isnan(x), [False, False, False, False, False, False, True]
        )
        assert_array_equal(np.signbit(x)[:6], [True, True, True, False, False, False])

        y = np.array([1.5, -2.25], dtype=np.bfloat16)
        frac, integ = np.modf(y)
        assert frac.dtype == np.dtype("bfloat16")
        assert integ.dtype == np.dtype("bfloat16")
        assert_array_equal(frac, np.array([0.5, -0.25], dtype=np.bfloat16))
        assert_array_equal(integ, np.array([1.0, -2.0], dtype=np.bfloat16))

        mant, exp = np.frexp(np.array([1.0, 4.0], dtype=np.bfloat16))
        assert mant.dtype == np.dtype("bfloat16")
        assert_array_equal(np.ldexp(mant, exp), np.array([1.0, 4.0], dtype=np.bfloat16))

        q, r = np.divmod(
            np.array([7.0, -7.0], dtype=np.bfloat16),
            np.array([2.0, 2.0], dtype=np.bfloat16),
        )
        assert q.dtype == np.dtype("bfloat16")
        assert r.dtype == np.dtype("bfloat16")
        assert_array_equal(q, np.array([3.0, -4.0], dtype=np.bfloat16))
        assert_array_equal(r, np.array([1.0, 1.0], dtype=np.bfloat16))

        assert np.nextafter(np.bfloat16(1.0), np.bfloat16(2.0)) == np.bfloat16(
            1.0 + 2**-7
        )

        # spacing edge cases: -0.0 and max overflow
        s_neg0 = np.spacing(np.bfloat16(-0.0))
        assert s_neg0 == np.finfo(np.bfloat16).smallest_subnormal
        assert not np.signbit(s_neg0)
        with pytest.warns(RuntimeWarning, match="overflow"):
            s_max = np.spacing(np.finfo(np.bfloat16).max)
        assert np.isposinf(s_max)

    def test_divmod_and_floor_divide_edge_cases(self):
        a = np.array([1.0, -1.0, 0.0], dtype=np.bfloat16)
        z = np.zeros(3, dtype=np.bfloat16)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.floor_divide(a, z)
            q2, r2 = np.divmod(a, z)
        assert np.isposinf(q[0]) and np.isneginf(q[1]) and np.isnan(q[2])
        assert_array_equal(q[:2], q2[:2])
        assert np.all(np.isnan(r2))

        with pytest.warns(RuntimeWarning, match="divide by zero"):
            res = np.bfloat16(1.0) // np.bfloat16(0.0)
        assert np.isposinf(res)

        # No spurious FP exceptions between floor_divide and remainder
        with np.errstate(invalid="raise", divide="ignore"):
            assert np.isposinf(np.floor_divide(np.bfloat16(1.0), np.bfloat16(0.0)))
        with np.errstate(divide="raise", invalid="ignore"):
            assert np.isnan(np.remainder(np.bfloat16(1.0), np.bfloat16(0.0)))

        # bfloat16-range overflow warning in divmod
        with pytest.warns(RuntimeWarning, match="overflow"):
            q_ovf, _ = np.divmod(np.bfloat16(3.38953139e38), np.bfloat16(0.5))
        assert np.isposinf(q_ovf)

    def test_ldexp_and_float_power(self):
        x = np.array([1.0, 1.5], dtype=np.bfloat16)
        assert_array_equal(np.ldexp(x, 3), np.array([8.0, 12.0], dtype=np.bfloat16))
        assert_array_equal(
            np.ldexp(x, np.array([2, -1], dtype=np.int8)),
            np.array([4.0, 0.75], dtype=np.bfloat16),
        )
        assert_array_equal(
            np.ldexp(x, np.array([2, -1], dtype=np.int16)),
            np.array([4.0, 0.75], dtype=np.bfloat16),
        )
        res_ld = np.ldexp(
            np.array([1.0], dtype=np.float32),
            np.array([2], dtype=np.int32),
            dtype=np.bfloat16,
        )
        assert res_ld.dtype == np.dtype(np.bfloat16)
        assert_array_equal(res_ld, np.array([4.0], dtype=np.bfloat16))

        a = np.array([2.0, 3.0], dtype=np.bfloat16)
        res = np.float_power(a, a)
        assert res.dtype == np.float64
        assert_allclose(res, [4.0, 27.0])
        assert np.float_power.reduce(a) == np.float64(8.0)
        assert_array_equal(
            np.float_power.accumulate(a), np.array([2.0, 8.0], dtype=np.float64)
        )

    def test_comparisons_logical_and_minmax(self):
        a = np.array([1.0, 2.0, np.nan, -1.0], dtype=np.bfloat16)
        b = np.array([1.0, 3.0, 1.0, -2.0], dtype=np.bfloat16)
        assert_array_equal(a == b, [True, False, False, False])
        assert_array_equal(a != b, [False, True, True, True])
        assert_array_equal(a < b, [False, True, False, False])
        assert_array_equal(a <= b, [True, True, False, False])
        assert_array_equal(a > b, [False, False, False, True])
        assert_array_equal(a >= b, [True, False, False, True])

        mx = np.maximum(a, b)
        assert np.isnan(mx[2])
        assert_array_equal(mx[[0, 1, 3]], np.array([1.0, 3.0, -1.0], dtype=np.bfloat16))
        assert_array_equal(
            np.fmax(a, b), np.array([1.0, 3.0, 1.0, -1.0], dtype=np.bfloat16)
        )

        with pytest.raises(TypeError):
            np.equal.reduce(a[:2])
        with pytest.raises(TypeError):
            np.less.reduce(a[:2])

        bf = np.array([0.0, 1.0], dtype=np.bfloat16)
        assert_array_equal(np.logical_and(bf, np.array([True, True])), [False, True])
        assert_array_equal(
            np.logical_or(bf, np.array([0.0, 0.0], dtype=np.float32)), [False, True]
        )

    def test_ufunc_dtype_and_signature_promotion(self):
        a = np.array([1.0, 2.0], dtype=np.bfloat16)
        b = np.array([3.0, 4.0], dtype=np.bfloat16)
        f32 = np.array([1.0, 2.0], dtype=np.float32)

        res = np.add(a, b, dtype=np.float32)
        assert res.dtype == np.float32
        assert_array_equal(res, np.array([4.0, 6.0], dtype=np.float32))
        assert np.add(a, b, signature=(None, None, "f4")).dtype == np.float32
        assert np.matmul(a, b, dtype=np.float32) == np.float32(11.0)
        assert list(np.equal(a, b, dtype=object)) == [False, False]
        assert (
            np.clip(a, np.bfloat16(1.5), np.bfloat16(1.75), dtype=np.float32).dtype
            == np.float32
        )
        assert np.sqrt(a, dtype=np.float32).dtype == np.float32

        q, r = np.divmod(a, b, signature=(None, None, None, "f4"))
        assert q.dtype == np.float32 and r.dtype == np.float32
        frac, integ = np.modf(a, dtype=np.float32)
        assert frac.dtype == np.float32 and integ.dtype == np.float32

        # Explicit dtype=np.bfloat16 on float32 and bfloat16 inputs
        assert np.sum(f32, dtype=np.bfloat16) == np.bfloat16(3.0)
        assert np.sum(a, dtype=np.bfloat16) == np.bfloat16(3.0)
        assert np.mean(f32, dtype=np.bfloat16) == np.bfloat16(1.5)
        assert np.prod(f32, dtype=np.bfloat16) == np.bfloat16(2.0)
        assert_array_equal(
            np.cumsum(f32, dtype=np.bfloat16), np.array([1.0, 3.0], dtype=np.bfloat16)
        )
        assert_array_equal(
            np.add(f32, f32, dtype=np.bfloat16), np.array([2.0, 4.0], dtype=np.bfloat16)
        )
        assert_array_equal(
            np.add(a, a, dtype=np.bfloat16), np.array([2.0, 4.0], dtype=np.bfloat16)
        )
        assert np.sqrt(f32, dtype=np.bfloat16).dtype == np.dtype(np.bfloat16)
        assert np.matmul(f32, f32, dtype=np.bfloat16) == np.bfloat16(5.0)

        with pytest.warns(RuntimeWarning, match="overflow"):
            np.array([np.finfo(np.bfloat16).max]) + np.array([np.bfloat16(2.0**119)])

        # Incompatible explicit signatures must raise TypeError, not
        # overwrite fixed slots
        with pytest.raises(TypeError):
            np.add(a, b, signature=("bfloat16", "bfloat16", "f4"))
        with pytest.raises(TypeError):
            np.divmod(a, b, signature=(None, None, "f4", "f8"))
        with pytest.raises(TypeError):
            np.equal(a, b, signature=("bfloat16", "f4", "?"))


class TestBFloat16PromotionAndCasting:
    @pytest.mark.parametrize(
        "other, expected",
        [
            (np.bool_, np.bfloat16),
            (np.int8, np.bfloat16),
            (np.uint8, np.bfloat16),
            (np.int16, np.float32),
            (np.uint16, np.float32),
            (np.int32, np.float64),
            (np.uint32, np.float64),
            (np.int64, np.float64),
            (np.uint64, np.float64),
            (np.float16, np.float32),
            (np.float32, np.float32),
            (np.float64, np.float64),
            (np.longdouble, np.longdouble),
            (np.complex64, np.complex64),
            (np.complex128, np.complex128),
            (np.clongdouble, np.clongdouble),
        ],
    )
    def test_result_type(self, other, expected):
        assert np.result_type(np.bfloat16, other) == np.dtype(expected)
        assert np.result_type(other, np.bfloat16) == np.dtype(expected)

    def test_nep50_and_string_promotion(self):
        arr = np.array([1.0, 2.0], dtype=np.bfloat16)
        assert (arr + 1).dtype == np.dtype("bfloat16")
        assert (arr + 1.5).dtype == np.dtype("bfloat16")
        assert (1.5 + arr).dtype == np.dtype("bfloat16")
        assert (arr + np.float32(1.0)).dtype == np.dtype("float32")
        assert (arr + np.float16(1.0)).dtype == np.dtype("float32")

        assert np.common_type(arr) is np.bfloat16
        assert np.common_type(arr, np.array([1.0], dtype=np.float16)) is np.float32

        assert np.result_type(np.bfloat16, "U5") == np.dtype("U32")
        assert np.array([np.bfloat16(1.0), "abc"]).dtype.kind == "U"

    @pytest.mark.parametrize(
        "target",
        [
            np.bool_,
            np.int8,
            np.uint8,
            np.int16,
            np.uint16,
            np.int32,
            np.uint32,
            np.int64,
            np.uint64,
            np.float16,
            np.float32,
            np.float64,
            np.longdouble,
            np.complex64,
            np.complex128,
            object,
            str,
            bytes,
        ],
    )
    def test_cast_roundtrip(self, target):
        arr = np.array([0.0, 1.0, 2.0, 4.0], dtype=np.bfloat16)
        casted = arr.astype(target)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
            back = casted.astype(np.bfloat16)
        if target is np.bool_:
            assert_array_equal(back, np.array([0.0, 1.0, 1.0, 1.0], dtype=np.bfloat16))
        else:
            assert_array_equal(back, arr)

    def test_cast_warnings_and_edge_cases(self):
        with pytest.warns(np.exceptions.ComplexWarning):
            out = np.array([1.0 + 2.0j], dtype=np.complex64).astype(np.bfloat16)
        assert_array_equal(out, np.array([1.0], dtype=np.bfloat16))

        with pytest.warns(RuntimeWarning, match="invalid value"):
            np.array([np.nan], dtype=np.bfloat16).astype(np.int32)
        with pytest.warns(RuntimeWarning, match="overflow"):
            np.array([1e39], dtype=np.float64).astype(np.bfloat16)
        with pytest.warns(RuntimeWarning, match="overflow"):
            np.array([3.4e38], dtype=np.float32).astype(np.bfloat16)
        with pytest.warns(RuntimeWarning, match="overflow"):
            np.array([1e10], dtype=np.bfloat16).astype(np.float16)
        with pytest.warns(RuntimeWarning, match="overflow"):
            np.array(["1e39"], dtype=np.dtypes.StringDType()).astype(np.bfloat16)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out_u8 = np.array([-0.5], dtype=np.bfloat16).astype(np.uint8)
            assert out_u8[0] == 0
            assert not any(issubclass(x.category, RuntimeWarning) for x in w)

        # None -> NaN
        a = np.array([None, 1.0], dtype=np.bfloat16)
        assert np.isnan(a[0]) and a[1] == np.bfloat16(1.0)
        a[1] = None
        assert np.isnan(a[1])
        b = np.array([None, 2.0], dtype=object).astype(np.bfloat16)
        assert np.isnan(b[0]) and b[1] == np.bfloat16(2.0)

        # StringDType, timedelta, and string cast safety
        bf = np.array([1.5, -2.0], dtype=np.bfloat16)
        s = bf.astype(np.dtypes.StringDType())
        assert list(s) == ["1.5", "-2.0"]
        assert_array_equal(s.astype(np.bfloat16), bf)

        missing = np.array(
            ["MISSING", "1.5"], dtype=np.dtypes.StringDType(na_object="MISSING")
        )
        with pytest.raises(ValueError, match="missing data"):
            missing.astype(np.bfloat16)

        td = bf.astype("timedelta64[s]")
        assert_array_equal(td, np.array([1, -2], dtype="timedelta64[s]"))
        assert_array_equal(
            td.astype(np.bfloat16), np.array([1.0, -2.0], dtype=np.bfloat16)
        )

        assert not np.can_cast(np.bfloat16, "U3")
        assert not np.can_cast(np.bfloat16, "S2")
        assert np.can_cast(np.bfloat16, "U32")
        assert np.can_cast(np.bfloat16, "S32")

    def test_overlapping_contiguous_slice_copy(self):
        for dt in (np.dtype("bfloat16"), np.dtype("bfloat16").newbyteorder()):
            x = np.arange(10, dtype=dt)
            x[:-1] = x[1:]
            assert_array_equal(x.astype(np.float32), [1, 2, 3, 4, 5, 6, 7, 8, 9, 9])

            x_rev = np.arange(10, dtype=dt)
            x_rev[1:] = x_rev[:-1]
            assert_array_equal(x_rev.astype(np.float32), [0, 0, 1, 2, 3, 4, 5, 6, 7, 8])

            y = np.arange(10, dtype=dt)
            np.copyto(y[:-1], y[1:])
            assert_array_equal(y.astype(np.float32), [1, 2, 3, 4, 5, 6, 7, 8, 9, 9])


class TestBFloat16SortFinfoInterop:
    @pytest.mark.parametrize(
        "kind", ["quicksort", "mergesort", "stablesort", "heapsort"]
    )
    def test_sort_and_argsort(self, kind):
        a = np.array([3.0, np.nan, -1.0, 0.0, 2.0, np.nan, -5.0], dtype=np.bfloat16)
        s = np.sort(a, kind=kind)
        assert_array_equal(
            s[:5], np.array([-5.0, -1.0, 0.0, 2.0, 3.0], dtype=np.bfloat16)
        )
        assert np.all(np.isnan(s[5:]))

        idx = np.argsort(a, kind=kind)
        assert_array_equal(
            a[idx][:5], np.array([-5.0, -1.0, 0.0, 2.0, 3.0], dtype=np.bfloat16)
        )
        assert np.all(np.isnan(a[idx][5:]))

    def test_finfo(self):
        info = np.finfo(np.bfloat16)
        assert info is np.finfo("bfloat16")
        assert info is np.finfo(np.dtype("bfloat16"))
        assert info.dtype == np.dtype("bfloat16")
        assert info.bits == 16
        assert info.nmant == 7
        assert info.nexp == 8
        assert info.minexp == -126
        assert info.maxexp == 128
        assert info.precision == 2
        assert info.eps == np.bfloat16(2.0**-7)
        assert info.epsneg == np.bfloat16(2.0**-8)
        assert info.smallest_normal == np.bfloat16(2.0**-126)
        assert info.smallest_subnormal == np.bfloat16(2.0**-133)
        assert info.tiny == info.smallest_normal
        assert info.max == np.bfloat16(float.fromhex("0x1.fep+127"))
        assert info.min == -info.max
        assert str(info)

    def test_pickle_copy_and_npy_io(self, tmp_path):
        s = np.bfloat16(3.5)
        assert pickle.loads(pickle.dumps(s)) == s
        assert copy.copy(s) == s
        assert copy.deepcopy(s) == s

        dt = np.dtype("bfloat16")
        dt_sw = dt.newbyteorder()
        assert pickle.loads(pickle.dumps(dt)) == dt
        assert pickle.loads(pickle.dumps(dt_sw)) == dt_sw

        arr = np.array([1.0, -2.5, np.inf, np.nan], dtype=dt)
        unpickled = pickle.loads(pickle.dumps(arr))
        assert unpickled.dtype == dt
        assert_array_equal(unpickled[:3], arr[:3])
        assert np.isnan(unpickled[3])

        arr_sw = arr.astype(dt_sw)
        for proto in (4, 5):
            unpickled_sw = pickle.loads(pickle.dumps(arr_sw, protocol=proto))
            assert unpickled_sw.dtype == dt
            assert_array_equal(
                unpickled_sw[:3].astype(np.float32), arr[:3].astype(np.float32)
            )
            assert np.isnan(unpickled_sw[3])

        path = tmp_path / "bf16.npy"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            np.save(path, arr, allow_pickle=False)
            assert not any(issubclass(x.category, UserWarning) for x in w)
        loaded = np.load(path, allow_pickle=False)
        assert loaded.dtype == arr.dtype
        assert_array_equal(loaded[:3], arr[:3])
        assert np.isnan(loaded[3])

        path_sw = tmp_path / "bf16_sw.npy"
        np.save(path_sw, arr_sw, allow_pickle=False)
        loaded_sw = np.load(path_sw, allow_pickle=False)
        assert loaded_sw.dtype == arr_sw.dtype
        assert_array_equal(loaded_sw[:3].astype(np.float32), arr[:3].astype(np.float32))

        assert arr.__array_interface__["typestr"] == dt.str
        buf = io.BytesIO()
        np.save(buf, arr[:1], allow_pickle=False)
        assert dt.str.encode("ascii") in buf.getvalue()

    def test_interop_dlpack_buffer_fft_fromstring_tolist_arrayprint(self):
        arr = np.array([[1.0, -2.5], [3.5, 0.0]], dtype=np.bfloat16)
        arr2 = np.from_dlpack(arr)
        assert arr2.dtype == np.dtype("bfloat16")
        assert_array_equal(arr2, arr)

        v = np.array([1.0, -2.5], dtype=np.bfloat16)
        assert isinstance(v[0], np.bfloat16)
        assert type(v.tolist()[0]) is float
        assert type(v[0:1].item()) is float
        assert type(v.astype(object)[0]) is float
        assert json.loads(json.dumps(v.tolist())) == [1.0, -2.5]

        with pytest.raises(ValueError, match="cannot include dtype"):
            memoryview(v)
        with pytest.raises(ValueError, match="cannot include dtype"):
            memoryview(np.bfloat16(1.5))
        assert len(v.tobytes()) == 4
        assert len(np.bfloat16(1.5).tobytes()) == 2

        f = np.fft.fft(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.bfloat16))
        assert f.dtype == np.complex64
        assert_allclose(f, np.ones(4, dtype=np.complex64))

        fs = np.fromstring("1.0 -2.5 3.5", sep=" ", dtype=np.bfloat16)
        assert_array_equal(fs, np.array([1.0, -2.5, 3.5], dtype=np.bfloat16))

        np.testing.assert_array_max_ulp(v, v, maxulp=0)

        p = np.array([1.0, 2.5, -3.0], dtype=np.bfloat16)
        s = np.array2string(p)
        assert "1." in s and "2.5" in s and "-3." in s
        assert "dtype=bfloat16" in repr(p)
