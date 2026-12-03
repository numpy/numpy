import re
from itertools import permutations
from tempfile import NamedTemporaryFile

import pytest

import numpy as np
from numpy._core._multiarray_umath import (
    _discover_array_parameters as discover_array_params,
    _get_sfloat_dtype,
)
from numpy.testing import assert_array_equal

SF = _get_sfloat_dtype()


class TestSFloat:
    def _get_array(self, scaling, aligned=True):
        if not aligned:
            a = np.empty(3 * 8 + 1, dtype=np.uint8)[1:]
            a = a.view(np.float64)
            a[:] = [1., 2., 3.]
        else:
            a = np.array([1., 2., 3.])

        a *= 1. / scaling  # the casting code also uses the reciprocal.
        return a.view(SF(scaling))

    def test_byteswap(self):
        # sfloat previously crashed since it does not fill the legacy
        # copyswapn slot; its byteorder is '|', declaring that byte order
        # does not apply to it, so byteswapping is a no-op
        a = self._get_array(1.)
        swapped = a.byteswap()
        assert swapped is not a
        assert_array_equal(swapped.view(np.float64), a.view(np.float64))

        res = a.byteswap(inplace=True)
        assert res is a
        assert_array_equal(a.view(np.float64), [1., 2., 3.])

        # the in-place writeability check still fires first, matching the
        # behavior for dtypes that fill the slot
        a.flags.writeable = False
        with pytest.raises(ValueError, match="array to be byte-swapped"):
            a.byteswap(inplace=True)

    def test_sfloat_rescaled(self):
        sf = SF(1.)
        sf2 = sf.scaled_by(2.)
        assert sf2.get_scaling() == 2.
        sf6 = sf2.scaled_by(3.)
        assert sf6.get_scaling() == 6.

    def test_class_discovery(self):
        # This does not test much, since we always discover the scaling as 1.
        # But most of NumPy (when writing) does not understand DType classes
        dt, _ = discover_array_params([1., 2., 3.], dtype=SF)
        assert dt == SF(1.)

    @pytest.mark.parametrize("scaling", [1., -1., 2.])
    def test_scaled_float_from_floats(self, scaling):
        a = np.array([1., 2., 3.], dtype=SF(scaling))

        assert a.dtype.get_scaling() == scaling
        assert_array_equal(scaling * a.view(np.float64), [1., 2., 3.])

    def test_structured_field_byteswap_skips_field(self):
        # a field whose dtype lacks the legacy copyswap slot but that byte
        # order does not apply to is left alone, while sibling fields are
        # still swapped; previously the unguarded field copyswap calls in
        # VOID_copyswapn segfaulted here
        arr = np.zeros(2, dtype=[("a", "i4"), ("v", SF(1.))])
        arr["a"] = [1, 2]
        arr["v"] = np.array([1., 2.]).view(SF(1.))

        swapped = arr.byteswap()
        assert_array_equal(swapped["a"], np.array([1, 2], dtype="i4").byteswap())
        assert_array_equal(swapped["v"].view(np.float64), [1., 2.])

        # a subarray field is skipped the same way
        subarr = np.zeros(2, dtype=[("v", SF(1.), (2,))])
        subarr["v"] = np.array([[1., 2.], [3., 4.]]).view(SF(1.))
        assert_array_equal(subarr.byteswap()["v"].view(np.float64),
                           [[1., 2.], [3., 4.]])

    def test_structured_field_place_and_flat_copy(self):
        # copying through the missing legacy copyswap slot used to segfault
        # and then (gh-32151) raised; sfloat is trivially copyable, so the
        # copy is just its bytes and these now succeed
        marr = np.zeros(3, dtype=[("a", "i4"), ("v", SF(1.))])
        marr["a"] = [5, 6, 7]
        marr["v"] = np.array([1., 2., 3.]).view(SF(1.))
        src = marr[:1].copy()
        src["a"] = 1
        src["v"] = np.array([9.]).view(SF(1.))

        marr.flat = src
        assert marr["a"].tolist() == [1, 1, 1]
        assert marr["v"].view(np.float64).tolist() == [9., 9., 9.]

        marr["a"] = [5, 6, 7]
        marr["v"] = np.array([1., 2., 3.]).view(SF(1.))
        np.place(marr, [True, False, True], src)
        assert marr["a"].tolist() == [1, 6, 1]
        assert marr["v"].view(np.float64).tolist() == [9., 2., 9.]

    def test_structured_field_sort_raises(self):
        # VOID_compare called the field's legacy compare slot, which
        # new-style DTypes do not fill
        arr = np.zeros(3, dtype=[("v", SF(1.))])
        with pytest.raises(TypeError, match="does not support comparison"):
            np.sort(arr, order="v")

        # packed fields are misaligned; the compare == NULL check fires
        # before VOID_compare's alignment handling, so this exits through
        # the same guard as the aligned case above and never reaches the
        # misaligned buffer path (which would call the missing copyswap
        # slot); it checks that the guard keeps covering that layout
        packed_dt = np.dtype({"names": ["a", "v"],
                              "formats": ["u1", SF(1.)],
                              "offsets": [0, 1], "itemsize": 17})
        with pytest.raises(TypeError, match="does not support comparison"):
            np.sort(np.zeros(3, dtype=packed_dt), order="v")

    def test_structured_setitem_uses_cast_path(self):
        # scalar assignment between equivalent structured dtypes used to
        # segfault in the copyswap fast path; it now falls back to casting
        arr = np.zeros(2, dtype=[("v", SF(1.))])
        arr["v"] = np.array([1., 2.]).view(SF(1.))
        arr[0] = arr[1]
        assert arr["v"].view(np.float64).tolist() == [2., 2.]

    def test_structured_setitem_nested_uses_cast_path(self):
        # for a nested field the copyswap slot is VOID_copyswap, which
        # fails on the inner sfloat field only after it is called; the
        # error must not leak out of a successful-looking assignment and
        # the copy falls back to the casting path like the flat case
        arr = np.zeros(2, dtype=[("a", "i4"), ("nested", [("v", SF(1.))])])
        arr["a"] = [1, 2]
        arr["nested"]["v"] = np.array([1., 2.]).view(SF(1.))
        arr[0] = arr[1]
        assert arr["a"].tolist() == [2, 2]
        assert arr["nested"]["v"].view(np.float64).tolist() == [2., 2.]

        # same for a subarray field of an sfloat dtype
        arr = np.zeros(2, dtype=[("sub", SF(1.), (2,))])
        arr["sub"] = np.array([[1., 2.], [3., 4.]]).view(SF(1.))
        arr[0] = arr[1]
        assert arr["sub"].view(np.float64).tolist() == [[3., 4.], [3., 4.]]

    def test_repr(self):
        # Check the repr, mainly to cover the code paths:
        assert repr(SF(scaling=1.)) == "_ScaledFloatTestDType(scaling=1.0)"

    def test_dtype_str(self):
        assert SF(1.).str == "_ScaledFloatTestDType(scaling=1.0)"

    def test_dtype_name(self):
        assert SF(1.).name == "_ScaledFloatTestDType64"

    def test_sfloat_structured_dtype_printing(self):
        dt = np.dtype([("id", int), ("value", SF(0.5))])
        # repr of structured dtypes need special handling because the
        # implementation bypasses the object repr
        assert "('value', '_ScaledFloatTestDType64')" in repr(dt)

    @pytest.mark.parametrize("scaling", [1., -1., 2.])
    def test_sfloat_from_float(self, scaling):
        a = np.array([1., 2., 3.]).astype(dtype=SF(scaling))

        assert a.dtype.get_scaling() == scaling
        assert_array_equal(scaling * a.view(np.float64), [1., 2., 3.])

    @pytest.mark.parametrize("aligned", [True, False])
    @pytest.mark.parametrize("scaling", [1., -1., 2.])
    def test_sfloat_getitem(self, aligned, scaling):
        a = self._get_array(1., aligned)
        assert a.tolist() == [1., 2., 3.]

    @pytest.mark.parametrize("aligned", [True, False])
    def test_sfloat_casts(self, aligned):
        a = self._get_array(1., aligned)

        assert np.can_cast(a, SF(-1.), casting="equiv")
        assert not np.can_cast(a, SF(-1.), casting="no")
        na = a.astype(SF(-1.))
        assert_array_equal(-1 * na.view(np.float64), a.view(np.float64))

        assert np.can_cast(a, SF(2.), casting="same_kind")
        assert not np.can_cast(a, SF(2.), casting="safe")
        a2 = a.astype(SF(2.))
        assert_array_equal(2 * a2.view(np.float64), a.view(np.float64))

    @pytest.mark.parametrize("aligned", [True, False])
    def test_sfloat_cast_internal_errors(self, aligned):
        a = self._get_array(2e300, aligned)

        with pytest.raises(TypeError,
                match="error raised inside the core-loop: non-finite factor!"):
            a.astype(SF(2e-300))

    def test_sfloat_promotion(self):
        assert np.result_type(SF(2.)) == SF(2.)
        assert np.result_type(SF(2.), SF(3.)) == SF(3.)
        assert np.result_type(SF(3.), SF(2.)) == SF(3.)
        # Float64 -> SF(1.) and then promotes normally, so both of this work:
        assert np.result_type(SF(3.), np.float64) == SF(3.)
        assert np.result_type(np.float64, SF(0.5)) == SF(1.)

        # Test an undefined promotion:
        with pytest.raises(TypeError):
            np.result_type(SF(1.), np.int64)

    def test_sfloat_promotion_order(self):
        # SF deliberately mimics int4 for these pairs: uint8 needs int16,
        # while float16 can absorb SF and uint8 separately.  Selecting
        # float16 before committing the int16 intermediate avoids float32.
        sf = SF(1.)
        for other, expected in [(np.uint8, np.int16), (np.float16, np.float16)]:
            assert np.result_type(sf, other) == expected
            assert np.result_type(other, sf) == expected

        operands = [sf, np.dtype(np.uint8), np.dtype(np.float16)]
        for order in permutations(operands):
            assert np.result_type(*order) == np.float16

    def test_basic_multiply(self):
        a = self._get_array(2.)
        b = self._get_array(4.)

        res = a * b
        # multiplies dtype scaling and content separately:
        assert res.dtype.get_scaling() == 8.
        expected_view = a.view(np.float64) * b.view(np.float64)
        assert_array_equal(res.view(np.float64), expected_view)

    def test_possible_and_impossible_reduce(self):
        # For reductions to work, the first and last operand must have the
        # same dtype.  For this parametric DType that is not necessarily true.
        a = self._get_array(2.)
        # Addition reduction works, with or without passing initial.
        res = np.add.reduce(a, initial=0.)
        assert res == a.astype(np.float64).sum()
        assert np.add.reduce(a[:0]) == 0.

        # But each multiplication changes the factor, so a reduction is not
        # possible (the relaxed version of the old refusal to handle any
        # flexible dtype).
        with pytest.raises(TypeError,
                match="the resolved dtypes are not compatible"):
            np.multiply.reduce(a)

    def test_cumulative_include_initial(self):
        # The initial value comes from the add loop, since the default `0`
        # cannot be cast to a scaled-float.
        a = self._get_array(2.)
        expected = [0., 1., 3., 6.]
        res = np.cumulative_sum(a, include_initial=True)
        assert res.dtype == a.dtype
        assert_array_equal(res.astype(np.float64), expected)

        out = np.empty(4, dtype=a.dtype)
        np.cumulative_sum(a, out=out, include_initial=True)
        assert_array_equal(out.astype(np.float64), expected)

    def test_basic_ufunc_at(self):
        float_a = np.array([1., 2., 3.])
        b = self._get_array(2.)

        float_b = b.view(np.float64).copy()
        np.multiply.at(float_b, [1, 1, 1], float_a)
        np.multiply.at(b, [1, 1, 1], float_a)

        assert_array_equal(b.view(np.float64), float_b)

    def test_basic_multiply_promotion(self):
        float_a = np.array([1., 2., 3.])
        b = self._get_array(2.)

        res1 = float_a * b
        res2 = b * float_a

        # one factor is one, so we get the factor of b:
        assert res1.dtype == res2.dtype == b.dtype
        expected_view = float_a * b.view(np.float64)
        assert_array_equal(res1.view(np.float64), expected_view)
        assert_array_equal(res2.view(np.float64), expected_view)

        # Check that promotion works when `out` is used:
        np.multiply(b, float_a, out=res2)
        with pytest.raises(TypeError):
            # The promoter accepts this (maybe it should not), but the SFloat
            # result cannot be cast to integer:
            np.multiply(b, float_a, out=np.arange(3))

    def test_basic_addition(self):
        a = self._get_array(2.)
        b = self._get_array(4.)

        res = a + b
        # addition uses the type promotion rules for the result:
        assert res.dtype == np.result_type(a.dtype, b.dtype)
        expected_view = (a.astype(res.dtype).view(np.float64) +
                         b.astype(res.dtype).view(np.float64))
        assert_array_equal(res.view(np.float64), expected_view)

    def test_addition_cast_safety(self):
        """The addition method is special for the scaled float, because it
        includes the "cast" between different factors, thus cast-safety
        is influenced by the implementation.
        """
        a = self._get_array(2.)
        b = self._get_array(-2.)
        c = self._get_array(3.)

        # sign change is "equiv":
        np.add(a, b, casting="equiv")
        with pytest.raises(TypeError):
            np.add(a, b, casting="no")

        # Different factor is "same_kind" (default) so check that "safe" fails
        with pytest.raises(TypeError):
            np.add(a, c, casting="safe")

        # Check that casting the output fails also (done by the ufunc here)
        with pytest.raises(TypeError):
            np.add(a, a, out=c, casting="safe")

    def test_sfloat_histogram_passes_dtype_class(self):
        # Regression test for gh-31447.
        #
        # ``_unsigned_subtract`` used to forward a DType instance (from
        # ``np.result_type``) to ``np.subtract``; the ufunc dispatcher
        # rejects instances of non-legacy user DTypes.
        #
        # Expected behaviour:
        #   pre-fix:  TypeError "Cannot pass a new user DType instance ..."
        #   post-fix: TypeError "ufunc 'subtract' did not contain a loop"
        #             (SF has no subtract loop; once the dispatcher
        #             accepts the DType class, the missing-loop error
        #             surfaces.)
        from numpy.lib._histograms_impl import _unsigned_subtract
        a = np.array([3.]).view(SF(1.))
        b = np.array([1.]).view(SF(1.))
        with pytest.raises(TypeError,
                match="ufunc 'subtract' did not contain a loop"):
            _unsigned_subtract(a, b)

    @pytest.mark.parametrize("ufunc",
            [np.logical_and, np.logical_or, np.logical_xor])
    def test_logical_ufuncs_casts_to_bool(self, ufunc):
        a = self._get_array(2.)
        a[0] = 0.  # make sure first element is considered False.

        float_equiv = a.astype(float)
        expected = ufunc(float_equiv, float_equiv)
        res = ufunc(a, a)
        assert_array_equal(res, expected)

        # also check that the same works for reductions:
        expected = ufunc.reduce(float_equiv)
        res = ufunc.reduce(a)
        assert_array_equal(res, expected)

        # The output casting does not match the bool, bool -> bool loop:
        with pytest.raises(TypeError):
            ufunc(a, a, out=np.empty(a.shape, dtype=int), casting="equiv")

    def test_wrapped_and_wrapped_reductions(self):
        a = self._get_array(2.)
        float_equiv = a.astype(float)

        expected = np.hypot(float_equiv, float_equiv)
        res = np.hypot(a, a)
        assert res.dtype == a.dtype
        res_float = res.view(np.float64) * 2
        assert_array_equal(res_float, expected)

        # Also check reduction (keepdims, due to incorrect getitem)
        res = np.hypot.reduce(a, keepdims=True)
        assert res.dtype == a.dtype
        expected = np.hypot.reduce(float_equiv, keepdims=True)
        assert res.view(np.float64) * 2 == expected

    def test_sort(self):
        a = self._get_array(1.)
        a = a[::-1]  # reverse it

        a.sort()
        assert_array_equal(a.view(np.float64), [1., 2., 3.])

        a = self._get_array(1.)
        a = a[::-1]  # reverse it

        sorted_a = np.sort(a)
        assert_array_equal(sorted_a.view(np.float64), [1., 2., 3.])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [3., 2., 1.])

        a = self._get_array(0.5)  # different factor
        a = a[::2][::-1]  # non-contiguous
        sorted_a = np.sort(a)
        assert_array_equal(sorted_a.view(np.float64), [2., 6.])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [6., 2.])

        a = self._get_array(0.5, aligned=False)
        a = a[::-1]  # reverse it
        sorted_a = np.sort(a)
        assert_array_equal(sorted_a.view(np.float64), [2., 4., 6.])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [6., 4., 2.])

        sorted_a = np.sort(a, stable=True)
        assert_array_equal(sorted_a.view(np.float64), [2., 4., 6.])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [6., 4., 2.])

        sorted_a = np.sort(a, stable=False)
        assert_array_equal(sorted_a.view(np.float64), [2., 4., 6.])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [6., 4., 2.])

    @pytest.mark.parametrize("stable", [True, False])
    def test_sort_descending(self, stable):
        a = self._get_array(1.)

        sorted_a = np.sort(a, stable=stable, descending=True)
        assert_array_equal(sorted_a.view(np.float64), [3., 2., 1.])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [1., 2., 3.])

        # NaNs sort to the end of the array for either sort direction
        a = np.array([np.nan, 1., 3., np.nan, 2.]).view(SF(1.))
        sorted_a = np.sort(a, stable=stable, descending=True)
        assert_array_equal(sorted_a.view(np.float64),
                           [3., 2., 1., np.nan, np.nan])

        indices = np.argsort(a, stable=stable, descending=True)
        assert_array_equal(a[indices].view(np.float64),
                           [3., 2., 1., np.nan, np.nan])

    def test_argsort(self):
        a = self._get_array(1.)
        a = a[::-1]  # reverse it

        indices = np.argsort(a)
        assert_array_equal(indices, [2, 1, 0])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [3., 2., 1.])

        a = self._get_array(0.5)
        a = a[::2][::-1]  # reverse it
        indices = np.argsort(a)
        assert_array_equal(indices, [1, 0])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [6., 2.])

        a = self._get_array(0.5, aligned=False)
        a = a[::-1]  # reverse it
        indices = np.argsort(a)
        assert_array_equal(indices, [2, 1, 0])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [6., 4., 2.])

        sorted_indices = np.argsort(a, stable=True)
        assert_array_equal(sorted_indices, [2, 1, 0])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [6., 4., 2.])

        sorted_indices = np.argsort(a, stable=False)
        assert_array_equal(sorted_indices, [2, 1, 0])
        # original is unchanged
        assert_array_equal(a.view(np.float64), [6., 4., 2.])

    def test_partition(self):
        a = self._get_array(1.)
        a = a[::-1]  # reverse it

        k = 1
        a.partition(k)
        before_k = a[:k].view(np.float64)
        after_k = a[k:].view(np.float64)
        assert_array_equal(np.sort(before_k), [1.])
        assert_array_equal(np.sort(after_k), [2., 3.])

        a.partition(k, descending=True)
        before_k = a[:k].view(np.float64)
        after_k = a[k:].view(np.float64)
        assert_array_equal(np.sort(before_k), [3.])
        assert_array_equal(np.sort(after_k), [1., 2.])

        a = self._get_array(0.5)  # different factor
        a = a[::2][::-1]  # reverse it
        a.partition(k)
        before_k = a[:k].view(np.float64)
        after_k = a[k:].view(np.float64)
        assert_array_equal(np.sort(before_k), [2.])
        assert_array_equal(np.sort(after_k), [6.])

        a = self._get_array(0.5, aligned=False)
        a = a[::-1]  # reverse it
        a.partition(k)
        before_k = a[:k].view(np.float64)
        after_k = a[k:].view(np.float64)
        assert_array_equal(np.sort(before_k), [2.])
        assert_array_equal(np.sort(after_k), [4., 6.])

    def test_argpartition(self):
        a = self._get_array(1.)
        a = a[::-1]  # reverse it

        k = 1
        indices = a.argpartition(k)
        before_k = a[indices[:k]].view(np.float64)
        after_k = a[indices[k:]].view(np.float64)
        assert_array_equal(np.sort(before_k), [1.])
        assert_array_equal(np.sort(after_k), [2., 3.])

        indices = a.argpartition(k, descending=True)
        before_k = a[indices[:k]].view(np.float64)
        after_k = a[indices[k:]].view(np.float64)
        assert_array_equal(np.sort(before_k), [3.])
        assert_array_equal(np.sort(after_k), [1., 2.])

        a = self._get_array(0.5)  # different factor
        a = a[::2][::-1]  # reverse it
        indices = a.argpartition(k)
        before_k = a[indices[:k]].view(np.float64)
        after_k = a[indices[k:]].view(np.float64)
        assert_array_equal(np.sort(before_k), [2.])
        assert_array_equal(np.sort(after_k), [6.])

        a = self._get_array(0.5, aligned=False)
        a = a[::-1]  # reverse it
        indices = a.argpartition(k)
        before_k = a[indices[:k]].view(np.float64)
        after_k = a[indices[k:]].view(np.float64)
        assert_array_equal(np.sort(before_k), [2.])
        assert_array_equal(np.sort(after_k), [4., 6.])

    def test_astype_class(self):
        # Very simple test that we accept `.astype()` also on the class.
        # ScaledFloat always returns the default descriptor, but it does
        # check the relevant code paths.
        arr = np.array([1., 2., 3.], dtype=object)

        res = arr.astype(SF)  # passing the class class
        expected = arr.astype(SF(1.))  # above will have discovered 1. scaling
        assert_array_equal(res.view(np.float64), expected.view(np.float64))

    def test_creation_class(self):
        # passing in a dtype class should return
        # the default descriptor
        arr1 = np.array([1., 2., 3.], dtype=SF)
        assert arr1.dtype == SF(1.)
        arr2 = np.array([1., 2., 3.], dtype=SF(1.))
        assert_array_equal(arr1.view(np.float64), arr2.view(np.float64))
        assert arr1.dtype == arr2.dtype

        assert np.empty(3, dtype=SF).dtype == SF(1.)
        assert np.empty_like(arr1, dtype=SF).dtype == SF(1.)
        assert np.zeros(3, dtype=SF).dtype == SF(1.)
        assert np.zeros_like(arr1, dtype=SF).dtype == SF(1.)

    @pytest.mark.thread_unsafe(
        reason="_ScaledFloatTestDType setup is thread-unsafe (gh-29850)"
    )
    def test_np_save_load(self):
        # this monkeypatch is needed because pickle
        # uses the repr of a type to reconstruct it
        np._ScaledFloatTestDType = SF

        arr = np.array([1.0, 2.0, 3.0], dtype=SF(1.0))

        # adapted from RoundtripTest.roundtrip in np.save tests
        with NamedTemporaryFile("wb", delete=False, suffix=".npz") as f:
            with pytest.warns(UserWarning) as record:
                np.savez(f.name, arr)

        assert len(record) == 1

        with np.load(f.name, allow_pickle=True) as data:
            larr = data["arr_0"]
        assert_array_equal(arr.view(np.float64), larr.view(np.float64))
        assert larr.dtype == arr.dtype == SF(1.0)

        del np._ScaledFloatTestDType

    def test_flatiter(self):
        arr = np.array([1.0, 2.0, 3.0], dtype=SF(1.0))

        for i, val in enumerate(arr.flat):
            assert arr[i] == val

    @pytest.mark.parametrize(
        "index", [
            [1, 2], ..., slice(None, 2, None),
            np.array([True, True, False]), np.array([0, 1])
        ], ids=["int_list", "ellipsis", "slice", "bool_array", "int_array"])
    def test_flatiter_index(self, index):
        arr = np.array([1.0, 2.0, 3.0], dtype=SF(1.0))
        np.testing.assert_array_equal(
            arr[index].view(np.float64), arr.flat[index].view(np.float64))

        arr2 = arr.copy()
        arr[index] = 5.0
        arr2.flat[index] = 5.0
        np.testing.assert_array_equal(
            arr.view(np.float64), arr2.view(np.float64))

    def test_conjugate(self):
        # Also user dtype can just return self if conjugate should be no-op.
        arr = np.array([1.0, 2.0, 3.0], dtype=SF(1.0))
        assert arr.conjugate() is arr


@pytest.mark.thread_unsafe(
    reason="_ScaledFloatTestDType setup is thread-unsafe (gh-29850)"
)
def test_type_pickle():
    # can't actually unpickle, but we can pickle (if in namespace)
    import pickle

    np._ScaledFloatTestDType = SF

    s = pickle.dumps(SF)
    res = pickle.loads(s)
    assert res is SF

    del np._ScaledFloatTestDType


def test_is_numeric():
    assert SF._is_numeric


def test_structured_field_allowed():
    # dtypes without per-instance state (no finalize slot) are allowed as
    # structured dtype fields and as subarray dtype bases
    dt = np.dtype([("a", SF(2.))])
    arr = np.zeros(2, dt)
    arr["a"] = [1., 2.]
    assert_array_equal(arr["a"].astype(np.float64), [1., 2.])
    assert np.dtype((SF(2.), 3)).subdtype[0] == SF(2.)


def test_no_loop_error_suggests_astype():
    arr = np.array([1., 2.]).astype(SF(1.))
    other = np.array([3., 4.])

    # The scaled float has an addition loop but no promotion with float64.
    hint = (
        f"A loop exists if x2 is converted to {arr.dtype!r}, for example:\n\n"
        "    np.add(x1, x2.astype(x1.dtype))")
    with pytest.raises(TypeError, match=re.escape(hint) + "$"):
        np.add(arr, other)
    x1, x2 = arr, other
    res = np.add(x1, x2.astype(x1.dtype))
    assert_array_equal(res.view(np.float64), [4., 6.])

    # The float64 array is the one to convert, unless the call may write
    # to it.
    with pytest.raises(TypeError, match=re.escape(
            "np.add(x1.astype(x2.dtype), x2)")):
        np.add(other, arr)
    for out in [other, other[::-1]]:
        with pytest.raises(TypeError, match=re.escape(
                "np.add(x1, x2.astype(x1.dtype))")):
            np.add(other, arr, out=out)


@pytest.mark.parametrize("call", [
    pytest.param(lambda arr, other, nested: np.add(arr, 2.5), id="scalar"),
    pytest.param(lambda arr, other, nested: np.add(
        arr, np.array([True, False])), id="lossy-cast"),
    pytest.param(lambda arr, other, nested: np.add.outer(
        arr, other), id="outer"),
    pytest.param(lambda arr, other, nested: np.add(
        arr, other, dtype=np.float64), id="dtype"),
    pytest.param(lambda arr, other, nested: np.add(
        nested[:1], nested[1:]), id="nested-call"),
    pytest.param(lambda arr, other, nested: nested.sum(), id="nested-reduce"),
    pytest.param(lambda arr, other, nested: np.add.accumulate(
        nested), id="nested-accumulate"),
    pytest.param(lambda arr, other, nested: np.add.at(
        nested[:1], [0], nested[1:]), id="nested-at"),
])
def test_no_loop_error_without_astype_hint(call):
    # No suggestion to convert a Python scalar, for a lossy cast, for a ufunc
    # method such as `outer`, when `dtype=` fixes the loop, or for an error
    # that a call made for the elements of an array raised.
    arr = np.array([1., 2.]).astype(SF(1.))
    other = np.array([3., 4.])
    nested = np.empty(2, dtype=object)
    nested[:] = [arr, other]

    # the plain call gets a suggestion
    with pytest.raises(TypeError, match="A loop exists"):
        np.add(arr, other)
    with pytest.raises(TypeError, match="did not contain a loop") as exc:
        call(arr, other, nested)
    assert "A loop exists" not in str(exc.value)
