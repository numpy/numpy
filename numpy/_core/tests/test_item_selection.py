import sys

import pytest

import numpy as np
from numpy.testing import HAS_REFCOUNT, assert_, assert_array_equal, assert_raises


class TestTake:
    def test_simple(self):
        a = [[1, 2], [3, 4]]
        a_str = [[b'1', b'2'], [b'3', b'4']]
        modes = ['raise', 'wrap', 'clip']
        indices = [-1, 4]
        index_arrays = [np.empty(0, dtype=np.intp),
                        np.empty((), dtype=np.intp),
                        np.empty((1, 1), dtype=np.intp)]
        real_indices = {'raise': {-1: 1, 4: IndexError},
                        'wrap': {-1: 1, 4: 0},
                        'clip': {-1: 0, 4: 1}}
        # Currently all types but object, use the same function generation.
        # So it should not be necessary to test all. However test also a non
        # refcounted struct on top of object, which has a size that hits the
        # default (non-specialized) path.
        types = int, object, np.dtype([('', 'i2', 3)])
        for t in types:
            # ta works, even if the array may be odd if buffer interface is used
            ta = np.array(a if np.issubdtype(t, np.number) else a_str, dtype=t)
            tresult = list(ta.T.copy())
            for index_array in index_arrays:
                if index_array.size != 0:
                    tresult[0] = tresult[0].reshape((2,) + index_array.shape)
                    tresult[1] = tresult[1].reshape((2,) + index_array.shape)
                for mode in modes:
                    for index in indices:
                        real_index = real_indices[mode][index]
                        if real_index is IndexError and index_array.size != 0:
                            index_array.put(0, index)
                            assert_raises(IndexError, ta.take, index_array,
                                          mode=mode, axis=1)
                        elif index_array.size != 0:
                            index_array.put(0, index)
                            res = ta.take(index_array, mode=mode, axis=1)
                            assert_array_equal(res, tresult[real_index])
                        else:
                            res = ta.take(index_array, mode=mode, axis=1)
                            assert_(res.shape == (2,) + index_array.shape)

    def test_refcounting(self):
        objects = [object() for i in range(10)]
        if HAS_REFCOUNT:
            orig_rcs = [sys.getrefcount(o) for o in objects]
        for mode in ('raise', 'clip', 'wrap'):
            a = np.array(objects)
            b = np.array([2, 2, 4, 5, 3, 5])
            a.take(b, out=a[:6], mode=mode)
            del a
            if HAS_REFCOUNT:
                assert_(all(sys.getrefcount(o) == rc + 1
                            for o, rc in zip(objects, orig_rcs)))
            # not contiguous, example:
            a = np.array(objects * 2)[::2]
            a.take(b, out=a[:6], mode=mode)
            del a
            if HAS_REFCOUNT:
                assert_(all(sys.getrefcount(o) == rc + 1
                            for o, rc in zip(objects, orig_rcs)))

    def test_unicode_mode(self):
        d = np.arange(10)
        k = b'\xc3\xa4'.decode("UTF8")
        assert_raises(ValueError, d.take, 5, mode=k)

    def test_empty_partition(self):
        # In reference to github issue #6530
        a_original = np.array([0, 2, 4, 6, 8, 10])
        a = a_original.copy()

        # An empty partition should be a successful no-op
        a.partition(np.array([], dtype=np.int16))

        assert_array_equal(a, a_original)

    @pytest.mark.parametrize("dtype",
            [np.int8, np.int16, np.int32, np.int64,
             np.float16, np.float32, np.float64, np.longdouble])
    def test_out_dtype(self, dtype):
        # In reference to github issue #25588
        a = np.arange(3).astype(np.int32)
        indices = np.arange(2)
        out = np.zeros_like(indices, dtype=dtype)
        np.take(a, indices, out=out)
        assert_array_equal(a[indices], out)

    def test_empty_argpartition(self):
        # In reference to github issue #6530
        a = np.array([0, 2, 4, 6, 8, 10])
        a = a.argpartition(np.array([], dtype=np.int16))

        b = np.array([0, 1, 2, 3, 4, 5])
        assert_array_equal(a, b)


class TestPutMask:
    @pytest.mark.parametrize("dtype", list(np.typecodes["All"]) + ["i,O"])
    def test_simple(self, dtype):
        if dtype.lower() == "m":
            dtype += "8[ns]"

        # putmask is weird and doesn't care about value length (even shorter)
        vals = np.arange(1001).astype(dtype=dtype)

        mask = np.random.randint(2, size=1000).astype(bool)
        # Use vals.dtype in case of flexible dtype (i.e. string)
        arr = np.zeros(1000, dtype=vals.dtype)
        zeros = arr.copy()

        np.putmask(arr, mask, vals)
        assert_array_equal(arr[mask], vals[:len(mask)][mask])
        assert_array_equal(arr[~mask], zeros[~mask])

    @pytest.mark.parametrize("dtype", list(np.typecodes["All"])[1:] + ["i,O"])
    @pytest.mark.parametrize("mode", ["raise", "wrap", "clip"])
    def test_empty(self, dtype, mode):
        arr = np.zeros(1000, dtype=dtype)
        arr_copy = arr.copy()
        mask = np.random.randint(2, size=1000).astype(bool)

        # Allowing empty values like this is weird...
        np.put(arr, mask, [])
        assert_array_equal(arr, arr_copy)


class TestPut:
    @pytest.mark.parametrize("dtype", list(np.typecodes["All"])[1:] + ["i,O"])
    @pytest.mark.parametrize("mode", ["raise", "wrap", "clip"])
    def test_simple(self, dtype, mode):
        if dtype.lower() == "m":
            dtype += "8[ns]"

        # put is weird and doesn't care about value length (even shorter)
        vals = np.arange(1001).astype(dtype=dtype)

        # Use vals.dtype in case of flexible dtype (i.e. string)
        arr = np.zeros(1000, dtype=vals.dtype)
        zeros = arr.copy()

        if mode == "clip":
            # Special because 0 and -1 value are "reserved" for clip test
            indx = np.random.permutation(len(arr) - 2)[:-500] + 1

            indx[-1] = 0
            indx[-2] = len(arr) - 1
            indx_put = indx.copy()
            indx_put[-1] = -1389
            indx_put[-2] = 1321
        else:
            # Avoid duplicates (for simplicity) and fill half only
            indx = np.random.permutation(len(arr) - 3)[:-500]
            indx_put = indx
            if mode == "wrap":
                indx_put = indx_put + len(arr)

        np.put(arr, indx_put, vals, mode=mode)
        assert_array_equal(arr[indx], vals[:len(indx)])
        untouched = np.ones(len(arr), dtype=bool)
        untouched[indx] = False
        assert_array_equal(arr[untouched], zeros[:untouched.sum()])

    @pytest.mark.parametrize("dtype", list(np.typecodes["All"])[1:] + ["i,O"])
    @pytest.mark.parametrize("mode", ["raise", "wrap", "clip"])
    def test_empty(self, dtype, mode):
        arr = np.zeros(1000, dtype=dtype)
        arr_copy = arr.copy()

        # Allowing empty values like this is weird...
        np.put(arr, [1, 2, 3], [])
        assert_array_equal(arr, arr_copy)

    @pytest.mark.parametrize("array_type, indices_type", [
        (np.int32, np.int32), (np.int32, np.int64),
        (np.int64, np.int32), (np.int64, np.int64),
        (np.int32, np.uint32), (np.int32, np.uint64),
        (np.int64, np.uint32), (np.int64, np.uint64)
    ])
    def test_put_integer_dtypes(self, array_type, indices_type):
        x = np.zeros(5, dtype=array_type)
        indices = np.array([0, 2, 4], dtype=indices_type)
        np.put(x, indices, [1, 2, 3])
        assert_array_equal(x, np.array([1, 0, 2, 0, 3], dtype=array_type))


class TestGilThresholdEdgeCases:
    @pytest.mark.parametrize("n", [10, 600])
    def test_take_raise_below_and_above_threshold(self, n):
        # Exercises check_and_adjust_index both when the GIL is kept and when
        # it is released (gh-33855).
        arr = np.arange(n, dtype=np.float64)
        idx = np.arange(n, dtype=np.intp)
        idx[-1] = n  # out of bounds
        assert_raises(IndexError, np.take, arr, idx, mode="raise")

    @pytest.mark.parametrize("dtype", [np.dtype("S0"), np.dtype("U0")])
    def test_zero_itemsize_ops(self, dtype):
        # Zero-width dtypes must not divide by zero in byte-threshold checks.
        arr = np.zeros(16, dtype=dtype)
        idx = np.arange(8, dtype=np.intp)
        assert_array_equal(np.take(arr, idx), np.zeros(8, dtype=dtype))

        out = arr.copy()
        np.putmask(out, np.ones(16, dtype=bool), arr)
        assert_array_equal(out, arr)

        assert_array_equal(np.sort(arr), arr)
        assert_array_equal(np.argsort(arr, kind="stable"), np.arange(16))
        assert_array_equal(np.lexsort((arr, arr)), np.arange(16))
        assert_array_equal(np.searchsorted(arr, arr[:4]), np.zeros(4, dtype=np.intp))
        assert np.argmin(arr) == 0
        assert np.argmax(arr) == 0

    def test_large_itemsize_and_stringdtype_ops(self):
        # Wide fixed-width dtypes (above byte threshold, below element count
        # threshold) and variable-width StringDType (non-trivially copyable).
        wide = np.array([f"{i:010d}" + "a" * 500 for i in [3, 1, 2, 0]], dtype="U510")
        assert_array_equal(np.take(wide, [3, 1]), wide[[3, 1]])
        assert_array_equal(np.argsort(wide), [3, 1, 2, 0])
        assert_array_equal(np.lexsort((wide,)), [3, 1, 2, 0])
        assert np.argmin(wide) == 3
        assert np.argmax(wide) == 0
        sorted_wide = np.sort(wide)
        assert_array_equal(np.searchsorted(sorted_wide, wide[[2, 0]]), [2, 3])
        buf = wide.copy()
        np.putmask(buf, np.array([True, False, True, False]), sorted_wide)
        assert_array_equal(
            buf, np.array([sorted_wide[0], wide[1], sorted_wide[2], wide[3]])
        )

        vstr = np.array(["delta", "beta", "gamma", "alpha"], dtype="T")
        assert_array_equal(
            np.take(vstr, [3, 1]), np.array(["alpha", "beta"], dtype="T")
        )
        assert_array_equal(np.argsort(vstr), [3, 1, 0, 2])
        assert_array_equal(np.lexsort((vstr,)), [3, 1, 0, 2])
        assert np.argmin(vstr) == 3
        assert np.argmax(vstr) == 2
        sorted_vstr = np.sort(vstr)
        assert_array_equal(
            np.searchsorted(sorted_vstr, np.array([], dtype="T")),
            np.array([], dtype=np.intp),
        )
        assert_array_equal(
            np.searchsorted(sorted_vstr, np.array(["beta", "delta"], dtype="T")),
            [1, 2],
        )
        vbuf = vstr.copy()
        np.putmask(vbuf, np.array([True, False, True, False]), sorted_vstr)
        assert_array_equal(
            vbuf, np.array(["alpha", "beta", "delta", "alpha"], dtype="T")
        )
