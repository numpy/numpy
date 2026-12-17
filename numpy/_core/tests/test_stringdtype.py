import bisect
import copy
import itertools
import operator
import os
import pickle
import string
import sys
import tempfile

import pytest

import numpy as np
from numpy._core.tests._natype import pd_NA
from numpy.dtypes import StringDType
from numpy.exceptions import ComplexWarning
from numpy.testing import IS_PYPY, assert_array_equal
from numpy.testing._private.utils import (
    assert_memory_growth_below,
    run_with_memory_limit,
)


def random_unicode_string_list():
    """Returns an array of 10 100-character strings containing random text"""
    chars = list(string.ascii_letters + string.digits)
    chars = np.array(chars, dtype="U1")
    ret = np.random.choice(chars, size=100 * 10, replace=True)
    return ret.view("U100")


def get_dtype(na_object, coerce=True):
    """Helper to work around pd_NA boolean behavior"""
    # explicit is check for pd_NA because != with pd_NA returns pd_NA
    if na_object is pd_NA or na_object != "unset":
        return np.dtypes.StringDType(na_object=na_object, coerce=coerce)
    else:
        return np.dtypes.StringDType(coerce=coerce)


@pytest.fixture(params=[True, False])
def coerce(request):
    """Coerce input to strings or raise an error for non-string input"""
    return request.param


@pytest.fixture(
    params=["unset", None, pd_NA, np.nan, float("nan"), "__nan__"],
    ids=["unset", "None", "pandas.NA", "np.nan", "float('nan')", "string nan"],
)
def na_object(request):
    """Possible values for the missing data sentinel"""
    return request.param


@pytest.fixture(
    params=[np.nan, float("nan"), pd_NA],
    ids=["np.nan", "float('nan')", "pandas.NA"],
)
def nan_like_na_object(request):
    """The subset of ``na_object`` sentinels that are NaN-like (has_nan_na)"""
    return request.param


@pytest.fixture()
def dtype(na_object, coerce):
    """Cartesian project of missing data sentinel and string coercion options"""
    return get_dtype(na_object, coerce)

@pytest.fixture
def string_list():
    """Mix of short and long strings, some with unicode, some without"""
    return ["abc", "def", "ghi" * 10, "A¢☃€ 😊" * 100, "Abc" * 1000, "DEF"]


@pytest.fixture(params=[True, False])
def coerce2(request):
    """Second copy of the coerce fixture for tests that need two instances"""
    return request.param


@pytest.fixture(
    params=["unset", None, pd_NA, np.nan, float("nan"), "__nan__"],
    ids=["unset", "None", "pandas.NA", "np.nan", "float('nan')", "string nan"],
)
def na_object2(request):
    """Second copy of the na_object fixture for tests that need two instances"""
    return request.param


@pytest.fixture()
def dtype2(na_object2, coerce2):
    """Second copy of the dtype fixture for tests that need two instances"""
    # explicit is check for pd_NA because != with pd_NA returns pd_NA
    if na_object2 is pd_NA or na_object2 != "unset":
        return StringDType(na_object=na_object2, coerce=coerce2)
    else:
        return StringDType(coerce=coerce2)


@pytest.fixture(params=[True, False])
def stable(request):
    """Use a stable sort or the default sort kind"""
    return request.param


def test_dtype_creation():
    hashes = set()
    dt = StringDType()
    assert not hasattr(dt, "na_object") and dt.coerce is True
    hashes.add(hash(dt))

    dt = StringDType(na_object=None)
    assert dt.na_object is None and dt.coerce is True
    hashes.add(hash(dt))

    dt = StringDType(coerce=False)
    assert not hasattr(dt, "na_object") and dt.coerce is False
    hashes.add(hash(dt))

    dt = StringDType(na_object=None, coerce=False)
    assert dt.na_object is None and dt.coerce is False
    hashes.add(hash(dt))

    assert len(hashes) == 4

    dt = np.dtype("T")
    assert dt == StringDType()
    assert dt.kind == "T"
    assert dt.char == "T"

    hashes.add(hash(dt))
    assert len(hashes) == 4

    assert np.dtype(dt, copy=True) is dt
    with pytest.raises(TypeError, match="cannot attach metadata"):
        np.dtype(dt, metadata={"foo": "bar"})


@pytest.mark.parametrize("kwargs, expected", [
    ({}, (False, False, False)),
    ({"na_object": None}, (True, False, False)),
    ({"na_object": object()}, (True, False, False)),
    ({"na_object": np.nan}, (True, True, False)),
    ({"na_object": pd_NA}, (True, True, False)),
    ({"na_object": ""}, (True, False, True)),
    ({"na_object": "NA"}, (True, False, True)),
])
def test_private_na_flags(kwargs, expected):
    dtype = StringDType(**kwargs)
    for name, value in zip(
            ("_has_na", "_has_nan_na", "_has_string_na"), expected):
        assert getattr(dtype, name) is value
        with pytest.raises(AttributeError):
            setattr(dtype, name, not value)
        with pytest.raises(AttributeError):
            delattr(dtype, name)


@pytest.mark.parametrize("dtype_spec", [
    [("a", StringDType())],
    [("a", StringDType(), 10)],
    [("a", (StringDType(), 10))],
    {"names": ["a"], "formats": [StringDType()]},
    {"names": ["a"], "formats": [(StringDType(), 2)]},
    {"a": (StringDType(), 0)},
    "T,i4",
])
def test_structured_dtype_creation_rejected(dtype_spec):
    with pytest.raises(TypeError, match="not currently supported"):
        np.dtype(dtype_spec)


def test_subarray_dtype_rejected():
    with pytest.raises(TypeError,
                       match="not currently supported within subarray"):
        np.dtype((StringDType(), 2))
    # (dtype, ()) is equivalent to the dtype itself and remains allowed
    assert np.dtype((StringDType(), ())) == StringDType()


def test_dtype_equality(dtype):
    assert dtype == dtype
    for ch in "SU":
        assert dtype != np.dtype(ch)
        assert dtype != np.dtype(f"{ch}8")


def test_dtype_hash(dtype, dtype2):
    assert len({dtype, dtype2}) == (1 if dtype == dtype2 else 2)


def test_dtype_hash_float64_nan(coerce):
    dtype = StringDType(na_object=np.float64("nan"), coerce=coerce)
    other = StringDType(na_object=float("nan"), coerce=coerce)
    assert dtype == other
    assert hash(dtype) == hash(other)


def test_dtype_repr(dtype):
    if not dtype._has_na and dtype.coerce:
        assert repr(dtype) == "StringDType()"
    elif dtype.coerce:
        assert repr(dtype) == f"StringDType(na_object={dtype.na_object!r})"
    elif not dtype._has_na:
        assert repr(dtype) == "StringDType(coerce=False)"
    else:
        assert (
            repr(dtype)
            == f"StringDType(na_object={dtype.na_object!r}, coerce=False)"
        )


def test_create_with_na(dtype):
    if not dtype._has_na:
        pytest.skip("does not have an na object")
    na_val = dtype.na_object
    string_list = ["hello", na_val, "world"]
    arr = np.array(string_list, dtype=dtype)
    assert str(arr) == "[" + " ".join([repr(s) for s in string_list]) + "]"
    assert arr[1] is dtype.na_object


def test_create_with_failing_na_comparison():
    # An error raised while re-creating an array-owned descriptor used to
    # crash with a NULL dereference in stringdtype_finalize_descr instead
    # of propagating.
    class Flaky:
        def __init__(self):
            self.calls = 0

        def __eq__(self, other):
            return self is other

        def __ne__(self, other):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("boom")
            return False

        def __hash__(self):
            return 0

    dt = StringDType(na_object=Flaky())
    # the first array takes ownership of the descriptor
    np.array(["x"], dtype=dt)
    # the second array creation re-creates the descriptor, re-running the
    # na object classification, which fails
    with pytest.raises(RuntimeError, match="boom"):
        np.array(["y"], dtype=dt)


def test_create_with_failing_na_str():
    class BadStr(str):
        def __str__(self):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        StringDType(na_object=BadStr("na"))


@pytest.mark.parametrize("i", list(range(5)))
def test_set_replace_na(i):
    # Test strings of various lengths can be set to NaN and then replaced.
    s_empty = ""
    s_short = "0123456789"
    s_medium = "abcdefghijklmnopqrstuvwxyz"
    s_long = "-=+" * 100
    strings = [s_medium, s_empty, s_short, s_medium, s_long]
    a = np.array(strings, StringDType(na_object=np.nan))
    for s in [a[i], s_medium + s_short, s_short, s_empty, s_long]:
        a[i] = np.nan
        assert np.isnan(a[i])
        a[i] = s
        assert a[i] == s
        assert_array_equal(a, strings[:i] + [s] + strings[i + 1:])


def test_null_roundtripping():
    data = ["hello\0world", "ABC\0DEF\0\0"]
    arr = np.array(data, dtype="T")
    assert data[0] == arr[0]
    assert data[1] == arr[1]


@pytest.mark.parametrize("coerce", [True, False])
def test_np_str_trailing_nul_preserved(coerce):
    dtype = StringDType(coerce=coerce)
    value = np.str_("q\x00")
    arr = np.empty(1, dtype=dtype)
    arr[0] = value
    assert arr[0] == "q\x00"
    arr[0:1] = [value]
    assert arr[0] == "q\x00"
    assert np.array([value], dtype=dtype)[0] == "q\x00"


def test_pystr_scalar_ufunc_operand_preserves_nulls():
    arr = np.array(["abc\0", "abc"], dtype="T")

    assert_array_equal(arr == "abc\0", [True, False])
    assert_array_equal(arr != "abc\0", [False, True])
    # expected values are wrapped in StringDType arrays because converting
    # the plain lists would itself go through fixed-width unicode
    assert_array_equal(
        arr + "x\0", np.array(["abc\0x\0", "abcx\0"], dtype="T"))
    assert_array_equal(
        "x\0" + arr, np.array(["x\0abc\0", "x\0abc"], dtype="T"))
    assert_array_equal(np.strings.str_len(arr + "x\0"), [6, 5])

    arr2 = arr.copy()
    arr2 += "\0"
    assert_array_equal(arr2, np.array(["abc\0\0", "abc\0"], dtype="T"))

    assert_array_equal(np.strings.endswith(arr, "c\0"), [True, False])
    assert_array_equal(np.strings.count(arr, "\0"), [1, 0])
    assert_array_equal(np.strings.find(arr, "c\0"), [2, -1])
    assert_array_equal(np.strings.replace(arr, "\0", "!"), ["abc!", "abc"])


def test_pystr_scalar_ufunc_outer_preserves_nulls():
    arr = np.array(["x"], dtype="T")
    assert np.add.outer(arr, "y\0").item() == "xy\0"
    assert np.add.outer("y\0", arr).item() == "y\0x"


def test_pystr_scalar_ufunc_at_preserves_nulls():
    arr = np.array(["x"], dtype="T")
    np.add.at(arr, 0, "y\0")
    assert arr[0] == "xy\0"


def test_pystr_scalar_ufunc_operand_any_instance(dtype):
    arr = np.array(["abc\0"], dtype=dtype)
    assert_array_equal(arr == "abc\0", [True])
    assert (arr + "x\0")[0] == "abc\0x\0"


@pytest.mark.parametrize("name, value, args", [
    ("join", "abc\0", ("\0", None)),
    ("join", "abc\0", (None, "ab\0")),
    ("split", "abc\0", (None, "c\0")),
    ("rsplit", "abc\0", (None, "c\0")),
    ("translate", "abc\0", (None, "x" * ord("a") + "\0")),
    ("translate", "x" * ord("a") + "b", ("a\0", None)),
    ("center", "abc\0", (None, 8, "\0")),
    ("ljust", "abc\0", (None, 8, "\0")),
    ("rjust", "abc\0", (None, 8, "\0")),
    ("mod", "%s", (None, "v\0")),
    ("mod", "%04d\0", (None, 12)),
])
def test_string_methods_preserve_nuls_with_python_str(name, value, args):
    # Use the corresponding Python method as the reference for the exact string.
    array = np.array([value], dtype="T")
    func = getattr(np.char if name in ONLY_IN_NP_CHAR else np.strings, name)
    pyfunc = operator.mod if name == "mod" else getattr(str, name)
    expected = call_func(pyfunc, args, value, sanitize=False)
    result = call_func(func, args, array, sanitize=False)
    # Split results are lists stored in individual object-array elements.
    assert result[0] == expected


@pytest.mark.skipif(IS_PYPY, reason="str.encode accepts NULs in codec names")
@pytest.mark.parametrize("args", [("utf-8\0",), ("ascii", "ignore\0")])
def test_encode_rejects_nul_in_codec_names(args):
    arr = np.array(["abc"], dtype="T")
    with pytest.raises(ValueError, match="embedded null"):
        np.strings.encode(arr, *args)


def test_pystr_scalar_full_copyto_where_preserve_nulls(dtype):
    scalar = "x\0"

    assert np.full(2, scalar, dtype=dtype)[0] == scalar

    dst = np.empty(2, dtype=dtype)
    np.copyto(dst, scalar)
    assert dst.tolist() == [scalar, scalar]

    cond = np.array([True, False])
    arr = np.array(["y", "y"], dtype=dtype)
    assert_array_equal(np.where(cond, scalar, arr),
                       np.array([scalar, "y"], dtype=dtype), strict=True)
    assert_array_equal(np.where(cond, arr, scalar),
                       np.array(["y", scalar], dtype=dtype), strict=True)


def test_pystr_scalar_full_copyto_where_object_preserve_nulls():
    scalar = "x\0"

    assert np.full(1, scalar, dtype=object)[0] == scalar

    dst = np.empty(1, dtype=object)
    np.copyto(dst, scalar)
    assert dst[0] == scalar

    assert np.where([True], scalar, np.array(["y"], dtype=object))[0] == scalar


def test_pystr_scalar_concatenate_preserves_nulls(dtype):
    scalar = "x\0"
    arr = np.array(["y"], dtype=dtype)

    res = np.concatenate((arr, scalar), axis=None)
    assert_array_equal(res, np.array(["y", scalar], dtype=dtype), strict=True)

    res = np.concatenate((scalar, arr), axis=None)
    assert res[0] == scalar

    out = np.empty(2, dtype=dtype)
    np.concatenate((arr, scalar), axis=None, out=out)
    assert out[1] == scalar

    res = np.concatenate((["y"], scalar), axis=None, dtype=dtype)
    assert res[1] == scalar

    res = np.concatenate((scalar,), axis=None, dtype=dtype)
    assert res[0] == scalar


@pytest.mark.parametrize("value", ["x\0", "\0", "long string" * 10 + "\0\0"])
@pytest.mark.parametrize("reverse", [False, True])
def test_pystr_scalar_append_preserves_nulls(dtype, value, reverse):
    arr = np.array([["a", value]], dtype=dtype)
    args = (value, arr) if reverse else (arr, value)
    expected = [value, "a", value] if reverse else ["a", value, value]
    assert_array_equal(np.append(*args), np.array(expected, dtype=dtype),
                       strict=True)


def test_pystr_scalar_choose_preserves_nulls(dtype):
    scalar = "x\0"
    arr = np.array(["y"], dtype=dtype)

    res = np.choose(np.array([1]), (arr, scalar))
    assert_array_equal(res, np.array([scalar], dtype=dtype), strict=True)

    res = np.choose(np.array([0]), (arr, scalar))
    assert res[0] == "y"


def test_pystr_scalar_concatenate_choose_object_preserve_nulls():
    scalar = "x\0"
    arr = np.array(["y"], dtype=object)
    assert np.concatenate((arr, scalar), axis=None)[1] == scalar
    assert np.choose(np.array([1]), (arr, scalar))[0] == scalar


def test_partition_str_sep():
    arr = np.array(["a-b\0c", "nosep"], dtype="T")

    parts = np.strings.partition(arr, "-")
    expected = [["a", "nosep"], ["-", ""], ["b\0c", ""]]
    for res, exp in zip(parts, expected):
        assert_array_equal(res, np.array(exp, dtype="T"))

    rparts = np.strings.rpartition(np.array(["a-b-c", "nosep"], dtype="T"),
                                   np.str_("-"))
    expected = [["a-b", ""], ["-", ""], ["c", "nosep"]]
    for res, exp in zip(rparts, expected):
        assert_array_equal(res, np.array(exp, dtype="T"))

    parts = np.strings.partition(np.array(["ab\0cd"], dtype="T"), "\0")
    for res, exp in zip(parts, [["ab"], ["\0"], ["cd"]]):
        assert_array_equal(res, np.array(exp, dtype="T"))

    with pytest.raises(ValueError, match="empty separator"):
        np.strings.partition(arr, "")


@pytest.mark.parametrize(
    "op, pyop",
    [
        (np.equal, operator.eq),
        (np.not_equal, operator.ne),
        (np.greater, operator.gt),
        (np.greater_equal, operator.ge),
        (np.less, operator.lt),
        (np.less_equal, operator.le),
    ],
)
def test_embedded_null_comparisons(op, pyop):
    lhs = ["a\0b", "a\0b", "a\0c", "\0b", "long\0b"]
    rhs = ["a\0c", "a\0b", "a\0b", "\0a", "long\0c"]

    expected = [pyop(left, right) for left, right in zip(lhs, rhs)]
    result = op(np.array(lhs, dtype="T"), np.array(rhs, dtype="T"))

    assert result.tolist() == expected


def test_embedded_null_sorting_and_search():
    values = [
        "a\0c",
        "a\0b",
        "a",
        "\0b",
        "\0a",
        "long prefix\0c",
        "long prefix\0b",
    ]
    expected_sorted = sorted(values)

    arr = np.array(values, dtype="T")
    assert np.sort(arr).tolist() == expected_sorted
    assert arr[np.argsort(arr)].tolist() == expected_sorted
    assert np.minimum(arr[:2], arr[1::-1]).tolist() == ["a\0b", "a\0b"]
    assert np.maximum(arr[:2], arr[1::-1]).tolist() == ["a\0c", "a\0c"]

    haystack = np.array(expected_sorted, dtype="T")
    needles = ["\0b", "a\0c", "long prefix\0b"]
    expected = [bisect.bisect_left(expected_sorted, needle) for needle in needles]
    result = np.searchsorted(haystack, np.array(needles, dtype="T"))
    assert result.tolist() == expected


@pytest.mark.parametrize("dtype", [object, "U20", "S20", "V20"])
def test_embedded_null_string_like_casts(dtype):
    strings = ["a\0b", "\0leading", "multi\0null\0inside"]
    arr = np.array(strings, dtype="T")
    roundtripped = arr.astype(dtype).astype("T")

    assert roundtripped.tolist() == strings


@pytest.mark.parametrize("old", ["short", "a" * 20, "heap", None])
def test_string_too_large_error(old):
    arr = np.array(["a", "b", "c"], dtype=StringDType(na_object=None))
    with pytest.raises(OverflowError):
        arr * (sys.maxsize + 1)
    arr[0] = 'b'
    np.testing.assert_array_equal(arr, ["b", "b", "c"])

    # Tries to allocate on 64 bit. On 32-bit, still above sys.maxsize.
    out = np.full_like(arr, old)
    if old == "heap":
        # Growing an existing element moves it out of the arena.
        old = "a" * 100
        out[:] = old
    with pytest.raises((MemoryError, OverflowError)):
        np.multiply(arr, 2**55, out=out)
    assert_array_equal(out, np.full_like(out, old))
    out[:] = "a" * 200
    assert_array_equal(out, "a" * 200)


@pytest.mark.parametrize(
    "data",
    [
        ["abc", "def", "ghi"],
        ["🤣", "📵", "😰"],
        ["🚜", "🙃", "😾"],
        ["😹", "🚠", "🚌"],
    ],
)
def test_array_creation_utf8(dtype, data):
    arr = np.array(data, dtype=dtype)
    assert str(arr) == "[" + " ".join(["'" + str(d) + "'" for d in data]) + "]"
    assert arr.dtype == dtype


@pytest.mark.parametrize(
    "data",
    [
        [1, 2, 3],
        [b"abc", b"def", b"ghi"],
        [object, object, object],
    ],
)
def test_scalars_string_conversion(data, dtype):
    try:
        str_vals = [str(d.decode('utf-8')) for d in data]
    except AttributeError:
        str_vals = [str(d) for d in data]
    if dtype.coerce:
        assert_array_equal(
            np.array(data, dtype=dtype),
            np.array(str_vals, dtype=dtype),
        )
    else:
        with pytest.raises(ValueError):
            np.array(data, dtype=dtype)


@pytest.mark.parametrize(
    ("strings"),
    [
        ["this", "is", "an", "array"],
        ["€", "", "😊"],
        ["A¢☃€ 😊", " A☃€¢😊", "☃€😊 A¢", "😊☃A¢ €"],
    ],
)
def test_self_casts(dtype, dtype2, strings):
    if dtype._has_na:
        strings = strings + [dtype.na_object]
    elif dtype2._has_na:
        strings = strings + [""]
    arr = np.array(strings, dtype=dtype)
    newarr = arr.astype(dtype2)

    if dtype._has_na and not dtype2._has_na:
        assert newarr[-1] == str(dtype.na_object)
        with pytest.raises(TypeError):
            arr.astype(dtype2, casting="safe")
    elif dtype._has_na and dtype2._has_na:
        assert newarr[-1] is dtype2.na_object
        arr.astype(dtype2, casting="safe")
    elif dtype2._has_na:
        assert newarr[-1] == ""
        arr.astype(dtype2, casting="safe")
        with pytest.raises(TypeError, match="rule 'no'"):
            arr.astype(dtype2, casting="no")
    else:
        arr.astype(dtype2, casting="safe")

    if dtype._has_na and dtype2._has_na:
        na1 = dtype.na_object
        na2 = dtype2.na_object
        if (na1 is not na2 and
             # check for pd_NA first because bool(pd_NA) is an error
             ((na1 is pd_NA or na2 is pd_NA) or
              # the second check is a NaN check, spelled this way
              # to avoid errors from math.isnan and np.isnan
              (na1 != na2 and not (na1 != na1 and na2 != na2)))):
            with pytest.raises(TypeError):
                arr[:-1] == newarr[:-1]
            return
    assert_array_equal(arr[:-1], newarr[:-1])


def test_changing_na_object_requires_cast():
    arr = np.array(["a", np.nan], dtype=StringDType(na_object=np.nan))
    with pytest.raises(TypeError, match="rule 'no'"):
        arr.astype(StringDType(na_object=None), casting="no")


def test_cast_method_names():
    get_castingimpl = np._core._multiarray_umath._get_castingimpl
    string_DT = type(StringDType())
    for other_DT, name in [(np.dtypes.BoolDType, "bool"),
                           (np.dtypes.Float64DType, "double")]:
        to_string = get_castingimpl(other_DT, string_DT)
        assert f"cast_{name}_to_StringDType" in repr(to_string)
        from_string = get_castingimpl(string_DT, other_DT)
        assert f"cast_StringDType_to_{name}" in repr(from_string)


@pytest.mark.parametrize(
    ("strings"),
    [
        ["this", "is", "an", "array"],
        ["€", "", "😊"],
        ["A¢☃€ 😊", " A☃€¢😊", "☃€😊 A¢", "😊☃A¢ €"],
        ["short", "12345678"] * 1000,
    ],
)
class TestStringLikeCasts:
    def test_unicode_casts(self, dtype, strings):
        arr = np.array(strings, dtype=np.str_).astype(dtype)
        expected = np.array(strings, dtype=dtype)
        assert_array_equal(arr, expected)

        arr_as_U8 = expected.astype("U8")
        assert_array_equal(arr_as_U8, np.array(strings, dtype="U8"))
        assert_array_equal(arr_as_U8.astype(dtype), arr)
        arr_as_U3 = expected.astype("U3")
        assert_array_equal(arr_as_U3, np.array(strings, dtype="U3"))
        assert_array_equal(
            arr_as_U3.astype(dtype),
            np.array([s[:3] for s in strings], dtype=dtype),
        )

    def test_void_casts(self, dtype, strings):
        sarr = np.array(strings, dtype=dtype)
        utf8_bytes = [s.encode("utf-8") for s in strings]
        void_dtype = f"V{max(len(s) for s in utf8_bytes)}"
        varr = np.array(utf8_bytes, dtype=void_dtype)
        assert_array_equal(varr, sarr.astype(void_dtype))
        assert_array_equal(varr.astype(dtype), sarr)

    def test_bytes_casts(self, dtype, strings):
        sarr = np.array(strings, dtype=dtype)
        try:
            utf8_bytes = [s.encode("ascii") for s in strings]
            bytes_dtype = f"S{max(len(s) for s in utf8_bytes)}"
            barr = np.array(utf8_bytes, dtype=bytes_dtype)
            assert_array_equal(barr, sarr.astype(bytes_dtype))
            assert_array_equal(barr.astype(dtype), sarr)
            if dtype.coerce:
                barr = np.array(utf8_bytes, dtype=dtype)
                assert_array_equal(barr, sarr)
                barr = np.array(utf8_bytes, dtype="O")
                assert_array_equal(barr.astype(dtype), sarr)
            else:
                with pytest.raises(ValueError):
                    np.array(utf8_bytes, dtype=dtype)
        except UnicodeEncodeError:
            with pytest.raises(UnicodeEncodeError):
                sarr.astype("S20")


# malformed UTF-8, one sequence per distinct failure class; every bytes-like
# -> StringDType ingress must reject these (gh-32287, gh-32288)
INVALID_UTF8 = [
    b"\x80AAAA",  # gh-32287: continuation byte as lead (0-length)
    b"\xF8AAAA",  # 0xF8-0xFF lead (0-length)
    b"\xFC\x80",  # 5-/6-byte lead, disallowed since RFC 3629
    b"A" * 15 + b"\xF0",  # gh-32288: truncated 4-byte lead at the buffer end
    b"A\xC3",  # truncated 2-byte lead
    b"A\xE2\x82",  # truncated 3-byte lead
    b"\xE2\x28\xA1",  # non-continuation byte inside a 3-byte sequence
    b"\xC0\xAF",  # overlong 2-byte encoding of '/'
    b"\xE0\x80\xAF",  # overlong 3-byte encoding of '/'
    b"\xF0\x80\x80\xAF",  # overlong 4-byte encoding of '/'
    b"\xED\xA0\x80",  # UTF-16 surrogate
    b"\xF4\x90\x80\x80",  # code point above U+10FFFF
    b"\xF5\x80\x80\x80",  # 0xF5-0xF7 lead, always above U+10FFFF
]


@pytest.mark.parametrize("bad", INVALID_UTF8)
def test_bytes_cast_rejects_invalid_utf8(bad):
    arr = np.array([bad], dtype=f"S{len(bad)}")
    with pytest.raises(UnicodeDecodeError):
        arr.astype(StringDType())


@pytest.mark.parametrize("bad", INVALID_UTF8)
def test_void_cast_rejects_invalid_utf8(bad):
    # the void ('V') -> StringDType cast validates the same way as bytes
    arr = np.array([bad], dtype=f"V{len(bad)}")
    with pytest.raises(UnicodeDecodeError):
        arr.astype(StringDType())


@pytest.mark.parametrize("structured", ["i8,i8", "O,i8"])
def test_structured_cast_rejected(dtype, structured):
    with pytest.raises(TypeError):
        np.zeros(1, dtype=structured).astype(dtype)
    with pytest.raises(TypeError):
        np.array(["a"], dtype=dtype).astype(structured)


def test_bytes_cast_roundtrips_valid_utf8():
    # boundary code points adjacent to the reject cases above: largest 2-byte,
    # U+D7FF below the surrogates, max code point
    strings = ["héllo", "naïve", "😀 e", "über\x00embedded",
               "߿퟿", "\U0010FFFF"]
    barr = np.array([s.encode() for s in strings], dtype="S16")
    sarr = barr.astype(StringDType())
    assert list(sarr) == strings
    assert list(sarr.astype("U16")) == strings


def test_slice_extreme_step_no_overflow():
    # an extreme step must not overflow the slice index and read out of bounds
    arr = np.array(["abcd"], dtype=StringDType())
    imax = np.iinfo(np.intp).max
    assert np.strings.slice(arr, 1, None, imax).tolist() == ["b"]
    assert np.strings.slice(arr, None, None, imax).tolist() == ["a"]
    assert np.strings.slice(arr, None, None, -imax).tolist() == ["d"]
    assert np.strings.slice(arr, 2, None, -imax).tolist() == ["c"]
    mb = np.array(["a😀cd"], dtype=StringDType())
    assert np.strings.slice(mb, 1, None, imax).tolist() == ["😀"]
    imin = np.iinfo(np.intp).min
    assert np.strings.slice(arr, None, None, imin).tolist() == ["d"]
    assert np.strings.slice(mb, None, None, imin).tolist() == ["d"]


def test_pad_extreme_width_overflow():
    # width near the npy_intp max must raise OverflowError, not wrap the output
    # size past the check (which surfaced as a MemoryError)
    arr = np.array(["😀"], dtype=StringDType())
    imax = np.iinfo(np.intp).max
    for pad in (np.strings.ljust, np.strings.rjust, np.strings.center,
                np.strings.zfill):
        with pytest.raises(OverflowError):
            pad(arr, imax)


def test_pad_out_aliases_fill():
    from numpy._core.umath import _center, _ljust, _rjust
    dt = StringDType()
    for pad, expected in [(_center, "***abc***"), (_ljust, "abc******"),
                          (_rjust, "******abc")]:
        a = np.array(["abc"], dtype=dt)
        fill = np.array(["*"], dtype=dt)
        assert pad(a, 9, fill, out=fill).tolist() == [expected]
    # a fill longer than 15 bytes is stored in the arena, not the packed struct
    a = np.array(["abc"], dtype=dt)
    fill = np.array(["*" * 300], dtype=dt)
    assert _center(a, 9, fill, out=fill).tolist() == ["***abc***"]


def test_zfill_no_padding_no_oob():
    # no padding is added for an empty input or a width <= the input length
    dt = StringDType()
    assert np.strings.zfill(np.array([""], dtype=dt), 20).tolist() == ["0" * 20]
    assert np.strings.zfill(np.array([""], dtype=dt), 0).tolist() == [""]
    assert np.strings.zfill(np.array(["42"], dtype=dt), 1).tolist() == ["42"]
    assert np.strings.zfill(np.array(["-7"], dtype=dt), 5).tolist() == ["-0007"]
    # the in-place path writes into a heap buffer the sanitizer can bounds-check
    from numpy._core.umath import _zfill
    a = np.array([""], dtype=dt)
    assert _zfill(a, 20, out=a).tolist() == ["0" * 20]


UNSIZED_SPELLINGS = {
    "S": ["S", "S0", np.dtype("S"), np.dtypes.BytesDType, np.bytes_],
    "U": ["U", "U0", np.dtype("U"), np.dtypes.StrDType, np.str_],
    "V": ["V", "V0", np.dtype("V"), np.dtypes.VoidDType, np.void],
}


def encode_nested(strings):
    if isinstance(strings, str):
        return strings.encode()
    return [encode_nested(s) for s in strings]


def fixed_width_array(strings, dtype):
    # void dtypes only accept bytes
    if np.dtype(dtype).kind == "V":
        strings = encode_nested(strings)
    return np.array(strings, dtype=dtype)


CONVERSION_PATHS = [
    pytest.param(lambda arr, req: arr.astype(req), id="astype"),
    pytest.param(lambda arr, req: np.array(arr, dtype=req), id="np.array"),
    pytest.param(lambda arr, req: np.asarray(arr, dtype=req),
                 id="np.asarray"),
    # exercises PyArray_CastToType
    pytest.param(lambda arr, req: arr.__array__(dtype=np.dtype(req),
                                                copy=True), id="__array__"),
]


class TestUnsizedFixedWidthCasts:
    """Converting to an unsized "S", "U" or "V" dtype infers the width by
    inspecting the values in the array being converted."""

    @pytest.mark.parametrize("kind", ["S", "U", "V"])
    def test_unsized_spellings(self, kind):
        arr = np.array(["this", "is", "an", "array"], dtype="T")
        expected = fixed_width_array(["this", "is", "an", "array"], f"{kind}5")
        for spelling in UNSIZED_SPELLINGS[kind]:
            assert_array_equal(arr.astype(spelling), expected, strict=True)

    @pytest.mark.parametrize("convert", CONVERSION_PATHS)
    @pytest.mark.parametrize("kind", ["S", "U", "V"])
    @pytest.mark.parametrize(
        "strings,width",
        [
            (["this", "is", "an", "array"], 5),
            (["a" * 100, "", "b"], 100),
            # embedded and trailing NULs count as data
            (["x\0", "y\0\0z", ""], 4),
            # empty arrays and all-empty entries produce width 1
            ([], 1),
            (["", "", ""], 1),
        ],
    )
    def test_conversion_paths_infer_width(self, convert, kind, strings,
                                          width):
        arr = np.array(strings, dtype="T")
        res = convert(arr, kind)
        assert res.dtype == np.dtype(f"{kind}{width}")
        assert_array_equal(res, fixed_width_array(strings, f"{kind}{width}"))

    @pytest.mark.parametrize("kind", ["S", "U", "V"])
    def test_zero_dimensional(self, kind):
        res = np.array("abcd", dtype="T").astype(kind)
        assert res.dtype == np.dtype(f"{kind}4")
        assert res == fixed_width_array("abcd", f"{kind}4")

    @pytest.mark.parametrize("kind", ["S", "U", "V"])
    def test_strided_and_multidimensional(self, kind):
        arr = np.array(
            ["a long string entry", "ab", "c", "d"], dtype="T")
        # only the short entries participate in a strided view
        assert arr[1::2].astype(kind).dtype == np.dtype(f"{kind}2")
        assert arr[::-1].astype(kind).dtype == np.dtype(f"{kind}19")
        arr_2d = np.array([["a", "bb"], ["ccc", "dddd"]], dtype="T")
        res = arr_2d.astype(kind)
        assert res.dtype == np.dtype(f"{kind}4")
        assert_array_equal(
            res, fixed_width_array([["a", "bb"], ["ccc", "dddd"]], f"{kind}4"))

    def test_multibyte_unicode_widths(self):
        # "U" widths count code points, "S" and "V" widths count UTF-8 bytes
        arr = np.array(["a😊b", "é"], dtype="T")
        res = arr.astype("U")
        assert_array_equal(res, np.array(["a😊b", "é"], dtype="U3"), strict=True)
        res = arr.astype("V")
        assert_array_equal(res, fixed_width_array(["a😊b", "é"], "V6"), strict=True)
        # the "S" cast rejects non-ASCII entries
        with pytest.raises(UnicodeEncodeError):
            arr.astype("S")

    def test_multiple_arrays_promote_to_widest(self):
        arr1 = np.array(["abc"], dtype="T")
        arr2 = np.array(["longer!"], dtype="T")
        assert np.array([arr1, arr2], dtype="S").dtype == np.dtype("S7")

    @pytest.mark.parametrize("kind", ["S", "U", "V"])
    def test_descriptor_only_resolution_still_fails(self, kind):
        # functions that adapt descriptors without inspecting array values
        # cannot infer a width
        arr = np.array(["abc"], dtype="T")
        with pytest.raises(TypeError,
                           match="cannot cast dtype StringDType"):
            np.concatenate([arr, arr], dtype=kind)

    def test_explicit_width_still_truncates(self):
        arr = np.array(["abcdef"], dtype="T")
        assert_array_equal(arr.astype("S3"), np.array([b"abc"], dtype="S3"))
        assert_array_equal(arr.astype("U3"), np.array(["abc"], dtype="U3"))
        assert_array_equal(arr.astype("V3"), np.array([b"abc"], dtype="V3"))


class TestUnsizedCastMissingValues:
    def test_nan_na(self):
        dt = StringDType(na_object=np.nan)
        arr = np.array(["abcde", np.nan], dtype=dt)
        res = arr.astype("U")
        assert_array_equal(res, np.array(["abcde", "nan"], dtype="U5"), strict=True)
        res = arr.astype("V")
        assert_array_equal(res, np.array([b"abcde", b"nan"], dtype="V5"), strict=True)
        all_null = np.array([np.nan, np.nan], dtype=dt)
        res = all_null.astype("U")
        assert_array_equal(res, np.array(["nan", "nan"], dtype="U3"), strict=True)

    def test_non_ascii_string_na(self):
        # a missing entry counts with the width of the sentinel, in code
        # points for "U" and UTF-8 bytes for "V", and raises for the
        # ASCII-only "S" cast
        dt = StringDType(na_object="😊😊")
        arr = np.array(["ab", None], dtype=StringDType(na_object=None)).astype(dt)
        assert arr[1] is dt.na_object
        res = arr.astype("U")
        assert_array_equal(res, np.array(["ab", "😊😊"], dtype="U2"), strict=True)
        res = arr.astype("V")
        assert_array_equal(res, fixed_width_array(["ab", "😊😊"], "V8"), strict=True)
        with pytest.raises(UnicodeEncodeError):
            arr.astype("S")


class TestStringDTypeNditer:
    def test_infer_width_for_existing_operand(self):
        arr = np.array(["abc", "defgh"], dtype="T")
        for kind, expected in [("S", "S5"), ("U", "U5"), ("V", "V5")]:
            with np.nditer(
                arr,
                op_dtypes=[np.dtype(kind)],
                flags=["buffered", "refs_ok"],
                casting="unsafe" if kind == "V" else "same_kind",
            ) as it:
                assert it.dtypes[0] == np.dtype(expected)
                assert [x[()] for x in it] == list(
                    fixed_width_array(["abc", "defgh"], expected))

    def test_readwrite_stringdtype_operand_fixed_width_buffers(self):
        # reads convert to the inferred fixed-width dtype and writing
        # back into the StringDType array round-trips the values
        arr = np.array(["abc", "defgh"], dtype="T")
        with np.nditer(
            arr,
            op_dtypes=[np.dtype("U")],
            op_flags=[["readwrite"]],
            flags=["buffered", "refs_ok"],
            casting="same_kind",
        ) as it:
            assert it.dtypes[0] == np.dtype("U5")
            for x in it:
                x[...] = str(x[()]).upper()
        assert_array_equal(
            arr, np.array(["ABC", "DEFGH"], dtype="T"))

    @pytest.mark.parametrize("kind,expected", [("S", "S1"), ("U", "U1")])
    def test_allocated_output_stays_unsized_legacy(self, kind, expected):
        # allocated outputs have no values to inspect, so an unsized
        # request keeps the legacy one-character width
        arr = np.array(["abc", "defgh"], dtype="T")
        it = np.nditer(
            [arr, None],
            op_dtypes=[arr.dtype, np.dtype(kind)],
            op_flags=[["readonly"], ["writeonly", "allocate"]],
            flags=["buffered", "refs_ok"],
            casting="unsafe",
        )
        assert it.operands[1].dtype == np.dtype(expected)


def test_additional_unicode_cast(dtype):
    string_list = random_unicode_string_list()
    arr = np.array(string_list, dtype=dtype)
    # test that this short-circuits correctly
    assert_array_equal(arr, arr.astype(arr.dtype))
    # tests the casts via the comparison promoter
    assert_array_equal(arr, arr.astype(string_list.dtype))


@pytest.mark.parametrize(
    "dtype",
    [
        "int64",
        "float16",
        "float32",
        "float64",
        "longdouble",
        "complex64",
        "complex128",
        "clongdouble",
    ],
)
@pytest.mark.parametrize(
    "invalid",
    ["", "spam", "1abc", "1.0abc", "\0", "1\0", "1\0abc"],
)
def test_invalid_numeric_casts_error(dtype, invalid):
    arr = np.array([invalid], dtype="T")

    with pytest.raises(ValueError):
        arr.astype(dtype)


def _failed_cast_to_unaligned():
    readings = np.array([f"{i / 7:.20f}" for i in range(300)], dtype="T")
    readings[-1] = "sensor offline"
    table = np.zeros(300, dtype=[("valid", "?"), ("reading", "f8")])
    assert not table["reading"].flags.aligned
    with pytest.raises(ValueError):
        table["reading"] = readings


def test_failed_cast_to_unaligned_releases_buffer():
    # the unaligned destination makes the cast copy the strings into a
    # temporary buffer that it has to free. The bad reading also runs the
    # cleanup for a failed cast.
    assert_memory_growth_below(_failed_cast_to_unaligned, limit=1024)


def _ufunc_fixed_width_out():
    n = 2 * np.getbufsize()
    first = np.array([f"first name {i}" for i in range(n)], dtype="T")
    last = np.array([f"a longer last name, number {i}" for i in range(n)],
                    dtype="T")
    full = np.empty(n, dtype="U60")
    np.strings.add(first, last, out=full)
    assert full[-1] == first[-1] + last[-1]


def test_ufunc_fixed_width_out_releases_buffer():
    # the ufunc computes its StringDType results into a temporary buffer and
    # then casts them to the output array. The strings in the buffer leak
    # unless that cast frees them.
    assert_memory_growth_below(_ufunc_fixed_width_out, limit=1024)


def test_insert_scalar(dtype, string_list):
    """Test that inserting a scalar works."""
    arr = np.array(string_list, dtype=dtype)
    scalar_instance = "what"
    arr[1] = scalar_instance
    assert_array_equal(
        arr,
        np.array(string_list[:1] + ["what"] + string_list[2:], dtype=dtype),
    )


comparison_operators = [
    np.equal,
    np.not_equal,
    np.greater,
    np.greater_equal,
    np.less,
    np.less_equal,
]


@pytest.mark.parametrize("op", comparison_operators)
@pytest.mark.parametrize("o_dtype", [np.str_, object, StringDType()])
def test_comparisons(string_list, dtype, op, o_dtype):
    sarr = np.array(string_list, dtype=dtype)
    oarr = np.array(string_list, dtype=o_dtype)

    # test that comparison operators work
    res = op(sarr, sarr)
    ores = op(oarr, oarr)
    # test that promotion works as well
    orres = op(sarr, oarr)
    olres = op(oarr, sarr)

    assert_array_equal(res, ores)
    assert_array_equal(res, orres)
    assert_array_equal(res, olres)

    # test we get the correct answer for unequal length strings
    sarr2 = np.array([s + "2" for s in string_list], dtype=dtype)
    oarr2 = np.array([s + "2" for s in string_list], dtype=o_dtype)

    res = op(sarr, sarr2)
    ores = op(oarr, oarr2)
    olres = op(oarr, sarr2)
    orres = op(sarr, oarr2)

    assert_array_equal(res, ores)
    assert_array_equal(res, olres)
    assert_array_equal(res, orres)

    res = op(sarr2, sarr)
    ores = op(oarr2, oarr)
    olres = op(oarr2, sarr)
    orres = op(sarr2, oarr)

    assert_array_equal(res, ores)
    assert_array_equal(res, olres)
    assert_array_equal(res, orres)


@pytest.mark.parametrize("op", comparison_operators)
def test_nan_like_comparisons(nan_like_na_object, op):
    na = nan_like_na_object
    dtype = StringDType(na_object=na)
    left = np.array([na, "a", na, "a", "b"], dtype=dtype)
    right = np.array(["a", na, na, "a", "a"], dtype=dtype)
    numeric_left = np.array([np.nan, 0, np.nan, 0, 1])
    numeric_right = np.array([0, np.nan, np.nan, 0, 0])
    assert_array_equal(op(left, right), op(numeric_left, numeric_right))
    assert_array_equal(op(left, "a"), op(numeric_left, 0))


@pytest.mark.parametrize("op", comparison_operators)
@pytest.mark.parametrize("na_object", [None, object()], ids=["None", "object"])
def test_non_string_na_comparisons(dtype, op):
    na = dtype.na_object
    left = np.array(["", na, "x", na, "", "x"], dtype=dtype)
    right = np.array([na, "", na, na, "", "x"], dtype=dtype)
    if op not in (np.equal, np.not_equal):
        with pytest.raises(ValueError, match="not supported for null values"):
            op(left, right)
        with pytest.raises(ValueError, match="not supported for null values"):
            op(left, "")
        assert_array_equal(op(left[4:], right[4:]), op(["", "x"], ["", "x"]))
        return
    equal = np.array([False, False, False, True, True, True])
    equal_empty = np.array([True, False, False, False, True, False])
    if op is np.not_equal:
        equal, equal_empty = ~equal, ~equal_empty
    assert_array_equal(op(left, right), equal)
    assert_array_equal(op(left, ""), equal_empty)
    assert_array_equal(op("", left), equal_empty)


def test_isnan(dtype, string_list):
    if not dtype._has_na:
        pytest.skip("no na support")
    sarr = np.array(string_list + [dtype.na_object], dtype=dtype)
    is_nan = isinstance(dtype.na_object, float) and np.isnan(dtype.na_object)
    bool_errors = 0
    try:
        bool(dtype.na_object)
    except TypeError:
        bool_errors = 1
    if is_nan or bool_errors:
        # isnan is only true when na_object is a NaN
        assert_array_equal(
            np.isnan(sarr),
            np.array([0] * len(string_list) + [1], dtype=np.bool),
        )
    else:
        assert not np.any(np.isnan(sarr))


def test_pickle(dtype, string_list):
    arr = np.array(string_list, dtype=dtype)

    with tempfile.NamedTemporaryFile("wb", delete=False) as f:
        pickle.dump([arr, dtype], f)

    with open(f.name, "rb") as f:
        res = pickle.load(f)

    assert_array_equal(res[0], arr)
    assert res[1] == dtype
    assert hash(res[1]) == hash(dtype)

    os.remove(f.name)


def test_stdlib_copy(dtype, string_list):
    arr = np.array(string_list, dtype=dtype)

    assert_array_equal(copy.copy(arr), arr)
    assert_array_equal(copy.deepcopy(arr), arr)


SORT_STRINGS = [
    ["left", "right", "leftovers", "righty", "up", "down"],
    [
        "left" * 10,
        "right" * 10,
        "leftovers" * 10,
        "righty" * 10,
        "up" * 10,
    ],
    ["🤣🤣", "🤣", "📵", "😰"],
    ["🚜", "🙃", "😾"],
    ["😹", "🚠", "🚌"],
    ["A¢☃€ 😊", " A☃€¢😊", "☃€😊 A¢", "😊☃A¢ €"],
]


@pytest.mark.parametrize("strings", SORT_STRINGS)
def test_sort(dtype, strings, stable):
    """Test that sorting matches python's internal sorting."""

    def test_sort(strings, arr_sorted):
        arr = np.array(strings, dtype=dtype)
        na_object = getattr(arr.dtype, "na_object", "")
        if na_object is None and None in strings:
            with pytest.raises(
                ValueError,
                match="Cannot compare null that is not a nan-like value",
            ):
                np.argsort(arr, stable=stable)
            for func, out_dtype in itertools.product(
                [np.argmax, np.argmin], [np.intp, np.int32]
            ):
                out = np.full((), -1, dtype=out_dtype)
                with pytest.raises(
                    ValueError,
                    match="Cannot compare null that is not a nan-like value",
                ):
                    func(arr, out=out)
                assert out == -1
            out = np.zeros_like(arr)
            with pytest.raises(
                ValueError,
                match="Cannot compare null that is not a nan-like value",
            ):
                np.maximum(arr, arr, out=out)
            assert_array_equal(out, np.zeros_like(arr))
            argsorted = None
        elif dtype._has_nan_na:
            argsorted = None
        else:
            argsorted = np.argsort(arr, stable=stable)
        np.random.default_rng().shuffle(arr)
        if na_object is None and None in strings:
            with pytest.raises(
                ValueError,
                match="Cannot compare null that is not a nan-like value",
            ):
                arr.sort(stable=stable)
        else:
            arr.sort(stable=stable)
            assert np.array_equal(arr, arr_sorted, equal_nan=True)
        if argsorted is not None:
            assert np.array_equal(argsorted, np.argsort(strings, stable=stable))

    # make a copy so we don't mutate the lists in the fixture
    strings = strings.copy()
    arr_sorted = np.array(sorted(strings), dtype=dtype)
    test_sort(strings, arr_sorted)

    if not dtype._has_na:
        return

    # make sure NAs get sorted to the end of the array and string NAs get
    # sorted like normal strings
    strings.insert(0, dtype.na_object)
    strings.insert(2, dtype.na_object)
    # can't use append because doing that with NA converts
    # the result to object dtype
    if not dtype._has_string_na:
        arr_sorted = np.array(
            arr_sorted.tolist() + [dtype.na_object, dtype.na_object],
            dtype=dtype,
        )
    else:
        arr_sorted = np.array(sorted(strings), dtype=dtype)

    test_sort(strings, arr_sorted)


@pytest.mark.parametrize("descending", [True, False])
def test_sort_nan_like_stability(nan_like_na_object, descending):
    dtype = StringDType(na_object=nan_like_na_object)
    arr = np.array([nan_like_na_object] * 2, dtype=dtype)
    assert_array_equal(np.argsort(arr, stable=True, descending=descending), [0, 1])


@pytest.mark.parametrize("strings", SORT_STRINGS)
def test_sort_descending(dtype, strings, stable):
    """Test that descending sorts reverse the ascending order."""
    arr = np.array(strings, dtype=dtype)
    expected = np.array(sorted(strings, reverse=True), dtype=dtype)

    assert_array_equal(np.sort(arr, stable=stable, descending=True), expected)
    argsorted = np.argsort(arr, stable=stable, descending=True)
    assert_array_equal(arr[argsorted], expected)

    if not dtype._has_na:
        return

    # make sure NAs get sorted to the end of the array in descending
    # sorts too and string NAs get sorted like normal strings
    strings = strings.copy()
    strings.insert(0, dtype.na_object)
    strings.insert(2, dtype.na_object)
    arr = np.array(strings, dtype=dtype)

    if dtype.na_object is None:
        with pytest.raises(
            ValueError,
            match="Cannot compare null that is not a nan-like value",
        ):
            np.sort(arr, stable=stable, descending=True)
        return

    if dtype._has_string_na:
        expected = np.array(sorted(strings, reverse=True), dtype=dtype)
    else:
        expected = np.array(
            expected.tolist() + [dtype.na_object, dtype.na_object],
            dtype=dtype,
        )

    res = np.sort(arr, stable=stable, descending=True)
    assert np.array_equal(res, expected, equal_nan=True)


@pytest.mark.parametrize("length", [1, 30])  # lengths > 15 bytes -> arena
def test_argsort_descending_stable(length):
    b, a, c = "b" * length, "a" * length, "c" * length
    arr = np.array([b, a, c, b, a, c], dtype="T")
    argsorted = np.argsort(arr, stable=True, descending=True)
    # the "c"s (at indices 2 and 5) sort first, then the "b"s (0 and 3),
    # then the "a"s (1 and 4), and stability requires each group of equal
    # strings to keep its original order; reversing a stable ascending
    # argsort would instead give [5, 2, 3, 0, 4, 1]
    assert_array_equal(argsorted, [2, 5, 0, 3, 1, 4])


def test_top_k(string_list):
    arr = np.array(string_list, dtype="T")

    expected = sorted(string_list, reverse=True)[:2]
    values, indices = np.top_k(arr, 2)
    assert values.tolist() == expected
    assert arr[indices].tolist() == expected

    expected = sorted(string_list)[:2]
    values, indices = np.top_k(arr, 2, mode="smallest")
    assert values.tolist() == expected
    assert arr[indices].tolist() == expected


def test_searchsorted_gh31533():
    n = 100_000
    # all > 15 bytes -> arena
    values = [f"{i:020d}" for i in range(n)]
    haystack = np.array(values, dtype="T")
    # a handful of needles -> tiny arena
    needle_values = values[:: n // 23]
    expected = np.searchsorted(
        np.array(values, dtype="U20"), np.array(needle_values, dtype="U20")
    )

    needles = np.array(needle_values, dtype="T")
    assert_array_equal(np.searchsorted(haystack, needles), expected)
    assert_array_equal(
        np.searchsorted(haystack, needles, sorter=np.arange(n)), expected
    )


@pytest.mark.parametrize("na_object, matches", [
    (None, True), (np.nan, False), (pd_NA, False), ("NA", True),
])
def test_isin_missing(na_object, matches):
    dtype = StringDType(na_object=na_object)
    a = np.array(["a", "b", na_object], dtype=dtype)
    b = np.array(["b", na_object] * 20, dtype=dtype)
    expected = np.array([False, True, matches])
    assert_array_equal(np.isin(a, b), expected)
    assert_array_equal(np.isin(a, b, invert=True), ~expected)
    assert_array_equal(np.isin(a, b[:2]), expected)
    missing = np.array([na_object] * 40, dtype=dtype)
    assert_array_equal(np.isin(missing, missing), [matches] * 40)

    no_missing = np.array(["b", "c"] * 20, dtype=dtype)
    expected = np.array([False, True, False])
    assert_array_equal(np.isin(a, no_missing), expected)
    assert_array_equal(np.isin(a, no_missing, invert=True), ~expected)

    no_missing = np.array(["a", "b", "c"], dtype=dtype)
    assert_array_equal(np.isin(no_missing, b), expected)
    assert_array_equal(np.isin(no_missing, b, invert=True), ~expected)


@pytest.mark.parametrize(
    "strings",
    [
        ["A¢☃€ 😊", " A☃€¢😊", "☃€😊 A¢", "😊☃A¢ €"],
        ["A¢☃€ 😊", "", " ", " "],
        ["", "a", "😸", "ááðfáíóåéë"],
    ],
)
def test_nonzero(strings, na_object):
    dtype = get_dtype(na_object)
    arr = np.array(strings, dtype=dtype)
    is_nonzero = np.array(
        [i for i, item in enumerate(strings) if len(item) != 0])
    assert_array_equal(arr.nonzero()[0], is_nonzero)

    if not dtype._has_na:
        return

    strings_with_na = np.array(strings + [na_object], dtype=dtype)
    # a string sentinel null is truthy exactly when the sentinel is
    is_truthy = dtype._has_nan_na or (
        dtype._has_string_na and na_object != "")

    if is_truthy:
        assert strings_with_na.nonzero()[0][-1] == 4
    else:
        assert strings_with_na.nonzero()[0][-1] == 3

    # check that the casting to bool and nonzero give consistent results
    assert_array_equal(strings_with_na[strings_with_na.nonzero()],
                       strings_with_na[strings_with_na.astype(bool)])


def test_where(string_list, na_object):
    dtype = get_dtype(na_object)
    a = np.array(string_list, dtype=dtype)
    b = a[::-1]
    res = np.where([True, False, True, False, True, False], a, b)
    assert_array_equal(res, [a[0], b[1], a[2], b[3], a[4], b[5]])


def test_fancy_indexing(string_list):
    sarr = np.array(string_list, dtype="T")
    assert_array_equal(sarr, sarr[np.arange(sarr.shape[0])])

    inds = [
        [True, True],
        [0, 1],
        ...,
        np.array([0, 1], dtype='uint8'),
    ]

    lops = [
        ['a' * 25, 'b' * 25],
        ['', ''],
        ['hello', 'world'],
        ['hello', 'world' * 25],
    ]

    # see gh-27003 and gh-27053
    for ind in inds:
        for lop in lops:
            a = np.array(lop, dtype="T")
            assert_array_equal(a[ind], a)
            rop = ['d' * 25, 'e' * 25]
            for b in [rop, np.array(rop, dtype="T")]:
                a[ind] = b
                assert_array_equal(a, b)
                assert a[0] == 'd' * 25

    # see gh-29279
    data = [
        ["AAAAAAAAAAAAAAAAA"],
        ["BBBBBBBBBBBBBBBBBBBBBBBBBBBBB"],
        ["CCCCCCCCCCCCCCCCC"],
        ["DDDDDDDDDDDDDDDDD"],
    ]
    sarr = np.array(data, dtype=np.dtypes.StringDType())
    uarr = np.array(data, dtype="U30")
    for ind in [[0], [1], [2], [3], [[0, 0]], [[1, 1, 3]], [[1, 1]]]:
        assert_array_equal(sarr[ind], uarr[ind])


@pytest.mark.parametrize("value", ["Z" * 20, "Z" * 5])
def test_fancy_index_assign_0d_value(value):
    # a 0-d value assigned through multiple fancy indices broadcasts to
    # every selected element (gh-32153)
    a = np.array(["v0", "v1", "v2", "v3"], dtype="T").reshape(2, 2)
    a[[0, 1], [0, 1]] = np.array(value, dtype="T")
    assert_array_equal(a, [[value, "v1"], ["v2", value]])
    # the value may carry the destination's own dtype instance
    a[[0, 1], [0, 1]] = np.array(value + "x", dtype=a.dtype)
    assert_array_equal(a, [[value + "x", "v1"], ["v2", value + "x"]])


def test_fancy_index_assign_subspace_distinct_allocators():
    # Fancy indexing only the first dimension leaves the second dimension as
    # a subspace copied from an independently-owned StringDType descriptor.
    a, b, a_obj, b_obj = _make_distinct_arena_arrays(6)
    a, a_obj = a.reshape(3, 2), a_obj.reshape(3, 2)
    rhs, rhs_obj = b[:4].reshape(2, 2), b_obj[:4].reshape(2, 2)

    a[[0, 2], :] = rhs
    a_obj[[0, 2], :] = rhs_obj
    assert_array_equal(a, a_obj)


@pytest.mark.parametrize("buffered", [True, False])
@pytest.mark.parametrize("pass_op_dtypes", [True, False])
def test_nditer_allocated_output(buffered, pass_op_dtypes):
    # an iterator-allocated StringDType output round-trips the values
    # written through the iterator, and it.dtypes reports the descriptor
    # that owns the allocated operand's data (gh-32153)
    a = np.array(["x" * 20, "y" * 20, "z" * 20], dtype="T")
    flags = ["refs_ok"] + (["buffered"] if buffered else [])
    op_dtypes = [a.dtype, a.dtype] if pass_op_dtypes else None
    it = np.nditer([a, None], flags=flags,
                   op_flags=[["readonly"], ["writeonly", "allocate"]],
                   op_dtypes=op_dtypes)
    with it:
        for x, y in it:
            y[...] = x
        out = it.operands[1]
        assert it.dtypes[1] is out.dtype
    assert_array_equal(out, a)


def test_nditer_copy_and_writeback():
    # requesting a distinct StringDType instance forces the iterator to
    # copy the operand; the copied values read back correctly and, with
    # updateifcopy, write back to the original array (gh-32153)
    v = np.array(["Z" * 20, "Y" * 25], dtype="T")
    dt = np.dtypes.StringDType()
    np.empty(1, dtype=dt)  # attach dt to an array so it is a distinct instance

    it = np.nditer([v], flags=["refs_ok"], op_flags=[["readonly", "copy"]],
                   op_dtypes=[dt], casting="unsafe")
    assert [str(x) for x in it] == ["Z" * 20, "Y" * 25]
    assert it.dtypes[0] is it.operands[0].dtype

    it = np.nditer([v], flags=["refs_ok"],
                   op_flags=[["readwrite", "updateifcopy"]],
                   op_dtypes=[dt], casting="unsafe")
    with it:
        for x in it:
            x[...] = str(x) + "q"
    assert v.tolist() == ["Z" * 20 + "q", "Y" * 25 + "q"]


def test_ndarray_from_buffer_rejected():
    # StringDType entries reference a per-descriptor arena, so an array
    # cannot be created over caller-supplied buffer memory (gh-32153)
    with pytest.raises(TypeError, match="buffer"):
        np.ndarray((2,), dtype="T", buffer=bytearray(32))


def test_fromiter_reused_dtype():
    # Reusing the same StringDType instance across fromiter
    # calls used to write strings into the wrong arena, creating corrupted arrays
    sd = np.dtypes.StringDType()
    data = ["a" * 18, "b" * 18] * 8
    arr1 = np.fromiter(iter(data), dtype=sd, count=len(data))
    arr2 = np.fromiter(iter(data), dtype=sd, count=len(data))
    # This used to fail with MemoryError.
    assert_array_equal(arr1, arr2)


def test_loadtxt_reused_dtype(string_list):
    arr = np.array(string_list, dtype="T")
    res = np.loadtxt(string_list, dtype=arr.dtype, delimiter=",")
    assert_array_equal(res, arr)


def test_flatiter_indexing():
    # see gh-29659
    arr = np.array(['hello', 'world'], dtype='T')
    arr.flat[:] = 9223372036854775
    assert_array_equal(arr, np.array([9223372036854775] * 2, dtype='T'))


def test_creation_functions():
    assert_array_equal(np.zeros(3, dtype="T"), ["", "", ""])
    assert_array_equal(np.empty(3, dtype="T"), ["", "", ""])

    assert np.zeros(3, dtype="T")[0] == ""
    assert np.empty(3, dtype="T")[0] == ""


def test_concatenate(string_list):
    sarr = np.array(string_list, dtype="T")
    sarr_cat = np.array(string_list + string_list, dtype="T")

    assert_array_equal(np.concatenate([sarr], axis=0), sarr)


def test_resize_method(string_list):
    sarr = np.array(string_list, dtype="T")
    if IS_PYPY:
        sarr.resize(len(string_list) + 3, refcheck=False)
    else:
        sarr.resize(len(string_list) + 3)
    assert_array_equal(sarr, np.array(string_list + [''] * 3,  dtype="T"))


def test_byteswap(dtype):
    # byteswap previously crashed since StringDType did not fill the
    # legacy copyswapn slot; byte order does not apply to stringdtype
    # so byteswapping is a no-op, as for "S" and object dtypes
    arr = np.array(["hello", "world"], dtype=dtype)
    swapped = arr.byteswap()
    assert swapped is not arr
    assert_array_equal(swapped, arr)
    # the result is an independent copy
    swapped[0] = "goodbye"
    assert arr[0] == "hello"

    res = arr.byteswap(inplace=True)
    assert res is arr
    assert_array_equal(res, ["hello", "world"])

    arr.flags.writeable = False
    with pytest.raises(ValueError, match="array to be byte-swapped"):
        arr.byteswap(inplace=True)


def test_place(dtype):
    # stringdtype has no legacy copyswap arrfunc, so np.place copies the
    # values through its cast-machinery fallback
    arr = np.array(["hello", "world", "a", "b" * 100], dtype=dtype)
    np.place(arr, [True, False, True, True], ["x", "y" * 100, "z"])
    expected = np.array(["x", "world", "y" * 100, "z"], dtype=dtype)
    assert_array_equal(arr, expected)

    # values aliasing the destination array must be handled safely; the
    # string_to_string cast relies on NpyString_share_memory recognizing
    # that a packed string shares memory with itself
    np.place(arr, [True, True, True, True], arr)
    assert_array_equal(arr, expected)


def test_flat_set_aliased(dtype):
    # flat assignment copies element by element through the same cast
    # fallback as np.place and, when the value aliases the destination,
    # also relies on NpyString_share_memory recognizing identical strings
    arr = np.array(["hello", "world", "b" * 100], dtype=dtype)
    expected = arr.copy()
    arr.flat = arr
    assert_array_equal(arr, expected)

    # broadcasting a view of the array over itself mixes identical
    # elements with real same-allocator copies
    arr.flat = arr[:1]
    assert_array_equal(arr, ["hello"] * 3)

    # The identical-pointer case also matters for null strings, which do not
    # have a string buffer for the general sharing check to compare.
    if dtype._has_na:
        missing = np.array([dtype.na_object], dtype=dtype)
        missing.flat = missing
        assert missing[0] is dtype.na_object
        np.place(missing, [True], missing)
        assert missing[0] is dtype.na_object


def test_create_with_copy_none(string_list):
    arr = np.array(string_list, dtype=StringDType())
    # create another stringdtype array with an arena that has a different
    # in-memory layout than the first array
    arr_rev = np.array(string_list[::-1], dtype=StringDType())

    # this should create a copy and the resulting array
    # shouldn't share an allocator or arena with arr_rev, despite
    # explicitly passing arr_rev.dtype
    arr_copy = np.array(arr, copy=None, dtype=arr_rev.dtype)
    np.testing.assert_array_equal(arr, arr_copy)
    assert arr_copy.base is None

    with pytest.raises(ValueError, match="Unable to avoid copy"):
        np.array(arr, copy=False, dtype=arr_rev.dtype)

    # because we're using arr's dtype instance, the view is safe
    arr_view = np.array(arr, copy=None, dtype=arr.dtype)
    np.testing.assert_array_equal(arr, arr)
    np.testing.assert_array_equal(arr_view[::-1], arr_rev)
    assert arr_view is arr


def test_astype_copy_false():
    orig_dt = StringDType()
    arr = np.array(["hello", "world"], dtype=StringDType())
    assert not arr.astype(StringDType(coerce=False), copy=False).dtype.coerce

    assert arr.astype(orig_dt, copy=False).dtype is orig_dt

@pytest.mark.parametrize(
    "strings",
    [
        ["left", "right", "leftovers", "righty", "up", "down"],
        ["🤣🤣", "🤣", "📵", "😰"],
        ["🚜", "🙃", "😾"],
        ["😹", "🚠", "🚌"],
        ["A¢☃€ 😊", " A☃€¢😊", "☃€😊 A¢", "😊☃A¢ €"],
    ],
)
def test_argmax(strings):
    """Test that argmax/argmin matches what python calculates."""
    arr = np.array(strings, dtype="T")
    assert np.argmax(arr) == strings.index(max(strings))
    assert np.argmin(arr) == strings.index(min(strings))


@pytest.mark.parametrize("method", [np.argmax, np.argmin])
def test_argmin_argmax_error_stops_iteration(method):
    arr = np.array([[None, "a"], ["a", "b"]], dtype=StringDType(na_object=None))
    out = np.full(2, -1, dtype=np.intp)
    with pytest.raises(ValueError):
        method(arr, axis=1, out=out)
    # The error in the first row must leave the second row's output untouched.
    assert out[1] == -1


@pytest.mark.parametrize(
    "arrfunc,expected",
    [
        [np.sort, None],
        [np.nonzero, (np.array([], dtype=np.int_),)],
        [np.argmax, 0],
        [np.argmin, 0],
    ],
)
def test_arrfuncs_zeros(arrfunc, expected):
    arr = np.zeros(10, dtype="T")
    result = arrfunc(arr)
    if expected is None:
        expected = arr
    assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize(
    ("strings", "cast_answer", "any_answer", "all_answer"),
    [
        [["False", "0"], [True, True], True, True],
        [["", ""], [False, False], False, False],
        [["hello", ""], [True, False], True, False],
        [["", "world"], [False, True], True, False],
    ],
)
def test_cast_to_bool(strings, cast_answer, any_answer, all_answer):
    sarr = np.array(strings, dtype="T")
    assert_array_equal(sarr.astype("bool"), cast_answer)
    with pytest.raises(TypeError, match="same_kind"):
        np.copyto(np.empty(sarr.shape, dtype=bool), sarr)

    assert np.any(sarr) == any_answer
    assert np.all(sarr) == all_answer


@pytest.mark.parametrize(
    ("strings", "cast_answer"),
    [
        [[True, True], ["True", "True"]],
        [[False, False], ["False", "False"]],
        [[True, False], ["True", "False"]],
        [[False, True], ["False", "True"]],
    ],
)
def test_cast_from_bool(strings, cast_answer):
    barr = np.array(strings, dtype=bool)
    assert_array_equal(barr.astype("T", casting="safe"),
                       np.array(cast_answer, dtype="T"))


@pytest.mark.parametrize("bitsize", [8, 16, 32, 64])
@pytest.mark.parametrize("signed", [True, False])
def test_sized_integer_casts(bitsize, signed):
    idtype = f"int{bitsize}"
    if signed:
        inp = [-(2**p - 1) for p in reversed(range(bitsize - 1))]
        inp += [2**p - 1 for p in range(1, bitsize - 1)]
    else:
        idtype = "u" + idtype
        inp = [2**p - 1 for p in range(bitsize)]
    ainp = np.array(inp, dtype=idtype)
    assert_array_equal(ainp, ainp.astype("T").astype(idtype))

    # safe casting works
    ainp.astype("T", casting="safe")

    with pytest.raises(TypeError):
        ainp.astype("T").astype(idtype, casting="safe")

    oob = [str(2**bitsize), str(-(2**bitsize))]
    with pytest.raises(OverflowError):
        np.array(oob, dtype="T").astype(idtype)

    with pytest.raises(ValueError):
        np.array(["1", np.nan, "3"],
                 dtype=StringDType(na_object=np.nan)).astype(idtype)


@pytest.mark.parametrize("bitsize", [8, 16, 32, 64])
@pytest.mark.parametrize("signed", [True, False])
def test_integer_cast_overflow_preserves_output(bitsize, signed):
    idtype = f"{'int' if signed else 'uint'}{bitsize}"
    for string_dtype in ["T", "U"]:
        out = np.array([5], dtype=idtype)
        with pytest.raises(OverflowError):
            out[...] = np.array([str(2**bitsize)], dtype=string_dtype)
        assert_array_equal(out, [5])


@pytest.mark.parametrize("typename", ["byte", "short", "int", "longlong"])
@pytest.mark.parametrize("signed", ["", "u"])
def test_unsized_integer_casts(typename, signed):
    idtype = f"{signed}{typename}"

    inp = [1, 2, 3, 4]
    ainp = np.array(inp, dtype=idtype)
    assert_array_equal(ainp, ainp.astype("T").astype(idtype))


@pytest.mark.parametrize(
    "typename",
    [
        pytest.param(
            "longdouble",
            marks=pytest.mark.xfail(
                np.dtypes.LongDoubleDType() != np.dtypes.Float64DType(),
                reason="numpy lacks an ld2a implementation",
                strict=True,
            ),
        ),
        "float64",
        "float32",
        "float16",
    ],
)
def test_float_casts(typename):
    inp = [1.1, 2.8, -3.2, 2.7e4]
    ainp = np.array(inp, dtype=typename)
    assert_array_equal(ainp, ainp.astype("T").astype(typename))

    inp = [0.1]
    sres = np.array(inp, dtype=typename).astype("T")
    res = sres.astype(typename)
    assert_array_equal(np.array(inp, dtype=typename), res)
    assert sres[0] == "0.1"

    if typename == "longdouble":
        # let's not worry about platform-dependent rounding of longdouble
        return

    fi = np.finfo(typename)

    inp = [1e-324, fi.smallest_subnormal, -1e-324, -fi.smallest_subnormal]
    eres = [0, fi.smallest_subnormal, -0, -fi.smallest_subnormal]
    res = np.array(inp, dtype=typename).astype("T").astype(typename)
    assert_array_equal(eres, res)

    inp = [2e308, fi.max, -2e308, fi.min]
    eres = [np.inf, fi.max, -np.inf, fi.min]
    res = np.array(inp, dtype=typename).astype("T").astype(typename)
    assert_array_equal(eres, res)


def test_float_nan_cast_na_object():
    # gh-28157
    dt = np.dtypes.StringDType(na_object=np.nan)
    arr1 = np.full((1,), fill_value=np.nan, dtype=dt)
    arr2 = np.full_like(arr1, fill_value=np.nan)

    assert arr1.item() is np.nan
    assert arr2.item() is np.nan

    inp = [1.2, 2.3, np.nan]
    arr = np.array(inp).astype(dt)
    assert arr[2] is np.nan
    assert arr[0] == '1.2'


def test_string_to_bytes_invalid_ascii_error():
    # The cast builds this UnicodeEncodeError only after releasing the allocator
    # lock and copying the offending bytes out of the arena; check the reported
    # character and position survive that.
    arr = np.array(["abc", "café", "xy"], dtype="T")
    with pytest.raises(UnicodeEncodeError) as excinfo:
        arr.astype("S10")
    exc = excinfo.value
    assert exc.encoding == "ascii"
    assert exc.object == "café"
    assert exc.start == 3
    assert exc.end == 4
    assert exc.reason == "ordinal not in range(128)"
    assert_array_equal(
        np.array(["abc", "xy"], dtype="T").astype("S3"),
        np.array([b"abc", b"xy"], dtype="S3"),
    )


@pytest.mark.parametrize("typename", ["float16", "float32", "float64",
                                      "longdouble"])
def test_float_to_string_nan_na_consistent(typename, nan_like_na_object):
    dt = StringDType(na_object=nan_like_na_object)
    arr = np.array([1.5, np.nan, -2.0], dtype=typename).astype(dt)
    assert arr[0] == "1.5"
    assert arr[2] == "-2.0"
    assert arr[1] is nan_like_na_object


@pytest.mark.parametrize("typename", ["complex64", "complex128", "clongdouble"])
def test_cfloat_to_string_nan_na(typename, nan_like_na_object):
    # a complex value with any NaN component is missing (np.isnan semantics)
    dt = StringDType(na_object=nan_like_na_object)

    for val in (complex(np.nan, 0.0), complex(np.nan, 2.0),
                complex(0.0, np.nan), complex(2.0, np.nan),
                complex(np.nan, np.nan)):
        arr = np.array([val], dtype=typename).astype(dt)
        assert arr[0] is nan_like_na_object

    # no NaN component (even inf): stringified
    arr = np.array([1.5 + 2j, complex(np.inf, 1)], dtype=typename).astype(dt)
    assert arr[0] == "(1.5+2j)"
    assert arr[1] == "(inf+1j)"


def test_string_to_bytes_error_in_buffered_ufunc():
    arr = np.full(2 * np.getbufsize(), "é", dtype="T")
    with pytest.raises(UnicodeEncodeError):
        np.add(arr, arr, out=np.empty(arr.shape, dtype="S4"))


def test_cfloat_to_string_nan_na_strided_field_view(nan_like_na_object):
    # the field view's byte stride is aligned but not a multiple of the
    # itemsize; the NaN check and the value read must step in bytes
    rec = np.zeros(3, dtype=[("c", "c16"), ("pad", "f8")])
    rec["c"] = [1 + 2j, complex(np.nan, 4.0), 5 + 6j]
    dt = StringDType(na_object=nan_like_na_object)
    res = rec["c"].astype(dt)
    assert res[0] == "(1+2j)"
    assert res[1] is nan_like_na_object
    assert res[2] == "(5+6j)"


@pytest.mark.parametrize("typename", ["float16", "float32", "float64",
                                      "complex64", "complex128"])
def test_float_to_string_nan_na_non_native_byteorder(typename,
                                                     nan_like_na_object):
    dt = StringDType(na_object=nan_like_na_object)
    arr = np.array([1.5, np.nan, -2.0], dtype=typename)
    expected = arr.astype(dt)
    res = arr.astype(arr.dtype.newbyteorder("S")).astype(dt)
    assert res[0] == expected[0]
    assert res[1] is nan_like_na_object
    assert res[2] == expected[2]

    # the bytes of a native NaN are a finite subnormal in the other byte
    # order, so they must not be mistaken for a NaN
    finite = arr[1:2].view(arr.dtype.newbyteorder("S"))
    assert not np.isnan(finite[0])
    res = finite.astype(dt)
    assert isinstance(res[0], str)
    assert res[0] == str(finite[0])


NON_NATIVE_BYTEORDER_CASES = [
    ("i4", [1, -2, 300]),
    ("u2", [1, 2, 300]),
    ("f2", [1.5, -2.0]),
    ("f8", [1.5, -2.0]),
    ("c16", [1.5 + 2j]),
    ("M8[s]", ["2020-01-01", "NaT"]),
    ("m8[s]", [5, "NaT"]),
    ("U3", ["abc", "d"]),
]


@pytest.mark.parametrize("dtype, values", NON_NATIVE_BYTEORDER_CASES)
def test_non_native_byteorder_to_string(dtype, values):
    native = np.array(values, dtype=dtype)
    swapped = native.astype(native.dtype.newbyteorder("S"))
    assert_array_equal(swapped.astype(StringDType()),
                       native.astype(StringDType()))


@pytest.mark.parametrize("dtype, values", NON_NATIVE_BYTEORDER_CASES)
def test_string_to_non_native_byteorder(dtype, values):
    native = np.array(values, dtype=dtype)
    swapped_dtype = native.dtype.newbyteorder("S")
    res = native.astype(StringDType()).astype(swapped_dtype)
    assert res.dtype == swapped_dtype
    assert_array_equal(res, native)


@pytest.mark.parametrize("typename", ["float16", "float32", "float64",
                                      "longdouble"])
def test_setitem_nan_na_matches_float_cast(typename, nan_like_na_object):
    dt = StringDType(na_object=nan_like_na_object)
    nan_scalar = np.dtype(typename).type("nan")

    arr = np.empty(4, dtype=dt)
    arr[0] = nan_scalar
    arr[1] = float("nan")
    arr[2] = np.nan
    arr[3] = np.dtype(typename).type("1.5")
    assert arr[0] is nan_like_na_object
    assert arr[1] is nan_like_na_object
    assert arr[2] is nan_like_na_object
    assert arr[3] == "1.5"

    cast = np.array([nan_scalar, float("nan"), np.nan, 1.5], dtype=typename).astype(dt)
    assert cast[0] is nan_like_na_object
    assert cast[1] is nan_like_na_object
    assert cast[2] is nan_like_na_object
    assert cast[3] == arr[3]


@pytest.mark.parametrize("typename", ["complex64", "complex128", "clongdouble"])
def test_setitem_cfloat_nan(typename, nan_like_na_object):
    # setitem agrees with the cast, for numpy scalars and Python complex
    dt = StringDType(na_object=nan_like_na_object)
    arr = np.empty(1, dtype=dt)

    for val in (complex(np.nan, 0.0), complex(np.nan, 2.0),
                complex(0.0, np.nan), complex(2.0, np.nan),
                complex(np.nan, np.nan)):
        arr[0] = np.dtype(typename).type(val)
        assert arr[0] is nan_like_na_object
        arr[0] = val
        assert arr[0] is nan_like_na_object

    arr[0] = np.dtype(typename).type(1.5 + 2j)
    assert arr[0] == "(1.5+2j)"


@pytest.mark.parametrize("dt", [StringDType(), StringDType(na_object="missing")],
                         ids=["no-na", "string-na"])
def test_nan_is_not_missing_without_nan_like_na(dt):
    arr = np.array([np.nan, 1.5], dtype="float32").astype(dt)
    assert arr[0] == "nan"
    assert arr[1] == "1.5"
    arr = np.array([complex(np.nan, 2.0), complex(0.0, np.nan)],
                   dtype="complex128").astype(dt)
    assert arr[0] == "(nan+2j)"
    assert arr[1] == "nanj"
    arr = np.empty(2, dtype=dt)
    arr[0] = np.float32("nan")
    arr[1] = np.complex128(complex(np.nan, 2.0))
    assert arr[0] == "nan"
    assert arr[1] == "(nan+2j)"


@pytest.mark.parametrize("typename", ["float16", "float32", "float64",
                                      "longdouble", "complex64", "complex128",
                                      "clongdouble"])
def test_string_na_to_numeric_is_nan(typename, nan_like_na_object):
    dt = StringDType(na_object=nan_like_na_object)
    out = np.array(["1.5", nan_like_na_object], dtype=dt).astype(typename)
    assert out[0] == np.dtype(typename).type("1.5")
    assert np.isnan(out[1])


@pytest.mark.parametrize(
    "order",
    # complex -> string -> float can't round-trip (a complex stringifies to
    # "(1.5+0j)", not a valid float literal), so those orderings are omitted
    [o for o in itertools.permutations(["complex128", "float64", "string"])
     if ("complex128", "string") not in zip(o, o[1:])],
    ids="->".join)
def test_roundtrip_float_through_complex_and_string(order, nan_like_na_object):
    # bracketing the trip with float64 normalizes the string form of a complex
    # value ("(1.5+0j)" vs "1.5") so the values come back unchanged
    dt = StringDType(na_object=nan_like_na_object)
    specs = {"complex128": "complex128", "float64": "float64", "string": dt}
    original = np.array([1.5, np.nan, -2.0, 0.0], dtype="float64")

    arr = original
    # each order does complex -> real exactly once, which warns
    with pytest.warns(ComplexWarning):
        for name in (*order, "float64"):
            arr = arr.astype(specs[name])
    assert_array_equal(arr, original)


def test_void_to_string_invalid_utf8_error():
    varr = np.array([b"\xff\xff\xff\xff"], dtype="V4")
    with pytest.raises(UnicodeDecodeError) as excinfo:
        varr.astype("T")
    exc = excinfo.value
    assert exc.encoding == "utf-8"
    assert exc.object == b"\xff\xff\xff\xff"
    assert exc.start == 0


class TestFixedWidthCastSafety:
    def test_fixed_width_to_stringdtype_is_safe(self):
        for source in ["S10", "U10"]:
            assert np.can_cast(source, "T", casting="safe")
            assert np.can_cast(source, "T", casting="same_kind")
            assert not np.can_cast(source, "T", casting="no")
            assert not np.can_cast(source, "T", casting="equiv")

    def test_stringdtype_to_fixed_width_is_same_kind(self):
        for target in ["S5", "U5", "S", "U"]:
            assert not np.can_cast("T", target, casting="safe")
            assert np.can_cast("T", target, casting="same_kind")
            assert np.can_cast("T", target, casting="unsafe")

    def test_void_cast_safety(self):
        assert not np.can_cast("T", "V5", casting="same_kind")
        assert np.can_cast("T", "V5", casting="unsafe")
        assert not np.can_cast("T", "V", casting="unsafe")
        assert np.can_cast("V5", "T", casting="same_kind")
        for dt in (np.dtype("i4,i4"), np.dtype(("i4", 2))):
            assert not np.can_cast("T", dt, casting="unsafe")
            assert not np.can_cast(dt, "T", casting="unsafe")

    def test_unicode_surrogate_runtime_error(self):
        arr = np.array(["\ud800"], dtype="U1")
        assert np.can_cast(arr.dtype, "T", casting="safe")
        with pytest.raises(TypeError, match="Invalid unicode code point"):
            arr.astype("T")
        big = np.full(2 * np.getbufsize(), "\ud800", dtype="U1")
        with pytest.raises(TypeError, match="Invalid unicode code point"):
            np.add(big, np.array("", dtype="T"))

    def test_bytes_to_stringdtype_valid_utf8(self):
        barr = np.array(["café".encode(), "😊".encode()], dtype="S5")
        assert_array_equal(
            barr.astype("T"),
            np.array(["café", "😊"], dtype="T"),
        )

    @pytest.mark.parametrize("kind", ["S", "V"])
    @pytest.mark.parametrize(
        "bad,reason",
        [
            (b"a\xffb", "invalid start byte"),
            # 0xc3 starts a two-byte sequence the itemsize truncates
            (b"a\xc3", "unexpected end of data"),
        ],
    )
    def test_invalid_utf8_error(self, kind, bad, reason):
        arr = np.array([bad], dtype=f"{kind}{len(bad)}")
        with pytest.raises(UnicodeDecodeError) as excinfo:
            arr.astype("T")
        exc = excinfo.value
        assert exc.encoding == "utf-8"
        assert exc.object == bad
        assert (exc.start, exc.end, exc.reason) == (1, 2, reason)


@pytest.mark.parametrize(
    "typename",
    [
        "csingle",
        "cdouble",
        pytest.param(
            "clongdouble",
            marks=pytest.mark.xfail(
                np.dtypes.CLongDoubleDType() != np.dtypes.Complex128DType(),
                reason="numpy lacks an ld2a implementation",
                strict=True,
            ),
        ),
    ],
)
def test_cfloat_casts(typename):
    inp = [1.1 + 1.1j, 2.8 + 2.8j, -3.2 - 3.2j, 2.7e4 + 2.7e4j]
    ainp = np.array(inp, dtype=typename)
    assert_array_equal(ainp, ainp.astype("T").astype(typename))

    inp = [0.1 + 0.1j]
    sres = np.array(inp, dtype=typename).astype("T")
    res = sres.astype(typename)
    assert_array_equal(np.array(inp, dtype=typename), res)
    assert sres[0] == "(0.1+0.1j)"


@pytest.mark.parametrize("typename", ["csingle", "cdouble", "clongdouble"])
def test_string_to_cfloat_cast_distinct_components(typename):
    inp = np.array(
        ["1.25+0.5j", "2.75-3.5j", "-3.125+4.25j", "27000-8j"],
        dtype="T",
    )
    expected = np.array(
        [1.25 + 0.5j, 2.75 - 3.5j, -3.125 + 4.25j, 2.7e4 - 8j],
        dtype=typename,
    )
    assert_array_equal(inp.astype(typename), expected)


def test_cast_structured_field_view_strides():
    # the numeric cast loops used to truncate byte strides that are not a
    # multiple of the itemsize, like a complex128 field view of 24-byte records
    rec = np.zeros(3, dtype=[("c", "c16"), ("f", "f8")])
    rec["c"] = [1 + 1j, 2 + 2j, 3 + 3j]
    rec["f"] = [10.0, 20.0, 30.0]

    assert_array_equal(
        rec["c"].astype("T"),
        np.array(["(1+1j)", "(2+2j)", "(3+3j)"], dtype="T"),
    )

    rec["c"] = np.array(["4+4j", "5+5j", "6-6j"], dtype="T")
    assert_array_equal(rec["c"], np.array([4 + 4j, 5 + 5j, 6 - 6j]))
    assert_array_equal(rec["f"], np.array([10.0, 20.0, 30.0]))

    # the f8 loops only see a mismatched stride on 32-bit architectures,
    # where 8-byte types have 4-byte alignment
    rec2 = np.zeros(3, dtype=[("v", "f8"), ("pad", "u4")])
    rec2["v"] = [1.5, 2.5, 3.5]
    assert_array_equal(
        rec2["v"].astype("T"),
        np.array(["1.5", "2.5", "3.5"], dtype="T"),
    )
    rec2["v"] = np.array(["4.5", "5.5", "6.5"], dtype="T")
    assert_array_equal(rec2["v"], np.array([4.5, 5.5, 6.5]))
    assert_array_equal(rec2["pad"], np.zeros(3, dtype="u4"))

    # likewise the 8-byte datetime/timedelta loops only see a mismatched
    # stride on 32-bit architectures
    rec3 = np.zeros(3, dtype=[("t", "M8[D]"), ("td", "m8[s]"), ("pad", "u4")])
    rec3["t"] = np.array(["2010-01-01", "NaT", "2015-02-03"], dtype="M8[D]")
    rec3["td"] = np.array([12, "NaT", -34], dtype="m8[s]")
    assert_array_equal(rec3["t"].astype("T"),
                       np.array(["2010-01-01", "NaT", "2015-02-03"], dtype="T"))
    assert_array_equal(rec3["td"].astype("T"),
                       np.array(["12", "NaT", "-34"], dtype="T"))
    rec3["t"] = np.array(["1993-06-05", "NaT", "2038-01-19"], dtype="T")
    rec3["td"] = np.array(["-56", "NaT", "78"], dtype="T")
    assert_array_equal(rec3["t"],
                       np.array(["1993-06-05", "NaT", "2038-01-19"], dtype="M8[D]"))
    assert_array_equal(rec3["td"], np.array([-56, "NaT", 78], dtype="m8[s]"))

def test_take(string_list):
    sarr = np.array(string_list, dtype="T")
    res = sarr.take(np.arange(len(string_list)))
    assert_array_equal(sarr, res)

    # make sure it also works for out
    out = np.empty(len(string_list), dtype="T")
    out[0] = "hello"
    res = sarr.take(np.arange(len(string_list)), out=out)
    assert res is out
    assert_array_equal(sarr, res)


@pytest.mark.parametrize("use_out", [True, False])
@pytest.mark.parametrize(
    "ufunc_name,func",
    [
        ("min", min),
        ("max", max),
    ],
)
def test_ufuncs_minmax(string_list, ufunc_name, func, use_out):
    """Test that the min/max ufuncs match Python builtin min/max behavior."""
    arr = np.array(string_list, dtype="T")
    uarr = np.array(string_list, dtype=str)
    res = np.array(func(string_list), dtype="T")
    assert_array_equal(getattr(arr, ufunc_name)(), res)

    ufunc = getattr(np, ufunc_name + "imum")

    if use_out:
        res = ufunc(arr, arr, out=arr)
    else:
        res = ufunc(arr, arr)

    assert_array_equal(uarr, res)
    assert_array_equal(getattr(arr, ufunc_name)(), func(string_list))


def test_max_regression():
    arr = np.array(['y', 'y', 'z'], dtype="T")
    assert arr.max() == 'z'


@pytest.mark.parametrize("use_out", [True, False])
@pytest.mark.parametrize(
    "other_strings",
    [
        ["abc", "def" * 500, "ghi" * 16, "🤣" * 100, "📵", "😰"],
        ["🚜", "🙃", "😾", "😹", "🚠", "🚌"],
        ["🥦", "¨", "⨯", "∰ ", "⨌ ", "⎶ "],
    ],
)
def test_ufunc_add(dtype, string_list, other_strings, use_out):
    arr1 = np.array(string_list, dtype=dtype)
    arr2 = np.array(other_strings, dtype=dtype)
    result = np.array([a + b for a, b in zip(arr1, arr2)], dtype=dtype)

    if use_out:
        res = np.add(arr1, arr2, out=arr1)
    else:
        res = np.add(arr1, arr2)

    assert_array_equal(res, result)

    if not dtype._has_na:
        return

    is_nan = dtype._has_nan_na
    is_str = dtype._has_string_na

    arr1 = np.array([dtype.na_object] + string_list, dtype=dtype)
    arr2 = np.array(other_strings + [dtype.na_object], dtype=dtype)

    if is_nan or is_str:
        res = np.add(arr1, arr2)
        assert_array_equal(res[1:-1], arr1[1:-1] + arr2[1:-1])
        if not is_str:
            assert res[0] is dtype.na_object and res[-1] is dtype.na_object
        else:
            assert res[0] == dtype.na_object + arr2[0]
            assert res[-1] == arr1[-1] + dtype.na_object
    else:
        with pytest.raises(ValueError):
            np.add(arr1, arr2)


def test_ufunc_add_reduce(dtype):
    values = ["a", "this is a long string", "c"]
    arr = np.array(values, dtype=dtype)
    out = np.empty((), dtype=dtype)

    expected = np.array("".join(values), dtype=dtype)
    assert_array_equal(np.add.reduce(arr), expected)

    np.add.reduce(arr, out=out)
    assert_array_equal(out, expected)

    assert_array_equal(np.add.reduce(arr[:0]), np.array("", dtype=dtype))
    assert_array_equal(np.add.reduce(arr, where=[True, False, True]),
                       np.array("ac", dtype=dtype))


def test_add_promoter(string_list):
    arr = np.array(string_list, dtype=StringDType())
    lresult = np.array(["hello" + s for s in string_list], dtype=StringDType())
    rresult = np.array([s + "hello" for s in string_list], dtype=StringDType())

    for op in ["hello", np.str_("hello"), np.array(["hello"])]:
        assert_array_equal(op + arr, lresult)
        assert_array_equal(arr + op, rresult)

    # The promoter should be able to handle things if users pass `dtype=`
    res = np.add("hello", string_list, dtype=StringDType)
    assert res.dtype == StringDType()

    # The promoter should not kick in if users override the input,
    # which means arr is cast, this fails because of the unknown length.
    with pytest.raises(TypeError, match="cannot cast dtype"):
        np.add(arr, "add", signature=("U", "U", None), casting="unsafe")

    # But it must simply reject the following:
    with pytest.raises(TypeError, match=".*did not contain a loop"):
        np.add(arr, "add", signature=(None, "U", None))

    with pytest.raises(TypeError, match=".*did not contain a loop"):
        np.add("a", "b", signature=("U", "U", StringDType))


def test_add_no_legacy_promote_with_signature():
    # Possibly misplaced, but useful to test with string DType.  We check that
    # if there is clearly no loop found, a stray `dtype=` doesn't break things
    # Regression test for the bad error in gh-26735
    # (If legacy promotion is gone, this can be deleted...)
    with pytest.raises(TypeError, match=".*did not contain a loop"):
        np.add("3", 6, dtype=StringDType)


def test_add_promoter_reduce():
    # Exact TypeError could change, but ensure StringDtype doesn't match
    with pytest.raises(TypeError, match="the resolved dtypes are not"):
        np.add.reduce(np.array(["a", "b"], dtype="U"))

    # On the other hand, using `dtype=T` in the *ufunc* should work.
    np.add.reduce(np.array(["a", "b"], dtype="U"), dtype=np.dtypes.StringDType)


def test_multiply_reduce():
    # At the time of writing (NumPy 2.0) this is very limited (and rather
    # ridiculous anyway).  But it works and actually makes some sense...
    # (NumPy does not allow non-scalar initial values)
    repeats = np.array([2, 3, 4])
    val = "school-🚌"
    res = np.multiply.reduce(repeats, initial=val, dtype=np.dtypes.StringDType)
    assert res == val * np.prod(repeats)


def test_multiply_two_string_raises():
    arr = np.array(["hello", "world"], dtype="T")
    with pytest.raises(np._core._exceptions._UFuncNoLoopError):
        np.multiply(arr, arr)


def test_multiply_nonpositive_factor_or_empty():
    # a non-positive factor or an empty input yields an empty string
    dt = StringDType()
    for factor in (0, -1, -100):
        assert (np.array(["ab", ""], dtype=dt) * factor).tolist() == ["", ""]
    assert (np.array([""], dtype=dt) * np.uint64(2**63)).tolist() == [""]
    with pytest.raises(OverflowError):
        np.array(["ab"], dtype=dt) * np.uint64(2**63)


@pytest.mark.parametrize("use_out", [True, False])
@pytest.mark.parametrize("other", [2, [2, 1, 3, 4, 1, 3]])
@pytest.mark.parametrize(
    "other_dtype",
    [
        None,
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "short",
        "int",
        "intp",
        "long",
        "longlong",
        "ushort",
        "uint",
        "uintp",
        "ulong",
        "ulonglong",
    ],
)
def test_ufunc_multiply(dtype, string_list, other, other_dtype, use_out):
    """Test the two-argument ufuncs match python builtin behavior."""
    arr = np.array(string_list, dtype=dtype)
    if other_dtype is not None:
        other_dtype = np.dtype(other_dtype)
    try:
        len(other)
        result = [s * o for s, o in zip(string_list, other)]
        other = np.array(other)
        if other_dtype is not None:
            other = other.astype(other_dtype)
    except TypeError:
        if other_dtype is not None:
            other = other_dtype.type(other)
        result = [s * other for s in string_list]

    if use_out:
        arr_cache = arr.copy()
        lres = np.multiply(arr, other, out=arr)
        assert_array_equal(lres, result)
        arr[:] = arr_cache
        assert lres is arr
        arr *= other
        assert_array_equal(arr, result)
        arr[:] = arr_cache
        rres = np.multiply(other, arr, out=arr)
        assert rres is arr
        assert_array_equal(rres, result)
    else:
        lres = arr * other
        assert_array_equal(lres, result)
        rres = other * arr
        assert_array_equal(rres, result)

    if not dtype._has_na:
        return

    is_nan = dtype._has_nan_na
    is_str = dtype._has_string_na

    arr = np.array(string_list + [dtype.na_object], dtype=dtype)

    try:
        len(other)
        other = np.append(other, [3])
        if other_dtype is not None:
            other = other.astype(other_dtype)
    except TypeError:
        pass

    if is_nan or is_str:
        for res in [arr * other, other * arr]:
            assert_array_equal(res[:-1], result)
            if not is_str:
                assert res[-1] is dtype.na_object
            else:
                try:
                    assert res[-1] == dtype.na_object * other[-1]
                except (IndexError, TypeError):
                    assert res[-1] == dtype.na_object * other
    else:
        with pytest.raises(TypeError):
            arr * other
        with pytest.raises(TypeError):
            other * arr


def test_findlike_promoters():
    r = "Wally"
    l = "Where's Wally?"
    s = np.int32(3)
    e = np.int8(13)
    for dtypes in [("T", "U"), ("U", "T")]:
        for function, answer in [
            (np.strings.index, 8),
            (np.strings.endswith, True),
        ]:
            assert answer == function(
                np.array(l, dtype=dtypes[0]), np.array(r, dtype=dtypes[1]), s, e
            )


def test_strip_promoter():
    arg = ["Hello!!!!", "Hello??!!"]
    strip_char = "!"
    answer = ["Hello", "Hello??"]
    for dtypes in [("T", "U"), ("U", "T")]:
        result = np.strings.strip(
            np.array(arg, dtype=dtypes[0]),
            np.array(strip_char, dtype=dtypes[1])
        )
        assert_array_equal(result, answer)
        assert result.dtype.char == "T"


def test_replace_promoter():
    arg = ["Hello, planet!", "planet, Hello!"]
    old = "planet"
    new = "world"
    answer = ["Hello, world!", "world, Hello!"]
    for dtypes in itertools.product("TU", repeat=3):
        if dtypes == ("U", "U", "U"):
            continue
        answer_arr = np.strings.replace(
            np.array(arg, dtype=dtypes[0]),
            np.array(old, dtype=dtypes[1]),
            np.array(new, dtype=dtypes[2]),
        )
        assert_array_equal(answer_arr, answer)
        assert answer_arr.dtype.char == "T"


@pytest.mark.parametrize("operand", [
    np.array(["b", "x"], dtype=object), None, 1])
def test_partition_replace_reject_non_string_operands(operand):
    a = np.array(["abc", "xbx"], dtype="T")
    for func, args in [
        (np.strings.partition, (operand,)),
        (np.strings.rpartition, (operand,)),
        (np.strings.replace, (operand, "x")),
        (np.strings.replace, ("b", operand)),
    ]:
        with pytest.raises(TypeError, match="Convert it explicitly"):
            func(a, *args)


def test_center_promoter():
    arg = ["Hello", "planet!"]
    fillchar = "/"
    for dtypes in [("T", "U"), ("U", "T")]:
        answer = np.strings.center(
            np.array(arg, dtype=dtypes[0]), 9, np.array(fillchar, dtype=dtypes[1])
        )
        assert_array_equal(answer, ["//Hello//", "/planet!/"])
        assert answer.dtype.char == "T"


def test_mod_output_follows_format_dtype():
    # Like Python %, the format supplies the string and the payload supplies
    # substitution values. NumPy uses the format dtype to store the result.
    dtype = StringDType(na_object=None, coerce=False)
    payload = np.array(["long payload"], dtype=StringDType(na_object="NA"))
    # Fixed-width output includes the trailing NUL when sizing the field.
    for fmt, expected in [("%s\0", "U13"), (np.array("%s", dtype=dtype), dtype)]:
        result = np.strings.mod(fmt, payload)
        assert_array_equal(result, np.array(["long payload"], dtype=expected),
                           strict=True)


DATETIME_INPUT = [
    np.datetime64("1923-04-14T12:43:12"),
    np.datetime64("1994-06-21T14:43:15"),
    np.datetime64("2001-10-15T04:10:32"),
    np.datetime64("NaT", "D"),
    np.datetime64("1995-11-25T16:02:16"),
    np.datetime64("2005-01-04T03:14:12"),
    np.datetime64("2041-12-03T14:05:03"),
]


TIMEDELTA_INPUT = [
    np.timedelta64(12358, "s"),
    np.timedelta64(23, "s"),
    np.timedelta64(74, "s"),
    np.timedelta64("NaT", "s"),
    np.timedelta64(23, "s"),
    np.timedelta64(73, "s"),
    np.timedelta64(7, "s"),
]


@pytest.mark.parametrize(
    "input_data, input_dtype",
    [
        (DATETIME_INPUT, "M8[s]"),
        (TIMEDELTA_INPUT, "m8[s]")
    ]
)
def test_datetime_timedelta_cast(dtype, input_data, input_dtype):

    a = np.array(input_data, dtype=input_dtype)

    has_na = dtype._has_na
    is_str = dtype._has_string_na

    if not has_na or is_str:
        a = np.delete(a, 3)

    sa = a.astype(dtype)
    ra = sa.astype(a.dtype)

    if has_na and not is_str:
        assert sa[3] is dtype.na_object
        assert np.isnat(ra[3])

    assert_array_equal(a, ra)

    if has_na and not is_str:
        # don't worry about comparing how NaT is converted
        sa = np.delete(sa, 3)
        a = np.delete(a, 3)

    if input_dtype.startswith("M"):
        assert_array_equal(sa, a.astype("U"))
    else:
        # The timedelta to unicode cast produces strings
        # that aren't round-trippable and we don't want to
        # reproduce that behavior in stringdtype
        assert_array_equal(sa, a.astype("int64").astype("U"))


def test_nat_casts():
    s = 'nat'
    all_nats = itertools.product(*zip(s.upper(), s.lower()))
    all_nats = list(map(''.join, all_nats))
    NaT_dt = np.datetime64('NaT', 'D')
    NaT_td = np.timedelta64('NaT', 's')
    for na_object in [np._NoValue, None, np.nan, 'nat', '']:
        # numpy treats empty string and all case combinations of 'nat' as NaT
        dtype = StringDType(na_object=na_object)
        arr = np.array([''] + all_nats, dtype=dtype)
        dt_array = arr.astype('M8[s]')
        td_array = arr.astype('m8[s]')
        assert_array_equal(dt_array, NaT_dt)
        assert_array_equal(td_array, NaT_td)

        if na_object is np._NoValue:
            output_object = 'NaT'
        else:
            output_object = na_object

        for arr in [dt_array, td_array]:
            assert_array_equal(
                arr.astype(dtype),
                np.array([output_object] * arr.size, dtype=dtype))


def test_nat_conversion():
    for nat in [np.datetime64("NaT", "s"), np.timedelta64("NaT", "s")]:
        with pytest.raises(ValueError, match="string coercion is disabled"):
            np.array(["a", nat], dtype=StringDType(coerce=False))


@pytest.mark.filterwarnings("ignore:no explicit representation of timezones")
def test_datetime_parse_error_bounded():
    bad_timestamps = [
        "not-a-date-but-long-enough",
        "2023-13-01T00:00:00",
        "2023-02-30T00:00:00",
        "2023-01-01T25:00:00",
        "2023-01-01T00:60:00",
        "2023-01-01T00:00:60",
        "2023-01-01T00:00+25:00",
        "2023-01-01T00:00+01:60",
    ]
    for bad in bad_timestamps:
        arr = np.array([bad, "2023-01-02T00:00:00"], dtype="T")
        for a in [arr, arr[:1]]:
            with pytest.raises(ValueError) as excinfo:
                a.astype("M8[s]")
            assert "2023-01-02" not in str(excinfo.value)


def _make_fixed_width_cast_args():
    return (np.array([f"{i:040d}" for i in range(1000)], dtype="T"),)


def _fixed_width_cast(arr):
    arr.astype("U40")


def test_fixed_width_cast_does_not_grow_arena():
    assert_memory_growth_below(
        _fixed_width_cast, limit=1024, make_args=_make_fixed_width_cast_args)


def test_unaligned_unicode_casts():
    strings = ["abc", "a string that is not stored inline"]
    unaligned = np.zeros(2, dtype=[("pad", "u1"), ("s", "U40")])["s"]
    assert not unaligned.flags.aligned
    unaligned[...] = np.array(strings, dtype="T")
    assert unaligned.tolist() == strings
    assert unaligned.astype("T").tolist() == strings


def test_growing_strings(dtype):
    # growing a string leads to a heap allocation, this tests to make sure
    # we do that bookkeeping correctly for all possible starting cases
    data = [
        "hello",  # a short string
        "abcdefghijklmnopqestuvwxyz",  # a medium heap-allocated string
        "hello" * 200,  # a long heap-allocated string
    ]

    arr = np.array(data, dtype=dtype)
    uarr = np.array(data, dtype=str)

    for _ in range(5):
        arr = arr + arr
        uarr = uarr + uarr

    assert_array_equal(arr, uarr)


def test_assign_medium_strings():
    # see gh-29261
    N = 9
    src = np.array(
        (
            ['0' * 256] * 3 + ['0' * 255] + ['0' * 256] + ['0' * 255] +
            ['0' * 256] * 2 + ['0' * 255]
        ), dtype='T')
    dst = np.array(
        (
            ['0' * 255] + ['0' * 256] * 2 + ['0' * 255] + ['0' * 256] +
            ['0' * 255] + [''] * 5
        ), dtype='T')

    dst[1:N + 1] = src
    assert_array_equal(dst[1:N + 1], src)


UFUNC_TEST_DATA = [
    "hello" * 10,
    "Ae¢☃€ 😊" * 20,
    "entry\nwith\nnewlines",
    "entry\twith\ttabs",
]


@pytest.fixture
def string_array(dtype):
    return np.array(UFUNC_TEST_DATA, dtype=dtype)


@pytest.fixture
def unicode_array():
    return np.array(UFUNC_TEST_DATA, dtype=np.str_)


NAN_PRESERVING_FUNCTIONS = [
    "capitalize",
    "expandtabs",
    "lower",
    "lstrip",
    "rstrip",
    "splitlines",
    "strip",
    "swapcase",
    "title",
    "upper",
]

BOOL_OUTPUT_FUNCTIONS = [
    "isalnum",
    "isalpha",
    "isdigit",
    "islower",
    "isspace",
    "istitle",
    "isupper",
    "isnumeric",
    "isdecimal",
]

UNARY_FUNCTIONS = [
    "str_len",
    "capitalize",
    "expandtabs",
    "isalnum",
    "isalpha",
    "isdigit",
    "islower",
    "isspace",
    "istitle",
    "isupper",
    "lower",
    "lstrip",
    "rstrip",
    "splitlines",
    "strip",
    "swapcase",
    "title",
    "upper",
    "isnumeric",
    "isdecimal",
    "isalnum",
    "islower",
    "istitle",
    "isupper",
]

UNIMPLEMENTED_VEC_STRING_FUNCTIONS = [
    "capitalize",
    "expandtabs",
    "lower",
    "splitlines",
    "swapcase",
    "title",
    "upper",
]

ONLY_IN_NP_CHAR = [
    "join",
    "split",
    "rsplit",
    "splitlines"
]


@pytest.mark.parametrize("function_name", UNARY_FUNCTIONS)
def test_unary(string_array, unicode_array, function_name):
    if function_name in ONLY_IN_NP_CHAR:
        func = getattr(np.char, function_name)
    else:
        func = getattr(np.strings, function_name)
    dtype = string_array.dtype
    sres = func(string_array)
    ures = func(unicode_array)
    if sres.dtype == StringDType():
        ures = ures.astype(StringDType())
    assert_array_equal(sres, ures)

    if not dtype._has_na:
        return

    is_nan = dtype._has_nan_na
    is_str = dtype._has_string_na
    na_arr = np.insert(string_array, 0, dtype.na_object)

    if function_name in UNIMPLEMENTED_VEC_STRING_FUNCTIONS:
        if not is_str:
            # to avoid these errors we'd need to add NA support to _vec_string
            with pytest.raises((ValueError, TypeError)):
                func(na_arr)
        elif function_name == "splitlines":
            assert func(na_arr)[0] == func(dtype.na_object)[()]
        else:
            assert func(na_arr)[0] == func(dtype.na_object)
        return
    if function_name == "str_len" and not is_str:
        # str_len always errors for any non-string null, even NA ones because
        # it has an integer result
        with pytest.raises(ValueError):
            func(na_arr)
        return
    if function_name in BOOL_OUTPUT_FUNCTIONS:
        if is_nan:
            assert func(na_arr)[0] is np.False_
        elif is_str:
            assert func(na_arr)[0] == func(dtype.na_object)
        else:
            with pytest.raises(ValueError):
                func(na_arr)
        return
    if not (is_nan or is_str):
        with pytest.raises(ValueError):
            func(na_arr)
        return
    res = func(na_arr)
    if is_nan and function_name in NAN_PRESERVING_FUNCTIONS:
        assert res[0] is dtype.na_object
    elif is_str:
        assert res[0] == func(dtype.na_object)


unicode_bug_fail = pytest.mark.xfail(
    reason="unicode output width is buggy", strict=True
)

# None means that the argument is a string array
BINARY_FUNCTIONS = [
    ("add", (None, None)),
    ("multiply", (None, 2)),
    ("mod", ("format: %s", None)),
    ("center", (None, 25)),
    ("count", (None, "A")),
    ("encode", (None, "UTF-8")),
    ("endswith", (None, "lo")),
    ("find", (None, "A")),
    ("index", (None, "e")),
    ("join", ("-", None)),
    ("ljust", (None, 12)),
    ("lstrip", (None, "A")),
    ("partition", (None, "A")),
    ("replace", (None, "A", "B")),
    ("rfind", (None, "A")),
    ("rindex", (None, "e")),
    ("rjust", (None, 12)),
    ("rsplit", (None, "A")),
    ("rstrip", (None, "A")),
    ("rpartition", (None, "A")),
    ("slice", (None, 1, 5)),
    ("split", (None, "A")),
    ("strip", (None, "A")),
    ("startswith", (None, "A")),
    ("translate", (None, {ord("A"): "B"})),
    ("zfill", (None, 12)),
]


def test_function_tables_cover_np_strings():
    names = {*UNARY_FUNCTIONS, *(name for name, _ in BINARY_FUNCTIONS),
             *(op.__name__ for op in comparison_operators)}
    # decode only accepts bytes
    assert set(np.strings.__all__) - names == {"decode"}


PASSES_THROUGH_NAN_NULLS = [
    "add",
    "center",
    "ljust",
    "multiply",
    "replace",
    "rjust",
    "strip",
    "lstrip",
    "rstrip",
    "replace",
    "zfill",
]

NULLS_ARE_FALSEY = [
    "startswith",
    "endswith",
]

NULLS_ALWAYS_ERROR = [
    "count",
    "find",
    "rfind",
]

SUPPORTS_NULLS = (
    PASSES_THROUGH_NAN_NULLS +
    NULLS_ARE_FALSEY +
    NULLS_ALWAYS_ERROR
)


def call_func(func, args, array, sanitize=True):
    if args == (None, None):
        return func(array, array)
    if args[0] is None:
        if sanitize:
            san_args = tuple(
                np.array(arg, dtype=array.dtype) if isinstance(arg, str) else
                arg for arg in args[1:]
            )
        else:
            san_args = args[1:]
        return func(array, *san_args)
    if args[1] is None:
        return func(args[0], array)
    # shouldn't ever happen
    assert 0


@pytest.mark.parametrize("function_name, args", BINARY_FUNCTIONS)
def test_binary(string_array, unicode_array, function_name, args):
    if function_name in ONLY_IN_NP_CHAR:
        func = getattr(np.char, function_name)
    else:
        func = getattr(np.strings, function_name)
    sres = call_func(func, args, string_array)
    ures = call_func(func, args, unicode_array, sanitize=False)
    if not isinstance(sres, tuple) and sres.dtype == StringDType():
        ures = ures.astype(StringDType())
    assert_array_equal(sres, ures)

    dtype = string_array.dtype
    if function_name not in SUPPORTS_NULLS or not dtype._has_na:
        return

    na_arr = np.insert(string_array, 0, dtype.na_object)
    is_nan = dtype._has_nan_na
    is_str = dtype._has_string_na
    should_error = not (is_nan or is_str)

    if (
        (function_name in NULLS_ALWAYS_ERROR and not is_str)
        or (function_name in PASSES_THROUGH_NAN_NULLS and should_error)
        or (function_name in NULLS_ARE_FALSEY and should_error)
    ):
        with pytest.raises((ValueError, TypeError)):
            call_func(func, args, na_arr)
        return

    res = call_func(func, args, na_arr)

    if is_str:
        assert res[0] == call_func(func, args, na_arr[:1])
    elif function_name in NULLS_ARE_FALSEY:
        assert res[0] is np.False_
    elif function_name in PASSES_THROUGH_NAN_NULLS:
        assert res[0] is dtype.na_object
    else:
        # shouldn't ever get here
        assert 0


# _vec_string calls a Python str method on each element, so it holds the string
# as Python objects (four bytes per character here), and case mapping reserves
# three codepoints per character
LARGE_STRING_KNOWN_ISSUES = {
    "capitalize", "encode", "lower", "mod", "swapcase", "title", "translate", "upper"
}
LARGE_STRING_FUNCTIONS = {
    name: args for name, args in [
        *((name, (None,)) for name in UNARY_FUNCTIONS),
        *BINARY_FUNCTIONS,
        *((op.__name__, (None, None)) for op in comparison_operators),
        # an empty pattern matches between every pair of characters, but with
        # count=1 the output only needs room for one insertion
        ("replace", (None, "", "prefix: ", 1)),
    ]
    if name not in ONLY_IN_NP_CHAR and name not in LARGE_STRING_KNOWN_ISSUES
}


def _large_string_args():
    arr = np.array([UFUNC_TEST_DATA[1] * 2**12], dtype="T")  # about 1.2 MiB
    return {name: (getattr(np.strings, name),
                   *(arr if arg is None else arg for arg in args))
            for name, args in LARGE_STRING_FUNCTIONS.items()}


def test_large_string_memory_limit():
    # run all string operations under a tight memory limit to check for large
    # temporary allocations
    run_with_memory_limit(operator.call, _large_string_args, 6 * 1024**2)


@pytest.mark.parametrize("function, expected", [
    (np.strings.find, [[2, -1], [1, -1]]),
    (np.strings.startswith, [[False, False], [True, False]])])
@pytest.mark.parametrize("start, stop", [
    (1, 4),
    (np.int8(1), np.int8(4)),
    (np.array([1, 1], dtype='u2'), np.array([4, 4], dtype='u2'))])
def test_non_default_start_stop(function, start, stop, expected):
    a = np.array([["--🐍--", "--🦜--"],
                  ["-🐍---", "-🦜---"]], "T")
    indx = function(a, "🐍", start, stop)
    assert_array_equal(indx, expected)


@pytest.mark.parametrize("count", [2, np.int8(2), np.array([2, 2], 'u2')])
def test_replace_non_default_repeat(count):
    a = np.array(["🐍--", "🦜-🦜-"], "T")
    result = np.strings.replace(a, "🦜-", "🦜†", count)
    assert_array_equal(result, np.array(["🐍--", "🦜†🦜†"], "T"))


@pytest.mark.parametrize("count", [-1, -2, -2**63])
def test_replace_negative_count_replaces_all(count):
    # any negative count means "replace all", matching str.replace
    arr = np.array(["aaa"], dtype="T")
    assert_array_equal(np.strings.replace(arr, "a", "X", count),
                       np.array(["XXX"], dtype="T"))


def test_trailing_null_is_not_padding():
    arr = np.array(["x\0", "\0", "x\0y\0", "abc"], dtype=StringDType())
    nul = np.array("\0", dtype=StringDType())

    assert_array_equal(np.strings.str_len(arr), [2, 1, 4, 3])
    assert_array_equal(np.strings.find(arr, nul), [1, 0, 1, -1])
    assert_array_equal(np.strings.rfind(arr, nul), [1, 0, 3, -1])
    assert_array_equal(np.strings.count(arr, nul), [1, 1, 2, 0])
    assert_array_equal(np.strings.endswith(arr, nul),
                       [True, True, True, False])
    assert_array_equal(np.strings.slice(arr, -1, None),
                       np.array(["\0", "\0", "\0", "c"],
                                dtype=StringDType()))


def test_trailing_null_is_not_stripped_as_whitespace():
    arr = np.array(["x\0", "\0 ", " \0", "x\0 \t"],
                   dtype=StringDType())

    assert_array_equal(
            np.strings.rstrip(arr),
            np.array(["x\0", "\0", " \0", "x\0"], dtype=StringDType()))
    assert_array_equal(
            np.strings.strip(arr),
            np.array(["x\0", "\0", "\0", "x\0"], dtype=StringDType()))


def test_strip_ljust_rjust_consistency(string_array, unicode_array):
    rjs = np.char.rjust(string_array, 1000)
    rju = np.char.rjust(unicode_array, 1000)

    ljs = np.char.ljust(string_array, 1000)
    lju = np.char.ljust(unicode_array, 1000)

    assert_array_equal(
        np.char.lstrip(rjs),
        np.char.lstrip(rju).astype(StringDType()),
    )

    assert_array_equal(
        np.char.rstrip(ljs),
        np.char.rstrip(lju).astype(StringDType()),
    )

    assert_array_equal(
        np.char.strip(ljs),
        np.char.strip(lju).astype(StringDType()),
    )

    assert_array_equal(
        np.char.strip(rjs),
        np.char.strip(rju).astype(StringDType()),
    )


def test_unset_na_coercion():
    # a dtype instance with an unset na object is compatible
    # with a dtype that has one set

    # this test uses the "add" and "equal" ufunc but all ufuncs that
    # accept more than one string argument and produce a string should
    # behave this way
    # TODO: generalize to more ufuncs
    inp = ["hello", "world"]
    arr = np.array(inp, dtype=StringDType(na_object=None))
    for op_dtype in [None, StringDType(), StringDType(coerce=False),
                     StringDType(na_object=None)]:
        if op_dtype is None:
            op = "2"
            expected = StringDType(na_object=None)  # coerce defaults to True
        else:
            op = np.array("2", dtype=op_dtype)
            expected = StringDType(na_object=None, coerce=op_dtype.coerce)
        res = arr + op
        assert_array_equal(res, ["hello2", "world2"])
        assert res.dtype == expected
        # the promotion must not depend on the operand order
        res = op + arr
        assert_array_equal(res, ["2hello", "2world"])
        assert res.dtype == expected
        assert np.char.join(arr, op).dtype == expected
        assert np.char.join(op, arr).dtype == expected

    # dtype instances with distinct explicitly set NA objects are incompatible
    for op_dtype in [StringDType(na_object=pd_NA), StringDType(na_object="")]:
        op = np.array("2", dtype=op_dtype)
        with pytest.raises(TypeError):
            arr + op
        with pytest.raises(TypeError, match="incompatible"):
            np.char.join(arr, op)

    # comparisons only consider the na_object
    for op_dtype in [None, StringDType(), StringDType(coerce=True),
                     StringDType(na_object=None)]:
        if op_dtype is None:
            op = inp
        else:
            op = np.array(inp, dtype=op_dtype)
        assert_array_equal(arr, op)

    for op_dtype in [StringDType(na_object=pd_NA),
                     StringDType(na_object=np.nan)]:
        op = np.array(inp, dtype=op_dtype)
        with pytest.raises(TypeError):
            arr == op


def test_coerce_promotion_commutative():
    # promoting a coerce=False instance with a coerce=True instance
    # used to depend on the argument order
    dt = StringDType()
    dt_no_coerce = StringDType(coerce=False)
    assert np.promote_types(dt, dt_no_coerce) == dt_no_coerce
    assert np.promote_types(dt_no_coerce, dt) == dt_no_coerce
    assert np.promote_types(dt, dt) == dt
    assert np.promote_types(dt_no_coerce, dt_no_coerce) == dt_no_coerce


def test_mixed_instance_null_handling():
    # the rules for picking a result dtype when mixing dtype instances
    # shouldn't depend on the input order
    nan_dt = StringDType(na_object=np.nan)
    plain = np.array(["x", "y"], dtype=StringDType())
    withna = np.array(["z", np.nan], dtype=nan_dt)

    # missing values propagate through add in both operand orders
    res = np.add(plain, withna)
    assert res.dtype == nan_dt
    assert res[0] == "xz" and np.isnan(res[1])
    res = np.add(withna, plain)
    assert res.dtype == nan_dt
    assert res[0] == "zx" and np.isnan(res[1])

    # nulls sort to the end with a nan-like NA, in both operand orders
    assert np.isnan(np.maximum(plain, withna)[1])
    assert np.isnan(np.maximum(withna, plain)[1])
    assert np.minimum(plain, withna)[1] == "y"
    assert np.minimum(withna, plain)[1] == "y"

    # a missing value never compares equal to or smaller than a string
    empty = np.array(["", ""], dtype=StringDType())
    assert_array_equal(empty == withna, [False, False])
    assert_array_equal(withna == empty, [False, False])
    assert_array_equal(empty < withna, [True, False])
    assert_array_equal(withna < empty, [False, False])

    # operations that reject non-string nulls do so in both orders
    for a, b in [(plain, withna), (withna, plain)]:
        with pytest.raises(ValueError, match="not supported"):
            np.strings.find(a, b)

    # An in-place add would drop the missing value sentinel.
    with pytest.raises(TypeError, match="same_kind"):
        plain += withna
    np.add(plain, withna, out=plain, casting="unsafe")
    assert plain.tolist() == ["xz", "nan"]


@pytest.mark.parametrize("op", [
    lambda a, b: np.add(a, b),
    lambda a, b: np.char.join(a, b),
    lambda a, b: np.maximum(a, b),
    lambda a, b: np.minimum(a, b),
    lambda a, b: a == b,
    lambda a, b: a < b,
    lambda a, b: np.strings.find(a, b),
    lambda a, b: np.strings.count(a, b),
    lambda a, b: np.strings.startswith(a, b),
    lambda a, b: np.strings.endswith(a, b),
    lambda a, b: np.strings.lstrip(a, b),
    lambda a, b: np.strings.strip(a, b),
    lambda a, b: np.strings.replace(a, b, "R"),
    lambda a, b: np.strings.center(a, 4, b),
    lambda a, b: np.strings.partition(a, b),
    lambda a, b: np.strings.rpartition(a, b),
])
def test_mixed_instance_string_na_matches_common_instance(op):
    # with a string na_object, nulls behave like the na string; mixing an
    # instance that has an na_object with one that does not must give the
    # same result as casting both operands to the common instance,
    # regardless of the operand order
    sdt = StringDType(na_object="M")
    plain = np.array(["M", "n"], dtype=StringDType())
    withna = np.array(["M", "q"], dtype=sdt)

    for left, right in [(plain, withna), (withna, plain)]:
        expected = op(left.astype(sdt), right.astype(sdt))
        result = op(left, right)
        if not isinstance(expected, tuple):
            expected, result = (expected,), (result,)
        for e, r in zip(expected, result):
            assert r.dtype == e.dtype
            assert_array_equal(r, e)


def test_repeat(string_array):
    res = string_array.repeat(1000)
    # Create an empty array with expanded dimension, and fill it.  Then,
    # reshape it to the expected result.
    expected = np.empty_like(string_array, shape=string_array.shape + (1000,))
    expected[...] = string_array[:, np.newaxis]
    expected = expected.reshape(-1)

    assert_array_equal(res, expected, strict=True)


@pytest.mark.parametrize("tile", [1, 6, (2, 5)])
def test_accumulation(string_array, tile):
    """Accumulation is odd for StringDType but tests dtypes with references.
    """
    # Fill with mostly empty strings to not create absurdly big strings
    arr = np.zeros_like(string_array, shape=(100,))
    arr[:len(string_array)] = string_array
    arr[-len(string_array):] = string_array

    # Bloat size a bit (get above thresholds and test >1 ndim).
    arr = np.tile(string_array, tile)

    res = np.add.accumulate(arr, axis=0)
    res_obj = np.add.accumulate(arr.astype(object), axis=0)
    assert_array_equal(res, res_obj.astype(arr.dtype), strict=True)

    if arr.ndim > 1:
        res = np.add.accumulate(arr, axis=-1)
        res_obj = np.add.accumulate(arr.astype(object), axis=-1)

        assert_array_equal(res, res_obj.astype(arr.dtype), strict=True)


def test_minimum_maximum_promote_fixed_width_and_str():
    arr = np.array(["b", "y"], dtype=StringDType())
    assert np.minimum(arr, "c\x00").tolist() == ["b", "c\x00"]
    assert np.maximum(arr, "c\x00").tolist() == ["c\x00", "y"]
    fixed = np.array(["c", "c"])
    assert np.minimum(arr, fixed).tolist() == ["b", "c"]
    assert np.maximum(fixed, arr).dtype == StringDType()


@pytest.mark.parametrize("na", ["", "x"])
def test_string_na_cast_to_bool_matches_sentinel(na):
    arr = np.array([na, "y"], dtype=StringDType(na_object=na))
    assert arr.astype(bool).tolist() == [bool(na), True]
    assert arr.nonzero()[0].tolist() == [i for i in range(2) if [na, "y"][i]]


class TestImplementation:
    """Check that strings are stored in the arena when possible.

    This tests implementation details, so should be adjusted if
    the implementation changes.
    """

    @classmethod
    def setup_class(cls):
        cls.MISSING = 0x80
        cls.INITIALIZED = 0x40
        cls.OUTSIDE_ARENA = 0x20
        cls.LONG = 0x10
        cls.dtype = StringDType(na_object=np.nan)
        cls.sizeofstr = cls.dtype.itemsize
        sp = cls.dtype.itemsize // 2  # pointer size = sizeof(size_t)
        # Below, size is not strictly correct, since it really uses
        # 7 (or 3) bytes, but good enough for the tests here.
        cls.view_dtype = np.dtype([
            ('offset', f'u{sp}'),
            ('size', f'u{sp // 2}'),
            ('xsiz', f'V{sp // 2 - 1}'),
            ('size_and_flags', 'u1'),
        ] if sys.byteorder == 'little' else [
            ('size_and_flags', 'u1'),
            ('xsiz', f'V{sp // 2 - 1}'),
            ('size', f'u{sp // 2}'),
            ('offset', f'u{sp}'),
        ])
        cls.s_empty = ""
        cls.s_short = "01234"
        cls.s_medium = "abcdefghijklmnopqrstuvwxyz"
        cls.s_long = "-=+" * 100
        cls.a = np.array(
            [cls.s_empty, cls.s_short, cls.s_medium, cls.s_long],
            cls.dtype)

    def get_view(self, a):
        # Cannot view a StringDType as anything else directly, since
        # it has references. So, we use a stride trick hack.
        from numpy.lib._stride_tricks_impl import DummyArray
        interface = dict(a.__array_interface__)
        interface['descr'] = self.view_dtype.descr
        interface['typestr'] = self.view_dtype.str
        return np.asarray(DummyArray(interface, base=a))

    def get_flags(self, a):
        return self.get_view(a)['size_and_flags'] & 0xf0

    def is_short(self, a):
        return self.get_flags(a) == self.INITIALIZED | self.OUTSIDE_ARENA

    def is_on_heap(self, a):
        return self.get_flags(a) == (self.INITIALIZED
                                     | self.OUTSIDE_ARENA
                                     | self.LONG)

    def is_missing(self, a):
        return self.get_flags(a) & self.MISSING == self.MISSING

    def in_arena(self, a):
        return (self.get_flags(a) & (self.INITIALIZED | self.OUTSIDE_ARENA)
                == self.INITIALIZED)

    def test_setup(self):
        is_short = self.is_short(self.a)
        length = np.strings.str_len(self.a)
        assert_array_equal(is_short, (length > 0) & (length <= 15))
        assert_array_equal(self.in_arena(self.a), [False, False, True, True])
        assert_array_equal(self.is_on_heap(self.a), False)
        assert_array_equal(self.is_missing(self.a), False)
        view = self.get_view(self.a)
        sizes = np.where(is_short, view['size_and_flags'] & 0xf,
                         view['size'])
        assert_array_equal(sizes, np.strings.str_len(self.a))
        assert_array_equal(view['xsiz'][2:],
                           np.void(b'\x00' * (self.sizeofstr // 4 - 1)))
        # Check that the medium string uses only 1 byte for its length
        # in the arena, while the long string takes 8 (or 4).
        offsets = view['offset']
        assert offsets[2] == 1
        assert offsets[3] == 1 + len(self.s_medium) + self.sizeofstr // 2

    def test_empty(self):
        e = np.empty((3,), self.dtype)
        assert_array_equal(self.get_flags(e), 0)
        assert_array_equal(e, "")

    def test_zeros(self):
        z = np.zeros((2,), self.dtype)
        assert_array_equal(self.get_flags(z), 0)
        assert_array_equal(z, "")

    def test_copy(self):
        for c in [self.a.copy(), copy.copy(self.a), copy.deepcopy(self.a)]:
            assert_array_equal(self.get_flags(c), self.get_flags(self.a))
            assert_array_equal(c, self.a)
            offsets = self.get_view(c)['offset']
            assert offsets[2] == 1
            assert offsets[3] == 1 + len(self.s_medium) + self.sizeofstr // 2

    def test_arena_use_with_setting(self):
        c = np.zeros_like(self.a)
        assert_array_equal(self.get_flags(c), 0)
        c[:] = self.a
        assert_array_equal(self.get_flags(c), self.get_flags(self.a))
        assert_array_equal(c, self.a)

    def test_arena_reuse_with_setting(self):
        c = self.a.copy()
        c[:] = self.a
        assert_array_equal(self.get_flags(c), self.get_flags(self.a))
        assert_array_equal(c, self.a)

    def test_arena_reuse_after_missing(self):
        c = self.a.copy()
        c[:] = np.nan
        assert np.all(self.is_missing(c))
        # Replacing with the original strings, the arena should be reused.
        c[:] = self.a
        assert_array_equal(self.get_flags(c), self.get_flags(self.a))
        assert_array_equal(c, self.a)

    def test_arena_reuse_after_empty(self):
        c = self.a.copy()
        c[:] = ""
        assert_array_equal(c, "")
        # Replacing with the original strings, the arena should be reused.
        c[:] = self.a
        assert_array_equal(self.get_flags(c), self.get_flags(self.a))
        assert_array_equal(c, self.a)

    def test_arena_reuse_for_shorter(self):
        c = self.a.copy()
        # A string slightly shorter than the shortest in the arena
        # should be used for all strings in the arena.
        c[:] = self.s_medium[:-1]
        assert_array_equal(c, self.s_medium[:-1])
        # first empty string in original was never initialized, so
        # filling it in now leaves it initialized inside the arena.
        # second string started as a short string so it can never live
        # in the arena.
        in_arena = np.array([True, False, True, True])
        assert_array_equal(self.in_arena(c), in_arena)
        # But when a short string is replaced, it will go on the heap.
        assert_array_equal(self.is_short(c), False)
        assert_array_equal(self.is_on_heap(c), ~in_arena)
        # We can put the originals back, and they'll still fit,
        # and short strings are back as short strings
        c[:] = self.a
        assert_array_equal(c, self.a)
        assert_array_equal(self.in_arena(c), in_arena)
        assert_array_equal(self.is_short(c), self.is_short(self.a))
        assert_array_equal(self.is_on_heap(c), False)

    def test_arena_reuse_if_possible(self):
        c = self.a.copy()
        # A slightly longer string will not fit in the arena for
        # the medium string, but will fit for the longer one.
        c[:] = self.s_medium + "±"
        assert_array_equal(c, self.s_medium + "±")
        in_arena_exp = np.strings.str_len(self.a) >= len(self.s_medium) + 1
        # first entry started uninitialized and empty, so filling it leaves
        # it in the arena
        in_arena_exp[0] = True
        assert not np.all(in_arena_exp == self.in_arena(self.a))
        assert_array_equal(self.in_arena(c), in_arena_exp)
        assert_array_equal(self.is_short(c), False)
        assert_array_equal(self.is_on_heap(c), ~in_arena_exp)
        # And once outside arena, it stays outside, since offset is lost.
        # But short strings are used again.
        c[:] = self.a
        is_short_exp = self.is_short(self.a)
        assert_array_equal(c, self.a)
        assert_array_equal(self.in_arena(c), in_arena_exp)
        assert_array_equal(self.is_short(c), is_short_exp)
        assert_array_equal(self.is_on_heap(c), ~in_arena_exp & ~is_short_exp)

    def test_arena_no_reuse_after_short(self):
        c = self.a.copy()
        # If we replace a string with a short string, it cannot
        # go into the arena after because the offset is lost.
        c[:] = self.s_short
        assert_array_equal(c, self.s_short)
        assert_array_equal(self.in_arena(c), False)
        c[:] = self.a
        assert_array_equal(c, self.a)
        assert_array_equal(self.in_arena(c), False)
        assert_array_equal(self.is_on_heap(c), self.in_arena(self.a))


# Tests for operations that mix several StringDType arrays. Independently
# created arrays always have distinct descriptor instances, each owning the
# allocator and arena backing its strings; see _make_distinct_arena_arrays
# for how the test data makes misdirected reads detectable.


def _make_distinct_arena_arrays(n, prefix_a="A", prefix_b="B"):
    """Make two arrays with distinct dtype instances and equal arena layouts.

    All strings are longer than 15 bytes, so every entry lives in its
    descriptor's arena. Lengths match between the two arrays but contents
    differ, so an entry resolved through the wrong descriptor's arena reads
    detectably wrong data.
    """
    a_list = [f"{prefix_a * 10}{i:06d}" for i in range(n)]
    b_list = [f"{prefix_b * 10}{i:06d}" for i in range(n)]
    a = np.array(a_list, dtype="T")
    b = np.array(b_list, dtype="T")
    assert a.dtype is not b.dtype
    return a, b, np.array(a_list, dtype=object), np.array(b_list, dtype=object)


@pytest.mark.parametrize("mode", ["raise", "wrap", "clip"])
def test_put_distinct_allocators(mode):
    a, b, a_obj, b_obj = _make_distinct_arena_arrays(100)
    inds = np.arange(0, 100, 2)
    np.put(a, inds, b[:50], mode=mode)
    np.put(a_obj, inds, b_obj[:50], mode=mode)
    assert_array_equal(a, a_obj)

    # values must cycle when there are fewer of them than indices
    np.put(a, inds, b[:3], mode=mode)
    np.put(a_obj, inds, b_obj[:3], mode=mode)
    assert_array_equal(a, a_obj)

    # all-short-string destination, so its arena is empty
    c = np.array(["x"] * 100, dtype="T")
    np.put(c, inds, b[:50], mode=mode)
    assert_array_equal(c[inds], b_obj[:50])
    assert_array_equal(c[1::2], "x")

    # a non-contiguous destination is written through a writeback copy
    d, _, d_obj, _ = _make_distinct_arena_arrays(100, prefix_a="D")
    np.put(d[::2], np.arange(50), b[:50], mode=mode)
    np.put(d_obj[::2], np.arange(50), b_obj[:50], mode=mode)
    assert_array_equal(d, d_obj)


def test_putmask_distinct_allocators():
    a, b, a_obj, b_obj = _make_distinct_arena_arrays(100)
    mask = np.arange(100) % 3 == 0
    np.putmask(a, mask, b)
    np.putmask(a_obj, mask, b_obj)
    assert_array_equal(a, a_obj)

    # fewer values than mask entries exercises value cycling
    np.putmask(a, ~mask, b[:7])
    np.putmask(a_obj, ~mask, b_obj[:7])
    assert_array_equal(a, a_obj)

    # all-short-string destination, so its arena is empty
    c = np.array(["x"] * 100, dtype="T")
    np.putmask(c, mask, b)
    assert_array_equal(c[mask], b_obj[mask])
    assert_array_equal(c[~mask], "x")

    # a non-contiguous destination is written through a writeback copy
    d, _, d_obj, _ = _make_distinct_arena_arrays(100, prefix_a="D")
    np.putmask(d[::2], mask[::2], b[:50])
    np.putmask(d_obj[::2], mask[::2], b_obj[:50])
    assert_array_equal(d, d_obj)


def test_putmask_distinct_allocators_na(string_list):
    dt_a = get_dtype(None)
    dt_b = get_dtype(None)
    a = np.array(string_list, dtype=dt_a)
    b = np.array([None] + string_list[:0:-1], dtype=dt_b)
    assert a.dtype is not b.dtype
    mask = np.arange(len(string_list)) % 2 == 0
    np.putmask(a, mask, b)
    for i in range(len(string_list)):
        if i == 0:
            assert a[i] is None
        elif mask[i]:
            assert a[i] == string_list[-i]
        else:
            assert a[i] == string_list[i]


@pytest.mark.parametrize("mode", ["raise", "wrap"])
def test_choose_distinct_allocators(mode):
    n = 100
    idx = np.arange(n) % 2
    # an all-short-string choice mixed with arena-string choices
    c0 = np.array(["x"] * n, dtype="T")
    c1, c2, c1_obj, c2_obj = _make_distinct_arena_arrays(n)
    c0_obj = np.array(["x"] * n, dtype=object)

    expected = np.choose(idx, [c0_obj, c1_obj], mode=mode)
    assert_array_equal(np.choose(idx, [c0, c1], mode=mode), expected)

    expected = np.choose(idx, [c1_obj, c2_obj], mode=mode)
    assert_array_equal(np.choose(idx, [c1, c2], mode=mode), expected)

    # out= with its own independently created instance
    out = np.empty(n, dtype="T")
    np.choose(idx, [c1, c2], mode=mode, out=out)
    assert_array_equal(out, expected)


def test_place_distinct_allocators():
    a = np.array(["ab", "cd", "ef"], dtype="T")
    np.place(a, [True, False, True], np.array(["xy", "zw"], dtype="T"))
    assert_array_equal(a, ["xy", "cd", "zw"])

    a, b, a_obj, b_obj = _make_distinct_arena_arrays(100)
    mask = np.arange(100) % 3 == 0
    # fewer values than selected entries exercises value cycling
    np.place(a, mask, b[:7])
    np.place(a_obj, mask, b_obj[:7])
    assert_array_equal(a, a_obj)

    # all-short-string destination, so its arena is empty
    c = np.array(["x"] * 100, dtype="T")
    np.place(c, mask, b)
    assert_array_equal(c[mask], b_obj[: mask.sum()])
    assert_array_equal(c[~mask], "x")


def test_view_distinct_instance():
    a = np.array(["a" * 20, "b" * 20], dtype="T")

    assert_array_equal(a.view(a.dtype), a)

    # a view through any other instance would attach an unrelated allocator,
    # which the generalized reference-safety check rejects
    with pytest.raises(TypeError, match="Cannot change data-type"):
        a.view(StringDType())
    with pytest.raises(TypeError, match="Cannot get/set field"):
        a.getfield(StringDType())
    with pytest.raises(TypeError, match="Cannot change data-type"):
        with pytest.warns(DeprecationWarning, match="Setting the dtype"):
            a.dtype = StringDType()

    res = a.astype(StringDType())
    assert res.dtype is not a.dtype
    assert_array_equal(res, a)


def test_concatenate_distinct_allocators():
    a, b, a_obj, b_obj = _make_distinct_arena_arrays(50)
    expected = np.concatenate([a_obj, b_obj])
    assert_array_equal(np.concatenate([a, b]), expected)
    assert_array_equal(np.concatenate([a, b], axis=None), expected)

    out = np.empty(100, dtype="T")
    np.concatenate([a, b], out=out)
    assert_array_equal(out, expected)

    assert_array_equal(np.stack([a, b]), np.stack([a_obj, b_obj]))
    assert_array_equal(np.vstack([a, b]), np.vstack([a_obj, b_obj]))
    assert_array_equal(np.hstack([a, b]), expected)

    # a single array with axis=None is returned unchanged
    assert_array_equal(np.concatenate([a], axis=None), a_obj)


def test_where_distinct_allocators():
    a, b, a_obj, b_obj = _make_distinct_arena_arrays(101)
    mask = np.arange(101) % 3 == 0
    assert_array_equal(np.where(mask, a, b), np.where(mask, a_obj, b_obj))


def test_indexing_ops_distinct_allocators():
    a, b, a_obj, b_obj = _make_distinct_arena_arrays(60)
    idx = np.array([5, 3, 50, 7] * 3)

    out = np.empty(len(idx), dtype="T")
    np.take(a, idx, out=out)
    assert_array_equal(out, a_obj[idx])

    assert_array_equal(np.tile(a[:5], 3), np.tile(a_obj[:5], 3))
    assert_array_equal(np.roll(a, 7), np.roll(a_obj, 7))
    assert_array_equal(np.repeat(a[:10], 3), np.repeat(a_obj[:10], 3))
    assert_array_equal(np.delete(a, idx[:4]), np.delete(a_obj, idx[:4]))
    assert_array_equal(
        np.insert(a, 3, b[:4]), np.insert(a_obj, 3, b_obj[:4])
    )
    assert_array_equal(np.append(a, b), np.append(a_obj, b_obj))


def test_setops_distinct_allocators():
    vals = [f"{'v' * 16}{i:04d}" for i in range(90)]
    a = np.array(vals[:60], dtype="T")
    b = np.array(vals[30:], dtype="T")
    assert a.dtype is not b.dtype
    au = np.array(vals[:60], dtype="U20")
    bu = np.array(vals[30:], dtype="U20")

    assert_array_equal(np.isin(a, b), np.isin(au, bu))
    assert_array_equal(np.union1d(a, b), np.union1d(au, bu))
    assert_array_equal(np.intersect1d(a, b), np.intersect1d(au, bu))
    assert_array_equal(np.setdiff1d(a, b), np.setdiff1d(au, bu))
    assert_array_equal(np.setxor1d(a, b), np.setxor1d(au, bu))

    assert_array_equal(
        np.isin(a, b, invert=True), np.isin(au, bu, invert=True)
    )
    assert_array_equal(np.isin(a, b[:4]), np.isin(au, bu[:4]))
    with pytest.raises(ValueError, match="table"):
        np.isin(a, b, kind="table")

    assert_array_equal(
        np.intersect1d(a, b, assume_unique=True),
        np.intersect1d(au, bu, assume_unique=True),
    )

    # duplicated entries exercise the sort-based unique path that
    # return_indices uses internally
    a_dup = np.array((vals[:40] * 2)[::-1], dtype="T")
    b_dup = np.array(vals[20:] + vals[60:], dtype="T")
    res = np.intersect1d(a_dup, b_dup, return_indices=True)
    expected = np.intersect1d(
        a_dup.astype("U20"), b_dup.astype("U20"), return_indices=True
    )
    for r, e in zip(res, expected):
        assert_array_equal(r, e)

    # exercise the fallback to the slow object sorting path for dtype instances
    # with incompatible na_object
    a_none = a.astype(StringDType(na_object=None))
    b_nan = b.astype(StringDType(na_object=np.nan))
    assert_array_equal(np.isin(a_none, b_nan), np.isin(au, bu))
    assert_array_equal(np.setdiff1d(a_none, b_nan), np.setdiff1d(au, bu))


def test_unique_arena_strings():
    # _unique_hash has a dedicated StringDType loop
    vals = [f"{'u' * 16}{i % 7:04d}" for i in range(50)] + ["ab", "ab", ""]
    arr = np.array(vals, dtype="T")
    arr_u = arr.astype("U20")
    assert_array_equal(np.unique(arr), np.unique(arr_u))
    assert_array_equal(np.sort(np.unique_values(arr)), np.unique(arr_u))

    # index/inverse/counts go through the sort-based path
    res = np.unique(
        arr, return_index=True, return_inverse=True, return_counts=True
    )
    expected = np.unique(
        arr_u, return_index=True, return_inverse=True, return_counts=True
    )
    for r, e in zip(res, expected):
        assert_array_equal(r, e)


def test_lexsort_distinct_allocators():
    n = 40
    # ties in the primary key so the secondary key matters
    prim = np.array([f"{'p' * 20}{i % 5:03d}" for i in range(n)], dtype="T")
    sec = np.array(
        [f"{'s' * 20}{(7 * i) % n:03d}" for i in range(n)], dtype="T"
    )
    assert prim.dtype is not sec.dtype
    expected = np.lexsort((sec.astype("U30"), prim.astype("U30")))
    assert_array_equal(np.lexsort((sec, prim)), expected)


def test_strings_ufuncs_distinct_allocators():
    n = 50
    a_list = [f"{'AB' * 10}{i:06d}" for i in range(n)]
    # equal to a in every other entry, all arena strings
    b_list = [s if i % 2 else s[:-1] + "Z" for i, s in enumerate(a_list)]
    a = np.array(a_list, dtype="T")
    b = np.array(b_list, dtype="T")
    assert a.dtype is not b.dtype
    au = a.astype("U40")
    bu = b.astype("U40")

    expected = np.add(np.array(a_list, dtype=object),
                      np.array(b_list, dtype=object))
    assert_array_equal(np.add(a, b), expected)
    out = np.empty(n, dtype="T")
    np.add(a, b, out=out)
    assert_array_equal(out, expected)

    for op in [
        np.equal, np.not_equal, np.less, np.less_equal, np.greater,
        np.greater_equal,
    ]:
        assert_array_equal(op(a, b), op(au, bu))

    # no fixed-width unicode loops for maximum/minimum, so use object
    a_obj = np.array(a_list, dtype=object)
    b_obj = np.array(b_list, dtype=object)
    assert_array_equal(np.maximum(a, b), np.maximum(a_obj, b_obj))
    assert_array_equal(np.minimum(a, b), np.minimum(a_obj, b_obj))
    np.maximum(a, b, out=out)
    assert_array_equal(out, np.maximum(a_obj, b_obj))

    # needles long enough to live in the arena, found in half the entries
    needles_list = [
        a_list[i][:16] if i % 3 else "Z" * 16 for i in range(n)
    ]
    needles = np.array(needles_list, dtype="T")
    needles_u = needles.astype("U20")
    for func in [
        np.strings.find, np.strings.count, np.strings.startswith,
        np.strings.endswith,
    ]:
        assert_array_equal(func(a, needles), func(au, needles_u))

    # three distinct instances feeding one ufunc
    old = np.array(["AB" * 8] * n, dtype="T")
    new = np.array(["xy" * 9] * n, dtype="T")
    assert_array_equal(
        np.strings.replace(a, old, new),
        np.strings.replace(au, old.astype("U16"), new.astype("U18")),
    )

    chars = np.array(["BA0123456789" + "C" * 8] * n, dtype="T")
    assert_array_equal(
        np.strings.strip(a, chars), np.strings.strip(au, chars.astype("U20"))
    )

    sep = np.array(["AB" * 8] * n, dtype="T")
    for part, part_u in zip(
        np.strings.partition(a, sep),
        np.strings.partition(au, sep.astype("U16")),
    ):
        assert_array_equal(part, part_u)


def test_assignment_distinct_allocators():
    a, b, a_obj, b_obj = _make_distinct_arena_arrays(40)
    mask = np.arange(40) % 4 == 0

    a[mask] = b[mask]
    a_obj[mask] = b_obj[mask]
    assert_array_equal(a, a_obj)

    idx = np.array([1, 2, 3])
    a[idx] = b[:3]
    a_obj[idx] = b_obj[:3]
    assert_array_equal(a, a_obj)

    np.copyto(a, b, where=~mask)
    np.copyto(a_obj, b_obj, where=~mask)
    assert_array_equal(a, a_obj)

    res = np.select([mask, ~mask], [a, b], default="d" * 20)
    expected = np.select([mask, ~mask], [a_obj, b_obj], default="d" * 20)
    assert_array_equal(res, expected)


def test_ufunc_at_distinct_allocators():
    a, b, a_obj, b_obj = _make_distinct_arena_arrays(10)
    idx = np.array([0, 3, 3, 7])

    np.maximum.at(a, idx, b[:4])
    np.maximum.at(a_obj, idx, b_obj[:4])
    assert_array_equal(a, a_obj)

    c, d, c_obj, d_obj = _make_distinct_arena_arrays(10, "C", "D")
    np.add.at(c, idx, d[:4])
    np.add.at(c_obj, idx, d_obj[:4])
    assert_array_equal(c, c_obj)


def test_flatiter_subscript_distinct_allocators():
    a, _, a_obj, _ = _make_distinct_arena_arrays(20)

    assert_array_equal(np.array(a.flat[:1]), a_obj[:1])

    for index in [
        slice(None, 1), slice(1, None), slice(None, None, 3),
        np.array([3, 0, 17]),
        np.arange(20) % 3 == 0,
    ]:
        res = a.flat[index]
        expected = a_obj[index]
        assert_array_equal(res, expected)
        # element reads resolve through res's own descriptor
        for i in range(len(expected)):
            assert res[i] == expected[i]

    assert a.flat[3] == a_obj[3]
    assert_array_equal(np.array(a.flat), a_obj)
    assert_array_equal(a.flat.copy(), a_obj)


def test_flat_assignment_distinct_allocators():
    a, b, a_obj, b_obj = _make_distinct_arena_arrays(20)
    b.flat = a
    b_obj.flat = a_obj
    assert_array_equal(b, b_obj)

    # fewer values than elements exercises value cycling
    c, _, c_obj, _ = _make_distinct_arena_arrays(20, prefix_a="C")
    c.flat = a[:3]
    c_obj.flat = a_obj[:3]
    assert_array_equal(c, c_obj)

    # short (inline) values into an arena-string destination
    d, _, d_obj, _ = _make_distinct_arena_arrays(20, prefix_a="D")
    d.flat = ["xy"]
    d_obj.flat = ["xy"]
    assert_array_equal(d, d_obj)


def test_ufunc_overlapping_out_distinct_allocators():
    a, _, a_obj, _ = _make_distinct_arena_arrays(20)
    # out= overlapping an input (reversed view)
    np.add(a, a, out=a[::-1])
    np.add(a_obj, a_obj, out=a_obj[::-1])
    assert_array_equal(a, a_obj)

    # same through the masked (where=) loop
    b, _, b_obj, _ = _make_distinct_arena_arrays(20, prefix_a="B")
    mask = np.arange(10) % 2 == 0
    np.add(b[:10], b[:10], out=b[5:15], where=mask)
    np.add(b_obj[:10], b_obj[:10], out=b_obj[5:15], where=mask)
    assert_array_equal(b, b_obj)


def test_reduce_distinct_allocators():
    a, acc_out, a_obj, acc_out_obj = _make_distinct_arena_arrays(50)
    assert_array_equal(np.maximum.reduce(a), np.maximum.reduce(a_obj))
    assert_array_equal(np.add.accumulate(a), np.add.accumulate(a_obj))
    # the repeated index gives a segment with a single element
    ind = [0, 10, 10, 40]
    assert_array_equal(np.add.reduceat(a, ind), np.add.reduceat(a_obj, ind))

    # no outer iterator, but the independently-allocated output still has a
    # different descriptor from the input
    np.add.accumulate(a, out=acc_out)
    np.add.accumulate(a_obj, out=acc_out_obj)
    assert_array_equal(acc_out, acc_out_obj)
    np.add.reduceat(a, ind, out=acc_out[:4])
    np.add.reduceat(a_obj, ind, out=acc_out_obj[:4])
    assert_array_equal(acc_out, acc_out_obj)

    # a multidimensional accumulate uses an outer iterator and allocates a
    # finalized output descriptor
    c, _, c_obj, _ = _make_distinct_arena_arrays(6, prefix_a="C")
    c, c_obj = c.reshape(2, 3), c_obj.reshape(2, 3)
    assert_array_equal(
        np.add.accumulate(c, axis=1), np.add.accumulate(c_obj, axis=1)
    )
    assert_array_equal(
        np.add.reduceat(c[:, ::-1], [0, 2, 1], axis=1),
        np.add.reduceat(c_obj[:, ::-1], [0, 2, 1], axis=1),
    )

    # a long initial value exercises the finalized reduction descriptors used
    # to create and populate the masked-reduction initial-value buffer
    mask = np.array([[True, False, True], [False, True, True]])
    assert_array_equal(
        np.maximum.reduce(c, axis=1, where=mask, initial="initial" * 4),
        np.maximum.reduce(c_obj, axis=1, where=mask, initial="initial" * 4),
    )

    # accumulate in place (out aliases the operand)
    np.add.accumulate(a, out=a)
    np.add.accumulate(a_obj, out=a_obj)
    assert_array_equal(a, a_obj)

    # reduceat with out= overlapping the operand
    np.add.reduceat(a, ind, out=a[10:14])
    np.add.reduceat(a_obj, ind, out=a_obj[10:14])
    assert_array_equal(a, a_obj)

    # reduce with out= overlapping the operand
    b, _, b_obj, _ = _make_distinct_arena_arrays(6, prefix_a="B")
    b, b_obj = b.reshape(2, 3), b_obj.reshape(2, 3)
    np.maximum.reduce(b, axis=0, out=b[0])
    np.maximum.reduce(b_obj, axis=0, out=b_obj[0])
    assert_array_equal(b, b_obj)


@pytest.mark.parametrize("convert", [
    lambda words: np.array(words, dtype="T"),
    lambda words: np.array(words, dtype="U"),
    list,
], ids=["T", "U", "list"])
def test_accumulate_reduceat_out_na_object(convert):
    # results can be stored in an array that supports missing data
    words = ["numpy", "strings", "of", "arbitrary" * 3, "width"]
    a = convert(words)
    dtype = StringDType(na_object=np.nan)

    out = np.empty(5, dtype=dtype)
    np.add.accumulate(a, out=out)
    assert out.tolist() == list(itertools.accumulate(words))

    np.maximum.accumulate(a, out=out)
    assert out.tolist() == list(itertools.accumulate(words, max))

    out = np.empty(2, dtype=dtype)
    np.maximum.reduceat(a, [0, 3], out=out)
    assert out.tolist() == [max(words[:3]), max(words[3:])]


@pytest.mark.parametrize("ufunc", [np.add, np.minimum, np.maximum])
@pytest.mark.parametrize("method, args", [
    ("reduce", ()),
    ("accumulate", ()),
    ("reduceat", ([0, 2],)),
])
def test_reduction_out_na_object(ufunc, method, args):
    # None can store missing results, but cannot participate in the operation.
    words = np.array([["a", np.nan, "b"], ["c", "d", "e"]],
                     dtype=StringDType(na_object=np.nan))
    op = getattr(ufunc, method)
    expected = op(words, *args, axis=1).astype(StringDType(na_object=None))
    out = np.empty_like(expected)
    assert op(words, *args, axis=1, out=out) is out
    assert out.tolist() == expected.tolist()


def test_nditer_distinct_allocators():
    a, b, a_obj, _ = _make_distinct_arena_arrays(20)

    # a 0-d readonly operand cast to a distinct instance reads back, and
    # it.dtypes agrees with the operand the iterator actually uses
    zero_d = np.array(a_obj[0], dtype="T")
    it = np.nditer([zero_d], flags=["refs_ok"], op_dtypes=[b.dtype],
                   casting="unsafe")
    assert str(next(it)) == a_obj[0]
    assert it.dtypes[0] is it.operands[0].dtype

    # a buffered iterator and its copy read the same values
    it = np.nditer([a], flags=["refs_ok", "buffered"], op_dtypes=[b.dtype],
                   casting="unsafe")
    assert_array_equal([str(x) for x in it.copy()], a_obj.tolist())

    # a string buffer written back to an object array is released
    res = np.array(["a"] * 20, dtype=object)
    with np.nditer([res], flags=["refs_ok", "buffered", "external_loop"],
                   op_flags=[["readwrite"]], op_dtypes=["T"],
                   casting="unsafe") as it:
        for chunk in it:
            chunk[...] = a_obj[0]
    assert res.tolist() == [a_obj[0]] * 20
