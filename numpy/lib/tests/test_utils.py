import sys
from io import StringIO

import pytest

import numpy as np
import numpy.lib._utils_impl as _utils_impl
from numpy.testing import assert_raises_regex


def test_assert_raises_regex_context_manager():
    with assert_raises_regex(ValueError, 'no deprecation warning'):
        raise ValueError('no deprecation warning')


def test_info_method_heading():
    # info(class) should only print "Methods:" heading if methods exist

    class NoPublicMethods:
        pass

    class WithPublicMethods:
        def first_method():
            pass

    def _has_method_heading(cls):
        out = StringIO()
        np.info(cls, output=out)
        return 'Methods:' in out.getvalue()

    assert _has_method_heading(WithPublicMethods)
    assert not _has_method_heading(NoPublicMethods)


@pytest.mark.parametrize("dtype, byteorder", [
    ("i1", sys.byteorder),
    ("=i4", sys.byteorder),
    (">i4", "big"),
    ("<i4", "little"),
])
def test_info_array_byteorder(dtype, byteorder):
    out = StringIO()
    np.info(np.zeros(3, dtype=dtype), output=out)
    lines = out.getvalue().splitlines()
    assert "shape:  (3,)" in lines
    assert f"byteorder:  {byteorder}" in lines
    assert f"byteswap:  {byteorder != sys.byteorder}" in lines


def test_info_function_long_signature():
    def func(first_argument=1, second_argument=2, third_argument=3):
        """Docstring."""

    out = StringIO()
    np.info(func, maxwidth=40, output=out)
    assert out.getvalue() == (
        " func(first_argument=1, second_argument=2,\n"
        "      third_argument=3)\n\nDocstring.\n"
    )


def test_info_name_not_found():
    out = StringIO()
    np.info("no_such_numpy_name", output=out)
    assert out.getvalue() == "Help for no_such_numpy_name not found.\n"


def test_show_runtime_dicts():
    from numpy._core._multiarray_umath import __cpu_dispatch__

    config = np.show_runtime("dicts")
    assert config[0]["numpy_version"] == np.__version__
    simd = config[1]["simd_extensions"]
    assert sorted(simd["found"] + simd["not_found"]) == sorted(__cpu_dispatch__)


@pytest.mark.thread_unsafe(reason="monkeypatches sys.modules")
def test_show_runtime_without_threadpoolctl(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    np.show_runtime("dicts")
    assert "`threadpoolctl` not found" in capsys.readouterr().out


def test_opt_info():
    from numpy._core._multiarray_umath import (
        __cpu_baseline__,
        __cpu_dispatch__,
        __cpu_features__,
    )

    expected = list(__cpu_baseline__) + [
        f + ("*" if __cpu_features__[f] else "?") for f in __cpu_dispatch__
    ]
    assert _utils_impl._opt_info().split() == expected


def test_drop_metadata():
    def _compare_dtypes(dt1, dt2):
        return np.can_cast(dt1, dt2, casting='no')

    # structured dtype
    dt = np.dtype([('l1', [('l2', np.dtype('S8', metadata={'msg': 'toto'}))])],
                  metadata={'msg': 'titi'})
    dt_m = _utils_impl.drop_metadata(dt)
    assert _compare_dtypes(dt, dt_m) is True
    assert dt_m.metadata is None
    assert dt_m['l1'].metadata is None
    assert dt_m['l1']['l2'].metadata is None

    # alignment
    dt = np.dtype([('x', '<f8'), ('y', '<i4')],
                  align=True,
                  metadata={'msg': 'toto'})
    dt_m = _utils_impl.drop_metadata(dt)
    assert _compare_dtypes(dt, dt_m) is True
    assert dt_m.metadata is None

    # subdtype
    dt = np.dtype('8f',
                  metadata={'msg': 'toto'})
    dt_m = _utils_impl.drop_metadata(dt)
    assert _compare_dtypes(dt, dt_m) is True
    assert dt_m.metadata is None

    # scalar
    dt = np.dtype('uint32',
                  metadata={'msg': 'toto'})
    dt_m = _utils_impl.drop_metadata(dt)
    assert _compare_dtypes(dt, dt_m) is True
    assert dt_m.metadata is None


@pytest.mark.parametrize("dtype",
        [np.dtype("i,i,i,i")[["f1", "f3"]],
        np.dtype("f8"),
        np.dtype("10i")])
def test_drop_metadata_identity_and_copy(dtype):
    # If there is no metadata, the identity is preserved:
    assert _utils_impl.drop_metadata(dtype) is dtype

    # If there is any, it is dropped (subforms are checked above)
    dtype = np.dtype(dtype, metadata={1: 2})
    assert _utils_impl.drop_metadata(dtype).metadata is None
