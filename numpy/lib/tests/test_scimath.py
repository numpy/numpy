import pytest

import numpy as np


@pytest.mark.parametrize("func, x", [
    (np.emath.sqrt, -4),
    (np.emath.log, -1),
    (np.emath.log10, -1),
    (np.emath.arccos, 2),
])
@pytest.mark.parametrize("dtype, expected", [
    (np.float16, np.complex64),
    (np.longdouble, np.clongdouble),
    (np.clongdouble, np.clongdouble),
])
def test_complex_result_dtype(func, x, dtype, expected):
    # gh-28367
    res = func(np.array([x], dtype=dtype))
    assert res.dtype.type is expected
