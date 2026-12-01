import numpy as np
import pytest

@pytest.mark.parametrize("dtype,value,places", [
    (np.int64, 1700000000123456789, -3),
    (np.uint64, 2**63 + 7, -1),
    (np.int64, -25, -1),
    (np.int64, -35, -1),
])
def test_round_exact_integer(dtype, value, places):
    values = np.array([value], dtype=dtype)
    assert int(values.round(places)[0]) == round(value, places)
