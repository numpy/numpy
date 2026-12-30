import pytest

from numpy.f2py.auxfuncs import replace


def test_replace_absent_nonstr_raises():
    with pytest.raises(TypeError):
        replace('#other#', {'missing': None})
    with pytest.raises(TypeError):
        replace('nope', {'missing': ['x', 2]})
    with pytest.raises(TypeError):
        replace('nope', {'ok': 'A', 'missing': 1})
