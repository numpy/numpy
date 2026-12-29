import numpy as np


def test_empty_element_repr():
    class EmptyRepr:
        def __repr__(self):
            return ""

    repr(np.array([EmptyRepr()], dtype=object))
    np.array2string(np.arange(2), formatter={"all": lambda x: ""})
