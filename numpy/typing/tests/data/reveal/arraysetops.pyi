from typing import Any, assert_type

import numpy as np
import numpy.typing as npt

type _IntND = npt.NDArray[np.intp]

AR_b: npt.NDArray[np.bool]
AR_i8: npt.NDArray[np.int64]
AR_f8: npt.NDArray[np.float64]
AR_f8_1d: npt.Array1D[np.float64]
AR_M: npt.NDArray[np.datetime64]
AR_O: npt.NDArray[np.object_]

AR_LIKE_f8: list[float]

_f8: np.float64

assert_type(np.ediff1d(AR_b), npt.Array1D[np.int8])
assert_type(np.ediff1d(AR_i8, to_end=[1, 2, 3]), npt.Array1D[np.int64])
assert_type(np.ediff1d(AR_M), npt.Array1D[np.timedelta64])
assert_type(np.ediff1d(AR_O), npt.Array1D[np.object_])
assert_type(np.ediff1d(AR_LIKE_f8, to_begin=[1, 1.5]), npt.Array1D[Any])

assert_type(np.intersect1d(AR_i8, AR_i8), npt.Array1D[np.int64])
# NOTE: Mypy incorrectly infers `ndarray[Any, Any]`, but pyright behaves correctly.
assert_type(np.intersect1d(AR_M, AR_M, assume_unique=True), npt.Array1D[np.datetime64])  # type: ignore[assert-type]
assert_type(np.intersect1d(AR_f8, AR_i8), npt.Array1D[Any])
assert_type(
    np.intersect1d(AR_f8, AR_f8, return_indices=True),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)

assert_type(np.setxor1d(AR_i8, AR_i8), npt.Array1D[np.int64])
# NOTE: Mypy incorrectly infers `ndarray[Any, Any]`, but pyright behaves correctly.
assert_type(np.setxor1d(AR_M, AR_M, assume_unique=True), npt.Array1D[np.datetime64])  # type: ignore[assert-type]
assert_type(np.setxor1d(AR_f8, AR_i8), npt.Array1D[Any])

assert_type(np.isin(AR_i8, AR_i8), npt.NDArray[np.bool])
assert_type(np.isin(AR_M, AR_M, assume_unique=True), npt.NDArray[np.bool])
assert_type(np.isin(AR_f8, AR_i8), npt.NDArray[np.bool])
assert_type(np.isin(AR_f8, AR_LIKE_f8, invert=True), npt.NDArray[np.bool])
assert_type(np.isin(AR_f8_1d, AR_LIKE_f8, invert=True), npt.Array1D[np.bool])

assert_type(np.union1d(AR_i8, AR_i8), npt.Array1D[np.int64])
# NOTE: Mypy incorrectly infers `ndarray[Any, Any]`, but pyright behaves correctly.
assert_type(np.union1d(AR_M, AR_M), npt.Array1D[np.datetime64])  # type: ignore[assert-type]
assert_type(np.union1d(AR_f8, AR_i8), npt.Array1D[Any])

assert_type(np.setdiff1d(AR_i8, AR_i8), npt.Array1D[np.int64])
# NOTE: Mypy incorrectly infers `ndarray[Any, Any]`, but pyright behaves correctly.
assert_type(np.setdiff1d(AR_M, AR_M, assume_unique=True), npt.NDArray[np.datetime64])  # type: ignore[assert-type]
assert_type(np.setdiff1d(AR_f8, AR_i8), npt.Array1D[Any])

###

assert_type(np.unique(AR_f8), npt.Array1D[np.float64])
assert_type(np.unique(AR_f8_1d), npt.Array1D[np.float64])
assert_type(np.unique(AR_LIKE_f8), npt.Array1D[Any])
assert_type(np.unique(AR_f8, axis=0), npt.NDArray[np.float64])
assert_type(np.unique(AR_f8_1d, axis=0), npt.Array1D[np.float64])
assert_type(np.unique(AR_LIKE_f8, axis=0), npt.NDArray[Any])

assert_type(np.unique(AR_f8, return_index=True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, return_index=True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, return_index=True), tuple[npt.Array1D[Any], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8, return_index=True, axis=0), tuple[npt.NDArray[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, return_index=True, axis=0), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, return_index=True, axis=0), tuple[npt.NDArray[Any], npt.Array1D[np.intp]])

assert_type(np.unique(AR_f8, False, True), tuple[npt.Array1D[np.float64], _IntND])
assert_type(np.unique(AR_f8_1d, False, True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, False, True), tuple[npt.Array1D[Any], _IntND])
assert_type(np.unique(AR_f8, False, True, axis=0), tuple[npt.NDArray[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, False, True, axis=0), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, False, True, axis=0), tuple[npt.NDArray[Any], npt.Array1D[np.intp]])

assert_type(np.unique(AR_f8, return_inverse=True), tuple[npt.Array1D[np.float64], _IntND])
assert_type(np.unique(AR_f8_1d, return_inverse=True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, return_inverse=True), tuple[npt.Array1D[Any], _IntND])
assert_type(np.unique(AR_f8, return_inverse=True, axis=0), tuple[npt.NDArray[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, return_inverse=True, axis=0), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, return_inverse=True, axis=0), tuple[npt.NDArray[Any], npt.Array1D[np.intp]])

assert_type(np.unique(AR_f8, False, False, True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, False, False, True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, False, False, True), tuple[npt.Array1D[Any], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8, False, False, True, axis=0), tuple[npt.NDArray[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, False, False, True, axis=0), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, False, False, True, axis=0), tuple[npt.NDArray[Any], npt.Array1D[np.intp]])

assert_type(np.unique(AR_f8, return_counts=True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, return_counts=True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, return_counts=True), tuple[npt.Array1D[Any], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8, return_counts=True, axis=0), tuple[npt.NDArray[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, return_counts=True, axis=0), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, return_counts=True, axis=0), tuple[npt.NDArray[Any], npt.Array1D[np.intp]])

assert_type(
    np.unique(AR_f8, return_index=True, return_inverse=True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], _IntND]
)
assert_type(
    np.unique(AR_f8_1d, return_index=True, return_inverse=True),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(np.unique(AR_LIKE_f8, return_index=True, return_inverse=True), tuple[npt.Array1D[Any], npt.Array1D[np.intp], _IntND])
assert_type(
    np.unique(AR_f8, return_index=True, return_inverse=True, axis=0),
    tuple[npt.NDArray[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_f8_1d, return_index=True, return_inverse=True, axis=0),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_LIKE_f8, return_index=True, return_inverse=True, axis=0),
    tuple[npt.NDArray[Any], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)

assert_type(
    np.unique(AR_f8, return_index=True, return_counts=True),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_f8_1d, return_index=True, return_counts=True),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_LIKE_f8, return_index=True, return_counts=True),
    tuple[npt.Array1D[Any], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_f8, return_index=True, return_counts=True, axis=0),
    tuple[npt.NDArray[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_f8_1d, return_index=True, return_counts=True, axis=0),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_LIKE_f8, return_index=True, return_counts=True, axis=0),
    tuple[npt.NDArray[Any], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)

assert_type(np.unique(AR_f8, True, False, True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, True, False, True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, True, False, True), tuple[npt.Array1D[Any], npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(
    np.unique(AR_f8, True, False, True, axis=0), tuple[npt.NDArray[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]]
)
assert_type(
    np.unique(AR_f8_1d, True, False, True, axis=0), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]]
)
assert_type(np.unique(AR_LIKE_f8, True, False, True, axis=0), tuple[npt.NDArray[Any], npt.Array1D[np.intp], npt.Array1D[np.intp]])

assert_type(np.unique(AR_f8, False, True, True), tuple[npt.Array1D[np.float64], _IntND, npt.Array1D[np.intp]])
assert_type(np.unique(AR_f8_1d, False, True, True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(np.unique(AR_LIKE_f8, False, True, True), tuple[npt.Array1D[Any], _IntND, npt.Array1D[np.intp]])
assert_type(
    np.unique(AR_f8, False, True, True, axis=0), tuple[npt.NDArray[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]]
)
assert_type(
    np.unique(AR_f8_1d, False, True, True, axis=0), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]]
)
assert_type(np.unique(AR_LIKE_f8, False, True, True, axis=0), tuple[npt.NDArray[Any], npt.Array1D[np.intp], npt.Array1D[np.intp]])

assert_type(
    np.unique(AR_f8, return_inverse=True, return_counts=True), tuple[npt.Array1D[np.float64], _IntND, npt.Array1D[np.intp]]
)
assert_type(
    np.unique(AR_f8_1d, return_inverse=True, return_counts=True),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(np.unique(AR_LIKE_f8, return_inverse=True, return_counts=True), tuple[npt.Array1D[Any], _IntND, npt.Array1D[np.intp]])
assert_type(
    np.unique(AR_f8, return_inverse=True, return_counts=True, axis=0),
    tuple[npt.NDArray[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_f8_1d, return_inverse=True, return_counts=True, axis=0),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_LIKE_f8, return_inverse=True, return_counts=True, axis=0),
    tuple[npt.NDArray[Any], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)

assert_type(
    np.unique(AR_f8, True, True, True), tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], _IntND, npt.Array1D[np.intp]]
)
assert_type(
    np.unique(AR_f8_1d, True, True, True),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(np.unique(AR_LIKE_f8, True, True, True), tuple[npt.Array1D[Any], npt.Array1D[np.intp], _IntND, npt.Array1D[np.intp]])
assert_type(
    np.unique(AR_f8, True, True, True, axis=0),
    tuple[npt.NDArray[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_f8_1d, True, True, True, axis=0),
    tuple[npt.Array1D[np.float64], npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(
    np.unique(AR_LIKE_f8, True, True, True, axis=0),
    tuple[npt.NDArray[Any], npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)

###

assert_type(np.unique_all(AR_f8_1d).values, npt.Array1D[np.float64])
assert_type(np.unique_all(AR_f8_1d).indices, npt.Array1D[np.intp])
assert_type(np.unique_all(AR_f8_1d).inverse_indices, npt.Array1D[np.intp])
assert_type(np.unique_all(AR_f8_1d).counts, npt.Array1D[np.intp])
assert_type(np.unique_all(_f8).values, npt.Array1D[np.float64])
assert_type(np.unique_all(_f8).inverse_indices, npt.NDArray[np.intp])
assert_type(np.unique_all(AR_LIKE_f8).values, npt.Array1D[Any])
assert_type(np.unique_all(AR_LIKE_f8).inverse_indices, npt.NDArray[np.intp])

assert_type(np.unique_counts(AR_f8).values, npt.Array1D[np.float64])
assert_type(np.unique_counts(AR_f8).counts, npt.Array1D[np.intp])
assert_type(np.unique_counts(AR_LIKE_f8).values, npt.Array1D[Any])
assert_type(np.unique_counts(AR_LIKE_f8).counts, npt.Array1D[np.intp])

assert_type(np.unique_inverse(AR_f8_1d).values, npt.Array1D[np.float64])
assert_type(np.unique_inverse(AR_f8_1d).inverse_indices, npt.Array1D[np.intp])
assert_type(np.unique_inverse(_f8).values, npt.Array1D[np.float64])
assert_type(np.unique_inverse(_f8).inverse_indices, npt.NDArray[np.intp])
assert_type(np.unique_inverse(AR_LIKE_f8).values, npt.Array1D[Any])
assert_type(np.unique_inverse(AR_LIKE_f8).inverse_indices, npt.NDArray[np.intp])

assert_type(np.unique_values(AR_f8), npt.Array1D[np.float64])
assert_type(np.unique_values(AR_LIKE_f8), npt.Array1D[Any])
