from types import EllipsisType
from typing import Any, Literal, assert_type

import numpy as np
import numpy.typing as npt

AR_LIKE_b: list[bool]
AR_LIKE_i: list[int]
AR_LIKE_f: list[float]
AR_LIKE_c: list[complex]
AR_LIKE_S: list[bytes]
AR_LIKE_U: list[str]
AR_LIKE_O: list[object]

AR_i8: npt.NDArray[np.int64]
AR_i8_1d: np.ndarray[tuple[int], np.dtype[np.int64]]
AR_i8_2d: np.ndarray[tuple[int, int], np.dtype[np.int64]]
AR_i8_3d: np.ndarray[tuple[int, int, int], np.dtype[np.int64]]
AR_i8_4d: np.ndarray[tuple[int, int, int, int], np.dtype[np.int64]]
AR_i8_5d: np.ndarray[tuple[int, int, int, int, int], np.dtype[np.int64]]
AR_f4: npt.NDArray[np.float32]
AR_O: npt.NDArray[np.object_]
AR_f4_1d: np.ndarray[tuple[int], np.dtype[np.float32]]
AR_b_1d: np.ndarray[tuple[int], np.dtype[np.bool]]

_i64: np.int64

type _IntND = npt.NDArray[np.intp]

assert_type(np.ndenumerate(AR_i8), np.ndenumerate[np.int64])
assert_type(np.ndenumerate(AR_LIKE_f), np.ndenumerate[np.float64])
assert_type(np.ndenumerate(AR_LIKE_U), np.ndenumerate[np.str_])
assert_type(np.ndenumerate(AR_LIKE_O), np.ndenumerate[Any])

assert_type(next(np.ndenumerate(AR_i8)), tuple[tuple[Any, ...], np.int64])
assert_type(next(np.ndenumerate(AR_LIKE_f)), tuple[tuple[Any, ...], np.float64])
assert_type(next(np.ndenumerate(AR_LIKE_U)), tuple[tuple[Any, ...], np.str_])
assert_type(next(np.ndenumerate(AR_LIKE_O)), tuple[tuple[Any, ...], Any])

assert_type(iter(np.ndenumerate(AR_i8)), np.ndenumerate[np.int64])
assert_type(iter(np.ndenumerate(AR_LIKE_f)), np.ndenumerate[np.float64])
assert_type(iter(np.ndenumerate(AR_LIKE_U)), np.ndenumerate[np.str_])
assert_type(iter(np.ndenumerate(AR_LIKE_O)), np.ndenumerate[Any])

assert_type(np.ndindex(1, 2, 3), np.ndindex)
assert_type(np.ndindex((1, 2, 3)), np.ndindex)
assert_type(iter(np.ndindex(1, 2, 3)), np.ndindex)
assert_type(next(np.ndindex(1, 2, 3)), tuple[Any, ...])

assert_type(np.unravel_index(AR_i8, AR_i8.shape), tuple[_IntND, ...])
assert_type(np.unravel_index(AR_i8, 42), tuple[_IntND])
assert_type(np.unravel_index(AR_i8_2d, (7, 6)), tuple[npt.Array2D[np.intp], npt.Array2D[np.intp]])
assert_type(np.unravel_index(AR_i8, (6, 7, 8)), tuple[_IntND, _IntND, _IntND])
assert_type(
    np.unravel_index(AR_i8_2d, AR_i8_4d.shape),
    tuple[npt.Array2D[np.intp], npt.Array2D[np.intp], npt.Array2D[np.intp], npt.Array2D[np.intp]],
)
assert_type(np.unravel_index(AR_i8, AR_i8_5d.shape), tuple[_IntND, ...])
assert_type(np.unravel_index(1621, AR_i8.shape), tuple[np.intp, ...])
assert_type(np.unravel_index(1621, (42,)), tuple[np.intp])
assert_type(np.unravel_index(1621, (7, 6)), tuple[np.intp, np.intp])
assert_type(np.unravel_index(1621, (6, 7, 8)), tuple[np.intp, np.intp, np.intp])
assert_type(np.unravel_index(1621, (6, 7, 8, 9)), tuple[np.intp, np.intp, np.intp, np.intp])
assert_type(np.unravel_index(1621, [6, 7, 8]), tuple[np.intp, ...])
assert_type(np.unravel_index(AR_LIKE_i, AR_i8.shape), tuple[npt.Array1D[np.intp], ...])
assert_type(np.unravel_index(AR_LIKE_i, 42), tuple[npt.Array1D[np.intp]])
assert_type(np.unravel_index(1621, AR_i8), tuple[np.intp, ...])
assert_type(np.unravel_index([AR_LIKE_i], (6, 7, 8, 9)), tuple[_IntND, _IntND, _IntND, _IntND])
assert_type(np.unravel_index([31, 41, 13], (7, 6), order="F"), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(np.unravel_index(AR_LIKE_i, (6, 7, 8)), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(
    np.unravel_index(AR_LIKE_i, (6, 7, 8, 9)),
    tuple[npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp]],
)
assert_type(np.unravel_index(AR_LIKE_i, [6, 7, 8]), tuple[npt.Array1D[np.intp], ...])
assert_type(np.unravel_index([AR_LIKE_i], AR_i8.shape), tuple[_IntND, ...])
assert_type(np.unravel_index([AR_LIKE_i], 42), tuple[_IntND])
assert_type(np.unravel_index([AR_LIKE_i], (7, 6)), tuple[_IntND, _IntND])
assert_type(np.unravel_index([AR_LIKE_i], (6, 7, 8)), tuple[_IntND, _IntND, _IntND])
assert_type(np.unravel_index([AR_LIKE_i], [6, 7, 8]), tuple[_IntND, ...])

assert_type(np.ravel_multi_index((AR_i8, AR_i8), (7, 6)), _IntND | Any)
assert_type(np.ravel_multi_index((AR_i8_1d, AR_i8_1d), (7, 6)), npt.Array1D[np.intp])
assert_type(np.ravel_multi_index((AR_i8_1d, 1), (7, 6)), _IntND | Any)
assert_type(np.ravel_multi_index((AR_i8_2d, AR_i8_2d), (7, 6)), npt.Array2D[np.intp])
assert_type(np.ravel_multi_index(AR_LIKE_i, (7, 6), mode=("clip", "wrap"), order="F"), np.intp)

assert_type(np.mgrid[0:5], np.ndarray[tuple[int], np.dtype[np.int_]])
assert_type(np.mgrid[0:1:5j], np.ndarray[tuple[int], np.dtype[np.float64 | Any]])
assert_type(np.mgrid[_i64:_i64], np.ndarray[tuple[int], np.dtype[Any]])
assert_type(np.mgrid[0:5, 0:3], np.ndarray[tuple[int, int, int], np.dtype[np.int_]])
assert_type(np.mgrid[0:5, 0:3:0.5], np.ndarray[tuple[int, int, int], np.dtype[np.float64 | Any]])
assert_type(np.mgrid[_i64:_i64, 0:3], np.ndarray[tuple[int, int, int], np.dtype[Any]])
assert_type(np.mgrid[0:5, 0:3, 0:2], np.ndarray[tuple[int, int, int, int], np.dtype[np.int_]])
assert_type(np.mgrid[-1:1:10j, -1:1:10j, -1:1:3j], np.ndarray[tuple[int, int, int, int], np.dtype[np.float64 | Any]])
assert_type(np.mgrid[_i64:_i64, 0:3, 0:2], np.ndarray[tuple[int, int, int, int], np.dtype[Any]])
assert_type(np.mgrid[0:5, 0:3, 0:2, 0:2], npt.NDArray[Any])

assert_type(np.ogrid[0:5], np.ndarray[tuple[int], np.dtype[np.int_]])
assert_type(np.ogrid[0:1:5j], np.ndarray[tuple[int], np.dtype[np.float64 | Any]])
assert_type(np.ogrid[_i64:_i64], np.ndarray[tuple[int], np.dtype[Any]])
assert_type(np.ogrid[0:5, 0:3], tuple[npt.Array2D[np.intp], npt.Array2D[np.intp]])
assert_type(np.ogrid[0:5, 0:3:0.5], tuple[npt.Array2D[np.float64 | Any], npt.Array2D[np.float64 | Any]])
assert_type(np.ogrid[_i64:_i64, 0:3], tuple[npt.Array2D[Any], npt.Array2D[Any]])
assert_type(np.ogrid[0:5, 0:3, 0:2], tuple[npt.Array3D[np.intp], npt.Array3D[np.intp], npt.Array3D[np.intp]])
assert_type(
    np.ogrid[-1:1:10j, -1:1:10j, -1:1:3j],
    tuple[npt.Array3D[np.float64 | Any], npt.Array3D[np.float64 | Any], npt.Array3D[np.float64 | Any]],
)
assert_type(np.ogrid[_i64:_i64, 0:3, 0:2], tuple[npt.Array3D[Any], npt.Array3D[Any], npt.Array3D[Any]])
assert_type(np.ogrid[0:5, 0:3, 0:2, 0:2], tuple[npt.NDArray[Any], ...])

assert_type(np.r_[AR_i8_3d], npt.Array3D[np.int64])
assert_type(np.r_[AR_i8_2d, AR_i8_2d], npt.Array2D[np.int64])
assert_type(np.r_[AR_i8, AR_i8], npt.NDArray[np.int64])
assert_type(np.r_[AR_i8_1d], npt.Array1D[np.int64])
assert_type(np.r_[AR_i8_1d, AR_i8_1d], npt.Array1D[np.int64])
assert_type(np.r_[True, AR_b_1d], npt.Array1D[np.bool])
assert_type(np.r_[0, AR_i8_1d, 1], npt.Array1D[np.int_ | Any])
assert_type(np.r_[AR_i8_1d, [1, 2]], npt.Array1D[np.int_ | Any])
assert_type(np.r_[0:1], npt.Array1D[np.int_ | Any])
assert_type(np.r_[[1, 2], 3], npt.Array1D[np.int_ | Any])
assert_type(np.r_[AR_i8_1d, 1.5], npt.Array1D[np.float64 | Any])
assert_type(np.r_[AR_f4_1d, 0:1], npt.Array1D[np.float64 | Any])
assert_type(np.r_[0:1:5j], npt.Array1D[np.float64 | Any])
assert_type(np.r_[[1.0], 0.5:2, 1], npt.Array1D[np.float64 | Any])
assert_type(np.r_[AR_i8_1d, 1j], npt.Array1D[np.complex128 | Any])
assert_type(np.r_[1j, 0.5], npt.Array1D[np.complex128 | Any])
assert_type(np.r_["-1", AR_i8_2d, AR_i8_2d], npt.NDArray[Any])

assert_type(np.c_[AR_i8_3d], npt.Array3D[np.int64])
assert_type(np.c_[AR_i8_3d, AR_i8_3d], npt.Array3D[np.int64])
assert_type(np.c_[AR_i8, AR_i8], npt.NDArray[np.int64])
assert_type(np.c_[AR_i8_1d], npt.Array2D[np.int64])
assert_type(np.c_[AR_i8_2d, AR_i8_1d], npt.Array2D[np.int64])
assert_type(np.c_[AR_b_1d, AR_LIKE_b], npt.Array2D[np.bool])
assert_type(np.c_[AR_i8_1d, [1, 2]], npt.Array2D[np.int_ | Any])
assert_type(np.c_[0:1], npt.Array2D[np.int_ | Any])
assert_type(np.c_[1, 2], npt.Array2D[np.int_ | Any])
assert_type(np.c_[AR_f4_1d, 0:1], npt.Array2D[np.float64 | Any])
assert_type(np.c_[0:1:5j], npt.Array2D[np.float64 | Any])
assert_type(np.c_[1j, 0.5], npt.Array2D[np.complex128 | Any])
assert_type(np.c_["-1", AR_i8_1d, AR_i8_1d], npt.NDArray[Any])

assert_type(np.index_exp[0:1], tuple[slice[int, int, None]])
assert_type(np.index_exp[0:1, None:3], tuple[slice[int, int, None], slice[None, int, None]])
assert_type(np.index_exp[0, 0:1, ..., [0, 1, 3]], tuple[Literal[0], slice[int, int, None], EllipsisType, list[int]])

assert_type(np.s_[0:1], slice[int, int, None])
assert_type(np.s_[0:1, None:3], tuple[slice[int, int, None], slice[None, int, None]])
assert_type(np.s_[0, 0:1, ..., [0, 1, 3]], tuple[Literal[0], slice[int, int, None], EllipsisType, list[int]])

assert_type(np.ix_(AR_LIKE_b), tuple[np.ndarray[tuple[int], np.dtype[np.int_]]])
assert_type(np.ix_(AR_LIKE_i), tuple[np.ndarray[tuple[int], np.dtype[np.int_]]])
assert_type(np.ix_(AR_f4), tuple[np.ndarray[tuple[int], np.dtype[np.float32]]])
assert_type(
    np.ix_(AR_LIKE_b, AR_LIKE_b),
    tuple[
        np.ndarray[tuple[int, int], np.dtype[np.int_]],
        np.ndarray[tuple[int, int], np.dtype[np.int_]],
    ],
)
assert_type(
    np.ix_(AR_LIKE_i, AR_LIKE_i),
    tuple[
        np.ndarray[tuple[int, int], np.dtype[np.int_]],
        np.ndarray[tuple[int, int], np.dtype[np.int_]],
    ],
)
assert_type(
    np.ix_(AR_f4, AR_f4),
    tuple[
        np.ndarray[tuple[int, int], np.dtype[np.float32]],
        np.ndarray[tuple[int, int], np.dtype[np.float32]],
    ],
)
assert_type(
    np.ix_(AR_LIKE_b, AR_LIKE_b, AR_LIKE_b),
    tuple[
        np.ndarray[tuple[int, int, int], np.dtype[np.int_]],
        np.ndarray[tuple[int, int, int], np.dtype[np.int_]],
        np.ndarray[tuple[int, int, int], np.dtype[np.int_]],
    ],
)
assert_type(
    np.ix_(AR_LIKE_i, AR_LIKE_i, AR_LIKE_i),
    tuple[
        np.ndarray[tuple[int, int, int], np.dtype[np.int_]],
        np.ndarray[tuple[int, int, int], np.dtype[np.int_]],
        np.ndarray[tuple[int, int, int], np.dtype[np.int_]],
    ],
)
assert_type(
    np.ix_(AR_f4, AR_f4, AR_f4),
    tuple[
        np.ndarray[tuple[int, int, int], np.dtype[np.float32]],
        np.ndarray[tuple[int, int, int], np.dtype[np.float32]],
        np.ndarray[tuple[int, int, int], np.dtype[np.float32]],
    ],
)
assert_type(
    np.ix_(AR_LIKE_b, AR_LIKE_b, AR_LIKE_b, AR_LIKE_b),
    tuple[npt.NDArray[np.int_], ...],
)
assert_type(
    np.ix_(AR_LIKE_i, AR_LIKE_i, AR_LIKE_i, AR_LIKE_b),
    tuple[npt.NDArray[np.int_], ...],
)
assert_type(
    np.ix_(AR_f4, AR_f4, AR_f4, AR_f4),
    tuple[npt.NDArray[np.float32], ...],
)
assert_type(np.ix_(AR_LIKE_f), tuple[npt.NDArray[np.float64], ...])
assert_type(np.ix_(AR_LIKE_c), tuple[npt.NDArray[np.complex128], ...])
assert_type(np.ix_(AR_LIKE_S), tuple[npt.NDArray[np.bytes_], ...])
assert_type(np.ix_(AR_LIKE_U), tuple[npt.NDArray[np.str_], ...])

assert_type(np.fill_diagonal(AR_i8, 5), None)

assert_type(np.diag_indices(4), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(np.diag_indices(4, 0), tuple[()])
assert_type(np.diag_indices(4, 1), tuple[npt.Array1D[np.intp]])
assert_type(np.diag_indices(4, 2), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(np.diag_indices(4, 3), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(np.diag_indices(4, 4), tuple[npt.Array1D[np.intp], ...])

assert_type(np.diag_indices_from(AR_i8), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp], *tuple[npt.Array1D[np.intp], ...]])
assert_type(np.diag_indices_from(AR_i8_2d), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(np.diag_indices_from(AR_i8_3d), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp]])
assert_type(
    np.diag_indices_from(AR_i8_4d), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp], npt.Array1D[np.intp]]
)
assert_type(np.diag_indices_from(AR_i8_5d), tuple[npt.Array1D[np.intp], npt.Array1D[np.intp], *tuple[npt.Array1D[np.intp], ...]])
