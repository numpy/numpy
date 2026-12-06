from collections.abc import Callable
from fractions import Fraction
from typing import Any, Literal, Never, assert_type, type_check_only

import numpy as np
import numpy.typing as npt
from numpy._globals import _NoValueType

type _Tuple2[T] = tuple[T, T]
type _Tuple3[T] = tuple[T, T, T]

u1: np.uint8
f8: np.float64
f10: np.longdouble
c8: np.complex64
AR_LIKE_b: list[bool]
AR_LIKE_i8: list[int]
AR_LIKE_f8: list[float]
AR_LIKE_c16: list[complex]
AR_LIKE_O: list[Fraction]
AR_LIKE_b_2d: list[list[bool]]
AR_LIKE_i8_2d: list[list[int]]
AR_LIKE_f8_2d: list[list[float]]
AR_LIKE_c16_2d: list[list[complex]]
AR_LIKE_u1_3d: list[list[list[np.uint8]]]
AR_LIKE_f10_3d: list[list[list[np.longdouble]]]
AR_LIKE_c16_3d: list[list[list[complex]]]
AR_LIKE_c16_4d: list[list[list[list[complex]]]]

AR_u1: npt.NDArray[np.uint8]
AR_i8: npt.NDArray[np.int64]
AR_f2: npt.NDArray[np.float16]
AR_f4: npt.NDArray[np.float32]
AR_f8: npt.NDArray[np.float64]
AR_f10: npt.NDArray[np.longdouble]
AR_c8: npt.NDArray[np.complex64]
AR_c16: npt.NDArray[np.complex128]
AR_c20: npt.NDArray[np.clongdouble]
AR_m: npt.NDArray[np.timedelta64]
AR_M: npt.NDArray[np.datetime64]
AR_O: npt.NDArray[np.object_[int]]
AR_O_1d: npt.Array1D[np.object_[int]]
AR_b: npt.NDArray[np.bool]
AR_U: npt.NDArray[np.str_]
CHAR_AR_U: np.char.chararray[tuple[int], np.dtype[np.str_]]  # type: ignore[deprecated]
MAR_f8_1d: np.ma.MaskedArray[tuple[int], np.dtype[np.float64]]
MAR_c16_1d: np.ma.MaskedArray[tuple[int], np.dtype[np.complex128]]

AR_i8_2d: npt.Array2D[np.int64]
AR_i8_3d: npt.Array3D[np.int64]
AR_i8_4d: npt.Array4D[np.int64]
AR_f8_0d: np.ndarray[tuple[()], np.dtype[np.float64]]
AR_f8_1d: npt.Array1D[np.float64]
AR_f8_2d: npt.Array2D[np.float64]
AR_f8_3d: npt.Array3D[np.float64]
AR_f8_4d: npt.Array4D[np.float64]
AR_c16_1d: npt.Array1D[np.complex128]
AR_M_3d: npt.Array3D[np.datetime64[int]]
AR_M_4d: npt.Array4D[np.datetime64[int]]

AR_f8_list: list[np.float64]
AR_b_list: list[npt.NDArray[np.bool]]

@type_check_only
class _ArrayLikeComplex64:
    def __array__(self) -> npt.NDArray[np.complex64]: ...

@type_check_only
def func(a: np.ndarray, posarg: bool = ..., /, arg: int = ..., *, kwarg: str = ...) -> np.ndarray: ...
@type_check_only
def func_f8(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

###

# vectorize

_fn1_f4: Callable[[float], np.float32]
_fn1_b: Callable[[float], bool]
_fn1_i: Callable[[float], int]
_fn1_f: Callable[[float], float]
_fn1_c: Callable[[float], complex]
_fn1_U: Callable[[float], str]
_fn1_O: Callable[[float], Fraction]
_fn1_Any: Callable[[float], Any]
_fn1_f_i: Callable[[float], tuple[float, int]]
_fn2_f: Callable[[float, float], float]
_fn3_f: Callable[[float, float, float], float]

_vf1 = np.vectorize(_fn1_f)
_vf2 = np.vectorize(_fn2_f)
_vf3 = np.vectorize(_fn3_f)

_vf: np.vectorize
assert_type(_vf.pyfunc, Callable[..., Any])
assert_type(_vf.cache, bool)
assert_type(_vf.signature, str | None)
assert_type(_vf.otypes, str | None)
assert_type(_vf.excluded, set[int | str])
assert_type(_vf.__doc__, str | None)
assert_type(np.vectorize(otypes="d"), np.vectorize[Never, _NoValueType])
assert_type(np.vectorize(_fn1_f, signature="(n)->()"), np.vectorize[Any, Callable[[], object]])
assert_type(np.vectorize(_fn1_f_i, signature="()->(),()"), np.vectorize[Any, Callable[[], tuple[Any, ...]]])
assert_type(np.vectorize(_fn1_O, signature="()->()"), np.vectorize[Any, Callable[[], object]])
assert_type(np.vectorize(_fn1_f, "d"), np.vectorize[Any, Callable[[float], float]])
assert_type(np.vectorize(_fn1_f_i, "dl"), np.vectorize[Any, Callable[[], tuple[Any, ...]]])
assert_type(np.vectorize(_fn1_O, "O"), np.vectorize[Any, Callable[[float], Fraction]])
assert_type(np.vectorize(_fn1_f4), np.vectorize[np.float32, Callable[..., np.float32]])
assert_type(np.vectorize(_fn1_b), np.vectorize[np.bool, Callable[[float], bool]])
assert_type(np.vectorize(_fn1_i), np.vectorize[np.int_, Callable[[float], int]])
assert_type(_vf1, np.vectorize[np.float64, Callable[[float], float]])
assert_type(
    np.vectorize(_fn1_f, doc="doc", excluded=(), cache=True, signature=None),
    np.vectorize[np.float64, Callable[[float], float]],
)
assert_type(np.vectorize(_fn1_c), np.vectorize[np.complex128, Callable[[float], complex]])
assert_type(np.vectorize(_fn1_U), np.vectorize[np.str_, Callable[[float], str]])
assert_type(np.vectorize(_fn1_f_i), np.vectorize[Any, Callable[[], tuple[Any, ...]]])
assert_type(np.vectorize(_fn1_O), np.vectorize[Any, Callable[[float], Fraction]])

assert_type(np.vectorize(otypes="d")(_fn1_f), np.vectorize[Any, Callable[[float], float]])
assert_type(np.vectorize(otypes="dl")(_fn1_f_i), np.vectorize[Any, Callable[[], tuple[Any, ...]]])
assert_type(np.vectorize(otypes="O")(_fn1_O), np.vectorize[Any, Callable[[float], Fraction]])
assert_type(_vf1(1.0), npt.Array0D[np.float64])
assert_type(_vf1(AR_f8_1d), npt.Array1D[np.float64])
assert_type(_vf2(1.0, 2.0), npt.Array0D[np.float64])
assert_type(_vf2(AR_f8_2d, 1.0), npt.Array2D[np.float64])
assert_type(_vf2(1.0, AR_f8_2d), npt.Array2D[np.float64])
assert_type(_vf2(AR_f8, AR_f8_1d), npt.NDArray[np.float64])
assert_type(_vf2(AR_f8_1d, AR_f8), npt.NDArray[np.float64])
assert_type(_vf2(AR_f8_1d, AR_f8_1d), npt.Array1D[np.float64])
assert_type(_vf2(AR_f8_1d, AR_f8_2d), npt.Array2D[np.float64])
assert_type(_vf2(AR_f8_2d, AR_f8_1d), npt.Array2D[np.float64])
assert_type(_vf2(AR_f8_2d, AR_f8_3d), npt.Array3D[np.float64])
assert_type(_vf2(AR_f8_3d, AR_f8_1d), npt.Array3D[np.float64])
assert_type(_vf3(1.0, 2.0, 3.0), npt.Array0D[np.float64])
assert_type(_vf3(AR_f8_2d, 2.0, AR_f8_2d), npt.Array2D[np.float64])
assert_type(_vf1(AR_LIKE_f8), npt.NDArray[Any])
assert_type(_vf1(AR_f8_1d, AR_f8_1d), npt.NDArray[Any])
assert_type(np.vectorize(_fn1_Any)(AR_LIKE_f8), npt.NDArray[Any])
assert_type(np.vectorize(_fn1_f_i)(AR_f8_2d), Any)
assert_type(np.vectorize(_fn1_f, signature="(n)->()")(AR_f8_2d), npt.NDArray[Any])

_any: Any
assert_type(np.vectorize(_any), np.vectorize[Any, Any])

# rot90
assert_type(np.rot90(AR_f8_1d), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.rot90(AR_f8, k=2), npt.NDArray[np.float64])
assert_type(np.rot90(AR_LIKE_f8, axes=(0, 1)), np.ndarray)
assert_type(np.rot90(AR_f8, 1, [0, 1]), npt.NDArray[np.float64])
assert_type(np.rot90(AR_f8, np.int_(1)), npt.NDArray[np.float64])

# flip
assert_type(np.flip(AR_f8_1d), npt.Array1D[np.float64])
assert_type(np.flip(AR_LIKE_b), npt.Array1D[np.bool])
assert_type(np.flip(AR_LIKE_b_2d), npt.Array2D[np.bool])
assert_type(np.flip(AR_LIKE_i8), npt.Array1D[np.int_])
assert_type(np.flip(AR_LIKE_i8_2d), npt.Array2D[np.int_])
assert_type(np.flip(AR_f8_list), npt.Array1D[np.float64])
assert_type(np.flip(AR_LIKE_f8, axis=0), npt.Array1D[np.float64])
assert_type(np.flip(AR_LIKE_f8_2d, axis=(0, 1)), npt.Array2D[np.float64])
assert_type(np.flip(AR_LIKE_c16), npt.Array1D[np.complex128])
assert_type(np.flip(AR_LIKE_c16_2d), npt.Array2D[np.complex128])
assert_type(np.flip(AR_b_list), npt.NDArray[np.bool])

# iterable
assert_type(np.iterable(1), bool)
assert_type(np.iterable([1]), bool)

# average
assert_type(np.average(AR_i8), np.float64)
assert_type(np.average(AR_i8, axis=0), npt.NDArray[np.float64] | Any)
assert_type(np.average(AR_i8_2d, axis=0), npt.Array1D[np.float64])
assert_type(np.average(AR_i8_3d, axis=0), npt.Array2D[np.float64])
assert_type(np.average(AR_i8_2d, keepdims=True), npt.Array2D[np.float64])
assert_type(np.average(AR_i8_2d, axis=(0, 1)), npt.NDArray[np.float64] | Any)
assert_type(np.average(AR_i8, returned=True), tuple[np.float64, np.float64])
assert_type(np.average(AR_i8_2d, axis=0, returned=True), tuple[npt.NDArray[np.float64] | Any, npt.NDArray[np.float64] | Any])
assert_type(np.average(AR_LIKE_i8_2d, axis=0), npt.Array1D[np.float64])
assert_type(np.average(AR_f8), np.float64)
assert_type(np.average(AR_f8, axis=0), npt.NDArray[np.float64] | Any)
assert_type(np.average(AR_f8_1d, axis=0), np.float64)
assert_type(np.average(AR_f8_2d, axis=0), npt.Array1D[np.float64])
assert_type(np.average(AR_f8_3d, axis=0), npt.Array2D[np.float64])
assert_type(np.average(AR_f8_2d, keepdims=True), npt.Array2D[np.float64])
assert_type(np.average(AR_f8_2d, axis=(0, 1)), npt.NDArray[np.float64] | Any)
assert_type(np.average(AR_f8, returned=True), tuple[np.float64, np.float64])
assert_type(np.average(AR_f8_2d, axis=0, returned=True), tuple[npt.NDArray[np.float64] | Any, npt.NDArray[np.float64] | Any])
assert_type(np.average(AR_LIKE_f8), np.float64)
assert_type(np.average(AR_LIKE_f8, weights=AR_f8), np.float64)
assert_type(np.average(AR_LIKE_f8, axis=0), np.float64)
assert_type(np.average(AR_LIKE_f8, keepdims=True), npt.NDArray[np.float64])
assert_type(np.average(AR_LIKE_f8, returned=True), tuple[np.float64, np.float64])
assert_type(np.average(AR_LIKE_f8, keepdims=True, returned=True), tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]])
assert_type(np.average(AR_LIKE_c16), np.complex128)
assert_type(np.average(AR_LIKE_c16, axis=0), np.complex128)
assert_type(np.average(AR_LIKE_c16_2d, axis=0), npt.Array1D[np.complex128])
assert_type(np.average(AR_LIKE_c16, keepdims=True), npt.NDArray[np.complex128])
assert_type(np.average(AR_O), Any)
assert_type(np.average(AR_O, axis=0), npt.NDArray[Any] | Any)
assert_type(np.average(AR_O, keepdims=True), npt.NDArray[Any])
assert_type(np.average(AR_O, returned=True), tuple[Any, Any])
assert_type(np.average(AR_O, axis=0, returned=True), tuple[npt.NDArray[Any] | Any, npt.NDArray[Any] | Any])
assert_type(np.average(AR_O, keepdims=True, returned=True), tuple[npt.NDArray[Any], npt.NDArray[Any]])

# asarray_chkfinite
assert_type(np.asarray_chkfinite(AR_f8_1d), npt.Array1D[np.float64])
assert_type(np.asarray_chkfinite(AR_f8_2d, dtype=np.float32), npt.Array2D[np.float32])
assert_type(np.asarray_chkfinite(AR_f8_2d, dtype=float), np.ndarray[tuple[int, int], np.dtype])
assert_type(np.asarray_chkfinite(MAR_f8_1d), npt.Array1D[np.float64])
assert_type(np.asarray_chkfinite(AR_f8_list), npt.NDArray[np.float64])
assert_type(np.asarray_chkfinite(AR_LIKE_O), npt.NDArray[Any])
assert_type(np.asarray_chkfinite(AR_LIKE_b), npt.Array1D[np.bool])
assert_type(np.asarray_chkfinite(AR_LIKE_i8), npt.Array1D[np.int_])
assert_type(np.asarray_chkfinite(AR_LIKE_f8), npt.Array1D[np.float64])
assert_type(np.asarray_chkfinite(AR_LIKE_c16), npt.Array1D[np.complex128])
assert_type(np.asarray_chkfinite(AR_LIKE_f8, dtype=np.float32), npt.Array1D[np.float32])
assert_type(np.asarray_chkfinite(AR_LIKE_f8, dtype=float), npt.Array1D[Any])
assert_type(np.asarray_chkfinite(AR_LIKE_f8_2d, dtype=np.float32), npt.NDArray[np.float32])
assert_type(np.asarray_chkfinite(AR_LIKE_f8_2d, dtype=float), npt.NDArray[Any])

# piecewise
assert_type(np.piecewise(AR_f8_1d, AR_b, [-1.0, 1.0]), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.piecewise(AR_f8_1d, AR_b, [func]), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.piecewise(AR_f8, AR_b, [func]), npt.NDArray[np.float64])
assert_type(np.piecewise(AR_f8, AR_b, [func_f8]), npt.NDArray[np.float64])
assert_type(np.piecewise(AR_f8, AR_b_list, [func]), npt.NDArray[np.float64])
assert_type(np.piecewise(AR_f8, AR_b_list, [func_f8]), npt.NDArray[np.float64])
assert_type(np.piecewise(AR_f8, AR_b_list, [func], True, -1, kwarg=""), npt.NDArray[np.float64])
assert_type(np.piecewise(AR_f8, AR_b_list, [func], True, arg=-1, kwarg=""), npt.NDArray[np.float64])
assert_type(np.piecewise(AR_LIKE_f8, AR_b_list, [func]), np.ndarray)
assert_type(np.piecewise(AR_LIKE_f8, AR_b_list, [func_f8]), npt.NDArray[np.float64])

# extract
assert_type(np.extract(AR_i8, AR_f8), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.extract(AR_i8, AR_LIKE_b), np.ndarray[tuple[int], np.dtype[np.bool]])
assert_type(np.extract(AR_i8, AR_LIKE_i8), np.ndarray[tuple[int], np.dtype[np.int_]])
assert_type(np.extract(AR_i8, AR_LIKE_f8), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.extract(AR_i8, AR_LIKE_c16), np.ndarray[tuple[int], np.dtype[np.complex128]])

# select
assert_type(np.select([AR_b], [AR_f8_1d]), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.select([AR_b], [AR_f8]), npt.NDArray[np.float64])

# places
assert_type(np.place(AR_f8, mask=AR_i8, vals=5.0), None)
assert_type(np.place(AR_f8_2d, [[True, False], [False, True]], 0), None)

# copy
assert_type(np.copy(AR_LIKE_f8), np.ndarray)
assert_type(np.copy(AR_U), npt.NDArray[np.str_])
assert_type(np.copy(CHAR_AR_U, "K", subok=True), np.char.chararray[tuple[int], np.dtype[np.str_]])  # type: ignore[deprecated]
assert_type(np.copy(CHAR_AR_U, subok=True), np.char.chararray[tuple[int], np.dtype[np.str_]])  # type: ignore[deprecated]
assert_type(np.copy(CHAR_AR_U), np.ndarray[tuple[int], np.dtype[np.str_]])

# gradient
assert_type(np.gradient(AR_f8_2d, 1.0, axis=0), npt.Array2D[np.float64])
assert_type(np.gradient(AR_M_3d, axis=0), npt.Array3D[np.timedelta64])
assert_type(np.gradient(AR_f8_2d, axis=(0, 1)), _Tuple2[npt.Array2D[np.float64]])
assert_type(np.gradient(AR_f8_4d, axis=(0, 2, 3)), _Tuple3[npt.Array4D[np.float64]])
assert_type(np.gradient(AR_M_4d, axis=(0, 1)), _Tuple2[npt.Array4D[np.timedelta64]])
assert_type(np.gradient(AR_M_4d, axis=(0, 1, 3)), _Tuple3[npt.Array4D[np.timedelta64]])
assert_type(np.gradient(AR_f8_1d, axis=[0]), npt.Array1D[np.float64] | Any)
assert_type(np.gradient(AR_M_4d, axis=[0, 1]), npt.Array4D[np.timedelta64] | Any)
assert_type(np.gradient(AR_LIKE_f8_2d, axis=(0, 1)), _Tuple2[npt.Array2D[np.float64]])
assert_type(np.gradient(AR_LIKE_f8_2d, axis=0), Any)
assert_type(np.gradient(AR_f8_1d, 1), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(
    np.gradient(AR_f8_2d, [1, 2], [2, 3.5, 4]),
    tuple[
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
    ],
)
assert_type(
    np.gradient(AR_f8_3d),
    tuple[
        np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
    ],
)
assert_type(np.gradient(AR_f8), np.ndarray[tuple[int], np.dtype[np.float64]] | Any)
assert_type(np.gradient(AR_LIKE_f8, edge_order=2), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.gradient(AR_LIKE_c16, axis=0), np.ndarray[tuple[int], np.dtype[np.complex128]])

# diff
AR_f8_fixed: np.ndarray[tuple[Literal[3]], np.dtype[np.float64]]
AR_M_fixed: np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.datetime64[int]]]
assert_type(np.diff(AR_f8_fixed), npt.Array1D[np.float64])
assert_type(np.diff(AR_M_fixed, axis=1), npt.Array2D[np.timedelta64])
assert_type(np.diff(AR_f8_fixed, n=0), np.ndarray[tuple[Literal[3]], np.dtype[np.float64]])
assert_type(np.diff("git", n=0), str)
assert_type(np.diff(AR_f8), npt.NDArray[np.float64])
assert_type(np.diff(AR_f8_1d, axis=0), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.diff(AR_f8_2d, axis=0), np.ndarray[tuple[int, int], np.dtype[np.float64]])
assert_type(np.diff(AR_LIKE_f8, prepend=1.5), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.diff(AR_c16), npt.NDArray[np.complex128])
assert_type(np.diff(AR_c16_1d), np.ndarray[tuple[int], np.dtype[np.complex128]])
assert_type(np.diff(AR_LIKE_c16), np.ndarray[tuple[int], np.dtype[np.complex128]])
assert_type(np.diff(AR_i8_2d), np.ndarray[tuple[int, int], np.dtype[np.int64]])
assert_type(np.diff(AR_b), npt.NDArray[np.bool])

# interp
assert_type(np.interp(1, [1], AR_f8), np.float64)
assert_type(np.interp(1, [1], [1]), np.float64)
assert_type(np.interp(1, [1], AR_c16), np.complex128)
assert_type(np.interp(1, [1], [1j]), np.complex128)
assert_type(np.interp([1], [1], AR_f8), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.interp([1], [1], [1]),  np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.interp([1], [1], AR_c16), np.ndarray[tuple[int], np.dtype[np.complex128]])
assert_type(np.interp([1], [1], [1j]), np.ndarray[tuple[int], np.dtype[np.complex128]])

# angle
assert_type(np.angle(1), np.float64)
assert_type(np.angle(1, deg=True), np.float64)
assert_type(np.angle(1j), np.float64)
assert_type(np.angle(f8), np.float64)
assert_type(np.angle(AR_b), npt.NDArray[np.float64])
assert_type(np.angle(AR_u1), npt.NDArray[np.float64])
assert_type(np.angle(AR_i8), npt.NDArray[np.float64])
assert_type(np.angle(AR_f2), npt.NDArray[np.float16])
assert_type(np.angle(AR_f4), npt.NDArray[np.float32])
assert_type(np.angle(AR_c8), npt.NDArray[np.float32])
assert_type(np.angle(AR_f8), npt.NDArray[np.float64])
assert_type(np.angle(AR_c16), npt.NDArray[np.float64])
assert_type(np.angle(AR_f10), npt.NDArray[np.longdouble])
assert_type(np.angle(AR_c20), npt.NDArray[np.longdouble])
assert_type(np.angle(AR_f8_1d), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.angle(AR_c16_1d), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.angle(AR_LIKE_b), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.angle(AR_LIKE_i8), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.angle(AR_LIKE_f8), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.angle(AR_LIKE_c16), np.ndarray[tuple[int], np.dtype[np.float64]])

# unwrap
assert_type(np.unwrap(AR_f2), npt.NDArray[np.float16])
assert_type(np.unwrap(AR_f8), npt.NDArray[np.float64])
assert_type(np.unwrap(AR_f10), npt.NDArray[np.longdouble])
assert_type(np.unwrap(AR_O), npt.NDArray[np.object_[int]])
assert_type(np.unwrap(AR_f8_1d), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.unwrap(AR_f8_2d), np.ndarray[tuple[int, int], np.dtype[np.float64]])
assert_type(np.unwrap(AR_f8_3d), np.ndarray[tuple[int, int, int], np.dtype[np.float64]])
assert_type(np.unwrap(AR_LIKE_b), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.unwrap(AR_LIKE_i8), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.unwrap(AR_LIKE_f8), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.unwrap(AR_i8, period=4), npt.NDArray[np.int64])
assert_type(np.unwrap(AR_i8), npt.NDArray[np.float64])

# sort_complex
assert_type(np.sort_complex(AR_u1), npt.NDArray[np.complex64])
assert_type(np.sort_complex(AR_f8_1d), npt.Array1D[np.complex128])
assert_type(np.sort_complex(AR_f10), npt.NDArray[np.clongdouble])
assert_type(np.sort_complex(_ArrayLikeComplex64()), npt.NDArray[np.complex64])
assert_type(np.sort_complex(MAR_c16_1d), npt.Array1D[np.complex128])
assert_type(np.sort_complex([u1]), npt.Array1D[np.complex64])
assert_type(np.sort_complex([[u1]]), npt.Array2D[np.complex64])
assert_type(np.sort_complex(AR_LIKE_u1_3d), npt.NDArray[np.complex64])
assert_type(np.sort_complex([1.0]), npt.Array1D[np.complex128])
assert_type(np.sort_complex([f10]), npt.Array1D[np.clongdouble])
assert_type(np.sort_complex([[f10]]), npt.Array2D[np.clongdouble])
assert_type(np.sort_complex(AR_LIKE_f10_3d), npt.NDArray[np.clongdouble])
assert_type(np.sort_complex([c8]), npt.Array1D[np.complex64])
assert_type(np.sort_complex([[c8]]), npt.Array2D[np.complex64])
assert_type(np.sort_complex([[1j]]), npt.Array2D[np.complex128])
assert_type(np.sort_complex(AR_LIKE_c16_3d), npt.NDArray[np.complex128])

# trim_zeros
assert_type(np.trim_zeros(AR_f8), npt.NDArray[np.float64])
assert_type(np.trim_zeros(AR_f8_1d), npt.Array1D[np.float64])
assert_type(np.trim_zeros(AR_f8_2d), npt.Array2D[np.float64])
assert_type(np.trim_zeros(AR_LIKE_f8), list[float])

# cov
assert_type(np.cov(AR_f8_1d), np.ndarray[tuple[()], np.dtype[np.float64]])
assert_type(np.cov(AR_f8_2d), npt.NDArray[np.float64])
assert_type(np.cov(AR_f8), npt.NDArray[np.float64])
assert_type(np.cov(AR_f8, AR_f8), np.ndarray[tuple[int, int], np.dtype[np.float64]])
assert_type(np.cov(AR_c16, AR_c16), np.ndarray[tuple[int, int], np.dtype[np.complex128]])
assert_type(np.cov(AR_LIKE_f8), np.ndarray[tuple[()], np.dtype[np.float64]])
assert_type(np.cov(AR_LIKE_f8, AR_LIKE_f8), np.ndarray[tuple[int, int], np.dtype[np.float64]])
assert_type(np.cov(AR_LIKE_f8, dtype=np.float16), np.ndarray[tuple[()], np.dtype[np.float16]])
assert_type(np.cov(AR_LIKE_f8, AR_LIKE_f8, dtype=np.float32), np.ndarray[tuple[int, int], np.dtype[np.float32]])
assert_type(np.cov(AR_f8, AR_f8, dtype=float), np.ndarray[tuple[int, int]])
assert_type(np.cov(AR_LIKE_f8, dtype=float), np.ndarray[tuple[()]])
assert_type(np.cov(AR_LIKE_f8, AR_LIKE_f8, dtype=float), np.ndarray[tuple[int, int]])

# corrcoef
assert_type(np.corrcoef(AR_f8_1d), np.float64)
assert_type(np.corrcoef(AR_f8_2d), np.ndarray[tuple[int, int], np.dtype[np.float64]] | np.float64)
assert_type(np.corrcoef(AR_f8), np.ndarray[tuple[int, int], np.dtype[np.float64]] | np.float64)
assert_type(np.corrcoef(AR_f8, AR_f8), np.ndarray[tuple[int, int], np.dtype[np.float64]])
assert_type(np.corrcoef(AR_c16, AR_c16), np.ndarray[tuple[int, int], np.dtype[np.complex128]])
assert_type(np.corrcoef(AR_LIKE_f8), np.float64)
assert_type(np.corrcoef(AR_LIKE_f8, AR_LIKE_f8), np.ndarray[tuple[int, int], np.dtype[np.float64]])
assert_type(np.corrcoef(AR_LIKE_f8, dtype=np.float16), np.float16)
assert_type(np.corrcoef(AR_LIKE_f8, AR_LIKE_f8, dtype=np.float32), np.ndarray[tuple[int, int], np.dtype[np.float32]])
assert_type(np.corrcoef(AR_f8, AR_f8, dtype=float), np.ndarray[tuple[int, int]])
assert_type(np.corrcoef(AR_LIKE_f8, dtype=float), Any)
assert_type(np.corrcoef(AR_LIKE_f8, AR_LIKE_f8, dtype=float), np.ndarray[tuple[int, int]])

# window functions
assert_type(np.blackman(5), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.bartlett(6), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.hanning(4.5), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.hamming(0), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.kaiser(4, 5.9), np.ndarray[tuple[int], np.dtype[np.float64]])

# i0 (bessel function)
assert_type(np.i0(AR_i8), npt.NDArray[np.float64])

# sinc (cardinal sine function)
assert_type(np.sinc(1.0), np.float64)
assert_type(np.sinc(1j), np.complex128 | Any)
assert_type(np.sinc(AR_f8), npt.NDArray[np.float64])
assert_type(np.sinc(AR_c16), npt.NDArray[np.complex128])
assert_type(np.sinc(AR_LIKE_f8), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.sinc(AR_LIKE_c16), np.ndarray[tuple[int], np.dtype[np.complex128]])

# median
assert_type(np.median(AR_i8), np.float64)
assert_type(np.median(AR_i8, axis=0), npt.NDArray[np.float64] | Any)
assert_type(np.median(AR_i8_2d, axis=0), npt.Array1D[np.float64])
assert_type(np.median(AR_i8_3d, axis=0), npt.Array2D[np.float64])
assert_type(np.median(AR_i8_4d, axis=0), npt.Array3D[np.float64])
assert_type(np.median(AR_i8_2d, keepdims=True), npt.Array2D[np.float64])
assert_type(np.median(AR_LIKE_f8, axis=0), np.float64)
assert_type(np.median(AR_LIKE_f8, keepdims=True), npt.NDArray[np.float64])
assert_type(np.median(AR_LIKE_i8_2d, axis=(0, 1)), npt.NDArray[np.float64] | Any)
assert_type(np.median(AR_f8, keepdims=False), np.float64)
assert_type(np.median(AR_f8, axis=0), npt.NDArray[np.float64] | Any)
assert_type(np.median(AR_f8_1d, axis=0), np.float64)
assert_type(np.median(AR_f8_2d, axis=0), npt.Array1D[np.float64])
assert_type(np.median(AR_f8_3d, axis=0), npt.Array2D[np.float64])
assert_type(np.median(AR_f8_4d, axis=0), npt.Array3D[np.float64])
assert_type(np.median(AR_f8_2d, keepdims=True), npt.Array2D[np.float64])
assert_type(np.median(AR_f8_2d, axis=(0, 1)), npt.NDArray[np.float64] | Any)
assert_type(np.median(AR_f8, out=AR_c16), npt.NDArray[np.complex128])
assert_type(np.median(AR_LIKE_c16), np.complex128)
assert_type(np.median(1j), np.complex128 | Any)
assert_type(np.median(AR_LIKE_c16, axis=0), np.complex128)
assert_type(np.median(AR_LIKE_c16_2d, axis=0), npt.Array1D[np.complex128])
assert_type(np.median(AR_LIKE_c16, keepdims=True), npt.NDArray[np.complex128])
assert_type(np.median(AR_LIKE_c16_2d, axis=(0, 1)), npt.NDArray[np.complex128] | Any)
assert_type(np.median(AR_O), Any)
assert_type(np.median(AR_O_1d, axis=0), Any)

# percentile
assert_type(np.percentile(AR_i8, 50), np.float64)
assert_type(np.percentile(AR_i8_2d, AR_f8_2d), npt.Array2D[np.float64])
assert_type(np.percentile(AR_i8, 50, axis=0), npt.NDArray[np.float64] | Any)
assert_type(np.percentile(AR_i8_2d, 50, axis=0), npt.Array1D[np.float64])
assert_type(np.percentile(AR_i8_2d, [50], axis=0), npt.Array2D[np.float64])
assert_type(np.percentile(AR_i8_3d, 50, axis=0), npt.Array2D[np.float64])
assert_type(np.percentile(AR_i8_3d, [50], axis=0), npt.Array3D[np.float64])
assert_type(np.percentile(AR_i8_4d, 50, axis=0), npt.Array3D[np.float64])
assert_type(np.percentile(AR_i8_4d, [50], axis=0), npt.Array4D[np.float64])
assert_type(np.percentile(AR_i8_2d, 50, keepdims=True), npt.Array2D[np.float64])
assert_type(np.percentile(AR_i8, [[50]]), npt.NDArray[np.float64])
assert_type(np.percentile(AR_i8, [[50]], axis=0), npt.NDArray[np.float64])
assert_type(np.percentile(AR_LIKE_f8, 50, axis=0), np.float64)
assert_type(np.percentile(AR_LIKE_f8, [50], axis=0), npt.Array1D[np.float64])
assert_type(np.percentile(AR_LIKE_f8, 50, keepdims=True), npt.NDArray[np.float64])
assert_type(np.percentile(AR_LIKE_i8_2d, 50, axis=(0, 1)), npt.NDArray[np.float64] | Any)
assert_type(np.percentile(AR_f4, AR_f8, axis=0), npt.NDArray[np.float64])
assert_type(np.percentile(AR_f4, [50]), npt.Array1D[np.float64])
assert_type(np.percentile(AR_f4, [50], axis=0), npt.NDArray[np.float64])
assert_type(np.percentile(AR_f8, 50), np.float64)
assert_type(np.percentile(AR_f8, AR_f8, axis=0), npt.NDArray[np.float64])
assert_type(np.percentile(AR_f8, [50]), npt.Array1D[np.float64])
assert_type(np.percentile(AR_f8, AR_f8_2d), npt.Array2D[np.float64])
assert_type(np.percentile(AR_f8, 50, axis=0), npt.NDArray[np.float64] | Any)
assert_type(np.percentile(AR_f8, [50], axis=0), npt.NDArray[np.float64])
assert_type(np.percentile(AR_f8_1d, 50, axis=0), np.float64)
assert_type(np.percentile(AR_f8_1d, [50], axis=0), npt.Array1D[np.float64])
assert_type(np.percentile(AR_f8_2d, 50, axis=0), npt.Array1D[np.float64])
assert_type(np.percentile(AR_f8_2d, [50], axis=0), npt.Array2D[np.float64])
assert_type(np.percentile(AR_f8_3d, 50, axis=0), npt.Array2D[np.float64])
assert_type(np.percentile(AR_f8_3d, [50], axis=0), npt.Array3D[np.float64])
assert_type(np.percentile(AR_f8_4d, 50, axis=0), npt.Array3D[np.float64])
assert_type(np.percentile(AR_f8_4d, [50], axis=0), npt.Array4D[np.float64])
assert_type(np.percentile(AR_f8_2d, 50, keepdims=True), npt.Array2D[np.float64])
assert_type(np.percentile(AR_f8_2d, 50, axis=(0, 1)), npt.NDArray[np.float64] | Any)
assert_type(np.percentile(AR_f8, [50], keepdims=True), npt.NDArray[np.float64])
assert_type(np.percentile(AR_f8, [[50]], axis=0), npt.NDArray[np.float64])
assert_type(np.percentile(AR_f8, [50], out=AR_c16), npt.NDArray[np.complex128])
assert_type(np.percentile(AR_f8, 50, None, AR_c16), npt.NDArray[np.complex128])
assert_type(np.percentile(AR_O, AR_f8_2d), npt.Array2D[np.object_])
assert_type(np.percentile(AR_O, 50, keepdims=True), npt.NDArray[np.object_])
assert_type(np.percentile(AR_O, 50, axis=0), npt.NDArray[np.object_] | Any)
assert_type(np.percentile(AR_O, [50]), npt.NDArray[np.object_])
assert_type(np.percentile(AR_O, [50], axis=0), npt.NDArray[np.object_])
assert_type(np.percentile(AR_O, 50), Any)

# quantile
assert_type(np.quantile(AR_i8, 0.5), np.float64)
assert_type(np.quantile(AR_i8_2d, AR_f8_2d), npt.Array2D[np.float64])
assert_type(np.quantile(AR_i8, 0.5, axis=0), npt.NDArray[np.float64] | Any)
assert_type(np.quantile(AR_i8_2d, 0.5, axis=0), npt.Array1D[np.float64])
assert_type(np.quantile(AR_i8_2d, [0.5], axis=0), npt.Array2D[np.float64])
assert_type(np.quantile(AR_i8_3d, 0.5, axis=0), npt.Array2D[np.float64])
assert_type(np.quantile(AR_i8_3d, [0.5], axis=0), npt.Array3D[np.float64])
assert_type(np.quantile(AR_i8_4d, 0.5, axis=0), npt.Array3D[np.float64])
assert_type(np.quantile(AR_i8_4d, [0.5], axis=0), npt.Array4D[np.float64])
assert_type(np.quantile(AR_i8_2d, 0.5, keepdims=True), npt.Array2D[np.float64])
assert_type(np.quantile(AR_i8, [[0.5]]), npt.NDArray[np.float64])
assert_type(np.quantile(AR_i8, [[0.5]], axis=0), npt.NDArray[np.float64])
assert_type(np.quantile(AR_LIKE_f8, 0.5, axis=0), np.float64)
assert_type(np.quantile(AR_LIKE_f8, [0.5], axis=0), npt.Array1D[np.float64])
assert_type(np.quantile(AR_LIKE_f8, 0.5, keepdims=True), npt.NDArray[np.float64])
assert_type(np.quantile(AR_LIKE_i8_2d, 0.5, axis=(0, 1)), npt.NDArray[np.float64] | Any)
assert_type(np.quantile(AR_f4, AR_f8, axis=0), npt.NDArray[np.float64])
assert_type(np.quantile(AR_f4, [0.5]), npt.Array1D[np.float64])
assert_type(np.quantile(AR_f4, [0.5], axis=0), npt.NDArray[np.float64])
assert_type(np.quantile(AR_f8, 0.5), np.float64)
assert_type(np.quantile(AR_f8, AR_f8, axis=0), npt.NDArray[np.float64])
assert_type(np.quantile(AR_f8, [0.5]), npt.Array1D[np.float64])
assert_type(np.quantile(AR_f8, AR_f8_2d), npt.Array2D[np.float64])
assert_type(np.quantile(AR_f8, 0.5, axis=0), npt.NDArray[np.float64] | Any)
assert_type(np.quantile(AR_f8, [0.5], axis=0), npt.NDArray[np.float64])
assert_type(np.quantile(AR_f8_1d, 0.5, axis=0), np.float64)
assert_type(np.quantile(AR_f8_1d, [0.5], axis=0), npt.Array1D[np.float64])
assert_type(np.quantile(AR_f8_2d, 0.5, axis=0), npt.Array1D[np.float64])
assert_type(np.quantile(AR_f8_2d, [0.5], axis=0), npt.Array2D[np.float64])
assert_type(np.quantile(AR_f8_3d, 0.5, axis=0), npt.Array2D[np.float64])
assert_type(np.quantile(AR_f8_3d, [0.5], axis=0), npt.Array3D[np.float64])
assert_type(np.quantile(AR_f8_4d, 0.5, axis=0), npt.Array3D[np.float64])
assert_type(np.quantile(AR_f8_4d, [0.5], axis=0), npt.Array4D[np.float64])
assert_type(np.quantile(AR_f8_2d, 0.5, keepdims=True), npt.Array2D[np.float64])
assert_type(np.quantile(AR_f8_2d, 0.5, axis=(0, 1)), npt.NDArray[np.float64] | Any)
assert_type(np.quantile(AR_f8, [0.5], keepdims=True), npt.NDArray[np.float64])
assert_type(np.quantile(AR_f8, [[0.5]], axis=0), npt.NDArray[np.float64])
assert_type(np.quantile(AR_f8, [0.5], out=AR_c16), npt.NDArray[np.complex128])
assert_type(np.quantile(AR_f8, 0.5, None, AR_c16), npt.NDArray[np.complex128])
assert_type(np.quantile(AR_O, AR_f8_2d), npt.Array2D[np.object_])
assert_type(np.quantile(AR_O, 0.5, keepdims=True), npt.NDArray[np.object_])
assert_type(np.quantile(AR_O, 0.5, axis=0), npt.NDArray[np.object_] | Any)
assert_type(np.quantile(AR_O, [0.5]), npt.NDArray[np.object_])
assert_type(np.quantile(AR_O, [0.5], axis=0), npt.NDArray[np.object_])
assert_type(np.quantile(AR_O, 0.5), Any)

# trapezoid
assert_type(np.trapezoid(AR_i8), npt.NDArray[np.float64] | np.float64)
assert_type(np.trapezoid(AR_i8_2d), npt.Array1D[np.float64])
assert_type(np.trapezoid(AR_i8_3d), npt.Array2D[np.float64])
assert_type(np.trapezoid(AR_i8_4d), npt.NDArray[np.float64] | np.float64)
assert_type(np.trapezoid(AR_f8, AR_f8), npt.NDArray[np.float64] | np.float64)
assert_type(np.trapezoid(AR_f8_1d), np.float64)
assert_type(np.trapezoid(AR_f8_2d, axis=0), npt.Array1D[np.float64])
assert_type(np.trapezoid(AR_f8_4d), npt.NDArray[np.float64] | np.float64)
assert_type(np.trapezoid(AR_f8_1d, dx=1j), npt.NDArray[Any] | Any)
assert_type(np.trapezoid([1, 2, 3], x=[8, 6, 4]), np.float64)
assert_type(np.trapezoid(AR_LIKE_f10_3d), npt.Array2D[np.longdouble])
assert_type(np.trapezoid(AR_c16, AR_LIKE_f8), npt.NDArray[np.complex128] | np.complex128)
assert_type(np.trapezoid(AR_LIKE_c16, AR_LIKE_f8), np.complex128)
assert_type(np.trapezoid(AR_LIKE_c16_2d), npt.Array1D[np.complex128])
assert_type(np.trapezoid(AR_LIKE_c16_3d), npt.Array2D[np.complex128])
assert_type(np.trapezoid(AR_LIKE_c16_4d), npt.NDArray[np.complex128] | np.complex128)
assert_type(np.trapezoid(AR_O), npt.NDArray[np.object_] | Any)
assert_type(np.trapezoid(AR_LIKE_O), float)

# meshgrid
assert_type(np.meshgrid(), tuple[()])
assert_type(
    np.meshgrid(AR_f8),
    tuple[
        np.ndarray[tuple[int], np.dtype[np.float64]],
    ],
)
assert_type(
    np.meshgrid(AR_c16, indexing="ij"),
    tuple[
        np.ndarray[tuple[int], np.dtype[np.complex128]],
    ],
)
assert_type(
    np.meshgrid(AR_i8, AR_f8, copy=False),
    tuple[
        np.ndarray[tuple[int, int], np.dtype[np.int64]],
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
    ],
)
assert_type(
    np.meshgrid(AR_LIKE_f8, AR_f8),
    tuple[
        np.ndarray[tuple[int, int]],
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
    ],
)
assert_type(
    np.meshgrid(AR_f8, AR_LIKE_f8),
    tuple[
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int, int]],
    ],
)
assert_type(
    np.meshgrid(AR_LIKE_f8, AR_LIKE_f8),
    tuple[
        np.ndarray[tuple[int, int]],
        np.ndarray[tuple[int, int]],
    ],
)
assert_type(
    np.meshgrid(AR_f8, AR_i8, AR_c16),
    tuple[
        np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int, int, int], np.dtype[np.int64]],
        np.ndarray[tuple[int, int, int], np.dtype[np.complex128]],
    ],
)
assert_type(
    np.meshgrid(AR_f8, AR_f8, AR_f8, AR_f8),
    tuple[npt.Array4D[np.float64], npt.Array4D[np.float64], npt.Array4D[np.float64], npt.Array4D[np.float64]],
)
assert_type(
    np.meshgrid(AR_f8, AR_f8, AR_f8, AR_LIKE_f8),
    tuple[npt.Array4D[Any], npt.Array4D[Any], npt.Array4D[Any], npt.Array4D[Any]],
)
assert_type(np.meshgrid(AR_f8, AR_f8, AR_f8, AR_f8, AR_f8), tuple[npt.NDArray[np.float64], ...])
assert_type(np.meshgrid(*AR_LIKE_f8), tuple[np.ndarray, ...])

# delete
assert_type(np.delete(AR_f8, np.s_[:5]), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.delete(AR_LIKE_f8, [0, 4, 9], axis=0), np.ndarray)

# insert
assert_type(np.insert(AR_f8, np.s_[:5], 5), np.ndarray[tuple[int], np.dtype[np.float64]])
assert_type(np.insert(AR_LIKE_f8, [0, 4, 9], [0.5, 9.2, 7], axis=0), np.ndarray)

# append
assert_type(np.append(AR_u1, True), npt.Array1D[Any])
assert_type(np.append(True, AR_u1), npt.Array1D[Any])
assert_type(np.append(f8, f8), npt.Array1D[np.float64])
assert_type(np.append(AR_f8, AR_i8), npt.Array1D[Any])
assert_type(np.append(AR_f8, AR_f8), npt.Array1D[np.float64])
assert_type(np.append([1.0], 1), npt.Array1D[Any])
assert_type(np.append(AR_f8, AR_LIKE_f8, axis=0), npt.NDArray[Any])
assert_type(np.append(AR_f8_2d, AR_i8_2d, axis=0), npt.Array2D[Any])
assert_type(np.append(AR_f8_2d, AR_f8_2d, axis=0), npt.Array2D[np.float64])
assert_type(np.append(AR_f8_2d, AR_LIKE_f8_2d, axis=0), npt.Array2D[Any])
assert_type(np.append(AR_LIKE_f8, AR_LIKE_c16, axis=0), npt.NDArray[Any])
assert_type(np.append(AR_LIKE_f8_2d, AR_f8_2d, axis=0), npt.NDArray[Any])

# digitize
assert_type(np.digitize(4.5, [1]), np.intp)
assert_type(np.digitize(AR_f8, [1, 2, 3]), npt.NDArray[np.intp])
