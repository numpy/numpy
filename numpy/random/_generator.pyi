# Alias for builtin shadowed by classes to avoid annotations resolving to class members by ty
from builtins import bytes as py_bytes
from collections.abc import Callable, MutableSequence, Sequence
from typing import (
    Any,
    Literal,
    Never,
    Self,
    SupportsIndex,
    TypeAlias,
    TypeVar,
    overload,
)
from typing_extensions import disjoint_base

import numpy as np
from numpy._typing import (
    Array1D,
    Array2D,
    Array3D,
    Array4D,
    ArrayLike,
    DTypeLike,
    NDArray,
    _AnyShape,
    _ArrayLike,
    _ArrayLikeFloat_co,
    _ArrayLikeInt_co,
    _DTypeLike,
    _Float32Codes,
    _Float64Codes,
    _FloatLike_co,
    _Int64Codes,
    _IntLike_co,
    _NestedSequence,
    _Shape,
    _ShapeLike,
)

from .bit_generator import BitGenerator, SeedSequence
from .mtrand import RandomState

###

_ShapeT = TypeVar("_ShapeT", bound=_Shape, default=_AnyShape)

type _0D = tuple[()]
type _1D = tuple[int]
type _2D = tuple[int, int]
type _3D = tuple[int, int, int]
type _4D = tuple[int, int, int, int]

# workaround for mypy and pyright not following the typing spec for overloads
type _JustAnyShape = tuple[Never, Never, Never, Never]
type _ArrayJustND[ScalarT: np.generic] = np.ndarray[_JustAnyShape, np.dtype[ScalarT]]

type _ToArray1D[ScalarT: np.generic] = Array1D[ScalarT] | Sequence[ScalarT]
type _NestedList[T] = _NestedSequence[list[T]] | list[T]

type _ArrayF32 = NDArray[np.float32]
_ArrayF64: TypeAlias = np.ndarray[_ShapeT, np.dtype[np.float64]]

type _DTypeLikeI64 = _DTypeLike[np.int64] | _Int64Codes
type _DTypeLikeF32 = _DTypeLike[np.float32] | _Float32Codes
type _DTypeLikeF64 = type[float] | _DTypeLike[np.float64] | _Float64Codes
# we use `str` to avoid type-checker performance issues because of the many `Literal` variants
type _DTypeLikeFloat = type[float] | _DTypeLike[np.float32 | np.float64] | str

# Similar to `_ArrayLike{}_co`, but rejects scalars
type _NDArrayLikeInt = NDArray[np.generic[int]] | _NestedSequence[int]
type _NDArrayLikeFloat = NDArray[np.generic[float]] | _NestedSequence[float]

type _ArrayInt[ShapeT: _Shape] = np.ndarray[ShapeT, np.dtype[np.generic[int]]]
type _ArrayFloat[ShapeT: _Shape] = np.ndarray[ShapeT, np.dtype[np.generic[float]]]
type _ArrayI64[ShapeT: _Shape] = np.ndarray[ShapeT, np.dtype[np.int64]]

type _MethodExp = Literal["zig", "inv"]
type _MethodMVN = Literal["svd", "eigh", "cholesky"]
type _CheckValid = Literal["warn", "raise", "ignore"]
type _MethodMVHG = Literal["marginals", "count"]

###

@disjoint_base
class Generator:
    def __init__(self, bit_generator: BitGenerator) -> None: ...
    def __setstate__(self, state: dict[str, Any] | None) -> None: ...
    def __reduce__(self) -> tuple[Callable[[BitGenerator], Generator], tuple[BitGenerator], None]: ...

    #
    @property
    def bit_generator(self) -> BitGenerator: ...
    def spawn(self, n_children: int) -> list[Self]: ...
    def bytes(self, length: int) -> py_bytes: ...

    # continuous distributions

    #
    @overload
    def standard_cauchy(self, size: None = None) -> float: ...
    @overload
    def standard_cauchy(self, size: SupportsIndex) -> Array1D[np.float64]: ...
    @overload
    def standard_cauchy(self, size: _JustAnyShape) -> NDArray[np.float64]: ...
    @overload
    def standard_cauchy[ShapeT: (_0D, _1D, _2D, _3D)](self, size: ShapeT) -> _ArrayF64[ShapeT]: ...
    @overload
    def standard_cauchy(self, size: _ShapeLike) -> _ArrayF64: ...

    # keep in sync with `Generator.standard_normal`
    @overload  # size=None (default)
    def random(
        self,
        size: None = None,
        dtype: _DTypeLikeFloat = np.float64,  # ignored
        out: None = None,
    ) -> float: ...
    @overload  # size=<1d>, dtype=f64 (default)
    def random(
        self,
        size: SupportsIndex,
        dtype: _DTypeLikeF64 = np.float64,
        out: None = None,
    ) -> Array1D[np.float64]: ...
    @overload  # size=<just unknown> (workaround), dtype=f64 (default)
    def random(
        self,
        size: _JustAnyShape,
        dtype: _DTypeLikeF64 = np.float64,
        out: None = None,
    ) -> NDArray[np.float64]: ...
    @overload  # size=<known>, dtype=f64 (default)
    def random[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        size: ShapeT,
        dtype: _DTypeLikeF64 = np.float64,
        out: None = None,
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>, dtype=f64 (default)
    def random(
        self,
        size: _ShapeLike,
        dtype: _DTypeLikeF64 = np.float64,
        out: None = None,
    ) -> NDArray[np.float64]: ...
    @overload  # size=<1d>, dtype=f32
    def random(
        self,
        size: SupportsIndex,
        dtype: _DTypeLikeF32,
        out: None = None,
    ) -> Array1D[np.float32]: ...
    @overload  # size=<just unknown> (workaround), dtype=f32
    def random(
        self,
        size: _JustAnyShape,
        dtype: _DTypeLikeF32,
        out: None = None,
    ) -> NDArray[np.float32]: ...
    @overload  # size=<known>, dtype=f32
    def random[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        size: ShapeT,
        dtype: _DTypeLikeF32,
        out: None = None,
    ) -> np.ndarray[ShapeT, np.dtype[np.float32]]: ...
    @overload  # size=<unknown>, dtype=f32
    def random(
        self,
        size: _ShapeLike,
        dtype: _DTypeLikeF32,
        out: None = None,
    ) -> NDArray[np.float32]: ...
    @overload  # out: f64 array  (keyword)
    def random[ArrayT: _ArrayF64](
        self,
        size: _ShapeLike | None = None,
        dtype: _DTypeLikeF64 = np.float64,
        *,
        out: ArrayT,
    ) -> ArrayT: ...
    @overload  # out: f64 array  (positional)
    def random[ArrayT: _ArrayF64](
        self,
        size: _ShapeLike | None,
        dtype: _DTypeLikeF64,
        out: ArrayT,
    ) -> ArrayT: ...
    @overload  # dtype: f32, out: f32 array  (keyword)
    def random[ArrayT: _ArrayF32](
        self,
        size: _ShapeLike | None = None,
        *,
        dtype: _DTypeLikeF32,
        out: ArrayT,
    ) -> ArrayT: ...
    @overload  # dtype: f32, out: f32 array  (positional)
    def random[ArrayT: _ArrayF32](
        self,
        size: _ShapeLike | None,
        dtype: _DTypeLikeF32,
        out: ArrayT,
    ) -> ArrayT: ...

    # keep in sync with `Generator.random`
    @overload  # size=None (default)
    def standard_normal(
        self,
        size: None = None,
        dtype: _DTypeLikeFloat = np.float64,  # ignored
        out: None = None,
    ) -> float: ...
    @overload  # size=<1d>, dtype=f64 (default)
    def standard_normal(
        self,
        size: SupportsIndex,
        dtype: _DTypeLikeF64 = np.float64,
        out: None = None,
    ) -> Array1D[np.float64]: ...
    @overload  # size=<just unknown> (workaround), dtype=f64 (default)
    def standard_normal(
        self,
        size: _JustAnyShape,
        dtype: _DTypeLikeF64 = np.float64,
        out: None = None,
    ) -> Array1D[np.float64]: ...
    @overload  # size=<known>, dtype=f64 (default)
    def standard_normal[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        size: ShapeT,
        dtype: _DTypeLikeF64 = np.float64,
        out: None = None,
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>, dtype=f64 (default)
    def standard_normal(
        self,
        size: _ShapeLike,
        dtype: _DTypeLikeF64 = np.float64,
        out: None = None,
    ) -> NDArray[np.float64]: ...
    @overload  # size=<1d>, dtype=f32
    def standard_normal(
        self,
        size: SupportsIndex,
        dtype: _DTypeLikeF32,
        out: None = None,
    ) -> Array1D[np.float32]: ...
    @overload  # size==<just unknown> (workaround), dtype=f32
    def standard_normal(
        self,
        size: _JustAnyShape,
        dtype: _DTypeLikeF32,
        out: None = None,
    ) -> Array1D[np.float32]: ...
    @overload  # size=<known>, dtype=f32
    def standard_normal[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        size: ShapeT,
        dtype: _DTypeLikeF32,
        out: None = None,
    ) -> np.ndarray[ShapeT, np.dtype[np.float32]]: ...
    @overload  # size=<unknown>, dtype=f32
    def standard_normal(
        self,
        size: _ShapeLike,
        dtype: _DTypeLikeF32,
        out: None = None,
    ) -> NDArray[np.float32]: ...
    @overload  # out: f64 array  (keyword)
    def standard_normal[ArrayT: _ArrayF64](
        self,
        size: _ShapeLike | None = None,
        dtype: _DTypeLikeF64 = np.float64,
        *,
        out: ArrayT,
    ) -> ArrayT: ...
    @overload  # out: f64 array  (positional)
    def standard_normal[ArrayT: _ArrayF64](
        self,
        size: _ShapeLike | None,
        dtype: _DTypeLikeF64,
        out: ArrayT,
    ) -> ArrayT: ...
    @overload  # dtype: f32, out: f32 array  (keyword)
    def standard_normal[ArrayT: _ArrayF32](
        self,
        size: _ShapeLike | None = None,
        *,
        dtype: _DTypeLikeF32,
        out: ArrayT,
    ) -> ArrayT: ...
    @overload  # dtype: f32, out: f32 array  (positional)
    def standard_normal[ArrayT: _ArrayF32](
        self,
        size: _ShapeLike | None,
        dtype: _DTypeLikeF32,
        out: ArrayT,
    ) -> ArrayT: ...

    # keep in sync with `Generator.random`
    @overload  # size=None (default);  NOTE: dtype is ignored
    def standard_exponential(
        self, size: None = None, dtype: _DTypeLikeFloat = ..., method: _MethodExp = "zig", out: None = None
    ) -> float: ...
    @overload  # size=<1d>, dtype=f64 (default)
    def standard_exponential(
        self, size: int, dtype: _DTypeLikeF64 = ..., method: _MethodExp = "zig", out: None = None
    ) -> Array1D[np.float64]: ...
    @overload  # size=<known>, dtype=f64 (default)
    def standard_exponential[ShapeT: (_0D, _1D, _2D, _3D)](
        self, size: ShapeT, dtype: _DTypeLikeF64 = ..., method: _MethodExp = "zig", out: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>, dtype=f64 (default)
    def standard_exponential(
        self, size: _ShapeLike, dtype: _DTypeLikeF64 = ..., method: _MethodExp = "zig", out: None = None
    ) -> NDArray[np.float64]: ...
    @overload  # size=<1d>, dtype=f32
    def standard_exponential(
        self, size: int, dtype: _DTypeLikeF32, method: _MethodExp = "zig", out: None = None
    ) -> Array1D[np.float32]: ...
    @overload  # size=<known>, dtype=f32
    def standard_exponential[ShapeT: (_0D, _1D, _2D, _3D)](
        self, size: ShapeT, dtype: _DTypeLikeF32, method: _MethodExp = "zig", out: None = None
    ) -> np.ndarray[ShapeT, np.dtype[np.float32]]: ...
    @overload  # size=<unknown>, dtype=f32
    def standard_exponential(
        self, size: _ShapeLike, dtype: _DTypeLikeF32, method: _MethodExp = "zig", out: None = None
    ) -> NDArray[np.float32]: ...
    @overload  # out: f64 array  (keyword)
    def standard_exponential[ArrayT: _ArrayF64](
        self, size: _ShapeLike | None = None, dtype: _DTypeLikeF64 = ..., method: _MethodExp = "zig", *, out: ArrayT
    ) -> ArrayT: ...
    @overload  # out: f64 array  (positional)
    def standard_exponential[ArrayT: _ArrayF64](
        self, size: _ShapeLike | None, dtype: _DTypeLikeF64, method: _MethodExp, out: ArrayT
    ) -> ArrayT: ...
    @overload  # dtype: f32  (keyword), out: f32 array
    def standard_exponential[ArrayT: _ArrayF32](
        self, size: _ShapeLike | None = None, *, dtype: _DTypeLikeF32, method: _MethodExp = "zig", out: ArrayT
    ) -> ArrayT: ...
    @overload  # dtype: f32 (positional), out: f32 array
    def standard_exponential[ArrayT: _ArrayF32](
        self, size: _ShapeLike | None, dtype: _DTypeLikeF32, method: _MethodExp = "zig", *, out: ArrayT
    ) -> ArrayT: ...
    @overload  # dtype: f32, out: f32 array  (positional)
    def standard_exponential[ArrayT: _ArrayF32](
        self, size: _ShapeLike | None, dtype: _DTypeLikeF32, method: _MethodExp, out: ArrayT
    ) -> ArrayT: ...

    # keep in sync with `Generator.random`
    @overload  # 0d, size=None (default);  NOTE: dtype is ignored
    def standard_gamma(
        self, shape: _FloatLike_co, size: None = None, dtype: _DTypeLikeFloat = ..., out: None = None
    ) -> float: ...
    @overload  # Nd, dtype=f64 (default)
    def standard_gamma[ShapeT: _Shape](
        self, shape: _ArrayFloat[ShapeT], size: None = None, dtype: _DTypeLikeF64 = ..., out: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # Nd, dtype=f32 (keyword)
    def standard_gamma[ShapeT: _Shape](
        self, shape: _ArrayFloat[ShapeT], size: None = None, *, dtype: _DTypeLikeF32, out: None = None
    ) -> np.ndarray[ShapeT, np.dtype[np.float32]]: ...
    @overload  # >0d, dtype=f64 (default)
    def standard_gamma(
        self, shape: _NDArrayLikeFloat, size: None = None, dtype: _DTypeLikeF64 = ..., out: None = None
    ) -> _ArrayF64: ...
    @overload  # >0d, dtype=f32 (keyword)
    def standard_gamma(
        self, shape: _NDArrayLikeFloat, size: None = None, *, dtype: _DTypeLikeF32, out: None = None
    ) -> _ArrayF32: ...
    @overload  # >=0d, dtype=f64 (default)
    def standard_gamma(
        self, shape: _ArrayLikeFloat_co, size: None = None, dtype: _DTypeLikeF64 = ..., out: None = None
    ) -> _ArrayF64 | Any: ...
    @overload  # >=0d, dtype=f32 (keyword)
    def standard_gamma(
        self, shape: _ArrayLikeFloat_co, size: None = None, *, dtype: _DTypeLikeF32, out: None = None
    ) -> _ArrayF32 | Any: ...
    @overload  # >=0d, size=<1d>, dtype=f64 (default)
    def standard_gamma(
        self, shape: _ArrayLikeFloat_co, size: int, dtype: _DTypeLikeF64 = ..., out: None = None
    ) -> Array1D[np.float64]: ...
    @overload  # >=0d, size=<known>, dtype=f64 (default)
    def standard_gamma[ShapeT: (_0D, _1D, _2D, _3D)](
        self, shape: _ArrayLikeFloat_co, size: ShapeT, dtype: _DTypeLikeF64 = ..., out: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d, size=<unknown>, dtype=f64 (default)
    def standard_gamma(
        self, shape: _ArrayLikeFloat_co, size: _ShapeLike, dtype: _DTypeLikeF64 = ..., out: None = None
    ) -> NDArray[np.float64]: ...
    @overload  # >=0d, size=<1d>, dtype=f32
    def standard_gamma(
        self, shape: _ArrayLikeFloat_co, size: int, dtype: _DTypeLikeF32, *, out: None = None
    ) -> Array1D[np.float32]: ...
    @overload  # >=0d, size=<known>, dtype=f32
    def standard_gamma[ShapeT: (_0D, _1D, _2D, _3D)](
        self, shape: _ArrayLikeFloat_co, size: ShapeT, dtype: _DTypeLikeF32, *, out: None = None
    ) -> np.ndarray[ShapeT, np.dtype[np.float32]]: ...
    @overload  # >=0d, size=<unknown>, dtype=f32
    def standard_gamma(
        self, shape: _ArrayLikeFloat_co, size: _ShapeLike, dtype: _DTypeLikeF32, *, out: None = None
    ) -> NDArray[np.float32]: ...
    @overload  # >=0d, out: f64 array  (keyword)
    def standard_gamma[ArrayT: _ArrayF64](
        self, shape: _ArrayLikeFloat_co, size: _ShapeLike | None = None, dtype: _DTypeLikeF64 = ..., *, out: ArrayT
    ) -> ArrayT: ...
    @overload  # >=0d, out: f64 array  (positional)
    def standard_gamma[ArrayT: _ArrayF64](
        self, shape: _ArrayLikeFloat_co, size: _ShapeLike | None, dtype: _DTypeLikeF64, out: ArrayT
    ) -> ArrayT: ...
    @overload  # >=0d, dtype=f32, out: f32 array  (keyword)
    def standard_gamma[ArrayT: _ArrayF32](
        self, shape: _ArrayLikeFloat_co, size: _ShapeLike | None = None, *, dtype: _DTypeLikeF32, out: ArrayT
    ) -> ArrayT: ...
    @overload  # >=0d, dtype=f32, out: f32 array  (positional)
    def standard_gamma[ArrayT: _ArrayF32](
        self, shape: _ArrayLikeFloat_co, size: _ShapeLike | None, dtype: _DTypeLikeF32, out: ArrayT
    ) -> ArrayT: ...

    #
    @overload  # 0d
    def power(self, /, a: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd
    def power[ShapeT: _Shape](self, /, a: _ArrayFloat[ShapeT], size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d
    def power(self, /, a: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d
    def power(self, /, a: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def power(self, /, a: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def power[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, a: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def power(self, /, a: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d
    def pareto(self, /, a: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd
    def pareto[ShapeT: _Shape](self, /, a: _ArrayFloat[ShapeT], size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d
    def pareto(self, /, a: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d
    def pareto(self, /, a: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def pareto(self, /, a: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def pareto[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, a: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def pareto(self, /, a: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d
    def weibull(self, /, a: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd
    def weibull[ShapeT: _Shape](self, /, a: _ArrayFloat[ShapeT], size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d
    def weibull(self, /, a: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d
    def weibull(self, /, a: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def weibull(self, /, a: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def weibull[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, a: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def weibull(self, /, a: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d
    def standard_t(self, /, df: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd
    def standard_t[ShapeT: _Shape](self, /, df: _ArrayFloat[ShapeT], size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d
    def standard_t(self, /, df: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d
    def standard_t(self, /, df: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def standard_t(self, /, df: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def standard_t[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, df: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def standard_t(self, /, df: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d
    def chisquare(self, /, df: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd
    def chisquare[ShapeT: _Shape](self, /, df: _ArrayFloat[ShapeT], size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d
    def chisquare(self, /, df: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d
    def chisquare(self, /, df: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def chisquare(self, /, df: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def chisquare[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, df: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def chisquare(self, /, df: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d (default)
    def exponential(self, /, scale: _FloatLike_co = 1.0, size: None = None) -> float: ...
    @overload  # Nd
    def exponential[ShapeT: _Shape](self, /, scale: _ArrayFloat[ShapeT], size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d
    def exponential(self, /, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d
    def exponential(self, /, scale: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d> (positional)
    def exponential(self, /, scale: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<1d> (keyword)
    def exponential(self, /, scale: _ArrayLikeFloat_co = 1.0, *, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known> (positional)
    def exponential[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, scale: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def exponential[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, scale: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def exponential(self, /, scale: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...
    @overload  # size=<unknown> (keyword)
    def exponential(self, /, scale: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d (default)
    def rayleigh(self, /, scale: _FloatLike_co = 1.0, size: None = None) -> float: ...
    @overload  # Nd
    def rayleigh[ShapeT: _Shape](self, /, scale: _ArrayFloat[ShapeT], size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d
    def rayleigh(self, /, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d
    def rayleigh(self, /, scale: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d> (positional)
    def rayleigh(self, /, scale: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<1d> (keyword)
    def rayleigh(self, /, scale: _ArrayLikeFloat_co = 1.0, *, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known> (positional)
    def rayleigh[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, scale: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def rayleigh[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, scale: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def rayleigh(self, /, scale: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...
    @overload  # size=<unknown> (keyword)
    def rayleigh(self, /, scale: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d, 0d
    def noncentral_chisquare(self, /, df: _FloatLike_co, nonc: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def noncentral_chisquare[ShapeT: _Shape](
        self, /, df: _ArrayFloat[ShapeT], nonc: _FloatLike_co, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd
    def noncentral_chisquare[ShapeT: _Shape](
        self, /, df: _FloatLike_co, nonc: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d, >0d
    def noncentral_chisquare(self, /, df: _ArrayLikeFloat_co, nonc: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >0d, >=0d
    def noncentral_chisquare(self, /, df: _NDArrayLikeFloat, nonc: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d
    def noncentral_chisquare(self, /, df: _ArrayLikeFloat_co, nonc: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def noncentral_chisquare(self, /, df: _ArrayLikeFloat_co, nonc: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def noncentral_chisquare[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, df: _ArrayLikeFloat_co, nonc: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def noncentral_chisquare(self, /, df: _ArrayLikeFloat_co, nonc: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d, 0d
    def f(self, /, dfnum: _FloatLike_co, dfden: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def f[ShapeT: _Shape](self, /, dfnum: _ArrayFloat[ShapeT], dfden: _FloatLike_co, size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd
    def f[ShapeT: _Shape](self, /, dfnum: _FloatLike_co, dfden: _ArrayFloat[ShapeT], size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d, >0d
    def f(self, /, dfnum: _ArrayLikeFloat_co, dfden: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >0d, >=0d
    def f(self, /, dfnum: _NDArrayLikeFloat, dfden: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def f(self, /, dfnum: _ArrayLikeFloat_co, dfden: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def f(self, /, dfnum: _ArrayLikeFloat_co, dfden: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def f[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, dfnum: _ArrayLikeFloat_co, dfden: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def f(self, /, dfnum: _ArrayLikeFloat_co, dfden: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d, 0d
    def vonmises(self, /, mu: _FloatLike_co, kappa: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def vonmises[ShapeT: _Shape](
        self, /, mu: _ArrayFloat[ShapeT], kappa: _FloatLike_co, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd
    def vonmises[ShapeT: _Shape](
        self, /, mu: _FloatLike_co, kappa: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d, >0d
    def vonmises(self, /, mu: _ArrayLikeFloat_co, kappa: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >0d, >=0d
    def vonmises(self, /, mu: _NDArrayLikeFloat, kappa: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def vonmises(self, /, mu: _ArrayLikeFloat_co, kappa: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def vonmises(self, /, mu: _ArrayLikeFloat_co, kappa: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def vonmises[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, mu: _ArrayLikeFloat_co, kappa: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def vonmises(self, /, mu: _ArrayLikeFloat_co, kappa: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d, 0d
    def wald(self, /, mean: _FloatLike_co, scale: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def wald[ShapeT: _Shape](
        self, /, mean: _ArrayFloat[ShapeT], scale: _FloatLike_co, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd
    def wald[ShapeT: _Shape](
        self, /, mean: _FloatLike_co, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d, >0d
    def wald(self, /, mean: _ArrayLikeFloat_co, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >0d, >=0d
    def wald(self, /, mean: _NDArrayLikeFloat, scale: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def wald(self, /, mean: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def wald(self, /, mean: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def wald[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, mean: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def wald(self, /, mean: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d, 0d
    def beta(self, /, a: _FloatLike_co, b: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def beta[ShapeT: _Shape](self, /, a: _ArrayFloat[ShapeT], b: _FloatLike_co, size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd
    def beta[ShapeT: _Shape](self, /, a: _FloatLike_co, b: _ArrayFloat[ShapeT], size: None = None) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d, >0d
    def beta(self, /, a: _ArrayLikeFloat_co, b: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >0d, >=0d
    def beta(self, /, a: _NDArrayLikeFloat, b: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def beta(self, /, a: _ArrayLikeFloat_co, b: _ArrayLikeFloat_co, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def beta(self, /, a: _ArrayLikeFloat_co, b: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def beta[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, a: _ArrayLikeFloat_co, b: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def beta(self, /, a: _ArrayLikeFloat_co, b: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d, 0d (default)
    def gamma(self, /, shape: _FloatLike_co, scale: _FloatLike_co = 1.0, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def gamma[ShapeT: _Shape](
        self, /, shape: _ArrayFloat[ShapeT], scale: _FloatLike_co = 1.0, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd
    def gamma[ShapeT: _Shape](
        self, /, shape: _FloatLike_co, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d, >0d
    def gamma(self, /, shape: _ArrayLikeFloat_co, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >0d, >=0d
    def gamma(self, /, shape: _NDArrayLikeFloat, scale: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def gamma(self, /, shape: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d> (positional)
    def gamma(self, /, shape: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<1d> (keyword)
    def gamma(self, /, shape: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co = 1.0, *, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known> (positional)
    def gamma[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, shape: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def gamma[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, shape: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def gamma(self, /, shape: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...
    @overload  # size=<unknown> (keyword)
    def gamma(self, /, shape: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d (default), 0d (default)
    def uniform(self, /, low: _FloatLike_co = 0.0, high: _FloatLike_co = 1.0, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def uniform[ShapeT: _Shape](
        self, /, low: _ArrayFloat[ShapeT], high: _FloatLike_co = 1.0, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (positional)
    def uniform[ShapeT: _Shape](
        self, /, low: _FloatLike_co, high: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (keyword)
    def uniform[ShapeT: _Shape](
        self, /, low: _FloatLike_co = 0.0, *, high: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d, >=0d
    def uniform(self, /, low: _NDArrayLikeFloat, high: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (positional)
    def uniform(self, /, low: _ArrayLikeFloat_co, high: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (keyword)
    def uniform(self, /, low: _ArrayLikeFloat_co = 0.0, *, high: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def uniform(self, /, low: _ArrayLikeFloat_co = 0.0, high: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d> (positional)
    def uniform(self, /, low: _ArrayLikeFloat_co, high: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<1d> (keyword)
    def uniform(self, /, low: _ArrayLikeFloat_co = 0.0, high: _ArrayLikeFloat_co = 1.0, *, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known> (positional)
    def uniform[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, low: _ArrayLikeFloat_co, high: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def uniform[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, low: _ArrayLikeFloat_co = 0.0, high: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def uniform(self, /, low: _ArrayLikeFloat_co, high: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...
    @overload  # size=<unknown> (keyword)
    def uniform(self, /, low: _ArrayLikeFloat_co = 0.0, high: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d (default), 0d (default)
    def normal(self, /, loc: _FloatLike_co = 0.0, scale: _FloatLike_co = 1.0, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def normal[ShapeT: _Shape](
        self, /, loc: _ArrayFloat[ShapeT], scale: _FloatLike_co = 1.0, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (positional)
    def normal[ShapeT: _Shape](
        self, /, loc: _FloatLike_co, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (keyword)
    def normal[ShapeT: _Shape](
        self, /, loc: _FloatLike_co = 0.0, *, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d, >=0d
    def normal(self, /, loc: _NDArrayLikeFloat, scale: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (positional)
    def normal(self, /, loc: _ArrayLikeFloat_co, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (keyword)
    def normal(self, /, loc: _ArrayLikeFloat_co = 0.0, *, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def normal(self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d> (positional)
    def normal(self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<1d> (keyword)
    def normal(self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known> (positional)
    def normal[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def normal[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def normal(self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...
    @overload  # size=<unknown> (keyword)
    def normal(self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d (default), 0d (default)
    def gumbel(self, /, loc: _FloatLike_co = 0.0, scale: _FloatLike_co = 1.0, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def gumbel[ShapeT: _Shape](
        self, /, loc: _ArrayFloat[ShapeT], scale: _FloatLike_co = 1.0, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (positional)
    def gumbel[ShapeT: _Shape](
        self, /, loc: _FloatLike_co, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (keyword)
    def gumbel[ShapeT: _Shape](
        self, /, loc: _FloatLike_co = 0.0, *, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d, >=0d
    def gumbel(self, /, loc: _NDArrayLikeFloat, scale: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (positional)
    def gumbel(self, /, loc: _ArrayLikeFloat_co, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (keyword)
    def gumbel(self, /, loc: _ArrayLikeFloat_co = 0.0, *, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def gumbel(self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64 | Any: ...
    @overload  # size=<1d> (positional)
    def gumbel(self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<1d> (keyword)
    def gumbel(self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<known> (positional)
    def gumbel[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def gumbel[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def gumbel(self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...
    @overload  # size=<unknown> (keyword)
    def gumbel(self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d (default), 0d (default)
    def logistic(self, /, loc: _FloatLike_co = 0.0, scale: _FloatLike_co = 1.0, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def logistic[ShapeT: _Shape](
        self, /, loc: _ArrayFloat[ShapeT], scale: _FloatLike_co = 1.0, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (positional)
    def logistic[ShapeT: _Shape](
        self, /, loc: _FloatLike_co, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (keyword)
    def logistic[ShapeT: _Shape](
        self, /, loc: _FloatLike_co = 0.0, *, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d, >=0d
    def logistic(self, /, loc: _NDArrayLikeFloat, scale: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (positional)
    def logistic(self, /, loc: _ArrayLikeFloat_co, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (keyword)
    def logistic(self, /, loc: _ArrayLikeFloat_co = 0.0, *, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def logistic(
        self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, size: None = None
    ) -> _ArrayF64 | Any: ...
    @overload  # size=<1d> (positional)
    def logistic(self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<1d> (keyword)
    def logistic(
        self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: int
    ) -> Array1D[np.float64]: ...
    @overload  # size=<known> (positional)
    def logistic[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def logistic[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def logistic(self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...
    @overload  # size=<unknown> (keyword)
    def logistic(self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d (default), 0d (default)
    def laplace(self, /, loc: _FloatLike_co = 0.0, scale: _FloatLike_co = 1.0, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def laplace[ShapeT: _Shape](
        self, /, loc: _ArrayFloat[ShapeT], scale: _FloatLike_co = 1.0, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (positional)
    def laplace[ShapeT: _Shape](
        self, /, loc: _FloatLike_co, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (keyword)
    def laplace[ShapeT: _Shape](
        self, /, loc: _FloatLike_co = 0.0, *, scale: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d, >=0d
    def laplace(self, /, loc: _NDArrayLikeFloat, scale: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (positional)
    def laplace(self, /, loc: _ArrayLikeFloat_co, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (keyword)
    def laplace(self, /, loc: _ArrayLikeFloat_co = 0.0, *, scale: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def laplace(
        self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, size: None = None
    ) -> _ArrayF64 | Any: ...
    @overload  # size=<1d> (positional)
    def laplace(self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<1d> (keyword)
    def laplace(
        self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: int
    ) -> Array1D[np.float64]: ...
    @overload  # size=<known> (positional)
    def laplace[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def laplace[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def laplace(self, /, loc: _ArrayLikeFloat_co, scale: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...
    @overload  # size=<unknown> (keyword)
    def laplace(self, /, loc: _ArrayLikeFloat_co = 0.0, scale: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d (default), 0d (default)
    def lognormal(self, /, mean: _FloatLike_co = 0.0, sigma: _FloatLike_co = 1.0, size: None = None) -> float: ...
    @overload  # Nd, 0d
    def lognormal[ShapeT: _Shape](
        self, /, mean: _ArrayFloat[ShapeT], sigma: _FloatLike_co = 1.0, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (positional)
    def lognormal[ShapeT: _Shape](
        self, /, mean: _FloatLike_co, sigma: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd (keyword)
    def lognormal[ShapeT: _Shape](
        self, /, mean: _FloatLike_co = 0.0, *, sigma: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >0d, >=0d
    def lognormal(self, /, mean: _NDArrayLikeFloat, sigma: _ArrayLikeFloat_co = 1.0, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (positional)
    def lognormal(self, /, mean: _ArrayLikeFloat_co, sigma: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >0d (keyword)
    def lognormal(self, /, mean: _ArrayLikeFloat_co = 0.0, *, sigma: _NDArrayLikeFloat, size: None = None) -> _ArrayF64: ...
    @overload  # >=0d, >=0d (fallback)
    def lognormal(
        self, /, mean: _ArrayLikeFloat_co = 0.0, sigma: _ArrayLikeFloat_co = 1.0, size: None = None
    ) -> _ArrayF64 | Any: ...
    @overload  # size=<1d> (positional)
    def lognormal(self, /, mean: _ArrayLikeFloat_co, sigma: _ArrayLikeFloat_co, size: int) -> Array1D[np.float64]: ...
    @overload  # size=<1d> (keyword)
    def lognormal(
        self, /, mean: _ArrayLikeFloat_co = 0.0, sigma: _ArrayLikeFloat_co = 1.0, *, size: int
    ) -> Array1D[np.float64]: ...
    @overload  # size=<known> (positional)
    def lognormal[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, mean: _ArrayLikeFloat_co, sigma: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def lognormal[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, mean: _ArrayLikeFloat_co = 0.0, sigma: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def lognormal(self, /, mean: _ArrayLikeFloat_co, sigma: _ArrayLikeFloat_co, size: _ShapeLike) -> _ArrayF64: ...
    @overload  # size=<unknown> (keyword)
    def lognormal(self, /, mean: _ArrayLikeFloat_co = 0.0, sigma: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> _ArrayF64: ...

    #
    @overload  # 0d, 0d, 0d
    def triangular(self, /, left: _FloatLike_co, mode: _FloatLike_co, right: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd, 0d, 0d
    def triangular[ShapeT: _Shape](
        self, /, left: _ArrayFloat[ShapeT], mode: _FloatLike_co, right: _FloatLike_co, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd, 0d
    def triangular[ShapeT: _Shape](
        self, /, left: _FloatLike_co, mode: _ArrayFloat[ShapeT], right: _FloatLike_co, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, 0d, Nd
    def triangular[ShapeT: _Shape](
        self, /, left: _FloatLike_co, mode: _FloatLike_co, right: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d, >=0d, >0d
    def triangular(
        self, /, left: _ArrayLikeFloat_co, mode: _ArrayLikeFloat_co, right: _NDArrayLikeFloat, size: None = None
    ) -> _ArrayF64: ...
    @overload  # >=0d, >0d, >=0d
    def triangular(
        self, /, left: _ArrayLikeFloat_co, mode: _NDArrayLikeFloat, right: _ArrayLikeFloat_co, size: None = None
    ) -> _ArrayF64: ...
    @overload  # >0d, >=0d, >=0d
    def triangular(
        self, /, left: _NDArrayLikeFloat, mode: _ArrayLikeFloat_co, right: _ArrayLikeFloat_co, size: None = None
    ) -> _ArrayF64: ...
    @overload  # >=0d, >=0d, >=0d (fallback)
    def triangular(
        self, /, left: _ArrayLikeFloat_co, mode: _ArrayLikeFloat_co, right: _ArrayLikeFloat_co, size: None = None
    ) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def triangular(
        self, /, left: _ArrayLikeFloat_co, mode: _ArrayLikeFloat_co, right: _ArrayLikeFloat_co, size: int
    ) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def triangular[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, left: _ArrayLikeFloat_co, mode: _ArrayLikeFloat_co, right: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def triangular(
        self, /, left: _ArrayLikeFloat_co, mode: _ArrayLikeFloat_co, right: _ArrayLikeFloat_co, size: _ShapeLike
    ) -> _ArrayF64: ...

    #
    @overload  # 0d, 0d, 0d
    def noncentral_f(self, /, dfnum: _FloatLike_co, dfden: _FloatLike_co, nonc: _FloatLike_co, size: None = None) -> float: ...
    @overload  # Nd, 0d, 0d
    def noncentral_f[ShapeT: _Shape](
        self, /, dfnum: _ArrayFloat[ShapeT], dfden: _FloatLike_co, nonc: _FloatLike_co, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, Nd, 0d
    def noncentral_f[ShapeT: _Shape](
        self, /, dfnum: _FloatLike_co, dfden: _ArrayFloat[ShapeT], nonc: _FloatLike_co, size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # 0d, 0d, Nd
    def noncentral_f[ShapeT: _Shape](
        self, /, dfnum: _FloatLike_co, dfden: _FloatLike_co, nonc: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d, >=0d, >0d
    def noncentral_f(
        self, /, dfnum: _ArrayLikeFloat_co, dfden: _ArrayLikeFloat_co, nonc: _NDArrayLikeFloat, size: None = None
    ) -> _ArrayF64: ...
    @overload  # >=0d, >0d, >=0d
    def noncentral_f(
        self, /, dfnum: _ArrayLikeFloat_co, dfden: _NDArrayLikeFloat, nonc: _ArrayLikeFloat_co, size: None = None
    ) -> _ArrayF64: ...
    @overload  # >0d, >=0d, >=0d
    def noncentral_f(
        self, /, dfnum: _NDArrayLikeFloat, dfden: _ArrayLikeFloat_co, nonc: _ArrayLikeFloat_co, size: None = None
    ) -> _ArrayF64: ...
    @overload  # >=0d, >=0d, >=0d (fallback)
    def noncentral_f(
        self, /, dfnum: _ArrayLikeFloat_co, dfden: _ArrayLikeFloat_co, nonc: _ArrayLikeFloat_co, size: None = None
    ) -> _ArrayF64 | Any: ...
    @overload  # size=<1d>
    def noncentral_f(
        self, /, dfnum: _ArrayLikeFloat_co, dfden: _ArrayLikeFloat_co, nonc: _ArrayLikeFloat_co, size: int
    ) -> Array1D[np.float64]: ...
    @overload  # size=<known>
    def noncentral_f[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, dfnum: _ArrayLikeFloat_co, dfden: _ArrayLikeFloat_co, nonc: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # size=<unknown>
    def noncentral_f(
        self, /, dfnum: _ArrayLikeFloat_co, dfden: _ArrayLikeFloat_co, nonc: _ArrayLikeFloat_co, size: _ShapeLike
    ) -> _ArrayF64: ...

    ###
    # discrete

    #
    @overload  # 0d bool | int
    def integers[AnyIntT: (bool, int)](
        self,
        low: _IntLike_co,
        high: _IntLike_co | None = None,
        size: None = None,
        *,
        dtype: type[AnyIntT],
        endpoint: bool = False,
    ) -> AnyIntT: ...
    @overload  # 0d integer dtype
    def integers[ScalarT: np.integer | np.bool](
        self,
        low: _IntLike_co,
        high: _IntLike_co | None = None,
        size: None = None,
        *,
        dtype: _DTypeLike[ScalarT],
        endpoint: bool = False,
    ) -> ScalarT: ...
    @overload  # 0d int64 (default)
    def integers(
        self,
        low: _IntLike_co,
        high: _IntLike_co | None = None,
        size: None = None,
        dtype: _DTypeLikeI64 = ...,
        endpoint: bool = False,
    ) -> np.int64: ...
    @overload  # 0d unknown
    def integers(
        self,
        low: _IntLike_co,
        high: _IntLike_co | None = None,
        size: None = None,
        dtype: DTypeLike | None = ...,
        endpoint: bool = False,
    ) -> Any: ...
    @overload  # Nd, 0d, dtype=<known>
    def integers[ScalarT: np.integer | np.bool, ShapeT: _Shape](
        self,
        low: _ArrayInt[ShapeT],
        high: _IntLike_co | None = None,
        size: None = None,
        *,
        dtype: _DTypeLike[ScalarT],
        endpoint: bool = False,
    ) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
    @overload  # 0d, Nd, dtype=<known>
    def integers[ScalarT: np.integer | np.bool, ShapeT: _Shape](
        self,
        low: _IntLike_co,
        high: _ArrayInt[ShapeT],
        size: None = None,
        *,
        dtype: _DTypeLike[ScalarT],
        endpoint: bool = False,
    ) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
    @overload  # Nd, 0d
    def integers[ShapeT: _Shape](
        self,
        low: _ArrayInt[ShapeT],
        high: _IntLike_co | None = None,
        size: None = None,
        dtype: _DTypeLikeI64 = ...,
        endpoint: bool = False,
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # 0d, Nd
    def integers[ShapeT: _Shape](
        self,
        low: _IntLike_co,
        high: _ArrayInt[ShapeT],
        size: None = None,
        dtype: _DTypeLikeI64 = ...,
        endpoint: bool = False,
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # Nd, 0d, dtype=<unknown>
    def integers[ShapeT: _Shape](
        self,
        low: _ArrayInt[ShapeT],
        high: _IntLike_co | None = None,
        size: None = None,
        dtype: DTypeLike | None = ...,
        endpoint: bool = False,
    ) -> np.ndarray[ShapeT]: ...
    @overload  # 0d, Nd, dtype=<unknown>
    def integers[ShapeT: _Shape](
        self,
        low: _IntLike_co,
        high: _ArrayInt[ShapeT],
        size: None = None,
        dtype: DTypeLike | None = ...,
        endpoint: bool = False,
    ) -> np.ndarray[ShapeT]: ...
    @overload  # integer dtype, size=<1d> (positional)
    def integers[ScalarT: np.integer | np.bool](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None,
        size: int,
        dtype: _DTypeLike[ScalarT],
        endpoint: bool = False,
    ) -> Array1D[ScalarT]: ...
    @overload  # integer dtype, size=<1d> (keyword)
    def integers[ScalarT: np.integer | np.bool](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        *,
        size: int,
        dtype: _DTypeLike[ScalarT],
        endpoint: bool = False,
    ) -> Array1D[ScalarT]: ...
    @overload  # integer dtype, size=<known> (positional)
    def integers[ScalarT: np.integer | np.bool, ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None,
        size: ShapeT,
        dtype: _DTypeLike[ScalarT],
        endpoint: bool = False,
    ) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
    @overload  # integer dtype, size=<known> (keyword)
    def integers[ScalarT: np.integer | np.bool, ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        *,
        size: ShapeT,
        dtype: _DTypeLike[ScalarT],
        endpoint: bool = False,
    ) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
    @overload  # integer dtype, size=<unknown>
    def integers[ScalarT: np.integer | np.bool](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        *,
        size: _ShapeLike,
        dtype: _DTypeLike[ScalarT],
        endpoint: bool = False,
    ) -> NDArray[ScalarT]: ...
    @overload  # int64 (default), size=<1d> (positional)
    def integers(
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None,
        size: int,
        dtype: _DTypeLikeI64 = ...,
        endpoint: bool = False,
    ) -> Array1D[np.int64]: ...
    @overload  # int64 (default), size=<1d> (keyword)
    def integers(
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        *,
        size: int,
        dtype: _DTypeLikeI64 = ...,
        endpoint: bool = False,
    ) -> Array1D[np.int64]: ...
    @overload  # int64 (default), size=<known> (positional)
    def integers[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None,
        size: ShapeT,
        dtype: _DTypeLikeI64 = ...,
        endpoint: bool = False,
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # int64 (default), size=<known> (keyword)
    def integers[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        *,
        size: ShapeT,
        dtype: _DTypeLikeI64 = ...,
        endpoint: bool = False,
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # int64 (default), size=<unknown>
    def integers(
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        *,
        size: _ShapeLike,
        dtype: _DTypeLikeI64 = ...,
        endpoint: bool = False,
    ) -> NDArray[np.int64]: ...
    @overload  # unknown, size=<1d> (positional)
    def integers(
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None,
        size: int,
        dtype: DTypeLike | None = ...,
        endpoint: bool = False,
    ) -> Array1D[Any]: ...
    @overload  # unknown, size=<1d> (keyword)
    def integers(
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        *,
        size: int,
        dtype: DTypeLike | None = ...,
        endpoint: bool = False,
    ) -> Array1D[Any]: ...
    @overload  # unknown, size=<known> (positional)
    def integers[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None,
        size: ShapeT,
        dtype: DTypeLike | None = ...,
        endpoint: bool = False,
    ) -> np.ndarray[ShapeT]: ...
    @overload  # unknown, size=<known> (keyword)
    def integers[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        *,
        size: ShapeT,
        dtype: DTypeLike | None = ...,
        endpoint: bool = False,
    ) -> np.ndarray[ShapeT]: ...
    @overload  # unknown, size=<unknown>
    def integers(
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        *,
        size: _ShapeLike,
        dtype: DTypeLike | None = ...,
        endpoint: bool = False,
    ) -> np.ndarray: ...
    @overload  # >=0d, integer dtype
    def integers[ScalarT: np.integer | np.bool](
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        size: _ShapeLike | None = None,
        *,
        dtype: _DTypeLike[ScalarT],
        endpoint: bool = False,
    ) -> NDArray[ScalarT] | Any: ...
    @overload  # >=0d, int64 (default)
    def integers(
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        size: _ShapeLike | None = None,
        dtype: _DTypeLikeI64 = ...,
        endpoint: bool = False,
    ) -> NDArray[np.int64] | Any: ...
    @overload  # >=0d, unknown
    def integers(
        self,
        low: _ArrayLikeInt_co,
        high: _ArrayLikeInt_co | None = None,
        size: _ShapeLike | None = None,
        dtype: DTypeLike | None = ...,
        endpoint: bool = False,
    ) -> np.ndarray | Any: ...

    #
    @overload  # 0d
    def zipf(self, /, a: _FloatLike_co, size: None = None) -> int: ...
    @overload  # Nd
    def zipf[ShapeT: _Shape](self, /, a: _ArrayFloat[ShapeT], size: None = None) -> _ArrayI64[ShapeT]: ...
    @overload  # >0d
    def zipf(self, /, a: _NDArrayLikeFloat, size: None = None) -> NDArray[np.int64]: ...
    @overload  # >=0d
    def zipf(self, /, a: _ArrayLikeFloat_co, size: None = None) -> NDArray[np.int64] | Any: ...
    @overload  # size=<1d>
    def zipf(self, /, a: _ArrayLikeFloat_co, size: int) -> Array1D[np.int64]: ...
    @overload  # size=<known>
    def zipf[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, a: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # size=<unknown>
    def zipf(self, /, a: _ArrayLikeFloat_co, size: _ShapeLike) -> NDArray[np.int64]: ...

    #
    @overload  # 0d
    def geometric(self, /, p: _FloatLike_co, size: None = None) -> int: ...
    @overload  # Nd
    def geometric[ShapeT: _Shape](self, /, p: _ArrayFloat[ShapeT], size: None = None) -> _ArrayI64[ShapeT]: ...
    @overload  # >0d
    def geometric(self, /, p: _NDArrayLikeFloat, size: None = None) -> NDArray[np.int64]: ...
    @overload  # >=0d
    def geometric(self, /, p: _ArrayLikeFloat_co, size: None = None) -> NDArray[np.int64] | Any: ...
    @overload  # size=<1d>
    def geometric(self, /, p: _ArrayLikeFloat_co, size: int) -> Array1D[np.int64]: ...
    @overload  # size=<known>
    def geometric[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, p: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # size=<unknown>
    def geometric(self, /, p: _ArrayLikeFloat_co, size: _ShapeLike) -> NDArray[np.int64]: ...

    #
    @overload  # 0d
    def logseries(self, /, p: _FloatLike_co, size: None = None) -> int: ...
    @overload  # Nd
    def logseries[ShapeT: _Shape](self, /, p: _ArrayFloat[ShapeT], size: None = None) -> _ArrayI64[ShapeT]: ...
    @overload  # >0d
    def logseries(self, /, p: _NDArrayLikeFloat, size: None = None) -> NDArray[np.int64]: ...
    @overload  # >=0d
    def logseries(self, /, p: _ArrayLikeFloat_co, size: None = None) -> NDArray[np.int64] | Any: ...
    @overload  # size=<1d>
    def logseries(self, /, p: _ArrayLikeFloat_co, size: int) -> Array1D[np.int64]: ...
    @overload  # size=<known>
    def logseries[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, p: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # size=<unknown>
    def logseries(self, /, p: _ArrayLikeFloat_co, size: _ShapeLike) -> NDArray[np.int64]: ...

    #
    @overload  # 0d (default)
    def poisson(self, /, lam: _FloatLike_co = 1.0, size: None = None) -> int: ...
    @overload  # Nd
    def poisson[ShapeT: _Shape](self, /, lam: _ArrayFloat[ShapeT], size: None = None) -> _ArrayI64[ShapeT]: ...
    @overload  # >0d
    def poisson(self, /, lam: _NDArrayLikeFloat, size: None = None) -> NDArray[np.int64]: ...
    @overload  # >=0d
    def poisson(self, /, lam: _ArrayLikeFloat_co, size: None = None) -> NDArray[np.int64] | Any: ...
    @overload  # size=<1d> (positional)
    def poisson(self, /, lam: _ArrayLikeFloat_co, size: int) -> Array1D[np.int64]: ...
    @overload  # size=<1d> (keyword)
    def poisson(self, /, lam: _ArrayLikeFloat_co = 1.0, *, size: int) -> Array1D[np.int64]: ...
    @overload  # size=<known> (positional)
    def poisson[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, lam: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # size=<known> (keyword)
    def poisson[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, lam: _ArrayLikeFloat_co = 1.0, *, size: ShapeT
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # size=<unknown> (positional)
    def poisson(self, /, lam: _ArrayLikeFloat_co, size: _ShapeLike) -> NDArray[np.int64]: ...
    @overload  # size=<unknown> (keyword)
    def poisson(self, /, lam: _ArrayLikeFloat_co = 1.0, *, size: _ShapeLike) -> NDArray[np.int64]: ...

    #
    @overload  # 0d, 0d
    def binomial(self, /, n: _IntLike_co, p: _FloatLike_co, size: None = None) -> int: ...
    @overload  # Nd, 0d
    def binomial[ShapeT: _Shape](self, /, n: _ArrayInt[ShapeT], p: _FloatLike_co, size: None = None) -> _ArrayI64[ShapeT]: ...
    @overload  # 0d, Nd
    def binomial[ShapeT: _Shape](self, /, n: _IntLike_co, p: _ArrayFloat[ShapeT], size: None = None) -> _ArrayI64[ShapeT]: ...
    @overload  # >=0d, >0d
    def binomial(self, /, n: _ArrayLikeInt_co, p: _NDArrayLikeFloat, size: None = None) -> NDArray[np.int64]: ...
    @overload  # >0d, >=0d
    def binomial(self, /, n: _NDArrayLikeInt, p: _ArrayLikeFloat_co, size: None = None) -> NDArray[np.int64]: ...
    @overload  # >=0d, >=0d
    def binomial(self, /, n: _ArrayLikeInt_co, p: _ArrayLikeFloat_co, size: None = None) -> NDArray[np.int64] | Any: ...
    @overload  # size=<1d>
    def binomial(self, /, n: _ArrayLikeInt_co, p: _ArrayLikeFloat_co, size: int) -> Array1D[np.int64]: ...
    @overload  # size=<known>
    def binomial[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, n: _ArrayLikeInt_co, p: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # size=<unknown>
    def binomial(self, /, n: _ArrayLikeInt_co, p: _ArrayLikeFloat_co, size: _ShapeLike) -> NDArray[np.int64]: ...

    #
    @overload  # 0d, 0d
    def negative_binomial(self, /, n: _FloatLike_co, p: _FloatLike_co, size: None = None) -> int: ...
    @overload  # Nd, 0d
    def negative_binomial[ShapeT: _Shape](
        self, /, n: _ArrayFloat[ShapeT], p: _FloatLike_co, size: None = None
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # 0d, Nd
    def negative_binomial[ShapeT: _Shape](
        self, /, n: _FloatLike_co, p: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # >=0d, >0d
    def negative_binomial(self, /, n: _ArrayLikeFloat_co, p: _NDArrayLikeFloat, size: None = None) -> NDArray[np.int64]: ...
    @overload  # >0d, >=0d
    def negative_binomial(self, /, n: _NDArrayLikeFloat, p: _ArrayLikeFloat_co, size: None = None) -> NDArray[np.int64]: ...
    @overload  # >=0d, >=0d
    def negative_binomial(
        self, /, n: _ArrayLikeFloat_co, p: _ArrayLikeFloat_co, size: None = None
    ) -> NDArray[np.int64] | Any: ...
    @overload  # size=<1d>
    def negative_binomial(self, /, n: _ArrayLikeFloat_co, p: _ArrayLikeFloat_co, size: int) -> Array1D[np.int64]: ...
    @overload  # size=<known>
    def negative_binomial[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, n: _ArrayLikeFloat_co, p: _ArrayLikeFloat_co, size: ShapeT
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # size=<unknown>
    def negative_binomial(self, /, n: _ArrayLikeFloat_co, p: _ArrayLikeFloat_co, size: _ShapeLike) -> NDArray[np.int64]: ...

    #
    @overload  # 0d, 0d, 0d
    def hypergeometric(self, /, ngood: _IntLike_co, nbad: _IntLike_co, nsample: _IntLike_co, size: None = None) -> int: ...
    @overload  # Nd, 0d, 0d
    def hypergeometric[ShapeT: _Shape](
        self, /, ngood: _ArrayInt[ShapeT], nbad: _IntLike_co, nsample: _IntLike_co, size: None = None
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # 0d, Nd, 0d
    def hypergeometric[ShapeT: _Shape](
        self, /, ngood: _IntLike_co, nbad: _ArrayInt[ShapeT], nsample: _IntLike_co, size: None = None
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # 0d, 0d, Nd
    def hypergeometric[ShapeT: _Shape](
        self, /, ngood: _IntLike_co, nbad: _IntLike_co, nsample: _ArrayInt[ShapeT], size: None = None
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # >=0d, >=0d, >0d
    def hypergeometric(
        self, /, ngood: _ArrayLikeInt_co, nbad: _ArrayLikeInt_co, nsample: _NDArrayLikeInt, size: None = None
    ) -> NDArray[np.int64] | Any: ...
    @overload  # >=0d, >0d, >=0d
    def hypergeometric(
        self, /, ngood: _ArrayLikeInt_co, nbad: _NDArrayLikeInt, nsample: _ArrayLikeInt_co, size: None = None
    ) -> NDArray[np.int64] | Any: ...
    @overload  # >0d, >=0d, >=0d
    def hypergeometric(
        self, /, ngood: _NDArrayLikeInt, nbad: _ArrayLikeInt_co, nsample: _ArrayLikeInt_co, size: None = None
    ) -> NDArray[np.int64] | Any: ...
    @overload  # >=0d, >=0d, >=0d
    def hypergeometric(
        self, /, ngood: _ArrayLikeInt_co, nbad: _ArrayLikeInt_co, nsample: _ArrayLikeInt_co, size: None = None
    ) -> NDArray[np.int64] | Any: ...
    @overload  # size=<1d>
    def hypergeometric(
        self, /, ngood: _ArrayLikeInt_co, nbad: _ArrayLikeInt_co, nsample: _ArrayLikeInt_co, size: int
    ) -> Array1D[np.int64]: ...
    @overload  # size=<known>
    def hypergeometric[ShapeT: (_0D, _1D, _2D, _3D)](
        self, /, ngood: _ArrayLikeInt_co, nbad: _ArrayLikeInt_co, nsample: _ArrayLikeInt_co, size: ShapeT
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # size=<unknown>
    def hypergeometric(
        self, /, ngood: _ArrayLikeInt_co, nbad: _ArrayLikeInt_co, nsample: _ArrayLikeInt_co, size: _ShapeLike
    ) -> NDArray[np.int64]: ...

    ###
    # multivariate

    #
    @overload  # size=None (default)
    def dirichlet(self, /, alpha: _ArrayLikeFloat_co, size: None = None) -> Array1D[np.float64]: ...
    @overload  # size=<just unknown>  (workaround)
    def dirichlet(self, /, alpha: _ArrayLikeFloat_co, size: _JustAnyShape) -> NDArray[np.float64]: ...
    @overload  # size=<1d>
    def dirichlet(self, /, alpha: _ArrayLikeFloat_co, size: int | tuple[int]) -> Array2D[np.float64]: ...
    @overload  # size=<2d>
    def dirichlet(self, /, alpha: _ArrayLikeFloat_co, size: tuple[int, int]) -> Array3D[np.float64]: ...
    @overload  # size=<3d>
    def dirichlet(self, /, alpha: _ArrayLikeFloat_co, size: tuple[int, int, int]) -> Array4D[np.float64]: ...
    @overload  # size=<unknown>
    def dirichlet(self, /, alpha: _ArrayLikeFloat_co, size: _ShapeLike) -> NDArray[np.float64]: ...

    #
    @overload  # size=None (default)
    def multivariate_normal(
        self,
        /,
        mean: _ArrayLikeFloat_co,
        cov: _ArrayLikeFloat_co,
        size: None = None,
        check_valid: _CheckValid = "warn",
        tol: float = 1e-8,
        *,
        method: _MethodMVN = "svd",
    ) -> Array1D[np.float64]: ...
    @overload  # size=<just unknown>  (workaround)
    def multivariate_normal(
        self,
        /,
        mean: _ArrayLikeFloat_co,
        cov: _ArrayLikeFloat_co,
        size: _JustAnyShape,
        check_valid: _CheckValid = "warn",
        tol: float = 1e-8,
        *,
        method: _MethodMVN = "svd",
    ) -> NDArray[np.float64]: ...
    @overload  # size=<1d>
    def multivariate_normal(
        self,
        /,
        mean: _ArrayLikeFloat_co,
        cov: _ArrayLikeFloat_co,
        size: int | tuple[int],
        check_valid: _CheckValid = "warn",
        tol: float = 1e-8,
        *,
        method: _MethodMVN = "svd",
    ) -> Array2D[np.float64]: ...
    @overload  # size=<2d>
    def multivariate_normal(
        self,
        /,
        mean: _ArrayLikeFloat_co,
        cov: _ArrayLikeFloat_co,
        size: tuple[int, int],
        check_valid: _CheckValid = "warn",
        tol: float = 1e-8,
        *,
        method: _MethodMVN = "svd",
    ) -> Array3D[np.float64]: ...
    @overload  # size=<3d>
    def multivariate_normal(
        self,
        /,
        mean: _ArrayLikeFloat_co,
        cov: _ArrayLikeFloat_co,
        size: tuple[int, int, int],
        check_valid: _CheckValid = "warn",
        tol: float = 1e-8,
        *,
        method: _MethodMVN = "svd",
    ) -> Array4D[np.float64]: ...
    @overload  # size=<unknown>
    def multivariate_normal(
        self,
        /,
        mean: _ArrayLikeFloat_co,
        cov: _ArrayLikeFloat_co,
        size: _ShapeLike,
        check_valid: _CheckValid = "warn",
        tol: float = 1e-8,
        *,
        method: _MethodMVN = "svd",
    ) -> NDArray[np.float64]: ...

    #
    @overload  # 0d, Nd, size=None (default)
    def multinomial[ShapeT: _Shape](
        self, /, n: _IntLike_co, pvals: _ArrayFloat[ShapeT], size: None = None
    ) -> _ArrayI64[ShapeT]: ...
    @overload  # 0d, 1d, size=None (default)
    def multinomial(self, /, n: _IntLike_co, pvals: Sequence[_FloatLike_co], size: None = None) -> Array1D[np.int64]: ...
    @overload  # ?d, >=0d, size=None (default)  (workaround)
    def multinomial(
        self, /, n: _ArrayJustND[np.generic[int]], pvals: _ArrayLikeFloat_co, size: None = None
    ) -> NDArray[np.int64]: ...
    @overload  # 1d, ?d, size=None (default)  (workaround)
    def multinomial(
        self, /, n: _ArrayInt[_1D], pvals: _ArrayJustND[np.generic[float]], size: None = None
    ) -> NDArray[np.int64]: ...
    @overload  # 1d, <=2d, size=None (default)
    def multinomial(
        self, /, n: _ArrayInt[_1D], pvals: _ArrayFloat[_1D | _2D] | Sequence[_FloatLike_co], size: None = None
    ) -> Array2D[np.int64]: ...
    @overload  # >=0d, >=0d, size=None (default)
    def multinomial(
        self, /, n: _ArrayLikeInt_co, pvals: _ArrayLikeFloat_co, size: None = None
    ) -> NDArray[np.int64]: ...
    @overload  # size=<just unknown>  (workaround)
    def multinomial(
        self, /, n: _ArrayLikeInt_co, pvals: _ArrayLikeFloat_co, size: _JustAnyShape
    ) -> NDArray[np.int64]: ...
    @overload  # size=<1d>
    def multinomial(
        self, /, n: _ArrayLikeInt_co, pvals: _ArrayLikeFloat_co, size: int | tuple[int]
    ) -> Array2D[np.int64]: ...
    @overload  # size=<2d>
    def multinomial(
        self, /, n: _ArrayLikeInt_co, pvals: _ArrayLikeFloat_co, size: tuple[int, int]
    ) -> Array3D[np.int64]: ...
    @overload  # size=<3d>
    def multinomial(
        self, /, n: _ArrayLikeInt_co, pvals: _ArrayLikeFloat_co, size: tuple[int, int, int]
    ) -> Array4D[np.int64]: ...
    @overload  # size=<unknown>
    def multinomial(
        self, /, n: _ArrayLikeInt_co, pvals: _ArrayLikeFloat_co, size: _ShapeLike
    ) -> NDArray[np.int64]: ...

    #
    @overload  # size=None (default)
    def multivariate_hypergeometric(
        self,
        /,
        colors: _ArrayLikeInt_co,
        nsample: int,
        size: None = None,
        method: _MethodMVHG = "marginals",
    ) -> Array1D[np.int64]: ...
    @overload  # size=<just unknown>  (workaround)
    def multivariate_hypergeometric(
        self,
        /,
        colors: _ArrayLikeInt_co,
        nsample: int,
        size: _JustAnyShape,
        method: _MethodMVHG = "marginals",
    ) -> NDArray[np.int64]: ...
    @overload  # size=<1d>
    def multivariate_hypergeometric(
        self,
        /,
        colors: _ArrayLikeInt_co,
        nsample: int,
        size: int | tuple[int],
        method: _MethodMVHG = "marginals",
    ) -> Array2D[np.int64]: ...
    @overload  # size=<2d>
    def multivariate_hypergeometric(
        self,
        /,
        colors: _ArrayLikeInt_co,
        nsample: int,
        size: tuple[int, int],
        method: _MethodMVHG = "marginals",
    ) -> Array3D[np.int64]: ...
    @overload  # size=<3d>
    def multivariate_hypergeometric(
        self,
        /,
        colors: _ArrayLikeInt_co,
        nsample: int,
        size: tuple[int, int, int],
        method: _MethodMVHG = "marginals",
    ) -> Array4D[np.int64]: ...
    @overload  # size=<unknown>
    def multivariate_hypergeometric(
        self,
        /,
        colors: _ArrayLikeInt_co,
        nsample: int,
        size: _ShapeLike,
        method: _MethodMVHG = "marginals",
    ) -> NDArray[np.int64]: ...

    ###
    # resampling

    # axis must be 0 for MutableSequence
    @overload
    def shuffle(self, /, x: np.ndarray, axis: int = 0) -> None: ...
    @overload
    def shuffle(self, /, x: MutableSequence[Any], axis: Literal[0] = 0) -> None: ...

    #
    @overload  # int -> 1d
    def permutation(self, /, x: int, axis: int = 0) -> Array1D[np.int64]: ...
    @overload  # known array
    def permutation[ArrayT: np.ndarray](self, /, x: ArrayT, axis: int = 0) -> ArrayT: ...
    @overload  # 1d bool
    def permutation(self, /, x: list[bool], axis: int = 0) -> Array1D[np.bool]: ...
    @overload  # 1d int
    def permutation(self, /, x: list[int], axis: int = 0) -> Array1D[np.int_]: ...
    @overload  # 1d float
    def permutation(self, /, x: list[float], axis: int = 0) -> Array1D[np.float64]: ...
    @overload  # 1d complex
    def permutation(self, /, x: list[complex], axis: int = 0) -> Array1D[np.complex128]: ...
    @overload  # 2d bool
    def permutation(self, /, x: Sequence[list[bool]], axis: int = 0) -> Array2D[np.bool]: ...
    @overload  # 2d int
    def permutation(self, /, x: Sequence[list[int]], axis: int = 0) -> Array2D[np.int_]: ...
    @overload  # 2d float
    def permutation(self, /, x: Sequence[list[float]], axis: int = 0) -> Array2D[np.float64]: ...
    @overload  # 2d complex
    def permutation(self, /, x: Sequence[list[complex]], axis: int = 0) -> Array2D[np.complex128]: ...
    @overload  # ?d known dtype
    def permutation[ScalarT: np.generic](self, /, x: _ArrayLike[ScalarT], axis: int = 0) -> NDArray[ScalarT]: ...
    @overload  # ?d unknown dtype
    def permutation(self, /, x: ArrayLike, axis: int = 0) -> NDArray[Any]: ...

    #
    @overload  # does not preserve `ndarray` subtypes
    def permuted[ShapeT: _Shape, DTypeT: np.dtype](
        self, /, x: np.ndarray[ShapeT, DTypeT], *, axis: int | None = None, out: None = None
    ) -> np.ndarray[ShapeT, DTypeT]: ...
    @overload
    def permuted(self, /, x: ArrayLike, *, axis: int | None = None, out: None = None) -> np.ndarray: ...
    @overload
    def permuted[ArrayT: np.ndarray](self, /, x: ArrayLike, *, axis: int | None = None, out: ArrayT) -> ArrayT: ...

    #
    @overload  # 0d int, size=None (default)
    def choice(
        self,
        /,
        a: _IntLike_co,
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> int: ...
    @overload  # ?d known, size=None (default)  (workaround)
    def choice[ScalarT: np.generic](
        self,
        /,
        a: _ArrayJustND[ScalarT],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> Any: ...
    @overload  # 1d ~bool, size=None (default)
    def choice(
        self,
        /,
        a: list[bool],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> np.bool: ...
    @overload  # 1d ~int, size=None (default)
    def choice(
        self,
        /,
        a: list[int],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> np.int_: ...
    @overload  # 1d ~float, size=None (default)
    def choice(
        self,
        /,
        a: list[float],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> np.float64: ...
    @overload  # 1d ~str, size=None (default)
    def choice(
        self,
        /,
        a: list[str],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> np.str_: ...
    @overload  # 1d known, size=None (default)
    def choice[ScalarT: np.generic](
        self,
        /,
        a: _ToArray1D[ScalarT],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> ScalarT: ...
    @overload  # >1d ~bool, size=None (default)
    def choice(
        self,
        /,
        a: Sequence[list[bool]],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[np.bool]: ...
    @overload  # >1d ~int, size=None (default)
    def choice(
        self,
        /,
        a: Sequence[list[int]],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[np.int_]: ...
    @overload  # >1d ~float, size=None (default)
    def choice(
        self,
        /,
        a: Sequence[list[float]],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[np.float64]: ...
    @overload  # >1d ~str, size=None (default)
    def choice(
        self,
        /,
        a: Sequence[list[str]],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[np.str_]: ...
    @overload  # >=0d known, size=None (default)
    def choice[ScalarT: np.generic](
        self,
        /,
        a: NDArray[ScalarT],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[ScalarT]: ...
    @overload  # ?d unknown, size=None (default)
    def choice(
        self,
        /,
        a: ArrayLike | Sequence[Any],
        size: None = None,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> Any: ...
    @overload  # 1d ~bool, size=<1d>
    def choice(
        self,
        /,
        a: list[bool],
        size: int,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> Array1D[np.bool]: ...
    @overload  # 1d ~bool, size=<known>
    def choice[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        /,
        a: list[bool],
        size: ShapeT,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> np.ndarray[ShapeT, np.dtype[np.bool]]: ...
    @overload  # >=0d ~bool, size=<unknown>
    def choice(
        self,
        /,
        a: _NestedList[bool],
        size: _ShapeLike,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[np.bool]: ...
    @overload  # 1d ~int, size=<1d>
    def choice(
        self,
        /,
        a: _IntLike_co | list[int],
        size: int,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> Array1D[np.int_]: ...
    @overload  # 1d ~int, size=<known>
    def choice[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        /,
        a: _IntLike_co | list[int],
        size: ShapeT,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> np.ndarray[ShapeT, np.dtype[np.int_]]: ...
    @overload  # >=0d ~int, size=<unknown>
    def choice(
        self,
        /,
        a: _IntLike_co | _NestedList[int],
        size: _ShapeLike,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[np.int_]: ...
    @overload  # 1d ~float, size=<1d>
    def choice(
        self,
        /,
        a: list[float],
        size: int,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> Array1D[np.float64]: ...
    @overload  # 1d ~float, size=<known>
    def choice[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        /,
        a: list[float],
        size: ShapeT,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> _ArrayF64[ShapeT]: ...
    @overload  # >=0d ~float, size=<unknown>
    def choice(
        self,
        /,
        a: _NestedList[float],
        size: _ShapeLike,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[np.float64]: ...
    @overload  # 1d ~str, size=<1d>
    def choice(
        self,
        /,
        a: list[str],
        size: int,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> Array1D[np.str_]: ...
    @overload  # 1d ~str, size=<known>
    def choice[ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        /,
        a: list[str],
        size: ShapeT,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> np.ndarray[ShapeT, np.dtype[np.str_]]: ...
    @overload  # >=0d ~str, size=<unknown>
    def choice(
        self,
        /,
        a: _NestedList[str],
        size: _ShapeLike,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[np.str_]: ...
    @overload  # ?d known, size=<unknown>  (workaround)
    def choice[ScalarT: np.generic](
        self,
        /,
        a: _ArrayJustND[ScalarT],
        size: _ShapeLike,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[ScalarT]: ...
    @overload  # 1d known, size=<1d>
    def choice[ScalarT: np.generic](
        self,
        /,
        a: _ToArray1D[ScalarT],
        size: int,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> Array1D[ScalarT]: ...
    @overload  # 1d known, size=<known>
    def choice[ScalarT: np.generic, ShapeT: (_0D, _1D, _2D, _3D)](
        self,
        /,
        a: _ToArray1D[ScalarT],
        size: ShapeT,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
    @overload  # >=0d known, size=<unknown>
    def choice[ScalarT: np.generic](
        self,
        /,
        a: _ArrayLike[ScalarT],
        size: _ShapeLike,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> NDArray[ScalarT]: ...
    @overload  # >=0d unknown, size=<unknown>
    def choice(
        self,
        /,
        a: ArrayLike | Sequence[Any],
        size: _ShapeLike,
        replace: bool = True,
        p: _ArrayLikeFloat_co | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> np.ndarray: ...

def default_rng(seed: _ArrayLikeInt_co | SeedSequence | BitGenerator | Generator | RandomState | None = None) -> Generator: ...
