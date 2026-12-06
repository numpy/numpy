from _typeshed import Incomplete
from collections.abc import Callable, Iterable, Sequence
from typing import (
    Any,
    Concatenate,
    Generic,
    Literal as L,
    Never,
    Protocol,
    SupportsIndex,
    SupportsInt,
    TypeIs,
    TypeVar,
    overload,
    type_check_only,
)
from warnings import deprecated

import numpy as np
from numpy import _OrderKACF
from numpy._core.multiarray import bincount
from numpy._globals import _NoValueType
from numpy._typing import (
    Array0D,
    Array1D,
    Array2D,
    Array3D,
    Array4D,
    ArrayLike,
    DTypeLike,
    NDArray,
    _ArrayLike,
    _ArrayLikeBool_co,
    _ArrayLikeComplex128_co,
    _ArrayLikeComplex_co,
    _ArrayLikeFloat_co,
    _ArrayLikeInt_co,
    _ArrayLikeNumber_co,
    _ArrayLikeObject_co,
    _ComplexLike_co,
    _DTypeLike,
    _FloatLike_co,
    _NestedSequence as _SeqND,
    _NumberLike_co,
    _ScalarLike_co,
    _Shape,
    _ShapeLike,
    _SupportsArray,
)
from numpy._typing._array_like import _DualArrayLike

__all__ = [
    "select",
    "piecewise",
    "trim_zeros",
    "copy",
    "iterable",
    "percentile",
    "diff",
    "gradient",
    "angle",
    "unwrap",
    "sort_complex",
    "flip",
    "rot90",
    "extract",
    "place",
    "vectorize",
    "asarray_chkfinite",
    "average",
    "bincount",
    "digitize",
    "cov",
    "corrcoef",
    "median",
    "sinc",
    "hamming",
    "hanning",
    "bartlett",
    "blackman",
    "kaiser",
    "trapezoid",
    "i0",
    "meshgrid",
    "delete",
    "insert",
    "append",
    "interp",
    "quantile",
]

_ScalarT_co = TypeVar("_ScalarT_co", bound=np.generic, default=Any, covariant=True)
_PyFuncT_co = TypeVar("_PyFuncT_co", bound=Callable[..., object] | _NoValueType, default=Callable[..., Any], covariant=True)
_Shape1T = TypeVar("_Shape1T", bound=tuple[int, *tuple[int, ...]])
_AnyScalarT = TypeVar(
    "_AnyScalarT",
    np.bool, np.intp, np.int64, np.int32, np.int16, np.int8, np.uint64, np.uint32, np.uint16, np.uint8,
    np.float64, np.longdouble, np.float32, np.float16, np.complex128, np.clongdouble, np.complex64,
    np.timedelta64, np.datetime64, np.str_, np.bytes_, np.void, np.object_,
)

type _ArrayLike1D[ScalarT: np.generic] = _SupportsArray[np.dtype[ScalarT]] | Sequence[ScalarT]

type _integer_co = np.integer | np.bool
type _int16_co = np.int8 | np.uint8 | np.int16
type _uint16_co = np.uint8 | np.uint16
type _float32_co = np.float32 | np.float16 | _integer_co
type _float64_co = np.float64 | _integer_co
type _floating_co = np.floating | _integer_co

# non-trivial scalar-types that will become `complex128` in `sort_complex()`,
# i.e. all numeric scalar types except for `[u]int{8,16} | longdouble`
type _SortsToComplex128 = (
    np.bool
    | np.int32
    | np.uint32
    | np.int64
    | np.uint64
    | np.float16
    | np.float32
    | np.float64
    | np.timedelta64
    | np.object_
)
type _ScalarNumeric = np.inexact | np.timedelta64 | np.object_
type _Numeric_co = np.number | np.bool | np.timedelta64 | np.object_
type _InexactDouble = np.float64 | np.longdouble | np.complex128 | np.clongdouble
type _ArrayLikeNumeric_co = _DualArrayLike[np.dtype[_Numeric_co], complex]
type _RealDouble = np.float64 | np.longdouble
type _Time = np.timedelta64 | np.datetime64
# array-likes whose `append` result dtype will change for a Python `int` operand
type _ToIntAppendChanges = (
    _SupportsArray[
        np.dtype[np.int8 | np.int16 | np.uint8 | np.uint16 | np.uint32 | np.float16 | np.float32 | np.complex64 | np.character]
    ]
    | str
    | bytes
)

type _Array[ShapeT: _Shape, ScalarT: np.generic] = np.ndarray[ShapeT, np.dtype[ScalarT]]
type _ArrayMax2D[ScalarT: np.generic] = np.ndarray[tuple[int] | tuple[int, int], np.dtype[ScalarT]]
# workaround for mypy and pyright not following the typing spec for overloads
type _ArrayNoD[ScalarT: np.generic] = np.ndarray[tuple[Never, Never, Never, Never], np.dtype[ScalarT]]

type _Seq1D[T] = Sequence[T]
type _Seq2D[T] = Sequence[Sequence[T]]
type _Seq3D[T] = Sequence[Sequence[Sequence[T]]]
type _Seq4D[T] = Sequence[Sequence[Sequence[Sequence[T]]]]
type _ListSeqND[T] = list[T] | _SeqND[list[T]]

type _ToArray1D[ScalarT: np.generic, T] = Array1D[ScalarT] | _Seq1D[T]
type _ToArrayND[ScalarT: np.generic, T] = _SupportsArray[np.dtype[ScalarT]] | _SeqND[_SupportsArray[np.dtype[ScalarT]] | T]

type _Vectorize1[ScalarT: np.generic] = vectorize[ScalarT, Callable[[Any], object]]
type _Vectorize2[ScalarT: np.generic] = vectorize[ScalarT, Callable[[Any, Any], object]]
type _Vectorize3P[ScalarT: np.generic] = vectorize[ScalarT, Callable[Concatenate[Any, Any, Any, ...], object]]

type _Tuple2[T] = tuple[T, T]
type _Tuple3[T] = tuple[T, T, T]
type _Tuple4[T] = tuple[T, T, T, T]

type _Mesh1[ScalarT: np.generic] = tuple[Array1D[ScalarT]]
type _Mesh2[ScalarT: np.generic, ScalarT1: np.generic] = tuple[Array2D[ScalarT], Array2D[ScalarT1]]
type _Mesh3[ScalarT: np.generic, ScalarT1: np.generic, ScalarT2: np.generic] = tuple[
    Array3D[ScalarT], Array3D[ScalarT1], Array3D[ScalarT2]
]
type _Mesh4[ScalarT: np.generic, ScalarT1: np.generic, ScalarT2: np.generic, ScalarT3: np.generic] = tuple[
    Array4D[ScalarT], Array4D[ScalarT1], Array4D[ScalarT2], Array4D[ScalarT3]
]

type _IndexLike = slice | _ArrayLikeInt_co

type _Indexing = L["ij", "xy"]
type _InterpolationMethod = L[
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "linear",
    "median_unbiased",
    "normal_unbiased",
    "lower",
    "higher",
    "midpoint",
    "nearest",
]

# The resulting value will be used as `y[cond] = func(vals, *args, **kw)`, so in can
# return any (usually 1d) array-like or scalar-like compatible with the input.
type _PiecewiseFunction[ScalarT: np.generic, **Tss] = Callable[Concatenate[NDArray[ScalarT], Tss], ArrayLike]
type _PiecewiseFunctions[ScalarT: np.generic, **Tss] = _SizedIterable[_PiecewiseFunction[ScalarT, Tss] | _ScalarLike_co]

@type_check_only
class _TrimZerosSequence[T](Protocol):
    def __len__(self, /) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> object: ...
    @overload
    def __getitem__(self, key: slice, /) -> T: ...

@type_check_only
class _SupportsRMulFloat[T](Protocol):
    def __rmul__(self, other: float, /) -> T: ...

@type_check_only
class _SizedIterable[T](Protocol):
    def __iter__(self) -> Iterable[T]: ...
    def __len__(self) -> int: ...

###

class vectorize(Generic[_ScalarT_co, _PyFuncT_co]):
    __doc__: str | None
    __module__: L["numpy"] = "numpy"  # pyrefly: ignore[bad-override]
    pyfunc: Callable[..., Any]
    cache: bool
    signature: str | None
    otypes: str | None
    excluded: set[int | str]

    @overload  # ?, signature=<given>
    def __init__(
        self: vectorize[Any, Callable[[], object]],
        /,
        pyfunc: Callable[..., _ScalarLike_co],
        otypes: str | Iterable[DTypeLike] | None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        *,
        signature: str,
    ) -> None: ...
    @overload  # (?, ...), signature=<given>
    def __init__(
        self: vectorize[Any, Callable[[], tuple[Any, ...]]],
        /,
        pyfunc: Callable[..., tuple[Any, ...]],
        otypes: str | Iterable[DTypeLike] | None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        *,
        signature: str,
    ) -> None: ...
    @overload  # ?, signature=<given>
    def __init__(
        self: vectorize[Any, Callable[[], object]],
        /,
        pyfunc: Callable[..., object],
        otypes: str | Iterable[DTypeLike] | None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        *,
        signature: str,
    ) -> None: ...
    @overload  # ?, otypes=<given>
    def __init__[FuncT: Callable[..., _ScalarLike_co]](
        self: vectorize[Any, FuncT],
        /,
        pyfunc: FuncT,
        otypes: str | Iterable[DTypeLike],
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # (?, ...), otypes=<given>
    def __init__(
        self: vectorize[Any, Callable[[], tuple[Any, ...]]],
        /,
        pyfunc: Callable[..., tuple[Any, ...]],
        otypes: str | Iterable[DTypeLike],
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # ?, otypes=<given>
    def __init__[FuncT: Callable[..., object]](
        self: vectorize[Any, FuncT],
        /,
        pyfunc: FuncT,
        otypes: str | Iterable[DTypeLike],
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # T
    def __init__[ScalarT: np.generic](
        self: vectorize[ScalarT, Callable[..., ScalarT]],
        /,
        pyfunc: Callable[..., ScalarT],
        otypes: None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # bool
    def __init__[FuncT: Callable[..., bool]](
        self: vectorize[np.bool, FuncT],
        /,
        pyfunc: FuncT,
        otypes: None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # ~int
    def __init__[FuncT: Callable[..., int]](
        self: vectorize[np.int_, FuncT],
        /,
        pyfunc: FuncT,
        otypes: None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # ~float
    def __init__[FuncT: Callable[..., float]](
        self: vectorize[np.float64, FuncT],
        /,
        pyfunc: FuncT,
        otypes: None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # ~complex
    def __init__[FuncT: Callable[..., complex]](
        self: vectorize[np.complex128, FuncT],
        /,
        pyfunc: FuncT,
        otypes: None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # ~str
    def __init__[FuncT: Callable[..., str]](
        self: vectorize[np.str_, FuncT],
        /,
        pyfunc: FuncT,
        otypes: None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # (?, ...)
    def __init__(
        self: vectorize[Any, Callable[[], tuple[Any, ...]]],
        /,
        pyfunc: Callable[..., tuple[Any, ...]],
        otypes: None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # ?
    def __init__[FuncT: Callable[..., object]](
        self: vectorize[Any, FuncT],
        /,
        pyfunc: FuncT,
        otypes: None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: None = None,
    ) -> None: ...
    @overload  # decorator
    def __init__(
        self: vectorize[Never, _NoValueType],
        /,
        pyfunc: _NoValueType = ...,  # np._NoValue
        *,
        otypes: str | Iterable[DTypeLike] | None = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: bool = False,
        signature: str | None = None,
    ) -> None: ...

    #
    @overload  # decorator, ?
    def __call__[FuncT: Callable[..., _ScalarLike_co]](
        self: vectorize[Never, _NoValueType],
        pyfunc: FuncT,
        /,
    ) -> vectorize[Any, FuncT]: ...
    @overload  # decorator, (?, ...)
    def __call__(
        self: vectorize[Never, _NoValueType],
        pyfunc: Callable[..., tuple[Any, ...]],
        /,
    ) -> vectorize[Any, Callable[[], tuple[Any, ...]]]: ...
    @overload  # decorator, ?
    def __call__[FuncT: Callable[..., object]](
        self: vectorize[Never, _NoValueType],
        pyfunc: FuncT,
        /,
    ) -> vectorize[Any, FuncT]: ...
    @overload  # 0d
    def __call__[ScalarT: np.generic](
        self: _Vectorize1[ScalarT],
        x: _ScalarLike_co,
        /,
    ) -> Array0D[ScalarT]: ...
    @overload  # Nd
    def __call__[ShapeT: _Shape, ScalarT: np.generic](
        self: _Vectorize1[ScalarT],
        x: np.ndarray[ShapeT],
        /,
    ) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
    @overload  # 0d, 0d
    def __call__[ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: _ScalarLike_co,
        y: _ScalarLike_co,
        /,
    ) -> Array0D[ScalarT]: ...
    @overload  # Nd, 0d
    def __call__[ShapeT: _Shape, ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: np.ndarray[ShapeT],
        y: _ScalarLike_co,
        /,
    ) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
    @overload  # 0d, Nd
    def __call__[ShapeT: _Shape, ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: _ScalarLike_co,
        y: np.ndarray[ShapeT],
        /,
    ) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
    @overload  # ?d, ?d  (workaround)
    def __call__[ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: _ArrayNoD[Any],
        y: np.ndarray,
        /,
    ) -> NDArray[ScalarT]: ...
    @overload  # ?d, ?d  (workaround)
    def __call__[ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: np.ndarray,
        y: _ArrayNoD[Any],
        /,
    ) -> NDArray[ScalarT]: ...
    @overload  # 1d, 1d
    def __call__[ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: Array1D[Any],
        y: Array1D[Any],
        /,
    ) -> Array1D[ScalarT]: ...
    @overload  # 1d, 2d
    def __call__[ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: Array1D[Any],
        y: Array2D[Any],
        /,
    ) -> Array2D[ScalarT]: ...
    @overload  # 2d, <=2d
    def __call__[ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: Array2D[Any],
        y: _ArrayMax2D[Any],
        /,
    ) -> Array2D[ScalarT]: ...
    @overload  # <=2d, 3d
    def __call__[ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: _ArrayMax2D[Any],
        y: Array3D[Any],
        /,
    ) -> Array3D[ScalarT]: ...
    @overload  # 3d, <=3d
    def __call__[ScalarT: np.generic](
        self: _Vectorize2[ScalarT],
        x: Array3D[Any],
        y: np.ndarray[tuple[int] | tuple[int, int] | tuple[int, int, int]],
        /,
    ) -> Array3D[ScalarT]: ...
    @overload  # 0d, 0d, 0d, *0d
    def __call__[ScalarT: np.generic](
        self: _Vectorize3P[ScalarT],
        x: _ScalarLike_co,
        y: _ScalarLike_co,
        z: _ScalarLike_co,
        /,
        *args: _ScalarLike_co,
    ) -> Array0D[ScalarT]: ...
    @overload  # 0d|Nd, 0d|Nd, 0d|Nd, *(0d|Nd)
    def __call__[ShapeT: _Shape, ScalarT: np.generic](
        self: _Vectorize3P[ScalarT],
        x: np.ndarray[ShapeT] | _ScalarLike_co,
        y: np.ndarray[ShapeT] | _ScalarLike_co,
        z: np.ndarray[ShapeT] | _ScalarLike_co,
        /,
        *args: np.ndarray[ShapeT] | _ScalarLike_co,
    ) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
    @overload  # ?d
    def __call__(
        self: vectorize[Any, Callable[..., _ScalarLike_co]],
        /,
        *args: object,
        **kwargs: object,
    ) -> NDArray[Any]: ...
    @overload  # tuple
    def __call__(
        self: vectorize[Any, Callable[[], tuple[Any, ...]]],
        /,
        *args: object,
        **kwargs: object,
    ) -> Any: ...
    @overload  # ?d  (fallback)
    def __call__(
        self: vectorize[Any, Callable[..., object]],
        /,
        *args: object,
        **kwargs: object,
    ) -> NDArray[Any]: ...

@overload
def rot90[ArrayT: np.ndarray](
    m: ArrayT,
    k: SupportsIndex = 1,
    axes: Sequence[SupportsIndex] = (0, 1),
) -> ArrayT: ...
@overload
def rot90[ScalarT: np.generic](
    m: _ArrayLike[ScalarT],
    k: SupportsIndex = 1,
    axes: Sequence[SupportsIndex] = (0, 1),
) -> NDArray[ScalarT]: ...
@overload
def rot90(
    m: ArrayLike,
    k: SupportsIndex = 1,
    axes: Sequence[SupportsIndex] = (0, 1),
) -> NDArray[Incomplete]: ...

# NOTE: Technically `flip` also accept scalars, but that has no effect and complicates
# the overloads significantly, so we ignore that case here.
@overload  # Nd T
def flip[ArrayT: np.ndarray](m: ArrayT, axis: int | tuple[int, ...] | None = None) -> ArrayT: ...
@overload  # 1d T
def flip[ScalarT: np.generic](m: _Seq1D[ScalarT], axis: int | tuple[int, ...] | None = None) -> Array1D[ScalarT]: ...
@overload  # 1d bool
def flip(m: _Seq1D[bool], axis: int | tuple[int, ...] | None = None) -> Array1D[np.bool]: ...
@overload  # 1d ~int
def flip(m: list[int], axis: int | tuple[int, ...] | None = None) -> Array1D[np.int_]: ...
@overload  # 1d ~float
def flip(m: list[float], axis: int | tuple[int, ...] | None = None) -> Array1D[np.float64]: ...
@overload  # 1d ~complex
def flip(m: list[complex], axis: int | tuple[int, ...] | None = None) -> Array1D[np.complex128]: ...
@overload  # 2d T
def flip[ScalarT: np.generic](m: _Seq2D[ScalarT], axis: int | tuple[int, ...] | None = None) -> Array2D[ScalarT]: ...
@overload  # 2d bool
def flip(m: _Seq2D[bool], axis: int | tuple[int, ...] | None = None) -> Array2D[np.bool]: ...
@overload  # 2d ~int
def flip(m: _Seq1D[list[int]], axis: int | tuple[int, ...] | None = None) -> Array2D[np.int_]: ...
@overload  # 2d ~float
def flip(m: _Seq1D[list[float]], axis: int | tuple[int, ...] | None = None) -> Array2D[np.float64]: ...
@overload  # 2d ~complex
def flip(m: _Seq1D[list[complex]], axis: int | tuple[int, ...] | None = None) -> Array2D[np.complex128]: ...
@overload  # ?d T
def flip[ScalarT: np.generic](m: _ArrayLike[ScalarT], axis: int | tuple[int, ...] | None = None) -> NDArray[ScalarT]: ...
@overload  # ?d
def flip(m: ArrayLike, axis: int | tuple[int, ...] | None = None) -> NDArray[Any]: ...

#
def iterable(y: object) -> TypeIs[Iterable[Any]]: ...

#
@overload  # Nd T, axis=None  (default)
def average[ScalarT: np.inexact](
    a: _ArrayLike[ScalarT],
    axis: None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> ScalarT: ...
@overload  # Nd +f64, axis=None  (default)
def average(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    axis: None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> np.float64: ...
@overload  # Nd ~complex, axis=None  (default)
def average(
    a: _ListSeqND[complex],
    axis: None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> np.complex128: ...
@overload  # ?d T, axis=<given>  (workaround)
def average[ScalarT: np.inexact](
    a: _ArrayNoD[ScalarT],
    axis: _ShapeLike,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> NDArray[ScalarT] | Any: ...
@overload  # ?d +f64, axis=<given>  (workaround)
def average(
    a: _ArrayNoD[_integer_co],
    axis: _ShapeLike,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> NDArray[np.float64] | Any: ...
@overload  # 1d T, axis=<given>
def average[ScalarT: np.inexact](
    a: Array1D[ScalarT] | _Seq1D[ScalarT],
    axis: int | tuple[int],
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> ScalarT: ...
@overload  # 1d +f64, axis=<given>
def average(
    a: Array1D[_integer_co] | _Seq1D[float],
    axis: int | tuple[int],
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> np.float64: ...
@overload  # 1d ~complex, axis=<given>
def average(
    a: list[complex],
    axis: int | tuple[int],
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> np.complex128: ...
@overload  # 2d T, axis=<given>
def average[ScalarT: np.inexact](
    a: Array2D[ScalarT] | _Seq2D[ScalarT],
    axis: int | tuple[int],
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> Array1D[ScalarT]: ...
@overload  # 2d +f64, axis=<given>
def average(
    a: Array2D[_integer_co] | _Seq2D[float],
    axis: int | tuple[int],
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> Array1D[np.float64]: ...
@overload  # 2d ~complex, axis=<given>
def average(
    a: _Seq1D[list[complex]],
    axis: int | tuple[int],
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> Array1D[np.complex128]: ...
@overload  # 3d T, axis=<given>
def average[ScalarT: np.inexact](
    a: Array3D[ScalarT] | _Seq3D[ScalarT],
    axis: int | tuple[int],
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> Array2D[ScalarT]: ...
@overload  # 3d +f64, axis=<given>
def average(
    a: Array3D[_integer_co] | _Seq3D[float],
    axis: int | tuple[int],
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> Array2D[np.float64]: ...
@overload  # 3d ~complex, axis=<given>
def average(
    a: _Seq2D[list[complex]],
    axis: int | tuple[int],
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> Array2D[np.complex128]: ...
@overload  # Nd T, keepdims=True
def average[ArrayT: NDArray[np.inexact]](
    a: ArrayT,
    axis: _ShapeLike | None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[True],
) -> ArrayT: ...
@overload  # Nd +f64, keepdims=True
def average[ShapeT: _Shape](
    a: _Array[ShapeT, _integer_co],
    axis: _ShapeLike | None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[True],
) -> _Array[ShapeT, np.float64]: ...
@overload  # Nd T, keepdims=True  (fallback)
def average[ScalarT: np.inexact](
    a: _ArrayLike[ScalarT],
    axis: _ShapeLike | None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[True],
) -> NDArray[ScalarT]: ...
@overload  # Nd +f64, keepdims=True  (fallback)
def average(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    axis: _ShapeLike | None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[True],
) -> NDArray[np.float64]: ...
@overload  # Nd ~complex, keepdims=True  (fallback)
def average(
    a: _ListSeqND[complex],
    axis: _ShapeLike | None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[True],
) -> NDArray[np.complex128]: ...
@overload  # fallback, keepdims=True
def average(
    a: _ArrayLikeNumber_co | _ArrayLikeObject_co,
    axis: _ShapeLike | None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[True],
) -> NDArray[Any]: ...
@overload  # Nd T, axis=<given>  (fallback)
def average[ScalarT: np.inexact](
    a: _ArrayLike[ScalarT],
    axis: _ShapeLike,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> NDArray[ScalarT] | Any: ...
@overload  # Nd +f64, axis=<given>  (fallback)
def average(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    axis: _ShapeLike,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> NDArray[np.float64] | Any: ...
@overload  # Nd ~complex, axis=<given>  (fallback)
def average(
    a: _ListSeqND[complex],
    axis: _ShapeLike,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> NDArray[np.complex128] | Any: ...
@overload  # fallback, axis=<given>
def average(
    a: _ArrayLikeNumber_co | _ArrayLikeObject_co,
    axis: _ShapeLike,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> NDArray[Any] | Any: ...
@overload  # fallback
def average(
    a: _ArrayLikeNumber_co | _ArrayLikeObject_co,
    axis: None = None,
    weights: _ArrayLikeNumber_co | None = None,
    returned: L[False] = False,
    *,
    keepdims: L[False] | _NoValueType = ...,
) -> Any: ...
@overload  # Nd T, axis=None, returned=True
def average[ScalarT: np.inexact](
    a: _ArrayLike[ScalarT],
    axis: None = None,
    weights: _ArrayLikeNumber_co | None = None,
    *,
    returned: L[True],
    keepdims: L[False] | _NoValueType = ...,
) -> _Tuple2[ScalarT]: ...
@overload  # Nd +f64, axis=None, returned=True
def average(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    axis: None = None,
    weights: _ArrayLikeNumber_co | None = None,
    *,
    returned: L[True],
    keepdims: L[False] | _NoValueType = ...,
) -> _Tuple2[np.float64]: ...
@overload  # fallback, returned=True
def average(
    a: _ArrayLikeNumber_co | _ArrayLikeObject_co,
    axis: None = None,
    weights: _ArrayLikeNumber_co | None = None,
    *,
    returned: L[True],
    keepdims: L[False] | _NoValueType = ...,
) -> _Tuple2[Any]: ...
@overload  # Nd T, keepdims=True, returned=True  (fallback)
def average[ScalarT: np.inexact](
    a: _ArrayLike[ScalarT],
    axis: _ShapeLike | None = None,
    weights: _ArrayLikeNumber_co | None = None,
    *,
    returned: L[True],
    keepdims: L[True],
) -> _Tuple2[NDArray[ScalarT]]: ...
@overload  # Nd +f64, keepdims=True, returned=True  (fallback)
def average(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    axis: _ShapeLike | None = None,
    weights: _ArrayLikeNumber_co | None = None,
    *,
    returned: L[True],
    keepdims: L[True],
) -> _Tuple2[NDArray[np.float64]]: ...
@overload  # fallback, keepdims=True, returned=True
def average(
    a: _ArrayLikeNumber_co | _ArrayLikeObject_co,
    axis: _ShapeLike | None = None,
    weights: _ArrayLikeNumber_co | None = None,
    *,
    returned: L[True],
    keepdims: L[True],
) -> _Tuple2[NDArray[Any]]: ...
@overload  # Nd T, axis=<given>, returned=True  (fallback)
def average[ScalarT: np.inexact](
    a: _ArrayLike[ScalarT],
    axis: _ShapeLike,
    weights: _ArrayLikeNumber_co | None = None,
    *,
    returned: L[True],
    keepdims: L[False] | _NoValueType = ...,
) -> _Tuple2[NDArray[ScalarT] | Any]: ...
@overload  # Nd +f64, axis=<given>, returned=True  (fallback)
def average(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    axis: _ShapeLike,
    weights: _ArrayLikeNumber_co | None = None,
    *,
    returned: L[True],
    keepdims: L[False] | _NoValueType = ...,
) -> _Tuple2[NDArray[np.float64] | Any]: ...
@overload  # fallback, axis=<given>, returned=True
def average(
    a: _ArrayLikeNumber_co | _ArrayLikeObject_co,
    axis: _ShapeLike,
    weights: _ArrayLikeNumber_co | None = None,
    *,
    returned: L[True],
    keepdims: L[False] | _NoValueType = ...,
) -> _Tuple2[NDArray[Any] | Any]: ...

#
@overload  # Nd T
def asarray_chkfinite[ShapeT: _Shape, DTypeT: np.dtype](
    a: np.ndarray[ShapeT, DTypeT], dtype: None = None, order: _OrderKACF = None
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload  # Nd T, dtype=<known>
def asarray_chkfinite[ShapeT: _Shape, ScalarT: np.generic](
    a: _Array[ShapeT, Any], dtype: _DTypeLike[ScalarT], order: _OrderKACF = None
) -> _Array[ShapeT, ScalarT]: ...
@overload  # Nd T, dtype=<unknown>
def asarray_chkfinite[ShapeT: _Shape](
    a: _Array[ShapeT, Any], dtype: DTypeLike, order: _OrderKACF = None
) -> _Array[ShapeT, Any]: ...
@overload  # ?d T
def asarray_chkfinite[ScalarT: np.generic](
    a: _ArrayLike[ScalarT], dtype: None = None, order: _OrderKACF = None
) -> NDArray[ScalarT]: ...
@overload  # 1d bool
def asarray_chkfinite(a: Sequence[bool], dtype: None = None, order: _OrderKACF = None) -> Array1D[np.bool]: ...
@overload  # 1d ~int
def asarray_chkfinite(a: list[int], dtype: None = None, order: _OrderKACF = None) -> Array1D[np.int_]: ...
@overload  # 1d ~float
def asarray_chkfinite(a: list[float], dtype: None = None, order: _OrderKACF = None) -> Array1D[np.float64]: ...
@overload  # 1d ~complex
def asarray_chkfinite(a: list[complex], dtype: None = None, order: _OrderKACF = None) -> Array1D[np.complex128]: ...
@overload  # 1d, dtype=<known>
def asarray_chkfinite[ScalarT: np.generic](
    a: Sequence[complex | np.generic], dtype: _DTypeLike[ScalarT], order: _OrderKACF = None
) -> Array1D[ScalarT]: ...
@overload  # 1d, dtype=<unknown>
def asarray_chkfinite(a: Sequence[complex | np.generic], dtype: DTypeLike, order: _OrderKACF = None) -> Array1D[Any]: ...
@overload  # ?d, dtype=<known>
def asarray_chkfinite[ScalarT: np.generic](
    a: object, dtype: _DTypeLike[ScalarT], order: _OrderKACF = None
) -> NDArray[ScalarT]: ...
@overload  # ?d  (fallback)
def asarray_chkfinite(a: object, dtype: DTypeLike | None = None, order: _OrderKACF = None) -> NDArray[Any]: ...

# NOTE: Contrary to the documentation, scalars are also accepted and treated as
# `[condlist]`. And even though the documentation says these should be boolean, in
# practice anything that `np.array(condlist, dtype=bool)` accepts will work, i.e. any
# array-like.
@overload  # this overload is required to avoid pyright rejecting all-scalar `funclist`
def piecewise[ShapeT: _Shape, ScalarT: np.generic](
    x: _Array[ShapeT, ScalarT],
    condlist: ArrayLike,
    funclist: _SizedIterable[_ScalarLike_co],
) -> _Array[ShapeT, ScalarT]: ...
@overload
def piecewise[ShapeT: _Shape, ScalarT: np.generic, **Tss](
    x: _Array[ShapeT, ScalarT],
    condlist: ArrayLike,
    funclist: _PiecewiseFunctions[Any, Tss],
    *args: Tss.args,
    **kw: Tss.kwargs,
) -> _Array[ShapeT, ScalarT]: ...
@overload
def piecewise[ScalarT: np.generic, **Tss](
    x: _ArrayLike[ScalarT],
    condlist: ArrayLike,
    funclist: _PiecewiseFunctions[Any, Tss],
    *args: Tss.args,
    **kw: Tss.kwargs,
) -> NDArray[ScalarT]: ...
@overload
def piecewise[ScalarT: np.generic, **Tss](
    x: ArrayLike,
    condlist: ArrayLike,
    funclist: _PiecewiseFunctions[ScalarT, Tss],
    *args: Tss.args,
    **kw: Tss.kwargs,
) -> NDArray[ScalarT]: ...

# NOTE: condition is usually boolean, but anything with zero/non-zero semantics works
@overload
def extract[ScalarT: np.generic](condition: ArrayLike, arr: _ArrayLike[ScalarT]) -> Array1D[ScalarT]: ...
@overload
def extract(condition: ArrayLike, arr: _SeqND[bool]) -> Array1D[np.bool]: ...
@overload
def extract(condition: ArrayLike, arr: _ListSeqND[int]) -> Array1D[np.int_]: ...
@overload
def extract(condition: ArrayLike, arr: _ListSeqND[float]) -> Array1D[np.float64]: ...
@overload
def extract(condition: ArrayLike, arr: _ListSeqND[complex]) -> Array1D[np.complex128]: ...
@overload
def extract(condition: ArrayLike, arr: _SeqND[bytes]) -> Array1D[np.bytes_]: ...
@overload
def extract(condition: ArrayLike, arr: _SeqND[str]) -> Array1D[np.str_]: ...
@overload
def extract(condition: ArrayLike, arr: ArrayLike) -> Array1D[Incomplete]: ...

# NOTE: unlike `extract`, passing non-boolean conditions for `condlist` will raise an
# error at runtime
@overload
def select[ArrayT: np.ndarray](
    condlist: _SizedIterable[_ArrayLikeBool_co],
    choicelist: Sequence[ArrayT],
    default: ArrayLike = 0,
) -> ArrayT: ...
@overload
def select[ScalarT: np.generic](
    condlist: _SizedIterable[_ArrayLikeBool_co],
    choicelist: Sequence[_ArrayLike[ScalarT]] | NDArray[ScalarT],
    default: ArrayLike = 0,
) -> NDArray[ScalarT]: ...
@overload
def select(
    condlist: _SizedIterable[_ArrayLikeBool_co],
    choicelist: Sequence[ArrayLike],
    default: ArrayLike = 0,
) -> np.ndarray: ...

# keep roughly in sync with `ma.core.copy`
@overload  # known array, subok=True (positional)
def copy[ArrayT: np.ndarray](a: ArrayT, order: _OrderKACF, subok: L[True]) -> ArrayT: ...
@overload  # known array, subok=True (keyword)
def copy[ArrayT: np.ndarray](a: ArrayT, order: _OrderKACF = "K", *, subok: L[True]) -> ArrayT: ...
@overload  # known array, subok=False (default)
def copy[ShapeT: _Shape, DTypeT: np.dtype](
    a: np.ndarray[ShapeT, DTypeT],
    order: _OrderKACF = "K",
    subok: L[False] = False,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload  # known array-like dtype
def copy[ScalarT: np.generic](
    a: _ArrayLike[ScalarT],
    order: _OrderKACF = "K",
    subok: bool = False,
) -> NDArray[ScalarT]: ...
@overload  # fallback
def copy(a: ArrayLike, order: _OrderKACF = "K", subok: L[False] = False) -> NDArray[Incomplete]: ...

#
@overload  # ?d, known inexact scalar-type
def gradient[ScalarT: np.inexact | np.timedelta64](
    f: _ArrayNoD[ScalarT],
    *varargs: _ArrayLikeNumber_co,
    axis: None = None,
    edge_order: L[1, 2] = 1,
    # `| Any` instead of ` | tuple` is returned to avoid several mypy_primer errors
) -> Array1D[ScalarT] | Any: ...
@overload  # 1d, known inexact scalar-type
def gradient[ScalarT: np.inexact | np.timedelta64](
    f: Array1D[ScalarT],
    *varargs: _ArrayLikeNumber_co,
    axis: None = None,
    edge_order: L[1, 2] = 1,
) -> Array1D[ScalarT]: ...
@overload  # 2d, known inexact scalar-type
def gradient[ScalarT: np.inexact | np.timedelta64](
    f: Array2D[ScalarT],
    *varargs: _ArrayLikeNumber_co,
    axis: None = None,
    edge_order: L[1, 2] = 1,
) -> _Mesh2[ScalarT, ScalarT]: ...
@overload  # 3d, known inexact scalar-type
def gradient[ScalarT: np.inexact | np.timedelta64](
    f: Array3D[ScalarT],
    *varargs: _ArrayLikeNumber_co,
    axis: None = None,
    edge_order: L[1, 2] = 1,
) -> _Mesh3[ScalarT, ScalarT, ScalarT]: ...
@overload  # Nd, known inexact scalar-type, scalar-like axis
def gradient[ShapeT: _Shape, ScalarT: np.inexact | np.timedelta64](
    f: _Array[ShapeT, ScalarT],
    *varargs: _ArrayLikeNumber_co,
    axis: SupportsIndex | tuple[SupportsIndex],
    edge_order: L[1, 2] = 1,
) -> _Array[ShapeT, ScalarT]: ...
@overload  # Nd, known inexact scalar-type, 2-tuple axis
def gradient[ShapeT: _Shape, ScalarT: np.inexact | np.timedelta64](
    f: _Array[ShapeT, ScalarT],
    *varargs: _ArrayLikeNumber_co,
    axis: _Tuple2[SupportsIndex],
    edge_order: L[1, 2] = 1,
) -> _Tuple2[_Array[ShapeT, ScalarT]]: ...
@overload  # Nd, known inexact scalar-type, 3-tuple axis
def gradient[ShapeT: _Shape, ScalarT: np.inexact | np.timedelta64](
    f: _Array[ShapeT, ScalarT],
    *varargs: _ArrayLikeNumber_co,
    axis: _Tuple3[SupportsIndex],
    edge_order: L[1, 2] = 1,
) -> _Tuple3[_Array[ShapeT, ScalarT]]: ...
@overload  # Nd, known inexact scalar-type, ? axis (fallback)
def gradient[ShapeT: _Shape, ScalarT: np.inexact | np.timedelta64](
    f: _Array[ShapeT, ScalarT],
    *varargs: _ArrayLikeNumber_co,
    axis: _ShapeLike | None,
    edge_order: L[1, 2] = 1,
) -> _Array[ShapeT, ScalarT] | Any: ...
@overload  # ?d, datetime64 scalar-type
def gradient(
    f: _ArrayNoD[np.datetime64],
    *varargs: _ArrayLikeNumber_co,
    axis: None = None,
    edge_order: L[1, 2] = 1,
) -> Array1D[np.timedelta64] | tuple[NDArray[np.timedelta64], ...]: ...
@overload  # 1d, datetime64 scalar-type
def gradient(
    f: Array1D[np.datetime64],
    *varargs: _ArrayLikeNumber_co,
    axis: None = None,
    edge_order: L[1, 2] = 1,
) -> Array1D[np.timedelta64]: ...
@overload  # 2d, datetime64 scalar-type
def gradient(
    f: Array2D[np.datetime64],
    *varargs: _ArrayLikeNumber_co,
    axis: None = None,
    edge_order: L[1, 2] = 1,
) -> _Mesh2[np.timedelta64, np.timedelta64]: ...
@overload  # 3d, datetime64 scalar-type
def gradient(
    f: Array3D[np.datetime64],
    *varargs: _ArrayLikeNumber_co,
    axis: None = None,
    edge_order: L[1, 2] = 1,
) -> _Mesh3[np.timedelta64, np.timedelta64, np.timedelta64]: ...
@overload  # Nd, datetime64 scalar-type, scalar-like axis
def gradient[ShapeT: _Shape](
    f: _Array[ShapeT, np.datetime64],
    *varargs: _ArrayLikeNumber_co,
    axis: SupportsIndex | tuple[SupportsIndex],
    edge_order: L[1, 2] = 1,
) -> _Array[ShapeT, np.timedelta64]: ...
@overload  # Nd, datetime64 scalar-type, 2-tuple axis
def gradient[ShapeT: _Shape](
    f: _Array[ShapeT, np.datetime64],
    *varargs: _ArrayLikeNumber_co,
    axis: _Tuple2[SupportsIndex],
    edge_order: L[1, 2] = 1,
) -> _Tuple2[_Array[ShapeT, np.timedelta64]]: ...
@overload  # Nd, datetime64 scalar-type, 3-tuple axis
def gradient[ShapeT: _Shape](
    f: _Array[ShapeT, np.datetime64],
    *varargs: _ArrayLikeNumber_co,
    axis: _Tuple3[SupportsIndex],
    edge_order: L[1, 2] = 1,
) -> _Tuple3[_Array[ShapeT, np.timedelta64]]: ...
@overload  # Nd, datetime64 scalar-type, ? axis (fallback)
def gradient[ShapeT: _Shape](
    f: _Array[ShapeT, np.datetime64],
    *varargs: _ArrayLikeNumber_co,
    axis: _ShapeLike | None,
    edge_order: L[1, 2] = 1,
) -> _Array[ShapeT, np.timedelta64] | Any: ...
@overload  # 1d float-like
def gradient(
    f: _Seq1D[float],
    *varargs: _ArrayLikeNumber_co,
    axis: _ShapeLike | None = None,
    edge_order: L[1, 2] = 1,
) -> Array1D[np.float64]: ...
@overload  # 2d float-like
def gradient(
    f: _Seq2D[float],
    *varargs: _ArrayLikeNumber_co,
    axis: _Tuple2[SupportsIndex] | None = None,
    edge_order: L[1, 2] = 1,
) -> _Mesh2[np.float64, np.float64]: ...
@overload  # 3d float-like
def gradient(
    f: _Seq3D[float],
    *varargs: _ArrayLikeNumber_co,
    axis: _Tuple3[SupportsIndex] | None = None,
    edge_order: L[1, 2] = 1,
) -> _Mesh3[np.float64, np.float64, np.float64]: ...
@overload  # 1d complex-like  (the `list` avoids overlap with the float-like overload)
def gradient(
    f: list[complex],
    *varargs: _ArrayLikeNumber_co,
    axis: _ShapeLike | None = None,
    edge_order: L[1, 2] = 1,
) -> Array1D[np.complex128]: ...
@overload  # 2d float-like
def gradient(
    f: _Seq1D[list[complex]],
    *varargs: _ArrayLikeNumber_co,
    axis: _Tuple2[SupportsIndex] | None = None,
    edge_order: L[1, 2] = 1,
) -> _Mesh2[np.complex128, np.complex128]: ...
@overload  # 3d float-like
def gradient(
    f: _Seq2D[list[complex]],
    *varargs: _ArrayLikeNumber_co,
    axis: _Tuple3[SupportsIndex] | None = None,
    edge_order: L[1, 2] = 1,
) -> _Mesh3[np.complex128, np.complex128, np.complex128]: ...
@overload  # fallback
def gradient(
    f: ArrayLike,
    *varargs: _ArrayLikeNumber_co,
    axis: _ShapeLike | None = None,
    edge_order: L[1, 2] = 1,
) -> Incomplete: ...

# keep in sync with `ma.core.diff`
@overload  # n == 0; return input unchanged
def diff[T](
    a: T,
    n: L[0],
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,  # = _NoValue
    append: ArrayLike | _NoValueType = ...,  # = _NoValue
) -> T: ...
@overload  # gradual rank, known scalar-type
def diff[ScalarT: _Numeric_co](
    a: _ArrayNoD[ScalarT],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> NDArray[ScalarT]: ...
@overload  # gradual rank, datetime64
def diff(
    a: _ArrayNoD[np.datetime64],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> NDArray[np.timedelta64]: ...
@overload  # known rank and scalar-type
def diff[ShapeT: (tuple[int], tuple[int, int], tuple[int, int, int], tuple[int, int, int, int]), ScalarT: _Numeric_co](
    a: _Array[ShapeT, ScalarT],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> _Array[ShapeT, ScalarT]: ...
@overload  # known rank, datetime64
def diff[ShapeT: (tuple[int], tuple[int, int], tuple[int, int, int], tuple[int, int, int, int])](
    a: _Array[ShapeT, np.datetime64],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> _Array[ShapeT, np.timedelta64]: ...
@overload  # unknown shape, known scalar-type
def diff[ScalarT: _Numeric_co](
    a: _ArrayLike[ScalarT],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> NDArray[ScalarT]: ...
@overload  # unknown shape, datetime64
def diff(
    a: _ArrayLike[np.datetime64],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> NDArray[np.timedelta64]: ...
@overload  # 1d int
def diff(
    a: _Seq1D[int],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> Array1D[np.int_]: ...
@overload  # 2d int
def diff(
    a: _Seq2D[int],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> Array2D[np.int_]: ...
@overload  # 1d float  (the `list` avoids overlap with the `int` overloads)
def diff(
    a: list[float],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> Array1D[np.float64]: ...
@overload  # 2d float
def diff(
    a: _Seq1D[list[float]],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> Array2D[np.float64]: ...
@overload  # 1d complex  (the `list` avoids overlap with the `int` overloads)
def diff(
    a: list[complex],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> Array1D[np.complex128]: ...
@overload  # 2d complex
def diff(
    a: _Seq1D[list[complex]],
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> Array2D[np.complex128]: ...
@overload  # unknown shape, unknown scalar-type
def diff(
    a: ArrayLike,
    n: int = 1,
    axis: SupportsIndex = -1,
    prepend: ArrayLike | _NoValueType = ...,
    append: ArrayLike | _NoValueType = ...,
) -> NDArray[Incomplete]: ...

#
@overload  # float scalar
def interp(
    x: _FloatLike_co,
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLikeFloat_co,
    left: _FloatLike_co | None = None,
    right: _FloatLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> np.float64: ...
@overload  # complex scalar
def interp(
    x: _FloatLike_co,
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLike1D[np.complexfloating] | list[complex],
    left: _NumberLike_co | None = None,
    right: _NumberLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> np.complex128: ...
@overload  # float array
def interp[ShapeT: _Shape](
    x: _Array[ShapeT, _floating_co],
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLikeFloat_co,
    left: _FloatLike_co | None = None,
    right: _FloatLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> _Array[ShapeT, np.float64]: ...
@overload  # complex array
def interp[ShapeT: _Shape](
    x: _Array[ShapeT, _floating_co],
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLike1D[np.complexfloating] | list[complex],
    left: _NumberLike_co | None = None,
    right: _NumberLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> _Array[ShapeT, np.complex128]: ...
@overload  # float sequence
def interp(
    x: _Seq1D[_FloatLike_co],
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLikeFloat_co,
    left: _FloatLike_co | None = None,
    right: _FloatLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> Array1D[np.float64]: ...
@overload  # complex sequence
def interp(
    x: _Seq1D[_FloatLike_co],
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLike1D[np.complexfloating] | list[complex],
    left: _NumberLike_co | None = None,
    right: _NumberLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> Array1D[np.complex128]: ...
@overload  # float array-like
def interp(
    x: _SeqND[_FloatLike_co],
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLikeFloat_co,
    left: _FloatLike_co | None = None,
    right: _FloatLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # complex array-like
def interp(
    x: _SeqND[_FloatLike_co],
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLike1D[np.complexfloating] | list[complex],
    left: _NumberLike_co | None = None,
    right: _NumberLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> NDArray[np.complex128]: ...
@overload  # float scalar/array-like
def interp(
    x: _ArrayLikeFloat_co,
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLikeFloat_co,
    left: _FloatLike_co | None = None,
    right: _FloatLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> NDArray[np.float64] | np.float64: ...
@overload  # complex scalar/array-like
def interp(
    x: _ArrayLikeFloat_co,
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLike1D[np.complexfloating],
    left: _NumberLike_co | None = None,
    right: _NumberLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> NDArray[np.complex128] | np.complex128: ...
@overload  # float/complex scalar/array-like
def interp(
    x: _ArrayLikeFloat_co,
    xp: _ArrayLikeFloat_co,
    fp: _ArrayLikeNumber_co,
    left: _NumberLike_co | None = None,
    right: _NumberLike_co | None = None,
    period: _FloatLike_co | None = None,
) -> NDArray[np.complex128 | np.float64] | np.complex128 | np.float64: ...

#
@overload  # 0d T: floating -> 0d T
def angle[FloatingT: np.floating](z: FloatingT, deg: bool = False) -> FloatingT: ...
@overload  # 0d complex | float | ~integer -> 0d float64
def angle(z: complex | _integer_co, deg: bool = False) -> np.float64: ...
@overload  # 0d complex64 -> 0d float32
def angle(z: np.complex64, deg: bool = False) -> np.float32: ...
@overload  # 0d clongdouble -> 0d longdouble
def angle(z: np.clongdouble, deg: bool = False) -> np.longdouble: ...
@overload  # T: nd floating -> T
def angle[ArrayFloatingT: NDArray[np.floating]](z: ArrayFloatingT, deg: bool = False) -> ArrayFloatingT: ...
@overload  # nd T: complex128 | ~integer -> nd float64
def angle[ShapeT: _Shape](z: _Array[ShapeT, np.complex128 | _integer_co], deg: bool = False) -> _Array[ShapeT, np.float64]: ...
@overload  # nd T: complex64 -> nd float32
def angle[ShapeT: _Shape](z: _Array[ShapeT, np.complex64], deg: bool = False) -> _Array[ShapeT, np.float32]: ...
@overload  # nd T: clongdouble -> nd longdouble
def angle[ShapeT: _Shape](z: _Array[ShapeT, np.clongdouble], deg: bool = False) -> _Array[ShapeT, np.longdouble]: ...
@overload  # 1d complex -> 1d float64
def angle(z: _Seq1D[complex], deg: bool = False) -> Array1D[np.float64]: ...
@overload  # 2d complex -> 2d float64
def angle(z: _Seq2D[complex], deg: bool = False) -> Array2D[np.float64]: ...
@overload  # 3d complex -> 3d float64
def angle(z: _Seq3D[complex], deg: bool = False) -> Array3D[np.float64]: ...
@overload  # fallback
def angle(z: _ArrayLikeComplex_co, deg: bool = False) -> NDArray[np.floating] | Any: ...

#
@overload  # known array-type
def unwrap[ArrayT: NDArray[np.floating | np.object_]](
    p: ArrayT,
    discont: float | None = None,
    axis: int = -1,
    *,
    period: float | int = ...,  # = τ
) -> ArrayT: ...
@overload  # integer array + integer period keeps the integer dtype
def unwrap[ArrayT: NDArray[np.integer]](
    p: ArrayT,
    discont: float | None = None,
    axis: int = -1,
    *,
    period: int,
) -> ArrayT: ...
@overload  # known shape, float64
def unwrap[ShapeT: _Shape](
    p: _Array[ShapeT, _float64_co],
    discont: float | None = None,
    axis: int = -1,
    *,
    period: float = ...,  # = τ
) -> _Array[ShapeT, np.float64]: ...
@overload  # 1d float64-like
def unwrap(
    p: _Seq1D[float | _float64_co],
    discont: float | None = None,
    axis: int = -1,
    *,
    period: float = ...,  # = τ
) -> Array1D[np.float64]: ...
@overload  # 2d float64-like
def unwrap(
    p: _Seq2D[float | _float64_co],
    discont: float | None = None,
    axis: int = -1,
    *,
    period: float = ...,  # = τ
) -> Array2D[np.float64]: ...
@overload  # 3d float64-like
def unwrap(
    p: _Seq3D[float | _float64_co],
    discont: float | None = None,
    axis: int = -1,
    *,
    period: float = ...,  # = τ
) -> Array3D[np.float64]: ...
@overload  # ?d, float64
def unwrap(
    p: _SeqND[float] | _ArrayLike[_float64_co],
    discont: float | None = None,
    axis: int = -1,
    *,
    period: float = ...,  # = τ
) -> NDArray[np.float64]: ...
@overload  # fallback
def unwrap(
    p: _ArrayLikeFloat_co | _ArrayLikeObject_co,
    discont: float | None = None,
    axis: int = -1,
    *,
    period: float = ...,  # = τ
) -> np.ndarray: ...

#
@overload  # Nd T
def sort_complex[ShapeT: _Shape, ScalarT: np.complexfloating](a: _Array[ShapeT, ScalarT]) -> _Array[ShapeT, ScalarT]: ...
@overload  # Nd +c64
def sort_complex[ShapeT: _Shape](a: _Array[ShapeT, _int16_co | _uint16_co]) -> _Array[ShapeT, np.complex64]: ...
@overload  # Nd +c128
def sort_complex[ShapeT: _Shape](a: _Array[ShapeT, _SortsToComplex128]) -> _Array[ShapeT, np.complex128]: ...
@overload  # Nd ~c160
def sort_complex[ShapeT: _Shape](a: _Array[ShapeT, np.longdouble]) -> _Array[ShapeT, np.clongdouble]: ...
@overload  # 1d T
def sort_complex[ScalarT: np.complexfloating](a: _Seq1D[ScalarT]) -> Array1D[ScalarT]: ...
@overload  # 1d +c64
def sort_complex(a: _Seq1D[_int16_co] | _Seq1D[_uint16_co]) -> Array1D[np.complex64]: ...
@overload  # 1d +c128
def sort_complex(a: _Seq1D[_SortsToComplex128 | complex]) -> Array1D[np.complex128]: ...
@overload  # 1d ~c160
def sort_complex(a: _Seq1D[np.longdouble]) -> Array1D[np.clongdouble]: ...
@overload  # 2d T
def sort_complex[ScalarT: np.complexfloating](a: _Seq2D[ScalarT]) -> Array2D[ScalarT]: ...
@overload  # 2d +c64
def sort_complex(a: _Seq2D[_int16_co] | _Seq2D[_uint16_co]) -> Array2D[np.complex64]: ...
@overload  # 2d +c128
def sort_complex(a: _Seq2D[_SortsToComplex128 | complex]) -> Array2D[np.complex128]: ...
@overload  # 2d ~c160
def sort_complex(a: _Seq2D[np.longdouble]) -> Array2D[np.clongdouble]: ...
@overload  # ?d T
def sort_complex[ScalarT: np.complexfloating](a: _ArrayLike[ScalarT]) -> NDArray[ScalarT]: ...
@overload  # ?d +c64
def sort_complex(a: _ArrayLike[_int16_co] | _ArrayLike[_uint16_co]) -> NDArray[np.complex64]: ...
@overload  # ?d +c128
def sort_complex(a: _ArrayLike[_SortsToComplex128] | _SeqND[complex]) -> NDArray[np.complex128]: ...
@overload  # ?d ~c160
def sort_complex(a: _ArrayLike[np.longdouble]) -> NDArray[np.clongdouble]: ...
@overload  # ?d  (fallback)
def sort_complex(a: _ToArrayND[np.number | np.bool | np.timedelta64 | np.object_, complex]) -> NDArray[Any]: ...

#
@overload  # Nd T
def trim_zeros[ArrayT: np.ndarray](
    filt: ArrayT,
    trim: L["f", "b", "fb", "bf"] = "fb",
    axis: _ShapeLike | None = None,
) -> ArrayT: ...
@overload  # 1d T
def trim_zeros[T](
    filt: _TrimZerosSequence[T],
    trim: L["f", "b", "fb", "bf"] = "fb",
    axis: _ShapeLike | None = None,
) -> T: ...

# NOTE: keep in sync with `corrcoef`
@overload  # ?d, known inexact scalar-type >=64 precision, y=<given>.
def cov[ScalarT: _InexactDouble](
    m: _ArrayLike[ScalarT],
    y: _ArrayLike[ScalarT],
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: None = None,
) -> Array2D[ScalarT]: ...
@overload  # ?d, known inexact scalar-type >=64 precision, y=None -> 0d or 2d
def cov[ScalarT: _InexactDouble](
    m: _ArrayNoD[ScalarT],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[ScalarT] | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 1d, known inexact scalar-type >=64 precision, y=None
def cov[ScalarT: _InexactDouble](
    m: Array1D[ScalarT],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[ScalarT] | None = None,
) -> Array0D[ScalarT]: ...
@overload  # nd, known inexact scalar-type >=64 precision, y=None -> 0d or 2d
def cov[ScalarT: _InexactDouble](
    m: _ArrayLike[ScalarT],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[ScalarT] | None = None,
) -> NDArray[ScalarT]: ...
@overload  # nd, casts to float64, y=<given>
def cov(
    m: NDArray[np.float32 | np.float16 | _integer_co] | _Seq1D[float] | _Seq2D[float],
    y: NDArray[np.float32 | np.float16 | _integer_co] | _Seq1D[float] | _Seq2D[float],
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[np.float64] | None = None,
) -> Array2D[np.float64]: ...
@overload  # ?d or 2d, casts to float64, y=None -> 0d or 2d
def cov(
    m: _ArrayNoD[np.float32 | np.float16 | _integer_co] | _Seq2D[float],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[np.float64] | None = None,
) -> NDArray[np.float64]: ...
@overload  # 1d, casts to float64, y=None
def cov(
    m:  Array1D[np.float32 | np.float16 | _integer_co] | _Seq1D[float],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[np.float64] | None = None,
) -> Array0D[np.float64]: ...
@overload  # nd, casts to float64, y=None -> 0d or 2d
def cov(
    m:  _ArrayLike[np.float32 | np.float16 | _integer_co],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[np.float64] | None = None,
) -> NDArray[np.float64]: ...
@overload  # 1d complex, y=<given>  (`list` avoids overlap with float overloads)
def cov(
    m: list[complex] | _Seq1D[list[complex]],
    y: list[complex] | _Seq1D[list[complex]],
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[np.complex128] | None = None,
) -> Array2D[np.complex128]: ...
@overload  # 1d complex, y=None
def cov(
    m: list[complex],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[np.complex128] | None = None,
) -> Array0D[np.complex128]: ...
@overload  # 2d complex, y=None -> 0d or 2d
def cov(
    m: _Seq1D[list[complex]],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[np.complex128] | None = None,
) -> NDArray[np.complex128]: ...
@overload  # 1d complex-like, y=None, dtype=<known>
def cov[ScalarT: np.generic](
    m: _Seq1D[_ComplexLike_co],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[ScalarT],
) -> Array0D[ScalarT]: ...
@overload  # nd complex-like, y=<given>, dtype=<known>
def cov[ScalarT: np.generic](
    m: _ArrayLikeComplex_co,
    y: _ArrayLikeComplex_co,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[ScalarT],
) -> Array2D[ScalarT]: ...
@overload  # nd complex-like, y=None, dtype=<known> -> 0d or 2d
def cov[ScalarT: np.generic](
    m: _ArrayLikeComplex_co,
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: _DTypeLike[ScalarT],
) -> NDArray[ScalarT]: ...
@overload  # nd complex-like, y=<given>, dtype=?
def cov(
    m: _ArrayLikeComplex_co,
    y: _ArrayLikeComplex_co,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: DTypeLike | None = None,
) -> Array2D[Incomplete]: ...
@overload  # 1d complex-like, y=None, dtype=?
def cov(
    m: _Seq1D[_ComplexLike_co],
    y: None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: DTypeLike | None = None,
) -> Array0D[Incomplete]: ...
@overload  # nd complex-like, dtype=?
def cov(
    m: _ArrayLikeComplex_co,
    y: _ArrayLikeComplex_co | None = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: SupportsIndex | SupportsInt | None = None,
    fweights: _ArrayLikeInt_co | None = None,
    aweights: _ArrayLikeFloat_co | None = None,
    *,
    dtype: DTypeLike | None = None,
) -> NDArray[Incomplete]: ...

# NOTE: If only `x` is given and the resulting array has shape (1,1), a bare scalar
# is returned instead of a 2D array. When y is given, a 2D array is always returned.
# This differs from `cov`, which returns 0-D arrays instead of scalars in such cases.
# NOTE: keep in sync with `cov`
@overload  # ?d, known inexact scalar-type >=64 precision, y=<given>.
def corrcoef[ScalarT: _InexactDouble](
    x: _ArrayLike[ScalarT],
    y: _ArrayLike[ScalarT],
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[ScalarT] | None = None,
) -> Array2D[ScalarT]: ...
@overload  # ?d, known inexact scalar-type >=64 precision, y=None
def corrcoef[ScalarT: _InexactDouble](
    x: _ArrayNoD[ScalarT],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[ScalarT] | None = None,
) -> Array2D[ScalarT] | ScalarT: ...
@overload  # 1d, known inexact scalar-type >=64 precision, y=None
def corrcoef[ScalarT: _InexactDouble](
    x: Array1D[ScalarT],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[ScalarT] | None = None,
) -> ScalarT: ...
@overload  # nd, known inexact scalar-type >=64 precision, y=None
def corrcoef[ScalarT: _InexactDouble](
    x: _ArrayLike[ScalarT],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[ScalarT] | None = None,
) -> Array2D[ScalarT] | ScalarT: ...
@overload  # nd, casts to float64, y=<given>
def corrcoef(
    x: NDArray[np.float32 | np.float16 | _integer_co] | _Seq1D[float] | _Seq2D[float],
    y: NDArray[np.float32 | np.float16 | _integer_co] | _Seq1D[float] | _Seq2D[float],
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[np.float64] | None = None,
) -> Array2D[np.float64]: ...
@overload  # ?d or 2d, casts to float64, y=None
def corrcoef(
    x: _ArrayNoD[np.float32 | np.float16 | _integer_co] | _Seq2D[float],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[np.float64] | None = None,
) -> Array2D[np.float64] | np.float64: ...
@overload  # 1d, casts to float64, y=None
def corrcoef(
    x: Array1D[np.float32 | np.float16 | _integer_co] | _Seq1D[float],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[np.float64] | None = None,
) -> np.float64: ...
@overload  # nd, casts to float64, y=None
def corrcoef(
    x: _ArrayLike[np.float32 | np.float16 | _integer_co],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[np.float64] | None = None,
) -> Array2D[np.float64] | np.float64: ...
@overload  # 1d complex, y=<given>  (`list` avoids overlap with float overloads)
def corrcoef(
    x: list[complex] | _Seq1D[list[complex]],
    y: list[complex] | _Seq1D[list[complex]],
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[np.complex128] | None = None,
) -> Array2D[np.complex128]: ...
@overload  # 1d complex, y=None
def corrcoef(
    x: list[complex],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[np.complex128] | None = None,
) -> np.complex128: ...
@overload  # 2d complex, y=None
def corrcoef(
    x: _Seq1D[list[complex]],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[np.complex128] | None = None,
) -> Array2D[np.complex128] | np.complex128: ...
@overload  # 1d complex-like, y=None, dtype=<known>
def corrcoef[ScalarT: np.generic](
    x: _Seq1D[_ComplexLike_co],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[ScalarT],
) -> ScalarT: ...
@overload  # nd complex-like, y=<given>, dtype=<known>
def corrcoef[ScalarT: np.generic](
    x: _ArrayLikeComplex_co,
    y: _ArrayLikeComplex_co,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[ScalarT],
) -> Array2D[ScalarT]: ...
@overload  # nd complex-like, y=None, dtype=<known>
def corrcoef[ScalarT: np.generic](
    x: _ArrayLikeComplex_co,
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: _DTypeLike[ScalarT],
) -> Array2D[ScalarT] | ScalarT: ...
@overload  # nd complex-like, y=<given>, dtype=?
def corrcoef(
    x: _ArrayLikeComplex_co,
    y: _ArrayLikeComplex_co,
    rowvar: bool = True,
    *,
    dtype: DTypeLike | None = None,
) -> Array2D[Incomplete]: ...
@overload  # 1d complex-like, y=None, dtype=?
def corrcoef(
    x: _Seq1D[_ComplexLike_co],
    y: None = None,
    rowvar: bool = True,
    *,
    dtype: DTypeLike | None = None,
) -> Incomplete: ...
@overload  # nd complex-like, dtype=?
def corrcoef(
    x: _ArrayLikeComplex_co,
    y: _ArrayLikeComplex_co | None = None,
    rowvar: bool = True,
    *,
    dtype: DTypeLike | None = None,
) -> Array2D[Incomplete] | Incomplete: ...

# note that floating `M` are accepted, but their fractional part is ignored
def blackman(M: _FloatLike_co) -> Array1D[np.float64]: ...
def bartlett(M: _FloatLike_co) -> Array1D[np.float64]: ...
def hanning(M: _FloatLike_co) -> Array1D[np.float64]: ...
def hamming(M: _FloatLike_co) -> Array1D[np.float64]: ...
def kaiser(M: _FloatLike_co, beta: _FloatLike_co) -> Array1D[np.float64]: ...

#
@overload
def i0[ShapeT: _Shape](x: _Array[ShapeT, np.floating | np.integer]) -> _Array[ShapeT, np.float64]: ...
@overload
def i0(x: _FloatLike_co) -> Array0D[np.float64]: ...
@overload
def i0(x: _Seq1D[_FloatLike_co]) -> Array1D[np.float64]: ...
@overload
def i0(x: _Seq2D[_FloatLike_co]) -> Array2D[np.float64]: ...
@overload
def i0(x: _Seq3D[_FloatLike_co]) -> Array3D[np.float64]: ...
@overload
def i0(x: _ArrayLikeFloat_co) -> NDArray[np.float64]: ...

#
@overload
def sinc[ScalarT: np.inexact](x: ScalarT) -> ScalarT: ...
@overload
def sinc(x: float | _float64_co) -> np.float64: ...
@overload
def sinc(x: complex) -> np.complex128 | Any: ...
@overload
def sinc[ArrayT: NDArray[np.inexact]](x: ArrayT) -> ArrayT: ...
@overload
def sinc[ShapeT: _Shape](x: _Array[ShapeT, _integer_co]) -> _Array[ShapeT, np.float64]: ...
@overload
def sinc(x: _Seq1D[float]) -> Array1D[np.float64]: ...
@overload
def sinc(x: _Seq2D[float]) -> Array2D[np.float64]: ...
@overload
def sinc(x: _Seq3D[float]) -> Array3D[np.float64]: ...
@overload
def sinc(x: _SeqND[float]) -> NDArray[np.float64]: ...
@overload
def sinc(x: list[complex]) -> Array1D[np.complex128]: ...
@overload
def sinc(x: _Seq1D[list[complex]]) -> Array2D[np.complex128]: ...
@overload
def sinc(x: _Seq2D[list[complex]]) -> Array3D[np.complex128]: ...
@overload
def sinc(x: _ArrayLikeComplex_co) -> np.ndarray | Any: ...

#
@overload  # Nd +f64, axis=None  (default)
def median(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # Nd ~object_, axis=None  (default)
def median(
    a: _ArrayLike[np.object_],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Any: ...
@overload  # Nd ~inexact | timedelta64, axis=None  (default)
def median[ScalarT: np.inexact | np.timedelta64](
    a: _ArrayLike[ScalarT],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> ScalarT: ...
@overload  # Nd ~complex, axis=None  (default)
def median(
    a: _ListSeqND[complex],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # 0d ~builtins.complex, axis=None  (default)
def median(
    a: complex,
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> np.complex128 | Any: ...
@overload  # ?d +integer, axis=<given>  (workaround)
def median(
    a: _ArrayNoD[_integer_co],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> NDArray[np.float64] | Any: ...
@overload  # ?d ~inexact | timedelta64 | object_, axis=<given>  (workaround)
def median[ScalarT: _ScalarNumeric](
    a: _ArrayNoD[ScalarT],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> NDArray[ScalarT] | Any: ...
@overload  # fallback, ?d, axis=<given>  (workaround)
def median(
    a: _ArrayNoD[np.number | np.bool | np.timedelta64 | np.object_],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> NDArray[Any] | Any: ...
@overload  # 1d +f64, axis=<given>
def median(
    a: Array1D[_integer_co] | _Seq1D[float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> np.float64: ...
@overload  # 1d ~object_, axis=<given>
def median(
    a: Array1D[np.object_],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Any: ...
@overload  # 1d ~inexact | timedelta64, axis=<given>
def median[ScalarT: np.inexact | np.timedelta64](
    a: Array1D[ScalarT] | _Seq1D[ScalarT],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> ScalarT: ...
@overload  # 1d ~complex, axis=<given>
def median(
    a: list[complex],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> np.complex128: ...
@overload  # fallback, 1d, axis=<given>
def median(
    a: Array1D[np.number | np.bool | np.timedelta64 | np.object_] | _Seq1D[complex],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Any: ...
@overload  # 2d +f64, axis=<given>
def median(
    a: Array2D[_integer_co] | _Seq2D[float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array1D[np.float64]: ...
@overload  # 2d ~inexact | timedelta64 | object_, axis=<given>
def median[ScalarT: _ScalarNumeric](
    a: Array2D[ScalarT] | _Seq2D[ScalarT],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array1D[ScalarT]: ...
@overload  # 2d ~complex, axis=<given>
def median(
    a: _Seq1D[list[complex]],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array1D[np.complex128]: ...
@overload  # fallback, 2d, axis=<given>
def median(
    a: Array2D[np.number | np.bool | np.timedelta64 | np.object_] | _Seq2D[complex],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array1D[Any]: ...
@overload  # 3d +f64, axis=<given>
def median(
    a: Array3D[_integer_co] | _Seq3D[float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array2D[np.float64]: ...
@overload  # 3d ~inexact | timedelta64 | object_, axis=<given>
def median[ScalarT: _ScalarNumeric](
    a: Array3D[ScalarT] | _Seq3D[ScalarT],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array2D[ScalarT]: ...
@overload  # 3d ~complex, axis=<given>
def median(
    a: _Seq2D[list[complex]],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array2D[np.complex128]: ...
@overload  # fallback, 3d, axis=<given>
def median(
    a: Array3D[np.number | np.bool | np.timedelta64 | np.object_] | _Seq3D[complex],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array2D[Any]: ...
@overload  # 4d +f64, axis=<given>
def median(
    a: Array4D[_integer_co] | _Seq4D[float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array3D[np.float64]: ...
@overload  # 4d ~inexact | timedelta64 | object_, axis=<given>
def median[ScalarT: _ScalarNumeric](
    a: Array4D[ScalarT] | _Seq4D[ScalarT],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array3D[ScalarT]: ...
@overload  # 4d ~complex, axis=<given>
def median(
    a: _Seq3D[list[complex]],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array3D[np.complex128]: ...
@overload  # fallback, 4d, axis=<given>
def median(
    a: Array4D[np.number | np.bool | np.timedelta64 | np.object_] | _Seq4D[complex],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    keepdims: L[False] = False,
) -> Array3D[Any]: ...
@overload  # Nd +integer, keepdims=True
def median[ShapeT: _Shape](
    a: _Array[ShapeT, _integer_co],
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    *,
    keepdims: L[True],
) -> _Array[ShapeT, np.float64]: ...
@overload  # Nd ~inexact | timedelta64 | object_, keepdims=True
def median[ArrayT: NDArray[_ScalarNumeric]](
    a: ArrayT,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    *,
    keepdims: L[True],
) -> ArrayT: ...
@overload  # Nd +f64, keepdims=True  (fallback)
def median(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    *,
    keepdims: L[True],
) -> NDArray[np.float64]: ...
@overload  # Nd ~inexact | timedelta64 | object_, keepdims=True  (fallback)
def median[ScalarT: _ScalarNumeric](
    a: _ArrayLike[ScalarT],
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    *,
    keepdims: L[True],
) -> NDArray[ScalarT]: ...
@overload  # Nd ~complex, keepdims=True  (fallback)
def median(
    a: _ListSeqND[complex],
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    *,
    keepdims: L[True],
) -> NDArray[np.complex128]: ...
@overload  # fallback, keepdims=True
def median(
    a: _ArrayLikeNumeric_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    *,
    keepdims: L[True],
) -> NDArray[Any]: ...
@overload  # Nd +f64, axis=<given>  (fallback)
def median(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: bool = False,
) -> NDArray[np.float64] | Any: ...
@overload  # Nd ~inexact | timedelta64 | object_, axis=<given>  (fallback)
def median[ScalarT: _ScalarNumeric](
    a: _ArrayLike[ScalarT],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: bool = False,
) -> NDArray[ScalarT] | Any: ...
@overload  # Nd ~complex, axis=<given>  (fallback)
def median(
    a: _ListSeqND[complex],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: bool = False,
) -> NDArray[np.complex128] | Any: ...
@overload  # fallback, axis=<given>
def median(
    a: _ArrayLikeNumeric_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: bool = False,
) -> NDArray[Any] | Any: ...
@overload  # fallback
def median(
    a: _ArrayLikeNumeric_co,
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    keepdims: bool = False,
) -> Any: ...
@overload  # out=<given>  (keyword)
def median[ArrayT: np.ndarray](
    a: _ArrayLikeNumeric_co,
    axis: _ShapeLike | None = None,
    *,
    out: ArrayT,
    overwrite_input: bool = False,
    keepdims: bool = False,
) -> ArrayT: ...
@overload  # out=<given>  (positional)
def median[ArrayT: np.ndarray](
    a: _ArrayLikeNumeric_co,
    axis: _ShapeLike | None,
    out: ArrayT,
    overwrite_input: bool = False,
    keepdims: bool = False,
) -> ArrayT: ...

# NOTE: keep in sync with `quantile`
@overload  # Nd +f64, 0d, axis=None  (default)
def percentile(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    q: _FloatLike_co,
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> np.float64: ...
@overload  # Nd +f64, ?d  (workaround)
def percentile(
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _ArrayNoD[_float64_co],
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # Nd +f64, 1d, axis=None  (default)
def percentile(
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _ToArray1D[_float64_co, float],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[np.float64]: ...
@overload  # Nd +f64, Nd, axis=None  (default)
def percentile[ShapeT: _Shape](
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _Array[ShapeT, _float64_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> _Array[ShapeT, np.float64]: ...
@overload  # Nd T, 0d, axis=None  (default)
def percentile[ScalarT: np.floating | _Time](
    a: _ArrayLike[ScalarT],
    q: _FloatLike_co,
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> ScalarT: ...
@overload  # Nd T, ?d  (workaround)
def percentile[ScalarT: _RealDouble | _Time](
    a: _ArrayLike[ScalarT],
    q: _ArrayNoD[_floating_co],
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # Nd T, 1d, axis=None  (default)
def percentile[ScalarT: _RealDouble | _Time](
    a: _ArrayLike[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[ScalarT]: ...
@overload  # Nd T, Nd, axis=None  (default)
def percentile[ScalarT: _RealDouble | _Time, ShapeT: _Shape](
    a: _ArrayLike[ScalarT],
    q: _Array[ShapeT, _floating_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> _Array[ShapeT, ScalarT]: ...
@overload  # Nd ~object_, Nd, axis=None  (default)
def percentile[ShapeT: _Shape](
    a: _ArrayLike[np.object_],
    q: _Array[ShapeT, _floating_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> _Array[ShapeT, np.object_]: ...
@overload  # ?d +integer, 0d, axis=<given>  (workaround)
def percentile(
    a: _ArrayNoD[_integer_co],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64] | Any: ...
@overload  # ?d +f32, 1d, axis=<given>  (workaround)
def percentile(
    a: _ArrayNoD[_float32_co],
    q: _ToArray1D[_float64_co, float],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # ?d T, 0d, axis=<given>  (workaround)
def percentile[ScalarT: np.floating | _Time](
    a: _ArrayNoD[ScalarT],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT] | Any: ...
@overload  # ?d T, 1d, axis=<given>  (workaround)
def percentile[ScalarT: _RealDouble | _Time](
    a: _ArrayNoD[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 1d +f64, 0d, axis=<given>
def percentile(
    a: Array1D[_integer_co] | _Seq1D[float],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> np.float64: ...
@overload  # 1d +f64, 1d, axis=<given>
def percentile(
    a: Array1D[_float32_co] | _Seq1D[float],
    q: _ToArray1D[_float64_co, float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[np.float64]: ...
@overload  # 1d T, 0d, axis=<given>
def percentile[ScalarT: np.floating | _Time](
    a: Array1D[ScalarT] | _Seq1D[ScalarT],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> ScalarT: ...
@overload  # 1d T, 1d, axis=<given>
def percentile[ScalarT: _RealDouble | _Time](
    a: Array1D[ScalarT] | _Seq1D[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 2d +f64, 0d, axis=<given>
def percentile(
    a: Array2D[_integer_co] | _Seq2D[float],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[np.float64]: ...
@overload  # 2d +f64, 1d, axis=<given>
def percentile(
    a: Array2D[_float32_co] | _Seq2D[float],
    q: _ToArray1D[_float64_co, float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array2D[np.float64]: ...
@overload  # 2d T, 0d, axis=<given>
def percentile[ScalarT: np.floating | _Time](
    a: Array2D[ScalarT] | _Seq2D[ScalarT],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 2d T, 1d, axis=<given>
def percentile[ScalarT: _RealDouble | _Time](
    a: Array2D[ScalarT] | _Seq2D[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array2D[ScalarT]: ...
@overload  # 3d +f64, 0d, axis=<given>
def percentile(
    a: Array3D[_integer_co] | _Seq3D[float],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array2D[np.float64]: ...
@overload  # 3d +f64, 1d, axis=<given>
def percentile(
    a: Array3D[_float32_co] | _Seq3D[float],
    q: _ToArray1D[_float64_co, float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array3D[np.float64]: ...
@overload  # 3d T, 0d, axis=<given>
def percentile[ScalarT: np.floating | _Time](
    a: Array3D[ScalarT] | _Seq3D[ScalarT],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array2D[ScalarT]: ...
@overload  # 3d T, 1d, axis=<given>
def percentile[ScalarT: _RealDouble | _Time](
    a: Array3D[ScalarT] | _Seq3D[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array3D[ScalarT]: ...
@overload  # 4d +f64, 0d, axis=<given>
def percentile(
    a: Array4D[_integer_co] | _Seq4D[float],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array3D[np.float64]: ...
@overload  # 4d +f64, 1d, axis=<given>
def percentile(
    a: Array4D[_float32_co] | _Seq4D[float],
    q: _ToArray1D[_float64_co, float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array4D[np.float64]: ...
@overload  # 4d T, 0d, axis=<given>
def percentile[ScalarT: np.floating | _Time](
    a: Array4D[ScalarT] | _Seq4D[ScalarT],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array3D[ScalarT]: ...
@overload  # 4d T, 1d, axis=<given>
def percentile[ScalarT: _RealDouble | _Time](
    a: Array4D[ScalarT] | _Seq4D[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array4D[ScalarT]: ...
@overload  # Nd +integer, 0d, keepdims=True
def percentile[ShapeT: _Shape](
    a: _Array[ShapeT, _integer_co],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> _Array[ShapeT, np.float64]: ...
@overload  # Nd +f64, 0d, keepdims=True  (fallback)
def percentile(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # Nd +f64, 0d, axis=<given>  (fallback)
def percentile(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64] | Any: ...
@overload  # Nd +f64, Nd, axis=None  (fallback)
def percentile(
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _ToArrayND[_float64_co, float],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # Nd +f64, Nd, axis=<given>  (fallback)
def percentile(
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _ToArrayND[_float64_co, float],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # Nd T, 0d, keepdims=True
def percentile[ArrayT: NDArray[np.floating | _Time]](
    a: ArrayT,
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> ArrayT: ...
@overload  # Nd T, 0d, keepdims=True  (fallback)
def percentile[ScalarT: np.floating | _Time](
    a: _ArrayLike[ScalarT],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # Nd T, 0d, axis=<given>  (fallback)
def percentile[ScalarT: np.floating | _Time](
    a: _ArrayLike[ScalarT],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT] | Any: ...
@overload  # Nd T, Nd, axis=None  (fallback)
def percentile[ScalarT: _RealDouble | _Time](
    a: _ArrayLike[ScalarT],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # Nd T, Nd, axis=<given>  (fallback)
def percentile[ScalarT: _RealDouble | _Time](
    a: _ArrayLike[ScalarT],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # Nd ~object_, 0d, keepdims=True
def percentile(
    a: _ArrayLike[np.object_],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.object_]: ...
@overload  # Nd ~object_, 0d, axis=<given>  (fallback)
def percentile(
    a: _ArrayLike[np.object_],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.object_] | Any: ...
@overload  # Nd ~object_, Nd, axis=None  (fallback)
def percentile(
    a: _ArrayLike[np.object_],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.object_]: ...
@overload  # Nd ~object_, Nd, axis=<given>  (fallback)
def percentile(
    a: _ArrayLike[np.object_],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.object_]: ...
@overload  # fallback, 0d, keepdims=True
def percentile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[Any]: ...
@overload  # fallback, 0d, axis=None  (default)
def percentile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _FloatLike_co,
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Any: ...
@overload  # fallback, 0d, axis=<given>
def percentile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[Any] | Any: ...
@overload  # fallback, Nd, axis=None
def percentile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[Any]: ...
@overload  # fallback, Nd, axis=<given>
def percentile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[Any]: ...
@overload  # out=<given>  (keyword)
def percentile[ArrayT: np.ndarray](
    a: ArrayLike,
    q: _ArrayLikeFloat_co,
    axis: _ShapeLike | None = None,
    *,
    out: ArrayT,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    weights: _ArrayLikeFloat_co | None = None,
) -> ArrayT: ...
@overload  # out=<given>  (positional)
def percentile[ArrayT: np.ndarray](
    a: ArrayLike,
    q: _ArrayLikeFloat_co,
    axis: _ShapeLike | None,
    out: ArrayT,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> ArrayT: ...

# NOTE: keep in sync with `percentile`
@overload  # Nd +f64, 0d, axis=None  (default)
def quantile(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    q: _FloatLike_co,
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> np.float64: ...
@overload  # Nd +f64, ?d  (workaround)
def quantile(
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _ArrayNoD[_float64_co],
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # Nd +f64, 1d, axis=None  (default)
def quantile(
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _ToArray1D[_float64_co, float],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[np.float64]: ...
@overload  # Nd +f64, Nd, axis=None  (default)
def quantile[ShapeT: _Shape](
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _Array[ShapeT, _float64_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> _Array[ShapeT, np.float64]: ...
@overload  # Nd T, 0d, axis=None  (default)
def quantile[ScalarT: np.floating | _Time](
    a: _ArrayLike[ScalarT],
    q: _FloatLike_co,
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> ScalarT: ...
@overload  # Nd T, ?d  (workaround)
def quantile[ScalarT: _RealDouble | _Time](
    a: _ArrayLike[ScalarT],
    q: _ArrayNoD[_floating_co],
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # Nd T, 1d, axis=None  (default)
def quantile[ScalarT: _RealDouble | _Time](
    a: _ArrayLike[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[ScalarT]: ...
@overload  # Nd T, Nd, axis=None  (default)
def quantile[ScalarT: _RealDouble | _Time, ShapeT: _Shape](
    a: _ArrayLike[ScalarT],
    q: _Array[ShapeT, _floating_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> _Array[ShapeT, ScalarT]: ...
@overload  # Nd ~object_, Nd, axis=None  (default)
def quantile[ShapeT: _Shape](
    a: _ArrayLike[np.object_],
    q: _Array[ShapeT, _floating_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> _Array[ShapeT, np.object_]: ...
@overload  # ?d +integer, 0d, axis=<given>  (workaround)
def quantile(
    a: _ArrayNoD[_integer_co],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64] | Any: ...
@overload  # ?d +f32, 1d, axis=<given>  (workaround)
def quantile(
    a: _ArrayNoD[_float32_co],
    q: _ToArray1D[_float64_co, float],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # ?d T, 0d, axis=<given>  (workaround)
def quantile[ScalarT: np.floating | _Time](
    a: _ArrayNoD[ScalarT],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT] | Any: ...
@overload  # ?d T, 1d, axis=<given>  (workaround)
def quantile[ScalarT: _RealDouble | _Time](
    a: _ArrayNoD[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 1d +f64, 0d, axis=<given>
def quantile(
    a: Array1D[_integer_co] | _Seq1D[float],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> np.float64: ...
@overload  # 1d +f64, 1d, axis=<given>
def quantile(
    a: Array1D[_float32_co] | _Seq1D[float],
    q: _ToArray1D[_float64_co, float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[np.float64]: ...
@overload  # 1d T, 0d, axis=<given>
def quantile[ScalarT: np.floating | _Time](
    a: Array1D[ScalarT] | _Seq1D[ScalarT],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> ScalarT: ...
@overload  # 1d T, 1d, axis=<given>
def quantile[ScalarT: _RealDouble | _Time](
    a: Array1D[ScalarT] | _Seq1D[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 2d +f64, 0d, axis=<given>
def quantile(
    a: Array2D[_integer_co] | _Seq2D[float],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[np.float64]: ...
@overload  # 2d +f64, 1d, axis=<given>
def quantile(
    a: Array2D[_float32_co] | _Seq2D[float],
    q: _ToArray1D[_float64_co, float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array2D[np.float64]: ...
@overload  # 2d T, 0d, axis=<given>
def quantile[ScalarT: np.floating | _Time](
    a: Array2D[ScalarT] | _Seq2D[ScalarT],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 2d T, 1d, axis=<given>
def quantile[ScalarT: _RealDouble | _Time](
    a: Array2D[ScalarT] | _Seq2D[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array2D[ScalarT]: ...
@overload  # 3d +f64, 0d, axis=<given>
def quantile(
    a: Array3D[_integer_co] | _Seq3D[float],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array2D[np.float64]: ...
@overload  # 3d +f64, 1d, axis=<given>
def quantile(
    a: Array3D[_float32_co] | _Seq3D[float],
    q: _ToArray1D[_float64_co, float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array3D[np.float64]: ...
@overload  # 3d T, 0d, axis=<given>
def quantile[ScalarT: np.floating | _Time](
    a: Array3D[ScalarT] | _Seq3D[ScalarT],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array2D[ScalarT]: ...
@overload  # 3d T, 1d, axis=<given>
def quantile[ScalarT: _RealDouble | _Time](
    a: Array3D[ScalarT] | _Seq3D[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array3D[ScalarT]: ...
@overload  # 4d +f64, 0d, axis=<given>
def quantile(
    a: Array4D[_integer_co] | _Seq4D[float],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array3D[np.float64]: ...
@overload  # 4d +f64, 1d, axis=<given>
def quantile(
    a: Array4D[_float32_co] | _Seq4D[float],
    q: _ToArray1D[_float64_co, float],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array4D[np.float64]: ...
@overload  # 4d T, 0d, axis=<given>
def quantile[ScalarT: np.floating | _Time](
    a: Array4D[ScalarT] | _Seq4D[ScalarT],
    q: _FloatLike_co,
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array3D[ScalarT]: ...
@overload  # 4d T, 1d, axis=<given>
def quantile[ScalarT: _RealDouble | _Time](
    a: Array4D[ScalarT] | _Seq4D[ScalarT],
    q: _ToArray1D[_floating_co, _FloatLike_co],
    axis: int | tuple[int],
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: L[False] = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Array4D[ScalarT]: ...
@overload  # Nd +integer, 0d, keepdims=True
def quantile[ShapeT: _Shape](
    a: _Array[ShapeT, _integer_co],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> _Array[ShapeT, np.float64]: ...
@overload  # Nd +f64, 0d, keepdims=True  (fallback)
def quantile(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # Nd +f64, 0d, axis=<given>  (fallback)
def quantile(
    a: _DualArrayLike[np.dtype[_integer_co], float],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64] | Any: ...
@overload  # Nd +f64, Nd, axis=None  (fallback)
def quantile(
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _ToArrayND[_float64_co, float],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # Nd +f64, Nd, axis=<given>  (fallback)
def quantile(
    a: _DualArrayLike[np.dtype[_float32_co], float],
    q: _ToArrayND[_float64_co, float],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.float64]: ...
@overload  # Nd T, 0d, keepdims=True
def quantile[ArrayT: NDArray[np.floating | _Time]](
    a: ArrayT,
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> ArrayT: ...
@overload  # Nd T, 0d, keepdims=True  (fallback)
def quantile[ScalarT: np.floating | _Time](
    a: _ArrayLike[ScalarT],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # Nd T, 0d, axis=<given>  (fallback)
def quantile[ScalarT: np.floating | _Time](
    a: _ArrayLike[ScalarT],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT] | Any: ...
@overload  # Nd T, Nd, axis=None  (fallback)
def quantile[ScalarT: _RealDouble | _Time](
    a: _ArrayLike[ScalarT],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # Nd T, Nd, axis=<given>  (fallback)
def quantile[ScalarT: _RealDouble | _Time](
    a: _ArrayLike[ScalarT],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[ScalarT]: ...
@overload  # Nd ~object_, 0d, keepdims=True
def quantile(
    a: _ArrayLike[np.object_],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.object_]: ...
@overload  # Nd ~object_, 0d, axis=<given>  (fallback)
def quantile(
    a: _ArrayLike[np.object_],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.object_] | Any: ...
@overload  # Nd ~object_, Nd, axis=None  (fallback)
def quantile(
    a: _ArrayLike[np.object_],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.object_]: ...
@overload  # Nd ~object_, Nd, axis=<given>  (fallback)
def quantile(
    a: _ArrayLike[np.object_],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[np.object_]: ...
@overload  # fallback, 0d, keepdims=True
def quantile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _FloatLike_co,
    axis: _ShapeLike | None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    *,
    keepdims: L[True],
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[Any]: ...
@overload  # fallback, 0d, axis=None  (default)
def quantile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _FloatLike_co,
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> Any: ...
@overload  # fallback, 0d, axis=<given>
def quantile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _FloatLike_co,
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[Any] | Any: ...
@overload  # fallback, Nd, axis=None
def quantile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: None = None,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[Any]: ...
@overload  # fallback, Nd, axis=<given>
def quantile(
    a: _DualArrayLike[np.dtype[_floating_co | _Time | np.object_], float],
    q: _ToArrayND[_floating_co, _FloatLike_co],
    axis: _ShapeLike,
    out: None = None,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> NDArray[Any]: ...
@overload  # out=<given>  (keyword)
def quantile[ArrayT: np.ndarray](
    a: ArrayLike,
    q: _ArrayLikeFloat_co,
    axis: _ShapeLike | None = None,
    *,
    out: ArrayT,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    weights: _ArrayLikeFloat_co | None = None,
) -> ArrayT: ...
@overload  # out=<given>  (positional)
def quantile[ArrayT: np.ndarray](
    a: ArrayLike,
    q: _ArrayLikeFloat_co,
    axis: _ShapeLike | None,
    out: ArrayT,
    overwrite_input: bool = False,
    method: _InterpolationMethod = "linear",
    keepdims: bool = False,
    *,
    weights: _ArrayLikeFloat_co | None = None,
) -> ArrayT: ...

#
@overload  # ?d +f64  (workaround)
def trapezoid(
    y: _ArrayNoD[_float64_co],
    x: _ArrayLikeFloat_co | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64] | np.float64: ...
@overload  # ?d ~complex  (workaround)
def trapezoid(
    y: _ArrayNoD[np.complex128],
    x: _ArrayLikeComplex128_co | None = None,
    dx: complex = 1.0,
    axis: SupportsIndex = -1,
) -> NDArray[np.complex128] | np.complex128: ...
@overload  # ?d T  (workaround)
def trapezoid[ScalarT: np.inexact | np.timedelta64](
    y: _ArrayNoD[ScalarT],
    x: _ArrayLike[ScalarT] | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> NDArray[ScalarT] | ScalarT: ...
@overload  # 1d +f64
def trapezoid(
    y: Array1D[_float64_co] | _Seq1D[float],
    x: _ArrayLikeFloat_co | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> np.float64: ...
@overload  # 1d ~complex
def trapezoid(
    y: Array1D[np.complex128] | list[complex],
    x: _ArrayLikeComplex128_co | None = None,
    dx: complex = 1.0,
    axis: SupportsIndex = -1,
) -> np.complex128: ...
@overload  # 1d T
def trapezoid[ScalarT: np.inexact | np.timedelta64](
    y: Array1D[ScalarT] | _Seq1D[ScalarT],
    x: _ArrayLike[ScalarT] | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> ScalarT: ...
@overload  # 2d +f64
def trapezoid(
    y: Array2D[_float64_co] | _Seq2D[float],
    x: _ArrayLikeFloat_co | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> Array1D[np.float64]: ...
@overload  # 2d ~complex
def trapezoid(
    y: Array2D[np.complex128] | _Seq1D[list[complex]],
    x: _ArrayLikeComplex128_co | None = None,
    dx: complex = 1.0,
    axis: SupportsIndex = -1,
) -> Array1D[np.complex128]: ...
@overload  # 2d T
def trapezoid[ScalarT: np.inexact | np.timedelta64](
    y: Array2D[ScalarT] | _Seq2D[ScalarT],
    x: _ArrayLike[ScalarT] | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> Array1D[ScalarT]: ...
@overload  # 3d +f64
def trapezoid(
    y: Array3D[_float64_co] | _Seq3D[float],
    x: _ArrayLikeFloat_co | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> Array2D[np.float64]: ...
@overload  # 3d ~complex
def trapezoid(
    y: Array3D[np.complex128] | _Seq2D[list[complex]],
    x: _ArrayLikeComplex128_co | None = None,
    dx: complex = 1.0,
    axis: SupportsIndex = -1,
) -> Array2D[np.complex128]: ...
@overload  # 3d T
def trapezoid[ScalarT: np.inexact | np.timedelta64](
    y: Array3D[ScalarT] | _Seq3D[ScalarT],
    x: _ArrayLike[ScalarT] | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> Array2D[ScalarT]: ...
@overload  # Nd +f64  (fallback)
def trapezoid(
    y: _DualArrayLike[np.dtype[_float64_co], float],
    x: _ArrayLikeFloat_co | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64] | np.float64: ...
@overload  # Nd ~complex  (fallback)
def trapezoid(
    y: _ArrayLike[np.complex128] | _ListSeqND[complex],
    x: _ArrayLikeComplex128_co | None = None,
    dx: complex = 1.0,
    axis: SupportsIndex = -1,
) -> NDArray[np.complex128] | np.complex128: ...
@overload  # Nd T  (fallback)
def trapezoid[ScalarT: np.inexact | np.timedelta64](
    y: _ArrayLike[ScalarT],
    x: _ArrayLike[ScalarT] | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> NDArray[ScalarT] | ScalarT: ...
@overload  # Nd ~object_
def trapezoid(
    y: _ArrayLikeObject_co,
    x: _ArrayLikeObject_co | _ArrayLikeFloat_co | None = None,
    dx: float = 1.0,
    axis: SupportsIndex = -1,
) -> NDArray[np.object_] | Any: ...
@overload  # 1d ~object_
def trapezoid[T](
    y: _Seq1D[_SupportsRMulFloat[T]],
    x: _Seq1D[_SupportsRMulFloat[T] | T] | None = None,
    dx: complex = 1.0,
    axis: SupportsIndex = -1,
) -> T: ...
@overload  # fallback
def trapezoid(
    y: _ArrayLikeComplex_co | _ArrayLike[np.timedelta64 | np.object_],
    x: _ArrayLikeComplex_co | _ArrayLike[np.timedelta64 | np.object_] | None = None,
    dx: complex = 1.0,
    axis: SupportsIndex = -1,
) -> NDArray[Any] | Any: ...

#
@overload  # 0d
def meshgrid(*, copy: bool = True, sparse: bool = False, indexing: _Indexing = "xy") -> tuple[()]: ...
@overload  # 1d, known scalar-type
def meshgrid[ScalarT: np.generic](
    x1: _ArrayLike[ScalarT],
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh1[ScalarT]: ...
@overload  # 1d, unknown scalar-type
def meshgrid(
    x1: ArrayLike,
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh1[Any]: ...
@overload  # 2d, known scalar-types
def meshgrid[ScalarT1: np.generic, ScalarT2: np.generic](
    x1: _ArrayLike[ScalarT1],
    x2: _ArrayLike[ScalarT2],
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh2[ScalarT1, ScalarT2]: ...
@overload  # 2d, known/unknown scalar-types
def meshgrid[ScalarT: np.generic](
    x1: _ArrayLike[ScalarT],
    x2: ArrayLike,
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh2[ScalarT, Any]: ...
@overload  # 2d, unknown/known scalar-types
def meshgrid[ScalarT: np.generic](
    x1: ArrayLike,
    x2: _ArrayLike[ScalarT],
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh2[Any, ScalarT]: ...
@overload  # 2d, unknown scalar-types
def meshgrid(
    x1: ArrayLike,
    x2: ArrayLike,
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh2[Any, Any]: ...
@overload  # 3d, known scalar-types
def meshgrid[ScalarT1: np.generic, ScalarT2: np.generic, ScalarT3: np.generic](
    x1: _ArrayLike[ScalarT1],
    x2: _ArrayLike[ScalarT2],
    x3: _ArrayLike[ScalarT3],
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh3[ScalarT1, ScalarT2, ScalarT3]: ...
@overload  # 3d, unknown scalar-types
def meshgrid(
    x1: ArrayLike,
    x2: ArrayLike,
    x3: ArrayLike,
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh3[Any, Any, Any]: ...
@overload  # 4d, known scalar-types
def meshgrid[ScalarT1: np.generic, ScalarT2: np.generic, ScalarT3: np.generic, ScalarT4: np.generic](
    x1: _ArrayLike[ScalarT1],
    x2: _ArrayLike[ScalarT2],
    x3: _ArrayLike[ScalarT3],
    x4: _ArrayLike[ScalarT4],
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh4[ScalarT1, ScalarT2, ScalarT3, ScalarT4]: ...
@overload  # 4d, unknown scalar-types
def meshgrid(
    x1: ArrayLike,
    x2: ArrayLike,
    x3: ArrayLike,
    x4: ArrayLike,
    /,
    *,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> _Mesh4[Any, Any, Any, Any]: ...
@overload  # ?d, known scalar-types
def meshgrid[ScalarT: np.generic](
    *xi: _ArrayLike[ScalarT],
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> tuple[NDArray[ScalarT], ...]: ...
@overload  # ?d, unknown scalar-types
def meshgrid(
    *xi: ArrayLike,
    copy: bool = True,
    sparse: bool = False,
    indexing: _Indexing = "xy",
) -> tuple[NDArray[Any], ...]: ...

#
def place(arr: np.ndarray, mask: _ArrayLikeInt_co, vals: ArrayLike) -> None: ...

# keep in sync with `insert`
@overload  # known scalar-type, axis=None (default)
def delete[ScalarT: np.generic](arr: _ArrayLike[ScalarT], obj: _IndexLike, axis: None = None) -> Array1D[ScalarT]: ...
@overload  # known array-type, axis specified
def delete[ArrayT: np.ndarray](arr: ArrayT, obj: _IndexLike, axis: SupportsIndex) -> ArrayT: ...
@overload  # known scalar-type, axis specified
def delete[ScalarT: np.generic](arr: _ArrayLike[ScalarT], obj: _IndexLike, axis: SupportsIndex) -> NDArray[ScalarT]: ...
@overload  # known scalar-type, axis=None (default)
def delete(arr: ArrayLike, obj: _IndexLike, axis: None = None) -> Array1D[Any]: ...
@overload  # unknown scalar-type, axis specified
def delete(arr: ArrayLike, obj: _IndexLike, axis: SupportsIndex) -> NDArray[Any]: ...

# keep in sync with `delete`
@overload  # known scalar-type, axis=None (default)
def insert[ScalarT: np.generic](arr: _ArrayLike[ScalarT], obj: _IndexLike, values: ArrayLike, axis: None = None) -> Array1D[ScalarT]: ...
@overload  # known array-type, axis specified
def insert[ArrayT: np.ndarray](arr: ArrayT, obj: _IndexLike, values: ArrayLike, axis: SupportsIndex) -> ArrayT: ...
@overload  # known scalar-type, axis specified
def insert[ScalarT: np.generic](arr: _ArrayLike[ScalarT], obj: _IndexLike, values: ArrayLike, axis: SupportsIndex) -> NDArray[ScalarT]: ...
@overload  # known scalar-type, axis=None (default)
def insert(arr: ArrayLike, obj: _IndexLike, values: ArrayLike, axis: None = None) -> Array1D[Any]: ...
@overload  # unknown scalar-type, axis specified
def insert(arr: ArrayLike, obj: _IndexLike, values: ArrayLike, axis: SupportsIndex) -> NDArray[Any]: ...

# keep in sync with `ma.core.append`
@overload  # ?d T, axis=None (default)
def append(  # noqa: UP047
    arr: _ArrayLike[_AnyScalarT],
    values: _ArrayLike[_AnyScalarT],
    axis: None = None,
) -> Array1D[_AnyScalarT]: ...
@overload  # ?d <i64|char, 0d bool
def append(
    arr: _ToIntAppendChanges,
    values: bool,
    axis: None = None,
) -> Array1D[Any]: ...
@overload  # 0d bool, ?d <i64|char
def append(
    arr: bool,
    values: _ToIntAppendChanges,
    axis: None = None,
) -> Array1D[Any]: ...
@overload  # ?d <i64|char, 0d +int
@deprecated("np.append will stop converting Python scalars to arrays before promoting, which can change the result dtype or raise")
def append(
    arr: _ToIntAppendChanges,
    values: int,
    axis: None = None,
) -> Array1D[Any]: ...
@overload  # 0d +int, ?d <i64|char
@deprecated("np.append will stop converting Python scalars to arrays before promoting, which can change the result dtype or raise")
def append(
    arr: int,
    values: _ToIntAppendChanges,
    axis: None = None,
) -> Array1D[Any]: ...
@overload  # >=1d T, axis=<given>
def append(  # noqa: UP047
    arr: _Array[_Shape1T, _AnyScalarT],
    values: _ArrayLike[_AnyScalarT],
    axis: SupportsIndex,
) -> _Array[_Shape1T, _AnyScalarT]: ...
@overload  # >=1d ?, axis=<given>
def append[ShapeT: tuple[int, *tuple[int, ...]]](
    arr: np.ndarray[ShapeT, Any],
    values: ArrayLike,
    axis: SupportsIndex,
) -> np.ndarray[ShapeT]: ...
@overload  # 1d T, axis=<given>
def append(arr: _Seq1D[_AnyScalarT], values: _Seq1D[_AnyScalarT], axis: SupportsIndex) -> Array1D[_AnyScalarT]: ...  # noqa: UP047
@overload  # 2d T, axis=<given>
def append(arr: _Seq2D[_AnyScalarT], values: _Seq2D[_AnyScalarT], axis: SupportsIndex) -> Array2D[_AnyScalarT]: ...  # noqa: UP047
@overload  # 3d T, axis=<given>
def append(arr: _Seq3D[_AnyScalarT], values: _Seq3D[_AnyScalarT], axis: SupportsIndex) -> Array3D[_AnyScalarT]: ...  # noqa: UP047
@overload  # ?d T, axis=<given>
def append(arr: _SeqND[_AnyScalarT], values: _SeqND[_AnyScalarT], axis: SupportsIndex) -> NDArray[_AnyScalarT]: ...  # noqa: UP047
@overload  # ?d ?, axis=None (default)
def append(arr: ArrayLike, values: ArrayLike, axis: None = None) -> Array1D[Any]: ...
@overload  # ?d ?, axis=<given>
def append(arr: ArrayLike, values: ArrayLike, axis: SupportsIndex) -> NDArray[Any]: ...

#
@overload
def digitize[ShapeT: _Shape](
    x: _Array[ShapeT, np.floating | np.integer], bins: _ArrayLikeFloat_co, right: bool = False
) -> _Array[ShapeT, np.int_]: ...
@overload
def digitize(x: _FloatLike_co, bins: _ArrayLikeFloat_co, right: bool = False) -> np.int_: ...
@overload
def digitize(x: _Seq1D[_FloatLike_co], bins: _ArrayLikeFloat_co, right: bool = False) -> Array1D[np.int_]: ...
@overload
def digitize(x: _Seq2D[_FloatLike_co], bins: _ArrayLikeFloat_co, right: bool = False) -> Array2D[np.int_]: ...
@overload
def digitize(x: _Seq3D[_FloatLike_co], bins: _ArrayLikeFloat_co, right: bool = False) -> Array3D[np.int_]: ...
@overload
def digitize(x: _ArrayLikeFloat_co, bins: _ArrayLikeFloat_co, right: bool = False) -> NDArray[np.int_] | Any: ...
