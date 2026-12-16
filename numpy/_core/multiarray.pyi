import datetime as dt
from _typeshed import Incomplete, StrOrBytesPath, SupportsLenAndGetItem
from collections.abc import Buffer, Callable, Iterable, Sequence
from decimal import Decimal
from types import CapsuleType, EllipsisType, TracebackType
from typing import (
    Any,
    ClassVar,
    Concatenate,
    Final,
    Generic,
    Literal as L,
    Never,
    Protocol,
    Self,
    SupportsIndex,
    TypeVar,
    final,
    overload,
    type_check_only,
)

import numpy as np
from numpy import (
    _CastingKind,
    _CopyMode,
    _ModeKind,
    _OrderCF,
    _OrderKACF,
    _SupportsFileMethods,
    broadcast,
    correlate,
    count_nonzero,
    datetime64,
    dtype,
    einsum as c_einsum,
    float64,
    floating,
    from_dlpack,
    interp,
    intp,
    matmul,
    ndarray,
    timedelta64,
    ufunc,
    vecdot,
)
from numpy._typing import (
    Array0D,
    Array1D,
    Array2D,
    Array3D,
    ArrayLike,
    DTypeLike,
    NDArray,
    _AnyShape,
    _ArrayLike,
    _ArrayLikeBool_co,
    _ArrayLikeBytes_co,
    _ArrayLikeComplex128_co,
    _ArrayLikeComplex_co,
    _ArrayLikeDT64_co,
    _ArrayLikeFloat64_co,
    _ArrayLikeFloat_co,
    _ArrayLikeInt,
    _ArrayLikeInt_co,
    _ArrayLikeObject_co,
    _ArrayLikeStr_co,
    _ArrayLikeTD64_co,
    _DT64Codes,
    _DTypeLike,
    _DTypeLikeBool,
    _FloatLike_co,
    _IntLike_co,
    _NestedSequence,
    _ObjectCodes,
    _Shape,
    _ShapeLike,
    _SupportsArrayFunc,
    _SupportsDType,
    _TD64Like_co,
)
from numpy._typing._array_like import _DualArrayLike
from numpy._typing._dtype_like import _DTypeDict
from numpy._typing._ufunc import (
    _2PTuple,
    _PyFunc_Nin1_Nout1,
    _PyFunc_Nin1P_Nout2P,
    _PyFunc_Nin2_Nout1,
    _PyFunc_Nin3P_Nout1,
)

__all__ = [
    "_ARRAY_API",
    "ALLOW_THREADS",
    "BUFSIZE",
    "CLIP",
    "DATETIMEUNITS",
    "ITEM_HASOBJECT",
    "ITEM_IS_POINTER",
    "LIST_PICKLE",
    "MAXDIMS",
    "MAY_SHARE_BOUNDS",
    "MAY_SHARE_EXACT",
    "NEEDS_INIT",
    "NEEDS_PYAPI",
    "RAISE",
    "USE_GETITEM",
    "USE_SETITEM",
    "WRAP",
    "_flagdict",
    "from_dlpack",
    "_place",
    "_reconstruct",
    "_vec_string",
    "add_docstring",
    "arange",
    "array",
    "asarray",
    "asanyarray",
    "ascontiguousarray",
    "asfortranarray",
    "bincount",
    "broadcast",
    "busday_count",
    "busday_offset",
    "busdaycalendar",
    "can_cast",
    "compare_chararrays",
    "concatenate",
    "copyto",
    "correlate",
    "correlate2",
    "correlatelags",
    "count_nonzero",
    "c_einsum",
    "datetime_as_string",
    "datetime_data",
    "dot",
    "dragon4_positional",
    "dragon4_scientific",
    "dtype",
    "empty",
    "empty_like",
    "error",
    "flagsobj",
    "flatiter",
    "format_longfloat",
    "frombuffer",
    "fromfile",
    "fromiter",
    "fromstring",
    "get_handler_name",
    "get_handler_version",
    "inner",
    "interp",
    "interp_complex",
    "is_busday",
    "issubdtype",
    "lexsort",
    "matmul",
    "vecdot",
    "may_share_memory",
    "min_scalar_type",
    "ndarray",
    "nditer",
    "nested_iters",
    "normalize_axis_index",
    "packbits",
    "promote_types",
    "putmask",
    "ravel_multi_index",
    "result_type",
    "scalar",
    "set_datetimeparse_function",
    "set_typeDict",
    "shares_memory",
    "typeinfo",
    "unpackbits",
    "unravel_index",
    "vdot",
    "where",
    "zeros",
]

_ArrayT_co = TypeVar("_ArrayT_co", bound=np.ndarray, default=np.ndarray, covariant=True)
_ShapeT = TypeVar("_ShapeT", bound=_Shape)

_AnyRankT = TypeVar("_AnyRankT", _0D, _1D, _2D, _3D, _4D)
_AnyScalarT = TypeVar(
    "_AnyScalarT",
    np.bool,
    np.int8, np.int16, np.int32, np.int64, np.intp,
    np.uint8, np.uint16, np.uint32, np.uint64, np.uintp,
    np.float16, np.float32, np.float64, np.longdouble,
    np.complex64, np.complex128, np.clongdouble,
    np.timedelta64, np.datetime64,
    np.bytes_, np.str_, np.void, np.object_,
)  # fmt: skip
_AnyNumericT = TypeVar(
    "_AnyNumericT",
    np.bool, np.intp, np.int64, np.int32, np.int16, np.int8, np.uint64, np.uint32, np.uint16, np.uint8,
    np.float64, np.longdouble, np.float32, np.float16, np.complex128, np.clongdouble, np.complex64,
    np.timedelta64,
)  # fmt: skip
_AnyNumericObjectT = TypeVar(
    "_AnyNumericObjectT",
    np.bool, np.intp, np.int64, np.int32, np.int16, np.int8, np.uint64, np.uint32, np.uint16, np.uint8,
    np.float64, np.longdouble, np.float32, np.float16, np.complex128, np.clongdouble, np.complex64,
    np.timedelta64, np.object_,
)  # fmt: skip
_InexactT = TypeVar("_InexactT", bound=np.inexact)
_IntegerT = TypeVar("_IntegerT", bound=np.integer)

type _0D = tuple[()]
type _1D = tuple[int]
type _2D = tuple[int, int]
type _3D = tuple[int, int, int]
type _4D = tuple[int, int, int, int]

type _Array[ShapeT: _Shape, ScalarT: np.generic] = ndarray[ShapeT, dtype[ScalarT]]

type _Tuple2[T] = tuple[T, T]
type _Tuple3[T] = tuple[T, T, T]
type _Tuple4[T] = tuple[T, T, T, T]
type _AtLeast1D = tuple[int, *tuple[int, ...]]
type _AtLeast3D = tuple[int, int, int, *tuple[int, ...]]

type _Keys1D = Array1D[Any] | Sequence[complex | np.generic]
type _Keys2D = Array2D[Any] | Sequence[_Keys1D]

# workaround for mypy and pyright not following the typing spec for overloads
type _JustAnyShape = tuple[Never, Never, Never, Never, Never]
type _JustND = tuple[Never, Never, Never, Never]
type _ArrayJustND[ScalarT: np.generic] = ndarray[_JustND, dtype[ScalarT]]

type _ToArray1D2[ScalarT: np.generic, T] = Array1D[ScalarT] | Sequence[T]
type _ToArray2D2[ScalarT: np.generic, T] = Array2D[ScalarT] | Sequence[Sequence[T]]
type _ToArray3D2[ScalarT: np.generic, T] = Array3D[ScalarT] | Sequence[Sequence[Sequence[T]]]

type _ToArray1D[ScalarT: np.generic] = _ToArray1D2[ScalarT, ScalarT]
type _ToArray2D[ScalarT: np.generic] = _ToArray2D2[ScalarT, ScalarT]
type _ToArray3D[ScalarT: np.generic] = _ToArray3D2[ScalarT, ScalarT]

type _NestedList[T] = _NestedSequence[list[T]] | list[T]

type _ToIndex1D = Array1D[np.integer | np.bool] | Sequence[_IntLike_co]
type _ToIndex2D = Array2D[np.integer | np.bool] | Sequence[_ToIndex1D]
type _ToIndex3D = Array3D[np.integer | np.bool] | Sequence[_ToIndex2D]

type _ToIntND = _ArrayLike[np.integer | np.bool] | _NestedSequence[int]

# Valid time units
type _UnitKind = L[
    "Y",
    "M",
    "D",
    "h",
    "m",
    "s",
    "ms",
    "us", "μs",
    "ns",
    "ps",
    "fs",
    "as",
]
type _RollKind = L[
    "raise",
    "nat",
    "forward",
    "following",
    "backward",
    "preceding",
    "modifiedfollowing",
    "modifiedpreceding",
]
type _NDIterFlagsKind = L[
    "buffered",
    "c_index",
    "copy_if_overlap",
    "common_dtype",
    "delay_bufalloc",
    "external_loop",
    "f_index",
    "grow_inner", "growinner",
    "multi_index",
    "ranged",
    "refs_ok",
    "reduce_ok",
    "zerosize_ok",
]
type _NDIterFlagsOp = L[
    "aligned",
    "allocate",
    "arraymask",
    "copy",
    "config",
    "nbo",
    "no_subtype",
    "no_broadcast",
    "overlap_assume_elementwise",
    "readonly",
    "readwrite",
    "updateifcopy",
    "virtual",
    "writeonly",
    "writemasked",
]

type _ArangeScalar = np.integer | np.floating | np.datetime64 | np.timedelta64
type _InnerScalar = np.number | np.bool | np.timedelta64
type _DotScalar = np.number | np.bool
type _ScalarNotObject = np.number | np.bool | np.flexible | np.datetime64 | np.timedelta64  # np.generic - np.object_

# A code search survey showed that these types are most frequently used for `array(..., dtype=object_)`
type _ObjItemT = complex | str | bytes | dt.date | Decimal | dict[Any, Any] | None

# The datetime functions perform unsafe casts to `datetime64[D]`,
# so a lot of different argument types are allowed here
type _ToDate = np.datetime64 | dt.date | str
type _ToDates = dt.date | _NestedSequence[dt.date]
type _ToDates1D = Array1D[np.datetime64] | Sequence[np.datetime64 | dt.date] | list[str] | tuple[str, ...]
type _ToDates2D = Array2D[np.datetime64] | Sequence[Sequence[np.datetime64 | dt.date] | list[str] | tuple[str, ...]]
type _ToDatesND = _DualArrayLike[np.dtype[np.datetime64], dt.date | str]
type _ToWeekmask = str | Sequence[_IntLike_co] | _SupportsArray[Array1D[np.bool | np.integer]]

type _BitOrder = L["big", "little"]
type _TimezoneContext = L["naive", "UTC", "local"] | dt.tzinfo

@type_check_only
class _SupportsArray[ArrayT_co: np.ndarray](Protocol):
    def __array__(self, /) -> ArrayT_co: ...

###

# using `Final` or `TypeAlias` will break stubtest
error = Exception

# from ._multiarray_umath
ITEM_HASOBJECT: Final = 1
LIST_PICKLE: Final = 2
ITEM_IS_POINTER: Final = 4
NEEDS_INIT: Final = 8
NEEDS_PYAPI: Final = 16
USE_GETITEM: Final = 32
USE_SETITEM: Final = 64
DATETIMEUNITS: Final[CapsuleType] = ...
_ARRAY_API: Final[CapsuleType] = ...

_flagdict: Final[dict[str, int]] = ...
_place: Final[Callable[..., object]] = ...
_reconstruct: Final[Callable[..., object]] = ...
_vec_string: Final[Callable[..., object]] = ...
correlate2: Final[Callable[..., object]] = ...
correlatelags: Final[Callable[..., object]] = ...
dragon4_positional: Final[Callable[..., object]] = ...
dragon4_scientific: Final[Callable[..., object]] = ...
interp_complex: Final[Callable[..., object]] = ...
set_datetimeparse_function: Final[Callable[..., object]] = ...

def get_handler_name(a: NDArray[Any] = ..., /) -> str | None: ...
def get_handler_version(a: NDArray[Any] = ..., /) -> int | None: ...
def format_longfloat(x: np.longdouble, precision: int) -> str: ...
def scalar[DTypeT: np.dtype](dtype: DTypeT, object: bytes | object = ...) -> ndarray[tuple[()], DTypeT]: ...
def set_typeDict(dict_: dict[str, np.dtype], /) -> None: ...

typeinfo: Final[dict[str, np.dtype[np.generic]]] = ...

ALLOW_THREADS: Final[int]  # 0 or 1 (system-specific)
BUFSIZE: Final = 8_192
CLIP: Final = 0
WRAP: Final = 1
RAISE: Final = 2
MAXDIMS: Final = 64
MAY_SHARE_BOUNDS: Final = 0
MAY_SHARE_EXACT: Final = -1
tracemalloc_domain: Final = 389_047

# keep in sync with zeros (below) and ones (`_core/numeric.pyi`)
@overload  # 1d, float64 default
def empty(
    shape: SupportsIndex,
    dtype: None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64]: ...
@overload  # 1d, specific dtype
def empty[DTypeT: np.dtype](
    shape: SupportsIndex,
    dtype: DTypeT | _SupportsDType[DTypeT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[tuple[int], DTypeT]: ...
@overload  # 1d, specific scalar type
def empty[ScalarT: np.generic](
    shape: SupportsIndex,
    dtype: type[ScalarT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 1d, bool
def empty(
    shape: SupportsIndex,
    dtype: _DTypeLikeBool,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # 1d, unknown dtype
def empty(
    shape: SupportsIndex,
    dtype: DTypeLike | None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Incomplete]: ...
@overload  # known shape, float64 default
def empty[ShapeT: (_0D, _1D, _2D, _3D, _4D)](
    shape: ShapeT,
    dtype: None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> _Array[ShapeT, float64]: ...
@overload  # known shape, specific dtype
def empty[ShapeT: (_0D, _1D, _2D, _3D, _4D), DTypeT: np.dtype](
    shape: ShapeT,
    dtype: DTypeT | _SupportsDType[DTypeT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT, DTypeT]: ...
@overload  # known shape, specific scalar type
def empty[ShapeT: (_0D, _1D, _2D, _3D, _4D), ScalarT: np.generic](
    shape: ShapeT,
    dtype: type[ScalarT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> _Array[ShapeT, ScalarT]: ...
@overload  # known shape, bool
def empty[ShapeT: (_0D, _1D, _2D, _3D, _4D)](
    shape: ShapeT,
    dtype: _DTypeLikeBool,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> _Array[ShapeT, np.bool]: ...
@overload  # known shape, unknown dtype
def empty[ShapeT: (_0D, _1D, _2D, _3D, _4D)](
    shape: ShapeT,
    dtype: DTypeLike | None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> _Array[ShapeT, Incomplete]: ...
@overload  # unknown shape, float64 default
def empty(
    shape: _ShapeLike,
    dtype: None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[float64]: ...
@overload  # unknown shape, specific dtype
def empty[DTypeT: np.dtype](
    shape: _ShapeLike,
    dtype: DTypeT | _SupportsDType[DTypeT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[_AnyShape, DTypeT]: ...
@overload  # unknown shape, specific scalar type
def empty[ScalarT: np.generic](
    shape: _ShapeLike,
    dtype: type[ScalarT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # unknown shape, bool
def empty(
    shape: _ShapeLike,
    dtype: _DTypeLikeBool,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.bool]: ...
@overload  # unknown shape, unknown dtype
def empty(
    shape: _ShapeLike,
    dtype: DTypeLike | None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Incomplete]: ...

# keep in sync with empty (above) and ones (`_core/numeric.pyi`)
@overload  # 1d, float64 default
def zeros(
    shape: SupportsIndex,
    dtype: None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64]: ...
@overload  # 1d, specific dtype
def zeros[DTypeT: np.dtype](
    shape: SupportsIndex,
    dtype: DTypeT | _SupportsDType[DTypeT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[tuple[int], DTypeT]: ...
@overload  # 1d, specific scalar type
def zeros[ScalarT: np.generic](
    shape: SupportsIndex,
    dtype: type[ScalarT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 1d, bool
def zeros(
    shape: SupportsIndex,
    dtype: _DTypeLikeBool,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # 1d, unknown dtype
def zeros(
    shape: SupportsIndex,
    dtype: DTypeLike | None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Incomplete]: ...
@overload  # known shape, float64 default
def zeros[ShapeT: (_0D, _1D, _2D, _3D, _4D)](
    shape: ShapeT,
    dtype: None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> _Array[ShapeT, float64]: ...
@overload  # known shape, specific dtype
def zeros[ShapeT: (_0D, _1D, _2D, _3D, _4D), DTypeT: np.dtype](
    shape: ShapeT,
    dtype: DTypeT | _SupportsDType[DTypeT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT, DTypeT]: ...
@overload  # known shape, specific scalar type
def zeros[ShapeT: (_0D, _1D, _2D, _3D, _4D), ScalarT: np.generic](
    shape: ShapeT,
    dtype: type[ScalarT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> _Array[ShapeT, ScalarT]: ...
@overload  # known shape, bool
def zeros[ShapeT: (_0D, _1D, _2D, _3D, _4D)](
    shape: ShapeT,
    dtype: _DTypeLikeBool,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> _Array[ShapeT, np.bool]: ...
@overload  # known shape, unknown dtype
def zeros[ShapeT: (_0D, _1D, _2D, _3D, _4D)](
    shape: ShapeT,
    dtype: DTypeLike | None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> _Array[ShapeT, Incomplete]: ...
@overload  # unknown shape, float64 default
def zeros(
    shape: _ShapeLike,
    dtype: None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[float64]: ...
@overload  # unknown shape, specific dtype
def zeros[DTypeT: np.dtype](
    shape: _ShapeLike,
    dtype: DTypeT | _SupportsDType[DTypeT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[_AnyShape, DTypeT]: ...
@overload  # unknown shape, specific scalar type
def zeros[ScalarT: np.generic](
    shape: _ShapeLike,
    dtype: type[ScalarT],
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # unknown shape, bool
def zeros(
    shape: _ShapeLike,
    dtype: _DTypeLikeBool,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.bool]: ...
@overload  # unknown shape, unknown dtype
def zeros(
    shape: _ShapeLike,
    dtype: DTypeLike | None = None,
    order: _OrderCF = "C",
    *,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Incomplete]: ...

# keep in sync with `zeros_like` in core/numeric.pyi
@overload  # known array, subok=True (default)
def empty_like[ArrayT: NDArray[_ScalarNotObject]](
    a: ArrayT,
    /,
    dtype: None = None,
    order: _OrderKACF = "K",
    subok: L[True] = True,
    shape: None = None,
    *,
    device: L["cpu"] | None = None,
) -> ArrayT: ...
@overload  # known array, subok=False
def empty_like[ShapeT: _Shape, DTypeT: np.dtype[_ScalarNotObject]](
    a: np.ndarray[ShapeT, DTypeT],
    /,
    dtype: None = None,
    order: _OrderKACF = "K",
    *,
    subok: L[False],
    shape: None = None,
    device: L["cpu"] | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload  # known array, object_
def empty_like[ShapeT: _Shape](
    a: np.ndarray[ShapeT, np.dtype[np.object_]],
    /,
    dtype: None = None,
    order: _OrderKACF = "K",
    *,
    subok: bool = True,
    shape: None = None,
    device: L["cpu"] | None = None,
) -> np.ndarray[ShapeT, np.dtype[np.object_[Any | None]]]: ...
@overload  # known array, dtype=<known>
def empty_like[ShapeT: _Shape, ScalarT: np.generic](
    a: np.ndarray[ShapeT],
    /,
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = "K",
    subok: bool = True,
    shape: None = None,
    *,
    device: L["cpu"] | None = None,
) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
@overload  # known array, dtype=<unknown>
def empty_like[ShapeT: _Shape](
    a: np.ndarray[ShapeT],
    /,
    dtype: DTypeLike,
    order: _OrderKACF = "K",
    subok: bool = True,
    shape: None = None,
    *,
    device: L["cpu"] | None = None,
) -> np.ndarray[ShapeT, np.dtype[Any]]: ...
@overload  # known array-like, shape=<known>
def empty_like[ShapeT: _Shape, ScalarT: _ScalarNotObject](
    a: _ArrayLike[ScalarT],
    /,
    dtype: None = None,
    order: _OrderKACF = "K",
    subok: bool = True,
    *,
    shape: ShapeT,
    device: L["cpu"] | None = None,
) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
@overload  # known array-like, object_, shape=<known>
def empty_like[ShapeT: _Shape](
    a: _ArrayLike[np.object_],
    /,
    dtype: None = None,
    order: _OrderKACF = "K",
    subok: bool = True,
    *,
    shape: ShapeT,
    device: L["cpu"] | None = None,
) -> np.ndarray[ShapeT, np.dtype[np.object_[Any | None]]]: ...
@overload  # known array-like
def empty_like[ScalarT: _ScalarNotObject](
    a: _ArrayLike[ScalarT],
    /,
    dtype: None = None,
    order: _OrderKACF = "K",
    subok: bool = True,
    shape: _ShapeLike | None = None,
    *,
    device: L["cpu"] | None = None,
) -> NDArray[ScalarT]: ...
@overload  # known array-like, object_
def empty_like(
    a: _ArrayLike[np.object_],
    /,
    dtype: None = None,
    order: _OrderKACF = "K",
    subok: bool = True,
    shape: _ShapeLike | None = None,
    *,
    device: L["cpu"] | None = None,
) -> NDArray[np.object_[Any | None]]: ...
@overload  # unknown, dtype=<known>
def empty_like[ScalarT: np.generic](
    a: object,
    /,
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = "K",
    subok: bool = True,
    shape: _ShapeLike | None = None,
    *,
    device: L["cpu"] | None = None,
) -> NDArray[ScalarT]: ...
@overload  # fallback
def empty_like(
    a: object,
    /,
    dtype: DTypeLike | None = None,
    order: _OrderKACF = "K",
    subok: bool = True,
    shape: _ShapeLike | None = None,
    *,
    device: L["cpu"] | None = None,
) -> NDArray[Any]: ...

# NOTE: The strange overload order (2d, 3d, then 1d) is a necessary workaround for
# pyright and mypy, which are sensitive to the order of these _disjoint_ overloads.
# NOTE: We need to special-case `bytes` because it's a subtype of `Sequence[int]`,
# resulting in overlap that makes shape-typing (nested) `bytes` sequences unsound.
@overload  # ?d Any  (workaround)
def array(
    object: Sequence[Never],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d bool
def array(
    object: Sequence[list[bool]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.bool]: ...
@overload  # 2d int
def array(
    object: Sequence[list[int]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.int_]: ...
@overload  # 2d float
def array(
    object: Sequence[list[float]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.float64]: ...
@overload  # 2d complex
def array(
    object: Sequence[list[complex]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.complex128]: ...
@overload  # 3d bool
def array(
    object: Sequence[Sequence[list[bool]]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2, 3] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.bool]: ...
@overload  # 3d int
def array(
    object: Sequence[Sequence[list[int]]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2, 3] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.int_]: ...
@overload  # 3d float
def array(
    object: Sequence[Sequence[list[float]]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2, 3] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.float64]: ...
@overload  # 3d complex
def array(
    object: Sequence[Sequence[list[complex]]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2, 3] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.complex128]: ...
@overload  # 1d bool
def array(
    object: list[bool],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # 1d int
def array(
    object: list[int],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.int_]: ...
@overload  # 1d float
def array(
    object: list[float],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64]: ...
@overload  # 1d complex
def array(
    object: list[complex],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.complex128]: ...
@overload  # ndarray, subok=True
def array[ArrayT: np.ndarray](
    object: ArrayT,
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: L[True],
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> ArrayT: ...
@overload  # ndarray, subok=False (default)
def array[ShapeT: _Shape, DTypeT: np.dtype](
    object: np.ndarray[ShapeT, DTypeT],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: L[False] = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload  # ndarray, dtype=<known> (but not `object_`)
def array[ShapeT: _Shape, ScalarT: _ScalarNotObject](
    object: np.ndarray[ShapeT],
    dtype: _DTypeLike[ScalarT],
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
@overload  # __array__, subok=True
def array[ArrayT: np.ndarray](
    object: _SupportsArray[ArrayT],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: L[True],
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> ArrayT: ...
@overload  # array-like (known shape and sctype), subok=False (default)
def array[ShapeT: _Shape, DTypeT: np.dtype](
    object: _SupportsArray[np.ndarray[ShapeT, DTypeT]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: L[False] = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload  # [?d T]  (workaround)
def array[DTypeT: np.dtype](
    object: Sequence[np.ndarray[_JustND, DTypeT]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_AnyShape, DTypeT]: ...
@overload  # [1d T]
def array[DTypeT: np.dtype](
    object: Sequence[np.ndarray[_1D, DTypeT]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_2D, DTypeT]: ...
@overload  # [2d T]
def array[DTypeT: np.dtype](
    object: Sequence[np.ndarray[_2D, DTypeT]],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2, 3] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_3D, DTypeT]: ...
@overload  # array-like (unknown shape, known sctype)
def array[ScalarT: np.generic](
    object: _ArrayLike[ScalarT],
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d bool
def array(
    object: bool,
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.bool]: ...
@overload  # 0d int  (overlaps with bool)
def array(
    object: int,
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.int_ | Any]: ...
@overload  # 0d float  (overlaps with int)
def array(
    object: float,
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.float64 | Any]: ...
@overload  # 0d complex  (overlaps with float)
def array(
    object: complex,
    dtype: None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.complex128 | Any]: ...
@overload  # scalar, dtype=object_
def array[ItemT](
    object: np.generic[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.object_[ItemT]]: ...
@overload  # ndarray, dtype=object_
def array[ShapeT: _Shape, ItemT](
    object: np.ndarray[ShapeT, np.dtype[np.generic[ItemT]]],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, np.dtype[np.object_[ItemT]]]: ...
@overload  # 0d T@builtin, dtype=object_
def array[ItemT: _ObjItemT](
    object: ItemT,
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.object_[ItemT]]: ...
@overload  # 1d T@builtin, dtype=object_
def array[ItemT: _ObjItemT](
    object: list[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # ?d T@builtin, dtype=object_
def array[ItemT: _ObjItemT](
    object: _NestedSequence[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.object_[ItemT | Any]]: ...  # `| Any` because it might be ragged
@overload  # 1d tuple, dtype=void
def array(
    object: list[tuple[Any, ...]],
    dtype: _DTypeLike[np.void] | list[Any] | _DTypeDict,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.void]: ...
@overload  # ?d, dtype=void
def array(
    object: object,
    dtype: list[Any] | _DTypeDict,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.void]: ...
@overload  # ndarray, dtype=<unknown>
def array[ShapeT: _Shape](
    object: np.ndarray[ShapeT],
    dtype: DTypeLike,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, np.dtype[Any]]: ...
@overload  # 0d, dtype=<known>
def array[ScalarT: _ScalarNotObject](
    object: complex | str | np.generic,
    dtype: _DTypeLike[ScalarT],
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[ScalarT]: ...
@overload  # 0d ~bytes, dtype=<known>
def array[ScalarT: _ScalarNotObject](
    object: bytes,
    dtype: _DTypeLike[ScalarT],
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 1d, dtype=<known>
def array[ScalarT: _ScalarNotObject](
    object: Sequence[complex | str | np.generic],
    dtype: _DTypeLike[ScalarT],
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # ?d ~bytes, dtype=<known>
def array[ScalarT: _ScalarNotObject](
    object: Sequence[bytes | Sequence[bytes]],
    dtype: _DTypeLike[ScalarT],
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 2d, dtype=<known>
def array[ScalarT: _ScalarNotObject](
    object: Sequence[Sequence[complex | str | np.generic]],
    dtype: _DTypeLike[ScalarT],
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[ScalarT]: ...
@overload  # 3d, dtype=<known>
def array[ScalarT: _ScalarNotObject](
    object: Sequence[Sequence[Sequence[complex | str | np.generic]]],
    dtype: _DTypeLike[ScalarT],
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2, 3] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[ScalarT]: ...
@overload  # ?d, dtype=<known>
def array[ScalarT: np.generic](
    object: Any,
    dtype: _DTypeLike[ScalarT],
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d, dtype=<unknown>
def array(
    object: complex | str | np.generic,
    dtype: DTypeLike | None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[Any]: ...
@overload  # 0d ~bytes, dtype=<unknown>
def array(
    object: bytes,
    dtype: DTypeLike | None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 1d, dtype=<unknown>
def array(
    object: Sequence[complex | str | np.generic],
    dtype: DTypeLike | None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...
@overload  # ?d ~bytes, dtype=<unknown>
def array(
    object: Sequence[bytes | Sequence[bytes]],
    dtype: DTypeLike | None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d, dtype=<unknown>
def array(
    object: Sequence[Sequence[complex | str | np.generic]],
    dtype: DTypeLike | None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[Any]: ...
@overload  # 3d, dtype=<unknown>
def array(
    object: Sequence[Sequence[Sequence[complex | str | np.generic]]],
    dtype: DTypeLike | None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: L[0, 1, 2, 3] = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[Any]: ...
@overload  # fallback
def array(
    object: Any,
    dtype: DTypeLike | None = None,
    *,
    copy: bool | _CopyMode | None = True,
    order: _OrderKACF = "K",
    subok: bool = False,
    ndmin: int = 0,
    ndmax: int = 0,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...

#
@overload  # ?d  (workaround)
def ravel_multi_index(
    multi_index: (
        _ArrayJustND[np.integer | np.bool]
        | Sequence[_ArrayJustND[np.integer | np.bool]]
        | Sequence[Sequence[_ArrayJustND[np.integer | np.bool]]]
    ),
    dims: _ShapeLike,
    mode: _ModeKind | tuple[_ModeKind, ...] = "raise",
    order: _OrderCF = "C",
) -> NDArray[intp] | Any: ...
@overload  # 1d
def ravel_multi_index(
    multi_index: _ToIndex1D,
    dims: _ShapeLike,
    mode: _ModeKind | tuple[_ModeKind, ...] = "raise",
    order: _OrderCF = "C",
) -> intp: ...
@overload  # 2d
def ravel_multi_index(
    multi_index: _ToIndex2D,
    dims: _ShapeLike,
    mode: _ModeKind | tuple[_ModeKind, ...] = "raise",
    order: _OrderCF = "C",
) -> Array1D[intp]: ...
@overload  # 3d
def ravel_multi_index(
    multi_index: _ToIndex3D,
    dims: _ShapeLike,
    mode: _ModeKind | tuple[_ModeKind, ...] = "raise",
    order: _OrderCF = "C",
) -> Array2D[intp]: ...
@overload  # ?d  (fallback)
def ravel_multi_index(
    multi_index: SupportsLenAndGetItem[_ArrayLikeInt_co],
    dims: _ShapeLike,
    mode: _ModeKind | tuple[_ModeKind, ...] = "raise",
    order: _OrderCF = "C",
) -> NDArray[intp] | Any: ...

#
@overload  # Nd +int, ?d  (workaround)
def unravel_index[ShapeT: _Shape](
    indices: ndarray[ShapeT, dtype[np.integer | np.bool]],
    shape: _JustAnyShape,
    order: _OrderCF = "C",
) -> tuple[ndarray[ShapeT, dtype[intp]], ...]: ...
@overload  # Nd +int, 1d
def unravel_index[ShapeT: _Shape](
    indices: ndarray[ShapeT, dtype[np.integer | np.bool]],
    shape: int | tuple[SupportsIndex],
    order: _OrderCF = "C",
) -> tuple[ndarray[ShapeT, dtype[intp]]]: ...
@overload  # Nd +int, 2d
def unravel_index[ShapeT: _Shape](
    indices: ndarray[ShapeT, dtype[np.integer | np.bool]],
    shape: _Tuple2[SupportsIndex],
    order: _OrderCF = "C",
) -> _Tuple2[ndarray[ShapeT, dtype[intp]]]: ...
@overload  # Nd +int, 3d
def unravel_index[ShapeT: _Shape](
    indices: ndarray[ShapeT, dtype[np.integer | np.bool]],
    shape: _Tuple3[SupportsIndex],
    order: _OrderCF = "C",
) -> _Tuple3[ndarray[ShapeT, dtype[intp]]]: ...
@overload  # Nd +int, 4d
def unravel_index[ShapeT: _Shape](
    indices: ndarray[ShapeT, dtype[np.integer | np.bool]],
    shape: _Tuple4[SupportsIndex],
    order: _OrderCF = "C",
) -> _Tuple4[ndarray[ShapeT, dtype[intp]]]: ...
@overload  # Nd +int, ?d  (fallback)
def unravel_index[ShapeT: _Shape](
    indices: ndarray[ShapeT, dtype[np.integer | np.bool]],
    shape: _ShapeLike,
    order: _OrderCF = "C",
) -> tuple[ndarray[ShapeT, dtype[intp]], ...]: ...
@overload  # 0d ~int, ?d  (workaround)
def unravel_index(indices: _IntLike_co, shape: _JustAnyShape, order: _OrderCF = "C") -> tuple[intp, ...]: ...
@overload  # 0d ~int, 1d
def unravel_index(indices: _IntLike_co, shape: int | tuple[SupportsIndex], order: _OrderCF = "C") -> tuple[intp]: ...
@overload  # 0d ~int, 2d
def unravel_index(indices: _IntLike_co, shape: _Tuple2[SupportsIndex], order: _OrderCF = "C") -> _Tuple2[intp]: ...
@overload  # 0d ~int, 3d
def unravel_index(indices: _IntLike_co, shape: _Tuple3[SupportsIndex], order: _OrderCF = "C") -> _Tuple3[intp]: ...
@overload  # 0d ~int, 4d
def unravel_index(indices: _IntLike_co, shape: _Tuple4[SupportsIndex], order: _OrderCF = "C") -> _Tuple4[intp]: ...
@overload  # 0d ~int, ?d  (fallback)
def unravel_index(indices: _IntLike_co, shape: _ShapeLike, order: _OrderCF = "C") -> tuple[intp, ...]: ...
@overload  # 1d ~int, ?d  (workaround)
def unravel_index(indices: Sequence[int], shape: _JustAnyShape, order: _OrderCF = "C") -> tuple[Array1D[intp], ...]: ...
@overload  # 1d ~int, 1d
def unravel_index(indices: Sequence[int], shape: int | tuple[SupportsIndex], order: _OrderCF = "C") -> tuple[Array1D[intp]]: ...
@overload  # 1d ~int, 2d
def unravel_index(indices: Sequence[int], shape: _Tuple2[SupportsIndex], order: _OrderCF = "C") -> _Tuple2[Array1D[intp]]: ...
@overload  # 1d ~int, 3d
def unravel_index(indices: Sequence[int], shape: _Tuple3[SupportsIndex], order: _OrderCF = "C") -> _Tuple3[Array1D[intp]]: ...
@overload  # 1d ~int, 4d
def unravel_index(indices: Sequence[int], shape: _Tuple4[SupportsIndex], order: _OrderCF = "C") -> _Tuple4[Array1D[intp]]: ...
@overload  # 1d ~int, ?d  (fallback)
def unravel_index(indices: Sequence[int], shape: _ShapeLike, order: _OrderCF = "C") -> tuple[Array1D[intp], ...]: ...
@overload  # ?d, ?d  (workaround)
def unravel_index(indices: _ToIntND, shape: _JustAnyShape, order: _OrderCF = "C") -> tuple[NDArray[intp], ...]: ...
@overload  # ?d, 1d
def unravel_index(indices: _ToIntND, shape: int | tuple[SupportsIndex], order: _OrderCF = "C") -> tuple[NDArray[intp]]: ...
@overload  # ?d, 2d
def unravel_index(indices: _ToIntND, shape: _Tuple2[SupportsIndex], order: _OrderCF = "C") -> _Tuple2[NDArray[intp]]: ...
@overload  # ?d, 3d
def unravel_index(indices: _ToIntND, shape: _Tuple3[SupportsIndex], order: _OrderCF = "C") -> _Tuple3[NDArray[intp]]: ...
@overload  # ?d, 4d
def unravel_index(indices: _ToIntND, shape: _Tuple4[SupportsIndex], order: _OrderCF = "C") -> _Tuple4[NDArray[intp]]: ...
@overload  # ?d, ?d  (fallback)
def unravel_index(indices: _ToIntND, shape: _ShapeLike, order: _OrderCF = "C") -> tuple[NDArray[intp], ...]: ...

#
def normalize_axis_index(axis: int, ndim: int, msg_prefix: str | None = None) -> int: ...

#
@overload  # [Nd]
def concatenate(  # noqa: UP047
    arrays: Sequence[np.ndarray[_ShapeT, np.dtype[_AnyScalarT]]],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: None = None,
    casting: _CastingKind | None = "same_kind",
) -> np.ndarray[_ShapeT, np.dtype[_AnyScalarT]]: ...
@overload  # [Nd ~str]
def concatenate[ShapeT: _Shape](
    arrays: Sequence[np.ndarray[ShapeT, np.dtypes.StringDType]],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: None = None,
    casting: _CastingKind | None = "same_kind",
) -> np.ndarray[ShapeT, np.dtypes.StringDType]: ...
@overload  # [Nd], dtype=<known>
def concatenate[ShapeT: _Shape, ScalarT: np.generic](
    arrays: Sequence[np.ndarray[ShapeT]],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: _DTypeLike[ScalarT],
    casting: _CastingKind | None = "same_kind",
) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
@overload  # [Nd], dtype=<unknown>
def concatenate[ShapeT: _Shape](
    arrays: Sequence[np.ndarray[ShapeT]],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: DTypeLike,
    casting: _CastingKind | None = "same_kind",
) -> np.ndarray[ShapeT, np.dtype[Any]]: ...
@overload  # [1d]
def concatenate(
    arrays: Sequence[Array1D[Any] | Sequence[complex]],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: None = None,
    casting: _CastingKind | None = "same_kind",
) -> Array1D[Any]: ...
@overload  # ?d  (workaround overload)
def concatenate[ScalarT: np.generic](
    arrays: _ArrayJustND[ScalarT],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: None = None,
    casting: _CastingKind | None = "same_kind",
) -> NDArray[ScalarT]: ...
@overload  # ?d, dtype=<known>  (workaround overload)
def concatenate[ScalarT: np.generic](
    arrays: _ArrayJustND[Any],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: _DTypeLike[ScalarT],
    casting: _CastingKind | None = "same_kind",
) -> NDArray[ScalarT]: ...
@overload  # ?d, dtype=<unknown>  (workaround overload)
def concatenate(
    arrays: _ArrayJustND[Any],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: DTypeLike,
    casting: _CastingKind | None = "same_kind",
) -> NDArray[Any]: ...
@overload  # 2d
def concatenate[ScalarT: np.generic](
    arrays: Array2D[ScalarT],
    /,
    axis: SupportsIndex | None = 0,
    out: None = None,
    *,
    dtype: None = None,
    casting: _CastingKind | None = "same_kind",
) -> Array1D[ScalarT]: ...
@overload  # 2d, dtype=<known>
def concatenate[ScalarT: np.generic](
    arrays: Array2D[Any],
    /,
    axis: SupportsIndex | None = 0,
    out: None = None,
    *,
    dtype: _DTypeLike[ScalarT],
    casting: _CastingKind | None = "same_kind",
) -> Array1D[ScalarT]: ...
@overload  # 3d
def concatenate[ScalarT: np.generic](
    arrays: Array3D[ScalarT],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: None = None,
    casting: _CastingKind | None = "same_kind",
) -> Array2D[ScalarT]: ...
@overload  # 3d, dtype=<known>
def concatenate[ScalarT: np.generic](
    arrays: Array3D[Any],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: _DTypeLike[ScalarT],
    casting: _CastingKind | None = "same_kind",
) -> Array2D[ScalarT]: ...
@overload  # 3d, dtype=<unknown>
def concatenate(
    arrays: Array3D[Any],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: DTypeLike,
    casting: _CastingKind | None = "same_kind",
) -> Array2D[Any]: ...
@overload  # ?d, axis=None
def concatenate(  # noqa: UP047
    arrays: SupportsLenAndGetItem[_ArrayLike[_AnyScalarT]],
    /,
    axis: None,
    out: None = None,
    *,
    dtype: None = None,
    casting: _CastingKind | None = "same_kind",
) -> Array1D[_AnyScalarT]: ...
@overload  # ?d, axis=None, dtype=<known>
def concatenate[ScalarT: np.generic](
    arrays: SupportsLenAndGetItem[ArrayLike],
    /,
    axis: None,
    out: None = None,
    *,
    dtype: _DTypeLike[ScalarT],
    casting: _CastingKind | None = "same_kind",
) -> Array1D[ScalarT]: ...
@overload  # ?d, dtype=<known>
def concatenate[ScalarT: np.generic](
    arrays: SupportsLenAndGetItem[ArrayLike],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: _DTypeLike[ScalarT],
    casting: _CastingKind | None = "same_kind",
) -> NDArray[ScalarT]: ...
@overload  # out=<given>  (keyword)
def concatenate[OutT: np.ndarray](
    arrays: SupportsLenAndGetItem[ArrayLike],
    /,
    axis: SupportsIndex | None = 0,
    *,
    out: OutT,
    dtype: DTypeLike | None = None,
    casting: _CastingKind | None = "same_kind",
) -> OutT: ...
@overload  # out=<given>  (positional)
def concatenate[OutT: np.ndarray](
    arrays: SupportsLenAndGetItem[ArrayLike],
    /,
    axis: SupportsIndex | None,
    out: OutT,
    *,
    dtype: DTypeLike | None = None,
    casting: _CastingKind | None = "same_kind",
) -> OutT: ...
@overload  # unknown, axis=None
def concatenate(
    arrays: SupportsLenAndGetItem[ArrayLike],
    /,
    axis: None,
    out: None = None,
    *,
    dtype: DTypeLike | None = None,
    casting: _CastingKind | None = "same_kind",
) -> Array1D[Any]: ...
@overload  # fallback
def concatenate(
    arrays: SupportsLenAndGetItem[ArrayLike],
    /,
    axis: SupportsIndex = 0,
    out: None = None,
    *,
    dtype: DTypeLike | None = None,
    casting: _CastingKind | None = "same_kind",
) -> NDArray[Any]: ...

# keep in sync with `ma.core.inner`
@overload  # (?d T, Nd T) -> 0d|Nd T  (workaround)
def inner(  # noqa: UP047
    a: _ArrayJustND[_AnyNumericObjectT], b: _ArrayLike[_AnyNumericObjectT], /
) -> NDArray[_AnyNumericObjectT] | Any: ...
@overload  # (Nd T, ?d T) -> 0d|Nd T  (workaround)
def inner(  # noqa: UP047
    a: _ArrayLike[_AnyNumericObjectT], b: _ArrayJustND[_AnyNumericObjectT], /
) -> NDArray[_AnyNumericObjectT] | Any: ...
@overload  # (1d T, 1d T) -> 0d T
def inner(a: _ToArray1D[_AnyNumericT], b: _ToArray1D[_AnyNumericT], /) -> _AnyNumericT: ...  # noqa: UP047
@overload  # (1d object_, 1d _) -> 0d object
def inner(a: Array1D[np.object_], b: Array1D[np.object_] | _ToArray1D[_InnerScalar], /) -> Any: ...
@overload  # (1d _, 1d object_) -> 0d object
def inner(a: _ToArray1D[_InnerScalar], b: Array1D[np.object_], /) -> Any: ...
@overload  # (1d bool, 1d bool) -> bool_
def inner(a: Sequence[bool], b: Sequence[bool], /) -> np.bool: ...
@overload  # (1d ~int, 1d +int) -> int_
def inner(a: list[int], b: Sequence[int], /) -> np.int_: ...
@overload  # (1d +int, 1d ~int) -> int_
def inner(a: Sequence[int], b: list[int], /) -> np.int_: ...
@overload  # (1d ~float, 1d +float) -> float64
def inner(a: list[float], b: Sequence[float], /) -> np.float64: ...
@overload  # (1d +float, 1d ~float) -> float64
def inner(a: Sequence[float], b: list[float], /) -> np.float64: ...
@overload  # (1d ~complex, 1d +complex) -> complex128
def inner(a: list[complex], b: Sequence[complex], /) -> np.complex128: ...
@overload  # (1d +complex, 1d ~complex) -> complex128
def inner(a: Sequence[complex], b: list[complex], /) -> np.complex128: ...
@overload  # (1d T, 2d T) -> 1d T
def inner(  # noqa: UP047
    a: _ToArray1D[_AnyNumericObjectT], b: Array2D[_AnyNumericObjectT], /
) -> Array1D[_AnyNumericObjectT]: ...
@overload  # (2d T, 1d T) -> 1d T
def inner(  # noqa: UP047
    a: _ToArray2D[_AnyNumericObjectT], b: Array1D[_AnyNumericObjectT], /
) -> Array1D[_AnyNumericObjectT]: ...
@overload  # (2d T, 2d T) -> 2d T
def inner(  # noqa: UP047
    a: _ToArray2D[_AnyNumericObjectT], b: Array2D[_AnyNumericObjectT], /
) -> Array2D[_AnyNumericObjectT]: ...
@overload  # fallback
def inner(a: ArrayLike, b: ArrayLike, /) -> Any: ...

# keep in sync with `ma.core.dot`
@overload  # (?d _, Nd _) -> 0d|Nd _  (workaround)
def dot(a: _ArrayJustND[_DotScalar | np.object_], b: _ArrayLike[_DotScalar | np.object_], out: None = None) -> Any: ...
@overload  # (Nd _, ?d _) -> 0d|Nd _  (workaround)
def dot(a: _ArrayLike[_DotScalar | np.object_], b: _ArrayJustND[_DotScalar | np.object_], out: None = None) -> Any: ...
@overload  # (1d T, 1d T) -> 0d T
def dot(a: _ToArray1D[_AnyNumericT], b: _ToArray1D[_AnyNumericT], out: None = None) -> _AnyNumericT: ...  # noqa: UP047
@overload  # (1d object_, 1d _) -> 0d object
def dot(a: Array1D[np.object_], b: Array1D[np.object_] | _ToArray1D[_DotScalar], out: None = None) -> Any: ...
@overload  # (1d _, 1d object_) -> 0d object
def dot(a: _ToArray1D[_DotScalar], b: Array1D[np.object_], out: None = None) -> Any: ...
@overload  # (1d bool, 1d bool) -> bool_
def dot(a: Sequence[bool], b: Sequence[bool], out: None = None) -> np.bool: ...
@overload  # (1d ~int, 1d +int) -> int_
def dot(a: list[int], b: Sequence[int], out: None = None) -> np.int_: ...
@overload  # (1d +int, 1d ~int) -> int_
def dot(a: Sequence[int], b: list[int], out: None = None) -> np.int_: ...
@overload  # (1d ~float, 1d +float) -> float64
def dot(a: list[float], b: Sequence[float], out: None = None) -> np.float64: ...
@overload  # (1d +float, 1d ~float) -> float64
def dot(a: Sequence[float], b: list[float], out: None = None) -> np.float64: ...
@overload  # (1d ~complex, 1d +complex) -> complex128
def dot(a: list[complex], b: Sequence[complex], out: None = None) -> np.complex128: ...
@overload  # (1d +complex, 1d ~complex) -> complex128
def dot(a: Sequence[complex], b: list[complex], out: None = None) -> np.complex128: ...
@overload  # (1d T, 2d T) -> 1d T
def dot(  # noqa: UP047
    a: _ToArray1D[_AnyNumericObjectT], b: _ToArray2D[_AnyNumericObjectT], out: None = None
) -> Array1D[_AnyNumericObjectT]: ...
@overload  # (2d T, 1d T) -> 1d T
def dot(  # noqa: UP047
    a: _ToArray2D[_AnyNumericObjectT], b: _ToArray1D[_AnyNumericObjectT], out: None = None
) -> Array1D[_AnyNumericObjectT]: ...
@overload  # (2d T, 2d T) -> 2d T
def dot(  # noqa: UP047
    a: _ToArray2D[_AnyNumericObjectT], b: _ToArray2D[_AnyNumericObjectT], out: None = None
) -> Array2D[_AnyNumericObjectT]: ...
@overload  # (2d T, ?d T) -> >=1d T
def dot(  # noqa: UP047
    a: _ToArray2D[_AnyNumericObjectT], b: _ArrayLike[_AnyNumericObjectT], out: None = None
) -> NDArray[_AnyNumericObjectT]: ...
@overload  # (?d T, 2d T) -> >=1d T
def dot(  # noqa: UP047
    a: _ArrayLike[_AnyNumericObjectT], b: _ToArray2D[_AnyNumericObjectT], out: None = None
) -> NDArray[_AnyNumericObjectT]: ...
@overload
def dot(a: ArrayLike, b: ArrayLike, out: None = None) -> Incomplete: ...
@overload
def dot[OutT: np.ndarray](a: ArrayLike, b: ArrayLike, out: OutT) -> OutT: ...

# keep in sync with `ma.core.where` and the 1-arg overloads with `_core.fromnumeric.nonzero`
@overload  # ?d, None, None  (workaround)
def where(
    condition: _ArrayJustND[Any],
    x: None = None,
    y: None = None,
    /,
) -> tuple[Array1D[np.intp], ...]: ...
@overload  # 1d, None, None
def where(
    condition: _ToArray1D2[np.generic, np.generic | complex],
    x: None = None,
    y: None = None,
    /,
) -> tuple[Array1D[np.intp]]: ...
@overload  # 2d, None, None
def where(
    condition: _ToArray2D2[np.generic, np.generic | complex],
    x: None = None,
    y: None = None,
    /,
) -> tuple[Array1D[np.intp], Array1D[np.intp]]: ...
@overload  # 3d, None, None
def where(
    condition: _ToArray3D2[np.generic, np.generic | complex],
    x: None = None,
    y: None = None,
    /,
) -> tuple[Array1D[np.intp], Array1D[np.intp], Array1D[np.intp]]: ...
@overload  # Nd, None, None  (fallback)
def where(
    condition: _ArrayLike[Any] | Sequence[Any],
    x: None = None,
    y: None = None,
    /,
) -> tuple[Array1D[np.intp], ...]: ...
@overload  # ?d, ?d ~T, ?d ~T  (workaround)
def where(  # noqa: UP047
    condition: _ArrayJustND[Any],
    x: _ArrayLike[_AnyScalarT],
    y: _ArrayLike[_AnyScalarT],
    /,
) -> NDArray[_AnyScalarT]: ...
@overload  # Nd, Nd ~T, Nd ~T
def where(  # noqa: UP047
    condition: _Array[_AnyRankT, Any],
    x: _Array[_AnyRankT, _AnyScalarT],
    y: _Array[_AnyRankT, _AnyScalarT],
    /,
) -> _Array[_AnyRankT, _AnyScalarT]: ...
@overload  # ?d, ?d T, 0d ~f64  (workaround)
def where[ScalarT: np.inexact](
    condition: _ArrayJustND[Any],
    x: _SupportsArray[NDArray[ScalarT]],
    y: float,
    /,
) -> NDArray[ScalarT]: ...
@overload  # ?d, 0d ~f64, ?d T  (workaround)
def where[ScalarT: np.inexact](
    condition: _ArrayJustND[Any],
    x: float,
    y: _SupportsArray[NDArray[ScalarT]],
    /,
) -> NDArray[ScalarT]: ...
@overload  # Nd, Nd T, 0d ~f64
def where(  # noqa: UP047
    condition: _Array[_AnyRankT, Any],
    x: _Array[_AnyRankT, _InexactT],
    y: float,
    /,
) -> _Array[_AnyRankT, _InexactT]: ...
@overload  # Nd, 0d ~f64, Nd T
def where(  # noqa: UP047
    condition: _Array[_AnyRankT, Any],
    x: float,
    y: _Array[_AnyRankT, _InexactT],
    /,
) -> _Array[_AnyRankT, _InexactT]: ...
@overload  # ?d, ?d T, 0d ~i64  (workaround)
def where[ScalarT: np.integer](
    condition: _ArrayJustND[Any],
    x: _SupportsArray[NDArray[ScalarT]],
    y: int,
    /,
) -> NDArray[ScalarT]: ...
@overload  # ?d, 0d ~i64, ?d T  (workaround)
def where[ScalarT: np.integer](
    condition: _ArrayJustND[Any],
    x: int,
    y: _SupportsArray[NDArray[ScalarT]],
    /,
) -> NDArray[ScalarT]: ...
@overload  # Nd, Nd T, 0d ~i64
def where(  # noqa: UP047
    condition: _Array[_AnyRankT, Any],
    x: _Array[_AnyRankT, _IntegerT],
    y: int,
    /,
) -> _Array[_AnyRankT, _IntegerT]: ...
@overload  # Nd, 0d ~i64, Nd T
def where(  # noqa: UP047
    condition: _Array[_AnyRankT, Any],
    x: int,
    y: _Array[_AnyRankT, _IntegerT],
    /,
) -> _Array[_AnyRankT, _IntegerT]: ...
@overload  # Nd, 0d bool, 0d bool
def where[ShapeT: _Shape](
    condition: _Array[ShapeT, Any],
    x: bool,
    y: bool,
    /,
) -> _Array[ShapeT, np.bool]: ...
@overload  # Nd, 0d ~i64, 0d ~i64
def where[ShapeT: _Shape](
    condition: _Array[ShapeT, Any],
    x: int,
    y: int,
    /,
) -> _Array[ShapeT, np.int_] | Any: ...  # `| Any` because of overlap
@overload  # Nd, 0d ~f64, 0d ~f64
def where[ShapeT: _Shape](
    condition: _Array[ShapeT, Any],
    x: float,
    y: float,
    /,
) -> _Array[ShapeT, np.float64] | Any: ...  # `| Any` because of overlap
@overload  # Nd, ?d ~f64, ?d +f64
def where(
    condition: ArrayLike,
    x: _ArrayLike[np.float64],
    y: _ArrayLikeFloat64_co,
    /,
) -> NDArray[np.float64]: ...
@overload  # ?d, ?d +f64, ?d ~f64
def where(
    condition: ArrayLike,
    x: _ArrayLikeFloat64_co,
    y: _ArrayLike[np.float64],
    /,
) -> NDArray[np.float64]: ...
@overload  # ?d, ?d ~c128, ?d +c128
def where(
    condition: ArrayLike,
    x: _ArrayLike[np.complex128],
    y: _ArrayLikeComplex128_co,
    /,
) -> NDArray[np.complex128]: ...
@overload  # ?d, ?d +c128, ?d ~c128
def where(
    condition: ArrayLike,
    x: _ArrayLikeComplex128_co,
    y: _ArrayLike[np.complex128],
    /,
) -> NDArray[np.complex128]: ...
@overload  # ?d, ?d ~T, ?d ~T
def where(  # noqa: UP047
    condition: ArrayLike,
    x: _ArrayLike[_AnyScalarT],
    y: _ArrayLike[_AnyScalarT],
    /,
) -> NDArray[_AnyScalarT]: ...
@overload  # fallback
def where(condition: ArrayLike, x: ArrayLike, y: ArrayLike, /) -> NDArray[Any]: ...

#
@overload  # ?d  (workaround)
def lexsort(keys: _ArrayJustND[Any] | Sequence[_ArrayJustND[Any]], axis: SupportsIndex = -1) -> NDArray[intp]: ...
@overload  # 1d
def lexsort(keys: _Keys1D, axis: SupportsIndex = -1) -> intp: ...
@overload  # 2d
def lexsort(keys: _Keys2D, axis: SupportsIndex = -1) -> Array1D[intp]: ...
@overload  # 3d
def lexsort(keys: Array3D[Any] | Sequence[_Keys2D], axis: SupportsIndex = -1) -> Array2D[intp]: ...
@overload  # ?d  (fallback)
def lexsort(keys: ArrayLike, axis: SupportsIndex = -1) -> NDArray[intp] | Any: ...

#
def can_cast(from_: ArrayLike | DTypeLike, to: DTypeLike, casting: _CastingKind = "safe") -> bool: ...

def min_scalar_type(a: ArrayLike, /) -> dtype: ...
def result_type(*arrays_and_dtypes: ArrayLike | DTypeLike | None) -> dtype: ...

#
@overload  # T, T
def vdot(a: _ArrayLike[_AnyNumericT], b: _ArrayLike[_AnyNumericT], /) -> _AnyNumericT: ...  # noqa: UP047
@overload  # ~O, _
def vdot(a: _ArrayLikeObject_co, b: object, /) -> Any: ...
@overload  # _, ~O
def vdot(a: object, b: _ArrayLikeObject_co, /) -> Any: ...
@overload  # bool, bool
def vdot(a: _NestedList[bool], b: _NestedSequence[bool], /) -> np.bool: ...
@overload  # ~int, +int
def vdot(a: _NestedList[int], b: _NestedSequence[int], /) -> np.int_: ...
@overload  # ~float, +float
def vdot(a: _NestedList[float], b: _NestedSequence[float], /) -> np.float64: ...
@overload  # ~complex, +complex
def vdot(a: _NestedList[complex], b: _NestedSequence[complex], /) -> np.complex128: ...
@overload  # fallback
def vdot(a: _ArrayLikeComplex_co | _ArrayLikeTD64_co, b: _ArrayLikeComplex_co | _ArrayLikeTD64_co, /) -> Any: ...

#
@overload
def bincount(x: _ArrayLikeInt_co, /, weights: None = None, minlength: SupportsIndex = 0) -> Array1D[intp]: ...
@overload
def bincount(x: _ArrayLikeInt_co, /, weights: _ArrayLikeFloat_co, minlength: SupportsIndex = 0) -> Array1D[np.float64]: ...

#
def copyto(dst: ndarray, src: ArrayLike, casting: _CastingKind = "same_kind", where: object = True) -> None: ...
def putmask(a: ndarray, /, mask: _ArrayLikeBool_co, values: ArrayLike) -> None: ...

#
@overload  # >=1d, axis=<given>
def packbits[ShapeT: _AtLeast1D](
    a: _Array[ShapeT, np.integer | np.bool],
    /,
    axis: SupportsIndex,
    bitorder: _BitOrder = "big",
) -> _Array[ShapeT, np.uint8]: ...
@overload  # ?d, axis=None (default)
def packbits(a: _ArrayLikeInt_co, /, axis: None = None, bitorder: _BitOrder = "big") -> Array1D[np.uint8]: ...
@overload  # ?d, axis=<given>
def packbits(a: _ArrayLikeInt_co, /, axis: SupportsIndex, bitorder: _BitOrder = "big") -> NDArray[np.uint8]: ...

#
@overload  # >=1d, axis=<given>
def unpackbits[ShapeT: _AtLeast1D](
    a: _Array[ShapeT, np.uint8],
    /,
    axis: SupportsIndex,
    count: SupportsIndex | None = None,
    bitorder: _BitOrder = "big",
) -> _Array[ShapeT, np.uint8]: ...
@overload  # ?d, axis=None (default)
def unpackbits(
    a: _ArrayLike[np.uint8],
    /,
    axis: None = None,
    count: SupportsIndex | None = None,
    bitorder: _BitOrder = "big",
) -> Array1D[np.uint8]: ...
@overload  # ?d, axis=<given>
def unpackbits(
    a: _ArrayLike[np.uint8],
    /,
    axis: SupportsIndex,
    count: SupportsIndex | None = None,
    bitorder: _BitOrder = "big",
) -> NDArray[np.uint8]: ...

# any two python objects will be accepted, not just `ndarray`s
def shares_memory(a: object, b: object, /, max_work: int | None = -1) -> bool: ...
def may_share_memory(a: object, b: object, /, max_work: int | None = 0) -> bool: ...

# NOTE: The strange overload order (2d, 3d, then 1d) is a necessary workaround for
# pyright and mypy, which are sensitive to the order of these _disjoint_ overloads.
# NOTE: We need to special-case `bytes` because it's a subtype of `Sequence[int]`,
# resulting in overlap that makes shape-typing (nested) `bytes` sequences unsound.
# NOTE: keep in sync with `array` (modulo `subok`)
@overload  # ?d Any  (workaround)
def asarray(
    a: Sequence[Never],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d bool
def asarray(
    a: Sequence[list[bool]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.bool]: ...
@overload  # 2d ~int
def asarray(
    a: Sequence[list[int]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.int_]: ...
@overload  # 2d ~float
def asarray(
    a: Sequence[list[float]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.float64]: ...
@overload  # 2d ~complex
def asarray(
    a: Sequence[list[complex]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.complex128]: ...
@overload  # 3d bool
def asarray(
    a: Sequence[Sequence[list[bool]]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.bool]: ...
@overload  # 3d ~int
def asarray(
    a: Sequence[Sequence[list[int]]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.int_]: ...
@overload  # 3d ~float
def asarray(
    a: Sequence[Sequence[list[float]]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.float64]: ...
@overload  # 3d ~complex
def asarray(
    a: Sequence[Sequence[list[complex]]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.complex128]: ...
@overload  # 1d bool
def asarray(
    a: list[bool],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # 1d ~int
def asarray(
    a: list[int],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.int_]: ...
@overload  # 1d ~float
def asarray(
    a: list[float],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64]: ...
@overload  # 1d ~complex
def asarray(
    a: list[complex],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.complex128]: ...
@overload  # ndarray (known shape and dtype)
def asarray[ShapeT: _Shape, DTypeT: np.dtype](
    a: np.ndarray[ShapeT, DTypeT],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload  # ndarray, dtype=<known> (but not `object_`)
def asarray[ShapeT: _Shape, ScalarT: _ScalarNotObject](
    a: np.ndarray[ShapeT],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
@overload  # array-like (known shape and sctype)
def asarray[ShapeT: _Shape, DTypeT: np.dtype](
    a: _SupportsArray[np.ndarray[ShapeT, DTypeT]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, DTypeT]: ...
@overload  # [?d T]  (workaround)
def asarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_JustND, DTypeT]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_AnyShape, DTypeT]: ...
@overload  # [1d T]
def asarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_1D, DTypeT]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_2D, DTypeT]: ...
@overload  # [2d T]
def asarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_2D, DTypeT]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_3D, DTypeT]: ...
@overload  # known array-like (unknown shape)
def asarray[ScalarT: np.generic](
    a: _ArrayLike[ScalarT],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d bool
def asarray(
    a: bool,
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.bool]: ...
@overload  # 0d ~int  (overlaps with bool)
def asarray(
    a: int,
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.int_ | Any]: ...
@overload  # 0d ~float  (overlaps with int)
def asarray(
    a: float,
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.float64 | Any]: ...
@overload  # 0d ~complex  (overlaps with float)
def asarray(
    a: complex,
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.complex128 | Any]: ...
@overload  # 0d T, dtype=object_[T]
def asarray[ItemT](
    a: np.generic[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.object_[ItemT]]: ...
@overload  # Nd T, dtype=object_[T]
def asarray[ShapeT: _Shape, ItemT](
    a: np.ndarray[ShapeT, np.dtype[np.generic[ItemT]]],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, np.dtype[np.object_[ItemT]]]: ...
@overload  # 0d T, dtype=object_[T]
def asarray[ItemT: _ObjItemT](
    a: ItemT,
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.object_[ItemT]]: ...
@overload  # 1d T, dtype=object_[T]
def asarray[ItemT: _ObjItemT](
    a: list[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # ?d T, dtype=object_[T]
def asarray[ItemT: _ObjItemT](
    a: _NestedSequence[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.object_[ItemT | Any]]: ...  # `| Any` because it might be ragged
@overload  # 1d tuple, dtype=void
def asarray(
    a: list[tuple[Any, ...]],
    dtype: _DTypeLike[np.void] | list[Any] | _DTypeDict,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.void]: ...
@overload  # ?d, dtype=void
def asarray(
    a: object,
    dtype: list[Any] | _DTypeDict,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.void]: ...
@overload  # Nd, dtype=<unknown>
def asarray[ShapeT: _Shape](
    a: np.ndarray[ShapeT],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT]: ...
@overload  # 0d, dtype=<known>
def asarray[ScalarT: _ScalarNotObject](
    a: complex | str | np.generic,
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[ScalarT]: ...
@overload  # 0d ~bytes, dtype=<known>
def asarray[ScalarT: _ScalarNotObject](
    a: bytes,
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 1d, dtype=<known>
def asarray[ScalarT: _ScalarNotObject](
    a: Sequence[complex | np.generic],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # ?d ~bytes, dtype=<known>
def asarray[ScalarT: _ScalarNotObject](
    a: Sequence[bytes | Sequence[bytes]],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 2d, dtype=<known>
def asarray[ScalarT: _ScalarNotObject](
    a: Sequence[Sequence[complex | np.generic]],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[ScalarT]: ...
@overload  # 3d, dtype=<known>
def asarray[ScalarT: _ScalarNotObject](
    a: Sequence[Sequence[Sequence[complex | np.generic]]],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[ScalarT]: ...
@overload  # ?, dtype=<known>
def asarray[ScalarT: np.generic](
    a: object,
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d, dtype=<unknown>
def asarray(
    a: complex | str | np.generic,
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[Any]: ...
@overload  # 0d ~bytes, dtype=<unknown>
def asarray(
    a: bytes,
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 1d, dtype=<unknown>
def asarray(
    a: Sequence[complex | np.generic],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...
@overload  # ?d ~bytes, dtype=<unknown>
def asarray(
    a: Sequence[bytes | Sequence[bytes]],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d, dtype=<unknown>
def asarray(
    a: Sequence[Sequence[complex | np.generic]],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[Any]: ...
@overload  # 3d, dtype=<unknown>
def asarray(
    a: Sequence[Sequence[Sequence[complex | np.generic]]],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[Any]: ...
@overload  # fallback
def asarray(
    a: object,
    dtype: DTypeLike | None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...

# keep in sync with `asarray` (modulo the 2 `ArrayT` overloads)
@overload  # ?d Any  (workaround)
def asanyarray(
    a: Sequence[Never],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d bool
def asanyarray(
    a: Sequence[list[bool]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.bool]: ...
@overload  # 2d ~int
def asanyarray(
    a: Sequence[list[int]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.int_]: ...
@overload  # 2d ~float
def asanyarray(
    a: Sequence[list[float]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.float64]: ...
@overload  # 2d ~complex
def asanyarray(
    a: Sequence[list[complex]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.complex128]: ...
@overload  # 3d bool
def asanyarray(
    a: Sequence[Sequence[list[bool]]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.bool]: ...
@overload  # 3d ~int
def asanyarray(
    a: Sequence[Sequence[list[int]]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.int_]: ...
@overload  # 3d ~float
def asanyarray(
    a: Sequence[Sequence[list[float]]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.float64]: ...
@overload  # 3d ~complex
def asanyarray(
    a: Sequence[Sequence[list[complex]]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.complex128]: ...
@overload  # 1d bool
def asanyarray(
    a: list[bool],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # 1d ~int
def asanyarray(
    a: list[int],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.int_]: ...
@overload  # 1d ~float
def asanyarray(
    a: list[float],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64]: ...
@overload  # 1d ~complex
def asanyarray(
    a: list[complex],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.complex128]: ...
@overload  # ndarray (known shape and dtype)
def asanyarray[ArrayT: np.ndarray](
    a: ArrayT,
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> ArrayT: ...
@overload  # ndarray, dtype=<known> (but not `object_`)
def asanyarray[ShapeT: _Shape, ScalarT: _ScalarNotObject](
    a: np.ndarray[ShapeT],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...
@overload  # array-like (known shape and sctype)
def asanyarray[ArrayT: np.ndarray](
    a: _SupportsArray[ArrayT],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> ArrayT: ...
@overload  # [?d T]  (workaround)
def asanyarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_JustND, DTypeT]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_AnyShape, DTypeT]: ...
@overload  # [1d T]
def asanyarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_1D, DTypeT]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_2D, DTypeT]: ...
@overload  # [2d T]
def asanyarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_2D, DTypeT]],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_3D, DTypeT]: ...
@overload  # known array-like (unknown shape)
def asanyarray[ScalarT: np.generic](
    a: _ArrayLike[ScalarT],
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d bool
def asanyarray(
    a: bool,
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.bool]: ...
@overload  # 0d ~int  (overlaps with bool)
def asanyarray(
    a: int,
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.int_ | Any]: ...
@overload  # 0d ~float  (overlaps with int)
def asanyarray(
    a: float,
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.float64 | Any]: ...
@overload  # 0d ~complex  (overlaps with float)
def asanyarray(
    a: complex,
    dtype: None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.complex128 | Any]: ...
@overload  # 0d T, dtype=object_[T]
def asanyarray[ItemT](
    a: np.generic[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.object_[ItemT]]: ...
@overload  # Nd T, dtype=object_[T]
def asanyarray[ShapeT: _Shape, ItemT](
    a: np.ndarray[ShapeT, np.dtype[np.generic[ItemT]]],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT, np.dtype[np.object_[ItemT]]]: ...
@overload  # 0d T, dtype=object_[T]
def asanyarray[ItemT: _ObjItemT](
    a: ItemT,
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[np.object_[ItemT]]: ...
@overload  # 1d T, dtype=object_[T]
def asanyarray[ItemT: _ObjItemT](
    a: list[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # ?d T, dtype=object_[T]
def asanyarray[ItemT: _ObjItemT](
    a: _NestedSequence[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.object_[ItemT | Any]]: ...  # `| Any` because it might be ragged
@overload  # 1d tuple, dtype=void
def asanyarray(
    a: list[tuple[Any, ...]],
    dtype: _DTypeLike[np.void] | list[Any] | _DTypeDict,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.void]: ...
@overload  # ?d, dtype=void
def asanyarray(
    a: object,
    dtype: list[Any] | _DTypeDict,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.void]: ...
@overload  # Nd, dtype=<unknown>
def asanyarray[ShapeT: _Shape](
    a: np.ndarray[ShapeT],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[ShapeT]: ...
@overload  # 0d, dtype=<known>
def asanyarray[ScalarT: _ScalarNotObject](
    a: complex | str | np.generic,
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[ScalarT]: ...
@overload  # 0d ~bytes, dtype=<known>
def asanyarray[ScalarT: _ScalarNotObject](
    a: bytes,
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 1d, dtype=<known>
def asanyarray[ScalarT: _ScalarNotObject](
    a: Sequence[complex | np.generic],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # ?d ~bytes, dtype=<known>
def asanyarray[ScalarT: _ScalarNotObject](
    a: Sequence[bytes | Sequence[bytes]],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 2d, dtype=<known>
def asanyarray[ScalarT: _ScalarNotObject](
    a: Sequence[Sequence[complex | np.generic]],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[ScalarT]: ...
@overload  # 3d, dtype=<known>
def asanyarray[ScalarT: _ScalarNotObject](
    a: Sequence[Sequence[Sequence[complex | np.generic]]],
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[ScalarT]: ...
@overload  # ?, dtype=<known>
def asanyarray[ScalarT: np.generic](
    a: object,
    dtype: _DTypeLike[ScalarT],
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d, dtype=<unknown>
def asanyarray(
    a: complex | str | np.generic,
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array0D[Any]: ...
@overload  # 0d ~bytes, dtype=<unknown>
def asanyarray(
    a: bytes,
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 1d, dtype=<unknown>
def asanyarray(
    a: Sequence[complex | np.generic],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...
@overload  # ?d ~bytes, dtype=<unknown>
def asanyarray(
    a: Sequence[bytes | Sequence[bytes]],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d, dtype=<unknown>
def asanyarray(
    a: Sequence[Sequence[complex | np.generic]],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[Any]: ...
@overload  # 3d, dtype=<unknown>
def asanyarray(
    a: Sequence[Sequence[Sequence[complex | np.generic]]],
    dtype: DTypeLike,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[Any]: ...
@overload  # fallback
def asanyarray(
    a: object,
    dtype: DTypeLike | None = None,
    order: _OrderKACF = None,
    *,
    device: L["cpu"] | None = None,
    copy: bool | None = None,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...

# keep in sync with `asfortranarray` and `asarray` (modulo the 4 0d overloads)
@overload  # ?d Any  (workaround)
def ascontiguousarray(
    a: Sequence[Never],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d bool
def ascontiguousarray(
    a: Sequence[list[bool]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.bool]: ...
@overload  # 2d ~int
def ascontiguousarray(
    a: Sequence[list[int]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.int_]: ...
@overload  # 2d ~float
def ascontiguousarray(
    a: Sequence[list[float]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.float64]: ...
@overload  # 2d ~complex
def ascontiguousarray(
    a: Sequence[list[complex]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.complex128]: ...
@overload  # 3d bool
def ascontiguousarray(
    a: Sequence[Sequence[list[bool]]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.bool]: ...
@overload  # 3d ~int
def ascontiguousarray(
    a: Sequence[Sequence[list[int]]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.int_]: ...
@overload  # 3d ~float
def ascontiguousarray(
    a: Sequence[Sequence[list[float]]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.float64]: ...
@overload  # 3d ~complex
def ascontiguousarray(
    a: Sequence[Sequence[list[complex]]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.complex128]: ...
@overload  # 1d bool
def ascontiguousarray(
    a: list[bool],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # 1d ~int
def ascontiguousarray(
    a: list[int],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.int_]: ...
@overload  # 1d ~float
def ascontiguousarray(
    a: list[float],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64]: ...
@overload  # 1d ~complex
def ascontiguousarray(
    a: list[complex],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.complex128]: ...
@overload  # Nd
def ascontiguousarray[ShapeT: _AtLeast1D, DTypeT: np.dtype](
    a: ndarray[ShapeT, DTypeT],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT, DTypeT]: ...
@overload  # Nd, dtype=<known>
def ascontiguousarray[ShapeT: _AtLeast1D, ScalarT: _ScalarNotObject](
    a: ndarray[ShapeT],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT, dtype[ScalarT]]: ...
@overload  # 0d
def ascontiguousarray[DTypeT: np.dtype](
    a: ndarray[tuple[()], DTypeT],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[tuple[int], DTypeT]: ...
@overload  # 0d, dtype=<known>
def ascontiguousarray[ScalarT: _ScalarNotObject](
    a: ndarray[tuple[()]],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 0d T
def ascontiguousarray[ScalarT: np.generic](
    a: ScalarT,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # [?d T]  (workaround)
def ascontiguousarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_JustND, DTypeT]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_AnyShape, DTypeT]: ...
@overload  # [1d T]
def ascontiguousarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_1D, DTypeT]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_2D, DTypeT]: ...
@overload  # [2d T]
def ascontiguousarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_2D, DTypeT]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_3D, DTypeT]: ...
@overload  # Nd T
def ascontiguousarray[ScalarT: np.generic](
    a: _ArrayLike[ScalarT],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d bool
def ascontiguousarray(
    a: bool,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # 0d ~int  (overlaps with bool)
def ascontiguousarray(
    a: int,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.int_ | Any]: ...
@overload  # 0d ~float  (overlaps with int)
def ascontiguousarray(
    a: float,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64 | Any]: ...
@overload  # 0d ~complex  (overlaps with float)
def ascontiguousarray(
    a: complex,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.complex128 | Any]: ...
@overload  # 0d T, dtype=object_[T]
def ascontiguousarray[ItemT](
    a: np.generic[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # Nd T, dtype=object_[T]
def ascontiguousarray[ShapeT: _AtLeast1D, ItemT](
    a: ndarray[ShapeT, dtype[np.generic[ItemT]]],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT, dtype[np.object_[ItemT]]]: ...
@overload  # 0d T, dtype=object_[T]
def ascontiguousarray[ItemT](
    a: ndarray[tuple[()], dtype[np.generic[ItemT]]],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # 0d T, dtype=object_[T]
def ascontiguousarray[ItemT: _ObjItemT](
    a: ItemT,
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # 1d T, dtype=object_[T]
def ascontiguousarray[ItemT: _ObjItemT](
    a: list[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # ?d T, dtype=object_[T]
def ascontiguousarray[ItemT: _ObjItemT](
    a: _NestedSequence[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.object_[ItemT | Any]]: ...  # `| Any` because it might be ragged
@overload  # 1d tuple, dtype=void
def ascontiguousarray(
    a: list[tuple[Any, ...]],
    dtype: _DTypeLike[np.void] | list[Any] | _DTypeDict,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.void]: ...
@overload  # ?d, dtype=void
def ascontiguousarray(
    a: object,
    dtype: list[Any] | _DTypeDict,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.void]: ...
@overload  # Nd, dtype=<unknown>
def ascontiguousarray[ShapeT: _AtLeast1D](
    a: ndarray[ShapeT],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT]: ...
@overload  # 0d, dtype=<unknown>
def ascontiguousarray(
    a: ndarray[tuple[()]],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...
@overload  # 0d, dtype=<known>
def ascontiguousarray[ScalarT: _ScalarNotObject](
    a: complex | str | np.generic,
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 1d, dtype=<known>
def ascontiguousarray[ScalarT: _ScalarNotObject](
    a: Sequence[complex | np.generic],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # ?d ~bytes, dtype=<known>
def ascontiguousarray[ScalarT: _ScalarNotObject](
    a: Sequence[bytes | Sequence[bytes]],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 2d, dtype=<known>
def ascontiguousarray[ScalarT: _ScalarNotObject](
    a: Sequence[Sequence[complex | np.generic]],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[ScalarT]: ...
@overload  # 3d, dtype=<known>
def ascontiguousarray[ScalarT: _ScalarNotObject](
    a: Sequence[Sequence[Sequence[complex | np.generic]]],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[ScalarT]: ...
@overload  # ?, dtype=<known>
def ascontiguousarray[ScalarT: np.generic](
    a: object,
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d, dtype=<unknown>
def ascontiguousarray(
    a: complex | str | np.generic,
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...
@overload  # 1d, dtype=<unknown>
def ascontiguousarray(
    a: Sequence[complex | np.generic],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...
@overload  # ?d ~bytes, dtype=<unknown>
def ascontiguousarray(
    a: Sequence[bytes | Sequence[bytes]],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d, dtype=<unknown>
def ascontiguousarray(
    a: Sequence[Sequence[complex | np.generic]],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[Any]: ...
@overload  # 3d, dtype=<unknown>
def ascontiguousarray(
    a: Sequence[Sequence[Sequence[complex | np.generic]]],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[Any]: ...
@overload  # fallback
def ascontiguousarray(
    a: object,
    dtype: DTypeLike | None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...

# keep in sync with `ascontiguousarray` and `asarray` (modulo the 4 0d overloads)
@overload  # ?d Any  (workaround)
def asfortranarray(
    a: Sequence[Never],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d bool
def asfortranarray(
    a: Sequence[list[bool]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.bool]: ...
@overload  # 2d ~int
def asfortranarray(
    a: Sequence[list[int]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.int_]: ...
@overload  # 2d ~float
def asfortranarray(
    a: Sequence[list[float]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.float64]: ...
@overload  # 2d ~complex
def asfortranarray(
    a: Sequence[list[complex]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[np.complex128]: ...
@overload  # 3d bool
def asfortranarray(
    a: Sequence[Sequence[list[bool]]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.bool]: ...
@overload  # 3d ~int
def asfortranarray(
    a: Sequence[Sequence[list[int]]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.int_]: ...
@overload  # 3d ~float
def asfortranarray(
    a: Sequence[Sequence[list[float]]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.float64]: ...
@overload  # 3d ~complex
def asfortranarray(
    a: Sequence[Sequence[list[complex]]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[np.complex128]: ...
@overload  # 1d bool
def asfortranarray(
    a: list[bool],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # 1d ~int
def asfortranarray(
    a: list[int],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.int_]: ...
@overload  # 1d ~float
def asfortranarray(
    a: list[float],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64]: ...
@overload  # 1d ~complex
def asfortranarray(
    a: list[complex],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.complex128]: ...
@overload  # Nd
def asfortranarray[ShapeT: _AtLeast1D, DTypeT: np.dtype](
    a: ndarray[ShapeT, DTypeT],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT, DTypeT]: ...
@overload  # Nd, dtype=<known>
def asfortranarray[ShapeT: _AtLeast1D, ScalarT: _ScalarNotObject](
    a: ndarray[ShapeT],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT, dtype[ScalarT]]: ...
@overload  # 0d
def asfortranarray[DTypeT: np.dtype](
    a: ndarray[tuple[()], DTypeT],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[tuple[int], DTypeT]: ...
@overload  # 0d, dtype=<known>
def asfortranarray[ScalarT: _ScalarNotObject](
    a: ndarray[tuple[()]],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 0d T
def asfortranarray[ScalarT: np.generic](
    a: ScalarT,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # [?d T]  (workaround)
def asfortranarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_JustND, DTypeT]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_AnyShape, DTypeT]: ...
@overload  # [1d T]
def asfortranarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_1D, DTypeT]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_2D, DTypeT]: ...
@overload  # [2d T]
def asfortranarray[DTypeT: np.dtype](
    a: Sequence[np.ndarray[_2D, DTypeT]],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> np.ndarray[_3D, DTypeT]: ...
@overload  # Nd T
def asfortranarray[ScalarT: np.generic](
    a: _ArrayLike[ScalarT],
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d bool
def asfortranarray(
    a: bool,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # 0d ~int  (overlaps with bool)
def asfortranarray(
    a: int,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.int_ | Any]: ...
@overload  # 0d ~float  (overlaps with int)
def asfortranarray(
    a: float,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64 | Any]: ...
@overload  # 0d ~complex  (overlaps with float)
def asfortranarray(
    a: complex,
    dtype: None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.complex128 | Any]: ...
@overload  # 0d T, dtype=object_[T]
def asfortranarray[ItemT](
    a: np.generic[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # Nd T, dtype=object_[T]
def asfortranarray[ShapeT: _AtLeast1D, ItemT](
    a: ndarray[ShapeT, dtype[np.generic[ItemT]]],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT, dtype[np.object_[ItemT]]]: ...
@overload  # 0d T, dtype=object_[T]
def asfortranarray[ItemT](
    a: ndarray[tuple[()], dtype[np.generic[ItemT]]],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # 0d T, dtype=object_[T]
def asfortranarray[ItemT: _ObjItemT](
    a: ItemT,
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # 1d T, dtype=object_[T]
def asfortranarray[ItemT: _ObjItemT](
    a: list[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.object_[ItemT]]: ...
@overload  # ?d T, dtype=object_[T]
def asfortranarray[ItemT: _ObjItemT](
    a: _NestedSequence[ItemT],
    dtype: _DTypeLike[np.object_] | _ObjectCodes,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.object_[ItemT | Any]]: ...  # `| Any` because it might be ragged
@overload  # 1d tuple, dtype=void
def asfortranarray(
    a: list[tuple[Any, ...]],
    dtype: _DTypeLike[np.void] | list[Any] | _DTypeDict,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.void]: ...
@overload  # ?d, dtype=void
def asfortranarray(
    a: object,
    dtype: list[Any] | _DTypeDict,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[np.void]: ...
@overload  # Nd, dtype=<unknown>
def asfortranarray[ShapeT: _AtLeast1D](
    a: ndarray[ShapeT],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> ndarray[ShapeT]: ...
@overload  # 0d, dtype=<unknown>
def asfortranarray(
    a: ndarray[tuple[()]],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...
@overload  # 0d, dtype=<known>
def asfortranarray[ScalarT: _ScalarNotObject](
    a: complex | str | np.generic,
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # 1d, dtype=<known>
def asfortranarray[ScalarT: _ScalarNotObject](
    a: Sequence[complex | np.generic],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # ?d ~bytes, dtype=<known>
def asfortranarray[ScalarT: _ScalarNotObject](
    a: Sequence[bytes | Sequence[bytes]],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 2d, dtype=<known>
def asfortranarray[ScalarT: _ScalarNotObject](
    a: Sequence[Sequence[complex | np.generic]],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[ScalarT]: ...
@overload  # 3d, dtype=<known>
def asfortranarray[ScalarT: _ScalarNotObject](
    a: Sequence[Sequence[Sequence[complex | np.generic]]],
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[ScalarT]: ...
@overload  # ?, dtype=<known>
def asfortranarray[ScalarT: np.generic](
    a: object,
    dtype: _DTypeLike[ScalarT],
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[ScalarT]: ...
@overload  # 0d, dtype=<unknown>
def asfortranarray(
    a: complex | str | np.generic,
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...
@overload  # 1d, dtype=<unknown>
def asfortranarray(
    a: Sequence[complex | np.generic],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...
@overload  # ?d ~bytes, dtype=<unknown>
def asfortranarray(
    a: Sequence[bytes | Sequence[bytes]],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...
@overload  # 2d, dtype=<unknown>
def asfortranarray(
    a: Sequence[Sequence[complex | np.generic]],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array2D[Any]: ...
@overload  # 3d, dtype=<unknown>
def asfortranarray(
    a: Sequence[Sequence[Sequence[complex | np.generic]]],
    dtype: DTypeLike,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array3D[Any]: ...
@overload  # fallback
def asfortranarray(
    a: object,
    dtype: DTypeLike | None = None,
    *,
    like: _SupportsArrayFunc | None = None,
) -> NDArray[Any]: ...

#
def issubdtype(arg1: DTypeLike | None, arg2: DTypeLike | None) -> bool: ...
def promote_types(__type1: DTypeLike, __type2: DTypeLike) -> dtype: ...

# `sep` is a de facto mandatory argument, as its default value is deprecated
@overload
def fromstring(
    string: str | bytes,
    dtype: None = None,
    count: SupportsIndex = -1,
    *,
    sep: str,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[float64]: ...
@overload
def fromstring[ScalarT: np.generic](
    string: str | bytes,
    dtype: _DTypeLike[ScalarT],
    count: SupportsIndex = -1,
    *,
    sep: str,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload
def fromstring(
    string: str | bytes,
    dtype: DTypeLike | None = None,
    count: SupportsIndex = -1,
    *,
    sep: str,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...

#
@overload
def frompyfunc[ReturnT](
    func: Callable[[Any], ReturnT], /,
    nin: L[1],
    nout: L[1],
    *,
    identity: None = None,
) -> _PyFunc_Nin1_Nout1[ReturnT, None]: ...
@overload
def frompyfunc[ReturnT, IdentityT](
    func: Callable[[Any], ReturnT], /,
    nin: L[1],
    nout: L[1],
    *,
    identity: IdentityT,
) -> _PyFunc_Nin1_Nout1[ReturnT, IdentityT]: ...
@overload
def frompyfunc[ReturnT](
    func: Callable[[Any, Any], ReturnT], /,
    nin: L[2],
    nout: L[1],
    *,
    identity: None = None,
) -> _PyFunc_Nin2_Nout1[ReturnT, None]: ...
@overload
def frompyfunc[ReturnT, IdentityT](
    func: Callable[[Any, Any], ReturnT], /,
    nin: L[2],
    nout: L[1],
    *,
    identity: IdentityT,
) -> _PyFunc_Nin2_Nout1[ReturnT, IdentityT]: ...
@overload
def frompyfunc[ReturnT](
    func: Callable[Concatenate[Any, Any, Any, ...], ReturnT] | Callable[[Any, Any, Any], ReturnT], /,
    nin: int,
    nout: L[1],
    *,
    identity: None = None,
) -> _PyFunc_Nin3P_Nout1[ReturnT, None]: ...
@overload
def frompyfunc[ReturnT, IdentityT](
    func: Callable[Concatenate[Any, Any, Any, ...], ReturnT] | Callable[[Any, Any, Any], ReturnT], /,
    nin: int,
    nout: L[1],
    *,
    identity: IdentityT,
) -> _PyFunc_Nin3P_Nout1[ReturnT, IdentityT]: ...
@overload
def frompyfunc[ReturnT](
    func: Callable[..., _2PTuple[ReturnT]], /,
    nin: int,
    nout: int,
    *,
    identity: None = None,
) -> _PyFunc_Nin1P_Nout2P[ReturnT, None]: ...
@overload
def frompyfunc[ReturnT, IdentityT](
    func: Callable[..., _2PTuple[ReturnT]], /,
    nin: int,
    nout: int,
    *,
    identity: IdentityT,
) -> _PyFunc_Nin1P_Nout2P[ReturnT, IdentityT]: ...
@overload
def frompyfunc(
    func: Callable[..., Any], /,
    nin: SupportsIndex,
    nout: SupportsIndex,
    *,
    identity: object | None = ...,
) -> ufunc: ...

@overload
def fromfile(
    file: StrOrBytesPath | _SupportsFileMethods,
    dtype: None = None,
    count: SupportsIndex = ...,
    sep: str = ...,
    offset: SupportsIndex = ...,
    *,
    like: _SupportsArrayFunc | None = ...,
) -> Array1D[float64]: ...
@overload
def fromfile[ScalarT: np.generic](
    file: StrOrBytesPath | _SupportsFileMethods,
    dtype: _DTypeLike[ScalarT],
    count: SupportsIndex = ...,
    sep: str = ...,
    offset: SupportsIndex = ...,
    *,
    like: _SupportsArrayFunc | None = ...,
) -> Array1D[ScalarT]: ...
@overload
def fromfile(
    file: StrOrBytesPath | _SupportsFileMethods,
    dtype: DTypeLike | None = ...,
    count: SupportsIndex = ...,
    sep: str = ...,
    offset: SupportsIndex = ...,
    *,
    like: _SupportsArrayFunc | None = ...,
) -> Array1D[Any]: ...

#
@overload  # dtype=<known>
def fromiter[ScalarT: np.generic](
    iter: Iterable[object],
    dtype: _DTypeLike[ScalarT],
    count: SupportsIndex = -1,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # dtype=None
def fromiter(
    iter: Iterable[object],
    dtype: None,
    count: SupportsIndex = -1,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64]: ...
@overload  # dtype=bool
def fromiter(
    iter: Iterable[object],
    dtype: type[bool],
    count: SupportsIndex = -1,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.bool]: ...
@overload  # dtype=int
def fromiter(
    iter: Iterable[object],
    dtype: type[int],
    count: SupportsIndex = -1,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.int_ | Any]: ...
@overload  # dtype=float
def fromiter(
    iter: Iterable[object],
    dtype: type[float],
    count: SupportsIndex = -1,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64 | Any]: ...
@overload  # dtype=complex
def fromiter(
    iter: Iterable[object],
    dtype: type[complex],
    count: SupportsIndex = -1,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.complex128 | Any]: ...
@overload  # dtype=<unknown>
def fromiter(
    iter: Iterable[object],
    dtype: DTypeLike,
    count: SupportsIndex = -1,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...

#
@overload
def frombuffer(
    buffer: Buffer,
    dtype: None = None,
    count: SupportsIndex = -1,
    offset: SupportsIndex = 0,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[float64]: ...
@overload
def frombuffer[ScalarT: np.generic](
    buffer: Buffer,
    dtype: _DTypeLike[ScalarT],
    count: SupportsIndex = -1,
    offset: SupportsIndex = 0,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload
def frombuffer(
    buffer: Buffer,
    dtype: DTypeLike | None = None,
    count: SupportsIndex = -1,
    offset: SupportsIndex = 0,
    *,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Any]: ...

# keep in sync with ma.core.arange
# NOTE: The `float64 | Any` return types needed to avoid incompatible overlapping overloads
@overload  # dtype=<known>
def arange[ScalarT: _ArangeScalar](
    start_or_stop: _ArangeScalar | float,
    /,
    stop: _ArangeScalar | float | None = None,
    step: _ArangeScalar | float | None = 1,
    *,
    dtype: _DTypeLike[ScalarT],
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[ScalarT]: ...
@overload  # (int-like, int-like?, int-like?)
def arange(
    start_or_stop: _IntLike_co,
    /,
    stop: _IntLike_co | None = None,
    step: _IntLike_co | None = 1,
    *,
    dtype: type[int] | _DTypeLike[np.int_] | None = None,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.int_]: ...
@overload  # (float, float-like?, float-like?)
def arange(
    start_or_stop: float | floating,
    /,
    stop: _FloatLike_co | None = None,
    step: _FloatLike_co | None = 1,
    *,
    dtype: type[float] | _DTypeLike[np.float64] | None = None,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64 | Any]: ...
@overload  # (float-like, float, float-like?)
def arange(
    start_or_stop: _FloatLike_co,
    /,
    stop: float | floating,
    step: _FloatLike_co | None = 1,
    *,
    dtype: type[float] | _DTypeLike[np.float64] | None = None,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.float64 | Any]: ...
@overload  # (timedelta, timedelta-like?, timedelta-like?)
def arange(
    start_or_stop: np.timedelta64,
    /,
    stop: _TD64Like_co | None = None,
    step: _TD64Like_co | None = 1,
    *,
    dtype: _DTypeLike[np.timedelta64] | None = None,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.timedelta64[Incomplete]]: ...
@overload  # (timedelta-like, timedelta, timedelta-like?)
def arange(
    start_or_stop: _TD64Like_co,
    /,
    stop: np.timedelta64,
    step: _TD64Like_co | None = 1,
    *,
    dtype: _DTypeLike[np.timedelta64] | None = None,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.timedelta64[Incomplete]]: ...
@overload  # (datetime, datetime, timedelta-like) (requires both start and stop)
def arange(
    start_or_stop: np.datetime64,
    /,
    stop: np.datetime64,
    step: _TD64Like_co | None = 1,
    *,
    dtype: _DTypeLike[np.datetime64] | None = None,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.datetime64[Incomplete]]: ...
@overload  # (str, str, timedelta-like, dtype=dt64-like) (requires both start and stop)
def arange(
    start_or_stop: str,
    /,
    stop: str,
    step: _TD64Like_co | None = 1,
    *,
    dtype: _DTypeLike[np.datetime64] | _DT64Codes,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[np.datetime64[Incomplete]]: ...
@overload  # dtype=<unknown>
def arange(
    start_or_stop: _ArangeScalar | float | str,
    /,
    stop: _ArangeScalar | float | str | None = None,
    step: _ArangeScalar | float | None = 1,
    *,
    dtype: DTypeLike | None = None,
    device: L["cpu"] | None = None,
    like: _SupportsArrayFunc | None = None,
) -> Array1D[Incomplete]: ...

#
def datetime_data(dtype: str | _DTypeLike[datetime64 | timedelta64], /) -> tuple[str, int]: ...

#
@final
class busdaycalendar:
    __module__: ClassVar[L["numpy"]] = "numpy"  # type: ignore[misc]  # pyright: ignore[reportIncompatibleVariableOverride]  # ty: ignore[incompatible-attribute-override]

    def __init__(
        self,
        /,
        weekmask: str | Sequence[_IntLike_co] | _SupportsArray[NDArray[np.bool | np.integer]] = "1111100",
        holidays: ArrayLike | _ToDates | None = None,
    ) -> None: ...
    @property
    def weekmask(self) -> Array1D[np.bool]: ...
    @property
    def holidays(self) -> Array1D[np.datetime64[dt.date]]: ...

#
@overload  # ?d, ?d  (workaround)
def busday_count(
    begindates: _ArrayJustND[np.datetime64],
    enddates: _ToDatesND,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.int_]: ...
@overload  # ?d, ?d  (workaround)
def busday_count(
    begindates: _ToDatesND,
    enddates: _ArrayJustND[np.datetime64],
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.int_]: ...
@overload  # 0d, 0d
def busday_count(
    begindates: _ToDate,
    enddates: _ToDate,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> np.int_: ...
@overload  # 0d, 1d
def busday_count(
    begindates: _ToDate,
    enddates: _ToDates1D,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array1D[np.int_]: ...
@overload  # 1d, <=1d
def busday_count(
    begindates: _ToDates1D,
    enddates: _ToDate | _ToDates1D,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array1D[np.int_]: ...
@overload  # <=1d, 2d
def busday_count(
    begindates: _ToDate | _ToDates1D,
    enddates: _ToDates2D,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array2D[np.int_]: ...
@overload  # 2d, <=2d
def busday_count(
    begindates: _ToDates2D,
    enddates: _ToDate | _ToDates1D | _ToDates2D,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array2D[np.int_]: ...
@overload  # >=3d, ?d  (fallback)
def busday_count(
    begindates: np.ndarray[_AtLeast3D, np.dtype[np.datetime64]] | Sequence[_ToDates2D],
    enddates: _ToDatesND,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.int_]: ...
@overload  # ?d, >=3d  (fallback)
def busday_count(
    begindates: _ToDatesND,
    enddates: np.ndarray[_AtLeast3D, np.dtype[np.datetime64]] | Sequence[_ToDates2D],
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.int_]: ...
@overload  # ?d, ?d, out=<given>
def busday_count[OutT: np.ndarray](
    begindates: _ToDatesND,
    enddates: _ToDatesND,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates = (),
    busdaycal: busdaycalendar | None = None,
    *,
    out: OutT,
) -> OutT: ...

#
@overload  # ?d, ?d  (workaround)
def busday_offset(
    dates: _ArrayJustND[np.datetime64],
    offsets: _ArrayLikeInt_co | _TD64Like_co,
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.datetime64[dt.date]]: ...
@overload  # ?d, ?d  (workaround)
def busday_offset(
    dates: _ToDatesND,
    offsets: _ArrayJustND[np.integer | np.bool],
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.datetime64[dt.date]]: ...
@overload  # 0d, 0d
def busday_offset(
    dates: _ToDate,
    offsets: _TD64Like_co,
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> np.datetime64[dt.date]: ...
@overload  # 0d, 1d
def busday_offset(
    dates: _ToDate,
    offsets: _ToIndex1D,
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array1D[np.datetime64[dt.date]]: ...
@overload  # 1d, <=1d
def busday_offset(
    dates: _ToDates1D,
    offsets: _TD64Like_co | _ToIndex1D,
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array1D[np.datetime64[dt.date]]: ...
@overload  # <=1d, 2d
def busday_offset(
    dates: _ToDate | _ToDates1D,
    offsets: _ToIndex2D,
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array2D[np.datetime64[dt.date]]: ...
@overload  # 2d, <=2d
def busday_offset(
    dates: _ToDates2D,
    offsets: _TD64Like_co | _ToIndex1D | _ToIndex2D,
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array2D[np.datetime64[dt.date]]: ...
@overload  # >=3d, ?d  (fallback)
def busday_offset(
    dates: np.ndarray[_AtLeast3D, np.dtype[np.datetime64]] | Sequence[_ToDates2D],
    offsets: _ArrayLikeInt_co | _TD64Like_co,
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.datetime64[dt.date]]: ...
@overload  # ?d, >=3d  (fallback)
def busday_offset(
    dates: _ToDatesND,
    offsets: np.ndarray[_AtLeast3D, np.dtype[np.integer | np.bool]] | Sequence[_ToIndex2D],
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.datetime64[dt.date]]: ...
@overload  # ?d, ?d, out=<given>
def busday_offset[OutT: np.ndarray](
    dates: _ToDatesND,
    offsets: _ArrayLikeInt_co | _TD64Like_co,
    roll: _RollKind = "raise",
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    *,
    out: OutT,
) -> OutT: ...

#
@overload  # ?d  (workaround)
def is_busday(
    dates: _ArrayJustND[np.datetime64],
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.bool]: ...
@overload  # 0d
def is_busday(
    dates: _ToDate,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> np.bool: ...
@overload  # 1d
def is_busday(
    dates: _ToDates1D,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array1D[np.bool]: ...
@overload  # 2d
def is_busday(
    dates: _ToDates2D,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> Array2D[np.bool]: ...
@overload  # >=3d  (fallback)
def is_busday(
    dates: np.ndarray[_AtLeast3D, np.dtype[np.datetime64]] | Sequence[_ToDates2D],
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    out: None = None,
) -> NDArray[np.bool]: ...
@overload  # ?d, out=<given>
def is_busday[OutT: np.ndarray](
    dates: _ToDatesND,
    weekmask: _ToWeekmask = "1111100",
    holidays: ArrayLike | _ToDates | None = None,
    busdaycal: busdaycalendar | None = None,
    *,
    out: OutT,
) -> OutT: ...

#
@overload  # 0d
def datetime_as_string(
    arr: np.datetime64,
    unit: L["auto"] | _UnitKind | None = None,
    timezone: _TimezoneContext = "naive",
    casting: _CastingKind = "same_kind",
) -> np.str_: ...
@overload  # Nd T
def datetime_as_string[ShapeT: _Shape](
    arr: ndarray[ShapeT, np.dtype[np.datetime64]],
    unit: L["auto"] | _UnitKind | None = None,
    timezone: _TimezoneContext = "naive",
    casting: _CastingKind = "same_kind",
) -> np.ndarray[ShapeT, np.dtype[np.str_]]: ...
@overload  # 1d
def datetime_as_string(
    arr: Sequence[np.datetime64],
    unit: L["auto"] | _UnitKind | None = None,
    timezone: _TimezoneContext = "naive",
    casting: _CastingKind = "same_kind",
) -> Array1D[np.str_]: ...
@overload  # 2d
def datetime_as_string(
    arr: Sequence[Sequence[np.datetime64]],
    unit: L["auto"] | _UnitKind | None = None,
    timezone: _TimezoneContext = "naive",
    casting: _CastingKind = "same_kind",
) -> Array2D[np.str_]: ...
@overload  # Nd (using `_ArrayLikeDT64_co` here will cause mypy to infer `Any` for many inputs)
def datetime_as_string(
    arr: _SupportsArray[np.ndarray[_AtLeast1D, np.dtype[np.datetime64]]] | _NestedSequence[_ArrayLikeDT64_co],
    unit: L["auto"] | _UnitKind | None = None,
    timezone: _TimezoneContext = "naive",
    casting: _CastingKind = "same_kind",
) -> NDArray[np.str_]: ...

#
@overload
def compare_chararrays(
    a1: _ArrayLikeStr_co,
    a2: _ArrayLikeStr_co,
    cmp: L["<", "<=", "==", ">=", ">", "!="],
    rstrip: bool,
) -> NDArray[np.bool]: ...
@overload
def compare_chararrays(
    a1: _ArrayLikeBytes_co,
    a2: _ArrayLikeBytes_co,
    cmp: L["<", "<=", "==", ">=", ">", "!="],
    rstrip: bool,
) -> NDArray[np.bool]: ...

def add_docstring(obj: Callable[..., Any], docstring: str, /) -> None: ...

type _GetItemKeys = L[
    "C", "CONTIGUOUS", "C_CONTIGUOUS",
    "F", "FORTRAN", "F_CONTIGUOUS",
    "W", "WRITEABLE",
    "B", "BEHAVED",
    "O", "OWNDATA",
    "A", "ALIGNED",
    "X", "WRITEBACKIFCOPY",
    "CA", "CARRAY",
    "FA", "FARRAY",
    "FNC",
    "FORC",
]
type _SetItemKeys = L[
    "A", "ALIGNED",
    "W", "WRITEABLE",
    "X", "WRITEBACKIFCOPY",
]

@final
class flagsobj:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    aligned: bool
    # NOTE: deprecated
    # updateifcopy: bool
    writeable: bool
    writebackifcopy: bool
    @property
    def behaved(self) -> bool: ...
    @property
    def c_contiguous(self) -> bool: ...
    @property
    def carray(self) -> bool: ...
    @property
    def contiguous(self) -> bool: ...
    @property
    def f_contiguous(self) -> bool: ...
    @property
    def farray(self) -> bool: ...
    @property
    def fnc(self) -> bool: ...
    @property
    def forc(self) -> bool: ...
    @property
    def fortran(self) -> bool: ...
    @property
    def num(self) -> int: ...
    @property
    def owndata(self) -> bool: ...
    def __getitem__(self, key: _GetItemKeys, /) -> bool: ...
    def __setitem__(self, key: _SetItemKeys, value: bool, /) -> None: ...

@final
class flatiter(Generic[_ArrayT_co]):
    __module__: ClassVar[L["numpy"]] = "numpy"  # type: ignore[misc]  # pyright: ignore[reportIncompatibleVariableOverride]  # ty: ignore[incompatible-attribute-override]
    __hash__: ClassVar[None] = None  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]

    @property
    def base(self, /) -> _ArrayT_co: ...
    @property
    def coords[ShapeT: _Shape](self: flatiter[np.ndarray[ShapeT]], /) -> ShapeT: ...
    @property
    def index(self, /) -> int: ...

    # iteration
    def __len__(self, /) -> int: ...
    def __iter__(self, /) -> Self: ...

    # we need to be careful not to yield fictional `np.object_` values
    @overload
    def __next__(self: flatiter[NDArray[np.object_]], /) -> Any: ...
    @overload  # we can't use `np.generic` because it includes `np.object_`
    def __next__[ScalarT: np.bool | np.number | np.flexible | np.datetime64 | np.timedelta64](
        self: flatiter[NDArray[ScalarT]], /
    ) -> ScalarT: ...
    @overload  # `StringDType` has no scalar type
    def __next__(self: flatiter[np.ndarray[Any, np.dtypes.StringDType]], /) -> str: ...

    # indexing
    @overload  # nd: _[()]
    def __getitem__(self, key: tuple[()], /) -> _ArrayT_co: ...
    @overload  # 0d; _[<integer>]
    def __getitem__[ScalarT: np.generic](self: flatiter[NDArray[ScalarT]], key: int | np.integer, /) -> ScalarT: ...
    @overload  # 1d; _[[*<int>]], _[:], _[...]
    def __getitem__[DTypeT: dtype](
        self: flatiter[np.ndarray[Any, DTypeT]],
        key: list[int] | slice | EllipsisType | flatiter[NDArray[np.integer]],
        /,
    ) -> ndarray[tuple[int], DTypeT]: ...
    @overload  # 2d; _[[*[*<int>]]]
    def __getitem__[DTypeT: dtype](
        self: flatiter[np.ndarray[Any, DTypeT]],
        key: list[list[int]],
        /,
    ) -> ndarray[tuple[int, int], DTypeT]: ...
    @overload  # ?d
    def __getitem__[DTypeT: dtype](
        self: flatiter[np.ndarray[Any, DTypeT]],
        key: NDArray[np.integer] | _NestedSequence[int],
        /,
    ) -> ndarray[_AnyShape, DTypeT]: ...

    # NOTE: `__setitem__` operates via `unsafe` casting rules, and can thus accept any
    # type accepted by the relevant underlying `np.generic` constructor, which isn't
    # known statically. So we cannot meaningfully annotate the value parameter.
    def __setitem__(self, key: slice | EllipsisType | _ArrayLikeInt, val: object, /) -> None: ...

    # NOTE: `dtype` and `copy` are no-ops at runtime, so we don't support them here to
    # avoid confusion
    def __array__[DTypeT: dtype](
        self: flatiter[np.ndarray[Any, DTypeT]],
        dtype: None = None,
        /,
        *,
        copy: None = None,
    ) -> ndarray[tuple[int], DTypeT]: ...

    # This returns a flat copy of the underlying array, not of the iterator itself
    def copy[DTypeT: dtype](self: flatiter[np.ndarray[Any, DTypeT]], /) -> ndarray[tuple[int], DTypeT]: ...

@final
class nditer:
    __module__: ClassVar[L["numpy"]] = "numpy"  # type: ignore[misc]  # pyright: ignore[reportIncompatibleVariableOverride]  # ty: ignore[incompatible-attribute-override]

    @overload
    def __init__(
        self,
        /,
        op: ArrayLike,
        flags: Sequence[_NDIterFlagsKind] | None = None,
        op_flags: Sequence[_NDIterFlagsOp] | Sequence[Sequence[_NDIterFlagsOp]] | None = None,
        op_dtypes: DTypeLike | None = None,
        order: _OrderKACF = "K",
        casting: _CastingKind = "safe",
        op_axes: Sequence[SupportsIndex] | None = None,
        itershape: _ShapeLike | None = None,
        buffersize: SupportsIndex = 0,
    ) -> None: ...
    @overload
    def __init__(
        self,
        /,
        op: Sequence[ArrayLike | None],
        flags: Sequence[_NDIterFlagsKind] | None = None,
        op_flags: Sequence[Sequence[_NDIterFlagsOp]] | None = None,
        op_dtypes: Sequence[DTypeLike | None] | None = None,
        order: _OrderKACF = "K",
        casting: _CastingKind = "safe",
        op_axes: Sequence[Sequence[SupportsIndex]] | None = None,
        itershape: _ShapeLike | None = None,
        buffersize: SupportsIndex = 0,
    ) -> None: ...

    #
    def __enter__(self, /) -> nditer: ...
    def __exit__(self, cls: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None, /) -> None: ...

    #
    def __iter__(self) -> nditer: ...
    def __next__(self) -> tuple[NDArray[Incomplete], ...]: ...
    def __len__(self) -> int: ...

    #
    @overload
    def __getitem__(self, index: SupportsIndex, /) -> NDArray[Incomplete]: ...
    @overload
    def __getitem__(self, index: slice, /) -> tuple[NDArray[Incomplete], ...]: ...
    def __setitem__(self, index: slice | SupportsIndex, value: ArrayLike, /) -> None: ...

    #
    def __copy__(self) -> Self: ...
    def copy(self) -> Self: ...

    #
    def close(self) -> None: ...
    def debug_print(self) -> None: ...
    def enable_external_loop(self) -> None: ...
    def iternext(self) -> bool: ...
    def remove_axis(self, i: SupportsIndex, /) -> None: ...
    def remove_multi_index(self) -> None: ...
    def reset(self) -> None: ...

    #
    @property
    def dtypes(self) -> tuple[np.dtype[Incomplete], ...]: ...
    @property
    def finished(self) -> bool: ...
    @property
    def has_delayed_bufalloc(self) -> bool: ...
    @property
    def has_index(self) -> bool: ...
    @property
    def has_multi_index(self) -> bool: ...
    @property
    def index(self) -> int: ...
    @property
    def iterationneedsapi(self) -> bool: ...
    @property
    def iterindex(self) -> int: ...
    @property
    def iterrange(self) -> tuple[int, ...]: ...
    @property
    def itersize(self) -> int: ...
    @property
    def itviews(self) -> tuple[NDArray[Incomplete], ...]: ...
    @property
    def multi_index(self) -> tuple[int, ...]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def nop(self) -> int: ...
    @property
    def operands(self) -> tuple[NDArray[Incomplete], ...]: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def value(self) -> tuple[NDArray[Incomplete], ...]: ...

def nested_iters(
    op: ArrayLike | Sequence[ArrayLike],
    axes: Sequence[Sequence[SupportsIndex]],
    flags: Sequence[_NDIterFlagsKind] | None = ...,
    op_flags: Sequence[Sequence[_NDIterFlagsOp]] | None = ...,
    op_dtypes: DTypeLike | Sequence[DTypeLike | None] | None = ...,
    order: _OrderKACF = ...,
    casting: _CastingKind = ...,
    buffersize: SupportsIndex = ...,
) -> tuple[nditer, ...]: ...

# semi-public
def _get_madvise_hugepage() -> bool: ...
def _set_madvise_hugepage(enabled: object, /) -> bool: ...
def _get_ndarray_c_version() -> int: ...
