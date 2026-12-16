import contextvars
from _typeshed import Incomplete, SupportsWrite
from collections.abc import Callable, Sequence
from types import CapsuleType, EllipsisType
from typing import (
    Any,
    Final,
    Generic,
    Literal,
    LiteralString,
    Never,
    Protocol,
    Self,
    TypedDict,
    TypeVar,
    Unpack,
    final,
    overload,
    override,
    type_check_only,
)

import numpy as np
import numpy.typing as npt
from numpy import _CastingKind, _OrderKACF, e, euler_gamma, pi
from numpy._typing import (
    Array0D,
    Array1D,
    Array2D,
    Array3D,
    _ArrayLike,
    _ArrayLikeAnyString_co,
    _ArrayLikeBool_co,
    _ArrayLikeFloat_co,
    _ArrayLikeInt,
    _ArrayLikeInt_co,
    _ArrayLikeNumber_co,
    _ArrayLikeStr_co,
    _ArrayLikeString_co,
    _CharLike_co,
    _DTypeLike,
    _DTypeLikeBool,
    _DTypeLikeFloat,
    _DTypeLikeObject,
    _FloatLike_co,
    _IntLike_co,
    _NestedSequence,
    _NumberLike_co,
    _ScalarLike_co,
    _Shape,
    _SupportsArray,
)
from numpy._typing._array_like import _DualArrayLike

from .multiarray import frompyfunc

__all__ = [
    "absolute",
    "add",
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctan2",
    "arctanh",
    "bitwise_and",
    "bitwise_count",
    "bitwise_or",
    "bitwise_xor",
    "cbrt",
    "ceil",
    "conj",
    "conjugate",
    "copysign",
    "cos",
    "cosh",
    "deg2rad",
    "degrees",
    "divide",
    "divmod",
    "e",
    "equal",
    "euler_gamma",
    "exp",
    "exp2",
    "expm1",
    "fabs",
    "float_power",
    "floor",
    "floor_divide",
    "fmax",
    "fmin",
    "fmod",
    "frexp",
    "frompyfunc",
    "gcd",
    "greater",
    "greater_equal",
    "heaviside",
    "hypot",
    "invert",
    "isfinite",
    "isinf",
    "isnan",
    "isnat",
    "lcm",
    "ldexp",
    "left_shift",
    "less",
    "less_equal",
    "log",
    "log1p",
    "log2",
    "log10",
    "logaddexp",
    "logaddexp2",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "matmul",
    "matvec",
    "maximum",
    "minimum",
    "mod",
    "modf",
    "multiply",
    "negative",
    "nextafter",
    "not_equal",
    "pi",
    "positive",
    "power",
    "rad2deg",
    "radians",
    "reciprocal",
    "remainder",
    "right_shift",
    "rint",
    "sign",
    "signbit",
    "sin",
    "sinh",
    "spacing",
    "sqrt",
    "square",
    "subtract",
    "tan",
    "tanh",
    "true_divide",
    "trunc",
    "vecdot",
    "vecmat",
]

###

_IdT_co = TypeVar("_IdT_co", covariant=True, default=None)
_ScalarT_contra = TypeVar("_ScalarT_contra", bound=np.generic, contravariant=True)
_T_contra = TypeVar("_T_contra", contravariant=True)
_ScalarT_co = TypeVar("_ScalarT_co", bound=np.generic, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=_Shape, covariant=True)
_ShapeT = TypeVar("_ShapeT", bound=_Shape)

_AnyShapeT = TypeVar("_AnyShapeT", _0D, _1D, _2D, _3D, _4D)
_AnyScalarT = TypeVar(
    "_AnyScalarT",
    np.bool,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.uint16, np.uint32, np.uint64,
    np.float16, np.float32, np.float64, np.longdouble,
    np.complex64, np.complex128, np.clongdouble,
    np.object_,
)
_AnyRealT = TypeVar(
    "_AnyRealT",
    np.intp, np.int64, np.int32, np.int16, np.int8, np.uint64, np.uint32, np.uint16, np.uint8,
    np.float64, np.longdouble, np.float32, np.float16,
)
_AnyIntT = TypeVar("_AnyIntT", np.intp, np.int64, np.int32, np.int16, np.int8, np.uint64, np.uint32, np.uint16, np.uint8)
_AnyNumericT = TypeVar(
    "_AnyNumericT",
    np.bool, np.intp, np.int64, np.int32, np.int16, np.int8, np.uint64, np.uint32, np.uint16, np.uint8,
    np.float64, np.longdouble, np.float32, np.float16, np.complex128, np.clongdouble, np.complex64,
)
_AnyNumberT = TypeVar(
    "_AnyNumberT",
    np.intp, np.int64, np.int32, np.int16, np.int8, np.uint64, np.uint32, np.uint16, np.uint8,
    np.float64, np.longdouble, np.float32, np.float16, np.complex128, np.clongdouble, np.complex64,
)
_AnyFloatT = TypeVar("_AnyFloatT", np.float64, np.longdouble, np.float32, np.float16)
_AnyInexactT = TypeVar(
    "_AnyInexactT", np.float64, np.longdouble, np.float32, np.float16, np.complex128, np.clongdouble, np.complex64
)

type _Array[ShapeT: _Shape, ScalarT: np.generic] = np.ndarray[ShapeT, np.dtype[ScalarT]]

type _0D = tuple[()]
type _1D = tuple[int]
type _2D = tuple[int, int]
type _3D = tuple[int, int, int]
type _4D = tuple[int, int, int, int]

# workaround for microsoft/pyright#10232
type _JustND = tuple[Never, Never, Never, Never]
type _ArrayJustND[ScalarT: np.generic] = np.ndarray[_JustND, np.dtype[ScalarT]]

type _tuple2[T] = tuple[T, T]

type _ErrKind = Literal["ignore", "warn", "raise", "call", "print", "log"]
type _ErrCall = Callable[[str, int], Any] | SupportsWrite[str]

type _to_integer = np.integer | np.bool
type _to_floating = np.floating | _to_integer
type _to_number = np.number | np.bool
type _to_numeric = _to_number | np.timedelta64
type _numeric = np.number | np.timedelta64
type _time = np.datetime64 | np.timedelta64
type _non_object = _to_number | _time | np.flexible  # np.generic - np.object_

type _as_f64 = np.int64 | np.uint64 | np.int32 | np.uint32
type _as_f32 = np.int16 | np.uint16
type _as_f16 = np.int8 | np.uint8 | np.bool

type _to_u8 = np.uint8 | np.bool
type _to_i8 = np.int8 | np.bool
type _to_i32 = np.int32 | np.uint16 | np.int16 | np.uint8 | _to_i8
type _to_i64 = np.signedinteger | np.uint32 | np.uint16 | _to_u8  # exclude i64 * u64 -> f64
type _to_f16 = np.float16 | _as_f16
type _to_f32 = np.float32 | np.float16 | _as_f32 | _as_f16
type _to_f64 = np.float64 | np.float32 | np.float16 | _to_integer
type _to_c64 = np.complex64 | _to_f32
type _to_c128 = np.complex128 | np.complex64 | _to_f64

type _from_f64 = np.float64 | np.complex128 | np.longdouble | np.clongdouble

type _NumericLike_co = _NumberLike_co | np.timedelta64
type _NumTimeLike_co = _NumericLike_co | np.datetime64

type _PyScalar = complex | bytes | str

type _DTypeNonObject = np.dtype[_non_object] | np.dtypes.StringDType
type _DTypeString = np.dtype[np.str_] | np.dtypes.StringDType

# `_ArrayLike` and `_DualArrayLike` without non-numpy `__array__` types, so that they reach `__array_ufunc__` (numpy/numpy#25024)
# NOTE: joining the `_NestedSequence` unions triggers a mypy bug with inline list literals (python/mypy#14009)
type _NativeArrayLike[ScalarT: np.generic] = npt.NDArray[ScalarT] | ScalarT | _NestedSequence[_SupportsArray[np.dtype[ScalarT]]]
type _NativeDualArrayLike[ScalarT: np.generic, BuiltinT] = _NativeArrayLike[ScalarT] | BuiltinT | _NestedSequence[BuiltinT]
type _NativeArrayLike_co = np.ndarray | _ScalarLike_co | _NestedSequence[_SupportsArray[np.dtype]] | _NestedSequence[_PyScalar]
type _NativeArrayLikeStr_co = (
    np.ndarray[Any, _DTypeString] | str | _NestedSequence[_SupportsArray[_DTypeString]] | _NestedSequence[str]
)
type _NativeArrayLikeBool_co = _NativeDualArrayLike[np.bool, bool]
type _NativeArrayLikeInt_co = _NativeDualArrayLike[_to_integer, int]
type _NativeArrayLikeInt64_co = _NativeDualArrayLike[_to_i64, int]  # excludes u64
type _NativeArrayLikeIntObj_co = _NativeDualArrayLike[_to_integer | np.object_, int]
type _NativeArrayLikeFloat_co = _NativeDualArrayLike[_to_floating, float]
type _NativeArrayLikeFloat64_co = _NativeDualArrayLike[_to_f64, float]
type _NativeArrayLikeNumber_co = _NativeDualArrayLike[_to_number, complex]
type _NativeArrayLikeNumberObj_co = _NativeDualArrayLike[_to_number | np.object_, complex]
type _NativeArrayLikeNumericObj_co = _NativeDualArrayLike[_to_numeric | np.object_, complex]

type _ArrayLikeIntObj_co = _DualArrayLike[np.dtype[_to_integer | np.object_], int]
type _ArrayLikeFloatObj_co = _DualArrayLike[np.dtype[_to_floating | np.object_], float]
type _ArrayLikeNumberObj_co = _DualArrayLike[np.dtype[_to_number | np.object_], complex]
type _ArrayLikeNumericObj = _DualArrayLike[np.dtype[_numeric | np.object_], complex]
type _ArrayLikeNumericObj_co = _DualArrayLike[np.dtype[_to_numeric | np.object_], complex]
type _ArrayLikeNumTimeObj_co = _DualArrayLike[np.dtype[_to_numeric | np.datetime64 | np.object_], complex]

type _ArrayUnlikeObject = _DualArrayLike[_DTypeNonObject, _PyScalar]
type _NativeArrayUnlikeObject = (
    np.ndarray[Any, _DTypeNonObject]
    | _ScalarLike_co
    | _NestedSequence[_SupportsArray[_DTypeNonObject]]
    | _NestedSequence[_PyScalar]
)

type _NestedList[T] = _NestedSequence[list[T]] | list[T]

@type_check_only
class _ExtOjbDict(TypedDict, total=False):
    divide: _ErrKind
    over: _ErrKind
    under: _ErrKind
    invalid: _ErrKind
    call: _ErrCall | None
    bufsize: int

type _Signature1 = tuple[str | None, str | None] | str
type _Signature2 = tuple[str | None, str | None, str | None] | str
type _Signature3 = tuple[str | None, str | None, str | None, str | None] | str

# Based on `optype.JustFloat` (https://github.com/jorenham/optype): accepts `float`, but not `int` or `np.float64`.
@final
@type_check_only
class _JustFloat(Protocol):
    @property
    def __class__(self, /) -> type[float]: ...  # pyrefly:ignore[bad-override]
    @__class__.setter
    def __class__(self, t: type[float], /) -> None: ...

# TODO(@jorenham): make these `__array_ufunc__` protocols generic on `ufunc` so that
# implementing types can structurally determine the signature of the calling `ufunc`.

@type_check_only
class _CanUfuncCall1[OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["__call__"], x: Self, /) -> OutT: ...

@type_check_only
class _CanUfuncAt1[IxT, OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["at"], a: Self, indices: IxT, /) -> OutT: ...

@type_check_only
class _CanUfuncCall2L[OtherT, OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["__call__"], lhs: Self, rhs: OtherT, /) -> OutT: ...

@type_check_only
class _CanUfuncCall2R[OtherT, OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["__call__"], lhs: OtherT, rhs: Self, /) -> OutT: ...

@type_check_only
class _CanUfuncOuterL[OtherT, OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["outer"], lhs: Self, rhs: OtherT, /) -> OutT: ...

@type_check_only
class _CanUfuncOuterR[OtherT, OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["outer"], lhs: OtherT, rhs: Self, /) -> OutT: ...

@type_check_only
class _CanUfuncAt2L[OtherT, IxT, OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["at"], a: Self, indices: IxT, b: OtherT, /) -> OutT: ...

@type_check_only
class _CanUfuncAt2R[OtherT, IxT, OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["at"], a: OtherT, indices: IxT, b: Self, /) -> OutT: ...

@type_check_only
class _CanUfuncAccumulate[OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["accumulate"], a: Self, /) -> OutT: ...

@type_check_only
class _CanUfuncReduce[OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["reduce"], a: Self, /) -> OutT: ...

@type_check_only
class _CanUfuncReduceAt[IxT, OutT](Protocol):
    def __array_ufunc__(self, ufunc: np.ufunc, method: Literal["reduceat"], a: Self, indices: IxT, /) -> OutT: ...

@type_check_only
class _CanUfuncSegmentedReduce[IxT, OutT](Protocol):
    def __array_ufunc__(
        self, ufunc: np.ufunc, method: Literal["segmented_reduce"], a: Self, starts: IxT, stops: IxT, /
    ) -> OutT: ...

###
# ufunc specializations

# NOTE: ignoring LSP errors here is harmless, because ufuncs are final at runtime
# mypy: disable-error-code=override
# pyright: reportIncompatibleMethodOverride=false

@type_check_only
class _Kwargs11(TypedDict, total=False):
    where: _ArrayLikeBool_co  # = True
    casting: _CastingKind  # = "same_kind"
    order: _OrderKACF  # = "K",
    subok: bool  # = True,
    signature: _Signature1

@type_check_only
class _Kwargs12(TypedDict, total=False):
    where: _ArrayLikeBool_co  # = True
    casting: _CastingKind  # = "same_kind"
    order: _OrderKACF  # = "K",
    subok: bool  # = True,
    signature: _Signature2

@type_check_only
class _Kwargs21(TypedDict, total=False):
    where: _ArrayLikeBool_co  # = True
    casting: _CastingKind  # = "same_kind"
    order: _OrderKACF  # = "K",
    subok: bool  # = True,
    signature: _Signature2

@type_check_only
class _Kwargs21G(TypedDict, total=False):
    # gufuncs don't support `where`
    casting: _CastingKind  # = "same_kind"
    order: _OrderKACF  # = "K",
    subok: bool  # = True,
    signature: _Signature2
    axes: Sequence[int | tuple[int, ...]]

@type_check_only
class _Kwargs22(TypedDict, total=False):
    where: _ArrayLikeBool_co  # = True
    casting: _CastingKind  # = "same_kind"
    order: _OrderKACF  # = "K"
    subok: bool  # = True
    signature: _Signature3

@type_check_only
class _ufunc_11(np.ufunc, Generic[_IdT_co]):  # type: ignore[misc]
    @property
    @override
    def identity(self) -> _IdT_co: ...
    @property
    @override
    def nin(self) -> Literal[1]: ...
    @property
    @override
    def nout(self) -> Literal[1]: ...
    @property
    @override
    def nargs(self) -> Literal[2]: ...
    @property
    @override
    def signature(self) -> None: ...

    #
    @override
    def accumulate(self, array: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @override
    def reduce(self, array: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @override
    def reduceat(self, array: Never, /, indices: Never) -> Never: ...  # pyrefly:ignore[bad-override]
    @override
    def segmented_reduce(self, array: Never, /, starts: Never, stops: Never) -> Never: ...  # pyrefly:ignore[bad-override]
    @override
    def outer(self, A: Never, B: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]

@type_check_only
class _ufunc_12(np.ufunc):  # type: ignore[misc]
    @property
    @override
    def identity(self) -> None: ...
    @property
    @override
    def nin(self) -> Literal[1]: ...
    @property
    @override
    def nout(self) -> Literal[2]: ...
    @property
    @override
    def nargs(self) -> Literal[3]: ...
    @property
    @override
    def signature(self) -> None: ...

    #
    @final
    @override
    def at(self, a: Never, indices: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def accumulate(self, array: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def reduce(self, array: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def reduceat(self, array: Never, /, indices: Never) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def segmented_reduce(self, array: Never, /, starts: Never, stops: Never) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def outer(self, A: Never, B: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]

@type_check_only
class _ufunc_21(np.ufunc, Generic[_IdT_co]):  # type: ignore[misc]
    @property
    @override
    def identity(self) -> _IdT_co: ...
    @property
    @override
    def nin(self) -> Literal[2]: ...
    @property
    @override
    def nout(self) -> Literal[1]: ...
    @property
    @override
    def nargs(self) -> Literal[3]: ...
    @property
    @override
    def signature(self) -> None: ...

@type_check_only
class _gufunc_21(np.ufunc):  # type: ignore[misc]
    @property
    @override
    def identity(self) -> None: ...
    @property
    @override
    def nin(self) -> Literal[2]: ...
    @property
    @override
    def nout(self) -> Literal[1]: ...
    @property
    @override
    def nargs(self) -> Literal[3]: ...
    @property
    @override
    def signature(self) -> LiteralString: ...

    #
    @final
    @override
    def outer(self, A: Never, B: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def at(self, a: Never, indices: Never, b: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def accumulate(self, array: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def reduce(self, array: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def reduceat(self, array: Never, /, indices: Never) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def segmented_reduce(self, array: Never, /, starts: Never, stops: Never) -> Never: ...  # pyrefly:ignore[bad-override]

@type_check_only
class _ufunc_22(np.ufunc):  # type: ignore[misc]
    @property
    @override
    def identity(self) -> None: ...
    @property
    @override
    def nin(self) -> Literal[2]: ...
    @property
    @override
    def nout(self) -> Literal[2]: ...
    @property
    @override
    def nargs(self) -> Literal[4]: ...
    @property
    @override
    def signature(self) -> None: ...

    #
    @final
    @override
    def at(self, a: Never, indices: Never, b: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def accumulate(self, array: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def reduce(self, array: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def reduceat(self, array: Never, /, indices: Never) -> Never: ...  # pyrefly:ignore[bad-override]
    @final
    @override
    def segmented_reduce(self, array: Never, /, starts: Never, stops: Never) -> Never: ...  # pyrefly:ignore[bad-override]

# Mm => ?
@type_check_only
class _ufunc_11_m_b(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # Nd, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _time],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # scalar
    def __call__(
        self,
        x: _time,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.bool: ...
    @overload  # scalar, out=...
    def __call__(
        self,
        x: _time,
        /,
        *,
        out: EllipsisType,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array0D[np.bool]: ...
    @overload  # 1d
    def __call__(
        self,
        x: Sequence[_time],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.bool]: ...
    @overload  # 2d
    def __call__(
        self,
        x: Sequence[Sequence[_time]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.bool]: ...
    @overload  # 3d
    def __call__(
        self,
        x: Sequence[Sequence[Sequence[_time]]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array3D[np.bool]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLike[_time],
        /,
        out: OutT,
        *,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_time], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# efdg => ?
@type_check_only
class _ufunc_11_f_b(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # Nd, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # scalar
    def __call__(
        self,
        x: float | _to_floating,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.bool: ...
    @overload  # scalar, out=...
    def __call__(
        self,
        x: float | _to_floating,
        /,
        *,
        out: EllipsisType,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array0D[np.bool]: ...
    @overload  # 1d
    def __call__(
        self,
        x: Sequence[float | _to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.bool]: ...
    @overload  # 2d
    def __call__(
        self,
        x: Sequence[Sequence[float | _to_floating]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.bool]: ...
    @overload  # 3d
    def __call__(
        self,
        x: Sequence[Sequence[Sequence[float | _to_floating]]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array3D[np.bool]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeFloat_co,
        /,
        out: OutT,
        *,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[np.floating], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# ?bBhHiIlLqQefdgFDGmM => ?
@type_check_only
class _ufunc_11_bifgcm_b(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # Nd, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_number | _time],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # scalar
    def __call__(
        self,
        x: complex | _to_number | _time,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.bool: ...
    @overload  # scalar, out=...
    def __call__(
        self,
        x: complex | _to_number | _time,
        /,
        *,
        out: EllipsisType,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array0D[np.bool]: ...
    @overload  # 1d
    def __call__(
        self,
        x: Sequence[complex | _to_number | _time],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.bool]: ...
    @overload  # 2d
    def __call__(
        self,
        x: Sequence[Sequence[complex | _to_number | _time]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.bool]: ...
    @overload  # 3d
    def __call__(
        self,
        x: Sequence[Sequence[Sequence[complex | _to_number | _time]]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array3D[np.bool]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeNumber_co | _ArrayLike[_time],
        /,
        out: OutT,
        *,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_number], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# ?bBhHiIlLqQefdgFDGO => ?O, where ?bBhHiIlLqQefdgFDG => ? and O => O (builtins.bool)
@type_check_only
class _ufunc_11_bifgco_bo(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # Nd, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_number],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # Nd object, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.object_]: ...
    @overload  # scalar
    def __call__(
        self,
        x: complex | _to_number,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.bool: ...
    @overload  # scalar, out=...
    def __call__(
        self,
        x: complex | _to_number,
        /,
        *,
        out: EllipsisType,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array0D[np.bool]: ...
    @overload  # 1d
    def __call__(
        self,
        x: Sequence[complex | _to_number],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.bool]: ...
    @overload  # 2d
    def __call__(
        self,
        x: Sequence[Sequence[complex | _to_number]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.bool]: ...
    @overload  # 3d
    def __call__(
        self,
        x: Sequence[Sequence[Sequence[complex | _to_number]]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array3D[np.bool]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeNumber_co,
        /,
        out: OutT,
        *,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_number | np.object_], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# bBhHiIlLqQO => BO, where bBhHiIlLqQ => B and O => O
@type_check_only
class _ufunc_11_io(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # Nd, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.uint8]: ...
    @overload  # Nd object, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.object_]: ...
    @overload  # scalar
    def __call__(
        self,
        x: int | _to_integer,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.uint8: ...
    @overload  # scalar, out=...
    def __call__(
        self,
        x: int | _to_integer,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array0D[np.uint8]: ...
    @overload  # 1d
    def __call__(
        self,
        x: Sequence[int | _to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.uint8]: ...
    @overload  # 2d
    def __call__(
        self,
        x: Sequence[Sequence[int | _to_integer]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.uint8]: ...
    @overload  # 3d
    def __call__(
        self,
        x: Sequence[Sequence[Sequence[int | _to_integer]]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array3D[np.uint8]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeInt_co,
        /,
        out: OutT,
        *,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_integer], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# efdg => efdg
@type_check_only
class _ufunc_11_f(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: np.floating | npt.NDArray[np.floating]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> T: ...
    @overload  # Nd, +f64
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd, +f32
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float32]: ...
    @overload  # Nd, +f16
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f16],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float16]: ...
    @overload  # scalar, float | +f64
    def __call__(
        self,
        x: float | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64: ...
    @overload  # scalar, +f32
    def __call__(
        self,
        x: _as_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float32: ...
    @overload  # scalar, +f16
    def __call__(
        self,
        x: _as_f16,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float16: ...
    @overload  # 1d, +float
    def __call__(
        self,
        x: Sequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64]: ...
    @overload  # 2d, +float
    def __call__(
        self,
        x: Sequence[Sequence[float]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64]: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: np.floating](
        self,
        x: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> ScalarT: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: np.floating](
        self,
        x: _Array[ShapeT, _to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, Any]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: np.floating](
        self,
        x: _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.ndarray: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeFloat_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # out=<given>
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: np.floating](
        self,
        x: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT] | Any: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[np.bool | np.number], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# efdgO => efdgO
@type_check_only
class _ufunc_11_fo(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: np.floating | npt.NDArray[np.floating | np.object_]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> T: ...
    @overload  # Nd, +f64
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd, +f32
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float32]: ...
    @overload  # Nd, +f16
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f16],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float16]: ...
    @overload  # scalar, float | +f64
    def __call__(
        self,
        x: float | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64: ...
    @overload  # scalar, +f32
    def __call__(
        self,
        x: _as_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float32: ...
    @overload  # scalar, +f16
    def __call__(
        self,
        x: _as_f16,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float16: ...
    @overload  # 1d, +float
    def __call__(
        self,
        x: Sequence[float],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64]: ...
    @overload  # 2d, +float
    def __call__(
        self,
        x: Sequence[Sequence[float]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64]: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: np.floating](
        self,
        x: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> ScalarT: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: np.floating](
        self,
        x: _Array[ShapeT, _to_floating | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_floating | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, Any]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: np.floating | np.object_](
        self,
        x: _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeFloat_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # out=<given>
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: np.floating | np.object_](
        self,
        x: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT] | Any: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[np.floating | np.object_], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# efdgFDGO => efdgFDGO
@type_check_only
class _ufunc_11_fco(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: np.inexact | npt.NDArray[np.inexact | np.object_]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> T: ...
    @overload  # Nd, +f64
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd, +f32
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float32]: ...
    @overload  # Nd, +f16
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f16],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float16]: ...
    @overload  # scalar, float | +f64
    def __call__(
        self,
        x: float | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64: ...
    @overload  # scalar, +f32
    def __call__(
        self,
        x: _as_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float32: ...
    @overload  # scalar, +f16
    def __call__(
        self,
        x: _as_f16,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float16: ...
    @overload  # 1d, +float
    def __call__(
        self,
        x: Sequence[float],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64]: ...
    @overload  # 1d, ~complex
    def __call__(
        self,
        x: list[complex],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.complex128]: ...
    @overload  # 2d, +float
    def __call__(
        self,
        x: Sequence[Sequence[float]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64]: ...
    @overload  # 2d, ~complex
    def __call__(
        self,
        x: Sequence[list[complex]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.complex128]: ...
    @overload  # scalar, +complex  (overlaps with float)
    def __call__(
        self,
        x: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.complex128 | Any: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: np.inexact](
        self,
        x: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> ScalarT: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: np.inexact](
        self,
        x: _Array[ShapeT, np.number | np.bool | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, np.number | np.bool | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, Any]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x: _NestedSequence[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.ndarray: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeNumber_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # out=<given>
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x: _ArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT] | Any: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[np.inexact | np.object_], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# bBhHiIlLqQefdgFDGO => bBhHiIlLqQefdgFDGO
@type_check_only
class _ufunc_11_ifco(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: np.number | npt.NDArray[np.number | np.object_]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> T: ...
    @overload  # Nd, bool->i8
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, np.bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.int8]: ...
    @overload  # scalar, bool->i8
    def __call__(
        self,
        x: bool | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.int8: ...
    @overload  # scalar, int  (overlaps with bool)
    def __call__(
        self,
        x: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.int_ | Any: ...
    @overload  # scalar, float  (overlaps with int)
    def __call__(
        self,
        x: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64 | Any: ...
    @overload  # scalar, complex  (overlaps with float)
    def __call__(
        self,
        x: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.complex128 | Any: ...
    @overload  # 1d, bool
    def __call__(
        self,
        x: Sequence[bool],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.int8]: ...
    @overload  # 1d, ~int
    def __call__(
        self,
        x: list[int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.int_]: ...
    @overload  # 1d, ~float
    def __call__(
        self,
        x: list[float],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64]: ...
    @overload  # 1d, ~complex
    def __call__(
        self,
        x: list[complex],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.complex128]: ...
    @overload  # 2d, bool
    def __call__(
        self,
        x: Sequence[Sequence[bool]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.int8]: ...
    @overload  # 2d, ~int
    def __call__(
        self,
        x: Sequence[list[int]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.int_]: ...
    @overload  # 2d, ~float
    def __call__(
        self,
        x: Sequence[list[float]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64]: ...
    @overload  # 2d, ~complex
    def __call__(
        self,
        x: Sequence[list[complex]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.complex128]: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: np.number](
        self,
        x: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> ScalarT: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: np.number | np.object_](
        self,
        x: _Array[ShapeT, _to_number | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_number | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, Any]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: np.number | np.object_](
        self,
        x: _NestedSequence[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.ndarray: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeNumber_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: np.number | np.object_](
        self,
        x: _ArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT] | Any: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[np.number | np.object_], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# bBhHiIlLqQefdgmFDGO => bBhHiIlLqQefdgFDGO, where m => d
@type_check_only
class _ufunc_11_ifcmo_ifco(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: np.number | npt.NDArray[np.number | np.object_]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> T: ...
    @overload  # Nd, timedelta64
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, np.timedelta64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # scalar, int
    def __call__(
        self,
        x: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.int_: ...
    @overload  # scalar, float  (overlaps with int)
    def __call__(
        self,
        x: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64 | Any: ...
    @overload  # scalar, complex  (overlaps with float)
    def __call__(
        self,
        x: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.complex128 | Any: ...
    @overload  # scalar, timedelta64
    def __call__(
        self,
        x: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64: ...
    @overload  # 1d, int
    def __call__(
        self,
        x: Sequence[int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.int_]: ...
    @overload  # 1d, ~float | m
    def __call__(
        self,
        x: list[float] | Sequence[np.timedelta64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64]: ...
    @overload  # 1d, ~complex
    def __call__(
        self,
        x: list[complex],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.complex128]: ...
    @overload  # 2d, int
    def __call__(
        self,
        x: Sequence[Sequence[int]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.int_]: ...
    @overload  # 2d, ~float | m
    def __call__(
        self,
        x: Sequence[list[float]] | Sequence[Sequence[np.timedelta64]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64]: ...
    @overload  # 2d, ~complex
    def __call__(
        self,
        x: Sequence[list[complex]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.complex128]: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: np.number](
        self,
        x: complex | _numeric,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> ScalarT: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: np.number | np.object_](
        self,
        x: _Array[ShapeT, _numeric | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _numeric | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, Any]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: np.number | np.object_](
        self,
        x: _NestedSequence[complex | _numeric],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[complex | _numeric],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.ndarray: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeNumericObj,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: np.number | np.object_](
        self,
        x: _ArrayLikeNumericObj,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT] | Any: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeNumericObj,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[np.number | np.object_], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# [?]bBhHiIlLqQefdgmFDGO => [?]bBhHiIlLqQefdgmFDGO
@type_check_only
class _ufunc_11_ifcmo(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: _numeric | np.bool | npt.NDArray[_numeric | np.bool | np.object_]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> T: ...
    @overload  # scalar, int
    def __call__(
        self,
        x: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.int_: ...
    @overload  # scalar, float  (overlaps with int)
    def __call__(
        self,
        x: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64 | Any: ...
    @overload  # scalar, complex  (overlaps with float)
    def __call__(
        self,
        x: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.complex128 | Any: ...
    @overload  # 1d, ~int
    def __call__(
        self,
        x: Sequence[int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.int_]: ...
    @overload  # 1d, ~float
    def __call__(
        self,
        x: list[float],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64]: ...
    @overload  # 1d, ~complex
    def __call__(
        self,
        x: list[complex],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.complex128]: ...
    @overload  # 2d, ~int
    def __call__(
        self,
        x: Sequence[Sequence[int]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.int_]: ...
    @overload  # 2d, ~float
    def __call__(
        self,
        x: Sequence[list[float]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64]: ...
    @overload  # 2d, ~complex
    def __call__(
        self,
        x: Sequence[list[complex]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.complex128]: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: np.number](
        self,
        x: complex | _numeric,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> ScalarT: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: _numeric | np.object_](
        self,
        x: _Array[ShapeT, _numeric | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _numeric | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, Any]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: _numeric | np.object_](
        self,
        x: _NestedSequence[complex | _numeric],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[complex | _numeric],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.ndarray: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeNumericObj,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: _numeric | np.object_](
        self,
        x: _ArrayLikeNumericObj,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT] | Any: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeNumericObj,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_numeric | np.object_], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# ?bBhHiIlLqQO => ?bBhHiIlLqQO
@type_check_only
class _ufunc_11_bio(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: _to_integer | npt.NDArray[_to_integer | np.object_]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> T: ...
    @overload  # scalar, bool
    def __call__(
        self,
        x: bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.bool: ...
    @overload  # scalar, int (overlaps with bool)
    def __call__(
        self,
        x: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.int_ | Any: ...
    @overload  # 1d, bool
    def __call__(
        self,
        x: Sequence[bool],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.bool]: ...
    @overload  # 1d, ~int
    def __call__(
        self,
        x: list[int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.int_]: ...
    @overload  # 1d, +int
    def __call__(
        self,
        x: Sequence[int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.int_ | Any]: ...
    @overload  # 2d, bool
    def __call__(
        self,
        x: Sequence[Sequence[bool]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.bool]: ...
    @overload  # 2d, ~int
    def __call__(
        self,
        x: Sequence[list[int]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.int_]: ...
    @overload  # 2d, +int
    def __call__(
        self,
        x: Sequence[Sequence[int]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.int_ | Any]: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: _to_integer](
        self,
        x: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> ScalarT: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: _to_integer | np.object_](
        self,
        x: _Array[ShapeT, _to_integer | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_integer | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, Any]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: _to_integer | np.object_](
        self,
        x: _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.ndarray: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeInt_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # out=<given>
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: _to_integer | np.object_](
        self,
        x: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT] | Any: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_integer | np.object_], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# ?bBhHiIlLqQefdgO => ?bBhHiIlLqQefdgO
@type_check_only
class _ufunc_11_bifo(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: _to_floating | npt.NDArray[_to_floating | np.object_]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> T: ...
    @overload  # scalar, bool
    def __call__(
        self,
        x: bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.bool: ...
    @overload  # scalar, int (overlaps with bool)
    def __call__(
        self,
        x: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.int_ | Any: ...
    @overload  # scalar, float (overlaps with int)
    def __call__(
        self,
        x: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64 | Any: ...
    @overload  # 1d, bool
    def __call__(
        self,
        x: Sequence[bool],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.bool]: ...
    @overload  # 1d, ~int
    def __call__(
        self,
        x: list[int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.int_]: ...
    @overload  # 1d, ~float
    def __call__(
        self,
        x: list[float],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64]: ...
    @overload  # 1d, +float
    def __call__(
        self,
        x: Sequence[float],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64 | Any]: ...
    @overload  # 2d, bool
    def __call__(
        self,
        x: Sequence[Sequence[bool]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.bool]: ...
    @overload  # 2d, ~int
    def __call__(
        self,
        x: Sequence[list[int]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.int_]: ...
    @overload  # 2d, ~float
    def __call__(
        self,
        x: Sequence[list[float]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64]: ...
    @overload  # 2d, +float
    def __call__(
        self,
        x: Sequence[Sequence[float]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64 | Any]: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: _to_floating](
        self,
        x: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> ScalarT: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: _to_floating | np.object_](
        self,
        x: _Array[ShapeT, _to_floating | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_floating | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, Any]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: _to_floating | np.object_](
        self,
        x: _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.ndarray: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeFloat_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # out=<given>
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: _to_floating | np.object_](
        self,
        x: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT] | Any: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_floating | np.object_], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# ?bBhHiIlLqQefdgmFDGO => ?bBhHiIlLqQefdgmO, where F => f, D => d, G => g
@type_check_only
class _ufunc_11_bifcmo(_ufunc_11):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: _to_floating | np.timedelta64 | npt.NDArray[_to_floating | np.timedelta64 | np.object_]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> T: ...
    @overload  # Nd, c128 -> f64
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, np.complex128],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd, c64 -> f32
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, np.complex64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.float32]: ...
    @overload  # Nd, c160 -> f80
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, np.clongdouble],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.longdouble]: ...
    @overload  # scalar, c128 -> f64
    def __call__(
        self,
        x: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64: ...
    @overload  # scalar, c64 -> f32
    def __call__(
        self,
        x: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float32: ...
    @overload  # scalar, c160 -> f80
    def __call__(
        self,
        x: np.clongdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.longdouble: ...
    @overload  # scalar, bool
    def __call__(
        self,
        x: bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.bool: ...
    @overload  # scalar, int (overlaps with bool)
    def __call__(
        self,
        x: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.int_ | Any: ...
    @overload  # scalar, float | complex (overlaps with int)
    def __call__(
        self,
        x: float | complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.float64 | Any: ...
    @overload  # 1d, bool
    def __call__(
        self,
        x: Sequence[bool],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.bool]: ...
    @overload  # 1d, ~int
    def __call__(
        self,
        x: list[int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.int_]: ...
    @overload  # 1d, ~float | ~complex
    def __call__(
        self,
        x: list[float] | list[complex],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64]: ...
    @overload  # 1d, +complex
    def __call__(
        self,
        x: Sequence[complex],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.float64 | Any]: ...
    @overload  # 2d, bool
    def __call__(
        self,
        x: Sequence[Sequence[bool]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.bool]: ...
    @overload  # 2d, ~int
    def __call__(
        self,
        x: Sequence[list[int]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.int_]: ...
    @overload  # 2d, ~float | ~complex
    def __call__(
        self,
        x: Sequence[list[float]] | Sequence[list[complex]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64]: ...
    @overload  # 2d, +complex
    def __call__(
        self,
        x: Sequence[Sequence[complex]],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.float64 | Any]: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: _to_floating | np.timedelta64](
        self,
        x: complex | _to_numeric,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> ScalarT: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: _to_floating | np.timedelta64 | np.object_](
        self,
        x: _Array[ShapeT, _to_numeric],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_numeric | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, Any]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: _to_floating | np.object_](
        self,
        x: _NestedSequence[complex | _to_numeric],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[complex | _to_numeric],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.ndarray: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeNumericObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # out=<given>
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: _to_floating | np.object_](
        self,
        x: _ArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> npt.NDArray[ScalarT] | Any: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_floating | np.timedelta64 | np.object_], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# UT => ?;  identity=False
@type_check_only
class _ufunc_11_ut_b(_ufunc_11[Literal[False]]):  # type: ignore[misc]
    @override
    @overload  # Nd, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: np.ndarray[ShapeT, _DTypeString],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # scalar
    def __call__(
        self,
        x: str,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.bool: ...
    @overload  # scalar, out=...
    def __call__(
        self,
        x: str,
        /,
        *,
        out: EllipsisType,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array0D[np.bool]: ...
    @overload  # 1d  (`list` because `Sequence[str] :> str` would cause overlap)
    def __call__(
        self,
        x: list[str],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.bool]: ...
    @overload  # 2d
    def __call__(
        self,
        x: Sequence[list[str]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.bool]: ...
    @overload  # 3d
    def __call__(
        self,
        x: Sequence[Sequence[list[str]]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array3D[np.bool]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeStr_co | _ArrayLikeString_co,
        /,
        out: OutT,
        *,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...

    #
    @override
    @overload
    def at(self, a: np.ndarray[_Shape, _DTypeString], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# SUT => ?;  identity=False
@type_check_only
class _ufunc_11_sut_b(_ufunc_11[Literal[False]]):  # type: ignore[misc]
    @override
    @overload  # Nd, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: np.ndarray[ShapeT, np.dtype[np.character] | np.dtypes.StringDType],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # scalar
    def __call__(
        self,
        x: _CharLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.bool: ...
    @overload  # scalar, out=...
    def __call__(
        self,
        x: _CharLike_co,
        /,
        *,
        out: EllipsisType,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array0D[np.bool]: ...
    @overload  # 1d
    def __call__(
        self,
        x: Sequence[_CharLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.bool]: ...
    @overload  # 2d
    def __call__(
        self,
        x: Sequence[Sequence[_CharLike_co]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.bool]: ...
    @overload  # 3d
    def __call__(
        self,
        x: Sequence[Sequence[Sequence[_CharLike_co]]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array3D[np.bool]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeAnyString_co,
        /,
        out: OutT,
        *,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...

    #
    @override
    @overload
    def at(self, a: np.ndarray[_Shape, np.dtype[np.character] | np.dtypes.StringDType], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

# SUT => n;  identity=0
@type_check_only
class _ufunc_11_sut_i(_ufunc_11[Literal[0]]):  # type: ignore[misc]
    @override
    @overload  # Nd, known shape
    def __call__[ShapeT: _Shape](
        self,
        x: np.ndarray[ShapeT, np.dtype[np.character] | np.dtypes.StringDType],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> _Array[ShapeT, np.int_]: ...
    @overload  # scalar
    def __call__(
        self,
        x: _CharLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> np.int_: ...
    @overload  # scalar, out=...
    def __call__(
        self,
        x: _CharLike_co,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array0D[np.int_]: ...
    @overload  # 1d
    def __call__(
        self,
        x: Sequence[_CharLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array1D[np.int_]: ...
    @overload  # 2d
    def __call__(
        self,
        x: Sequence[Sequence[_CharLike_co]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array2D[np.int_]: ...
    @overload  # 3d
    def __call__(
        self,
        x: Sequence[Sequence[Sequence[_CharLike_co]]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> Array3D[np.int_]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x: _ArrayLikeAnyString_co,
        /,
        out: OutT,
        *,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...
    @overload  # x.__array_ufunc__(...) -> OutT
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs11],
    ) -> OutT: ...

    #
    @override
    @overload
    def at(self, a: np.ndarray[_Shape, np.dtype[np.character] | np.dtypes.StringDType], indices: _ArrayLikeInt, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[IxT, OutT](self, a: _CanUfuncAt1[IxT, OutT], indices: IxT, /) -> OutT: ...

isnat: Final[_ufunc_11_m_b] = ...
signbit: Final[_ufunc_11_f_b] = ...

isfinite: Final[_ufunc_11_bifgcm_b] = ...
isinf: Final[_ufunc_11_bifgcm_b] = ...
isnan: Final[_ufunc_11_bifgcm_b] = ...  # TODO: StringDType[?] support

logical_not: Final[_ufunc_11_bifgco_bo] = ...

bitwise_count: Final[_ufunc_11_io] = ...

spacing: Final[_ufunc_11_f] = ...

cbrt: Final[_ufunc_11_fo] = ...
deg2rad: Final[_ufunc_11_fo] = ...
degrees: Final[_ufunc_11_fo] = ...
fabs: Final[_ufunc_11_fo] = ...
rad2deg: Final[_ufunc_11_fo] = ...
radians: Final[_ufunc_11_fo] = ...

arccos: Final[_ufunc_11_fco] = ...
arccosh: Final[_ufunc_11_fco] = ...
arcsin: Final[_ufunc_11_fco] = ...
arcsinh: Final[_ufunc_11_fco] = ...
arctan: Final[_ufunc_11_fco] = ...
arctanh: Final[_ufunc_11_fco] = ...
cos: Final[_ufunc_11_fco] = ...
cosh: Final[_ufunc_11_fco] = ...
exp: Final[_ufunc_11_fco] = ...
exp2: Final[_ufunc_11_fco] = ...
expm1: Final[_ufunc_11_fco] = ...
log: Final[_ufunc_11_fco] = ...
log10: Final[_ufunc_11_fco] = ...
log1p: Final[_ufunc_11_fco] = ...
log2: Final[_ufunc_11_fco] = ...
rint: Final[_ufunc_11_fco] = ...
sin: Final[_ufunc_11_fco] = ...
sinh: Final[_ufunc_11_fco] = ...
sqrt: Final[_ufunc_11_fco] = ...
tan: Final[_ufunc_11_fco] = ...
tanh: Final[_ufunc_11_fco] = ...

conjugate: Final[_ufunc_11_ifco] = ...
conj = conjugate
reciprocal: Final[_ufunc_11_ifco] = ...
square: Final[_ufunc_11_ifco] = ...

sign: Final[_ufunc_11_ifcmo_ifco] = ...

positive: Final[_ufunc_11_ifcmo] = ...
negative: Final[_ufunc_11_ifcmo] = ...

invert: Final[_ufunc_11_bio] = ...

ceil: Final[_ufunc_11_bifo] = ...
floor: Final[_ufunc_11_bifo] = ...
trunc: Final[_ufunc_11_bifo] = ...

absolute: Final[_ufunc_11_bifcmo] = ...

isdecimal: Final[_ufunc_11_ut_b] = ...
isnumeric: Final[_ufunc_11_ut_b] = ...

isalnum: Final[_ufunc_11_sut_b] = ...
isalpha: Final[_ufunc_11_sut_b] = ...
isdigit: Final[_ufunc_11_sut_b] = ...
islower: Final[_ufunc_11_sut_b] = ...
isspace: Final[_ufunc_11_sut_b] = ...
istitle: Final[_ufunc_11_sut_b] = ...
isupper: Final[_ufunc_11_sut_b] = ...

str_len: Final[_ufunc_11_sut_i] = ...

# efdg => (efdg, i)
@type_check_only
class _ufunc_12_frexp(_ufunc_12):  # type: ignore[misc]
    @override
    @overload  # Nd, known dtype
    def __call__[ShapeT: _Shape, DTypeT: np.dtype[np.floating]](
        self,
        x: np.ndarray[ShapeT, DTypeT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[np.ndarray[ShapeT, DTypeT], _Array[ShapeT, np.int32]]: ...
    @overload  # Nd, +f64
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[_Array[ShapeT, np.float64], _Array[ShapeT, np.int32]]: ...
    @overload  # Nd, +f32
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[_Array[ShapeT, np.float32], _Array[ShapeT, np.int32]]: ...
    @overload  # Nd, +f16
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f16],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[_Array[ShapeT, np.float16], _Array[ShapeT, np.int32]]: ...
    @overload  # scalar, known dtype
    def __call__[ScalarT: np.floating](
        self,
        x: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[ScalarT, np.int32]: ...
    @overload  # scalar, float | +f64
    def __call__(
        self,
        x: float | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[np.float64, np.int32]: ...
    @overload  # scalar, +f32
    def __call__(
        self,
        x: _as_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[np.float32, np.int32]: ...
    @overload  # scalar, +f16
    def __call__(
        self,
        x: _as_f16,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[np.float16, np.int32]: ...
    @overload  # 1d, +float
    def __call__(
        self,
        x: Sequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[Array1D[np.float64], Array1D[np.int32]]: ...
    @overload  # 2d, +float
    def __call__(
        self,
        x: Sequence[Sequence[float]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[Array2D[np.float64], Array2D[np.int32]]: ...
    @overload  # out=<given>
    def __call__[OutT1: np.ndarray, OutT2: np.ndarray](
        self,
        x: _ArrayLikeFloat_co,
        /,
        out: tuple[OutT1, OutT2],
        *,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[OutT1, OutT2]: ...
    @overload  # out=<given>
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> OutT: ...
    @overload  # ?d, unknown dtype
    def __call__(
        self,
        x: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[Any]: ...

# efdg => (efdg, efdg)
@type_check_only
class _ufunc_12_modf(_ufunc_12):  # type: ignore[misc]
    @override
    @overload  # known shape, known scalar/array
    def __call__[T: np.floating | npt.NDArray[np.floating]](
        self,
        x: T,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[T]: ...
    @overload  # Nd, +f64
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[_Array[ShapeT, np.float64]]: ...
    @overload  # Nd, +f32
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[_Array[ShapeT, np.float32]]: ...
    @overload  # Nd, +f16
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _as_f16],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[_Array[ShapeT, np.float16]]: ...
    @overload  # scalar, float | +f64
    def __call__(
        self,
        x: float | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[np.float64]: ...
    @overload  # scalar, +f32
    def __call__(
        self,
        x: _as_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[np.float32]: ...
    @overload  # scalar, +f16
    def __call__(
        self,
        x: _as_f16,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[np.float16]: ...
    @overload  # 1d, +float
    def __call__(
        self,
        x: Sequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[Array1D[np.float64]]: ...
    @overload  # 2d, +float
    def __call__(
        self,
        x: Sequence[Sequence[float]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[Array2D[np.float64]]: ...
    @overload  # scalar, dtype=<known>
    def __call__[ScalarT: np.floating](
        self,
        x: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs11],
    ) -> _tuple2[ScalarT]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ShapeT: _Shape, ScalarT: np.floating](
        self,
        x: _Array[ShapeT, _to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[_Array[ShapeT, ScalarT]]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__[ShapeT: _Shape](
        self,
        x: _Array[ShapeT, _to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[_Array[ShapeT, Any]]: ...
    @overload  # Nd, dtype=<known>
    def __call__[ScalarT: np.floating](
        self,
        x: _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[npt.NDArray[ScalarT]]: ...
    @overload  # Nd, dtype=<unknown>
    def __call__(
        self,
        x: _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[np.ndarray]: ...
    @overload  # out=<given>
    def __call__[OutT1: np.ndarray, OutT2: np.ndarray](
        self,
        x: _ArrayLikeFloat_co,
        /,
        out: tuple[OutT1, OutT2],
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> tuple[OutT1, OutT2]: ...
    @overload  # out=<given>
    def __call__[OutT](
        self,
        x: _CanUfuncCall1[OutT],
        /,
        out: object | None = None,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> OutT: ...
    @overload  # ?d, dtype=<known>
    def __call__[ScalarT: np.floating](
        self,
        x: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[npt.NDArray[ScalarT] | Any]: ...  # `| Any` because of overlap
    @overload  # ?d, dtype=<unknown>
    def __call__(
        self,
        x: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs12],
    ) -> _tuple2[Any]: ...

frexp: Final[_ufunc_12_frexp] = ...
modf: Final[_ufunc_12_modf] = ...

# ?bBhHiIlLqQefdgFDGOSUVT, ?bBhHiIlLqQefdgFDGOSUVT => ?O;  (also supports `mM` input)
@type_check_only
class _ufunc_21_logical[IdT: bool](_ufunc_21[IdT]):  # type: ignore[misc]
    @override
    @overload  # 0d, 0d
    def __call__(
        self,
        x1: _ScalarLike_co,
        x2: _ScalarLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d, Nd
    def __call__[ShapeT: _Shape](
        self,
        x1: _ScalarLike_co,
        x2: np.ndarray[ShapeT, _DTypeNonObject],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # Nd, 0d
    def __call__[ShapeT: _Shape](
        self,
        x1: np.ndarray[ShapeT, _DTypeNonObject],
        x2: _ScalarLike_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # ?d, Nd  (workaround)
    def __call__(
        self,
        x1: np.ndarray[_JustND, _DTypeNonObject],
        x2: np.ndarray[Any, _DTypeNonObject],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # Nd, Nd
    def __call__[AnyShapeT: (_0D, _1D, _2D, _3D, _4D)](
        self,
        x1: np.ndarray[AnyShapeT, _DTypeNonObject],
        x2: np.ndarray[AnyShapeT, _DTypeNonObject],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[AnyShapeT, np.bool]: ...
    @overload  # >0d, >=0d
    def __call__(
        self,
        x1: np.ndarray[Any, _DTypeNonObject] | _NestedSequence[_ScalarLike_co],
        x2: _NativeArrayUnlikeObject,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # >=0d, >0d
    def __call__(
        self,
        x1: _NativeArrayUnlikeObject,
        x2: np.ndarray[Any, _DTypeNonObject] | _NestedSequence[_ScalarLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # >0d object_, >0d object_
    def __call__[T1, T2](
        self,
        x1: npt.NDArray[np.object_[T1]],
        x2: npt.NDArray[np.object_[T2]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[T1 | T2]]: ...
    @overload  # >0d object_, >=0d
    def __call__[T](
        self,
        x1: npt.NDArray[np.object_[T]],
        x2: _NativeArrayLike_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[T | Any]]: ...
    @overload  # >=0d, >0d object_
    def __call__[T](
        self,
        x1: _NativeArrayLike_co,
        x2: npt.NDArray[np.object_[T]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[T | Any]]: ...
    @overload  # >=0d, >=0d, out=...
    def __call__(
        self,
        x1: _ArrayUnlikeObject,
        x2: _ArrayUnlikeObject,
        /,
        *,
        out: EllipsisType,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        out: OutT,
        *,
        dtype: _DTypeLikeBool | _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # +object, +object (overlaps with, well, everything...)
    def __call__(
        self,
        x1: object,
        x2: object,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...

    #
    @override
    @overload  # 0d, 0d
    def outer(
        self,
        x1: _ScalarLike_co,
        x2: _ScalarLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # ?d, Nd  (workaround)
    def outer(
        self,
        x1: np.ndarray[_JustND, _DTypeNonObject],
        x2: np.ndarray[Any, _DTypeNonObject],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # Nd, ?d  (workaround)
    def outer(
        self,
        x1: np.ndarray[Any, _DTypeNonObject],
        x2: np.ndarray[_JustND, _DTypeNonObject],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # 1d, 1d
    def outer(
        self,
        x1: np.ndarray[_1D, _DTypeNonObject],
        x2: np.ndarray[_1D, _DTypeNonObject],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, np.bool]: ...
    @overload  # >0d, >=0d
    def outer(
        self,
        x1: np.ndarray[Any, _DTypeNonObject] | _NestedSequence[_ScalarLike_co],
        x2: _NativeArrayUnlikeObject,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # >=0d, >0d
    def outer(
        self,
        x1: _NativeArrayUnlikeObject,
        x2: np.ndarray[Any, _DTypeNonObject] | _NestedSequence[_ScalarLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # >0d object_, >0d object_
    def outer[T1, T2](
        self,
        x1: npt.NDArray[np.object_[T1]],
        x2: npt.NDArray[np.object_[T2]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[T1 | T2]]: ...
    @overload  # >0d object, >=0d
    def outer[T](
        self,
        x1: npt.NDArray[np.object_[T]],
        x2: _NativeArrayLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[T | Any]]: ...
    @overload  # >=0d, >0d object
    def outer[T](
        self,
        x1: _NativeArrayLike_co,
        x2: npt.NDArray[np.object_[T]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[T | Any]]: ...
    @overload  # >=0d, >=0d, out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        *,
        out: OutT,
        dtype: _DTypeLikeBool | _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # >=0d, >=0d
    def outer(
        self,
        x1: _NativeArrayUnlikeObject,
        x2: _NativeArrayUnlikeObject,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool] | Any: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # >=0d, >=0d  (fallback)
    def outer(
        self,
        x1: _ArrayUnlikeObject,
        x2: _ArrayUnlikeObject,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool] | Any: ...
    @overload  # +object, +object (overlaps with everything...)
    def outer(
        self,
        x1: object,
        x2: object,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeObject | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...

    #
    @override
    @overload
    def at(self, a: np.ndarray, indices: _ArrayLikeInt, b: npt.ArrayLike, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d  (workaround)
    def reduce(  # pyrefly:ignore[bad-override]
        self,
        array: np.ndarray[_JustND, _DTypeNonObject],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool] | Any: ...
    @overload  # 1d
    def reduce(
        self,
        array: np.ndarray[_1D, _DTypeNonObject],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.bool: ...
    @overload  # 2d
    def reduce(
        self,
        array: np.ndarray[_2D, _DTypeNonObject],
        /,
        axis: int | tuple[int] = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[np.bool]: ...
    @overload  # Nd, keepdims=True
    def reduce[ShapeT: _Shape](
        self,
        array: np.ndarray[ShapeT, _DTypeNonObject],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # unknown shape, not object_
    def reduce(
        self,
        array: _ArrayUnlikeObject,
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool] | Any: ...
    @overload  # unknown shape, not object_, axis=None
    def reduce(
        self,
        array: _ArrayUnlikeObject,
        /,
        axis: None,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.bool: ...
    @overload  # unknown shape, not object_ keepdims=True
    def reduce(
        self,
        array: _ArrayUnlikeObject,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # unknown shape, not object_, out=...
    def reduce(
        self,
        array: _ArrayUnlikeObject,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: EllipsisType,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # unknown shape, object_
    def reduce[T](
        self,
        array: npt.NDArray[np.object_[T]],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: _DTypeLikeObject | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: T = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.object_[T]] | Any: ...
    @overload  # unknown shape, object_, axis=None
    def reduce[T](
        self,
        array: npt.NDArray[np.object_[T]],
        /,
        axis: None,
        dtype: _DTypeLikeObject | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: T = ...,
        where: _ArrayLikeBool_co = True,
    ) -> T: ...
    @overload  # unknown shape, object_ keepdims=True
    def reduce[T](
        self,
        array: npt.NDArray[np.object_[T]],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeObject | None = None,
        *,
        out: None = None,
        keepdims: Literal[True],
        initial: T = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.object_[T]]: ...
    @overload  # unknown shape, object_, out=...
    def reduce[T](
        self,
        array: npt.NDArray[np.object_[T]],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: EllipsisType,
        keepdims: bool = False,
        initial: T = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.object_[T]]: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: npt.ArrayLike,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeBool | _DTypeLikeObject | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # known shape
    def reduceat[ShapeT: _Shape](  # pyrefly:ignore[bad-override]
        self,
        array: np.ndarray[ShapeT, _DTypeNonObject],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # known shape, object_
    def reduceat[ShapeT: _Shape, T](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, np.object_[T]],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeObject | None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.object_[T]]: ...
    @overload  # unknown shape
    def reduceat(
        self,
        array: _ArrayUnlikeObject,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # out=<given>
    def reduceat[OutT: np.ndarray](
        self,
        array: npt.ArrayLike,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | _DTypeLikeObject | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # known shape
    def segmented_reduce[ShapeT: _Shape](  # pyrefly:ignore[bad-override]
        self,
        array: np.ndarray[ShapeT, _DTypeNonObject],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # known shape, object_
    def segmented_reduce[ShapeT: _Shape, T](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, np.object_[T]],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeObject | None = None,
        *,
        out: None = None,
        initial: T = ...,
    ) -> _Array[ShapeT, np.object_[T]]: ...
    @overload  # unknown shape
    def segmented_reduce(
        self,
        array: _ArrayUnlikeObject,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: np.ndarray](
        self,
        array: npt.ArrayLike,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | _DTypeLikeObject | None = None,
        *,
        out: OutT,
        initial: _IntLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _IntLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # known shape
    def accumulate[ShapeT: _Shape](  # pyrefly:ignore[bad-override]
        self,
        array: np.ndarray[ShapeT, _DTypeNonObject],
        /,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # known shape, OBJECT_
    def accumulate[ShapeT: _Shape, T](
        self,
        array: _Array[ShapeT, np.object_[T]],
        /,
        axis: int = 0,
        dtype: _DTypeLikeObject | None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.object_[T]]: ...
    @overload  # unknown shape
    def accumulate(
        self,
        array: _ArrayUnlikeObject,
        /,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # out=<given>
    def accumulate[OutT: np.ndarray](
        self,
        array: npt.ArrayLike,
        /,
        axis: int = 0,
        dtype: _DTypeLikeBool | _DTypeLikeObject | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# ?bBhHiIlLqQefdgFDGMmOSUT => ?O
# NOTE: These theoretically also supports O => O but that's an unlikely usecase because
# that'd require something incompatible with `bool` or `np.bool` to be returned from the
# respective "rich" comparison dunder methods of the underlying python objects.
# So for the sake of simplicity we assume that all `np.generic` are accepted and that
# the output dtype is always `np.bool`.
@type_check_only
class _ufunc_21_cmp(_ufunc_21[None]):  # type: ignore[misc]
    # TODO(@jorenham): shape-typing

    @override
    @overload  # 0d, 0d
    def __call__(
        self,
        x1: _ScalarLike_co,
        x2: _ScalarLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d, Nd
    def __call__[ShapeT: _Shape](
        self,
        x1: _ScalarLike_co,
        x2: np.ndarray[ShapeT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # Nd, 0d
    def __call__[ShapeT: _Shape](
        self,
        x1: np.ndarray[ShapeT],
        x2: _ScalarLike_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # ?d, Nd  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[Any],
        x2: np.ndarray,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # Nd, Nd
    def __call__[AnyShapeT: (_0D, _1D, _2D, _3D, _4D)](
        self,
        x1: np.ndarray[AnyShapeT],
        x2: np.ndarray[AnyShapeT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[AnyShapeT, np.bool]: ...
    @overload  # >0d, >=0d
    def __call__(
        self,
        x1: np.ndarray | _NestedSequence[_ScalarLike_co],
        x2: _NativeArrayLike_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # >=0d, >0d
    def __call__(
        self,
        x1: _NativeArrayLike_co,
        x2: np.ndarray | _NestedSequence[_ScalarLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # >=0d, >=0d, out=...
    def __call__(
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        *,
        out: EllipsisType,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        out: OutT,
        *,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...

    #
    @override
    @overload  # 0d, 0d
    def outer(
        self,
        x1: _ScalarLike_co,
        x2: _ScalarLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # ?d, Nd  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[Any],
        x2: np.ndarray,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # Nd, ?d  (workaround)
    def outer(
        self,
        x1: np.ndarray,
        x2: _ArrayJustND[Any],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # 1d, 1d
    def outer(
        self,
        x1: np.ndarray[_1D],
        x2: np.ndarray[_1D],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, np.bool]: ...
    @overload  # >0d, >=0d
    def outer(
        self,
        x1: np.ndarray | _NestedSequence[_ScalarLike_co],
        x2: _NativeArrayLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # >=0d, >0d
    def outer(
        self,
        x1: _NativeArrayLike_co,
        x2: np.ndarray | _NestedSequence[_ScalarLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # >=0d, >=0d, out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        *,
        out: OutT,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # >=0d, >=0d
    def outer(
        self,
        x1: _NativeArrayLike_co,
        x2: _NativeArrayLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool] | Any: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # >=0d, >=0d  (fallback)
    def outer(
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        *,
        out: None = None,
        dtype: _DTypeLikeBool | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool] | Any: ...

    #
    @override
    @overload
    def at(self, a: np.ndarray, indices: _ArrayLikeInt, b: npt.ArrayLike, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d  (workaround)
    def reduce(  # pyrefly:ignore[bad-override]
        self,
        array: _Array[_JustND, np.bool],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool] | np.bool: ...
    @overload  # 1d
    def reduce(
        self,
        array: Array1D[np.bool],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.bool: ...
    @overload  # 2d
    def reduce(
        self,
        array: Array2D[np.bool],
        /,
        axis: int | tuple[int] = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[np.bool]: ...
    @overload  # Nd, keepdims=True
    def reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.bool],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # unknown shape
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool] | np.bool: ...
    @overload  # unknown shape, axis=None
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: None,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.bool: ...
    @overload  # unknown shape, keepdims=True
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # unknown shape, out=...
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: EllipsisType,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # known shape
    def reduceat[ShapeT: _Shape](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, np.bool],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # unknown shape
    def reduceat(
        self,
        array: _ArrayLikeBool_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # out=<given>
    def reduceat[OutT: np.ndarray](
        self,
        array: _ArrayLikeBool_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # known shape
    def segmented_reduce[ShapeT: _Shape](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, np.bool],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # unknown shape
    def segmented_reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeBool_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: OutT,
        initial: _IntLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _IntLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # known shape
    def accumulate[ShapeT: _Shape](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, np.bool],
        /,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # unknown shape
    def accumulate(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # out=<given>
    def accumulate[OutT: np.ndarray](
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int = 0,
        dtype: _DTypeLikeBool | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# efdg, il => efdg
@type_check_only
class _ufunc_21_ldexp(_ufunc_21[None]):  # type: ignore[misc]
    @override
    @overload  # 0d T@floating, 0d
    def __call__[ScalarT: np.floating](
        self,
        x1: ScalarT,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float | +f64, 0d
    def __call__(
        self,
        x1: float | _as_f64,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f32, 0d
    def __call__(
        self,
        x1: _as_f32,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f16, 0d
    def __call__(
        self,
        x1: _as_f16,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float16: ...
    @overload  # ?d T@floating, Nd +int  (workaround)
    def __call__[FloatT: np.floating](
        self,
        x1: _ArrayJustND[FloatT],
        x2: npt.NDArray[_to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[FloatT]: ...
    @overload  # Nd T@floating, ?d +int  (workaround)
    def __call__[FloatT: np.floating](
        self,
        x1: npt.NDArray[FloatT],
        x2: _ArrayJustND[_to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[FloatT]: ...
    @overload  # Nd T@floating, Nd +int
    def __call__[AnyShapeT: (_1D, _2D, _3D, _4D), FloatT: np.floating](
        self,
        x1: _Array[AnyShapeT, FloatT],
        x2: _Array[AnyShapeT, _to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[AnyShapeT, FloatT]: ...
    @overload  # Nd T@floating, 0d +int
    def __call__[ShapeT: _Shape, FloatT: np.floating](
        self,
        x1: _Array[ShapeT, FloatT],
        x2: _IntLike_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # 0d T@floating, Nd +int
    def __call__[ShapeT: _Shape, FloatT: np.floating](
        self,
        x1: FloatT,
        x2: _Array[ShapeT, _to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # 0d float, Nd +int
    def __call__[ShapeT: _Shape](
        self,
        x1: float,
        x2: _Array[ShapeT, _to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # >0d T@floating, >=0d
    def __call__[ScalarT: np.floating](
        self,
        x1: npt.NDArray[ScalarT] | _NestedSequence[ScalarT],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # >0d +f64, >=0d
    def __call__(
        self,
        x1: npt.NDArray[_as_f64] | _NestedSequence[float | _as_f64],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # >0d +f32, >=0d
    def __call__(
        self,
        x1: npt.NDArray[_as_f32] | _NestedSequence[_as_f32],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # >0d +f16, >=0d
    def __call__(
        self,
        x1: npt.NDArray[_as_f16] | _NestedSequence[_as_f16],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float16]: ...
    @overload  # >=0d T@floating, >0d
    def __call__[ScalarT: np.floating](
        self,
        x1: _NativeArrayLike[ScalarT],
        x2: npt.NDArray[_to_integer] | _NestedSequence[_IntLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # >=0d +f64, >0d
    def __call__(
        self,
        x1: _NativeDualArrayLike[_as_f64, float],
        x2: npt.NDArray[_to_integer] | _NestedSequence[_IntLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # >=0d +f32, >0d
    def __call__(
        self,
        x1: _NativeArrayLike[_as_f32],
        x2: npt.NDArray[_to_integer] | _NestedSequence[_IntLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # >=0d +f32, >0d
    def __call__(
        self,
        x1: _NativeArrayLike[_as_f16],
        x2: npt.NDArray[_to_integer] | _NestedSequence[_IntLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float16]: ...
    @overload  # >=0d T@floating, >=0d, out=...
    def __call__[ScalarT: np.floating](
        self,
        x1: _ArrayLike[ScalarT],
        x2: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # >=0d +f64, >=0d, out=...
    def __call__(
        self,
        x1: _DualArrayLike[np.dtype[_as_f64], float],
        x2: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # >=0d +f32, >=0d, out=...
    def __call__(
        self,
        x1: _ArrayLike[_as_f32],
        x2: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # >=0d +f16, >=0d, out=...
    def __call__(
        self,
        x1: _ArrayLike[_as_f16],
        x2: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float16]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeInt_co,
        /,
        out: OutT,
        *,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...

    #
    @override
    @overload  # 0d T@floating, 0d
    def outer[ScalarT: np.floating](  # pyrefly:ignore[bad-override]
        self,
        x1: ScalarT,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float | +f64, 0d
    def outer(
        self,
        x1: float | _as_f64,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f32, 0d
    def outer(
        self,
        x1: _as_f32,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f16, 0d
    def outer(
        self,
        x1: _as_f16,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float16: ...
    @overload  # ?d T, Nd  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyFloatT],
        x2: npt.NDArray[_to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyFloatT]: ...
    @overload  # Nd T, ?d  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyFloatT],
        x2: _ArrayJustND[_to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyFloatT]: ...
    @overload  # 1d T, 1d
    def outer(
        self,
        x1: Array1D[_AnyFloatT],
        x2: Array1D[_to_integer],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, _AnyFloatT]: ...
    @overload  # >0d T@floating, >=0d
    def outer[ScalarT: np.floating](
        self,
        x1: npt.NDArray[ScalarT] | _NestedSequence[ScalarT],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # >0d +f64, >=0d
    def outer(
        self,
        x1: npt.NDArray[_as_f64] | _NestedSequence[float | _as_f64],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # >0d +f32, >=0d
    def outer(
        self,
        x1: npt.NDArray[_as_f32] | _NestedSequence[_as_f32],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # >0d +f16, >=0d
    def outer(
        self,
        x1: npt.NDArray[_as_f16] | _NestedSequence[_as_f16],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float16]: ...
    @overload  # >=0d T@floating, >0d
    def outer[ScalarT: np.floating](
        self,
        x1: _NativeArrayLike[ScalarT],
        x2: npt.NDArray[_to_integer] | _NestedSequence[_IntLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # >=0d +f64, >0d
    def outer(
        self,
        x1: _NativeDualArrayLike[_as_f64, float],
        x2: npt.NDArray[_to_integer] | _NestedSequence[_IntLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # >=0d +f32, >0d
    def outer(
        self,
        x1: _NativeArrayLike[_as_f32],
        x2: npt.NDArray[_to_integer] | _NestedSequence[_IntLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # >=0d +f16, >0d
    def outer(
        self,
        x1: _NativeArrayLike[_as_f16],
        x2: npt.NDArray[_to_integer] | _NestedSequence[_IntLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float16]: ...
    @overload  # >=0d T@floating, >=0d, out=...
    def outer[ScalarT: np.floating](
        self,
        x1: _ArrayLike[ScalarT],
        x2: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # >=0d +f64, >=0d, out=...
    def outer(
        self,
        x1: _DualArrayLike[np.dtype[_as_f64], float],
        x2: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # >=0d +f32, >=0d, out=...
    def outer(
        self,
        x1: _ArrayLike[_as_f32],
        x2: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # >=0d +f16, >=0d, out=...
    def outer(
        self,
        x1: _ArrayLike[_as_f16],
        x2: _ArrayLikeInt_co,
        /,
        *,
        out: EllipsisType,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float16]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeInt_co,
        /,
        out: OutT,
        *,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_floating], indices: _ArrayLikeInt, b: _ArrayLikeInt_co, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # unknown shape, +f64
    def reduce(  # pyrefly:ignore[bad-override]
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | np.float64: ...
    @overload  # unknown shape, +f64, axis=None
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float64: ...
    @overload  # unknown shape, +f64, keepdims=True
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # unknown shape, +f64, out=...
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # unknown shape, +f32
    def reduce(
        self,
        array: _ArrayLike[_as_f32],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float32] | np.float32: ...
    @overload  # unknown shape, +f32, axis=None
    def reduce(
        self,
        array: _ArrayLike[_as_f32],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float32: ...
    @overload  # unknown shape, +f32, keepdims=True
    def reduce(
        self,
        array: _ArrayLike[_as_f32],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float32]: ...
    @overload  # unknown shape, +f32, out=...
    def reduce(
        self,
        array: _ArrayLike[_as_f32],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float32]: ...
    @overload  # unknown shape, +f16
    def reduce(
        self,
        array: _ArrayLike[_as_f16],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float16] | np.float16: ...
    @overload  # unknown shape, +f16, axis=None
    def reduce(
        self,
        array: _ArrayLike[_as_f16],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float16: ...
    @overload  # unknown shape, +f16, keepdims=True
    def reduce(
        self,
        array: _ArrayLike[_as_f16],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float16]: ...
    @overload  # unknown shape, +f16, out=...
    def reduce(
        self,
        array: _ArrayLike[_as_f16],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float16]: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeInt,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    @override
    def reduceat(self, array: Never, /, indices: Never) -> Never: ...  # pyrefly:ignore[bad-override]
    @override
    def segmented_reduce(self, array: Never, /, starts: Never, stops: Never) -> Never: ...  # pyrefly:ignore[bad-override]
    @override
    def accumulate(self, array: Never, /) -> Never: ...  # pyrefly:ignore[bad-override]

# dgDG, dgDG => dgDG
@type_check_only
class _ufunc_21_float_power(_ufunc_21[None]):  # type: ignore[misc]
    @override
    @overload  # 0d +f64, 0d +f64
    def __call__(
        self,
        x1: float | _to_f64,
        x2: float | _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f80, 0d +f80
    def __call__(
        self,
        x1: np.longdouble,
        x2: float | _to_floating,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d +f80, 0d ~f80
    def __call__(
        self,
        x1: float | _to_floating,
        x2: np.longdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d ~c128, 0d +c128
    def __call__(
        self,
        x1: np.complex128 | np.complex64,
        x2: complex | _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def __call__(
        self,
        x1: complex | _to_c128,
        x2: np.complex128 | np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c160, 0d +c160
    def __call__(
        self,
        x1: np.clongdouble,
        x2: complex | _to_number,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.clongdouble: ...
    @overload  # 0d +c160, 0d ~c160
    def __call__(
        self,
        x1: complex | _to_number,
        x2: np.clongdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.clongdouble: ...
    @overload  # 0d ~f80, 0d ~c
    def __call__(
        self,
        x1: np.longdouble,
        x2: np.complexfloating,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.clongdouble: ...
    @overload  # 0d ~c, 0d ~f80
    def __call__(
        self,
        x1: np.complexfloating,
        x2: np.longdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.clongdouble: ...
    @overload  # 0d +complex, 0d +complex  (unavoidable overlap with first overload)
    def __call__(
        self,
        x1: complex,
        x2: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[ScalarT: _from_f64](
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?  (fallback)
    def __call__(
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: type[complex] | str | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d +f64, Nd +f64  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_to_f64],
        x2: npt.NDArray[_to_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # Nd +f64, ?d +f64  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_to_f64],
        x2: _ArrayJustND[_to_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # Nd +f64, Nd +f64
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _to_f64],
        x2: _Array[_AnyShapeT, _to_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_AnyShapeT, np.float64]: ...
    @overload  # Nd +f64, 0d +f64
    def __call__[ShapeT: _Shape](
        self,
        x1: _Array[ShapeT, _to_f64],
        x2: _to_f64 | float,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # 0d +f64, Nd +f64
    def __call__[ShapeT: _Shape](
        self,
        x1: _to_f64 | float,
        x2: _Array[ShapeT, _to_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # ?d +f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f80, ?d +f80
    def __call__(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d +f80, ?d ~f80
    def __call__(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d ~c128, ?d +c128
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex128 | np.complex64] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128 | np.complex64] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c160, ?d +c160
    def __call__(
        self,
        x1: _NativeArrayLike[np.clongdouble],
        x2: _NativeArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.clongdouble]: ...
    @overload  # ?d +c160, ?d ~c160
    def __call__(
        self,
        x1: _NativeArrayLikeNumber_co,
        x2: _NativeArrayLike[np.clongdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.clongdouble]: ...
    @overload  # ?d ~f80, ?d ~c
    def __call__(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLike[np.complexfloating] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.clongdouble]: ...
    @overload  # ?d ~c, ?d ~f80
    def __call__(
        self,
        x1: _NativeArrayLike[np.complexfloating] | _NestedList[complex],
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.clongdouble]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def __call__[ScalarT: _from_f64](
        self,
        x1: _NativeArrayLikeNumber_co,
        x2: _NativeArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumber_co,
        x2: _ArrayLikeNumber_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLikeNumber_co,
        x2: _NativeArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: type[complex] | str | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeNumber_co,
        x2: _ArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: type[complex] | str | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    # keep in sync with `__call__`
    @override
    @overload  # 0d +f64, 0d +f64
    def outer(  # pyrefly:ignore[bad-override]
        self,
        x1: float | _to_f64,
        x2: float | _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f80, 0d +f80
    def outer(
        self,
        x1: np.longdouble,
        x2: float | _to_floating,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d +f80, 0d ~f80
    def outer(
        self,
        x1: float | _to_floating,
        x2: np.longdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d ~c128, 0d +c128
    def outer(
        self,
        x1: np.complex128 | np.complex64,
        x2: complex | _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def outer(
        self,
        x1: complex | _to_c128,
        x2: np.complex128 | np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c160, 0d +c160
    def outer(
        self,
        x1: np.clongdouble,
        x2: complex | _to_number,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.clongdouble: ...
    @overload  # 0d +c160, 0d ~c160
    def outer(
        self,
        x1: complex | _to_number,
        x2: np.clongdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.clongdouble: ...
    @overload  # 0d ~f80, 0d ~c
    def outer(
        self,
        x1: np.longdouble,
        x2: np.complexfloating,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.clongdouble: ...
    @overload  # 0d ~c, 0d ~f80
    def outer(
        self,
        x1: np.complexfloating,
        x2: np.longdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.clongdouble: ...
    @overload  # 0d +complex, 0d +complex  (unavoidable overlap with first overload)
    def outer(
        self,
        x1: complex,
        x2: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[ScalarT: _from_f64](
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?  (fallback)
    def outer(
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: type[complex] | str | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d +f64, Nd +f64  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_to_f64],
        x2: npt.NDArray[_to_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # Nd +f64, ?d +f64  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_to_f64],
        x2: _ArrayJustND[_to_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # 1d +f64, 1d +f64
    def outer(
        self,
        x1: Array1D[_to_f64],
        x2: Array1D[_to_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, np.float64]: ...
    @overload  # ?d ~c128, Nd ~c128  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[np.complex128 | np.complex64],
        x2: npt.NDArray[np.complex128 | np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # Nd ~c128, ?d ~c128  (workaround)
    def outer(
        self,
        x1: npt.NDArray[np.complex128 | np.complex64],
        x2: _ArrayJustND[np.complex128 | np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # 1d ~c128, 1d ~c128
    def outer(
        self,
        x1: Array1D[np.complex128 | np.complex64],
        x2: Array1D[np.complex128 | np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, np.complex128]: ...
    @overload  # ?d +f64, ?d +f64
    def outer(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f80, ?d +f80
    def outer(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d +f80, ?d ~f80
    def outer(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d ~c128, ?d +c128
    def outer(
        self,
        x1: _NativeArrayLike[np.complex128 | np.complex64] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128 | np.complex64] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c160, ?d +c160
    def outer(
        self,
        x1: _NativeArrayLike[np.clongdouble],
        x2: _NativeArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.clongdouble]: ...
    @overload  # ?d +c160, ?d ~c160
    def outer(
        self,
        x1: _NativeArrayLikeNumber_co,
        x2: _NativeArrayLike[np.clongdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.clongdouble]: ...
    @overload  # ?d ~f80, ?d ~c
    def outer(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLike[np.complexfloating] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.clongdouble]: ...
    @overload  # ?d ~c, ?d ~f80
    def outer(
        self,
        x1: _NativeArrayLike[np.complexfloating] | _NestedList[complex],
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.clongdouble]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def outer[ScalarT: _from_f64](
        self,
        x1: _NativeArrayLikeNumber_co,
        x2: _NativeArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumber_co,
        x2: _ArrayLikeNumber_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeArrayLikeNumber_co,
        x2: _NativeArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: type[complex] | str | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: _ArrayLikeNumber_co,
        x2: _ArrayLikeNumber_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: type[complex] | str | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[np.inexact], indices: _ArrayLikeInt, b: _ArrayLikeNumber_co, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d T  (workaround)
    def reduce[ScalarT: _from_f64](  # pyrefly:ignore[bad-override]
        self,
        array: _ArrayJustND[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # 1d T
    def reduce[ScalarT: _from_f64](
        self,
        array: Array1D[ScalarT],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # 2d T
    def reduce[ScalarT: _from_f64](
        self,
        array: Array2D[ScalarT],
        /,
        axis: int | tuple[int] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[ScalarT]: ...
    @overload  # Nd T, keepdims=True
    def reduce[ShapeT: _Shape, ScalarT: _from_f64](
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def reduce[ScalarT: _from_f64](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # known scalar type, axis=None
    def reduce[ScalarT: _from_f64](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # known scalar type, keepdims=True
    def reduce[ScalarT: _from_f64](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +f64
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_to_f64], float],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | Any: ...
    @overload  # +f64, axis=None
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_to_f64], float],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float64: ...
    @overload  # +f64, keepdims=True
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_to_f64], float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~c128
    def reduce(
        self,
        array: _ArrayLike[np.complex64] | _NestedList[complex],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128] | Any: ...
    @overload  # ~c128, axis=None
    def reduce(
        self,
        array: _ArrayLike[np.complex64] | _NestedList[complex],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.complex128: ...
    @overload  # ~c128, keepdims=True
    def reduce(
        self,
        array: _ArrayLike[np.complex64] | _NestedList[complex],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduce[ScalarT: _from_f64](
        self,
        array: _ArrayLikeNumber_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # dtype=<unknown>
    def reduce(
        self,
        array: _ArrayLikeNumber_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[Any] | Any: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeNumber_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def reduceat[ShapeT: _Shape, ScalarT: _from_f64](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +f64
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _to_f64],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd ~c128
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.complex64],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.complex128]: ...
    @overload  # known scalar type
    def reduceat[ScalarT: _from_f64](
        self,
        array: _ArrayLike[ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~f64
    def reduceat(
        self,
        array: _DualArrayLike[np.dtype[_to_f64], float],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~c128
    def reduceat(
        self,
        array: _ArrayLike[np.complex64] | _NestedList[complex],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduceat[ScalarT: _from_f64](
        self,
        array: _ArrayLikeNumber_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def reduceat(
        self,
        array: _ArrayLikeNumber_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def reduceat[OutT: npt.NDArray[_to_floating]](
        self,
        array: _ArrayLikeNumber_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def segmented_reduce[ShapeT: _Shape, ScalarT: _from_f64](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +f64
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _to_f64],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd ~c128
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.complex64],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> _Array[ShapeT, np.complex128]: ...
    @overload  # known scalar type
    def segmented_reduce[ScalarT: _from_f64](
        self,
        array: _ArrayLike[ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~f64
    def segmented_reduce(
        self,
        array: _DualArrayLike[np.dtype[_to_f64], float],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~c128
    def segmented_reduce(
        self,
        array: _ArrayLike[np.complex64] | _NestedList[complex],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def segmented_reduce[ScalarT: _from_f64](
        self,
        array: _ArrayLikeNumber_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def segmented_reduce(
        self,
        array: _ArrayLikeNumber_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: npt.NDArray[_to_floating]](
        self,
        array: _ArrayLikeNumber_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        initial: _NumberLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _NumberLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def accumulate[ShapeT: _Shape, ScalarT: _from_f64](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +f64
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _to_f64],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd ~c128
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.complex64],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.complex128]: ...
    @overload  # known scalar type
    def accumulate[ScalarT: _from_f64](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~f64
    def accumulate(
        self,
        array: _DualArrayLike[np.dtype[_to_f64], float],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~c128
    def accumulate(
        self,
        array: _ArrayLike[np.complex64] | _NestedList[complex],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def accumulate[ScalarT: _from_f64](
        self,
        array: _ArrayLikeNumber_co,
        /,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def accumulate(
        self,
        array: _ArrayLikeNumber_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def accumulate[OutT: npt.NDArray[_to_floating]](
        self,
        array: _ArrayLikeNumber_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# efdg => efdg
#
# promotion table:
#
#       b8   i8   u8  i16  u16  i32  u32  i64  u64  f16  f32  f64  f80
# b8   f16  f16  f16  f32  f32  f64  f64  f64  f64  f16  f32  f64  f80
# i8   f16  f16  f16  f32  f32  f64  f64  f64  f64  f16  f32  f64  f80
# u8   f16  f16  f16  f32  f32  f64  f64  f64  f64  f16  f32  f64  f80
# i16  f32  f32  f32  f32  f32  f64  f64  f64  f64  f32  f32  f64  f80
# u16  f32  f32  f32  f32  f32  f64  f64  f64  f64  f32  f32  f64  f80
# i32  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f80
# u32  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f80
# i64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f80
# u64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f80
# f16  f16  f16  f16  f32  f32  f64  f64  f64  f64  f16  f32  f64  f80
# f32  f32  f32  f32  f32  f32  f64  f64  f64  f64  f32  f32  f64  f80
# f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f64  f80
# f80  f80  f80  f80  f80  f80  f80  f80  f80  f80  f80  f80  f80  f80
@type_check_only
class _ufunc_21_f[IdT](_ufunc_21[IdT]):  # type: ignore[misc]
    @override
    @overload  # 0d +float, 0d +float
    def __call__(
        self,
        x1: float,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f64, 0d +f64
    def __call__(
        self,
        x1: np.float64 | _as_f64,
        x2: float | _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def __call__(
        self,
        x1: float | _to_f64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def __call__(
        self,
        x1: np.float32 | _as_f32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def __call__(
        self,
        x1: _to_f32,
        x2: np.float32 | _as_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~f16, 0d ~f16
    def __call__(
        self,
        x1: np.float16 | _as_f16,
        x2: np.float16 | _as_f16,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float16: ...
    @overload  # 0d ~f80, 0d +f80
    def __call__(
        self,
        x1: np.longdouble,
        x2: _to_floating,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d +f80, 0d ~f80
    def __call__(
        self,
        x1: _to_floating,
        x2: np.longdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d ?, 0d ?
    def __call__(
        self,
        x1: np.floating | np.integer,
        x2: np.floating | np.integer,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.floating: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[FloatT: np.floating](
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[FloatT],
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # 0d T@floating, 0d +float
    def __call__[FloatT: np.floating](
        self,
        x1: FloatT,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # 0d +float, 0d T@floating
    def __call__[FloatT: np.floating](
        self,
        x1: float,
        x2: FloatT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # ?d T, Nd|0d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyFloatT],
        x2: npt.NDArray[_AnyFloatT] | _AnyFloatT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyFloatT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_AnyFloatT],
        x2: _ArrayJustND[_AnyFloatT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyFloatT]: ...
    @overload  # Nd T, Nd|0d T
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _AnyFloatT],
        x2: _Array[_AnyShapeT, _AnyFloatT] | _AnyFloatT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_AnyShapeT, _AnyFloatT]: ...
    @overload  # 0d T, Nd T
    def __call__(
        self,
        x1: _AnyFloatT,
        x2: _Array[_ShapeT, _AnyFloatT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_ShapeT, _AnyFloatT]: ...
    @overload  # Nd T@floating, 0d float
    def __call__[ShapeT: _Shape, FloatT: np.floating](
        self,
        x1: _Array[ShapeT, FloatT],
        x2: _JustFloat | int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # 0d float, Nd T@floating
    def __call__[ShapeT: _Shape, FloatT: np.floating](
        self,
        x1: _JustFloat | int,
        x2: _Array[ShapeT, FloatT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64] | _NestedSequence[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64 | _as_f64] | _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32 | _as_f32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32 | _as_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~f16, ?d ~f16
    def __call__(
        self,
        x1: _NativeArrayLike[np.float16 | _as_f16],
        x2: _NativeArrayLike[np.float16 | _as_f16],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float16]: ...
    @overload  # ?d ~f80, ?d +f80
    def __call__(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d +f80, ?d ~f80
    def __call__(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def __call__[FloatT: np.floating](
        self,
        x1: npt.NDArray[_to_floating],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[FloatT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[FloatT]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def __call__[FloatT: np.floating](
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: npt.NDArray[_to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[FloatT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[FloatT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeFloat_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeFloat | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.floating]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeFloat | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.floating]: ...

    #
    @override
    @overload  # 0d +float, 0d +float
    def outer(  # pyrefly:ignore[bad-override]
        self,
        x1: float,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f64, 0d +f64
    def outer(
        self,
        x1: np.float64 | _as_f64,
        x2: float | _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def outer(
        self,
        x1: float | _to_f64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def outer(
        self,
        x1: np.float32 | _as_f32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def outer(
        self,
        x1: _to_f32,
        x2: np.float32 | _as_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~f16, 0d ~f16
    def outer(
        self,
        x1: np.float16 | _as_f16,
        x2: np.float16 | _as_f16,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float16: ...
    @overload  # 0d ~f80, 0d +f80
    def outer(
        self,
        x1: np.longdouble,
        x2: _to_floating,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d +f80, 0d ~f80
    def outer(
        self,
        x1: _to_floating,
        x2: np.longdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d ?, 0d ?
    def outer(
        self,
        x1: np.floating | np.integer,
        x2: np.floating | np.integer,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.floating: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[FloatT: np.floating](
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[FloatT],
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # 0d T@floating, 0d +float
    def outer[FloatT: np.floating](
        self,
        x1: FloatT,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # 0d +float, 0d T@floating
    def outer[FloatT: np.floating](
        self,
        x1: float,
        x2: FloatT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # ?d T, Nd T  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyFloatT],
        x2: npt.NDArray[_AnyFloatT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyFloatT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyFloatT],
        x2: _ArrayJustND[_AnyFloatT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyFloatT]: ...
    @overload  # 1d T, 1d T
    def outer(
        self,
        x1: Array1D[_AnyFloatT],
        x2: Array1D[_AnyFloatT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, _AnyFloatT]: ...
    @overload  # ?d ~f64, ?d +f64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64] | _NestedSequence[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64 | _as_f64] | _NestedSequence[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def outer(
        self,
        x1: _NativeArrayLike[np.float32 | _as_f32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def outer(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32 | _as_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~f16, ?d ~f16
    def outer(
        self,
        x1: _NativeArrayLike[np.float16 | _as_f16],
        x2: _NativeArrayLike[np.float16 | _as_f16],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float16]: ...
    @overload  # ?d ~f80, ?d +f80
    def outer(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d +f80, ?d ~f80
    def outer(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # Nd T@floating, ?d +float
    def outer[ScalarT: np.floating](
        self,
        x1: npt.NDArray[ScalarT],
        x2: float,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +float, Nd T@floating
    def outer[ScalarT: np.floating](
        self,
        x1: float,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def outer[FloatT: np.floating](
        self,
        x1: npt.NDArray[_to_floating],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[FloatT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[FloatT]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def outer[FloatT: np.floating](
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: npt.NDArray[_to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[FloatT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[FloatT]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeFloat_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeFloat | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.floating]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLikeFloat | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.floating]: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_floating], indices: _ArrayLikeInt, b: _ArrayLikeFloat_co, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d T  (workaround)
    def reduce[FloatT: np.floating](  # pyrefly:ignore[bad-override]
        self,
        array: _ArrayJustND[FloatT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: float | FloatT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[FloatT] | FloatT: ...
    @overload  # 1d T
    def reduce[FloatT: np.floating](
        self,
        array: Array1D[FloatT],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: float | FloatT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> FloatT: ...
    @overload  # 2d T
    def reduce[FloatT: np.floating](
        self,
        array: Array2D[FloatT],
        /,
        axis: int | tuple[int] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: float | FloatT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[FloatT]: ...
    @overload  # Nd T, keepdims=True
    def reduce[ShapeT: _Shape, FloatT: np.floating](
        self,
        array: _Array[ShapeT, FloatT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: float | FloatT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # T@floating
    def reduce[FloatT: np.floating](
        self,
        array: _ArrayLike[FloatT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: float | FloatT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[FloatT] | FloatT: ...
    @overload  # T@floating, axis=None
    def reduce[FloatT: np.floating](
        self,
        array: _ArrayLike[FloatT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: float | FloatT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> FloatT: ...
    @overload  # T@floating, keepdims=True
    def reduce[FloatT: np.floating](
        self,
        array: _ArrayLike[FloatT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: float | FloatT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[FloatT]: ...
    @overload  # ~f64
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: float | _to_f64 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | np.float64: ...
    @overload  # ~f64, axis=None
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: float | _to_f64 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float64: ...
    @overload  # ~f64, keepdims=True
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: float | _to_f64 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~f32
    def reduce(
        self,
        array: _ArrayLike[_as_f32],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: float | _to_f32 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float32] | np.float32: ...
    @overload  # ~f32, axis=None
    def reduce(
        self,
        array: _ArrayLike[_as_f32],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: float | _to_f32 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float32: ...
    @overload  # ~f32, keepdims=True
    def reduce(
        self,
        array: _ArrayLike[_as_f32],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: float | _to_f32 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ~f16
    def reduce(
        self,
        array: _ArrayLike[_as_f16],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: float | _as_f16 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float16] | np.float16: ...
    @overload  # ~f16, axis=None
    def reduce(
        self,
        array: _ArrayLike[_as_f16],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: float | _as_f16 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float16: ...
    @overload  # ~f16, keepdims=True
    def reduce(
        self,
        array: _ArrayLike[_as_f16],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: float | _as_f16 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float16]: ...
    @overload  # ~f80
    def reduce(
        self,
        array: _ArrayLike[np.longdouble],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.longdouble] | np.longdouble: ...
    @overload  # ~f80, axis=None
    def reduce(
        self,
        array: _ArrayLike[np.longdouble],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.longdouble: ...
    @overload  # ~f80, keepdims=True
    def reduce(
        self,
        array: _ArrayLike[np.longdouble],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # dtype=<known>
    def reduce[ScalarT: np.floating](
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | ScalarT: ...
    @overload  # dtype=float
    def reduce(
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: type[float],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | np.float64: ...
    @overload  # dtype=<unknown>
    def reduce(
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.floating] | np.floating: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def reduceat[ShapeT: _Shape, FloatT: np.floating](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, FloatT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # Nd ~f64
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _as_f64],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd ~f32
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _as_f32],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float32]: ...
    @overload  # Nd ~f16
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _as_f16],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float16]: ...
    @overload  # T@floating
    def reduceat[FloatT: np.floating](
        self,
        array: _ArrayLike[FloatT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[FloatT]: ...
    @overload  # ~f64
    def reduceat(
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~f32
    def reduceat(
        self,
        array: _ArrayLike[_as_f32],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ~f16
    def reduceat(
        self,
        array: _ArrayLike[_as_f16],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float16]: ...
    @overload  # dtype=<known>
    def reduceat[ScalarT: np.floating](
        self,
        array: _ArrayLikeFloat_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=float
    def reduceat(
        self,
        array: _ArrayLikeFloat_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: type[float],
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<unknown>
    def reduceat(
        self,
        array: _ArrayLikeFloat_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.floating]: ...
    @overload  # out=<given>
    def reduceat[OutT: npt.NDArray[_to_floating]](
        self,
        array: _ArrayLikeFloat_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def segmented_reduce[ShapeT: _Shape, FloatT: np.floating](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, FloatT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | FloatT = ...,
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # Nd ~f64
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _as_f64],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | _to_f64 = ...,
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd ~f32
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _as_f32],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | _to_f32 = ...,
    ) -> _Array[ShapeT, np.float32]: ...
    @overload  # Nd ~f16
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _as_f16],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | _as_f16 = ...,
    ) -> _Array[ShapeT, np.float16]: ...
    @overload  # T@floating
    def segmented_reduce[FloatT: np.floating](
        self,
        array: _ArrayLike[FloatT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | FloatT = ...,
    ) -> npt.NDArray[FloatT]: ...
    @overload  # ~f64
    def segmented_reduce(
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | _to_f64 = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~f32
    def segmented_reduce(
        self,
        array: _ArrayLike[_as_f32],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | _to_f32 = ...,
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ~f16
    def segmented_reduce(
        self,
        array: _ArrayLike[_as_f16],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | _as_f16 = ...,
    ) -> npt.NDArray[np.float16]: ...
    @overload  # dtype=<known>
    def segmented_reduce[ScalarT: np.floating](
        self,
        array: _ArrayLikeFloat_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=float
    def segmented_reduce(
        self,
        array: _ArrayLikeFloat_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: type[float],
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<unknown>
    def segmented_reduce(
        self,
        array: _ArrayLikeFloat_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[np.floating]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: npt.NDArray[_to_floating]](
        self,
        array: _ArrayLikeFloat_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        initial: _FloatLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _FloatLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def accumulate[ShapeT: _Shape, FloatT: np.floating](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, FloatT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # Nd ~f64
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _as_f64],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # Nd ~f32
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _as_f32],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float32]: ...
    @overload  # Nd ~f16
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _as_f16],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float16]: ...
    @overload  # T@floating
    def accumulate[FloatT: np.floating](
        self,
        array: _ArrayLike[FloatT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[FloatT]: ...
    @overload  # ~f64
    def accumulate(
        self,
        array: _DualArrayLike[np.dtype[_as_f64], float],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~f32
    def accumulate(
        self,
        array: _ArrayLike[_as_f32],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ~f16
    def accumulate(
        self,
        array: _ArrayLike[_as_f16],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float16]: ...
    @overload  # dtype=<known>
    def accumulate[ScalarT: np.floating](
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=float
    def accumulate(
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int = 0,
        *,
        dtype: type[float],
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<unknown>
    def accumulate(
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.floating]: ...
    @overload  # out=<given>
    def accumulate[OutT: npt.NDArray[_to_floating]](
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# efdgFDGmO * efdgFDGqmO => efdgFDGmO
#
# In order to avoid the number of overloads from getting out of hand, the float16 and
# [c]longdouble promotion overloads are omitted for `__call__` and `__outer__`. Those
# will are instead be handled by the fallback overloads.
@type_check_only
class _ufunc_21_divide(_ufunc_21[None]):  # type: ignore[misc]
    @override
    @overload  # 0d +float | +integer, 0d +float | +integer
    def __call__(
        self,
        x1: float | _to_integer,
        x2: float | _to_integer,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f64, 0d +f64
    def __call__(
        self,
        x1: np.float64 | _as_f64,
        x2: float | _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def __call__(
        self,
        x1: float | _to_f64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def __call__(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def __call__(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def __call__(
        self,
        x1: np.complex128,
        x2: _to_c128 | complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def __call__(
        self,
        x1: _to_c128 | complex,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d c64, 0d ~f64
    def __call__(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d c64
    def __call__(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d c64, 0d +c64
    def __call__(
        self,
        x1: np.complex64,
        x2: np.complex64 | _to_f32 | complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d c64
    def __call__(
        self,
        x1: _to_f32 | complex,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~m, 0d ~m
    def __call__(
        self,
        x1: np.timedelta64,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~m, 0d floating | integer  (asymmetric)
    def __call__[MT: np.timedelta64](
        self,
        x1: MT,
        x2: np.floating | np.integer,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> MT: ...
    @overload  # 0d T@(inexact | m), 0d +float
    def __call__[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: ScalarT,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@floating
    def __call__[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: float,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def __call__(
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd|0d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyInexactT],
        x2: npt.NDArray[_AnyInexactT] | _AnyInexactT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyInexactT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_AnyInexactT],
        x2: _ArrayJustND[_AnyInexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyInexactT]: ...
    @overload  # Nd T, Nd|0d T
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _AnyInexactT],
        x2: _Array[_AnyShapeT, _AnyInexactT] | _AnyInexactT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_AnyShapeT, _AnyInexactT]: ...
    @overload  # 0d T, Nd T
    def __call__(
        self,
        x1: _AnyInexactT,
        x2: _Array[_ShapeT, _AnyInexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_ShapeT, _AnyInexactT]: ...
    @overload  # Nd T@inexact, 0d float
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _Array[ShapeT, InexactT],
        x2: _JustFloat | int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # 0d float, Nd T@inexact
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _JustFloat | int,
        x2: _Array[ShapeT, InexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # ?d +float | +integer, ?d +float | +integer
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_integer, float],
        x2: _NativeDualArrayLike[_to_integer, float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64 | _as_f64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d c64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeDualArrayLike[np.complex64 | _to_f32, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d +c64, ?d c64
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_f32, bool],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~m, ?d ~m
    def __call__(
        self,
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~m, ?d floating | integer  (asymmetric)
    def __call__[MT: np.timedelta64](
        self,
        x1: _NativeArrayLike[MT],
        x2: _NativeDualArrayLike[np.floating | np.integer, float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[MT]: ...
    @overload  # Nd ~O, ?d ?
    def __call__(
        self,
        x1: npt.NDArray[np.object_[Incomplete]],
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[Incomplete]]: ...
    @overload  # ?d ?, Nd ~O
    def __call__(
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: npt.NDArray[np.object_[Incomplete]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[Incomplete]]: ...
    @overload  # Nd T@floating, ?d +float
    def __call__[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: npt.NDArray[ScalarT],
        x2: float,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +float, Nd T@floating
    def __call__[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: float,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def __call__[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: npt.NDArray[_to_numeric],
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def __call__[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: npt.NDArray[_to_numeric],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumericObj_co,
        x2: _ArrayLikeNumericObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeNumericObj_co,
        x2: _ArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    # keep in sync with __call__
    @override
    @overload  # 0d +float | +integer, 0d +float | +integer
    def outer(  # pyrefly:ignore[bad-override]
        self,
        x1: float | _to_integer,
        x2: float | _to_integer,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f64, 0d +f64
    def outer(
        self,
        x1: np.float64 | _as_f64,
        x2: float | _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def outer(
        self,
        x1: float | _to_f64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def outer(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def outer(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def outer(
        self,
        x1: np.complex128,
        x2: _to_c128 | complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def outer(
        self,
        x1: _to_c128 | complex,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d c64, 0d ~f64
    def outer(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d c64
    def outer(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d c64, 0d +c64
    def outer(
        self,
        x1: np.complex64,
        x2: np.complex64 | _to_f32 | complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d c64
    def outer(
        self,
        x1: _to_f32 | complex,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~m, 0d ~m
    def outer(
        self,
        x1: np.timedelta64,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~m, 0d floating | integer  (asymmetric)
    def outer[MT: np.timedelta64](
        self,
        x1: MT,
        x2: np.floating | np.integer,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> MT: ...
    @overload  # 0d T@(inexact | m), 0d +float
    def outer[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: ScalarT,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@floating
    def outer[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: float,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def outer(
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd T  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyInexactT],
        x2: npt.NDArray[_AnyInexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyInexactT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyInexactT],
        x2: _ArrayJustND[_AnyInexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyInexactT]: ...
    @overload  # 1d T, 1d T
    def outer(
        self,
        x1: Array1D[_AnyInexactT],
        x2: Array1D[_AnyInexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, _AnyInexactT]: ...
    @overload  # ?d +integer, Nd +integer  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[np.integer | np.bool],
        x2: npt.NDArray[np.integer | np.bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # Nd +integer, ?d +integer  (workaround)
    def outer(
        self,
        x1: npt.NDArray[np.integer | np.bool],
        x2: _ArrayJustND[np.integer | np.bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # 1d +integer, 1d +integer
    def outer(
        self,
        x1: Array1D[np.integer | np.bool],
        x2: Array1D[np.integer | np.bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, np.float64]: ...
    @overload  # ?d +float | +integer, ?d +float | +integer
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_integer, float],
        x2: _NativeDualArrayLike[_to_integer, float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f64, ?d +f64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64 | _as_f64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def outer(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def outer(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def outer(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d c64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d c64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d c64, ?d +c64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeDualArrayLike[np.complex64 | _to_f32, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d +c64, ?d c64
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_f32, bool],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~m, ?d ~m
    def outer(
        self,
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~m, ?d floating | integer  (asymmetric)
    def outer[MT: np.timedelta64](
        self,
        x1: _NativeArrayLike[MT],
        x2: _NativeDualArrayLike[np.floating | np.integer, float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[MT]: ...
    @overload  # Nd ~O, ?d ?
    def outer(
        self,
        x1: npt.NDArray[np.object_[Incomplete]],
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[Incomplete]]: ...
    @overload  # ?d ?, Nd ~O
    def outer(
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: npt.NDArray[np.object_[Incomplete]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[Incomplete]]: ...
    @overload  # Nd T@floating, ?d +float
    def outer[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: npt.NDArray[ScalarT],
        x2: float,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +float, Nd T@floating
    def outer[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: float,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def outer[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: npt.NDArray[_to_numeric],
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def outer[ScalarT: np.inexact | np.timedelta64](
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: npt.NDArray[_to_numeric],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumericObj_co,
        x2: _ArrayLikeNumericObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: _ArrayLikeNumericObj_co,
        x2: _ArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_numeric | np.object_], indices: _ArrayLikeInt, b: _ArrayLikeNumericObj_co, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d T  (workaround)
    def reduce[ScalarT: np.inexact](  # pyrefly:ignore[bad-override]
        self,
        array: _ArrayJustND[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: complex | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | ScalarT: ...
    @overload  # 1d T
    def reduce[ScalarT: np.inexact](
        self,
        array: Array1D[ScalarT],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: complex | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # 2d T
    def reduce[ScalarT: np.inexact](
        self,
        array: Array2D[ScalarT],
        /,
        axis: int | tuple[int] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: complex | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[ScalarT]: ...
    @overload  # Nd T, keepdims=True
    def reduce[ShapeT: _Shape, ScalarT: np.inexact](
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: complex | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # T@inexact
    def reduce[ScalarT: np.inexact](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: complex | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | ScalarT: ...
    @overload  # T@inexact, axis=None
    def reduce[ScalarT: np.inexact](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: complex | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # T@floating, keepdims=True
    def reduce[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: complex | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # object_
    def reduce(
        self,
        array: npt.NDArray[np.object_],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.object_] | Any: ...
    @overload  # object_, axis=None
    def reduce(
        self,
        array: npt.NDArray[np.object_],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Any: ...
    @overload  # +f64
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_to_integer], float],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: float | _to_f64 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | np.float64: ...
    @overload  # +f64, axis=None
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_to_integer], float],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: float | _to_f64 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float64: ...
    @overload  # +f64, keepdims=True
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[_to_integer], float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: float | _to_f64 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~c128  (invariant `list` is used to avoid overlap with `float`)
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: complex | _to_c128 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128] | np.complex128: ...
    @overload  # ~c128, axis=None
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: complex | _to_c128 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.complex128: ...
    @overload  # ~c128, keepdims=True
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: complex | _to_c128 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduce[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | ScalarT: ...
    @overload  # dtype=float
    def reduce(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: type[float],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | np.float64: ...
    @overload  # dtype=<unknown>
    def reduce(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[Any] | Any: ...
    @overload  # dtype=<unknown>, axis=None
    def reduce(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: None,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Any: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def reduceat[ShapeT: _Shape, ScalarT: np.inexact | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +f64
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _to_f64],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # T@(inexact | object_)
    def reduceat[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +f64
    def reduceat(
        self,
        array: _DualArrayLike[np.dtype[_to_f64], float],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def reduceat(
        self,
        array: _NestedList[complex],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduceat[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=float
    def reduceat(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: type[float],
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<unknown>
    def reduceat(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def reduceat[OutT: npt.NDArray[_to_number | np.object_]](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def segmented_reduce[ShapeT: _Shape, ScalarT: np.inexact | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: complex | ScalarT = ...,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +f64
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _to_f64],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | _to_f64 = ...,
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # T@(inexact | object_)
    def segmented_reduce[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: complex | ScalarT = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +f64
    def segmented_reduce(
        self,
        array: _DualArrayLike[np.dtype[_to_f64], float],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: float | _to_f64 = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def segmented_reduce(
        self,
        array: _NestedList[complex],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: complex | _to_c128 = ...,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def segmented_reduce[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=float
    def segmented_reduce(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: type[float],
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<unknown>
    def segmented_reduce(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: npt.NDArray[_to_number | np.object_]](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        initial: _NumberLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: object = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def accumulate[ShapeT: _Shape, ScalarT: np.inexact | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +f64
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, _to_f64],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.float64]: ...
    @overload  # T@(inexact | object_)
    def accumulate[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +f64
    def accumulate(
        self,
        array: _DualArrayLike[np.dtype[_to_f64], float],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def accumulate(
        self,
        array: _NestedList[complex],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def accumulate[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=float
    def accumulate(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        *,
        dtype: type[float],
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<unknown>
    def accumulate(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def accumulate[OutT: npt.NDArray[_to_number | np.object_]](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# [?]bBhHiIlLqQO, [?]bBhHiIlLqQO => [?]bBhHiIlLqQO
#
# promotion table:
#       b8   i8   u8  i16  u16  i32  u32  i64  u64  O
# b8   [b8]  i8   u8  i16  u16  i32  u32  i64  u64  O
# i8    i8   i8  i16  i16  i32  i32  i64  i64       O
# u8    u8  i16   u8  i16  u16  i32  u32  i64  u64  O
# i16  i16  i16  i16  i16  i32  i32  i64  i64       O
# u16  u16  i32  u16  i32  u16  i32  u32  i64  u64  O
# i32  i32  i32  i32  i32  i32  i32  i64  i64       O
# u32  u32  i64  u32  i64  u32  i64  u32  i64  u64  O
# i64  i64  i64  i64  i64  i64  i64  i64  i64       O
# u64  u64       u64       u64       u64       u64  O
# O      O    O    O    O    O    O    O    O    O  O
#
# Only the i64/i32/u8 int promotion rules are implemented (most gh code search hits).
@type_check_only
class _ufunc_21_bio(_ufunc_21[_IdT_co], Generic[_IdT_co, _ScalarT_contra]):  # type: ignore[misc]  # ty: ignore[invalid-generic-class]
    @override
    @overload  # 0d bool, 0d bool  (only if `bool` in domain)
    def __call__(
        self: _ufunc_21_bio[Any, np.bool],
        x1: bool | np.bool,
        x2: bool | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def __call__(
        self,
        x1: int | np.bool,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def __call__(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def __call__(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def __call__(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def __call__(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def __call__(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def __call__(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d unsigned, 0d unsigned
    def __call__(
        self,
        x1: np.unsignedinteger,
        x2: np.unsignedinteger,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.unsignedinteger: ...
    @overload  # 0d ?, 0d ?
    def __call__(
        self,
        x1: np.integer,
        x2: np.integer,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.integer: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[ScalarT: np.integer | np.bool](
        self,
        x1: _IntLike_co,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@integer, 0d +int
    def __call__[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def __call__[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # ?d T, Nd|0d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyIntT],
        x2: npt.NDArray[_AnyIntT] | _AnyIntT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyIntT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_AnyIntT],
        x2: _ArrayJustND[_AnyIntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyIntT]: ...
    @overload  # Nd T, Nd|0d T
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _AnyIntT],
        x2: _Array[_AnyShapeT, _AnyIntT] | _AnyIntT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_AnyShapeT, _AnyIntT]: ...
    @overload  # 0d T, Nd T
    def __call__(
        self,
        x1: _AnyIntT,
        x2: _Array[_ShapeT, _AnyIntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_ShapeT, _AnyIntT]: ...
    @overload  # Nd T@integer, 0d int
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: _Array[ShapeT, IntT],
        x2: int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # 0d int, Nd T@integer
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: int,
        x2: _Array[ShapeT, IntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # ?d +bool, ?d +bool  (only if `bool` in domain)
    def __call__(
        self: _ufunc_21_bio[Any, np.bool],
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ?d ~i64, ?d +i64
    def __call__(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def __call__(
        self,
        x1: _NativeArrayLikeInt_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def __call__(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def __call__(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def __call__(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd ~obj, ?d +obj
    def __call__[T](
        self,
        x1: npt.NDArray[np.object_[T]],
        x2: _NativeArrayLikeIntObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[T]]: ...
    @overload  # ?d +obj, Nd ~obj
    def __call__[T](
        self,
        x1: _NativeArrayLikeIntObj_co,
        x2: npt.NDArray[np.object_[T]],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_[T]]: ...
    @overload  # Nd T@integer, ?d +bool
    def __call__[ScalarT: np.integer | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def __call__[ScalarT: np.integer | np.object_](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def __call__(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def __call__(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def __call__[ScalarT: _to_integer | np.object_](
        self,
        x1: npt.NDArray[_to_integer | np.object_],
        x2: _NativeArrayLikeIntObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def __call__[ScalarT: _to_integer | np.object_](
        self,
        x1: _NativeArrayLikeIntObj_co,
        x2: npt.NDArray[_to_integer | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeIntObj_co,
        x2: _ArrayLikeIntObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLikeIntObj_co,
        x2: _NativeArrayLikeIntObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeIntObj_co,
        x2: _ArrayLikeIntObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    # keep in sync with `__call__`
    @override
    @overload  # 0d bool, 0d bool  (only if `bool` in domain)
    def outer(  # pyrefly:ignore[bad-override]
        self: _ufunc_21_bio[Any, np.bool],
        x1: bool | np.bool,
        x2: bool | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def outer(
        self,
        x1: int | np.bool,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def outer(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def outer(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def outer(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def outer(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def outer(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def outer(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d unsigned, 0d unsigned
    def outer(
        self,
        x1: np.unsignedinteger,
        x2: np.unsignedinteger,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.unsignedinteger: ...
    @overload  # 0d ?, 0d ?
    def outer(
        self,
        x1: np.integer,
        x2: np.integer,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.integer: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[ScalarT: np.integer | np.bool](
        self,
        x1: _IntLike_co,
        x2: _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@integer, 0d +int
    def outer[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def outer[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # ?d T, Nd T  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyIntT],
        x2: npt.NDArray[_AnyIntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyIntT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyIntT],
        x2: _ArrayJustND[_AnyIntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyIntT]: ...
    @overload  # 1d T, 1d T
    def outer(
        self,
        x1: Array1D[_AnyIntT],
        x2: Array1D[_AnyIntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.Array2D[_AnyIntT]: ...
    @overload  # ?d +bool, ?d +bool  (only if `bool` in domain)
    def outer(
        self: _ufunc_21_bio[Any, np.bool],
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ?d ~i64, ?d +i64
    def outer(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def outer(
        self,
        x1: _NativeArrayLikeInt_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def outer(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def outer(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def outer(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def outer(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd ~obj, ?d +obj
    def outer(
        self,
        x1: npt.NDArray[np.object_],
        x2: _NativeArrayLikeIntObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, Nd ~obj
    def outer(
        self,
        x1: _NativeArrayLikeIntObj_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # Nd T@integer, ?d +bool
    def outer[ScalarT: np.integer | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def outer[ScalarT: np.integer | np.object_](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def outer(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def outer(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def outer[ScalarT: _to_integer | np.object_](
        self,
        x1: npt.NDArray[_to_integer | np.object_],
        x2: _NativeArrayLikeIntObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def outer[ScalarT: _to_integer | np.object_](
        self,
        x1: _NativeArrayLikeIntObj_co,
        x2: npt.NDArray[_to_integer | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: _ArrayLikeIntObj_co,
        x2: _ArrayLikeIntObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeArrayLikeIntObj_co,
        x2: _NativeArrayLikeIntObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: _ArrayLikeIntObj_co,
        x2: _ArrayLikeIntObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    #
    @override
    @overload
    def at(  # pyrefly:ignore[bad-override]
        self: _ufunc_21_bio[Any, np.bool],
        a: npt.NDArray[np.bool],
        indices: _ArrayLikeInt,
        b: _ArrayLikeIntObj_co,
        /,
    ) -> None: ...
    @overload
    def at(self, a: npt.NDArray[np.integer | np.object_], indices: _ArrayLikeInt, b: _ArrayLikeIntObj_co, /) -> None: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d T  (workaround)
    def reduce[ScalarT: np.integer](  # pyrefly:ignore[bad-override]
        self,
        array: _ArrayJustND[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: int | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # 1d T
    def reduce[ScalarT: np.integer](
        self,
        array: Array1D[ScalarT],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: int | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # 2d T
    def reduce[ScalarT: np.integer](
        self,
        array: Array2D[ScalarT],
        /,
        axis: int | tuple[int] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: int | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[ScalarT]: ...
    @overload  # Nd T, keepdims=True
    def reduce[ShapeT: _Shape, ScalarT: np.integer](
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: int | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def reduce[ScalarT: np.integer](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: int | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # known scalar type, axis=None
    def reduce[ScalarT: np.integer](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: int | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # known scalar type, keepdims=True
    def reduce[ScalarT: np.integer | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: int | ScalarT = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~object_
    def reduce(
        self,
        array: npt.NDArray[np.object_],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.object_] | Any: ...
    @overload  # object_, axis=None
    def reduce(
        self,
        array: npt.NDArray[np.object_],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Any: ...
    @overload  # ~bool
    def reduce(
        self: _ufunc_21_bio[Any, np.bool],
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool] | Any: ...
    @overload  # ~bool, axis=None
    def reduce(
        self: _ufunc_21_bio[Any, np.bool],
        array: _ArrayLikeBool_co,
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.bool: ...
    @overload  # ~bool, keepdims=True
    def reduce(
        self: _ufunc_21_bio[Any, np.bool],
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ~int
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_] | Any: ...
    @overload  # ~int, axis=None
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.int_: ...
    @overload  # ~int, keepdims=True
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # dtype=<known>
    def reduce[ScalarT: _to_integer | np.object_](
        self,
        array: _ArrayLikeIntObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # dtype=<unknown>
    def reduce(
        self,
        array: _ArrayLikeIntObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[Any] | Any: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeIntObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def reduceat[ShapeT: _Shape, ScalarT: np.integer | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd ~bool
    def reduceat[ShapeT: _Shape](
        self: _ufunc_21_bio[Any, np.bool],
        array: _Array[ShapeT, np.bool],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # known scalar type
    def reduceat[ScalarT: np.integer | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~bool
    def reduceat(
        self: _ufunc_21_bio[Any, np.bool],
        array: _ArrayLikeBool_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ~int
    def reduceat(
        self,
        array: _NestedList[int],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # dtype=<known>
    def reduceat[ScalarT: _to_integer | np.object_](
        self,
        array: _ArrayLikeIntObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def reduceat(
        self,
        array: _ArrayLikeIntObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def reduceat[OutT: npt.NDArray[_to_integer | np.object_]](
        self,
        array: _ArrayLikeIntObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, indices, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def segmented_reduce[ShapeT: _Shape, ScalarT: np.integer | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: int | ScalarT = ...,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd ~bool
    def segmented_reduce[ShapeT: _Shape](
        self: _ufunc_21_bio[Any, np.bool],
        array: _Array[ShapeT, np.bool],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # known scalar type
    def segmented_reduce[ScalarT: np.integer | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: int | ScalarT = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~bool
    def segmented_reduce(
        self: _ufunc_21_bio[Any, np.bool],
        array: _ArrayLikeBool_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ~int
    def segmented_reduce(
        self,
        array: _NestedList[int],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # dtype=<known>
    def segmented_reduce[ScalarT: _to_integer | np.object_](
        self,
        array: _ArrayLikeIntObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def segmented_reduce(
        self,
        array: _ArrayLikeIntObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: npt.NDArray[_to_integer | np.object_]](
        self,
        array: _ArrayLikeIntObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        initial: _IntLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, indices, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _IntLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def accumulate[ShapeT: _Shape, ScalarT: np.integer | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd ~bool
    def accumulate[ShapeT: _Shape](
        self: _ufunc_21_bio[Any, np.bool],
        array: _Array[ShapeT, np.bool],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.bool]: ...
    @overload  # known scalar type
    def accumulate[ScalarT: np.integer | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~bool
    def accumulate(
        self: _ufunc_21_bio[Any, np.bool],
        array: _ArrayLikeBool_co,
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ~int
    def accumulate(
        self,
        array: _NestedList[int],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # dtype=<known>
    def accumulate[ScalarT: _to_integer | np.object_](
        self,
        array: _ArrayLikeIntObj_co,
        /,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def accumulate(
        self,
        array: _ArrayLikeIntObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def accumulate[OutT: npt.NDArray[_to_integer | np.object_]](
        self,
        array: _ArrayLikeIntObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# bBhHiIlLqQefdg[mO], bBhHiIlLqQefdg[mO] => bBhHiIlLqQefdg[mO]
#
# Generic family of ufunc specializations for `fmod` and `remainder`/`mod`.
# The first type param represents the domain, and the second the output type in case of
# (timedelta64, timedelta64) input.
#
# Object dtypes aren't included for `fmod` here because this simply calls `.fmod(_)` on
# the underlying Python object, which in practice will usually lead to a `TypeError`.
# For `remainder`, the `object_` dtypes are a lot more flexible, so there it is supported.
#
# Only the i64/i32/i8/u8 int promotion rules are implemented, building upon `_ufunc_21_bio`.
@type_check_only
class _ufunc_21_mod(_ufunc_21[None], Generic[_ScalarT_contra, _ScalarT_co]):  # type: ignore[misc]
    @override
    @overload  # 0d +i8, 0d +i8
    def __call__(
        self,
        x1: bool | _to_i8,
        x2: bool | _to_i8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int8: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def __call__(
        self,
        x1: int | np.bool,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def __call__(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def __call__(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def __call__(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def __call__(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def __call__(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def __call__(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def __call__[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def __call__[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def __call__(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def __call__(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def __call__(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def __call__(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~f80, 0d +f80
    def __call__(
        self,
        x1: np.longdouble,
        x2: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d +f80, 0d ~f80
    def __call__(
        self,
        x1: _FloatLike_co,
        x2: np.longdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d ~m64, 0d ~m64  (if `timedelta64` in domain)
    def __call__[OutT: np.generic](
        self: _ufunc_21_mod[np.timedelta64, OutT],
        x1: np.timedelta64,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: type[OutT] | np.dtype[OutT] | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # 0d ~m64, 0d +floating  (iff `timedelta64 * timedelta64 -> int64`)
    def __call__[OutT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.int64],
        x1: OutT,
        x2: float | np.floating | np.integer,
        /,
        *,
        out: None = None,
        dtype: type[OutT] | np.dtype[OutT] | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # 0d T@floating, 0d +float
    def __call__[FloatT: np.floating](
        self,
        x1: FloatT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # 0d +float, 0d T@floating
    def __call__[FloatT: np.floating](
        self,
        x1: float | np.bool,
        x2: FloatT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def __call__(
        self,
        x1: float | np.bool,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[ScalarT: np.floating | np.integer](
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?
    def __call__(
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd|0d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyRealT],
        x2: npt.NDArray[_AnyRealT] | _AnyRealT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyRealT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_AnyRealT],
        x2: _ArrayJustND[_AnyRealT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyRealT]: ...
    @overload  # Nd T, Nd|0d T
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _AnyRealT],
        x2: _Array[_AnyShapeT, _AnyRealT] | _AnyRealT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_AnyShapeT, _AnyRealT]: ...
    @overload  # 0d T, Nd T
    def __call__(
        self,
        x1: _AnyRealT,
        x2: _Array[_ShapeT, _AnyRealT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_ShapeT, _AnyRealT]: ...
    @overload  # Nd T@integer, 0d int
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: _Array[ShapeT, IntT],
        x2: int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # 0d int, Nd T@integer
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: int,
        x2: _Array[ShapeT, IntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # Nd T@floating, 0d float
    def __call__[ShapeT: _Shape, FloatT: np.floating](
        self,
        x1: _Array[ShapeT, FloatT],
        x2: _JustFloat | int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # 0d float, Nd T@floating
    def __call__[ShapeT: _Shape, FloatT: np.floating](
        self,
        x1: _JustFloat | int,
        x2: _Array[ShapeT, FloatT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, FloatT]: ...
    @overload  # ?d +i8, ?d +i8
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_i8, bool],
        x2: _NativeDualArrayLike[_to_i8, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int8]: ...
    @overload  # ?d ~i64, ?d +i64
    def __call__(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def __call__(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def __call__(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def __call__(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def __call__(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def __call__[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def __call__[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def __call__(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def __call__(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~f80, ?d +f80
    def __call__(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d +f80, ?d ~f80
    def __call__(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d ~m64, ?d ~m64  (if `timedelta64` in domain)
    def __call__[OutT: np.generic](
        self: _ufunc_21_mod[np.timedelta64, OutT],
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: EllipsisType | npt.NDArray[OutT] | None = None,
        dtype: type[OutT] | np.dtype[OutT] | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[OutT]: ...
    @overload  # 0d ~m64, 0d +floating  (iff `timedelta64 * timedelta64 -> int64`)
    def __call__[OutT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.int64],
        x1: _NativeArrayLike[OutT],
        x2: _NativeDualArrayLike[np.floating | np.integer, float],
        /,
        *,
        out: EllipsisType | npt.NDArray[OutT] | None = None,
        dtype: type[OutT] | np.dtype[OutT] | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[OutT]: ...
    @overload  # Nd ~obj, ?d +obj  (if `object_` in domain)
    def __call__(
        self: _ufunc_21_mod[np.object_, Any],
        x1: npt.NDArray[np.object_],
        x2: _NativeDualArrayLike[_to_floating | np.object_, float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, Nd ~obj  (if `object_` in domain)
    def __call__(
        self: _ufunc_21_mod[np.object_, Any],
        x1: _NativeDualArrayLike[_to_floating | np.object_, float],
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # Nd T@floating, ?d +int
    def __call__[ScalarT: np.floating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[np.int8 | np.uint8 | np.bool, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +int, Nd T@floating
    def __call__[ScalarT: np.floating | np.object_](
        self,
        x1: _NativeDualArrayLike[np.int8 | np.uint8 | np.bool, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def __call__[ScalarT: np.floating | np.integer](
        self,
        x1: npt.NDArray[_to_floating],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def __call__[ScalarT: np.floating | np.integer](
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: npt.NDArray[_to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeFloatObj_co,
        x2: _ArrayLikeFloatObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_floating | np.object_, float],
        x2: _NativeDualArrayLike[_to_floating | np.object_, float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeFloatObj_co,
        x2: _ArrayLikeFloatObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    # keep in sync with `__call__`
    @override
    @overload  # 0d +i8, 0d +i8
    def outer(  # pyrefly:ignore[bad-override]
        self,
        x1: bool | _to_i8,
        x2: bool | _to_i8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int8: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def outer(
        self,
        x1: int | np.bool,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def outer(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def outer(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def outer(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def outer(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def outer(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def outer(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def outer[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def outer[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def outer(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def outer(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def outer(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def outer(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~f80, 0d +f80
    def outer(
        self,
        x1: np.longdouble,
        x2: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d +f80, 0d ~f80
    def outer(
        self,
        x1: _FloatLike_co,
        x2: np.longdouble,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.longdouble: ...
    @overload  # 0d ~m64, 0d ~m64  (if `timedelta64` in domain)
    def outer[OutT: np.generic](
        self: _ufunc_21_mod[np.timedelta64, OutT],
        x1: np.timedelta64,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: type[OutT] | np.dtype[OutT] | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # 0d ~m64, 0d +floating  (iff `timedelta64 * timedelta64 -> int64`)
    def outer[OutT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.int64],
        x1: OutT,
        x2: float | np.floating | np.integer,
        /,
        *,
        out: None = None,
        dtype: type[OutT] | np.dtype[OutT] | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # 0d T@floating, 0d +float
    def outer[FloatT: np.floating](
        self,
        x1: FloatT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # 0d +float, 0d T@floating
    def outer[FloatT: np.floating](
        self,
        x1: float | np.bool,
        x2: FloatT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> FloatT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def outer(
        self,
        x1: float | np.bool,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[ScalarT: np.floating | np.integer](
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?
    def outer(
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd T  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyRealT],
        x2: npt.NDArray[_AnyRealT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyRealT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyRealT],
        x2: _ArrayJustND[_AnyRealT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyRealT]: ...
    @overload  # 1d T, 1d T
    def outer(
        self,
        x1: Array1D[_AnyRealT],
        x2: Array1D[_AnyRealT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, _AnyRealT]: ...
    @overload  # ?d +i8, ?d +i8
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_i8, bool],
        x2: _NativeDualArrayLike[_to_i8, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int8]: ...
    @overload  # ?d ~i64, ?d +i64
    def outer(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def outer(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def outer(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def outer(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def outer(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def outer(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def outer[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def outer[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def outer(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def outer(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def outer(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def outer(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~f80, ?d +f80
    def outer(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d +f80, ?d ~f80
    def outer(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.longdouble]: ...
    @overload  # ?d ~m64, ?d ~m64  (if `timedelta64` in domain)
    def outer[OutT: np.generic](
        self: _ufunc_21_mod[np.timedelta64, OutT],
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: EllipsisType | npt.NDArray[OutT] | None = None,
        dtype: type[OutT] | np.dtype[OutT] | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[OutT]: ...
    @overload  # 0d ~m64, 0d +floating  (iff `timedelta64 * timedelta64 -> int64`)
    def outer[OutT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.int64],
        x1: _NativeArrayLike[OutT],
        x2: _NativeDualArrayLike[np.floating | np.integer, float],
        /,
        *,
        out: EllipsisType | npt.NDArray[OutT] | None = None,
        dtype: type[OutT] | np.dtype[OutT] | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[OutT]: ...
    @overload  # Nd ~obj, ?d +obj  (if `object_` in domain)
    def outer(
        self: _ufunc_21_mod[np.object_, Any],
        x1: npt.NDArray[np.object_],
        x2: _NativeDualArrayLike[_to_floating | np.object_, float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, Nd ~obj  (if `object_` in domain)
    def outer(
        self: _ufunc_21_mod[np.object_, Any],
        x1: _NativeDualArrayLike[_to_floating | np.object_, float],
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # Nd T@floating, ?d +int
    def outer[ScalarT: np.floating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[np.int8 | np.uint8 | np.bool, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +int, Nd T@floating
    def outer[ScalarT: np.floating | np.object_](
        self,
        x1: _NativeDualArrayLike[np.int8 | np.uint8 | np.bool, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def outer[ScalarT: np.floating | np.integer](
        self,
        x1: npt.NDArray[_to_floating],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def outer[ScalarT: np.floating | np.integer](
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: npt.NDArray[_to_floating],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: _ArrayLikeFloatObj_co,
        x2: _ArrayLikeFloatObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_floating | np.object_, float],
        x2: _NativeDualArrayLike[_to_floating | np.object_, float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: _ArrayLikeFloatObj_co,
        x2: _ArrayLikeFloatObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    #
    @overload
    def at(  # pyrefly:ignore[bad-override]
        self: _ufunc_21_mod[np.timedelta64, Any],
        a: npt.NDArray[np.timedelta64],
        indices: _ArrayLikeInt,
        b: _ArrayLike[np.timedelta64],
        /,
    ) -> None: ...
    @overload
    def at(
        self: _ufunc_21_mod[np.object_, Any],
        a: npt.NDArray[np.object_],
        indices: _ArrayLikeInt,
        b: _ArrayLikeFloatObj_co,
        /,
    ) -> None: ...
    @overload
    def at(self, a: npt.NDArray[_to_floating], indices: _ArrayLikeInt, b: _ArrayLikeFloat_co, /) -> None: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d T  (workaround)
    def reduce[ScalarT: np.floating | np.integer](  # pyrefly:ignore[bad-override]
        self,
        array: _ArrayJustND[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # 1d T
    def reduce[ScalarT: np.floating | np.integer](
        self,
        array: Array1D[ScalarT],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # 2d T
    def reduce[ScalarT: np.floating | np.integer](
        self,
        array: Array2D[ScalarT],
        /,
        axis: int | tuple[int] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[ScalarT]: ...
    @overload  # Nd T, keepdims=True
    def reduce[ShapeT: _Shape, ScalarT: np.floating | np.integer](
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def reduce[ScalarT: np.floating | np.integer](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # known scalar type, axis=None
    def reduce[ScalarT: np.floating | np.integer](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # known scalar type, keepdims=True
    def reduce[ScalarT: np.floating | np.integer](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~bool
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: bool | _to_i8 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int8] | Any: ...
    @overload  # ~bool, axis=None
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: bool | _to_i8 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.int8: ...
    @overload  # ~bool, keepdims=True
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: bool | _to_i8 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int8]: ...
    @overload  # ~timedelta64
    def reduce[MT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.timedelta64],
        array: npt.NDArray[MT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: np.timedelta64 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[MT] | Any: ...
    @overload  # ~timedelta64, axis=None
    def reduce[MT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.timedelta64],
        array: npt.NDArray[MT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: np.timedelta64 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> MT: ...
    @overload  # ~timedelta64, keepdims=True
    def reduce[MT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.timedelta64],
        array: npt.NDArray[MT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: np.timedelta64 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[MT]: ...
    @overload  # ~object_
    def reduce(
        self: _ufunc_21_mod[np.object_, Any],
        array: npt.NDArray[np.object_],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.object_] | Any: ...
    @overload  # ~object_, axis=None
    def reduce(
        self: _ufunc_21_mod[np.object_, Any],
        array: npt.NDArray[np.object_],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Any: ...
    @overload  # ~object_, keepdims=True
    def reduce(
        self: _ufunc_21_mod[np.object_, Any],
        array: npt.NDArray[np.object_],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ~int
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_] | Any: ...
    @overload  # ~int, axis=None
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.int_: ...
    @overload  # ~int, keepdims=True
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | Any: ...
    @overload  # ~float, axis=None
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float64: ...
    @overload  # ~float, keepdims=True
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<known>
    def reduce[ScalarT: _to_floating | np.object_](
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # dtype=<unknown>
    def reduce(
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[Any] | Any: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def reduceat[ShapeT: _Shape, ScalarT: np.floating | np.integer](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd ~bool
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.bool],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.int8]: ...
    @overload  # known scalar type
    def reduceat[ScalarT: np.floating | np.integer](
        self,
        array: _ArrayLike[ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~timedelta64
    def reduceat[MT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.timedelta64],
        array: npt.NDArray[MT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[MT]: ...
    @overload  # ~object_
    def reduceat(
        self: _ufunc_21_mod[np.object_, Any],
        array: npt.NDArray[np.object_],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ~bool
    def reduceat(
        self,
        array: _ArrayLikeBool_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int8]: ...
    @overload  # ~int
    def reduceat(
        self,
        array: _NestedList[int],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def reduceat(
        self,
        array: _NestedList[float],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<known>
    def reduceat[ScalarT: np.floating | np.integer | np.timedelta64 | np.object_](
        self,
        array: _ArrayLikeFloat_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def reduceat(
        self,
        array: _ArrayLikeFloatObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def reduceat[OutT: npt.NDArray[np.floating | np.integer | np.object_]](
        self,
        array: _ArrayLikeFloat_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, indices, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def segmented_reduce[ShapeT: _Shape, ScalarT: np.floating | np.integer](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd ~bool
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.bool],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: bool | _to_i8 = ...,
    ) -> _Array[ShapeT, np.int8]: ...
    @overload  # known scalar type
    def segmented_reduce[ScalarT: np.floating | np.integer](
        self,
        array: _ArrayLike[ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~timedelta64
    def segmented_reduce[MT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.timedelta64],
        array: npt.NDArray[MT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: np.timedelta64 = ...,
    ) -> npt.NDArray[MT]: ...
    @overload  # ~object_
    def segmented_reduce(
        self: _ufunc_21_mod[np.object_, Any],
        array: npt.NDArray[np.object_],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: object = ...,
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ~bool
    def segmented_reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: bool | _to_i8 = ...,
    ) -> npt.NDArray[np.int8]: ...
    @overload  # ~int
    def segmented_reduce(
        self,
        array: _NestedList[int],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def segmented_reduce(
        self,
        array: _NestedList[float],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<known>
    def segmented_reduce[ScalarT: np.floating | np.integer | np.timedelta64 | np.object_](
        self,
        array: _ArrayLikeFloat_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def segmented_reduce(
        self,
        array: _ArrayLikeFloatObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: npt.NDArray[np.floating | np.integer | np.object_]](
        self,
        array: _ArrayLikeFloat_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        initial: _FloatLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, indices, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _FloatLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def accumulate[ShapeT: _Shape, ScalarT: np.floating | np.integer](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd ~bool
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.bool],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.int8]: ...
    @overload  # known scalar type
    def accumulate[ScalarT: np.floating | np.integer](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~timedelta64
    def accumulate[MT: np.timedelta64](
        self: _ufunc_21_mod[np.timedelta64, np.timedelta64],
        array: npt.NDArray[MT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[MT]: ...
    @overload  # ~object_
    def accumulate(
        self: _ufunc_21_mod[np.object_, Any],
        array: npt.NDArray[np.object_],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ~bool
    def accumulate(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int8]: ...
    @overload  # ~int
    def accumulate(
        self,
        array: _NestedList[int],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def accumulate(
        self,
        array: _NestedList[float],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # dtype=<known>
    def accumulate[ScalarT: np.floating | np.integer | np.timedelta64 | np.object_](
        self,
        array: _ArrayLikeFloat_co,
        /,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def accumulate(
        self,
        array: _ArrayLikeFloatObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# bBhHiIlLqQefdgFDGO[Mm], bBhHiIlLqQefdgFDGO[Mm] => bBhHiIlLqQefdgFDGO[Mm]
#
# This builds upon `_ufunc_21_mod`, and only covers the i64/i32/i8/u8 int promotions,
# the closed f32/f64 float promotions, and the closed c64/c128 complex promotions.
@type_check_only
class _ufunc_21_pow_sub(_ufunc_21[None], Generic[_ScalarT_contra]):  # type: ignore[misc]
    @override
    @overload  # 0d +i8, 0d +i8
    def __call__(
        self,
        x1: bool | _to_i8,
        x2: bool | _to_i8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int8: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def __call__(
        self,
        x1: int | np.bool,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def __call__(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def __call__(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def __call__(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def __call__(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def __call__(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def __call__(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def __call__[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def __call__[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def __call__(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def __call__(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def __call__(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def __call__(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def __call__(
        self,
        x1: np.complex128,
        x2: _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def __call__(
        self,
        x1: _to_c128,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c64, 0d +c64
    def __call__(
        self,
        x1: np.complex64,
        x2: _to_c64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d ~c64
    def __call__(
        self,
        x1: _to_c64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~c64, 0d ~f64
    def __call__(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d ~c64
    def __call__(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~timedelta, 0d +timedelta  (if timedelta in domain)
    def __call__(
        self: _ufunc_21_pow_sub[np.timedelta64],
        x1: np.timedelta64,
        x2: np.timedelta64 | _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d +timedelta, 0d ~timedelta  (if timedelta in domain)
    def __call__(
        self: _ufunc_21_pow_sub[np.timedelta64],
        x1: np.timedelta64 | _IntLike_co,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d ~datetime64, 0d +timedelta  (if datetime in domain)
    def __call__(
        self: _ufunc_21_pow_sub[np.datetime64],
        x1: np.datetime64,
        x2: np.timedelta64 | _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.datetime64: ...
    @overload  # 0d ~datetime64, 0d ~datetime64  (if datetime in domain)
    def __call__(
        self: _ufunc_21_pow_sub[np.datetime64],
        x1: np.datetime64,
        x2: np.datetime64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d T@inexact, 0d +float
    def __call__[ScalarT: np.inexact](
        self,
        x1: ScalarT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@inexact
    def __call__[ScalarT: np.inexact](
        self,
        x1: float | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@complexfloating, 0d +complex
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: ScalarT,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +complex, 0d T@complexfloating
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: complex | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def __call__(
        self,
        x1: float | np.bool,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d complex|float|int|bool, 0d complex|float|int|bool
    def __call__(
        self,
        x1: complex | np.bool,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[ScalarT: np.number](
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def __call__(
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd|0d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyNumberT],
        x2: npt.NDArray[_AnyNumberT] | _AnyNumberT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumberT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_AnyNumberT],
        x2: _ArrayJustND[_AnyNumberT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumberT]: ...
    @overload  # Nd T, Nd|0d T
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _AnyNumberT],
        x2: _Array[_AnyShapeT, _AnyNumberT] | _AnyNumberT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_AnyShapeT, _AnyNumberT]: ...
    @overload  # 0d T, Nd T
    def __call__(
        self,
        x1: _AnyNumberT,
        x2: _Array[_ShapeT, _AnyNumberT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_ShapeT, _AnyNumberT]: ...
    @overload  # Nd T@integer, 0d int
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: _Array[ShapeT, IntT],
        x2: int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # 0d int, Nd T@integer
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: int,
        x2: _Array[ShapeT, IntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # Nd T@inexact, 0d float
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _Array[ShapeT, InexactT],
        x2: _JustFloat | int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # 0d float, Nd T@inexact
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _JustFloat | int,
        x2: _Array[ShapeT, InexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # ?d +i8, ?d +i8
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_i8, bool],
        x2: _NativeDualArrayLike[_to_i8, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int8]: ...
    @overload  # ?d ~i64, ?d +i64
    def __call__(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def __call__(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def __call__(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def __call__(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def __call__(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def __call__[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def __call__[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def __call__(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def __call__(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~obj, ?d +obj
    def __call__(
        self,
        x1: npt.NDArray[np.object_],
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def __call__(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d ~timedelta, ?d +timedelta  (if timedelta in domain)
    def __call__(
        self: _ufunc_21_pow_sub[np.timedelta64],
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d +timedelta, ?d ~timedelta  (if timedelta in domain)
    def __call__(
        self: _ufunc_21_pow_sub[np.timedelta64],
        x1: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d ~datetime64, ?d +timedelta  (if datetime in domain)
    def __call__(
        self: _ufunc_21_pow_sub[np.datetime64],
        x1: _NativeArrayLike[np.datetime64],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.datetime64]: ...
    @overload  # ?d ~datetime64, ?d ~datetime64  (if datetime in domain)
    def __call__(
        self: _ufunc_21_pow_sub[np.datetime64],
        x1: _NativeArrayLike[np.datetime64],
        x2: _NativeArrayLike[np.datetime64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # Nd T@inexact, ?d +f16
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def __call__[ScalarT: np.number | np.object_](
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumberObj_co,
        x2: _ArrayLikeNumberObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeNumberObj_co,
        x2: _ArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    # NOTE: keep in sync with `__call__`
    @override
    @overload  # 0d +i8, 0d +i8
    def outer(  # pyrefly:ignore[bad-override]
        self,
        x1: bool | _to_i8,
        x2: bool | _to_i8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int8: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def outer(
        self,
        x1: int | np.bool,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def outer(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def outer(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def outer(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def outer(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def outer(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def outer(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def outer[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def outer[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def outer(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def outer(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def outer(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def outer(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def outer(
        self,
        x1: np.complex128,
        x2: _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def outer(
        self,
        x1: _to_c128,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c64, 0d +c64
    def outer(
        self,
        x1: np.complex64,
        x2: _to_c64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d ~c64
    def outer(
        self,
        x1: _to_c64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~c64, 0d ~f64
    def outer(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d ~c64
    def outer(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~timedelta, 0d +timedelta  (if timedelta in domain)
    def outer(
        self: _ufunc_21_pow_sub[np.timedelta64],
        x1: np.timedelta64,
        x2: np.timedelta64 | _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d +timedelta, 0d ~timedelta  (if timedelta in domain)
    def outer(
        self: _ufunc_21_pow_sub[np.timedelta64],
        x1: np.timedelta64 | _IntLike_co,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d ~datetime64, 0d +timedelta  (if datetime in domain)
    def outer(
        self: _ufunc_21_pow_sub[np.datetime64],
        x1: np.datetime64,
        x2: np.timedelta64 | _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.datetime64: ...
    @overload  # 0d ~datetime64, 0d ~datetime64  (if datetime in domain)
    def outer(
        self: _ufunc_21_pow_sub[np.datetime64],
        x1: np.datetime64,
        x2: np.datetime64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d T@inexact, 0d +float
    def outer[ScalarT: np.inexact](
        self,
        x1: ScalarT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@inexact
    def outer[ScalarT: np.inexact](
        self,
        x1: float | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@complexfloating, 0d +complex
    def outer[ScalarT: np.complexfloating](
        self,
        x1: ScalarT,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +complex, 0d T@complexfloating
    def outer[ScalarT: np.complexfloating](
        self,
        x1: complex | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def outer(
        self,
        x1: float | np.bool,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d complex|float|int|bool, 0d complex|float|int|bool
    def outer(
        self,
        x1: complex | np.bool,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[ScalarT: np.number](
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def outer(
        self,
        x1: _NumberLike_co,
        x2: _NumberLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd T  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyNumberT],
        x2: npt.NDArray[_AnyNumberT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumberT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyNumberT],
        x2: _ArrayJustND[_AnyNumberT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumberT]: ...
    @overload  # 1d T, 1d T
    def outer(
        self,
        x1: Array1D[_AnyNumberT],
        x2: Array1D[_AnyNumberT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, _AnyNumberT]: ...
    @overload  # ?d +i8, ?d +i8
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_i8, bool],
        x2: _NativeDualArrayLike[_to_i8, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int8]: ...
    @overload  # ?d ~i64, ?d +i64
    def outer(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def outer(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def outer(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def outer(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def outer(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def outer(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def outer[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def outer[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def outer(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def outer(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def outer(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def outer(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def outer(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c64, ?d +c64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def outer(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~obj, ?d +obj
    def outer(
        self,
        x1: npt.NDArray[np.object_],
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def outer(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d ~timedelta, ?d +timedelta  (if timedelta in domain)
    def outer(
        self: _ufunc_21_pow_sub[np.timedelta64],
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d +timedelta, ?d ~timedelta  (if timedelta in domain)
    def outer(
        self: _ufunc_21_pow_sub[np.timedelta64],
        x1: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d ~datetime64, ?d +timedelta  (if datetime in domain)
    def outer(
        self: _ufunc_21_pow_sub[np.datetime64],
        x1: _NativeArrayLike[np.datetime64],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.datetime64]: ...
    @overload  # ?d ~datetime64, ?d ~datetime64  (if datetime in domain)
    def outer(
        self: _ufunc_21_pow_sub[np.datetime64],
        x1: _NativeArrayLike[np.datetime64],
        x2: _NativeArrayLike[np.datetime64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # Nd T@inexact, ?d +f16
    def outer[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def outer[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def outer[ScalarT: np.complexfloating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def outer[ScalarT: np.complexfloating | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def outer[ScalarT: np.number | np.object_](
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumberObj_co,
        x2: _ArrayLikeNumberObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: _ArrayLikeNumberObj_co,
        x2: _ArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_number | np.object_], indices: _ArrayLikeInt, b: _ArrayLikeNumberObj_co, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at(
        self: _ufunc_21_pow_sub[np.timedelta64 | np.datetime64],
        a: npt.NDArray[np.timedelta64 | np.datetime64 | _to_integer],
        indices: _ArrayLikeInt,
        b: _DualArrayLike[np.dtype[np.timedelta64 | _to_integer], int],
        /,
    ) -> None: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d T  (workaround)
    def reduce[ScalarT: np.number](  # pyrefly:ignore[bad-override]
        self,
        array: _ArrayJustND[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # 1d T
    def reduce[ScalarT: np.number](
        self,
        array: Array1D[ScalarT],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # 2d T
    def reduce[ScalarT: np.number](
        self,
        array: Array2D[ScalarT],
        /,
        axis: int | tuple[int] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[ScalarT]: ...
    @overload  # Nd T, keepdims=True
    def reduce[ShapeT: _Shape, ScalarT: np.number](
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def reduce[ScalarT: np.number](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # known scalar type, axis=None
    def reduce[ScalarT: np.number](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # known scalar type, keepdims=True
    def reduce[ScalarT: np.number](
        self,
        array: _ArrayLike[ScalarT],
        /,
        *,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # object_
    def reduce(
        self,
        array: npt.NDArray[np.object_],
        /,
        *,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.object_[Any]] | Any: ...
    @overload  # ~object_, axis=None
    def reduce(
        self,
        array: npt.NDArray[np.object_],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Any: ...
    @overload  # object_, keepdims=True
    def reduce(
        self,
        array: npt.NDArray[np.object_],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.object_[Any]]: ...
    @overload  # ~bool
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: bool | _to_i8 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int8] | Any: ...
    @overload  # ~bool, axis=None
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: bool | _to_i8 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.int8: ...
    @overload  # ~bool, keepdims=True
    def reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: bool | _to_i8 = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int8]: ...
    @overload  # ~timedelta64  (if timedelta in domain)
    def reduce[TimedeltaT: np.timedelta64](
        self: _ufunc_21_pow_sub[np.timedelta64],
        array: _ArrayLike[TimedeltaT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: np.timedelta64 | _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[TimedeltaT] | Any: ...
    @overload  # ~timedelta64, axis=None  (if timedelta in domain)
    def reduce[TimedeltaT: np.timedelta64](
        self: _ufunc_21_pow_sub[np.timedelta64],
        array: _ArrayLike[TimedeltaT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: np.timedelta64 | _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> TimedeltaT: ...
    @overload  # ~timedelta64, keepdims=True  (if timedelta in domain)
    def reduce[TimedeltaT: np.timedelta64](
        self: _ufunc_21_pow_sub[np.timedelta64],
        array: _ArrayLike[TimedeltaT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: np.timedelta64 | _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[TimedeltaT]: ...
    @overload  # ~int
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_] | Any: ...
    @overload  # ~int, axis=None
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.int_: ...
    @overload  # ~int, keepdims=True
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | Any: ...
    @overload  # ~float, axis=None
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float64: ...
    @overload  # ~float, keepdims=True
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128] | Any: ...
    @overload  # ~complex, axis=None
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.complex128: ...
    @overload  # ~complex, keepdims=True
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduce[ScalarT: _to_number | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # dtype=<unknown>
    def reduce(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[Any] | Any: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def reduceat[ShapeT: _Shape, ScalarT: np.number](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd ~bool
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.bool],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.int8]: ...
    @overload  # known scalar type
    def reduceat[ScalarT: np.number](
        self,
        array: _ArrayLike[ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~bool
    def reduceat(
        self,
        array: _ArrayLikeBool_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int8]: ...
    @overload  # object_
    def reduceat(
        self,
        array: npt.NDArray[np.object_],
        /,
        indices: tuple[int, ...],
        *,
        axis: int = 0,
        dtype: None = None,
        out: None = None,
    ) -> npt.NDArray[np.object_[Any]]: ...
    @overload  # ~timedelta64  (if timedelta in domain)
    def reduceat[TimedeltaT: np.timedelta64](
        self: _ufunc_21_pow_sub[np.timedelta64],
        array: _ArrayLike[TimedeltaT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[TimedeltaT]: ...
    @overload  # ~int
    def reduceat(
        self,
        array: _NestedList[int],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def reduceat(
        self,
        array: _NestedList[float],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def reduceat(
        self,
        array: _NestedList[complex],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduceat[ScalarT: np.number | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def reduceat(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def reduceat[OutT: npt.NDArray[np.number | np.object_]](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, indices, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def segmented_reduce[ShapeT: _Shape, ScalarT: np.number](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd ~bool
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.bool],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: bool | _to_i8 = ...,
    ) -> _Array[ShapeT, np.int8]: ...
    @overload  # known scalar type
    def segmented_reduce[ScalarT: np.number](
        self,
        array: _ArrayLike[ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~bool
    def segmented_reduce(
        self,
        array: _ArrayLikeBool_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: bool | _to_i8 = ...,
    ) -> npt.NDArray[np.int8]: ...
    @overload  # object_
    def segmented_reduce(
        self,
        array: npt.NDArray[np.object_],
        /,
        starts: tuple[int, ...],
        stops: tuple[int, ...],
        *,
        axis: int = 0,
        dtype: None = None,
        out: None = None,
        initial: object = ...,
    ) -> npt.NDArray[np.object_[Any]]: ...
    @overload  # ~timedelta64  (if timedelta in domain)
    def segmented_reduce[TimedeltaT: np.timedelta64](
        self: _ufunc_21_pow_sub[np.timedelta64],
        array: _ArrayLike[TimedeltaT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: np.timedelta64 | _IntLike_co = ...,
    ) -> npt.NDArray[TimedeltaT]: ...
    @overload  # ~int
    def segmented_reduce(
        self,
        array: _NestedList[int],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def segmented_reduce(
        self,
        array: _NestedList[float],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def segmented_reduce(
        self,
        array: _NestedList[complex],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def segmented_reduce[ScalarT: np.number | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def segmented_reduce(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: npt.NDArray[np.number | np.object_]](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        initial: _NumberLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, indices, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _NumberLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def accumulate[ShapeT: _Shape, ScalarT: np.number](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd ~bool
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.bool],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.int8]: ...
    @overload  # known scalar type
    def accumulate[ScalarT: np.number](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~bool
    def accumulate(
        self,
        array: _ArrayLikeBool_co,
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int8]: ...
    @overload  # object_
    def accumulate(
        self,
        array: npt.NDArray[np.object_],
        /,
        *,
        axis: int = 0,
        dtype: None = None,
        out: None = None,
    ) -> npt.NDArray[np.object_[Any]]: ...
    @overload  # ~timedelta64  (if timedelta in domain)
    def accumulate[TimedeltaT: np.timedelta64](
        self: _ufunc_21_pow_sub[np.timedelta64],
        array: _ArrayLike[TimedeltaT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[TimedeltaT]: ...
    @overload  # ~int
    def accumulate(
        self,
        array: _NestedList[int],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def accumulate(
        self,
        array: _NestedList[float],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def accumulate(
        self,
        array: _NestedList[complex],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def accumulate[ScalarT: np.number | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def accumulate(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def accumulate[OutT: npt.NDArray[np.number | np.object_]](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# ?bBhHiIlLqQefdgFDGmOT, ?bBhHiIlLqQefdgFDGmOT => ?bBhHiIlLqQefdgFDGmOT
#
# This builds upon `_ufunc_21_mod`, and only covers the i64/i32/i8/u8 int promotions,
# the closed f32/f64 float promotions, and the closed c64/c128 complex promotions.
#
# Unlike `_ufunc_21_pow_sub`, this one also supports `bool`, and `timedelta64` can also
# be used with `floating` input (which `subtract` rejects).
@type_check_only
class _ufunc_21_multiply(_ufunc_21[Literal[1]]):  # type: ignore[misc]
    @override
    @overload  # 0d bool, 0d bool
    def __call__(
        self,
        x1: bool | np.bool,
        x2: bool | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def __call__(
        self,
        x1: int,
        x2: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def __call__(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def __call__(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def __call__(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def __call__(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def __call__(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def __call__(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def __call__[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def __call__[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def __call__(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def __call__(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def __call__(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def __call__(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def __call__(
        self,
        x1: np.complex128,
        x2: _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def __call__(
        self,
        x1: _to_c128,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c64, 0d +c64
    def __call__(
        self,
        x1: np.complex64,
        x2: _to_c64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d ~c64
    def __call__(
        self,
        x1: _to_c64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~c64, 0d ~f64
    def __call__(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d ~c64
    def __call__(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~timedelta, 0d +timedelta
    def __call__(
        self,
        x1: np.timedelta64,
        x2: np.timedelta64 | _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d +timedelta, 0d ~timedelta
    def __call__(
        self,
        x1: np.timedelta64 | _FloatLike_co,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d T@inexact, 0d +float
    def __call__[ScalarT: np.inexact](
        self,
        x1: ScalarT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@inexact
    def __call__[ScalarT: np.inexact](
        self,
        x1: float | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@complexfloating, 0d +complex
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: ScalarT,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +complex, 0d T@complexfloating
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: complex | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def __call__(
        self,
        x1: float,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d complex|float|int|bool, 0d complex|float|int|bool
    def __call__(
        self,
        x1: complex,
        x2: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[ScalarT: _to_number](
        self,
        x1: _NumericLike_co,
        x2: _NumericLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def __call__(
        self,
        x1: _NumericLike_co,
        x2: _NumericLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd|0d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyNumericT],
        x2: npt.NDArray[_AnyNumericT] | _AnyNumericT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_AnyNumericT],
        x2: _ArrayJustND[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # Nd T, Nd|0d T
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _AnyNumericT],
        x2: _Array[_AnyShapeT, _AnyNumericT] | _AnyNumericT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_AnyShapeT, _AnyNumericT]: ...
    @overload  # 0d T, Nd T
    def __call__(
        self,
        x1: _AnyNumericT,
        x2: _Array[_ShapeT, _AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_ShapeT, _AnyNumericT]: ...
    @overload  # Nd T@integer, 0d int
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: _Array[ShapeT, IntT],
        x2: int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # 0d int, Nd T@integer
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: int,
        x2: _Array[ShapeT, IntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # Nd T@inexact, 0d float
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _Array[ShapeT, InexactT],
        x2: _JustFloat | int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # 0d float, Nd T@inexact
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _JustFloat | int,
        x2: _Array[ShapeT, InexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # ?d +bool, ?d +bool
    def __call__(
        self,
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ?d ~i64, ?d +i64
    def __call__(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def __call__(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def __call__(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def __call__(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def __call__(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def __call__[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def __call__[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def __call__(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def __call__(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~obj, ?d +obj
    def __call__(
        self,
        x1: npt.NDArray[np.object_],
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def __call__(
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d ~timedelta, ?d +timedelta
    def __call__(
        self,
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_floating, float],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d +timedelta, ?d ~timedelta
    def __call__(
        self,
        x1: _NativeDualArrayLike[np.timedelta64 | _to_floating, float],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d ~T, ?d ~integer
    def __call__(
        self,
        x1: np.ndarray[Any, np.dtypes.StringDType],
        x2: _NativeDualArrayLike[np.integer, int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType]: ...
    @overload  # ?d ~integer, ?d ~T
    def __call__(
        self,
        x1: _NativeDualArrayLike[np.integer, int],
        x2: np.ndarray[Any, np.dtypes.StringDType],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType]: ...
    @overload  # Nd T@inexact, ?d +f16
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def __call__[ScalarT: _to_number | np.object_](
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumericObj_co,
        x2: _ArrayLikeNumericObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeNumericObj_co,
        x2: _ArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    # NOTE: keep in sync with `__call__`
    @override
    @overload  # 0d bool, 0d bool
    def outer(  # pyrefly:ignore[bad-override]
        self,
        x1: bool | np.bool,
        x2: bool | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def outer(
        self,
        x1: int,
        x2: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def outer(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def outer(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def outer(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def outer(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def outer(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def outer(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def outer[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def outer[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def outer(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def outer(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def outer(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def outer(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def outer(
        self,
        x1: np.complex128,
        x2: _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def outer(
        self,
        x1: _to_c128,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c64, 0d +c64
    def outer(
        self,
        x1: np.complex64,
        x2: _to_c64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d ~c64
    def outer(
        self,
        x1: _to_c64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~c64, 0d ~f64
    def outer(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d ~c64
    def outer(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~timedelta, 0d +timedelta
    def outer(
        self,
        x1: np.timedelta64,
        x2: np.timedelta64 | _FloatLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d +timedelta, 0d ~timedelta
    def outer(
        self,
        x1: np.timedelta64 | _FloatLike_co,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d T@inexact, 0d +float
    def outer[ScalarT: np.inexact](
        self,
        x1: ScalarT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@inexact
    def outer[ScalarT: np.inexact](
        self,
        x1: float | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@complexfloating, 0d +complex
    def outer[ScalarT: np.complexfloating](
        self,
        x1: ScalarT,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +complex, 0d T@complexfloating
    def outer[ScalarT: np.complexfloating](
        self,
        x1: complex | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def outer(
        self,
        x1: float,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d complex|float|int|bool, 0d complex|float|int|bool
    def outer(
        self,
        x1: complex,
        x2: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[ScalarT: _to_number](
        self,
        x1: _NumericLike_co,
        x2: _NumericLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def outer(
        self,
        x1: _NumericLike_co,
        x2: _NumericLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd T  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyNumericT],
        x2: npt.NDArray[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyNumericT],
        x2: _ArrayJustND[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # 1d T, 1d T
    def outer(
        self,
        x1: Array1D[_AnyNumericT],
        x2: Array1D[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, _AnyNumericT]: ...
    @overload  # ?d +bool, ?d +bool
    def outer(
        self,
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ?d ~i64, ?d +i64
    def outer(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def outer(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def outer(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def outer(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def outer(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def outer(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def outer[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def outer[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def outer(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def outer(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def outer(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def outer(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def outer(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c64, ?d +c64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def outer(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~obj, ?d +obj
    def outer(
        self,
        x1: npt.NDArray[np.object_],
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def outer(
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d ~timedelta, ?d +timedelta
    def outer(
        self,
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_floating, float],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d +timedelta, ?d ~timedelta
    def outer(
        self,
        x1: _NativeDualArrayLike[np.timedelta64 | _to_floating, float],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # Nd T@inexact, ?d +f16
    def outer[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def outer[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def outer[ScalarT: np.complexfloating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def outer[ScalarT: np.complexfloating | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def outer[ScalarT: _to_number | np.object_](
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumericObj_co,
        x2: _ArrayLikeNumericObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeArrayLikeNumericObj_co,
        x2: _NativeArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: _ArrayLikeNumericObj_co,
        x2: _ArrayLikeNumericObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    #
    @override
    @overload
    def at(self, a: npt.NDArray[_to_numeric | np.object_], indices: _ArrayLikeInt, b: _ArrayLikeNumericObj_co, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d T  (workaround)
    def reduce[ScalarT: np.inexact](  # pyrefly:ignore[bad-override]
        self,
        array: _ArrayJustND[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # 1d T
    def reduce[ScalarT: np.inexact](
        self,
        array: Array1D[ScalarT],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # 2d T
    def reduce[ScalarT: np.inexact](
        self,
        array: Array2D[ScalarT],
        /,
        axis: int | tuple[int] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[ScalarT]: ...
    @overload  # Nd T, keepdims=True
    def reduce[ShapeT: _Shape, ScalarT: np.inexact](
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def reduce[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # known scalar type, axis=None
    def reduce[ScalarT: np.inexact](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # ~object_, axis=None
    def reduce[T](
        self,
        array: npt.NDArray[np.object_[T]],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: _ArrayLikeBool_co = True,
    ) -> T: ...
    @overload  # known scalar type, keepdims=True
    def reduce[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +int
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_] | Any: ...
    @overload  # +int, axis=None
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.int_: ...
    @overload  # +int, keepdims=True
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~uint
    def reduce(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.uint] | Any: ...
    @overload  # ~uint, axis=None
    def reduce(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.uint: ...
    @overload  # ~uint, keepdims=True
    def reduce(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.uint]: ...
    @overload  # ~float
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | Any: ...
    @overload  # ~float, axis=None
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float64: ...
    @overload  # ~float, keepdims=True
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128] | Any: ...
    @overload  # ~complex, axis=None
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.complex128: ...
    @overload  # ~complex, keepdims=True
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduce[ScalarT: _to_number | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumberLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # dtype=<unknown>
    def reduce(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[Any] | Any: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def reduceat[ShapeT: _Shape, ScalarT: np.inexact | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +int
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.signedinteger | np.bool],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.int_]: ...
    @overload  # Nd ~uint
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.unsignedinteger],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.uint]: ...
    @overload  # known scalar type
    def reduceat[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +int
    def reduceat(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~uint
    def reduceat(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.uint]: ...
    @overload  # ~float
    def reduceat(
        self,
        array: _NestedList[float],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def reduceat(
        self,
        array: _NestedList[complex],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduceat[ScalarT: _to_number | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def reduceat(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def reduceat[OutT: npt.NDArray[_to_number | np.object_]](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, indices, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def segmented_reduce[ShapeT: _Shape, ScalarT: np.inexact | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumericLike_co = ...,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +int
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.signedinteger | np.bool],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> _Array[ShapeT, np.int_]: ...
    @overload  # Nd ~uint
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.unsignedinteger],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> _Array[ShapeT, np.uint]: ...
    @overload  # known scalar type
    def segmented_reduce[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumericLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +int
    def segmented_reduce(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~uint
    def segmented_reduce(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.uint]: ...
    @overload  # ~float
    def segmented_reduce(
        self,
        array: _NestedList[float],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def segmented_reduce(
        self,
        array: _NestedList[complex],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumericLike_co = ...,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def segmented_reduce[ScalarT: _to_number | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
        initial: _NumberLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def segmented_reduce(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
        initial: _NumericLike_co = ...,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: npt.NDArray[_to_number | np.object_]](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        initial: _NumericLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, indices, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _NumericLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def accumulate[ShapeT: _Shape, ScalarT: np.inexact | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +int
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.signedinteger | np.bool],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.int_]: ...
    @overload  # Nd ~uint
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.unsignedinteger],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.uint]: ...
    @overload  # known scalar type
    def accumulate[ScalarT: np.inexact | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +int
    def accumulate(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~uint
    def accumulate(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.uint]: ...
    @overload  # ~float
    def accumulate(
        self,
        array: _NestedList[float],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def accumulate(
        self,
        array: _NestedList[complex],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def accumulate[ScalarT: _to_number | np.object_](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def accumulate(
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def accumulate[OutT: npt.NDArray[_to_number | np.object_]](
        self,
        array: _ArrayLikeNumberObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# ?bBhHiIlLqQefdgFDGmMO[T], ?bBhHiIlLqQefdgFDGmMO[T] => ?bBhHiIlLqQefdgFDGmMO[T]
#
# Similar to `_ufunc_21_multiply`, but `timedelta64` is restricted to `integer` at most,
# also supports `datetime64 * datetime64`, does not support `object_ * complex`, and for
# `T` (`StringDType`) it only supports `T * T`.
@type_check_only
class _ufunc_21_extremum(_ufunc_21[Literal[None]], Generic[_T_contra]):  # type: ignore[misc]
    @override
    @overload  # 0d bool, 0d bool
    def __call__(
        self,
        x1: bool | np.bool,
        x2: bool | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def __call__(
        self,
        x1: int,
        x2: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def __call__(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def __call__(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def __call__(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def __call__(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def __call__(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def __call__(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def __call__[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def __call__[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def __call__(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def __call__(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def __call__(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def __call__(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def __call__(
        self,
        x1: np.complex128,
        x2: _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def __call__(
        self,
        x1: _to_c128,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c64, 0d +c64
    def __call__(
        self,
        x1: np.complex64,
        x2: _to_c64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d ~c64
    def __call__(
        self,
        x1: _to_c64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~c64, 0d ~f64
    def __call__(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d ~c64
    def __call__(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~timedelta, 0d +timedelta
    def __call__(
        self,
        x1: np.timedelta64,
        x2: np.timedelta64 | _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d +timedelta, 0d ~timedelta
    def __call__(
        self,
        x1: np.timedelta64 | _IntLike_co,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d ~datetime64, 0d ~datetime64
    def __call__[MT: np.datetime64](
        self,
        x1: MT,
        x2: MT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> MT: ...
    @overload  # 0d T@inexact, 0d +float
    def __call__[ScalarT: np.inexact](
        self,
        x1: ScalarT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@inexact
    def __call__[ScalarT: np.inexact](
        self,
        x1: float | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@complexfloating, 0d +complex
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: ScalarT,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +complex, 0d T@complexfloating
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: complex | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def __call__(
        self,
        x1: float,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d complex|float|int|bool, 0d complex|float|int|bool
    def __call__(
        self,
        x1: complex,
        x2: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[ScalarT: _to_numeric | np.datetime64](
        self,
        x1: _NumTimeLike_co,
        x2: _NumTimeLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def __call__(
        self,
        x1: _NumTimeLike_co,
        x2: _NumTimeLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd|0d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyNumericT],
        x2: npt.NDArray[_AnyNumericT] | _AnyNumericT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_AnyNumericT],
        x2: _ArrayJustND[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # Nd T, Nd|0d T
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _AnyNumericT],
        x2: _Array[_AnyShapeT, _AnyNumericT] | _AnyNumericT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_AnyShapeT, _AnyNumericT]: ...
    @overload  # 0d T, Nd T
    def __call__(
        self,
        x1: _AnyNumericT,
        x2: _Array[_ShapeT, _AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_ShapeT, _AnyNumericT]: ...
    @overload  # Nd T@integer, 0d int
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: _Array[ShapeT, IntT],
        x2: int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # 0d int, Nd T@integer
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: int,
        x2: _Array[ShapeT, IntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # Nd T@inexact, 0d float
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _Array[ShapeT, InexactT],
        x2: _JustFloat | int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # 0d float, Nd T@inexact
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _JustFloat | int,
        x2: _Array[ShapeT, InexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # ?d +bool, ?d +bool
    def __call__(
        self,
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ?d ~i64, ?d +i64
    def __call__(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def __call__(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def __call__(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def __call__(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def __call__(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def __call__[ScalarT: np.integer | np.timedelta64](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def __call__[ScalarT: np.integer | np.timedelta64](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def __call__(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def __call__(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~obj, ?d +obj
    def __call__(
        self,
        x1: npt.NDArray[np.object_],
        x2: npt.NDArray[np.object_] | _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def __call__(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d ~timedelta, ?d +timedelta
    def __call__(
        self,
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d +timedelta, ?d ~timedelta
    def __call__(
        self,
        x1: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d ~datetime, ?d ~datetime
    def __call__[MT: np.datetime64](
        self,
        x1: _NativeArrayLike[MT],
        x2: _NativeArrayLike[MT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[MT]: ...
    @overload  # ?d ~T, ?d ~T  (if `T` in domain)
    def __call__(
        self: _ufunc_21_extremum[str],
        x1: np.ndarray[Any, np.dtypes.StringDType],
        x2: np.ndarray[Any, np.dtypes.StringDType],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType]: ...
    @overload  # Nd T@inexact, ?d +f16
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def __call__[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_numeric | np.datetime64 | np.object_, complex],
        x2: _NativeDualArrayLike[_to_numeric | np.datetime64 | np.object_, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumTimeObj_co,
        x2: _ArrayLikeNumTimeObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_numeric | np.datetime64 | np.object_, complex],
        x2: _NativeDualArrayLike[_to_numeric | np.datetime64 | np.object_, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeNumTimeObj_co,
        x2: _ArrayLikeNumTimeObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    # NOTE: keep in sync with `__call__`
    @override
    @overload  # 0d bool, 0d bool
    def outer(  # pyrefly:ignore[bad-override]
        self,
        x1: bool | np.bool,
        x2: bool | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def outer(
        self,
        x1: int,
        x2: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def outer(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def outer(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def outer(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def outer(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def outer(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def outer(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def outer[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def outer[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def outer(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def outer(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def outer(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def outer(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def outer(
        self,
        x1: np.complex128,
        x2: _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def outer(
        self,
        x1: _to_c128,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c64, 0d +c64
    def outer(
        self,
        x1: np.complex64,
        x2: _to_c64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d ~c64
    def outer(
        self,
        x1: _to_c64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~c64, 0d ~f64
    def outer(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d ~c64
    def outer(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~timedelta, 0d +timedelta
    def outer(
        self,
        x1: np.timedelta64,
        x2: np.timedelta64 | _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d +timedelta, 0d ~timedelta
    def outer(
        self,
        x1: np.timedelta64 | _IntLike_co,
        x2: np.timedelta64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.timedelta64: ...
    @overload  # 0d ~datetime64, 0d ~datetime64
    def outer[MT: np.datetime64](
        self,
        x1: MT,
        x2: MT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> MT: ...
    @overload  # 0d T@inexact, 0d +float
    def outer[ScalarT: np.inexact](
        self,
        x1: ScalarT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@inexact
    def outer[ScalarT: np.inexact](
        self,
        x1: float | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@complexfloating, 0d +complex
    def outer[ScalarT: np.complexfloating](
        self,
        x1: ScalarT,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +complex, 0d T@complexfloating
    def outer[ScalarT: np.complexfloating](
        self,
        x1: complex | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def outer(
        self,
        x1: float,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d complex|float|int|bool, 0d complex|float|int|bool
    def outer(
        self,
        x1: complex,
        x2: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[ScalarT: _to_numeric | np.datetime64](
        self,
        x1: _NumTimeLike_co,
        x2: _NumTimeLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def outer(
        self,
        x1: _NumTimeLike_co,
        x2: _NumTimeLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd T  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyNumericT],
        x2: npt.NDArray[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyNumericT],
        x2: _ArrayJustND[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # 1d T, 1d T
    def outer(
        self,
        x1: Array1D[_AnyNumericT],
        x2: Array1D[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, _AnyNumericT]: ...
    @overload  # ?d +bool, ?d +bool
    def outer(
        self,
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ?d ~i64, ?d +i64
    def outer(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def outer(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def outer(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def outer(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def outer(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def outer(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def outer[ScalarT: np.integer | np.timedelta64](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def outer[ScalarT: np.integer | np.timedelta64](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def outer(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def outer(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def outer(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def outer(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def outer(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c64, ?d +c64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def outer(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~obj, ?d +obj
    def outer(
        self,
        x1: npt.NDArray[np.object_],
        x2: npt.NDArray[np.object_] | _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def outer(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d ~timedelta, ?d +timedelta
    def outer(
        self,
        x1: _NativeArrayLike[np.timedelta64],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d +timedelta, ?d ~timedelta
    def outer(
        self,
        x1: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        x2: _NativeArrayLike[np.timedelta64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.timedelta64]: ...
    @overload  # ?d ~datetime, ?d ~datetime
    def outer[MT: np.datetime64](
        self,
        x1: _NativeArrayLike[MT],
        x2: _NativeArrayLike[MT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[MT]: ...
    @overload  # ?d ~T, ?d ~T  (if `T` in domain)
    def outer(
        self: _ufunc_21_extremum[str],
        x1: np.ndarray[Any, np.dtypes.StringDType],
        x2: np.ndarray[Any, np.dtypes.StringDType],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType]: ...
    @overload  # Nd T@inexact, ?d +f16
    def outer[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def outer[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def outer[ScalarT: np.complexfloating](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def outer[ScalarT: np.complexfloating](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def outer[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_numeric | np.datetime64 | np.object_, complex],
        x2: _NativeDualArrayLike[_to_numeric | np.datetime64 | np.object_, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumTimeObj_co,
        x2: _ArrayLikeNumTimeObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_numeric | np.datetime64 | np.object_, complex],
        x2: _NativeDualArrayLike[_to_numeric | np.datetime64 | np.object_, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: _ArrayLikeNumTimeObj_co,
        x2: _ArrayLikeNumTimeObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    #
    @override
    @overload
    def at(  # pyrefly:ignore[bad-override]
        self,
        a: npt.NDArray[_to_numeric | np.datetime64 | np.object_],
        indices: _ArrayLikeInt,
        b: _ArrayLikeNumTimeObj_co,
        /,
    ) -> None: ...
    @overload
    def at(
        self: _ufunc_21_extremum[str],
        a: np.ndarray[Any, np.dtypes.StringDType],
        indices: _ArrayLikeInt,
        b: _DualArrayLike[np.dtypes.StringDType, str],
        /,
    ) -> None: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d T  (workaround)
    def reduce[ScalarT: _to_numeric | np.datetime64](  # pyrefly:ignore[bad-override]
        self,
        array: _ArrayJustND[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # 1d T
    def reduce[ScalarT: _to_numeric | np.datetime64](
        self,
        array: Array1D[ScalarT],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # 2d T
    def reduce[ScalarT: _to_numeric | np.datetime64](
        self,
        array: Array2D[ScalarT],
        /,
        axis: int | tuple[int] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[ScalarT]: ...
    @overload  # Nd T, keepdims=True
    def reduce[ShapeT: _Shape, ScalarT: _to_numeric | np.datetime64](
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def reduce[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # known scalar type, axis=None
    def reduce[ScalarT: _to_numeric | np.datetime64](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # ~object_, axis=None
    def reduce[T](
        self,
        array: npt.NDArray[np.object_[T]],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: T = ...,
        where: _ArrayLikeBool_co = True,
    ) -> T: ...
    @overload  # known scalar type, keepdims=True
    def reduce[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ~str
    def reduce(
        self: _ufunc_21_extremum[str],
        array: np.ndarray[Any, np.dtypes.StringDType],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: str = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType] | Any: ...
    @overload  # ~str, axis=None
    def reduce(
        self: _ufunc_21_extremum[str],
        array: np.ndarray[Any, np.dtypes.StringDType],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: str = ...,
        where: _ArrayLikeBool_co = True,
    ) -> str: ...
    @overload  # ~str, keepdims=True
    def reduce(
        self: _ufunc_21_extremum[str],
        array: np.ndarray[Any, np.dtypes.StringDType],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: str = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType]: ...
    @overload  # ~bool
    def reduce(
        self,
        array: _NestedSequence[bool],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool] | Any: ...
    @overload  # ~bool, axis=None
    def reduce(
        self,
        array: _NestedSequence[bool],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.bool: ...
    @overload  # ~bool, keepdims=True
    def reduce(
        self,
        array: _NestedSequence[bool],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ~int
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_] | Any: ...
    @overload  # ~int, axis=None
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.int_: ...
    @overload  # ~int, keepdims=True
    def reduce(
        self,
        array: _NestedList[int],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | Any: ...
    @overload  # ~float, axis=None
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float64: ...
    @overload  # ~float, keepdims=True
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128] | Any: ...
    @overload  # ~complex, axis=None
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.complex128: ...
    @overload  # ~complex, keepdims=True
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduce[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # dtype=<unknown>
    def reduce(
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[Any] | Any: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _NumTimeLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def reduceat[ShapeT: _Shape, ScalarT: _to_numeric | np.datetime64 | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def reduceat[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~str
    def reduceat[ShapeT: _Shape, DTypeT: np.dtypes.StringDType[Any]](
        self: _ufunc_21_extremum[str],
        array: np.ndarray[ShapeT, DTypeT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> np.ndarray[ShapeT, DTypeT]: ...
    @overload  # ~bool
    def reduceat(
        self,
        array: _NestedSequence[bool],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ~int
    def reduceat(
        self,
        array: _NestedList[int],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def reduceat(
        self,
        array: _NestedList[float],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def reduceat(
        self,
        array: _NestedList[complex],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def reduceat[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def reduceat(
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def reduceat[OutT: npt.NDArray[_to_numeric | np.datetime64 | np.object_]](
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, indices, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def segmented_reduce[ShapeT: _Shape, ScalarT: _to_numeric | np.datetime64 | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumTimeLike_co = ...,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def segmented_reduce[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumTimeLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~str
    def segmented_reduce[ShapeT: _Shape, DTypeT: np.dtypes.StringDType[Any]](
        self: _ufunc_21_extremum[str],
        array: np.ndarray[ShapeT, DTypeT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: str = ...,
    ) -> np.ndarray[ShapeT, DTypeT]: ...
    @overload  # ~bool
    def segmented_reduce(
        self,
        array: _NestedSequence[bool],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ~int
    def segmented_reduce(
        self,
        array: _NestedList[int],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def segmented_reduce(
        self,
        array: _NestedList[float],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def segmented_reduce(
        self,
        array: _NestedList[complex],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumTimeLike_co = ...,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def segmented_reduce[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
        initial: _NumTimeLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def segmented_reduce(
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
        initial: _NumTimeLike_co = ...,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: npt.NDArray[_to_numeric | np.datetime64 | np.object_]](
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        initial: _NumTimeLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, indices, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _NumericLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def accumulate[ShapeT: _Shape, ScalarT: _to_numeric | np.datetime64 | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def accumulate[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~str
    def accumulate[ShapeT: _Shape](
        self: _ufunc_21_extremum[str],
        array: np.ndarray[ShapeT, np.dtypes.StringDType],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> np.ndarray[ShapeT, np.dtypes.StringDType]: ...
    @overload  # ~bool
    def accumulate(
        self,
        array: _NestedSequence[bool],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ~int
    def accumulate(
        self,
        array: _NestedList[int],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~float
    def accumulate(
        self,
        array: _NestedList[float],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def accumulate(
        self,
        array: _NestedList[complex],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # dtype=<known>
    def accumulate[ScalarT: _to_numeric | np.datetime64 | np.object_](
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def accumulate(
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def accumulate[OutT: npt.NDArray[_to_numeric | np.datetime64 | np.object_]](
        self,
        array: _ArrayLikeNumTimeObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

# ?bBhHiIlLqQefdgFDGMmOSUT, ?bBhHiIlLqQefdgFDGmMOSUT => ?bBhHiIlLqQefdgFDGMmOSUT
#
# This builds upon `_ufunc_21_multiply`, and only covers the i64/i32/i8/u8 int promotions,
# the closed f32/f64 float promotions, and the closed c64/c128 complex promotions.
#
# Note that `add` handles `timedelta64` and `StringDType` inputs differently than `multiply`,
# so a dedicated `ufunc` subtype is used instead of parametrizing `_ufunc_21_multiply`.
@type_check_only
class _ufunc_21_add(_ufunc_21[Literal[0]]):  # type: ignore[misc]
    @override
    @overload  # 0d bool, 0d bool
    def __call__(
        self,
        x1: bool | np.bool,
        x2: bool | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def __call__(
        self,
        x1: int,
        x2: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def __call__(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def __call__(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def __call__(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def __call__(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def __call__(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def __call__(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def __call__[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def __call__[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def __call__(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def __call__(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def __call__(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def __call__(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def __call__(
        self,
        x1: np.complex128,
        x2: _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def __call__(
        self,
        x1: _to_c128,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c64, 0d +c64
    def __call__(
        self,
        x1: np.complex64,
        x2: _to_c64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d ~c64
    def __call__(
        self,
        x1: _to_c64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~c64, 0d ~f64
    def __call__(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d ~c64
    def __call__(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~timedelta | ~datetime64, 0d +timedelta
    def __call__[MT: np.timedelta64 | np.datetime64](
        self,
        x1: MT,
        x2: np.timedelta64 | _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> MT: ...
    @overload  # 0d +timedelta, 0d ~timedelta | ~datetime64
    def __call__[MT: np.timedelta64 | np.datetime64](
        self,
        x1: np.timedelta64 | _IntLike_co,
        x2: MT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> MT: ...
    @overload  # 0d T@inexact, 0d +float
    def __call__[ScalarT: np.inexact](
        self,
        x1: ScalarT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@inexact
    def __call__[ScalarT: np.inexact](
        self,
        x1: float | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@complexfloating, 0d +complex
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: ScalarT,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +complex, 0d T@complexfloating
    def __call__[ScalarT: np.complexfloating](
        self,
        x1: complex | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def __call__(
        self,
        x1: float,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d complex|float|int|bool, 0d complex|float|int|bool
    def __call__(
        self,
        x1: complex,
        x2: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d ~bytes, 0d ~bytes
    def __call__(
        self,
        x1: bytes | np.bytes_,
        x2: bytes | np.bytes_,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bytes_: ...
    @overload  # 0d ~str, 0d ~str
    def __call__(
        self,
        x1: str | np.str_,
        x2: str | np.str_,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.str_: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[ScalarT: _to_numeric | np.datetime64 | np.character](
        self,
        x1: _ScalarLike_co,
        x2: _ScalarLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def __call__(
        self,
        x1: _ScalarLike_co,
        x2: _ScalarLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd|0d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyNumericT],
        x2: npt.NDArray[_AnyNumericT] | _AnyNumericT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_AnyNumericT],
        x2: _ArrayJustND[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # Nd T, Nd|0d T
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _AnyNumericT],
        x2: _Array[_AnyShapeT, _AnyNumericT] | _AnyNumericT,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_AnyShapeT, _AnyNumericT]: ...
    @overload  # 0d T, Nd T
    def __call__(
        self,
        x1: _AnyNumericT,
        x2: _Array[_ShapeT, _AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_ShapeT, _AnyNumericT]: ...
    @overload  # Nd T@integer, 0d int
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: _Array[ShapeT, IntT],
        x2: int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # 0d int, Nd T@integer
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: int,
        x2: _Array[ShapeT, IntT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, IntT]: ...
    @overload  # Nd T@inexact, 0d float
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _Array[ShapeT, InexactT],
        x2: _JustFloat | int,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # 0d float, Nd T@inexact
    def __call__[ShapeT: _Shape, InexactT: np.inexact](
        self,
        x1: _JustFloat | int,
        x2: _Array[ShapeT, InexactT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[ShapeT, InexactT]: ...
    @overload  # ?d +bool, ?d +bool
    def __call__(
        self,
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ?d ~i64, ?d +i64
    def __call__(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def __call__(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def __call__(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def __call__(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def __call__(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def __call__[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +int, Nd T@integer
    def __call__[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def __call__(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def __call__(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~obj, ?d +obj
    def __call__(
        self,
        x1: npt.NDArray[np.object_],
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def __call__(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d ~timedelta | ~datetime, ?d +timedelta
    def __call__[MT: np.timedelta64 | np.datetime64](
        self,
        x1: _NativeArrayLike[MT],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[MT]: ...
    @overload  # ?d +timedelta, ?d ~timedelta | ~datetime
    def __call__[MT: np.timedelta64 | np.datetime64](
        self,
        x1: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        x2: _NativeArrayLike[MT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[MT]: ...
    @overload  # ?d ~T, ?d +T
    def __call__(
        self,
        x1: np.ndarray[Any, np.dtypes.StringDType],
        x2: _NativeArrayLikeStr_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType]: ...
    @overload  # ?d +T, ?d ~T
    def __call__(
        self,
        x1: _NativeArrayLikeStr_co,
        x2: np.ndarray[Any, np.dtypes.StringDType],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType]: ...
    @overload  # ?d +U, ?d +U
    def __call__(
        self,
        x1: _NativeDualArrayLike[np.str_, str],
        x2: _NativeDualArrayLike[np.str_, str],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.str_]: ...
    @overload  # ?d +S, ?d +S
    def __call__(
        self,
        x1: _NativeDualArrayLike[np.bytes_, bytes],
        x2: _NativeDualArrayLike[np.bytes_, bytes],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bytes_]: ...
    @overload  # Nd T@inexact, ?d +f16
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def __call__[ScalarT: np.generic](
        self,
        x1: _NativeArrayLike_co,
        x2: _NativeArrayLike_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLike_co,
        x2: _NativeArrayLike_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    # NOTE: keep in sync with `__call__`
    @override
    @overload  # 0d bool, 0d bool
    def outer(  # pyrefly:ignore[bad-override]
        self,
        x1: bool | np.bool,
        x2: bool | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bool: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def outer(
        self,
        x1: int,
        x2: int,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int_ | Any: ...
    @overload  # 0d ~i64, 0d +i64
    def outer(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d +i64, 0d ~i64
    def outer(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int64: ...
    @overload  # 0d ~i32, 0d +i32
    def outer(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d +i32, 0d ~i32
    def outer(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.int32: ...
    @overload  # 0d ~u8, 0d +u8
    def outer(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d +u8, 0d ~u8
    def outer(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.uint8: ...
    @overload  # 0d T@integer, 0d +int
    def outer[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d +int, 0d T@integer
    def outer[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> IntT: ...
    @overload  # 0d ~f64, 0d +f64
    def outer(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d +f64, 0d ~f64
    def outer(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64: ...
    @overload  # 0d ~f32, 0d +f32
    def outer(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d +f32, 0d ~f32
    def outer(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float32: ...
    @overload  # 0d ~c128, 0d +c128
    def outer(
        self,
        x1: np.complex128,
        x2: _to_c128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d +c128, 0d ~c128
    def outer(
        self,
        x1: _to_c128,
        x2: np.complex128,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~c64, 0d +c64
    def outer(
        self,
        x1: np.complex64,
        x2: _to_c64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d +c64, 0d ~c64
    def outer(
        self,
        x1: _to_c64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex64: ...
    @overload  # 0d ~c64, 0d ~f64
    def outer(
        self,
        x1: np.complex64,
        x2: np.float64 | _as_f64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~f64, 0d ~c64
    def outer(
        self,
        x1: np.float64 | _as_f64,
        x2: np.complex64,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128: ...
    @overload  # 0d ~timedelta | ~datetime64, 0d +timedelta
    def outer[MT: np.timedelta64 | np.datetime64](
        self,
        x1: MT,
        x2: np.timedelta64 | _IntLike_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> MT: ...
    @overload  # 0d +timedelta, 0d ~timedelta | ~datetime64
    def outer[MT: np.timedelta64 | np.datetime64](
        self,
        x1: np.timedelta64 | _IntLike_co,
        x2: MT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> MT: ...
    @overload  # 0d T@inexact, 0d +float
    def outer[ScalarT: np.inexact](
        self,
        x1: ScalarT,
        x2: float | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +float, 0d T@inexact
    def outer[ScalarT: np.inexact](
        self,
        x1: float | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d T@complexfloating, 0d +complex
    def outer[ScalarT: np.complexfloating](
        self,
        x1: ScalarT,
        x2: complex | np.bool,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d +complex, 0d T@complexfloating
    def outer[ScalarT: np.complexfloating](
        self,
        x1: complex | np.bool,
        x2: ScalarT,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def outer(
        self,
        x1: float,
        x2: float,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.float64 | Any: ...
    @overload  # 0d complex|float|int|bool, 0d complex|float|int|bool
    def outer(
        self,
        x1: complex,
        x2: complex,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.complex128 | Any: ...
    @overload  # 0d ~bytes, 0d ~bytes
    def outer(
        self,
        x1: bytes | np.bytes_,
        x2: bytes | np.bytes_,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.bytes_: ...
    @overload  # 0d ~str, 0d ~str
    def outer(
        self,
        x1: str | np.str_,
        x2: str | np.str_,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.str_: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[ScalarT: _to_numeric | np.datetime64 | np.character](
        self,
        x1: _ScalarLike_co,
        x2: _ScalarLike_co,
        /,
        *,
        out: None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> ScalarT: ...
    @overload  # 0d ?, 0d ?, dtype=<unknown>
    def outer(
        self,
        x1: _ScalarLike_co,
        x2: _ScalarLike_co,
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> Any: ...
    @overload  # ?d T, Nd T  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyNumericT],
        x2: npt.NDArray[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # Nd T, ?d T  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyNumericT],
        x2: _ArrayJustND[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[_AnyNumericT]: ...
    @overload  # 1d T, 1d T
    def outer(
        self,
        x1: Array1D[_AnyNumericT],
        x2: Array1D[_AnyNumericT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> _Array[_2D, _AnyNumericT]: ...
    @overload  # ?d +bool, ?d +bool
    def outer(
        self,
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ?d ~i64, ?d +i64
    def outer(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def outer(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def outer(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def outer(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def outer(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def outer(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def outer[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def outer[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def outer(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def outer(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def outer(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def outer(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def outer(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c64, ?d +c64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def outer(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~obj, ?d +obj
    def outer(
        self,
        x1: npt.NDArray[np.object_],
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def outer(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d ~timedelta | ~datetime, ?d +timedelta
    def outer[MT: np.timedelta64 | np.datetime64](
        self,
        x1: _NativeArrayLike[MT],
        x2: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[MT]: ...
    @overload  # ?d +timedelta, ?d ~timedelta | ~datetime
    def outer[MT: np.timedelta64 | np.datetime64](
        self,
        x1: _NativeDualArrayLike[np.timedelta64 | _to_integer, int],
        x2: _NativeArrayLike[MT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[MT]: ...
    @overload  # ?d ~T, ?d +T
    def outer(
        self,
        x1: np.ndarray[Any, np.dtypes.StringDType],
        x2: _NativeArrayLikeStr_co,
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType]: ...
    @overload  # ?d +T, ?d ~T
    def outer(
        self,
        x1: _NativeArrayLikeStr_co,
        x2: np.ndarray[Any, np.dtypes.StringDType],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> np.ndarray[tuple[Any, ...], np.dtypes.StringDType]: ...
    @overload  # ?d +U, ?d +U
    def outer(
        self,
        x1: _NativeDualArrayLike[np.str_, str],
        x2: _NativeDualArrayLike[np.str_, str],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.str_]: ...
    @overload  # ?d +S, ?d +S
    def outer(
        self,
        x1: _NativeDualArrayLike[np.bytes_, bytes],
        x2: _NativeDualArrayLike[np.bytes_, bytes],
        /,
        *,
        out: None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[np.bytes_]: ...
    @overload  # Nd T@inexact, ?d +f16
    def outer[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def outer[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def outer[ScalarT: np.complexfloating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def outer[ScalarT: np.complexfloating | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def outer[ScalarT: np.generic](
        self,
        x1: _NativeArrayLike_co,
        x2: _NativeArrayLike_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def outer[OutT: np.ndarray](
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeArrayLike_co,
        x2: _NativeArrayLike_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: npt.ArrayLike,
        x2: npt.ArrayLike,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21],
    ) -> npt.NDArray[Any]: ...

    #
    @override
    @overload
    def at(self, a: np.ndarray, indices: _ArrayLikeInt, b: npt.ArrayLike, /) -> None: ...  # pyrefly:ignore[bad-override]
    @overload
    def at[OtherT, IxT, OutT](self, a: _CanUfuncAt2L[OtherT, IxT, OutT], indices: IxT, b: OtherT, /) -> OutT: ...
    @overload
    def at[OtherT, IxT, OutT](self, a: OtherT, indices: IxT, b: _CanUfuncAt2R[OtherT, IxT, OutT], /) -> OutT: ...

    #
    @override
    @overload  # ?d T  (workaround)
    def reduce[ScalarT: np.inexact | np.timedelta64](  # pyrefly:ignore[bad-override]
        self,
        array: _ArrayJustND[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # 1d T
    def reduce[ScalarT: np.inexact | np.timedelta64](
        self,
        array: Array1D[ScalarT],
        /,
        axis: int | tuple[int] | None = 0,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # 2d T
    def reduce[ScalarT: np.inexact | np.timedelta64](
        self,
        array: Array2D[ScalarT],
        /,
        axis: int | tuple[int] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> Array1D[ScalarT]: ...
    @overload  # Nd T, keepdims=True
    def reduce[ShapeT: _Shape, ScalarT: np.inexact | np.timedelta64](
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # known scalar type
    def reduce[ScalarT: np.inexact | np.timedelta64 | np.character | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # known scalar type, axis=None
    def reduce[ScalarT: np.inexact | np.timedelta64 | np.character](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> ScalarT: ...
    @overload  # ~object_, axis=None
    def reduce[T](
        self,
        array: npt.NDArray[np.object_[T]],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: T = ...,
        where: _ArrayLikeBool_co = True,
    ) -> T: ...
    @overload  # known scalar type, keepdims=True
    def reduce[ScalarT: np.inexact | np.timedelta64 | np.character | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +int
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_] | Any: ...
    @overload  # +int, axis=None
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.int_: ...
    @overload  # +int, keepdims=True
    def reduce(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~uint
    def reduce(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.uint] | Any: ...
    @overload  # ~uint, axis=None
    def reduce(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.uint: ...
    @overload  # ~uint, keepdims=True
    def reduce(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _IntLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.uint]: ...
    @overload  # ~float
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64] | Any: ...
    @overload  # ~float, axis=None
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.float64: ...
    @overload  # ~float, keepdims=True
    def reduce(
        self,
        array: _NestedList[float],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _FloatLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128] | Any: ...
    @overload  # ~complex, axis=None
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.complex128: ...
    @overload  # ~complex, keepdims=True
    def reduce(
        self,
        array: _NestedList[complex],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ~str
    def reduce(
        self,
        array: _NestedSequence[str],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: str | np.str_ = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.str_] | Any: ...
    @overload  # ~str, axis=None
    def reduce(
        self,
        array: _NestedSequence[str],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: str | np.str_ = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.str_: ...
    @overload  # ~str, keepdims=True
    def reduce(
        self,
        array: _NestedSequence[str],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: str | np.str_ = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.str_]: ...
    @overload  # ~bytes
    def reduce(
        self,
        array: _NestedSequence[bytes],
        /,
        axis: int | tuple[int, ...] = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[False] = False,
        initial: bytes | np.bytes_ = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bytes_] | Any: ...
    @overload  # ~bytes, axis=None
    def reduce(
        self,
        array: _NestedSequence[bytes],
        /,
        axis: None,
        dtype: None = None,
        *,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: bytes | np.bytes_ = ...,
        where: _ArrayLikeBool_co = True,
    ) -> np.bytes_: ...
    @overload  # ~bytes, keepdims=True
    def reduce(
        self,
        array: _NestedSequence[bytes],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: Literal[True],
        initial: bytes | np.bytes_ = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[np.bytes_]: ...
    @overload  # dtype=<known>
    def reduce[ScalarT: np.generic](
        self,
        array: npt.ArrayLike,
        /,
        axis: int | tuple[int, ...] | None = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _ScalarLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[ScalarT] | Any: ...
    @overload  # dtype=<unknown>
    def reduce(
        self,
        array: npt.ArrayLike,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: EllipsisType | None = None,
        keepdims: bool = False,
        initial: _ScalarLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> npt.NDArray[Any] | Any: ...
    @overload  # out=<given>
    def reduce[OutT: np.ndarray](
        self,
        array: npt.ArrayLike,
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        keepdims: bool = False,
        initial: _ScalarLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduce", array, ...)
    def reduce[OutT](
        self,
        array: _CanUfuncReduce[OutT],
        /,
        axis: int | tuple[int, ...] | None = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | EllipsisType | None = None,
        keepdims: bool = False,
        initial: _NumericLike_co = ...,
        where: _ArrayLikeBool_co = True,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def reduceat[ShapeT: _Shape, ScalarT: np.inexact | np.timedelta64 | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +int
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.signedinteger | np.bool],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.int_]: ...
    @overload  # Nd ~uint
    def reduceat[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.unsignedinteger],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.uint]: ...
    @overload  # known scalar type
    def reduceat[ScalarT: np.inexact | np.timedelta64 | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +int
    def reduceat(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~uint
    def reduceat(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.uint]: ...
    @overload  # ~float
    def reduceat(
        self,
        array: _NestedList[float],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def reduceat(
        self,
        array: _NestedList[complex],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # Nd ~str
    def reduceat[ShapeT: _Shape, DTypeT: np.dtypes.StringDType[Any]](
        self,
        array: np.ndarray[ShapeT, DTypeT],
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> np.ndarray[ShapeT, DTypeT]: ...
    @overload  # dtype=<known>
    def reduceat[ScalarT: np.generic](
        self,
        array: _ArrayLikeNumericObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def reduceat(
        self,
        array: _ArrayLikeNumericObj_co,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def reduceat[OutT: np.ndarray](
        self,
        array: npt.ArrayLike,
        /,
        indices: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "reduceat", array, indices, ...)
    def reduceat[IxT, OutT](
        self,
        array: _CanUfuncReduceAt[IxT, OutT],
        /,
        indices: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def segmented_reduce[ShapeT: _Shape, ScalarT: np.inexact | np.timedelta64 | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumericLike_co = ...,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +int
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.signedinteger | np.bool],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> _Array[ShapeT, np.int_]: ...
    @overload  # Nd ~uint
    def segmented_reduce[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.unsignedinteger],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> _Array[ShapeT, np.uint]: ...
    @overload  # known scalar type
    def segmented_reduce[ScalarT: np.inexact | np.timedelta64 | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumericLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +int
    def segmented_reduce(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~uint
    def segmented_reduce(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _IntLike_co = ...,
    ) -> npt.NDArray[np.uint]: ...
    @overload  # ~float
    def segmented_reduce(
        self,
        array: _NestedList[float],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _FloatLike_co = ...,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def segmented_reduce(
        self,
        array: _NestedList[complex],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: _NumericLike_co = ...,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # Nd ~str
    def segmented_reduce[ShapeT: _Shape, DTypeT: np.dtypes.StringDType[Any]](
        self,
        array: np.ndarray[ShapeT, DTypeT],
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
        initial: str = ...,
    ) -> np.ndarray[ShapeT, DTypeT]: ...
    @overload  # dtype=<known>
    def segmented_reduce[ScalarT: np.generic](
        self,
        array: _ArrayLikeNumericObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
        initial: _ScalarLike_co = ...,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def segmented_reduce(
        self,
        array: _ArrayLikeNumericObj_co,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
        initial: _ScalarLike_co = ...,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def segmented_reduce[OutT: np.ndarray](
        self,
        array: npt.ArrayLike,
        /,
        starts: _ArrayLikeInt,
        stops: _ArrayLikeInt,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
        initial: _ScalarLike_co = ...,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "segmented_reduce", array, indices, ...)
    def segmented_reduce[IxT, OutT](
        self,
        array: _CanUfuncSegmentedReduce[IxT, OutT],
        /,
        starts: IxT,
        stops: IxT,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
        initial: _NumericLike_co = ...,
    ) -> OutT: ...

    #
    @override
    @overload  # Nd
    def accumulate[ShapeT: _Shape, ScalarT: np.inexact | np.timedelta64 | np.object_](  # pyrefly:ignore[bad-override]
        self,
        array: _Array[ShapeT, ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, ScalarT]: ...
    @overload  # Nd +int
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.signedinteger | np.bool],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.int_]: ...
    @overload  # Nd ~uint
    def accumulate[ShapeT: _Shape](
        self,
        array: _Array[ShapeT, np.unsignedinteger],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> _Array[ShapeT, np.uint]: ...
    @overload  # known scalar type
    def accumulate[ScalarT: np.inexact | np.timedelta64 | np.object_](
        self,
        array: _ArrayLike[ScalarT],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # +int
    def accumulate(
        self,
        array: _DualArrayLike[np.dtype[np.signedinteger | np.bool], int],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ~uint
    def accumulate(
        self,
        array: _ArrayLike[np.unsignedinteger],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.uint]: ...
    @overload  # ~float
    def accumulate(
        self,
        array: _NestedList[float],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ~complex
    def accumulate(
        self,
        array: _NestedList[complex],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # Nd ~str
    def accumulate[ShapeT: _Shape](
        self,
        array: np.ndarray[ShapeT, np.dtypes.StringDType],
        /,
        axis: int = 0,
        dtype: None = None,
        *,
        out: None = None,
    ) -> np.ndarray[ShapeT, np.dtypes.StringDType]: ...
    @overload  # dtype=<known>
    def accumulate[ScalarT: np.generic](
        self,
        array: _ArrayLikeNumericObj_co,
        /,
        axis: int = 0,
        *,
        dtype: _DTypeLike[ScalarT],
        out: None = None,
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # dtype=<unknown>
    def accumulate(
        self,
        array: _ArrayLikeNumericObj_co,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: None = None,
    ) -> npt.NDArray[Any]: ...
    @overload  # out=<given>
    def accumulate[OutT: np.ndarray](
        self,
        array: npt.ArrayLike,
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: OutT,
    ) -> OutT: ...
    @overload  # array.__array_ufunc__(self, "accumulate", array, ...)
    def accumulate[OutT](
        self,
        array: _CanUfuncAccumulate[OutT],
        /,
        axis: int = 0,
        dtype: npt.DTypeLike | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> OutT: ...

logical_and: Final[_ufunc_21_logical[Literal[True]]] = ...
logical_or: Final[_ufunc_21_logical[Literal[False]]] = ...
logical_xor: Final[_ufunc_21_logical[Literal[False]]] = ...

equal: Final[_ufunc_21_cmp] = ...
greater: Final[_ufunc_21_cmp] = ...
greater_equal: Final[_ufunc_21_cmp] = ...
less: Final[_ufunc_21_cmp] = ...
less_equal: Final[_ufunc_21_cmp] = ...
not_equal: Final[_ufunc_21_cmp] = ...

ldexp: Final[_ufunc_21_ldexp] = ...

float_power: Final[_ufunc_21_float_power] = ...

copysign: Final[_ufunc_21_f[None]] = ...
heaviside: Final[_ufunc_21_f[None]] = ...
logaddexp: Final[_ufunc_21_f[float]] = ...
logaddexp2: Final[_ufunc_21_f[float]] = ...
nextafter: Final[_ufunc_21_f[None]] = ...

# technically these also accept `object_` dtypes, but that requires the underlying python
# object to have a `.arctan2`/`.hypot()` method, which is unlikely to exist on non-numpy
# types, so it would be type-unsafe to (explicitly) allow `object_` dtypes here.
arctan2: Final[_ufunc_21_f[None]] = ...
hypot: Final[_ufunc_21_f[Literal[0]]] = ...

divide: Final[_ufunc_21_divide] = ...
true_divide = divide

gcd: Final[_ufunc_21_bio[Literal[0], np.integer | np.object_]] = ...
lcm: Final[_ufunc_21_bio[None, np.integer | np.object_]] = ...
left_shift: Final[_ufunc_21_bio[None, np.integer | np.object_]] = ...
right_shift: Final[_ufunc_21_bio[None, np.integer | np.object_]] = ...

bitwise_and: Final[_ufunc_21_bio[Literal[-1], np.bool | np.integer | np.object_]] = ...
bitwise_or: Final[_ufunc_21_bio[Literal[0], np.bool | np.integer | np.object_]] = ...
bitwise_xor: Final[_ufunc_21_bio[Literal[0], np.bool | np.integer | np.object_]] = ...

fmod: Final[_ufunc_21_mod[np.inexact, Never]] = ...
remainder: Final[_ufunc_21_mod[np.inexact | np.timedelta64 | np.object_, np.timedelta64]] = ...
mod = remainder
floor_divide: Final[_ufunc_21_mod[np.inexact | np.timedelta64 | np.object_, np.int64]] = ...

power: Final[_ufunc_21_pow_sub[np.bool | np.number | np.object_]] = ...
subtract: Final[_ufunc_21_pow_sub[np.bool | np.number | np.object_ | np.timedelta64 | np.datetime64]] = ...

multiply: Final[_ufunc_21_multiply] = ...

fmax: Final[_ufunc_21_extremum[Never]] = ...
fmin: Final[_ufunc_21_extremum[Never]] = ...
maximum: Final[_ufunc_21_extremum[str]] = ...
minimum: Final[_ufunc_21_extremum[str]] = ...

add: Final[_ufunc_21_add] = ...

# bBhHiIlLqQefdgm, bBhHiIlLqQefdgm => bBhHiIlLqQefdg, bBhHiIlLqQefdgm
#
# Only the i64/i32/i8/u8 int promotion rules are implemented
@type_check_only
class _ufunc_22_divmod(_ufunc_22):  # type: ignore[misc]
    @override
    @overload  # 0d +i8, 0d +i8
    def __call__(
        self,
        x1: bool | _to_i8,
        x2: bool | _to_i8,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int8]: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def __call__(
        self,
        x1: int | np.bool,
        x2: int | np.bool,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int_ | Any]: ...
    @overload  # 0d ~i64, 0d +i64
    def __call__(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int64]: ...
    @overload  # 0d +i64, 0d ~i64
    def __call__(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int64]: ...
    @overload  # 0d ~i32, 0d +i32
    def __call__(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int32]: ...
    @overload  # 0d +i32, 0d ~i32
    def __call__(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int32]: ...
    @overload  # 0d ~u8, 0d +u8
    def __call__(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.uint8]: ...
    @overload  # 0d +u8, 0d ~u8
    def __call__(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.uint8]: ...
    @overload  # 0d T@integer, 0d +int
    def __call__[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[IntT]: ...
    @overload  # 0d +int, 0d T@integer
    def __call__[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[IntT]: ...
    @overload  # 0d ~f64, 0d +f64
    def __call__(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float64]: ...
    @overload  # 0d +f64, 0d ~f64
    def __call__(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float64]: ...
    @overload  # 0d ~f32, 0d +f32
    def __call__(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float32]: ...
    @overload  # 0d +f32, 0d ~f32
    def __call__(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float32]: ...
    @overload  # 0d ~f80, 0d +f80
    def __call__(
        self,
        x1: np.longdouble,
        x2: _FloatLike_co,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.longdouble]: ...
    @overload  # 0d +f80, 0d ~f80
    def __call__(
        self,
        x1: _FloatLike_co,
        x2: np.longdouble,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.longdouble]: ...
    @overload  # 0d ~m64, 0d ~m64
    def __call__[MT: np.timedelta64](
        self,
        x1: MT,
        x2: MT,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> tuple[np.int64, MT]: ...
    @overload  # 0d T@floating, 0d +float
    def __call__[FloatT: np.floating](
        self,
        x1: FloatT,
        x2: float | np.bool,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[FloatT]: ...
    @overload  # 0d +float, 0d T@floating
    def __call__[FloatT: np.floating](
        self,
        x1: float | np.bool,
        x2: FloatT,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[FloatT]: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def __call__(
        self,
        x1: float | np.bool,
        x2: float | np.bool,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float64 | Any]: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def __call__[ScalarT: np.floating | np.integer](
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[ScalarT]: ...
    @overload  # 0d ?, 0d ?
    def __call__(
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[Any]: ...
    @overload  # ?d T, Nd|0d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyRealT],
        x2: npt.NDArray[_AnyRealT] | _AnyRealT,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[_AnyRealT]]: ...
    @overload  # Nd T, ?d T  (workaround)
    def __call__(
        self,
        x1: npt.NDArray[_AnyRealT],
        x2: _ArrayJustND[_AnyRealT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[_AnyRealT]]: ...
    @overload  # Nd T, Nd|0d T
    def __call__(
        self,
        x1: _Array[_AnyShapeT, _AnyRealT],
        x2: _Array[_AnyShapeT, _AnyRealT] | _AnyRealT,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[_Array[_AnyShapeT, _AnyRealT]]: ...
    @overload  # 0d T, Nd T
    def __call__(
        self,
        x1: _AnyRealT,
        x2: _Array[_ShapeT, _AnyRealT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[_Array[_ShapeT, _AnyRealT]]: ...
    @overload  # Nd T@integer, 0d int
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: _Array[ShapeT, IntT],
        x2: int,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[_Array[ShapeT, IntT]]: ...
    @overload  # 0d int, Nd T@integer
    def __call__[ShapeT: _Shape, IntT: np.integer](
        self,
        x1: int,
        x2: _Array[ShapeT, IntT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[_Array[ShapeT, IntT]]: ...
    @overload  # Nd T@floating, 0d float
    def __call__[ShapeT: _Shape, FloatT: np.floating](
        self,
        x1: _Array[ShapeT, FloatT],
        x2: _JustFloat | int,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[_Array[ShapeT, FloatT]]: ...
    @overload  # 0d float, Nd T@floating
    def __call__[ShapeT: _Shape, FloatT: np.floating](
        self,
        x1: _JustFloat | int,
        x2: _Array[ShapeT, FloatT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[_Array[ShapeT, FloatT]]: ...
    @overload  # ?d +i8, ?d +i8
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_i8, bool],
        x2: _NativeDualArrayLike[_to_i8, bool],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int8]]: ...
    @overload  # ?d ~i64, ?d +i64
    def __call__(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int64]]: ...
    @overload  # ?d +i64, ?d ~i64
    def __call__(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int64]]: ...
    @overload  # ?d ~i32, ?d +i32
    def __call__(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int32]]: ...
    @overload  # ?d +i32, ?d ~i32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int32]]: ...
    @overload  # ?d ~u8, ?d +u8
    def __call__(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.uint8]]: ...
    @overload  # ?d +u8, ?d ~u8
    def __call__(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.uint8]]: ...
    @overload  # Nd T@integer, ?d +bool
    def __call__[IntT: np.integer](
        self,
        x1: npt.NDArray[IntT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[IntT]]: ...
    @overload  # ?d +bool, Nd T@integer
    def __call__[IntT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[IntT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[IntT]]: ...
    @overload  # Nd ~int, ?d +int
    def __call__(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int_]]: ...
    @overload  # ?d +int, Nd ~int
    def __call__(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int_]]: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.float64]]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.float64]]: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.float32]]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.float32]]: ...
    @overload  # ?d ~f80, ?d +f80
    def __call__(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.longdouble]]: ...
    @overload  # ?d +f80, ?d ~f80
    def __call__(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.longdouble]]: ...
    @overload  # ?d ~m64, ?d ~m64
    def __call__[MT: np.timedelta64](
        self,
        x1: _NativeArrayLike[MT],
        x2: _NativeArrayLike[MT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[MT]]: ...
    @overload  # Nd T@floating, ?d +f16
    def __call__[FloatT: np.floating](
        self,
        x1: npt.NDArray[FloatT],
        x2: _NativeDualArrayLike[np.int8 | np.uint8 | np.bool, bool],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[FloatT]]: ...
    @overload  # ?d +f16, Nd T@floating
    def __call__[FloatT: np.floating | np.object_](
        self,
        x1: _NativeDualArrayLike[np.int8 | np.uint8 | np.bool, bool],
        x2: npt.NDArray[FloatT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[FloatT]]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def __call__[ScalarT: np.floating | np.integer](
        self,
        x1: npt.NDArray[_to_floating],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[ScalarT]]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def __call__[ScalarT: np.floating | np.integer](
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: npt.NDArray[_to_floating],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[ScalarT]]: ...
    @overload  # out=<given>
    def __call__[OutT1: np.ndarray, OutT2: np.ndarray](
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeFloat_co,
        /,
        out: tuple[OutT1, OutT2],
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> tuple[OutT1, OutT2]: ...
    @overload  # out=<given> (timedelta64)
    def __call__[OutT1: np.ndarray, OutT2: np.ndarray](
        self,
        x1: _ArrayLike[np.timedelta64],
        x2: _ArrayLike[np.timedelta64],
        /,
        out: tuple[OutT1, OutT2],
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> tuple[OutT1, OutT2]: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[Any]]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[Any]]: ...

    # keep in sync with `__call__`
    @override
    @overload  # 0d +i8, 0d +i8
    def outer(  # pyrefly:ignore[bad-override]
        self,
        x1: bool | _to_i8,
        x2: bool | _to_i8,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int8]: ...
    @overload  # 0d int|bool, 0d int|bool  (inevitably overlaps with previous overload)
    def outer(
        self,
        x1: int | np.bool,
        x2: int | np.bool,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int_ | Any]: ...
    @overload  # 0d ~i64, 0d +i64
    def outer(
        self,
        x1: np.int64,
        x2: _to_i64,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int64]: ...
    @overload  # 0d +i64, 0d ~i64
    def outer(
        self,
        x1: _to_i64,
        x2: np.int64,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int64]: ...
    @overload  # 0d ~i32, 0d +i32
    def outer(
        self,
        x1: np.int32,
        x2: _to_i32,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int32]: ...
    @overload  # 0d +i32, 0d ~i32
    def outer(
        self,
        x1: _to_i32,
        x2: np.int32,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.int32]: ...
    @overload  # 0d ~u8, 0d +u8
    def outer(
        self,
        x1: np.uint8,
        x2: _to_u8,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.uint8]: ...
    @overload  # 0d +u8, 0d ~u8
    def outer(
        self,
        x1: _to_u8,
        x2: np.uint8,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.uint8]: ...
    @overload  # 0d T@integer, 0d +int
    def outer[IntT: np.integer](
        self,
        x1: IntT,
        x2: int | np.bool,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[IntT]: ...
    @overload  # 0d +int, 0d T@integer
    def outer[IntT: np.integer](
        self,
        x1: int | np.bool,
        x2: IntT,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[IntT]: ...
    @overload  # 0d ~f64, 0d +f64
    def outer(
        self,
        x1: np.float64,
        x2: _to_f64,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float64]: ...
    @overload  # 0d +f64, 0d ~f64
    def outer(
        self,
        x1: _to_f64,
        x2: np.float64,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float64]: ...
    @overload  # 0d ~f32, 0d +f32
    def outer(
        self,
        x1: np.float32,
        x2: _to_f32,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float32]: ...
    @overload  # 0d +f32, 0d ~f32
    def outer(
        self,
        x1: _to_f32,
        x2: np.float32,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float32]: ...
    @overload  # 0d ~f80, 0d +f80
    def outer(
        self,
        x1: np.longdouble,
        x2: _FloatLike_co,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.longdouble]: ...
    @overload  # 0d +f80, 0d ~f80
    def outer(
        self,
        x1: _FloatLike_co,
        x2: np.longdouble,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.longdouble]: ...
    @overload  # 0d ~m64, 0d ~m64
    def outer[MT: np.timedelta64](
        self,
        x1: MT,
        x2: MT,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> tuple[np.int64, MT]: ...
    @overload  # 0d T@floating, 0d +float
    def outer[FloatT: np.floating](
        self,
        x1: FloatT,
        x2: float | np.bool,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[FloatT]: ...
    @overload  # 0d +float, 0d T@floating
    def outer[FloatT: np.floating](
        self,
        x1: float | np.bool,
        x2: FloatT,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[FloatT]: ...
    @overload  # 0d float|int|bool, 0d float|int|bool
    def outer(
        self,
        x1: float | np.bool,
        x2: float | np.bool,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[np.float64 | Any]: ...
    @overload  # 0d _, 0d _, dtype=<known>
    def outer[ScalarT: np.floating | np.integer](
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[ScalarT]: ...
    @overload  # 0d ?, 0d ?
    def outer(
        self,
        x1: _FloatLike_co,
        x2: _FloatLike_co,
        /,
        *,
        out: _tuple2[None] = (None, None),
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[Any]: ...
    @overload  # ?d T, Nd T  (workaround)
    def outer(
        self,
        x1: _ArrayJustND[_AnyRealT],
        x2: npt.NDArray[_AnyRealT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[_AnyRealT]]: ...
    @overload  # Nd T, ?d T  (workaround)
    def outer(
        self,
        x1: npt.NDArray[_AnyRealT],
        x2: _ArrayJustND[_AnyRealT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[_AnyRealT]]: ...
    @overload  # 1d T, 1d T
    def outer(
        self,
        x1: Array1D[_AnyRealT],
        x2: Array1D[_AnyRealT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[_Array[_2D, _AnyRealT]]: ...
    @overload  # ?d +i8, ?d +i8
    def outer(
        self,
        x1: _NativeDualArrayLike[_to_i8, bool],
        x2: _NativeDualArrayLike[_to_i8, bool],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int8]]: ...
    @overload  # ?d ~i64, ?d +i64
    def outer(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int64]]: ...
    @overload  # ?d +i64, ?d ~i64
    def outer(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int64]]: ...
    @overload  # ?d ~i32, ?d +i32
    def outer(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int32]]: ...
    @overload  # ?d +i32, ?d ~i32
    def outer(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int32]]: ...
    @overload  # ?d ~u8, ?d +u8
    def outer(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.uint8]]: ...
    @overload  # ?d +u8, ?d ~u8
    def outer(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.uint8]]: ...
    @overload  # Nd T@integer, ?d +bool
    def outer[IntT: np.integer](
        self,
        x1: npt.NDArray[IntT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[IntT]]: ...
    @overload  # ?d +bool, Nd T@integer
    def outer[IntT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[IntT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[IntT]]: ...
    @overload  # Nd ~int, ?d +int
    def outer(
        self,
        x1: _NestedList[int],
        x2: int | _NestedSequence[int],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int_]]: ...
    @overload  # ?d +int, Nd ~int
    def outer(
        self,
        x1: int | _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.int_]]: ...
    @overload  # ?d ~f64, ?d +f64
    def outer(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.float64]]: ...
    @overload  # ?d +f64, ?d ~f64
    def outer(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.float64]]: ...
    @overload  # ?d ~f32, ?d +f32
    def outer(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.float32]]: ...
    @overload  # ?d +f32, ?d ~f32
    def outer(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.float32]]: ...
    @overload  # ?d ~f80, ?d +f80
    def outer(
        self,
        x1: _NativeArrayLike[np.longdouble],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.longdouble]]: ...
    @overload  # ?d +f80, ?d ~f80
    def outer(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLike[np.longdouble],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[np.longdouble]]: ...
    @overload  # ?d ~m64, ?d ~m64
    def outer[MT: np.timedelta64](
        self,
        x1: _NativeArrayLike[MT],
        x2: _NativeArrayLike[MT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[MT]]: ...
    @overload  # Nd T@floating, ?d +f64
    def outer[FloatT: np.floating](
        self,
        x1: npt.NDArray[FloatT],
        x2: _NativeDualArrayLike[np.int8 | np.uint8 | np.bool, bool],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[FloatT]]: ...
    @overload  # ?d +f16, Nd T@floating
    def outer[FloatT: np.floating | np.object_](
        self,
        x1: _NativeDualArrayLike[np.int8 | np.uint8 | np.bool, bool],
        x2: npt.NDArray[FloatT],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[FloatT]]: ...
    @overload  # Nd _, ?d _, dtype=<known>
    def outer[ScalarT: np.floating | np.integer](
        self,
        x1: npt.NDArray[_to_floating],
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[ScalarT]]: ...
    @overload  # ?d _, Nd _, dtype=<known>
    def outer[ScalarT: np.floating | np.integer](
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: npt.NDArray[_to_floating],
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[ScalarT]]: ...
    @overload  # out=<given>
    def outer[OutT1: np.ndarray, OutT2: np.ndarray](
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeFloat_co,
        /,
        out: tuple[OutT1, OutT2],
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> tuple[OutT1, OutT2]: ...
    @overload  # out=<given> (timedelta64)
    def outer[OutT1: np.ndarray, OutT2: np.ndarray](
        self,
        x1: _ArrayLike[np.timedelta64],
        x2: _ArrayLike[np.timedelta64],
        /,
        out: tuple[OutT1, OutT2],
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> tuple[OutT1, OutT2]: ...
    @overload  # ?d ?, ?d ?
    def outer(
        self,
        x1: _NativeArrayLikeFloat_co,
        x2: _NativeArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[Any]]: ...
    @overload  # x1.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: _CanUfuncOuterL[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "outer", x1, x2, ...)
    def outer[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncOuterR[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def outer(
        self,
        x1: _ArrayLikeFloat_co,
        x2: _ArrayLikeFloat_co,
        /,
        *,
        out: EllipsisType | _tuple2[None] = (None, None),
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs22],
    ) -> _tuple2[npt.NDArray[Any]]: ...

divmod: Final[_ufunc_22_divmod] = ...

# ?bBhHiIlLqQefdgFDGO, ?bBhHiIlLqQefdgFDGO => ?bBhHiIlLqQefdgFDGO
# (m,n),(n)->(m) and (n),(n,m)->(m)  (i.e. output is always >0-d)
#
# Only the i64/i32/i8/u8 int promotion rules are implemented
@type_check_only
class _gufunc_21_matvec_vecmat(_gufunc_21):  # type: ignore[misc]
    @overload  # ?d ~bool, ?d ~bool
    def __call__(
        self,
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # ?d ~i64, ?d +i64
    def __call__(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def __call__(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d ~i32, ?d +i32
    def __call__(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d ~u8, ?d +u8
    def __call__(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def __call__(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # Nd T@integer, ?d +bool
    def __call__[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def __call__[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd ~int, ?d +int
    def __call__(
        self,
        x1: _NestedList[int],
        x2: _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def __call__(
        self,
        x1: _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d ~c128, ?d +c128
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~obj, ?d +obj
    def __call__(
        self,
        x1: npt.NDArray[np.object_],
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def __call__(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # Nd T@inexact, ?d +f16
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def __call__[ScalarT: np.number | np.bool | np.object_](
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumberObj_co,
        x2: _ArrayLikeNumberObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeNumberObj_co,
        x2: _ArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[Any]: ...

# ?bBhHiIlLqQefdgFDGO, ?bBhHiIlLqQefdgFDGO => ?bBhHiIlLqQefdgFDGO
# (n?,k),(k,m?)->(n?,m?) and (n),(n)->()  (i.e. output is 0d for both 1d input, otherwise >0d)
#
# Only the i64/i32/i8/u8 int promotion rules are implemented
#
# The `_ShapeT_co` param is the output shape for 2d x 2d.
@type_check_only
class _gufunc_21_matmul_vecdot(_gufunc_21, Generic[_ShapeT_co]):  # type: ignore[misc]
    @overload  # ?d ?, ?d|1d ?  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_to_number | np.object_],
        x2: _ArrayJustND[_to_number | np.object_] | Array1D[_to_number | np.object_] | Sequence[_NumberLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> Incomplete: ...
    @overload  # ?d|1d ?, ?d ?  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_to_number | np.object_] | Array1D[_to_number | np.object_] | Sequence[_NumberLike_co],
        x2: _ArrayJustND[_to_number | np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> Incomplete: ...
    @overload  # ?d T, 2d T  (workaround)
    def __call__(
        self,
        x1: _ArrayJustND[_AnyScalarT],
        x2: Array2D[_AnyScalarT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[_AnyScalarT]: ...
    @overload  # 2d T, ?d T  (workaround)
    def __call__(
        self,
        x1: Array2D[_AnyScalarT],
        x2: _ArrayJustND[_AnyScalarT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[_AnyScalarT]: ...
    @overload  # 1d T, 2d T
    def __call__(
        self,
        x1: Array1D[_AnyScalarT] | Sequence[_AnyScalarT | bool],
        x2: Array2D[_AnyScalarT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> Array1D[_AnyScalarT]: ...
    @overload  # 2d T, 1d T
    def __call__(
        self,
        x1: Array2D[_AnyScalarT],
        x2: Array1D[_AnyScalarT] | Sequence[_AnyScalarT | bool],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> Array1D[_AnyScalarT]: ...
    @overload  # 2d T, 2d T
    def __call__(
        self,
        x1: Array2D[_AnyScalarT],
        x2: Array2D[_AnyScalarT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> _Array[_ShapeT_co, _AnyScalarT]: ...
    @overload  # 1d ~bool, 1d ~bool
    def __call__(
        self,
        x1: Array1D[np.bool] | Sequence[bool | np.bool],
        x2: Array1D[np.bool] | Sequence[bool | np.bool],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.bool: ...
    @overload  # ?d ~bool, ?d ~bool
    def __call__(
        self,
        x1: _NativeArrayLikeBool_co,
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.bool]: ...
    @overload  # 1d ~i64, 1d +i64
    def __call__(
        self,
        x1: Array1D[np.int64],
        x2: Array1D[_to_integer] | Sequence[_IntLike_co],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.int64: ...
    @overload  # 1d +i64, 1d ~i64
    def __call__(
        self,
        x1: Array1D[_to_integer] | Sequence[_IntLike_co],
        x2: Array1D[np.int64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.int64: ...
    @overload  # ?d ~i64, ?d +i64
    def __call__(
        self,
        x1: _NativeArrayLike[np.int64],
        x2: _NativeArrayLikeInt64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # ?d +i64, ?d ~i64
    def __call__(
        self,
        x1: _NativeArrayLikeInt64_co,
        x2: _NativeArrayLike[np.int64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int64]: ...
    @overload  # 1d ~i32, 1d +i32
    def __call__(
        self,
        x1: Array1D[np.int32],
        x2: Array1D[_to_i32] | Sequence[int | _to_i32],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.int32: ...
    @overload  # 1d +i32, 1d ~i32
    def __call__(
        self,
        x1: Array1D[_to_i32] | Sequence[int | _to_i32],
        x2: Array1D[np.int32],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.int32: ...
    @overload  # ?d ~i32, ?d +i32
    def __call__(
        self,
        x1: _NativeArrayLike[np.int32],
        x2: _NativeArrayLike[_to_i32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # ?d +i32, ?d ~i32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_i32],
        x2: _NativeArrayLike[np.int32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int32]: ...
    @overload  # 1d ~u8, 1d +u8
    def __call__(
        self,
        x1: Array1D[np.uint8],
        x2: Array1D[_to_u8] | Sequence[int | _to_u8],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.uint8: ...
    @overload  # 1d +u8, 1d ~u8
    def __call__(
        self,
        x1: Array1D[_to_u8] | Sequence[int | _to_u8],
        x2: Array1D[np.uint8],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.uint8: ...
    @overload  # ?d ~u8, ?d +u8
    def __call__(
        self,
        x1: _NativeArrayLike[np.uint8],
        x2: _NativeArrayLike[_to_u8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # ?d +u8, ?d ~u8
    def __call__(
        self,
        x1: _NativeArrayLike[_to_u8],
        x2: _NativeArrayLike[np.uint8],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.uint8]: ...
    @overload  # 1d T@integer, 1d +biik
    def __call__[ScalarT: np.integer](
        self,
        x1: Array1D[ScalarT],
        x2: Array1D[np.bool] | Sequence[bool | np.bool],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> ScalarT: ...
    @overload  # 1d +bool, 1d T@integer
    def __call__[ScalarT: np.integer](
        self,
        x1: Array1D[np.bool] | Sequence[bool | np.bool],
        x2: Array1D[ScalarT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> ScalarT: ...
    @overload  # Nd T@integer, ?d +bool
    def __call__[ScalarT: np.integer](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeArrayLikeBool_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +bool, Nd T@integer
    def __call__[ScalarT: np.integer](
        self,
        x1: _NativeArrayLikeBool_co,
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # 1d ~int, 1d +int
    def __call__(
        self,
        x1: list[int],
        x2: Sequence[int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.int_: ...
    @overload  # 1d +int, 1d ~int
    def __call__(
        self,
        x1: Sequence[int],
        x2: list[int],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.int_: ...
    @overload  # Nd ~int, ?d +int
    def __call__(
        self,
        x1: _NestedList[int],
        x2: _NestedSequence[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # ?d +int, Nd ~int
    def __call__(
        self,
        x1: _NestedSequence[int],
        x2: _NestedList[int],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.int_]: ...
    @overload  # 1d ~f64, 1d +f64
    def __call__(
        self,
        x1: Array1D[np.float64] | list[float],
        x2: Array1D[_to_f64] | Sequence[float | _to_f64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.float64: ...
    @overload  # 1d +f64, 1d ~f64
    def __call__(
        self,
        x1: Array1D[_to_f64] | Sequence[float | _to_f64],
        x2: Array1D[np.float64] | list[float],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.float64: ...
    @overload  # ?d ~f64, ?d +f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64] | _NestedList[float],
        x2: _NativeArrayLikeFloat64_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # ?d +f64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLikeFloat64_co,
        x2: _NativeArrayLike[np.float64] | _NestedList[float],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.float64]: ...
    @overload  # 1d ~f32, 1d +f32
    def __call__(
        self,
        x1: Array1D[np.float32],
        x2: Array1D[_to_f32] | Sequence[_to_f32],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.float32: ...
    @overload  # 1d +f32, 1d ~f32
    def __call__(
        self,
        x1: Array1D[_to_f32] | Sequence[_to_f32],
        x2: Array1D[np.float32],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.float32: ...
    @overload  # ?d ~f32, ?d +f32
    def __call__(
        self,
        x1: _NativeArrayLike[np.float32],
        x2: _NativeArrayLike[_to_f32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # ?d +f32, ?d ~f32
    def __call__(
        self,
        x1: _NativeArrayLike[_to_f32],
        x2: _NativeArrayLike[np.float32],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.float32]: ...
    @overload  # 1d ~c128, 1d +c128
    def __call__(
        self,
        x1: Array1D[np.complex128] | list[complex],
        x2: Array1D[_to_c128] | Sequence[complex | _to_c128],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.complex128: ...
    @overload  # 1d +c128, 1d ~c128
    def __call__(
        self,
        x1: Array1D[_to_c128] | Sequence[complex | _to_c128],
        x2: Array1D[np.complex128] | list[complex],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.complex128: ...
    @overload  # ?d ~c128, ?d +c128
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex128] | _NestedList[complex],
        x2: _NativeDualArrayLike[_to_c128, complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d +c128, ?d ~c128
    def __call__(
        self,
        x1: _NativeDualArrayLike[_to_c128, complex],
        x2: _NativeArrayLike[np.complex128] | _NestedList[complex],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # 1d ~c64, 1d +c64
    def __call__(
        self,
        x1: Array1D[np.complex64],
        x2: Array1D[_to_c64] | Sequence[_to_c64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.complex64: ...
    @overload  # 1d +c64, 1d ~c64
    def __call__(
        self,
        x1: Array1D[_to_c64] | Sequence[_to_c64],
        x2: Array1D[np.complex64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.complex64: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[_to_c64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # ?d ~c64, ?d +c64
    def __call__(
        self,
        x1: _NativeArrayLike[_to_c64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex64]: ...
    @overload  # 1d ~c64, 1d ~f64
    def __call__(
        self,
        x1: Array1D[np.complex64],
        x2: Array1D[np.float64 | _as_f64] | Sequence[np.float64 | _as_f64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.complex128: ...
    @overload  # 1d ~f64, 1d ~c64
    def __call__(
        self,
        x1: Array1D[np.float64 | _as_f64] | Sequence[np.float64 | _as_f64],
        x2: Array1D[np.complex64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> np.complex128: ...
    @overload  # ?d ~c64, ?d ~f64
    def __call__(
        self,
        x1: _NativeArrayLike[np.complex64],
        x2: _NativeArrayLike[np.float64 | _as_f64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # ?d ~f64, ?d ~c64
    def __call__(
        self,
        x1: _NativeArrayLike[np.float64 | _as_f64],
        x2: _NativeArrayLike[np.complex64],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.complex128]: ...
    @overload  # 1d ~obj, 1d +obj
    def __call__(
        self,
        x1: Array1D[np.object_],
        x2: Array1D[_to_number | np.object_] | Sequence[_NumberLike_co],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> Incomplete: ...
    @overload  # 1d +obj, 1d ~obj
    def __call__(
        self,
        x1: Array1D[_to_number | np.object_] | Sequence[_NumberLike_co],
        x2: Array1D[np.object_],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> Incomplete: ...
    @overload  # ?d ~obj, ?d +obj
    def __call__(
        self,
        x1: npt.NDArray[np.object_],
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # ?d +obj, ?d ~obj
    def __call__(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: npt.NDArray[np.object_],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[np.object_]: ...
    @overload  # 1d T@inexact, 1d +float | +f16
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: Array1D[ScalarT],
        x2: Array1D[_to_f16] | Sequence[bool | _to_f16],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> ScalarT: ...
    @overload  # 1d +float | +f16, 1d T@inexact
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: Array1D[_to_f16] | Sequence[bool | _to_f16],
        x2: Array1D[ScalarT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> ScalarT: ...
    @overload  # Nd T@inexact, ?d +f16
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_f16, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +f16, Nd T@inexact
    def __call__[ScalarT: np.inexact | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_f16, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # 1d T@complexfloating, 1d +c64
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: Array1D[ScalarT],
        x2: Array1D[_to_c64] | Sequence[bool | _to_c64],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> ScalarT: ...
    @overload  # 1d +c64, 1d T@complexfloating
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: Array1D[_to_c64] | Sequence[bool | _to_c64],
        x2: Array1D[ScalarT],
        /,
        *,
        out: None = None,
        dtype: None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> ScalarT: ...
    @overload  # Nd T@complexfloating, ?d +c64
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: npt.NDArray[ScalarT],
        x2: _NativeDualArrayLike[_to_c64, bool],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # ?d +c64, Nd T@complexfloating
    def __call__[ScalarT: np.complexfloating | np.object_](
        self,
        x1: _NativeDualArrayLike[_to_c64, bool],
        x2: npt.NDArray[ScalarT],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # 1d _, 1d _, dtype=<known>
    def __call__[ScalarT: _to_number](
        self,
        x1: Array1D[_to_number | np.object_] | Sequence[_NumberLike_co],
        x2: Array1D[_to_number | np.object_] | Sequence[_NumberLike_co],
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> ScalarT: ...
    @overload  # ?d _, ?d _, dtype=<known>
    def __call__[ScalarT: _to_number | np.object_](
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: _DTypeLike[ScalarT],
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[ScalarT]: ...
    @overload  # out=<given>
    def __call__[OutT: np.ndarray](
        self,
        x1: _ArrayLikeNumberObj_co,
        x2: _ArrayLikeNumberObj_co,
        /,
        out: OutT,
        *,
        dtype: npt.DTypeLike | None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> OutT: ...
    @overload  # 1d ?, 1d ?  (fallback)
    def __call__(
        self,
        x1: Array1D[_to_number | np.object_] | Sequence[_NumberLike_co],
        x2: Array1D[_to_number | np.object_] | Sequence[_NumberLike_co],
        /,
        *,
        out: None = None,
        dtype: npt.DTypeLike | None = None,
        keepdims: Literal[False] = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> Any: ...
    @overload  # ?d ?, ?d ?
    def __call__(
        self,
        x1: _NativeArrayLikeNumberObj_co,
        x2: _NativeArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[Any]: ...
    @overload  # x1.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: _CanUfuncCall2L[OtherT, OutT],
        x2: OtherT,
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> OutT: ...
    @overload  # x2.__array_ufunc__(self, "__call__", x1, x2, ...)
    def __call__[OtherT, OutT](
        self,
        x1: OtherT,
        x2: _CanUfuncCall2R[OtherT, OutT],
        /,
        *,
        out: object | None = None,
        dtype: npt.DTypeLike | None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> OutT: ...
    @overload  # ?d ?, ?d ?  (fallback)
    def __call__(
        self,
        x1: _ArrayLikeNumberObj_co,
        x2: _ArrayLikeNumberObj_co,
        /,
        *,
        out: EllipsisType | None = None,
        dtype: npt.DTypeLike | None = None,
        keepdims: bool = False,
        axis: int = ...,
        **kwargs: Unpack[_Kwargs21G],
    ) -> npt.NDArray[Any]: ...

matvec: Final[_gufunc_21_matvec_vecmat] = ...
vecmat: Final[_gufunc_21_matvec_vecmat] = ...

matmul: Final[_gufunc_21_matmul_vecdot[_2D]] = ...
vecdot: Final[_gufunc_21_matmul_vecdot[_1D]] = ...

###
# re-exports from `_core._multiarray_umath` that are used by `_core._ufunc_config`

NAN: Final[float] = float("nan")
PINF: Final[float] = float("+inf")
NINF: Final[float] = float("-inf")
PZERO: Final[float] = +0.0
NZERO: Final[float] = -0.0
_UFUNC_API: Final[CapsuleType] = ...
_extobj_contextvar: Final[contextvars.ContextVar[CapsuleType]] = ...

def _get_extobj_dict() -> _ExtOjbDict: ...
def _make_extobj(*, all: _ErrKind = ..., **kwargs: Unpack[_ExtOjbDict]) -> CapsuleType: ...

# semi-public
_ones_like: Final[np.ufunc] = ...
