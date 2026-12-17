from collections.abc import Collection, Iterable
from typing import Final

import numpy as np
from numpy import _CastingKind
from numpy._typing import DTypeLike

###

type _InputDType = np.dtype | type[int | float | complex]
type _LoopDType = np.dtype | type[np.dtype] | None
type _ResolvedLoop = tuple[np.dtype, ...]
type _Cast = tuple[list[_NoLoopHintInput], np.dtype]

def _default_instance(dt: object) -> object: ...
def _call_signature(ufunc: np.ufunc) -> tuple[str | None, list[str]]: ...

class _NoLoopHintInput:
    name: str
    dtype: _InputDType
    is_array: bool
    kind: str
    def __init__(self, /, name: str, dtype: _InputDType) -> None: ...

def _names(inputs: Iterable[_NoLoopHintInput]) -> str: ...

class _NoLoopMessage:
    ufunc: np.ufunc
    has_other_args: bool
    call: str | None
    inputs: list[_NoLoopHintInput]
    arrays: list[_NoLoopHintInput]
    strings: list[_NoLoopHintInput]
    kwarg: dict[str, object]
    params: str
    def __init__(
        self,
        /,
        ufunc: np.ufunc,
        method: str,
        dtype: DTypeLike | None,
        signature: str | tuple[DTypeLike | None, ...] | None,
        out_dtype: np.dtype | tuple[np.dtype | None, ...] | None,
        has_other_args: bool,
        *input_dtypes: _InputDType | None,
    ) -> None: ...
    def message(self) -> str: ...
    def listing(self, header: str) -> str: ...
    def resolve_dtypes(self, dtypes: Iterable[_InputDType]) -> _ResolvedLoop | None: ...
    def resolve_if_converted(
        self, inputs: Collection[_NoLoopHintInput], target: _InputDType
    ) -> _ResolvedLoop | None: ...
    def is_safe_to_suggest(self, x: _NoLoopHintInput, target: np.dtype) -> bool: ...
    def hint(self) -> str | None: ...
    def format_casts(self, casts: list[_Cast]) -> str | None: ...
    def parse_strings_hint(self) -> str | None: ...

class UFuncTypeError(TypeError):
    ufunc: Final[np.ufunc]
    def __init__(self, /, ufunc: np.ufunc) -> None: ...

class _UFuncNoLoopError(UFuncTypeError):
    _call_args: tuple[object, ...] | None
    dtypes: tuple[_LoopDType, ...]
    def __init__(self, /, ufunc: np.ufunc, dtypes: Iterable[_LoopDType]) -> None: ...
    def _set_call_args(self, /, *args: object) -> None: ...

class _UFuncNoReductionLoopError(_UFuncNoLoopError):
    method: Final[str]
    def __init__(self, /, ufunc: np.ufunc, dtypes: Iterable[_LoopDType], method: str) -> None: ...

class _UFuncBinaryResolutionError(_UFuncNoLoopError):
    dtypes: tuple[np.dtype, np.dtype]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-mutable-override]
    def __init__(self, /, ufunc: np.ufunc, dtypes: Iterable[np.dtype]) -> None: ...

class _UFuncCastingError(UFuncTypeError):
    casting: Final[_CastingKind]
    from_: Final[np.dtype]
    to: Final[np.dtype]
    def __init__(self, /, ufunc: np.ufunc, casting: _CastingKind, from_: np.dtype, to: np.dtype) -> None: ...

class _UFuncInputCastingError(_UFuncCastingError):
    in_i: Final[int]
    def __init__(self, /, ufunc: np.ufunc, casting: _CastingKind, from_: np.dtype, to: np.dtype, i: int) -> None: ...

class _UFuncOutputCastingError(_UFuncCastingError):
    out_i: Final[int]
    def __init__(self, /, ufunc: np.ufunc, casting: _CastingKind, from_: np.dtype, to: np.dtype, i: int) -> None: ...

class _ArrayMemoryError(MemoryError):
    shape: tuple[int, ...]
    dtype: np.dtype
    def __init__(self, /, shape: tuple[int, ...], dtype: np.dtype) -> None: ...
    @property
    def _total_size(self) -> int: ...
    @staticmethod
    def _size_to_string(num_bytes: int) -> str: ...

def _display_as_base[ExceptionT: Exception](cls: type[ExceptionT]) -> type[ExceptionT]: ...
