from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "c_init",
    "c_types",
    "describe_module",
    "fortran_accessors",
    "has_derived_dummies",
    "isderivedhandle",
    "prepare_routine",
    "shared_c",
    "types_for",
    "wrapper_prolog",
]

def isderivedhandle(var: Mapping[str, Any]) -> bool: ...
def describe_module(
    module: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], bool]: ...
def types_for(
    rout: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, dict[str, Any]]],
    defined: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, Any]]: ...
def has_derived_dummies(rout: Mapping[str, Any]) -> bool: ...
def prepare_routine(
    rout: dict[str, Any], types: Mapping[str, dict[str, Any]]
) -> str | None: ...
def wrapper_prolog(
    rout: Mapping[str, Any], args: Sequence[str]
) -> tuple[list[str], list[str], list[str], dict[str, str]]: ...
def fortran_accessors(
    module_name: str, types: Mapping[str, dict[str, Any]]
) -> str: ...
def c_types(types: Mapping[str, dict[str, Any]]) -> str: ...
def shared_c() -> str: ...
def c_init(module_name: str, types: Mapping[str, dict[str, Any]]) -> str: ...
