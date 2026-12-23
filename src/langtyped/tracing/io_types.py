"""Type-name metadata for trace span inputs and outputs."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel

_MAX_TYPE_NAMES = 8
_GENERIC_SCALARS = {
    "str",
    "int",
    "float",
    "bool",
    "bytes",
    "bytearray",
    "dict",
    "list",
    "tuple",
    "set",
    "frozenset",
    "NoneType",
}


def runtime_type_names(value: Any, *, limit: int = _MAX_TYPE_NAMES) -> list[str]:
    """Return ordered type names for concrete models/enums nested in a value.

    Scalars and plain containers are ignored so trace chips stay meaningful:
    a Pydantic model returned by a node or tool becomes its class name, while a
    plain string tool result produces no chip. ``limit`` bounds payloads with
    deep or heterogeneous values.
    """
    found: list[str] = []

    def collect(item: Any, depth: int) -> None:
        if item is None or depth > 3 or len(found) >= limit:
            return
        if isinstance(item, BaseModel):
            name = type(item).__name__
            if name not in found:
                found.append(name)
            return
        if isinstance(item, Enum):
            name = type(item).__name__
            if name not in found:
                found.append(name)
            return
        if isinstance(item, dict):
            for nested in item.values():
                collect(nested, depth + 1)
                if len(found) >= limit:
                    return
            return
        if isinstance(item, (list, tuple, set, frozenset)):
            for nested in item:
                collect(nested, depth + 1)
                if len(found) >= limit:
                    return
            return
        name = type(item).__name__
        if name not in _GENERIC_SCALARS and name not in found:
            found.append(name)

    collect(value, 0)
    return found[:limit]


__all__ = ["runtime_type_names"]
