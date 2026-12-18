"""Resolving injected resources from LangGraph ``Runtime.context``."""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Mapping
from dataclasses import is_dataclass
from typing import Annotated, Any, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel

from ..annotations import ResourceKey
from ..errors import MissingResourceError


def _lookup_context(context: Any, key: Any) -> tuple[bool, Any]:
    if context is None:
        return False, None
    if isinstance(key, ResourceKey):
        if isinstance(context, Mapping) and key.name in context:
            return True, context[key.name]
        if hasattr(context, key.name):
            return True, getattr(context, key.name)
        return False, None
    if isinstance(key, type):
        if isinstance(context, key):
            return True, context
        matches = [
            value for value in _context_values(context) if isinstance(value, key)
        ]
        if len(matches) == 1:
            return True, matches[0]
        if len(matches) > 1:
            raise MissingResourceError(
                f"Context provides several values matching resource type "
                f"{key!r}; inject by ResourceKey or register the value explicitly"
            )
    return False, None


def _context_values(context: Any) -> list[Any]:
    if isinstance(context, Mapping):
        return list(context.values())
    if isinstance(context, BaseModel):
        return [getattr(context, name) for name in type(context).model_fields]
    if is_dataclass(context) and not isinstance(context, type):
        return [getattr(context, field.name) for field in dataclasses.fields(context)]
    if hasattr(context, "__dict__"):
        return list(vars(context).values())
    return []


def context_supports_key(context_schema: Any, key: Any) -> bool:
    """Whether ``context_schema`` can provide ``key`` at run time."""
    if context_schema is None:
        return False
    if isinstance(key, ResourceKey):
        return key.name in _schema_field_names(context_schema)
    if not isinstance(key, type):
        return False
    if isinstance(context_schema, type) and _safe_issubclass(context_schema, key):
        return True
    for field_type in _schema_field_types(context_schema):
        if field_type is key or _safe_issubclass(field_type, key):
            return True
    return False


def _schema_field_names(schema: Any) -> set[str]:
    if not isinstance(schema, type):
        return set()
    try:
        return set(get_type_hints(schema, include_extras=True))
    except Exception:  # noqa: BLE001
        return set()


def _schema_field_types(schema: Any) -> list[Any]:
    if not isinstance(schema, type):
        return []
    try:
        hints = get_type_hints(schema, include_extras=True)
    except Exception:  # noqa: BLE001
        return []
    field_types: list[Any] = []
    for annotation in hints.values():
        for option in _unwrap_union(annotation):
            field_types.append(_unwrap_annotated(option))
    return field_types


def _unwrap_annotated(annotation: Any) -> Any:
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    return annotation


def _unwrap_union(annotation: Any) -> list[Any]:
    annotation = _unwrap_annotated(annotation)
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return [arg for arg in get_args(annotation) if arg is not type(None)]
    return [annotation]


def _safe_issubclass(candidate: Any, key: Any) -> bool:
    if candidate is key:
        return True
    if not (isinstance(candidate, type) and isinstance(key, type)):
        return False
    try:
        return issubclass(candidate, key)
    except TypeError:
        return False


__all__ = ["_lookup_context", "context_supports_key"]
