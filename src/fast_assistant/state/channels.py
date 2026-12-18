"""Typed channel registry, state reducers and value helpers."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar, get_origin

from pydantic import TypeAdapter

from ..errors import ContractError

T = TypeVar("T")

#: Hidden state channel holding the provenance log.
PROVENANCE_CHANNEL = "__fast_assistant_provenance__"
DEFAULT_RELATION = "derived_from"

_LIST_ORIGINS = {list, Sequence}


def type_label(element_type: Any) -> str:
    name = getattr(element_type, "__name__", None)
    if isinstance(name, str) and name:
        return name
    return str(element_type)


def snake_case(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def as_items(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def append_reducer(left: Any, right: Any) -> list[Any]:
    """Append-only channel reducer; accepts a single value or a list of values."""
    return [*as_items(left), *as_items(right)]


def provenance_reducer(left: Any, right: Any) -> list[dict[str, Any]]:
    """Set-like reducer for provenance records, keyed by record id."""
    merged: dict[str, dict[str, Any]] = {}
    for record in [*as_items(left), *as_items(right)]:
        if isinstance(record, dict) and "id" in record:
            merged[str(record["id"])] = record
        elif isinstance(record, dict):
            merged[f"_anon_{len(merged)}"] = record
    return list(merged.values())


def bounded_provenance_reducer(
    limit: int,
) -> Callable[[Any, Any], list[dict[str, Any]]]:
    """Deduplicating provenance reducer keeping only the latest ``limit`` records."""
    if limit < 1:
        raise ValueError("provenance limit must be >= 1")

    def provenance_bounded(left: Any, right: Any) -> list[dict[str, Any]]:
        return provenance_reducer(left, right)[-limit:]

    provenance_bounded.__name__ = "provenance_reducer"
    return provenance_bounded


def is_list_annotation(annotation: Any) -> bool:
    origin = get_origin(annotation)
    return origin in _LIST_ORIGINS


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    element_type: Any

    @property
    def type_label(self) -> str:
        return type_label(self.element_type)


class ChannelRegistry:
    """Channels are append-only typed streams, one per name and element type."""

    RESERVED = {PROVENANCE_CHANNEL}

    def __init__(self) -> None:
        self._by_name: dict[str, ChannelSpec] = {}
        self._by_type: dict[Any, list[str]] = {}

    @property
    def channels(self) -> dict[str, ChannelSpec]:
        return dict(self._by_name)

    def channels_for_type(self, element_type: Any) -> list[str]:
        try:
            return list(self._by_type.get(element_type, ()))
        except TypeError:
            return []

    def get(self, name: str) -> ChannelSpec | None:
        return self._by_name.get(name)

    def ensure(self, name: str, element_type: Any, *, context: str) -> ChannelSpec:
        if name in self.RESERVED:
            raise ChannelError(
                f"{context}: channel name {name!r} is reserved by fast_assistant"
            )
        existing = self._by_name.get(name)
        if existing is not None:
            if existing.element_type != element_type:
                raise ChannelError(
                    f"{context}: channel {name!r} is already typed as "
                    f"{type_label(existing.element_type)}, cannot use "
                    f"{type_label(element_type)}"
                )
            return existing
        # The same auto-derived name cannot silently alias two different types.
        spec = ChannelSpec(name=name, element_type=element_type)
        self._by_name[name] = spec
        with contextlib.suppress(TypeError):
            self._by_type.setdefault(element_type, []).append(name)
        return spec

    def resolve_by_type(
        self,
        element_type: Any,
        *,
        context: str,
        auto_name: str | None = None,
    ) -> str:
        names = self.channels_for_type(element_type)
        if len(names) == 1:
            return names[0]
        if len(names) > 1:
            raise ChannelError(
                f"{context}: type {type_label(element_type)} belongs to several "
                f"channels ({', '.join(sorted(names))}); annotate with "
                f"Annotated[{type_label(element_type)}, Channel('name')]"
            )
        name = auto_name or snake_case(type_label(element_type))
        self.ensure(name, element_type, context=context)
        return name


class ChannelError(ContractError):
    """Typed channel declaration or resolution error."""


def make_coercer(expected_type: Any) -> Callable[[Any], Any]:
    """Validate/coerce a state value to the declared type (fast path if already right)."""
    if expected_type is None or expected_type is Any or expected_type is object:
        return lambda value: value
    if isinstance(expected_type, type):
        adapter = TypeAdapter(expected_type)

        def coerce(value: Any) -> Any:
            if isinstance(value, expected_type):
                return value
            return adapter.validate_python(value)

        return coerce
    adapter = TypeAdapter(expected_type)

    def coerce_generic(value: Any) -> Any:
        return adapter.validate_python(value)

    return coerce_generic


__all__ = [
    "ChannelError",
    "ChannelRegistry",
    "ChannelSpec",
    "DEFAULT_RELATION",
    "PROVENANCE_CHANNEL",
    "append_reducer",
    "bounded_provenance_reducer",
    "as_items",
    "is_list_annotation",
    "make_coercer",
    "provenance_reducer",
    "snake_case",
    "type_label",
]
