"""Typed channel registry, state reducers and value helpers."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
    NotRequired,
    Required,
    TypeVar,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from pydantic import TypeAdapter

from ..errors import ContractError

_te_is_typeddict: Callable[[Any], bool] | None
try:
    from typing_extensions import is_typeddict as _te_is_typeddict_impl
except ImportError:  # pragma: no cover - typing_extensions ships with pydantic
    _te_is_typeddict = None
else:
    _te_is_typeddict = _te_is_typeddict_impl

T = TypeVar("T")

#: Hidden state channel holding the provenance log.
PROVENANCE_CHANNEL = "__langtyped_provenance__"
DEFAULT_RELATION = "derived_from"
SIDECAR_PROVENANCE_SCHEMA = 1
SIDECAR_PROVENANCE_MODE = "sidecar"

_LIST_ORIGINS = {list, Sequence}


def type_label(element_type: Any) -> str:
    name = getattr(element_type, "__name__", None)
    if isinstance(name, str) and name:
        return name
    return str(element_type)


def is_typeddict_type(value: Any) -> bool:
    """Recognize both ``typing.TypedDict`` and ``typing_extensions.TypedDict``."""
    if is_typeddict(value):
        return True
    return bool(_te_is_typeddict is not None and _te_is_typeddict(value))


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


def sidecar_ledger(record_id: str, parents: Sequence[str]) -> dict[str, Any]:
    """Compact sidecar channel update referencing one committed record."""
    return {
        "schema": SIDECAR_PROVENANCE_SCHEMA,
        "mode": SIDECAR_PROVENANCE_MODE,
        "record_id": str(record_id),
        "parents": [str(parent) for parent in parents],
    }


def sidecar_heads(value: Any) -> list[str]:
    """Committed record heads from a sidecar ledger channel value."""
    if not isinstance(value, Mapping) or value.get("mode") != SIDECAR_PROVENANCE_MODE:
        return []
    raw = value.get("heads")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return []
    return [str(item) for item in raw if str(item)]


def sidecar_provenance_reducer(left: Any, right: Any) -> dict[str, Any]:
    """Merge sidecar updates into a frontier of committed record heads.

    Each node update names the head(s) it consumed as ``parents`` and its new
    ``record_id``. Applying an update replaces its parents in the frontier, so
    sequential updates leave one head, parallel siblings keep both heads, and a
    join node collapses them. Re-applying the same update is idempotent.
    """
    heads = sidecar_heads(left)

    def apply(update: Any) -> None:
        nonlocal heads
        if not isinstance(update, Mapping):
            return
        if update.get("mode") == SIDECAR_PROVENANCE_MODE and "heads" in update:
            for raw in update.get("heads") or ():
                head = str(raw)
                if head and head not in heads:
                    heads.append(head)
            return
        record_id = update.get("record_id")
        if not isinstance(record_id, str) or not record_id:
            return
        parents = [str(parent) for parent in (update.get("parents") or ())]
        updated = [head for head in heads if head not in parents and head != record_id]
        updated.append(record_id)
        heads = sorted(set(updated))

    if isinstance(right, (list, tuple)):
        for item in right:
            apply(item)
    else:
        apply(right)
    return {
        "schema": SIDECAR_PROVENANCE_SCHEMA,
        "mode": SIDECAR_PROVENANCE_MODE,
        "heads": sorted(set(heads)),
    }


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
                f"{context}: channel name {name!r} is reserved by langtyped"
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


def _typeddict_coercer(td_type: Any) -> Callable[[Any], Any]:
    """Fallback validator for TypedDicts that Pydantic cannot adapt (<3.12).

    Pydantic 2.14 rejects ``typing.TypedDict`` on Python < 3.12; langtyped still
    supports those state schemas by coercing known fields recursively.
    """
    try:
        hints = get_type_hints(td_type, include_extras=True)
    except Exception:  # noqa: BLE001 - unresolved forward refs: leave as mapping
        return lambda value: value
    required = {str(key) for key in getattr(td_type, "__required_keys__", ()) or ()}
    coercers: dict[str, Callable[[Any], Any]] = {}
    for name, annotation in hints.items():
        raw = annotation
        while get_origin(raw) in (Required, NotRequired):
            args = get_args(raw)
            if not args:
                break
            raw = args[0]
        while get_origin(raw) is Annotated:
            args = get_args(raw)
            if not args:
                break
            raw = args[0]
        try:
            coercers[str(name)] = make_coercer(raw)
        except Exception:  # noqa: BLE001 - best-effort field coercion
            coercers[str(name)] = lambda value: value

    def coerce(value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise TypeError(
                f"expected mapping for {type_label(td_type)}, got {type(value).__name__}"
            )
        result: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            key = str(raw_key)
            coercer = coercers.get(key)
            result[key] = coercer(raw_value) if coercer is not None else raw_value
        missing = required - set(result)
        if missing:
            raise ValueError(
                f"missing required field(s) for {type_label(td_type)}: "
                f"{', '.join(sorted(missing))}"
            )
        return result

    return coerce


def make_coercer(expected_type: Any) -> Callable[[Any], Any]:
    """Validate/coerce a state value to the declared type (fast path if already right)."""
    if expected_type is None or expected_type is Any or expected_type is object:
        return lambda value: value
    if is_typeddict_type(expected_type):
        return _typeddict_coercer(expected_type)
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
    "SIDECAR_PROVENANCE_MODE",
    "SIDECAR_PROVENANCE_SCHEMA",
    "append_reducer",
    "bounded_provenance_reducer",
    "as_items",
    "is_list_annotation",
    "is_typeddict_type",
    "make_coercer",
    "provenance_reducer",
    "sidecar_heads",
    "sidecar_ledger",
    "sidecar_provenance_reducer",
    "snake_case",
    "type_label",
]
