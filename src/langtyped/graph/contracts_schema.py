"""Build JSON-safe structural schemas for contracts types.

``TypedGraph.contracts()`` lists type names on state fields and node I/O. This
module resolves those types into a small registry with field summaries and
JSON Schema so the contracts UI can show nested structures without importing
user code in the browser.
"""

from __future__ import annotations

import dataclasses
import json
import types as py_types
from collections import deque
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import (
    Annotated,
    Any,
    Literal,
    NotRequired,
    Required,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from pydantic import BaseModel, TypeAdapter
from pydantic_core import PydanticUndefined

from ..state.channels import is_typeddict_type, type_label

_PRIMITIVES = {str, int, float, bool, bytes, complex, type(None), Any}
_UNION_ORIGINS = {Union, py_types.UnionType}
_LIST_ORIGINS = {list, set, frozenset, tuple}
_MAP_ORIGINS = {dict}


def _json_safe(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return str(value)


def _unwrap_annotation(annotation: Any) -> Any:
    current = annotation
    while True:
        origin = get_origin(current)
        args = get_args(current)
        if origin is Annotated and args:
            current = args[0]
            continue
        if origin in (Required, NotRequired) and args:
            current = args[0]
            continue
        if origin in _UNION_ORIGINS and type(None) in args:
            remaining = [arg for arg in args if arg is not type(None)]
            if len(remaining) == 1:
                current = remaining[0]
                continue
        return current


def annotation_label(annotation: Any) -> str:
    """Human-readable label preserving containers/unions/Literals."""
    if annotation is None:
        return "None"
    if annotation is type(None):
        return "None"
    if annotation is Any:
        return "Any"
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated and args:
        return annotation_label(args[0])
    if origin in (Required, NotRequired) and args:
        return annotation_label(args[0])
    if origin is Literal:
        rendered = ", ".join(repr(value) for value in args)
        return f"Literal[{rendered}]"
    if origin in _UNION_ORIGINS:
        return " | ".join(annotation_label(arg) for arg in args)
    if origin in _LIST_ORIGINS:
        if origin is tuple and len(args) != 2:
            return "tuple[" + ", ".join(annotation_label(arg) for arg in args) + "]"
        if args:
            return f"list[{annotation_label(args[0])}]"
        return "list"
    if origin in _MAP_ORIGINS:
        if len(args) == 2:
            return f"dict[{annotation_label(args[0])}, {annotation_label(args[1])}]"
        return "dict"
    if isinstance(annotation, type):
        return annotation.__name__
    return type_label(annotation)


def _primary_type(annotation: Any) -> Any | None:
    current = _unwrap_annotation(annotation)
    origin = get_origin(current)
    args = get_args(current)
    if origin in _LIST_ORIGINS and args:
        return _primary_type(args[0])
    if origin in _MAP_ORIGINS and len(args) == 2:
        return _primary_type(args[1])
    if origin in _UNION_ORIGINS:
        for arg in args:
            found = _primary_type(arg)
            if found is not None:
                return found
        return None
    if isinstance(current, type):
        return current
    return None


def _iter_nested_types(annotation: Any) -> Iterable[Any]:
    current = _unwrap_annotation(annotation)
    origin = get_origin(current)
    args = get_args(current)
    if origin is Annotated and args:
        yield from _iter_nested_types(args[0])
        return
    if origin in (Required, NotRequired) and args:
        yield from _iter_nested_types(args[0])
        return
    if origin in _UNION_ORIGINS:
        for arg in args:
            yield from _iter_nested_types(arg)
        return
    if origin in _LIST_ORIGINS or origin in _MAP_ORIGINS:
        for arg in args:
            yield from _iter_nested_types(arg)
        return
    if origin is Literal:
        return
    if isinstance(current, type):
        yield current


def _kind(tp: Any) -> str:
    if isinstance(tp, type):
        try:
            if issubclass(tp, BaseModel):
                return "pydantic"
        except TypeError:
            pass
        if is_typeddict_type(tp):
            return "typeddict"
        if dataclasses.is_dataclass(tp):
            return "dataclass"
        try:
            if issubclass(tp, Enum):
                return "enum"
        except TypeError:
            pass
        if tp in _PRIMITIVES:
            return "primitive"
        if getattr(tp, "__module__", "").startswith("typing"):
            return "type"
        if getattr(tp, "__module__", "") in {"builtins", "collections.abc"}:
            return "type"
        # Resource/service classes are still useful to inspect in the UI.
        if tp.__module__ not in {"builtins"} and not issubclass(tp, BaseException):
            return "class"
    return "type"


def _json_type_for_label(label: str) -> str:
    if (
        label.startswith("list[")
        or label.startswith("tuple[")
        or label.startswith("set[")
    ):
        return "array"
    if label in {"int", "float"}:
        return "number"
    if label == "bool":
        return "boolean"
    if label.startswith("dict[") or label == "dict":
        return "object"
    return "string"


def _typeddict_schema(tp: Any) -> dict[str, Any]:
    fields = _typeddict_fields(tp)
    props: dict[str, Any] = {}
    required: list[str] = []
    for field in fields:
        name = str(field["name"])
        schema: dict[str, Any] = {
            "title": name.replace("_", " ").title(),
            "type": _json_type_for_label(str(field.get("type") or "str")),
        }
        if field.get("description"):
            schema["description"] = field["description"]
        if "enum" in field:
            schema["enum"] = field["enum"]
        props[name] = schema
        if field.get("required"):
            required.append(name)
    schema_out: dict[str, Any] = {
        "title": getattr(tp, "__name__", "TypedDict"),
        "type": "object",
        "properties": props,
    }
    if required:
        schema_out["required"] = required
    return schema_out


def _schema_for(tp: Any) -> tuple[dict[str, Any], str | None]:
    try:
        raw = TypeAdapter(tp).json_schema()
    except Exception as exc:  # noqa: BLE001 - exotic classes degrade gracefully
        if is_typeddict_type(tp):
            return _typeddict_schema(tp), None
        message = str(exc).strip()
        first_line = message.splitlines()[0] if message else type(exc).__name__
        return {}, first_line[:240]
    if not isinstance(raw, Mapping):
        return {}, None
    safe = _json_safe(dict(raw))
    if not isinstance(safe, dict):
        return {}, None
    return safe, None


def _default_value(value: Any) -> Any:
    if value is PydanticUndefined:
        return None
    return _json_safe(value)


def _field_row(
    name: str,
    annotation: Any,
    *,
    required: bool,
    default: Any = PydanticUndefined,
    has_default: bool = False,
    description: str = "",
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name,
        "type": annotation_label(annotation),
        "required": required,
    }
    primary = _primary_type(annotation)
    if primary is not None and _kind(primary) not in {"primitive"}:
        row["type_ref"] = primary.__name__
    if has_default:
        row["default"] = _default_value(default)
    if description:
        row["description"] = description
    origin = get_origin(_unwrap_annotation(annotation))
    if origin is Literal:
        row["enum"] = list(get_args(annotation))
    primary = _primary_type(annotation)
    if isinstance(primary, type):
        try:
            if issubclass(primary, Enum):
                row["enum"] = [member.value for member in primary]
        except TypeError:
            pass
    return row


def _pydantic_fields(tp: type[BaseModel]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, info in tp.model_fields.items():
        if name.startswith("__langtyped"):
            continue
        annotation = info.annotation if info.annotation is not None else Any
        required = info.is_required()
        has_default = not required and info.default is not PydanticUndefined
        default: Any = info.default if has_default else PydanticUndefined
        if (
            not required
            and not has_default
            and getattr(info, "default_factory", None) is not None
        ):
            has_default = True
            default = "<factory>"
        rows.append(
            _field_row(
                name,
                annotation,
                required=required,
                default=default,
                has_default=has_default,
                description=str(info.description or ""),
            )
        )
    return rows


def _typeddict_fields(tp: Any) -> list[dict[str, Any]]:
    try:
        hints = get_type_hints(tp, include_extras=True)
    except Exception:  # noqa: BLE001 - unresolved forward refs
        hints = dict(getattr(tp, "__annotations__", {}) or {})
    required_keys = set(getattr(tp, "__required_keys__", set()) or set())
    rows: list[dict[str, Any]] = []
    for name, annotation in hints.items():
        unwrapped = _unwrap_annotation(annotation)
        rows.append(
            _field_row(
                name,
                unwrapped,
                required=name in required_keys,
            )
        )
    return rows


def _dataclass_fields(tp: Any) -> list[dict[str, Any]]:
    try:
        hints = get_type_hints(tp, include_extras=True)
    except Exception:  # noqa: BLE001 - unresolved forward refs
        hints = dict(getattr(tp, "__annotations__", {}) or {})
    rows: list[dict[str, Any]] = []
    for field in dataclasses.fields(tp):
        annotation = hints.get(field.name, field.type)
        has_default = field.default is not dataclasses.MISSING
        default: Any = field.default if has_default else PydanticUndefined
        if not has_default and field.default_factory is not dataclasses.MISSING:
            has_default = True
            default = "<factory>"
        description = ""
        metadata = getattr(field, "metadata", None)
        if isinstance(metadata, Mapping):
            description = str(metadata.get("description", "") or "")
        rows.append(
            _field_row(
                field.name,
                _unwrap_annotation(annotation),
                required=not has_default,
                default=default,
                has_default=has_default,
                description=description,
            )
        )
    return rows


def _fields_for(tp: Any) -> list[dict[str, Any]]:
    kind = _kind(tp)
    if kind == "pydantic" and isinstance(tp, type) and issubclass(tp, BaseModel):
        return _pydantic_fields(tp)
    if kind == "typeddict":
        return _typeddict_fields(tp)
    if kind == "dataclass":
        return _dataclass_fields(tp)
    return []


def _entry_for(tp: Any) -> tuple[dict[str, Any], list[Any]]:
    kind = _kind(tp)
    schema, schema_error = _schema_for(tp)
    fields = _fields_for(tp)
    names: list[str] = [field["name"] for field in fields]
    if not fields:
        # Some Pydantic/TypedDict schemas produce properties even if direct
        # field inspection was unavailable; keep a compact summary fallback.
        props = schema.get("properties")
        if isinstance(props, dict):
            required = set(schema.get("required", []) or [])
            for prop_name, prop_schema in props.items():
                if prop_name.startswith("__langtyped"):
                    continue
                prop = prop_schema if isinstance(prop_schema, Mapping) else {}
                fields.append(
                    {
                        "name": str(prop_name),
                        "type": str(prop.get("type") or prop.get("$ref") or "any"),
                        "required": prop_name in required,
                        **(
                            {"description": str(prop["description"])}
                            if prop.get("description")
                            else {}
                        ),
                    }
                )
                names.append(str(prop_name))
    entry: dict[str, Any] = {
        "name": getattr(tp, "__name__", annotation_label(tp)),
        "ref": getattr(tp, "__name__", annotation_label(tp)),
        "kind": kind,
        "module": getattr(tp, "__module__", ""),
        "schema": schema,
        "fields": fields,
    }
    if isinstance(tp, type):
        try:
            if issubclass(tp, Enum):
                entry["values"] = [
                    {"name": member.name, "value": _json_safe(member.value)}
                    for member in tp
                ]
        except TypeError:
            pass
    if schema_error and not schema:
        entry["error"] = schema_error
    nested: list[Any] = []
    for annotation in _field_annotations(tp):
        nested.extend(_iter_nested_types(annotation))
    return entry, nested


def _field_annotations(tp: Any) -> list[Any]:
    kind = _kind(tp)
    if kind == "pydantic" and isinstance(tp, type) and issubclass(tp, BaseModel):
        return [
            info.annotation if info.annotation is not None else Any
            for name, info in tp.model_fields.items()
            if not name.startswith("__langtyped")
        ]
    if kind == "typeddict":
        try:
            return list(get_type_hints(tp, include_extras=True).values())
        except Exception:  # noqa: BLE001
            return list((getattr(tp, "__annotations__", {}) or {}).values())
    if kind == "dataclass":
        try:
            hints = get_type_hints(tp, include_extras=True)
        except Exception:  # noqa: BLE001
            hints = dict(getattr(tp, "__annotations__", {}) or {})
        return [
            _unwrap_annotation(hints.get(field.name, field.type))
            for field in dataclasses.fields(tp)
        ]
    return []


def build_type_registry(
    roots: Iterable[Any], *, max_types: int = 250
) -> dict[str, Any]:
    """Resolve ``roots`` and nested model types into a JSON-safe registry.

    The returned mapping is keyed by type name (matching contracts type chips).
    Each entry contains ``kind``, ``module``, ``fields`` and a JSON ``schema``;
    unsupported service/resource classes are included with an ``error`` instead
    of raising, so the contracts page keeps working for arbitrary graphs.
    """
    registry: dict[str, dict[str, Any]] = {}
    queue: deque[Any] = deque()
    seen: set[Any] = set()

    def enqueue(value: Any) -> None:
        for candidate in _iter_nested_types(value):
            try:
                if candidate in seen:
                    continue
            except TypeError:
                continue
            seen.add(candidate)
            queue.append(candidate)

    for root in roots:
        enqueue(root)

    while queue and len(registry) < max_types:
        tp = queue.popleft()
        if tp in _PRIMITIVES:
            continue
        if not isinstance(tp, type) or getattr(tp, "__module__", "") == "builtins":
            continue
        name = getattr(tp, "__name__", None)
        if not isinstance(name, str) or not name:
            continue
        kind = _kind(tp)
        if kind == "primitive":
            continue
        if name in registry:
            continue
        entry, nested = _entry_for(tp)
        registry[name] = entry
        for child in nested:
            enqueue(child)
    return registry


__all__ = ["annotation_label", "build_type_registry"]
