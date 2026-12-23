"""State schema inspection and parameter/output field binding."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NotRequired, Required, get_args, get_origin, get_type_hints

from ..annotations import Channel
from ..errors import ContractError
from ..state.channels import is_list_annotation, type_label
from .signature import OutputSpec, ParamSpec, parse_annotation

MISSING = object()


@dataclass(frozen=True)
class StateField:
    name: str
    element_type: Any
    collection: bool
    annotation: Any
    metadata: tuple[Any, ...] = ()


@dataclass(frozen=True)
class OutputBinding:
    output: OutputSpec
    field: StateField
    coercer: Callable[[Any], Any]


def schema_fields(state_schema: Any) -> dict[str, StateField]:
    if not isinstance(state_schema, type):
        raise ContractError(
            "typed_node() requires state_schema to be the LangGraph state schema "
            "(TypedDict, dataclass or Pydantic model)"
        )
    try:
        hints = get_type_hints(state_schema, include_extras=True)
    except Exception as exc:  # noqa: BLE001
        raise ContractError(
            f"typed_node(): cannot resolve state_schema {state_schema!r}: {exc}"
        ) from exc
    fields: dict[str, StateField] = {}
    for name, annotation in hints.items():
        if name == "__slots__":
            continue
        while get_origin(annotation) in (Required, NotRequired):
            args = get_args(annotation)
            if not args:
                break
            annotation = args[0]
        base, metadata, _optional = parse_annotation(annotation)
        collection = False
        if is_list_annotation(base):
            args = get_args(base)
            if len(args) != 1:
                raise ContractError(
                    f"typed_node(): unsupported state field {name!r} annotation "
                    f"{annotation!r}"
                )
            element, _inner_meta, _inner_optional = parse_annotation(args[0])
            if is_list_annotation(element):
                raise ContractError(
                    f"typed_node(): nested list state field {name!r} is unsupported"
                )
            collection = True
        else:
            element = base
        fields[name] = StateField(
            name=name,
            element_type=element,
            collection=collection,
            annotation=annotation,
            metadata=tuple(metadata),
        )
    return fields


def channel_marker(annotation: Any) -> Channel | None:
    base, metadata, _ = parse_annotation(annotation)
    for item in metadata:
        if isinstance(item, Channel):
            return item
    if is_list_annotation(base):
        args = get_args(base)
        if len(args) == 1:
            _inner, inner_meta, _ = parse_annotation(args[0])
            for item in inner_meta:
                if isinstance(item, Channel):
                    return item
    return None


def types_match(left: Any, right: Any) -> bool:
    if left == right:
        return True
    try:
        if isinstance(left, type) and isinstance(right, type):
            return issubclass(left, right) or issubclass(right, left)
    except TypeError:
        return False
    return False


def field_names(fields: Mapping[str, StateField]) -> str:
    names = ", ".join(sorted(fields))
    return names or "(none)"


def bind_param(
    param: ParamSpec, fields: Mapping[str, StateField], node_name: str
) -> StateField:
    context = f"typed_node {node_name!r} parameter {param.name!r}"
    marker = channel_marker(param.annotation)
    if marker is not None:
        field = fields.get(marker.name)
        if field is None:
            raise ContractError(
                f"{context}: state schema has no field {marker.name!r}; "
                f"available fields: {field_names(fields)}"
            )
    else:
        field = fields.get(param.name)
        if field is not None and not types_match(
            param.element_type, field.element_type
        ):
            field = None
        if field is not None and param.collection and not field.collection:
            raise ContractError(
                f"{context}: expects list[{type_label(param.element_type)}] but "
                f"state field {field.name!r} is a single value"
            )
        if field is None:
            matches = [
                candidate
                for candidate in fields.values()
                if types_match(param.element_type, candidate.element_type)
                and (not param.collection or candidate.collection)
            ]
            if len(matches) == 1:
                field = matches[0]
            elif not matches:
                raise ContractError(
                    f"{context}: no state field carries "
                    f"{type_label(param.element_type)}; available fields: "
                    f"{field_names(fields)}"
                )
            else:
                names = ", ".join(sorted(item.name for item in matches))
                raise ContractError(
                    f"{context}: several state fields carry "
                    f"{type_label(param.element_type)} ({names}); annotate the "
                    "parameter with Annotated[..., Channel('field_name')]"
                )
    if not types_match(param.element_type, field.element_type):
        raise ContractError(
            f"{context}: state field {field.name!r} has type "
            f"{type_label(field.element_type)}, expected "
            f"{type_label(param.element_type)}"
        )
    if param.collection and not field.collection:
        raise ContractError(
            f"{context}: expects a list but state field {field.name!r} is single"
        )
    return field


def bind_output(
    output: OutputSpec,
    return_annotation: Any,
    fields: Mapping[str, StateField],
    node_name: str,
) -> StateField:
    context = f"typed_node {node_name!r} output {type_label(output.element_type)}"
    marker = channel_marker(return_annotation)
    if marker is not None:
        field = fields.get(marker.name)
        if field is None:
            raise ContractError(
                f"{context}: state schema has no field {marker.name!r}; "
                f"available fields: {field_names(fields)}"
            )
    else:
        field = fields.get(output.channel)
        if field is not None and not types_match(
            output.element_type, field.element_type
        ):
            field = None
        if field is None:
            matches = [
                candidate
                for candidate in fields.values()
                if types_match(output.element_type, candidate.element_type)
            ]
            if len(matches) == 1:
                field = matches[0]
            elif not matches:
                raise ContractError(
                    f"{context}: state schema has no field of this type; "
                    f"available fields: {field_names(fields)}"
                )
            else:
                names = ", ".join(sorted(item.name for item in matches))
                raise ContractError(
                    f"{context}: several state fields match type "
                    f"({names}); annotate the return with "
                    "Annotated[..., Channel('field_name')]"
                )
    if output.collection and not field.collection:
        raise ContractError(
            f"{context}: node returns a list but state field {field.name!r} is a "
            f"single value; return -> {type_label(output.element_type)} instead"
        )
    return field


def state_get(state: Any, field_name: str) -> Any:
    if isinstance(state, Mapping):
        return state.get(field_name, MISSING)
    if hasattr(state, field_name):
        return getattr(state, field_name)
    return MISSING


__all__ = [
    "MISSING",
    "OutputBinding",
    "StateField",
    "bind_output",
    "bind_param",
    "channel_marker",
    "field_names",
    "schema_fields",
    "state_get",
    "types_match",
]
