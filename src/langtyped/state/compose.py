"""Composable native TypedDict state schemas and state extensions."""

from __future__ import annotations

import re
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
    NotRequired,
    Required,
    TypedDict,
    TypeVar,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from ..errors import ContractError
from .channels import is_typeddict_type

try:
    from typing_extensions import TypedDict as _TypedDictExt
except ImportError:  # pragma: no cover - typing_extensions ships with pydantic
    _TypedDictExt = TypedDict

# Pydantic 2.14 requires typing_extensions.TypedDict on Python < 3.12.
_TypedDictFactory: Any = _TypedDictExt if sys.version_info < (3, 12) else TypedDict

T = TypeVar("T")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class StateFieldSpec:
    """One field contributed by a :class:`StateExtension`.

    ``annotation`` is the LangGraph field type; put reducers and Pydantic
    metadata either directly in ``Annotated[...]`` or in ``metadata``.
    ``required`` defaults to ``False`` (optional extension fields); pass
    ``required=True`` for a required plugin channel or ``None`` to follow the
    base TypedDict's ``total=`` setting.
    """

    annotation: Any
    required: bool | None = False
    metadata: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if self.required not in (None, True, False):
            raise TypeError("StateFieldSpec.required must be bool or None")
        if not isinstance(self.metadata, tuple):
            object.__setattr__(self, "metadata", tuple(self.metadata))

    def resolved_annotation(self) -> Any:
        """Return the field type with ``metadata`` merged into ``Annotated``."""
        annotation = self.annotation
        metadata = self.metadata
        if not metadata:
            return annotation
        if get_origin(annotation) is Annotated:
            args = get_args(annotation)
            annotation = args[0]
            metadata = (*args[1:], *metadata)
        return Annotated[annotation, *metadata]


class StateExtension:
    """Base class for composable state-schema extensions.

    Subclasses implement :meth:`fields` and may set :attr:`namespace` to prefix
    every contributed field as ``"{namespace}__{field}"``. Any object with a
    callable ``fields()`` method is accepted by :func:`compose_state`.
    """

    name: str | None = None
    namespace: str | None = None

    def fields(self) -> Mapping[str, StateFieldSpec]:
        """Return state fields contributed by this extension."""
        raise NotImplementedError


class TypedDictExtension(StateExtension):
    """Adapt an existing ``TypedDict`` schema (e.g. a plugin state) as an extension.

    Required/optional metadata and reducers are preserved. Pass ``namespace`` to
    prefix fields as ``"{namespace}__{field}"`` and avoid collisions.
    """

    def __init__(
        self,
        schema: type[Any],
        *,
        namespace: str | None = None,
    ) -> None:
        if not isinstance(schema, type) or not is_typeddict_type(schema):
            raise TypeError("TypedDictExtension requires a TypedDict schema")
        self.schema = schema
        self.name = str(getattr(schema, "__name__", "TypedDict"))
        self.namespace = namespace

    def fields(self) -> Mapping[str, StateFieldSpec]:
        hints = get_type_hints(self.schema, include_extras=True)
        required_keys = set(getattr(self.schema, "__required_keys__", ()))
        result: dict[str, StateFieldSpec] = {}
        for name, annotation in hints.items():
            if name == "__slots__":
                continue
            origin = get_origin(annotation)
            if origin is NotRequired:
                required = False
            elif origin is Required:
                required = True
            else:
                required = name in required_keys
            result[name] = StateFieldSpec(
                annotation=_strip_required(annotation),
                required=required,
            )
        return result


def _strip_required(annotation: Any) -> Any:
    while get_origin(annotation) in (Required, NotRequired):
        args = get_args(annotation)
        if not args:
            break
        annotation = args[0]
    return annotation


def _wrap_annotation(annotation: Any, required: bool | None, total: bool) -> Any:
    if required is None:
        return annotation
    if total:
        return annotation if required else NotRequired[annotation]
    return Required[annotation] if required else annotation


def _normalize_field_spec(spec: StateFieldSpec, *, total: bool) -> Any:
    annotation = spec.resolved_annotation()
    annotation = _strip_required(annotation)
    return _wrap_annotation(annotation, spec.required, total)


def _base_fields(
    bases: Sequence[type[Any]],
    *,
    total: bool,
    drop_fields: Collection[str],
    context: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    fields: dict[str, Any] = {}
    owners: dict[str, str] = {}
    for index, base in enumerate(bases):
        if not isinstance(base, type) or not is_typeddict_type(base):
            raise TypeError(f"{context} requires TypedDict schemas")
        try:
            hints = get_type_hints(base, include_extras=True)
        except Exception as exc:  # noqa: BLE001 - surface unresolved refs clearly
            raise TypeError(
                f"{context}: cannot resolve annotations for "
                f"{getattr(base, '__name__', base)!r}: {exc}"
            ) from exc
        required_keys = set(getattr(base, "__required_keys__", ()))
        owner = str(getattr(base, "__name__", f"base[{index}]"))
        for name, annotation in hints.items():
            if name == "__slots__" or name in drop_fields:
                continue
            origin = get_origin(annotation)
            if origin is NotRequired:
                required = False
            elif origin is Required:
                required = True
            else:
                required = name in required_keys
            normalized = _wrap_annotation(_strip_required(annotation), required, total)
            # Later base schemas intentionally override earlier defaults (e.g.
            # a user base building on LangChain AgentState).
            if name in fields and fields[name] != normalized or name not in fields:
                fields[name] = normalized
                owners[name] = owner
    return fields, owners


def _extension_label(extension: Any, index: int) -> str:
    name = getattr(extension, "name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    cls_name = type(extension).__name__
    return cls_name if cls_name and cls_name != "object" else f"extension[{index}]"


def _annotation_text(annotation: Any) -> str:
    text = repr(annotation)
    return text if len(text) <= 180 else text[:177] + "..."


def _compose_typeddict(
    bases: Sequence[type[Any]],
    extensions: Sequence[Any],
    *,
    name: str | None = None,
    drop_fields: Collection[str] = (),
    overrides: Mapping[str, StateFieldSpec] | None = None,
    context: str = "compose_state",
) -> type[Any]:
    """Internal builder shared by compose_state, agent_state and assistant_state."""
    if not bases:
        raise TypeError(f"{context} requires at least one TypedDict base")
    last_base = bases[-1]
    if not isinstance(last_base, type) or not is_typeddict_type(last_base):
        raise TypeError(f"{context} requires TypedDict schemas")
    total = bool(getattr(last_base, "__total__", True))
    fields, owners = _base_fields(
        bases, total=total, drop_fields=drop_fields, context=context
    )

    if overrides:
        for field_name, spec in overrides.items():
            if not isinstance(field_name, str) or not _IDENTIFIER.match(field_name):
                raise ContractError(
                    f"{context}: invalid state field name {field_name!r}"
                )
            if not isinstance(spec, StateFieldSpec):
                raise TypeError("state field overrides must be StateFieldSpec objects")
            fields[field_name] = _normalize_field_spec(spec, total=total)
            owners[field_name] = "override"

    for index, extension in enumerate(extensions):
        if extension is None:
            raise TypeError(f"{context}: state extension must not be None")
        if isinstance(extension, type) and is_typeddict_type(extension):
            extension = TypedDictExtension(extension)
        fields_fn = getattr(extension, "fields", None)
        if not callable(fields_fn):
            raise TypeError(
                f"{context}: state extension {type(extension).__name__} "
                "must define fields()"
            )
        label = _extension_label(extension, index)
        namespace = getattr(extension, "namespace", None)
        if namespace is not None and (
            not isinstance(namespace, str) or not _IDENTIFIER.match(namespace)
        ):
            raise ContractError(
                f"{context}: extension {label!r} has invalid namespace "
                f"{namespace!r}; expected a Python identifier"
            )
        contributed = fields_fn()
        if contributed is None:
            contributed = {}
        if not isinstance(contributed, Mapping):
            raise TypeError(
                f"{context}: extension {label!r} fields() must return a mapping"
            )
        for raw_name, raw_spec in contributed.items():
            if (
                not isinstance(raw_name, str)
                or not raw_name
                or not _IDENTIFIER.match(raw_name)
            ):
                raise ContractError(
                    f"{context}: extension {label!r} has invalid state field "
                    f"name {raw_name!r}"
                )
            field_name = f"{namespace}__{raw_name}" if namespace else raw_name
            if isinstance(raw_spec, StateFieldSpec):
                spec = raw_spec
            else:
                spec = StateFieldSpec(annotation=raw_spec)
            normalized = _normalize_field_spec(spec, total=total)
            if field_name in fields:
                if fields[field_name] == normalized:
                    continue
                raise ContractError(
                    f"{context}: state field {field_name!r} conflicts between "
                    f"{owners[field_name]} ({_annotation_text(fields[field_name])}) "
                    f"and {label} ({_annotation_text(normalized)})"
                )
            fields[field_name] = normalized
            owners[field_name] = label

    result_name = name or str(getattr(last_base, "__name__", "State"))
    new_cls = _TypedDictFactory(result_name, fields, total=total)
    new_cls.__module__ = getattr(last_base, "__module__", __name__)
    new_cls.__qualname__ = (
        result_name
        if name is not None
        else getattr(last_base, "__qualname__", result_name)
    )
    new_cls.__doc__ = getattr(last_base, "__doc__", None)
    return cast(type[Any], new_cls)


def compose_state(
    base: type[T],
    *extensions: Any,
    name: str | None = None,
) -> type[T]:
    """Compose a native TypedDict state schema from a base and extensions.

    The base schema's fields, ``total`` and ``Required``/``NotRequired``
    metadata are preserved. Extensions are applied in order; duplicate field
    names with identical annotations are idempotent, while differing
    definitions raise :class:`ContractError`. The result is a normal LangGraph
    ``TypedDict`` usable with ``TypedGraph``, ``typed_node``, checkpointers and
    LangChain middleware.
    """
    context = f"compose_state({getattr(base, '__name__', base)!r})"
    if not isinstance(base, type) or not is_typeddict_type(base):
        raise TypeError("compose_state() requires a TypedDict base schema")
    return cast(
        type[T],
        _compose_typeddict([base], extensions, name=name, context=context),
    )


__all__ = [
    "StateExtension",
    "StateFieldSpec",
    "TypedDictExtension",
    "compose_state",
]
