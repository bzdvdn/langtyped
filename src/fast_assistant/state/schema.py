"""Ergonomic TypedDict state decorator with provenance/outbox channels."""

from __future__ import annotations

from collections.abc import Callable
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
    is_typeddict,
    overload,
)

from ..outbox.model import OUTBOX_CHANNEL, OutboxAction, outbox_reducer
from .channels import (
    PROVENANCE_CHANNEL,
    bounded_provenance_reducer,
)
from .channels import provenance_reducer as _provenance_reducer

T = TypeVar("T")
ProvenanceReducer = Callable[[Any, Any], list[dict[str, Any]]]
_RESERVED = {PROVENANCE_CHANNEL, OUTBOX_CHANNEL}


def _strip_required(annotation: Any) -> Any:
    while get_origin(annotation) in (Required, NotRequired):
        args = get_args(annotation)
        if not args:
            break
        annotation = args[0]
    return annotation


@overload
def assistant_state(
    cls: type[T],
    *,
    provenance: bool = True,
    provenance_limit: int | None = 100,
    provenance_reducer: ProvenanceReducer | None = None,
    outbox: bool = True,
) -> type[T]: ...


@overload
def assistant_state(
    cls: None = None,
    *,
    provenance: bool = True,
    provenance_limit: int | None = 100,
    provenance_reducer: ProvenanceReducer | None = None,
    outbox: bool = True,
) -> Callable[[type[T]], type[T]]: ...


def assistant_state(
    cls: type[T] | None = None,
    *,
    provenance: bool = True,
    provenance_limit: int | None = 100,
    provenance_reducer: ProvenanceReducer | None = None,
    outbox: bool = True,
) -> Any:
    """Decorate a ``TypedDict`` with hidden provenance/outbox channels.

    Usage::

        @assistant_state(provenance_limit=40, outbox=True)
        class SupportState(TypedDict, total=False):
            question: Question
            reply: Reply

    The decorator returns a new ``TypedDict`` class preserving the user fields,
    ``total`` and ``Required``/``NotRequired`` metadata, and adds optional
    ``__fast_assistant_provenance__`` and ``__fast_assistant_outbox__`` fields
    with their reducers. Existing reserved fields are replaced according to the
    arguments (pass ``provenance=False`` / ``outbox=False`` to omit them).

    ``provenance_limit=None`` uses the unbounded deduplicating
    ``provenance_reducer``; pass ``provenance_reducer=callable(left, right)``
    for a custom reducer. Outbox always uses the framework ``outbox_reducer``.
    """
    if provenance_reducer is not None and provenance_limit != 100:
        raise ValueError("pass either provenance_limit or provenance_reducer, not both")
    if provenance_limit is not None and (
        isinstance(provenance_limit, bool)
        or not isinstance(provenance_limit, int)
        or provenance_limit < 1
    ):
        raise ValueError("provenance_limit must be a positive integer or None")
    if provenance_reducer is not None and not callable(provenance_reducer):
        raise TypeError("provenance_reducer must be callable")

    def decorate(target: type[T]) -> type[T]:
        if not isinstance(target, type) or not is_typeddict(target):
            raise TypeError("@assistant_state can only decorate a TypedDict class")
        try:
            hints = get_type_hints(target, include_extras=True)
        except Exception as exc:  # noqa: BLE001 - surface unresolved refs clearly
            raise TypeError(
                f"assistant_state({getattr(target, '__name__', target)!r}): "
                f"cannot resolve annotations: {exc}"
            ) from exc
        total = bool(getattr(target, "__total__", True))
        required_keys = set(getattr(target, "__required_keys__", ()))
        fields: dict[str, Any] = {}
        for name, annotation in hints.items():
            if name in _RESERVED:
                continue
            origin = get_origin(annotation)
            if origin is NotRequired:
                required = False
            elif origin is Required:
                required = True
            else:
                required = name in required_keys
            raw = _strip_required(annotation)
            if total:
                fields[name] = raw if required else NotRequired[raw]
            else:
                fields[name] = Required[raw] if required else raw

        if provenance:
            if provenance_reducer is not None:
                reducer: ProvenanceReducer = provenance_reducer
            elif provenance_limit is None:
                reducer = _provenance_reducer
            else:
                reducer = bounded_provenance_reducer(provenance_limit)
            provenance_annotation: Any = Annotated[list[dict[str, Any]], reducer]
            fields[PROVENANCE_CHANNEL] = (
                NotRequired[provenance_annotation] if total else provenance_annotation
            )
        if outbox:
            outbox_annotation: Any = Annotated[list[OutboxAction], outbox_reducer]
            fields[OUTBOX_CHANNEL] = (
                NotRequired[outbox_annotation] if total else outbox_annotation
            )

        new_cls = TypedDict(target.__name__, fields, total=total)  # type: ignore[misc]
        new_cls.__module__ = target.__module__
        new_cls.__qualname__ = target.__qualname__
        new_cls.__doc__ = target.__doc__
        return cast(type[T], new_cls)

    if cls is not None:
        return decorate(cls)
    return decorate


__all__ = ["ProvenanceReducer", "assistant_state"]
