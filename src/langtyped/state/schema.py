"""Ergonomic TypedDict state decorator with provenance/outbox channels."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Literal,
    NotRequired,
    Required,
    TypedDict,
    TypeVar,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from pydantic.json_schema import SkipJsonSchema

from ..outbox.model import (
    OUTBOX_CHANNEL,
    OutboxAction,
    bounded_outbox_reducer,
    outbox_reducer,
)
from .channels import (
    PROVENANCE_CHANNEL,
    bounded_provenance_reducer,
    is_typeddict_type,
    sidecar_provenance_reducer,
)
from .channels import provenance_reducer as _provenance_reducer
from .provenance_store import (
    ProvenanceSidecar,
    ProvenanceStore,
    open_provenance_store,
)

try:
    from typing_extensions import TypedDict as _TypedDictExt
except ImportError:  # pragma: no cover - typing_extensions ships with pydantic
    _TypedDictExt = TypedDict

# Pydantic 2.14 requires typing_extensions.TypedDict on Python < 3.12.
_TypedDictFactory: Any = _TypedDictExt if sys.version_info < (3, 12) else TypedDict

T = TypeVar("T")
ProvenanceReducer = Callable[[Any, Any], list[dict[str, Any]]]
_RESERVED = {PROVENANCE_CHANNEL, OUTBOX_CHANNEL}
_SKIP_JSON_SCHEMA: Any = cast(Any, SkipJsonSchema)()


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
    provenance: bool | Literal["inline", "sidecar"] = True,
    provenance_limit: int | None = 100,
    provenance_reducer: ProvenanceReducer | None = None,
    provenance_store: ProvenanceStore | str | Path | None = None,
    outbox: bool = True,
    outbox_limit: int | None = None,
) -> type[T]: ...


@overload
def assistant_state(
    cls: None = None,
    *,
    provenance: bool | Literal["inline", "sidecar"] = True,
    provenance_limit: int | None = 100,
    provenance_reducer: ProvenanceReducer | None = None,
    provenance_store: ProvenanceStore | str | Path | None = None,
    outbox: bool = True,
    outbox_limit: int | None = None,
) -> Callable[[type[T]], type[T]]: ...


def assistant_state(
    cls: type[T] | None = None,
    *,
    provenance: bool | Literal["inline", "sidecar"] = True,
    provenance_limit: int | None = 100,
    provenance_reducer: ProvenanceReducer | None = None,
    provenance_store: ProvenanceStore | str | Path | None = None,
    outbox: bool = True,
    outbox_limit: int | None = None,
) -> Any:
    """Decorate a ``TypedDict`` with hidden provenance/outbox channels.

    Usage::

        @assistant_state(provenance_limit=40, outbox=True)
        class SupportState(TypedDict, total=False):
            question: Question
            reply: Reply

    ``provenance="sidecar"`` (with ``provenance_store=``/path/DSN) stores full
    derivation records in a :class:`ProvenanceStore` and keeps only a compact
    ledger of committed record heads in state/checkpoints. Inline mode
    (default) keeps bounded content-addressed records in state.

    The decorator returns a new ``TypedDict`` class preserving the user fields,
    ``total`` and ``Required``/``NotRequired`` metadata, and adds optional
    ``__langtyped_provenance__`` and ``__langtyped_outbox__`` fields with their
    reducers. Internal channels are marked ``SkipJsonSchema`` so Studio and
    generated JSON input/output schemas stay focused on user fields. Existing
    reserved fields are replaced according to the arguments (pass
    ``provenance=False`` / ``outbox=False`` to omit them).

    ``provenance_limit=None`` uses the unbounded deduplicating
    ``provenance_reducer``; pass ``provenance_reducer=callable(left, right)``
    for a custom reducer. Sidecar mode does not use inline limits/reducers.
    Outbox uses ``outbox_reducer``; pass ``outbox_limit=N`` to keep pending and
    failed actions plus the newest ``N`` dispatched tombstones (auto-stripping
    dispatched payloads) via ``bounded_outbox_reducer(N)``.
    """
    if isinstance(provenance, str) and provenance not in ("inline", "sidecar"):
        raise ValueError("provenance must be bool, 'inline' or 'sidecar'")
    if not isinstance(provenance, (bool, str)):
        raise TypeError("provenance must be bool, 'inline' or 'sidecar'")
    sidecar = provenance == "sidecar"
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
    if outbox_limit is not None and (
        isinstance(outbox_limit, bool)
        or not isinstance(outbox_limit, int)
        or outbox_limit < 0
    ):
        raise ValueError("outbox_limit must be a non-negative integer or None")
    if sidecar:
        if provenance_store is None:
            raise ValueError("provenance='sidecar' requires provenance_store=...")
        if provenance_reducer is not None:
            raise ValueError("provenance_reducer is not supported in sidecar mode")
        if provenance_limit != 100:
            raise ValueError("provenance_limit is not supported in sidecar mode")
    elif provenance_store is not None:
        raise ValueError("provenance_store requires provenance='sidecar'")

    def decorate(target: type[T]) -> type[T]:
        if not isinstance(target, type) or not is_typeddict_type(target):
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
            if sidecar:
                store = open_provenance_store(provenance_store)  # type: ignore[arg-type]
                sidecar_annotation: Any = Annotated[
                    dict[str, Any],
                    _SKIP_JSON_SCHEMA,
                    ProvenanceSidecar(store),
                    sidecar_provenance_reducer,
                ]
                fields[PROVENANCE_CHANNEL] = (
                    NotRequired[sidecar_annotation] if total else sidecar_annotation
                )
            else:
                if provenance_reducer is not None:
                    reducer: ProvenanceReducer = provenance_reducer
                elif provenance_limit is None:
                    reducer = _provenance_reducer
                else:
                    reducer = bounded_provenance_reducer(provenance_limit)
                provenance_annotation: Any = Annotated[
                    list[dict[str, Any]],
                    _SKIP_JSON_SCHEMA,
                    reducer,
                ]
                fields[PROVENANCE_CHANNEL] = (
                    NotRequired[provenance_annotation]
                    if total
                    else provenance_annotation
                )
        if outbox:
            outbox_reducer_fn = (
                bounded_outbox_reducer(outbox_limit)
                if outbox_limit is not None
                else outbox_reducer
            )
            outbox_annotation: Any = Annotated[
                list[OutboxAction],
                _SKIP_JSON_SCHEMA,
                outbox_reducer_fn,
            ]
            fields[OUTBOX_CHANNEL] = (
                NotRequired[outbox_annotation] if total else outbox_annotation
            )

        new_cls = _TypedDictFactory(target.__name__, fields, total=total)
        new_cls.__module__ = target.__module__
        new_cls.__qualname__ = target.__qualname__
        new_cls.__doc__ = target.__doc__
        return cast(type[T], new_cls)

    if cls is not None:
        return decorate(cls)
    return decorate


__all__ = ["ProvenanceReducer", "assistant_state"]
