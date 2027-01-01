"""Ergonomic TypedDict state decorator built on composable state extensions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypeVar, cast, overload

from ..outbox.model import OUTBOX_CHANNEL
from .channels import PROVENANCE_CHANNEL, is_typeddict_type
from .compose import StateExtension, _compose_typeddict
from .extensions import (
    OutboxExtension,
    ProvenanceExtension,
    ProvenanceReducer,
)
from .provenance_store import ProvenanceStore

T = TypeVar("T")
_RESERVED = {PROVENANCE_CHANNEL, OUTBOX_CHANNEL}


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

    This is a convenience wrapper around :func:`compose_state` with the
    built-in provenance and outbox state extensions. It returns a new
    ``TypedDict`` class preserving the user fields, ``total``,
    ``Required``/``NotRequired`` metadata, module, name and docstring.

    ``provenance="sidecar"`` (with ``provenance_store=``/path/DSN) stores full
    derivation records in a :class:`ProvenanceStore` and keeps only a compact
    ledger of committed record heads in state/checkpoints. Inline mode
    (default) keeps bounded content-addressed records in state.

    Internal channels are marked ``SkipJsonSchema`` so Studio and generated
    JSON input/output schemas stay focused on user fields. Existing reserved
    fields are replaced according to the arguments (pass ``provenance=False``
    / ``outbox=False`` to omit them).

    ``provenance_limit=None`` uses the unbounded deduplicating
    ``provenance_reducer``; pass ``provenance_reducer=callable(left, right)``
    for a custom reducer. Sidecar mode does not use inline limits/reducers.
    Outbox uses ``outbox_reducer``; pass ``outbox_limit=N`` to keep pending and
    failed actions plus the newest ``N`` dispatched tombstones (auto-stripping
    dispatched payloads) via ``bounded_outbox_reducer(N)``.
    """
    provenance_extension = ProvenanceExtension(
        provenance,
        limit=provenance_limit,
        reducer=provenance_reducer,
        store=provenance_store,
    )
    outbox_extension = OutboxExtension(outbox, limit=outbox_limit)
    extensions: list[StateExtension] = []
    if provenance_extension.enabled:
        extensions.append(provenance_extension)
    if outbox_extension.enabled:
        extensions.append(outbox_extension)

    def decorate(target: type[T]) -> type[T]:
        if not isinstance(target, type) or not is_typeddict_type(target):
            raise TypeError("@assistant_state can only decorate a TypedDict class")
        return cast(
            type[T],
            _compose_typeddict(
                [target],
                extensions,
                drop_fields=_RESERVED,
                context=f"assistant_state({getattr(target, '__name__', target)!r})",
            ),
        )

    if cls is not None:
        return decorate(cls)
    return decorate


__all__ = ["ProvenanceReducer", "assistant_state"]
