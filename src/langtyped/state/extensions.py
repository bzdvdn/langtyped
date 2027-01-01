"""Built-in state extensions: provenance and outbox channels."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, cast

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
    sidecar_provenance_reducer,
)
from .channels import provenance_reducer as _provenance_reducer
from .compose import StateExtension, StateFieldSpec
from .provenance_store import (
    ProvenanceSidecar,
    ProvenanceStore,
    open_provenance_store,
)

ProvenanceReducer = Callable[[Any, Any], list[dict[str, Any]]]
_SKIP_JSON_SCHEMA: Any = cast(Any, SkipJsonSchema)()
_BOUNDED_PROVENANCE: dict[int, ProvenanceReducer] = {}
_BOUNDED_OUTBOX: dict[int, Any] = {}


def _bounded_provenance(limit: int) -> ProvenanceReducer:
    cached = _BOUNDED_PROVENANCE.get(limit)
    if cached is None:
        cached = bounded_provenance_reducer(limit)
        _BOUNDED_PROVENANCE[limit] = cached
    return cached


def _bounded_outbox(limit: int) -> Any:
    cached = _BOUNDED_OUTBOX.get(limit)
    if cached is None:
        cached = bounded_outbox_reducer(limit)
        _BOUNDED_OUTBOX[limit] = cached
    return cached


class ProvenanceExtension(StateExtension):
    """State extension adding the hidden provenance channel.

    Inline mode keeps bounded content-addressed records in state; sidecar mode
    writes full records to a ``ProvenanceStore`` and keeps only compact heads.
    """

    name = "provenance"

    def __init__(
        self,
        provenance: bool | Literal["inline", "sidecar"] = True,
        *,
        limit: int | None = 100,
        reducer: ProvenanceReducer | None = None,
        store: ProvenanceStore | str | Path | None = None,
    ) -> None:
        if isinstance(provenance, str) and provenance not in ("inline", "sidecar"):
            raise ValueError("provenance must be bool, 'inline' or 'sidecar'")
        if not isinstance(provenance, (bool, str)):
            raise TypeError("provenance must be bool, 'inline' or 'sidecar'")
        sidecar = provenance == "sidecar"
        if reducer is not None and limit != 100:
            raise ValueError(
                "pass either provenance_limit or provenance_reducer, not both"
            )
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            raise ValueError("provenance_limit must be a positive integer or None")
        if reducer is not None and not callable(reducer):
            raise TypeError("provenance_reducer must be callable")
        if sidecar:
            if store is None:
                raise ValueError("provenance='sidecar' requires provenance_store=...")
            if reducer is not None:
                raise ValueError("provenance_reducer is not supported in sidecar mode")
            if limit != 100:
                raise ValueError("provenance_limit is not supported in sidecar mode")
        elif store is not None:
            raise ValueError("provenance_store requires provenance='sidecar'")
        self.enabled = bool(provenance)
        self.sidecar = sidecar
        self.limit = limit
        self.reducer = reducer
        self.store = store
        self._spec: StateFieldSpec | None = None

    def fields(self) -> Mapping[str, StateFieldSpec]:
        if not self.enabled:
            return {}
        if self._spec is None:
            if self.sidecar:
                opened = open_provenance_store(self.store)  # type: ignore[arg-type]
                spec = StateFieldSpec(
                    annotation=dict[str, Any],
                    required=False,
                    metadata=(
                        _SKIP_JSON_SCHEMA,
                        ProvenanceSidecar(opened),
                        sidecar_provenance_reducer,
                    ),
                )
            else:
                if self.reducer is not None:
                    reducer: ProvenanceReducer = self.reducer
                elif self.limit is None:
                    reducer = _provenance_reducer
                else:
                    reducer = _bounded_provenance(self.limit)
                spec = StateFieldSpec(
                    annotation=list[dict[str, Any]],
                    required=False,
                    metadata=(_SKIP_JSON_SCHEMA, reducer),
                )
            self._spec = spec
        return {PROVENANCE_CHANNEL: self._spec}


class OutboxExtension(StateExtension):
    """State extension adding the hidden durable outbox channel."""

    name = "outbox"

    def __init__(
        self,
        enabled: bool = True,
        *,
        limit: int | None = None,
    ) -> None:
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        ):
            raise ValueError("outbox_limit must be a non-negative integer or None")
        self.enabled = bool(enabled)
        self.limit = limit
        self._spec: StateFieldSpec | None = None

    def fields(self) -> Mapping[str, StateFieldSpec]:
        if not self.enabled:
            return {}
        if self._spec is None:
            reducer = (
                _bounded_outbox(self.limit)
                if self.limit is not None
                else outbox_reducer
            )
            self._spec = StateFieldSpec(
                annotation=list[OutboxAction],
                required=False,
                metadata=(_SKIP_JSON_SCHEMA, reducer),
            )
        return {OUTBOX_CHANNEL: self._spec}


def provenance(
    provenance: bool | Literal["inline", "sidecar"] = True,
    *,
    limit: int | None = 100,
    reducer: ProvenanceReducer | None = None,
    store: ProvenanceStore | str | Path | None = None,
) -> ProvenanceExtension:
    """Create a provenance state extension for :func:`compose_state`.

    Example: ``compose_state(MyState, provenance(limit=20), outbox())``.
    """
    return ProvenanceExtension(
        provenance,
        limit=limit,
        reducer=reducer,
        store=store,
    )


def outbox(
    enabled: bool = True,
    *,
    limit: int | None = None,
) -> OutboxExtension:
    """Create an outbox state extension for :func:`compose_state`.

    ``limit=N`` keeps pending/failed actions plus the newest ``N`` dispatched
    tombstones via ``bounded_outbox_reducer(N)``.
    """
    return OutboxExtension(enabled, limit=limit)


__all__ = [
    "OutboxExtension",
    "ProvenanceExtension",
    "ProvenanceReducer",
    "outbox",
    "provenance",
]
