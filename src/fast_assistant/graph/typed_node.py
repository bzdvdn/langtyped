"""Public typed_node authoring API plus state/provenance query re-exports."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, overload

from ..injection import ResourceRegistry
from .provenance_query import (
    provenance_report,
    state_provenance,
    verify_provenance,
)
from .state_hash import state_hash, verify_state_hash
from .wrapper import build_typed_node


@overload
def typed_node(
    fn: Callable[..., Any],
    *,
    state_schema: Any,
    resources: Mapping[Any, Any] | None = None,
    registry: ResourceRegistry | None = None,
    context_schema: Any | None = None,
    name: str | None = None,
) -> Callable[..., Any]: ...


@overload
def typed_node(
    fn: None = None,
    *,
    state_schema: Any,
    resources: Mapping[Any, Any] | None = None,
    registry: ResourceRegistry | None = None,
    context_schema: Any | None = None,
    name: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...


def typed_node(
    fn: Callable[..., Any] | None = None,
    *,
    state_schema: Any,
    resources: Mapping[Any, Any] | None = None,
    registry: ResourceRegistry | None = None,
    context_schema: Any | None = None,
    name: str | None = None,
) -> Any:
    """Wrap one typed handler for an existing state schema/``StateGraph``.

    The handler gets typed per-parameter inputs/outputs and annotation-driven
    DI while preserving LangGraph's native state, reducers, checkpointer,
    ``Command``/``Send``, ``interrupt`` and streaming semantics. Mapping of
    typed inputs/outputs to state fields is by explicit ``Channel("field")``,
    then by parameter name, then by a unique field type. If the schema declares
    ``__fast_assistant_provenance__`` with a list reducer (``provenance_reducer``),
    typed nodes also record provenance there.
    """
    if state_schema is None:
        raise TypeError("typed_node() requires state_schema=...")
    if fn is not None:
        return build_typed_node(
            fn,
            state_schema=state_schema,
            resources=resources,
            registry=registry,
            context_schema=context_schema,
            name=name,
        )

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        return build_typed_node(
            func,
            state_schema=state_schema,
            resources=resources,
            registry=registry,
            context_schema=context_schema,
            name=name,
        )

    return decorate


__all__ = [
    "provenance_report",
    "state_hash",
    "state_provenance",
    "typed_node",
    "verify_provenance",
    "verify_state_hash",
]
