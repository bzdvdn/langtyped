"""Construction helpers for typed-graph and create_agent ChatAssistants."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .payloads import ensure_input_field, infer_input_field
from .types import ChatTurn


def compile_typed_graph(
    typed_graph: Any,
    *,
    checkpointer: Any | None = None,
    compile_kwargs: Mapping[str, Any] | None = None,
    input_builder: Callable[[ChatTurn], Any] | None = None,
    input_model: type[Any] | None = None,
    input_field: str | None = None,
    input_text_field: str = "text",
    state_schema: type[Any] | None = None,
) -> tuple[Any, type[Any] | None, Callable[[ChatTurn], Any]]:
    """Validate/resolve input builder and compile a ``TypedGraph``."""
    if not callable(getattr(typed_graph, "compile", None)):
        raise TypeError(
            "ChatAssistant.from_typed_graph() requires a TypedGraph-like "
            "object with compile() and state_schema"
        )
    resolved_schema = state_schema
    graph_schema = getattr(typed_graph, "state_schema", None)
    if resolved_schema is None and isinstance(graph_schema, type):
        resolved_schema = graph_schema
    if input_builder is not None and input_model is not None:
        raise ValueError("pass either input_builder= or input_model=, not both")

    resolved_builder: Callable[[ChatTurn], Any]
    if input_builder is not None:
        resolved_builder = input_builder
    elif input_model is not None:
        resolved_field = input_field or infer_input_field(graph_schema, input_model)
        if resolved_schema is not None and input_field is not None:
            ensure_input_field(resolved_schema, resolved_field)
        model_cls = input_model
        text_field = input_text_field

        def model_builder(turn: ChatTurn) -> dict[str, Any]:
            return {resolved_field: model_cls(**{text_field: turn.message})}

        resolved_builder = model_builder
    else:
        raise ValueError(
            "ChatAssistant.from_typed_graph() requires input_builder=... "
            "or input_model=..."
        )

    if checkpointer is None:
        from langgraph.checkpoint.memory import InMemorySaver

        checkpointer = InMemorySaver()
    options = dict(compile_kwargs or {})
    options.setdefault("checkpointer", checkpointer)
    compiled = typed_graph.compile(**options)
    return compiled, resolved_schema, resolved_builder


def validate_agent_graph(graph: Any) -> None:
    if getattr(graph, "checkpointer", None) is None:
        raise ValueError(
            "ChatAssistant.from_agent() requires a graph compiled with a "
            "checkpointer; pass checkpointer=InMemorySaver() to "
            "create_agent(...) (or a durable checkpointer in production)"
        )


__all__ = ["compile_typed_graph", "validate_agent_graph"]
