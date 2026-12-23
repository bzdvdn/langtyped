"""Typed helpers for LangGraph custom streaming (``stream_mode="custom"``)."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, TypeVar, overload

from langgraph.config import get_stream_writer
from pydantic import BaseModel, TypeAdapter

T = TypeVar("T")


def event_payload(event: Any) -> Any:
    """Convert a model/dataclass event to a JSON-friendly payload."""
    if isinstance(event, BaseModel):
        return event.model_dump(mode="json")
    if is_dataclass(event) and not isinstance(event, type):
        return asdict(event)
    if isinstance(event, Enum):
        return event.value
    return event


def emit(event: Any) -> None:
    """Write a typed event to the current LangGraph custom stream.

    Use inside a node; consume with ``graph.stream(..., stream_mode="custom")``
    and :func:`parse_event`.
    """
    writer = get_stream_writer()
    writer(event_payload(event))


@overload
def parse_event(model: type[T], payload: Any) -> T: ...


@overload
def parse_event(model: None, payload: Any) -> Any: ...


def parse_event(model: type[T] | None, payload: Any) -> Any:
    """Validate a streamed custom payload back into the declared event type."""
    if model is None:
        return payload
    if isinstance(payload, model):
        return payload
    return TypeAdapter(model).validate_python(payload)


__all__ = ["emit", "event_payload", "parse_event"]
