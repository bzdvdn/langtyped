"""Typed human-in-the-loop helper over LangGraph ``interrupt``."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, TypeVar, overload

from langgraph.types import interrupt
from pydantic import BaseModel, TypeAdapter

T = TypeVar("T")


def _request_payload(request: Any, kind: str | None) -> Any:
    if isinstance(request, BaseModel):
        payload: Any = request.model_dump(mode="json")
    elif is_dataclass(request) and not isinstance(request, type):
        payload = asdict(request)
    else:
        payload = request
    if kind is not None:
        return {"kind": kind, "request": payload}
    return payload


@overload
def ask(
    request: Any,
    *,
    response_model: type[T],
    kind: str | None = None,
) -> T: ...


@overload
def ask(
    request: Any,
    *,
    response_model: None = None,
    kind: str | None = None,
) -> Any: ...


def ask(
    request: Any,
    *,
    response_model: type[T] | None = None,
    kind: str | None = None,
) -> Any:
    """Pause the graph with a typed request and validate the human response.

    Lifts ``interrupt()`` from raw JSON to typed artifacts::

        decision = ask(ApprovalRequest(question="Approve refund?"),
                       response_model=ApprovalDecision, kind="approval")

    Must be called inside a node under a checkpointer; resume on the same
    thread/config with ``Command(resume=value)``.
    """
    raw = interrupt(_request_payload(request, kind))
    if response_model is None:
        return raw
    if isinstance(raw, response_model):
        return raw
    return TypeAdapter(response_model).validate_python(raw)


__all__ = ["ask"]
