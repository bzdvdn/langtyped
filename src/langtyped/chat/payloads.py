"""Graph input/reply extraction, thread ids and stream-chunk conversion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from ..tracing.serialize import to_jsonable
from .types import ChatEvent, ChatTurn


def infer_input_field(state_schema: Any, input_model: type[Any]) -> str:
    if state_schema is None:
        raise ValueError("input_field=... is required when state_schema is unavailable")
    from ..graph.schema import schema_fields, types_match

    matches = [
        name
        for name, field in schema_fields(state_schema).items()
        if not field.collection and types_match(field.element_type, input_model)
    ]
    if not matches:
        raise ValueError(
            f"no state field carries input_model {input_model.__name__}; "
            "pass input_field=..."
        )
    if len(matches) > 1:
        raise ValueError(
            f"several state fields carry {input_model.__name__} "
            f"({', '.join(sorted(matches))}); pass input_field=..."
        )
    return matches[0]


def ensure_input_field(state_schema: Any, field_name: str) -> None:
    from ..graph.schema import schema_fields

    if field_name not in schema_fields(state_schema):
        raise ValueError(f"state schema has no field {field_name!r} for input_model")


def message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return "" if content is None else str(content)


def final_agent_text(messages: Sequence[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = message_text(message)
            if text:
                return text
        elif isinstance(message, BaseMessage):
            text = message_text(message)
            if text and getattr(message, "type", "") == "ai":
                return text
    return ""


def agent_reply_extractor(values: Mapping[str, Any]) -> Any:
    structured = values.get("structured_response")
    if structured is not None:
        if isinstance(structured, BaseModel):
            return structured.model_dump(mode="json")
        return structured
    return final_agent_text(values.get("messages") or ())


def agent_input_builder(turn: ChatTurn) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage

    return {"messages": [HumanMessage(content=turn.message)]}


def request_scope(request: Mapping[str, Any] | None) -> str:
    if request is None:
        return ""
    for key in ("user", "username", "scope"):
        value = request.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def make_thread_id(
    thread_mode: str,
    session_id: str,
    user_scope: str,
    turn_id: str,
) -> str:
    if thread_mode == "session":
        return f"{user_scope}:{session_id}" if user_scope else session_id
    return (
        f"{user_scope}:{session_id}:{turn_id}"
        if user_scope
        else f"{session_id}:{turn_id}"
    )


def interrupt_payload(interrupt_item: Any) -> tuple[str, Any]:
    value = getattr(interrupt_item, "value", interrupt_item)
    if isinstance(value, Mapping):
        if isinstance(value.get("action_requests"), list):
            return "approval", dict(value)
        kind = str(value.get("kind") or "clarify")
        request = value.get("request", value)
    else:
        kind = "clarify"
        request = value
    if isinstance(request, BaseModel):
        request = request.model_dump(mode="json")
    return kind, request


def normalize_reply(raw_reply: Any) -> dict[str, Any]:
    if isinstance(raw_reply, BaseModel):
        return raw_reply.model_dump(mode="json")
    if isinstance(raw_reply, Mapping):
        return dict(raw_reply)
    if isinstance(raw_reply, str) or raw_reply is None:
        return {"text": raw_reply or ""}
    return {"text": str(raw_reply)}


def event_from_chunk(chunk: Any) -> ChatEvent:
    """Convert one custom stream chunk to a typed :class:`ChatEvent`."""
    if isinstance(chunk, Mapping) and "kind" in chunk:
        kind_value = str(chunk.get("kind") or "event")
        message_value = str(chunk.get("message") or chunk.get("label") or "")
        raw_data = chunk.get("data")
        if isinstance(raw_data, Mapping):
            event_data = dict(raw_data)
            for key, value in chunk.items():
                if key not in ("kind", "message", "data"):
                    event_data.setdefault(str(key), value)
        else:
            event_data = {
                str(key): value
                for key, value in chunk.items()
                if key not in ("kind", "message")
            }
            if raw_data is not None:
                event_data["data"] = raw_data
        jsonable_data = to_jsonable(event_data)
        return ChatEvent(
            kind=kind_value,
            message=message_value,
            data=(
                jsonable_data
                if isinstance(jsonable_data, dict)
                else {"value": jsonable_data}
            ),
        )
    if isinstance(chunk, Mapping):
        stage = str(chunk.get("stage") or "event")
        label = str(chunk.get("label") or chunk.get("message") or dict(chunk))
        extra = {
            str(key): value
            for key, value in chunk.items()
            if key not in ("stage", "label", "message")
        }
        jsonable_extra = to_jsonable(extra)
        event_data = {"stage": stage}
        if isinstance(jsonable_extra, dict):
            event_data.update(jsonable_extra)
        return ChatEvent(kind="stage", message=label, data=event_data)
    return ChatEvent(kind="stage", message=str(chunk), data={"stage": "event"})


__all__ = [
    "agent_input_builder",
    "agent_reply_extractor",
    "ensure_input_field",
    "event_from_chunk",
    "final_agent_text",
    "infer_input_field",
    "interrupt_payload",
    "make_thread_id",
    "message_text",
    "normalize_reply",
    "request_scope",
]
