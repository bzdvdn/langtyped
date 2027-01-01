"""MCP server adapter over :class:`langtyped.chat.ChatAssistant`.

Requires the optional ``mcp`` extra. The returned FastMCP server exposes the
assistant conversation as tools (chat + HITL answer) and, when available, the
graph contracts as a read-only resource. Nothing here replaces LangGraph or
the HTTP routers: the same assistant can be mounted in FastAPI and served over
MCP at the same time.
"""

from __future__ import annotations

import json
from typing import Any

from .._extras import require_extra
from ..tracing.serialize import to_jsonable


def _event_payload(event: Any, session_id: str | None = None) -> dict[str, Any]:
    kind = str(getattr(event, "kind", "reply") or "reply")
    message = str(getattr(event, "message", "") or "")
    raw_data = getattr(event, "data", None)
    data = to_jsonable(dict(raw_data)) if isinstance(raw_data, dict) else {}
    if not isinstance(data, dict):
        data = {}
    payload: dict[str, Any] = {"status": kind, "message": message, **data}
    if session_id is not None:
        payload.setdefault("session_id", session_id)
    return payload


def create_mcp_server(
    assistant: Any,
    *,
    name: str | None = None,
    instructions: str | None = None,
    tool_name: str = "chat",
    answer_tool_name: str = "answer",
    session_id: str = "default",
    contracts: Any | None = None,
    **server_options: Any,
) -> Any:
    """Build a FastMCP server that exposes ``assistant`` as MCP tools.

    Tools:
      - ``chat(message, session_id=...)`` — send one user message and return a
        JSON-safe result whose ``status`` is ``reply``, ``approval``,
        ``question``/``clarify`` (with ``thread_id`` and ``request``), or raises
        an MCP tool error on failure;
      - ``answer(thread_id, approved=..., text=..., note=..., value=...)`` —
        resume a pending HITL approval or clarification question.

    When the assistant is backed by a ``TypedGraph`` (or ``contracts=`` is
    passed), ``langtyped://contracts`` is registered as a read-only JSON
    resource. Extra keyword arguments are forwarded to ``mcp.server.fastmcp``
    ``FastMCP`` (for example ``host``, ``port``, ``streamable_http_path``).

    Requires the optional ``mcp`` extra: ``pip install 'langtyped[mcp]'``.
    """
    require_extra("mcp.create_mcp_server", "mcp.server.fastmcp", "mcp")
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError

    if not callable(getattr(assistant, "invoke", None)):
        raise TypeError("create_mcp_server() requires a ChatAssistant-like object")
    if not callable(getattr(assistant, "answer", None)):
        raise TypeError("create_mcp_server() requires a ChatAssistant-like object")
    for label, value in (
        ("tool_name", tool_name),
        ("answer_tool_name", answer_tool_name),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a non-empty string")
    if tool_name == answer_tool_name:
        raise ValueError("tool_name and answer_tool_name must be different")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    default_session = session_id.strip()

    resolved_name = name or str(getattr(assistant, "trace_name", "") or "langtyped")
    if instructions is None:
        instructions = (
            f"Use `{tool_name}` to send a message to the assistant. "
            "When the result status is approval or question, resume the same "
            f"thread_id with `{answer_tool_name}`."
        )
    server = FastMCP(
        resolved_name,
        instructions=instructions,
        **server_options,
    )

    @server.tool(
        name=tool_name,
        description=(
            "Send a user message to the assistant and return the reply or "
            "pending HITL question/approval."
        ),
    )
    async def chat(message: str, session_id: str = default_session) -> dict[str, Any]:
        if not isinstance(message, str) or not message.strip():
            raise ToolError("message must be a non-empty string")
        target_session = session_id.strip() if isinstance(session_id, str) else ""
        target_session = target_session or default_session
        try:
            event = await assistant.invoke(message, target_session)
        except Exception as exc:  # noqa: BLE001 - surface clean MCP tool error
            raise ToolError(str(exc)) from exc
        if getattr(event, "kind", None) == "error":
            raise ToolError(str(getattr(event, "message", "") or "assistant error"))
        return _event_payload(event, target_session)

    @server.tool(
        name=answer_tool_name,
        description=(
            "Resume a pending approval (approved true/false, optional note) or "
            "clarification question (text or raw value) for a thread_id."
        ),
    )
    async def answer(
        thread_id: str,
        approved: bool | None = None,
        text: str = "",
        note: str = "",
        value: Any = None,
    ) -> dict[str, Any]:
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ToolError("thread_id must be a non-empty string")
        kwargs: dict[str, Any] = {
            "approved": approved,
            "text": text,
            "note": note,
        }
        if value is not None:
            kwargs["value"] = value
        last: Any = None
        try:
            async for event in assistant.answer(thread_id.strip(), **kwargs):
                last = event
        except Exception as exc:  # noqa: BLE001 - surface clean MCP tool error
            raise ToolError(str(exc)) from exc
        if last is None:  # pragma: no cover - defensive
            raise ToolError("assistant produced no events")
        if getattr(last, "kind", None) == "error":
            raise ToolError(str(getattr(last, "message", "") or "assistant error"))
        return _event_payload(last)

    provider = contracts
    if provider is None:
        provider = getattr(assistant, "typed_graph", None)
    if provider is not None and callable(getattr(provider, "contracts", None)):

        @server.resource(
            "langtyped://contracts",
            name="contracts",
            description=(
                "Graph contracts: state schema, nodes, edges, resources and "
                "type inspector registry as JSON."
            ),
            mime_type="application/json",
        )
        async def contracts_resource() -> str:
            data = provider.contracts()
            return json.dumps(data, ensure_ascii=False)

    return server


__all__ = ["create_mcp_server"]
