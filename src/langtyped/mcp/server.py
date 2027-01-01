"""MCP server adapter: expose tools and/or a ChatAssistant over MCP.

Requires the optional ``mcp`` extra. :func:`create_mcp_server` accepts either a
:class:`~langtyped.chat.ChatAssistant` (``chat``/``answer`` tools + optional
``langtyped://contracts`` resource), a sequence of LangChain/typed tools, or
both. Generic tool execution supports DI-aware tools, optional tracing via
:class:`~langtyped.mcp.tracing.MCPTraceConfig`, and caller identity through
the contextvar helpers in :mod:`langtyped.mcp.auth`.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import keyword
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from .._extras import require_extra
from ..tracing.serialize import to_jsonable
from .auth import (
    McpAuthMiddleware,
    current_mcp_claims,
    current_mcp_principal,
    current_mcp_token,
)
from .context import bind_mcp_context, request_info_from_context
from .tracing import MCPRequestInfo, MCPTraceConfig, _trace_tool_call

_JSON_TYPE_TO_PY: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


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


def _tool_schema(tool: Any) -> dict[str, Any]:
    args_schema = getattr(tool, "args_schema", None)
    if isinstance(args_schema, type):
        model_json_schema = getattr(args_schema, "model_json_schema", None)
        if callable(model_json_schema):
            try:
                schema = model_json_schema()
                if isinstance(schema, dict):
                    return schema
            except Exception:  # noqa: BLE001 - fall through to dict schema
                pass
    schema = getattr(tool, "args", None)
    if isinstance(schema, Mapping):
        if "properties" in schema or schema.get("type") == "object":
            return dict(schema)
        return {
            "type": "object",
            "properties": {str(k): v for k, v in schema.items()},
        }
    schema = getattr(tool, "schema", None)
    if isinstance(schema, Mapping):
        return dict(schema)
    return {"type": "object", "properties": {}}


def _bridge_function(
    tool: Any,
    *,
    tracing: MCPTraceConfig | None = None,
) -> Callable[..., Any]:
    """Build a signature-preserving wrapper around a LangChain-style tool."""
    name = str(getattr(tool, "name", "") or "").strip()
    if not name:
        raise ValueError("MCP tool must have a non-empty 'name'")
    from mcp.server.fastmcp.server import Context as McpContext

    schema = _tool_schema(tool)
    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        properties = {}
    required = set(schema.get("required") or [])
    parameters: list[inspect.Parameter] = []
    annotations: dict[str, Any] = {}
    for pname, raw_prop in properties.items():
        if (
            not isinstance(pname, str)
            or not pname.isidentifier()
            or keyword.iskeyword(pname)
            or pname.startswith("_")
        ):
            raise ValueError(
                f"Tool {name!r}: parameter {pname!r} is not a valid MCP "
                "parameter name (use an identifier, no leading underscore)"
            )
        prop = raw_prop if isinstance(raw_prop, Mapping) else {}
        json_type = prop.get("type")
        py_type = (
            _JSON_TYPE_TO_PY.get(json_type, Any) if isinstance(json_type, str) else Any
        )
        is_required = pname in required
        annotation = py_type if is_required else py_type | None
        parameters.append(
            inspect.Parameter(
                pname,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=inspect.Parameter.empty if is_required else None,
                annotation=annotation,
            )
        )
        annotations[pname] = annotation
    context_name = "mcp_context"
    while context_name in properties:
        context_name += "_"
    parameters.append(
        inspect.Parameter(
            context_name,
            inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation=McpContext,
        )
    )
    annotations[context_name] = McpContext

    async def _execute(args: dict[str, Any], request_info: MCPRequestInfo) -> Any:
        filters = {}
        if isinstance(args, dict):
            filters = {k: v for k, v in args.items() if v is not None or k in required}

        async def _invoke() -> Any:
            ainvoke = getattr(tool, "ainvoke", None)
            if callable(ainvoke):
                result = ainvoke(filters)
                if inspect.isawaitable(result):
                    result = await result
                return result
            invoke = getattr(tool, "invoke", None)
            if callable(invoke):
                result = invoke(filters)
                if inspect.isawaitable(result):
                    result = await result
                return result
            if callable(tool):
                result = tool(**filters)
                if inspect.isawaitable(result):
                    result = await result
                return result
            raise TypeError(f"Tool {name!r} is not callable")

        if tracing is None:
            return await _invoke()
        return await _trace_tool_call(
            name,
            filters,
            _invoke,
            tracing,
            request_info=request_info,
        )

    async def _bridge(**kwargs: Any) -> Any:
        from mcp.server.fastmcp.exceptions import ToolError

        context_obj = kwargs.pop(context_name, None)
        request_info = request_info_from_context(context_obj, tool=name)
        with bind_mcp_context(context_obj, request_info):
            try:
                result = await _execute(kwargs, request_info)
            except ToolError:
                raise
            except Exception as exc:  # noqa: BLE001 - surface clean MCP tool error
                raise ToolError(str(exc)) from exc
        if hasattr(result, "model_dump"):
            try:
                return result.model_dump(mode="json")
            except Exception:  # noqa: BLE001
                pass
        return result

    _bridge.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    _bridge.__annotations__ = annotations
    _bridge.__name__ = name
    _bridge.__doc__ = str(getattr(tool, "description", "") or "")
    return _bridge


def _is_assistant(value: Any) -> bool:
    return callable(getattr(value, "invoke", None)) and callable(
        getattr(value, "answer", None)
    )


def _is_tool_sequence(value: Any) -> bool:
    return isinstance(value, (list, tuple))


def _register_tools(
    server: Any,
    tools: Sequence[Any],
    *,
    tracing: MCPTraceConfig | None,
) -> None:
    for item in tools:
        if not (
            callable(getattr(item, "ainvoke", None))
            or callable(getattr(item, "invoke", None))
            or callable(item)
        ):
            raise TypeError(
                "create_mcp_server tools must expose invoke/ainvoke or be callable"
            )
        bridge = _bridge_function(item, tracing=tracing)
        name = str(getattr(item, "name", "") or bridge.__name__)
        description = str(getattr(item, "description", "") or "")
        server.add_tool(
            bridge,
            name=name,
            title=str(getattr(item, "title", "") or None) or None,
            description=description or None,
        )


def create_mcp_server(
    assistant: Any = None,
    *,
    tools: Sequence[Any] | None = None,
    name: str | None = None,
    instructions: str | None = None,
    tool_name: str = "chat",
    answer_tool_name: str = "answer",
    session_id: str = "default",
    contracts: Any | None = None,
    tracing: MCPTraceConfig | None = None,
    **server_options: Any,
) -> Any:
    """Build a FastMCP server exposing ``assistant`` and/or ``tools``.

    Pass a ``ChatAssistant`` as the first argument (or as ``assistant=``) for
    the ``chat``/``answer`` conversation contract; pass a sequence of
    LangChain/typed tools as the first argument (or via ``tools=``) to expose
    arbitrary tools. The two forms can be combined. Extra keyword arguments are
    forwarded to ``mcp.server.fastmcp.FastMCP``.
    """
    require_extra("mcp.create_mcp_server", "mcp.server.fastmcp", "mcp")
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError
    from mcp.server.fastmcp.server import Context as McpContext

    tool_list: list[Any] = list(tools or ())
    target_assistant = assistant
    explicit_tools = tools is not None
    if _is_tool_sequence(assistant) and not _is_assistant(assistant):
        tool_list = [*list(assistant), *tool_list]
        target_assistant = None
        explicit_tools = True

    if target_assistant is not None and not _is_assistant(target_assistant):
        raise TypeError("create_mcp_server() requires a ChatAssistant-like object")
    if target_assistant is None and not tool_list and not explicit_tools:
        raise TypeError("create_mcp_server() requires a ChatAssistant or tools")

    for label, value in (
        ("tool_name", tool_name),
        ("answer_tool_name", answer_tool_name),
    ):
        if target_assistant is not None and (
            not isinstance(value, str) or not value.strip()
        ):
            raise ValueError(f"{label} must be a non-empty string")
    if target_assistant is not None and tool_name == answer_tool_name:
        raise ValueError("tool_name and answer_tool_name must be different")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    default_session = session_id.strip()

    resolved_name = name or str(
        getattr(target_assistant, "trace_name", "") or "langtyped"
    )
    if instructions is None and target_assistant is not None:
        instructions = (
            f"Use `{tool_name}` to send a message to the assistant. "
            "When the result status is approval or question, resume the same "
            f"thread_id with `{answer_tool_name}`."
        )
    elif instructions is None:
        tool_names = ", ".join(
            str(getattr(item, "name", "") or type(item).__name__) for item in tool_list
        )
        instructions = f"Call the available MCP tools: {tool_names}."
    server = FastMCP(resolved_name, instructions=instructions, **server_options)

    if tool_list:
        _register_tools(server, tool_list, tracing=tracing)

    if target_assistant is not None:

        async def chat(
            message: str,
            session_id: str = default_session,
            mcp_context: Any = None,
        ) -> dict[str, Any]:
            if not isinstance(message, str) or not message.strip():
                raise ToolError("message must be a non-empty string")
            target_session = session_id.strip() if isinstance(session_id, str) else ""
            target_session = target_session or default_session
            info = request_info_from_context(mcp_context, tool=tool_name)

            async def _invoke_chat() -> dict[str, Any]:
                try:
                    event = await target_assistant.invoke(message, target_session)
                except Exception as exc:  # noqa: BLE001 - clean MCP tool error
                    raise ToolError(str(exc)) from exc
                if getattr(event, "kind", None) == "error":
                    raise ToolError(
                        str(getattr(event, "message", "") or "assistant error")
                    )
                return _event_payload(event, target_session)

            arguments = {"message": message, "session_id": target_session}
            with bind_mcp_context(mcp_context, info):
                if tracing is None:
                    return await _invoke_chat()
                return cast(
                    dict[str, Any],
                    await _trace_tool_call(
                        tool_name,
                        arguments,
                        _invoke_chat,
                        tracing,
                        request_info=info,
                    ),
                )

        chat.__annotations__["mcp_context"] = McpContext
        server.add_tool(
            chat,
            name=tool_name,
            description=(
                "Send a user message to the assistant and return the reply or "
                "pending HITL question/approval."
            ),
        )

        async def answer(
            thread_id: str,
            approved: bool | None = None,
            text: str = "",
            note: str = "",
            value: Any = None,
            mcp_context: Any = None,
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
            info = request_info_from_context(mcp_context, tool=answer_tool_name)

            async def _invoke_answer() -> dict[str, Any]:
                nonlocal last
                try:
                    async for event in target_assistant.answer(
                        thread_id.strip(), **kwargs
                    ):
                        last = event
                except Exception as exc:  # noqa: BLE001 - clean MCP tool error
                    raise ToolError(str(exc)) from exc
                if last is None:  # pragma: no cover - defensive
                    raise ToolError("assistant produced no events")
                if getattr(last, "kind", None) == "error":
                    raise ToolError(
                        str(getattr(last, "message", "") or "assistant error")
                    )
                return _event_payload(last)

            arguments: dict[str, Any] = {
                "thread_id": thread_id.strip(),
                "approved": approved,
                "text": text,
                "note": note,
            }
            if value is not None:
                arguments["value"] = value
            with bind_mcp_context(mcp_context, info):
                if tracing is None:
                    return await _invoke_answer()
                return cast(
                    dict[str, Any],
                    await _trace_tool_call(
                        answer_tool_name,
                        arguments,
                        _invoke_answer,
                        tracing,
                        request_info=info,
                    ),
                )

        answer.__annotations__["mcp_context"] = McpContext
        server.add_tool(
            answer,
            name=answer_tool_name,
            description=(
                "Resume a pending approval (approved true/false, optional note) "
                "or clarification question (text or raw value) for a thread_id."
            ),
        )

        provider = contracts
        if provider is None:
            provider = getattr(target_assistant, "typed_graph", None)
    else:
        provider = contracts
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


def build_mcp_http_app(
    server: Any,
    *,
    path: str = "/mcp",
    stateless_http: bool = True,
    auth: Any | None = None,
    verifier: Callable[[str], Any] | None = None,
    required: bool = True,
    allow_anonymous: bool = False,
    disable_dns_rebinding_protection: bool = True,
) -> Any:
    """Streamable HTTP ASGI app for mounting an MCP server, with optional auth.

    ``auth`` may be a verifier callable or a configured :class:`McpAuthMiddleware`
    (its verifier/required settings are re-bound to the newly built app).
    """
    require_extra("mcp.build_mcp_http_app", "mcp", "mcp")
    original_settings = getattr(server, "settings", None)
    updates: dict[str, Any] = {}
    if disable_dns_rebinding_protection:
        try:
            from mcp.server.transport_security import TransportSecuritySettings

            updates["transport_security"] = TransportSecuritySettings(
                enable_dns_rebinding_protection=False
            )
        except Exception:  # noqa: BLE001 - older mcp SDKs lack this option
            pass
    updates["streamable_http_path"] = path
    updates["stateless_http"] = stateless_http
    if original_settings is not None and callable(
        getattr(original_settings, "model_copy", None)
    ):
        server.settings = original_settings.model_copy(update=updates)
    else:  # pragma: no cover - minimal fake servers in tests
        for key, value in updates.items():
            with contextlib.suppress(Exception):
                setattr(server.settings, key, value)
    try:
        app = server.streamable_http_app()
    finally:
        if original_settings is not None:
            server.settings = original_settings
    resolved_verifier = verifier
    resolved_required = required
    resolved_anonymous = allow_anonymous
    if isinstance(auth, McpAuthMiddleware):
        resolved_verifier = auth.verifier
        resolved_required = auth.required
        resolved_anonymous = auth.allow_anonymous
    elif callable(auth):
        resolved_verifier = auth
    should_wrap = (
        auth is not None or verifier is not None or not required or allow_anonymous
    )
    if should_wrap:
        return McpAuthMiddleware(
            app,
            verifier=resolved_verifier,
            required=resolved_required,
            allow_anonymous=resolved_anonymous,
        )
    return app


__all__ = [
    "McpAuthMiddleware",
    "build_mcp_http_app",
    "create_mcp_server",
    "current_mcp_claims",
    "current_mcp_principal",
    "current_mcp_token",
]
