"""Standalone tracing for MCP server tool calls.

One trace per ``tools/call`` with a tool span and a typed ``McpToolCall``
artifact in span metadata, compatible with ``TraceColumn(type=McpToolCall,
agent="mcp", field="tool", direction="write")``. Tracing is observational: a
broken tracer/redactor never fails the tool call.
"""

from __future__ import annotations

import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from ..tracing.redact import Redactor
from ..tracing.serialize import to_jsonable

logger = logging.getLogger(__name__)

_DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
    "token",
    "secret",
    "password",
    "authorization",
    "cookie",
    "api_key",
    "apikey",
)


@dataclass(frozen=True)
class McpToolOutput:
    """Small result view passed to error classifiers/recording hooks."""

    text: str = ""
    data: Any = None
    error: str | None = None


class McpToolCall(BaseModel):
    """Typed trace artifact for one MCP ``tools/call`` invocation."""

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_preview: str = ""
    is_error: bool = False
    error: str | None = None
    duration_ms: float = 0.0


@dataclass(frozen=True)
class MCPRequestInfo:
    """Best-effort MCP protocol metadata for one ``tools/call``."""

    tool: str = ""
    request_id: str = ""
    transport: str = ""
    protocol_version: str = ""
    client_name: str = ""
    client_version: str = ""
    session_id: str = ""

    def to_metadata(self) -> dict[str, str]:
        values = {
            "mcp_tool": self.tool,
            "mcp_request_id": self.request_id,
            "mcp_transport": self.transport,
            "mcp_protocol_version": self.protocol_version,
            "mcp_client_name": self.client_name,
            "mcp_client_version": self.client_version,
            "mcp_session_id": self.session_id,
        }
        return {key: value for key, value in values.items() if value}


@dataclass(frozen=True)
class MCPTraceContext:
    """Per-call trace scope/session identity for an MCP invocation."""

    scope: str = ""
    session_id: str = ""
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MCPTraceConfig:
    """Policy for tracing MCP tool calls.

    ``tracer`` may be a configured :class:`~langtyped.tracing.Tracer` /
    ``CompositeTracer`` or a zero-argument provider resolved per call. ``None``
    or a provider returning ``None`` disables tracing. ``context`` may be a
    value, a zero-arg callable or a callable accepting :class:`MCPRequestInfo`.
    """

    tracer: Any = None
    context: Any = None
    record_arguments: bool = False
    record_output: bool = True
    redactor: Redactor | None = None
    sensitive_keys: tuple[str, ...] = _DEFAULT_SENSITIVE_KEYS
    max_data_chars: int | None = None
    classify_error: Callable[[Any], str | None] | None = None


def classify_mcp_error(output: Any) -> str | None:
    """Default classifier: treat JSON ``{\"error\": ...}`` payloads as errors."""
    if isinstance(output, McpToolOutput):
        if output.error:
            return str(output.error)
        text = output.text
    elif isinstance(output, Mapping):
        error = output.get("error")
        return str(error) if error else None
    else:
        text = str(output or "")
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return None
    if isinstance(payload, Mapping) and payload.get("error"):
        return str(payload["error"])
    return None


def mcp_columns() -> list[Any]:
    """Default trace-table columns for server-side MCP calls."""
    from ..tracing.columns import TraceColumn

    return [
        TraceColumn(
            label="MCP tool",
            field="tool",
            agent="mcp",
            type=McpToolCall,
            direction="write",
            scope="run",
        )
    ]


def _clip_text(value: str, limit: int | None) -> str:
    if limit is None or len(value) <= limit:
        return value
    if limit <= 0:
        return ""
    return value[: max(0, limit - 1)].rstrip() + "…"


def _redact_text(value: str, redactor: Redactor | None) -> str:
    if redactor is None:
        return value
    try:
        return redactor.redact_text(value)
    except Exception:  # noqa: BLE001 - tracing best-effort
        logger.warning("MCP trace redactor failed", exc_info=True)
        return "[redacted]"


def _is_sensitive_key(key: str, sensitive_keys: Sequence[str]) -> bool:
    lowered = key.lower()
    return any(part.lower() in lowered for part in sensitive_keys)


def _sanitize_value(
    value: Any,
    *,
    max_string: int,
    sensitive_keys: Sequence[str],
    redactor: Redactor | None,
) -> Any:
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            sanitized[name] = (
                "[redacted]"
                if _is_sensitive_key(name, sensitive_keys)
                else _sanitize_value(
                    item,
                    max_string=max_string,
                    sensitive_keys=sensitive_keys,
                    redactor=redactor,
                )
            )
        return sanitized
    if isinstance(value, (list, tuple)):
        return [
            _sanitize_value(
                item,
                max_string=max_string,
                sensitive_keys=sensitive_keys,
                redactor=redactor,
            )
            for item in value
        ]
    if isinstance(value, str):
        return _clip_text(_redact_text(value, redactor), max_string)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _clip_text(_redact_text(str(value), redactor), max_string)


def _sanitize_arguments(
    arguments: Mapping[str, Any],
    *,
    max_chars: int | None,
    sensitive_keys: Sequence[str],
    redactor: Redactor | None,
) -> dict[str, Any]:
    max_string = 1000 if max_chars is None else max(64, min(1000, max_chars // 2))
    safe = _sanitize_value(
        dict(arguments or {}),
        max_string=max_string,
        sensitive_keys=sensitive_keys,
        redactor=redactor,
    )
    if not isinstance(safe, dict):
        safe = {"value": safe}
    encoded = json.dumps(safe, ensure_ascii=False, default=str)
    if max_chars is not None and len(encoded) > max_chars:
        return {"_truncated": _clip_text(encoded, max(0, max_chars // 2))}
    return safe


def _output_view(result: Any, caught: BaseException | None) -> McpToolOutput:
    if caught is not None:
        return McpToolOutput(error=f"{type(caught).__name__}: {caught}")
    if isinstance(result, McpToolOutput):
        return result
    if isinstance(result, str):
        return McpToolOutput(text=result)
    if isinstance(result, Mapping):
        return McpToolOutput(
            text=json.dumps(to_jsonable(result), ensure_ascii=False, default=str),
            data=dict(result),
        )
    if isinstance(result, BaseModel):
        payload = result.model_dump(mode="json")
        return McpToolOutput(
            text=json.dumps(payload, ensure_ascii=False, default=str),
            data=payload,
        )
    try:
        text = json.dumps(to_jsonable(result), ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        text = str(result)
    return McpToolOutput(text=text, data=result)


def _resolve_context(
    config: MCPTraceConfig, request_info: MCPRequestInfo
) -> MCPTraceContext:
    context: Any = config.context
    if context is None:
        return MCPTraceContext()
    if isinstance(context, MCPTraceContext):
        return context
    if not callable(context):
        return MCPTraceContext()
    try:
        signature = inspect.signature(context)
        parameters = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        if parameters:
            first = parameters[0]
            if first.kind is inspect.Parameter.KEYWORD_ONLY:
                resolved = context(**{first.name: request_info})
            else:
                resolved = context(request_info)
        else:
            resolved = context()
    except Exception:  # noqa: BLE001 - context lookup is trace-only
        logger.warning("MCP trace context lookup failed", exc_info=True)
        return MCPTraceContext()
    return resolved if isinstance(resolved, MCPTraceContext) else MCPTraceContext()


def _resolve_tracer(config: MCPTraceConfig) -> Any:
    candidate = config.tracer
    if callable(candidate) and not hasattr(candidate, "trace"):
        candidate = candidate()
    return candidate if candidate is not None and hasattr(candidate, "trace") else None


def _resolve_max_chars(config: MCPTraceConfig, tracer: Any) -> int | None:
    value: Any = config.max_data_chars
    if value is None:
        limits = getattr(tracer, "limits", None)
        value = getattr(limits, "max_data_chars", None) if limits is not None else None
    if value is None:
        return None
    return max(1, int(value))


def _fit_artifact(artifact: McpToolCall, max_chars: int | None) -> McpToolCall:
    if max_chars is None:
        return artifact
    # Leave room for span metadata/other keys when the whole metadata payload
    # shares the same storage cap.
    budget = max(80, max_chars - 200)
    encoded = artifact.model_dump_json()
    while len(encoded) > budget and artifact.result_preview:
        excess = len(encoded) - budget
        current = len(artifact.result_preview)
        new_len = max(0, current - max(1, excess) - 8)
        if new_len >= current:
            new_len = current - 1
        artifact = artifact.model_copy(
            update={"result_preview": artifact.result_preview[:new_len]}
        )
        encoded = artifact.model_dump_json()
    if len(encoded) > budget and artifact.arguments:
        artifact = artifact.model_copy(update={"arguments": {}})
        encoded = artifact.model_dump_json()
    while len(encoded) > budget and artifact.error:
        excess = len(encoded) - budget
        current = len(artifact.error)
        new_len = max(0, current - max(1, excess) - 8)
        if new_len >= current:
            new_len = current - 1
        artifact = artifact.model_copy(
            update={"error": artifact.error[:new_len] or None}
        )
        encoded = artifact.model_dump_json()
    return artifact


def _record_mcp_call(
    tracer: Any,
    config: MCPTraceConfig,
    *,
    tool_name: str,
    arguments: Mapping[str, Any],
    result: Any,
    caught: BaseException | None,
    duration_ms: float,
    request_info: MCPRequestInfo,
) -> None:
    max_chars = _resolve_max_chars(config, tracer)
    redactor = config.redactor or getattr(tracer, "redactor", None)
    output = _output_view(result, caught)
    classifier = config.classify_error or classify_mcp_error
    raw_error = output.error
    if raw_error is None and caught is None:
        try:
            raw_error = classifier(output)
        except Exception:  # noqa: BLE001 - classification is trace-only
            logger.warning("MCP trace error classifier failed", exc_info=True)
            raw_error = None
    error_text = (
        _clip_text(_redact_text(raw_error, redactor), 500)
        if raw_error is not None
        else None
    )
    is_error = error_text is not None
    safe_arguments = (
        _sanitize_arguments(
            arguments,
            max_chars=max_chars,
            sensitive_keys=config.sensitive_keys,
            redactor=redactor,
        )
        if config.record_arguments
        else {}
    )
    preview = (
        _clip_text(_redact_text(output.text, redactor), max_chars)
        if config.record_output
        else ""
    )
    artifact = _fit_artifact(
        McpToolCall(
            tool=tool_name,
            arguments=safe_arguments,
            result_preview=preview,
            is_error=is_error,
            error=error_text,
            duration_ms=round(duration_ms, 3),
        ),
        max_chars,
    )
    encoded = artifact.model_dump_json()
    context = _resolve_context(config, request_info)
    metadata: dict[str, Any] = {
        "channel": "mcp",
        "mcp_tool": tool_name,
        **{str(key): str(value) for key, value in context.metadata.items()},
        **request_info.to_metadata(),
    }
    if context.session_id:
        metadata["session_id"] = context.session_id
    trace_name = tool_name
    trace_input = safe_arguments if config.record_arguments else None
    with tracer.trace(
        trace_name,
        trace_input,
        metadata=metadata,
        scope=context.scope or None,
    ) as active:
        span_metadata: dict[str, Any] = {
            "channel": "mcp",
            "mcp_tool": tool_name,
            "step": "mcp",
            "writes": [
                {
                    "type": "McpToolCall",
                    "data_type": "McpToolCall",
                    "channel": "",
                    "collection": False,
                    "relation": "",
                    "op_type": "create",
                    "artifact_id": f"mcp-tool:{tool_name}",
                    "data": encoded,
                }
            ],
        }
        with _tool_span(
            "mcp",
            kind="tool",
            input=safe_arguments if config.record_arguments else None,
            metadata=span_metadata,
        ) as tool_span:
            tool_span.set_output(output.text if config.record_output else None)
            if is_error:
                tool_span.set_error(error_text or "error")
        if is_error:
            active.set_error(error_text or "error")
        elif config.record_output:
            active.set_output(preview)


class _spanned:
    """Local import wrapper for tracing.span (avoids import cycle at module load)."""

    def __init__(
        self,
        name: str,
        *,
        kind: str,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._args = (name, kind, input, metadata)
        self._ctx: Any = None

    def __enter__(self) -> Any:
        from ..tracing.tracer import span

        name, kind, input, metadata = self._args
        self._ctx = span(name, kind=kind, input=input, metadata=dict(metadata or {}))
        return self._ctx.__enter__()

    def __exit__(self, *exc_info: Any) -> Any:
        return self._ctx.__exit__(*exc_info)


def _tool_span(
    name: str,
    *,
    kind: str,
    input: Any = None,
    metadata: Mapping[str, Any] | None = None,
) -> _spanned:
    return _spanned(name, kind=kind, input=input, metadata=metadata)


async def _trace_tool_call(
    tool_name: str,
    arguments: Mapping[str, Any],
    operation: Callable[[], Awaitable[Any]],
    config: MCPTraceConfig,
    *,
    request_info: MCPRequestInfo | None = None,
) -> Any:
    try:
        tracer = _resolve_tracer(config)
    except Exception:  # noqa: BLE001 - tracing lookup is best-effort
        logger.warning("MCP tracer lookup failed", exc_info=True)
        tracer = None
    if tracer is None:
        return await operation()
    info = request_info or MCPRequestInfo(tool=tool_name)
    started = time.perf_counter()
    result: Any = None
    caught: BaseException | None = None
    try:
        result = await operation()
        return result
    except BaseException as exc:  # noqa: BLE001 - record then re-raise
        caught = exc
        raise
    finally:
        duration_ms = (time.perf_counter() - started) * 1000.0
        try:
            _record_mcp_call(
                tracer,
                config,
                tool_name=tool_name,
                arguments=arguments,
                result=result,
                caught=caught,
                duration_ms=duration_ms,
                request_info=info,
            )
        except Exception:  # noqa: BLE001 - tracing must never fail the tool
            logger.warning("MCP trace recording failed", exc_info=True)


def build_mcp_trace_config(
    tracer: Any = None,
    *,
    enabled: bool = True,
    context: Any = None,
    record_arguments: bool = True,
    record_output: bool = True,
    redactor: Redactor | None = None,
    sensitive_keys: Sequence[str] | None = None,
    max_data_chars: int | None = None,
    classify_error: Callable[[Any], str | None] | None = None,
    scope: str | None = None,
    session_id: str | None = None,
    metadata: Mapping[str, str] | None = None,
) -> MCPTraceConfig:
    """Convenience builder for :class:`MCPTraceConfig`.

    ``tracer`` may be a tracer, a zero-arg provider, or a settings-like object
    exposing ``mcp_trace_enabled``/``mcp_trace_max_data_chars``.
    """
    resolved = tracer
    if not enabled:
        return MCPTraceConfig(tracer=None)
    if (
        tracer is not None
        and not hasattr(tracer, "trace")
        and not callable(tracer)
        and hasattr(tracer, "mcp_trace_enabled")
    ):
        if not bool(tracer.mcp_trace_enabled):
            return MCPTraceConfig(tracer=None)
        if max_data_chars is None:
            value = getattr(tracer, "mcp_trace_max_data_chars", None)
            if isinstance(value, int):
                max_data_chars = value
        resolved = getattr(tracer, "tracer", None)
    resolved_context = context
    if resolved_context is None and (scope is not None or session_id is not None):
        resolved_context = MCPTraceContext(
            scope=scope or "",
            session_id=session_id or "",
            metadata=dict(metadata or {}),
        )
    return MCPTraceConfig(
        tracer=resolved,
        context=resolved_context,
        record_arguments=record_arguments,
        record_output=record_output,
        redactor=redactor,
        sensitive_keys=(
            tuple(sensitive_keys)
            if sensitive_keys is not None
            else _DEFAULT_SENSITIVE_KEYS
        ),
        max_data_chars=max_data_chars,
        classify_error=classify_error,
    )


__all__ = [
    "MCPRequestInfo",
    "MCPTraceConfig",
    "MCPTraceContext",
    "McpToolCall",
    "McpToolOutput",
    "build_mcp_trace_config",
    "classify_mcp_error",
    "mcp_columns",
]
