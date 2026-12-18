"""OTLP/HTTP JSON export for local TraceStore traces (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from .serialize import to_jsonable
from .store import TraceStore


def _scope_version(version: str | None) -> str:
    if version is not None:
        return version
    try:
        from .. import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return "0"


def _timestamp_ns(value: Any, *, fallback: float | None = None) -> str:
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return str(int(parsed.timestamp() * 1_000_000_000))
        except ValueError:
            pass
    moment = time.time() if fallback is None else fallback
    return str(int(moment * 1_000_000_000))


def _attribute(key: str, value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    if isinstance(value, str):
        return {"key": key, "value": {"stringValue": value}}
    return {
        "key": key,
        "value": {
            "stringValue": json.dumps(
                to_jsonable(value), ensure_ascii=False, default=str
            )
        },
    }


def _attributes(items: Iterable[tuple[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for key, value in items:
        attr = _attribute(key, value)
        if attr is not None:
            result.append(attr)
    return result


def _status_code(status: str | None, error: Any) -> dict[str, Any]:
    if status == "error":
        result: dict[str, Any] = {"code": "STATUS_CODE_ERROR"}
        if error:
            result["message"] = str(error)
        return result
    if status == "success":
        return {"code": "STATUS_CODE_OK"}
    result = {"code": "STATUS_CODE_UNSET"}
    if error:
        result["message"] = str(error)
    return result


def _normalize_trace_id(raw: Any) -> str:
    text = str(raw).lower().replace("-", "")
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdef")
    if len(cleaned) < 32:
        cleaned = hashlib.sha256(str(raw).encode("utf-8")).hexdigest()
    return cleaned[:32]


def _span_id(raw: Any, fallback: str) -> str:
    text = str(raw)
    if not text:
        text = fallback
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _trace_spans(
    trace: Mapping[str, Any],
    *,
    trace_id: str,
    root_span_id: str,
) -> list[dict[str, Any]]:
    started = _timestamp_ns(trace.get("started_at"))
    finished = _timestamp_ns(
        trace.get("finished_at"),
        fallback=float(started) / 1_000_000_000,
    )
    trace_attrs = _attributes(
        [
            ("fast_assistant.trace.id", str(trace.get("id", ""))),
            ("fast_assistant.status", trace.get("status")),
            ("fast_assistant.thread_id", trace.get("thread_id")),
            ("fast_assistant.run_id", trace.get("run_id")),
            ("fast_assistant.input", trace.get("input")),
            ("fast_assistant.output", trace.get("output")),
        ]
    )
    metadata = trace.get("metadata")
    if isinstance(metadata, Mapping):
        for key, value in metadata.items():
            attr = _attribute(f"fast_assistant.metadata.{key}", value)
            if attr is not None:
                trace_attrs.append(attr)
    spans: list[dict[str, Any]] = [
        {
            "traceId": trace_id,
            "spanId": root_span_id,
            "name": str(trace.get("name", "trace")),
            "kind": 1,
            "startTimeUnixNano": started,
            "endTimeUnixNano": finished,
            "attributes": trace_attrs,
            "status": _status_code(trace.get("status"), trace.get("error")),
        }
    ]
    child_spans = trace.get("spans") or []
    id_map: dict[str, str] = {}
    for item in child_spans:
        if isinstance(item, Mapping):
            original = str(item.get("id", ""))
            if original:
                id_map[original] = _span_id(original, root_span_id)
    for item in child_spans:
        if not isinstance(item, Mapping):
            continue
        original_id = str(item.get("id", ""))
        otlp_span_id = id_map.get(
            original_id, _span_id(original_id, f"{trace_id}:{item.get('name', '')}")
        )
        parent_original = item.get("parent_id")
        parent_id = (
            id_map.get(str(parent_original))
            if parent_original is not None
            else root_span_id
        ) or root_span_id
        span_attrs: list[tuple[str, Any]] = [
            ("fast_assistant.kind", item.get("kind")),
            ("fast_assistant.status", item.get("status")),
            ("fast_assistant.input", item.get("input")),
            ("fast_assistant.output", item.get("output")),
        ]
        span_meta = item.get("metadata")
        if isinstance(span_meta, Mapping):
            if span_meta.get("model"):
                span_attrs.append(("gen_ai.request.model", str(span_meta["model"])))
            usage = span_meta.get("token_usage")
            if isinstance(usage, Mapping):
                prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
                completion = usage.get("completion_tokens", usage.get("output_tokens"))
                total = usage.get("total_tokens")
                if prompt is not None:
                    span_attrs.append(("gen_ai.usage.input_tokens", int(float(prompt))))
                if completion is not None:
                    span_attrs.append(
                        ("gen_ai.usage.output_tokens", int(float(completion)))
                    )
                if total is not None:
                    span_attrs.append(("gen_ai.usage.total_tokens", int(float(total))))
            if span_meta.get("cost_usd") is not None:
                span_attrs.append(
                    ("fast_assistant.cost_usd", float(span_meta["cost_usd"]))
                )
            for key, value in span_meta.items():
                if key in ("model", "token_usage", "cost_usd"):
                    continue
                span_attrs.append((f"fast_assistant.metadata.{key}", value))
        span_started = _timestamp_ns(
            item.get("started_at"), fallback=float(started) / 1e9
        )
        span_finished = _timestamp_ns(
            item.get("finished_at"), fallback=float(span_started) / 1e9
        )
        span_payload: dict[str, Any] = {
            "traceId": trace_id,
            "spanId": otlp_span_id,
            "parentSpanId": parent_id,
            "name": str(item.get("name", "span")),
            "kind": 1,
            "startTimeUnixNano": span_started,
            "endTimeUnixNano": span_finished,
            "attributes": _attributes(span_attrs),
        }
        if item.get("status") == "error":
            span_payload["status"] = _status_code("error", item.get("error"))
        elif item.get("status") == "success":
            span_payload["status"] = _status_code("success", None)
        spans.append(span_payload)
    return spans


def build_otlp_payload(
    traces: Iterable[Mapping[str, Any]],
    *,
    service_name: str = "fast_assistant",
    scope_name: str = "fast_assistant",
    scope_version: str | None = None,
) -> dict[str, Any]:
    """Build an OTLP/HTTP JSON ``ExportTraceServiceRequest`` payload."""
    all_spans: list[dict[str, Any]] = []
    for trace in traces:
        trace_id = _normalize_trace_id(trace.get("id", ""))
        root_id = _span_id(f"root:{trace_id}", trace_id[:16])
        all_spans.extend(_trace_spans(trace, trace_id=trace_id, root_span_id=root_id))
    resource = {
        "attributes": _attributes(
            [
                ("service.name", service_name),
                ("telemetry.sdk.name", "fast_assistant"),
                (
                    "telemetry.sdk.version",
                    _scope_version(scope_version),
                ),
            ]
        )
    }
    scope = {"name": scope_name, "version": _scope_version(scope_version)}
    return {
        "resourceSpans": [
            {
                "resource": resource,
                "scopeSpans": [{"scope": scope, "spans": all_spans}],
            }
        ]
    }


def export_otlp(
    store: TraceStore | str | Path,
    endpoint: str,
    *,
    trace_id: str | None = None,
    limit: int = 1000,
    headers: Mapping[str, str] | None = None,
    timeout: float = 5.0,
    service_name: str = "fast_assistant",
) -> dict[str, Any]:
    """POST stored traces to an OTLP/HTTP JSON endpoint (``.../v1/traces``)."""
    if isinstance(store, TraceStore):
        trace_store = store
        owns_store = False
    else:
        trace_store = TraceStore(store)
        owns_store = True
    try:
        traces: list[dict[str, Any]] = []
        if trace_id is not None:
            trace = trace_store.get_trace(trace_id)
            if trace is None:
                raise KeyError(f"trace {trace_id!r} not found")
            traces.append(trace)
        else:
            for summary in trace_store.list_traces(limit=limit):
                trace = trace_store.get_trace(str(summary["id"]))
                if trace is not None:
                    traces.append(trace)
    finally:
        if owns_store:
            trace_store.close()
    payload = build_otlp_payload(traces, service_name=service_name)
    request_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if headers:
        request_headers.update(headers)
    request = Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:  # noqa: S310
        response.read()
    return payload


__all__ = ["build_otlp_payload", "export_otlp"]
