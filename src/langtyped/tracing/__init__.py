"""Local-first tracing: SQLite TraceStore, Tracer, spans and dashboard."""

from __future__ import annotations

from .callbacks import TracerCallbackHandler
from .columns import TraceColumn
from .dashboard import serve_dashboard
from .integrations import (
    TracedEmbeddings,
    TracedIndex,
    TracedVectorStore,
    traced,
)
from .otlp import build_otlp_payload, export_otlp
from .postgres import PostgresTraceStore
from .pricing import ModelPrice, Pricing, attach_cost
from .redact import (
    DEFAULT_KEY_PATTERN,
    DEFAULT_VALUE_PATTERNS,
    Redactor,
    redact_text_value,
    redact_value,
)
from .serialize import dumps_payload, format_error, to_jsonable
from .store import TraceStore, is_trace_store, open_trace_store
from .tracer import (
    ActiveTrace,
    SpanHandle,
    TracedGraph,
    Tracer,
    current_trace,
    current_trace_id,
    span,
    trace_graph,
)

__all__ = [
    "ActiveTrace",
    "DEFAULT_KEY_PATTERN",
    "DEFAULT_VALUE_PATTERNS",
    "ModelPrice",
    "PostgresTraceStore",
    "Pricing",
    "Redactor",
    "SpanHandle",
    "TraceColumn",
    "TraceStore",
    "TracedEmbeddings",
    "TracedGraph",
    "TracedIndex",
    "TracedVectorStore",
    "Tracer",
    "TracerCallbackHandler",
    "attach_cost",
    "build_otlp_payload",
    "current_trace",
    "current_trace_id",
    "dumps_payload",
    "export_otlp",
    "format_error",
    "is_trace_store",
    "open_trace_store",
    "redact_text_value",
    "redact_value",
    "serve_dashboard",
    "span",
    "to_jsonable",
    "trace_graph",
    "traced",
]
