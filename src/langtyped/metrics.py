"""Lightweight dependency-free Prometheus metrics for langtyped services."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any, TypeVar


def _labels_key(
    labelnames: Sequence[str], labels: Mapping[str, Any]
) -> tuple[str, ...]:
    unknown = set(labels) - set(labelnames)
    if unknown:
        raise ValueError(f"unknown metric label(s): {sorted(unknown)}")
    return tuple(str(labels.get(name, "")) for name in labelnames)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labelnames: Sequence[str], values: Sequence[str]) -> str:
    if not labelnames:
        return ""
    body = ",".join(
        f'{name}="{_escape(value)}"'
        for name, value in zip(labelnames, values, strict=False)
    )
    return "{" + body + "}"


def _fmt(value: float) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() else repr(number)


def _render_histogram_rows(
    name: str,
    labelnames: Sequence[str],
    key: Sequence[str],
    buckets: Sequence[float],
    counts: Sequence[int],
    total: int,
    total_sum: float,
    *,
    extra_labels: Mapping[str, str] | None = None,
) -> list[str]:
    rows: list[str] = []
    base = dict(extra_labels or {})
    if labelnames:
        base = {**dict(zip(labelnames, key, strict=False)), **base}
    for bucket, count in zip(buckets, counts, strict=False):
        labels = {**base, "le": _fmt(bucket)}
        suffix = (
            "{"
            + ",".join(
                f'{label}="{_escape(str(value))}"'
                for label, value in sorted(labels.items())
            )
            + "}"
        )
        rows.append(f"{name}_bucket{suffix} {count}")
    inf_labels = {**base, "le": "+Inf"}
    suffix = (
        "{"
        + ",".join(
            f'{label}="{_escape(str(value))}"'
            for label, value in sorted(inf_labels.items())
        )
        + "}"
    )
    rows.append(f"{name}_bucket{suffix} {total}")
    if labelnames:
        base_suffix = _format_labels(labelnames, key)
    elif base:
        base_suffix = (
            "{"
            + ",".join(
                f'{label}="{_escape(str(value))}"'
                for label, value in sorted(base.items())
            )
            + "}"
        )
    else:
        base_suffix = ""
    rows.append(f"{name}_sum{base_suffix} {_fmt(total_sum)}")
    rows.append(f"{name}_count{base_suffix} {total}")
    return rows


class Counter:
    def __init__(
        self, name: str, help_text: str = "", *, labelnames: Sequence[str] = ()
    ) -> None:
        self.name = name
        self.help = help_text
        self.labelnames = tuple(labelnames)
        self._lock = threading.RLock()
        self._values: dict[tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = _labels_key(self.labelnames, labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + float(amount)

    def value(self, **labels: Any) -> float:
        key = _labels_key(self.labelnames, labels)
        with self._lock:
            return self._values.get(key, 0.0)


class Gauge:
    def __init__(
        self, name: str, help_text: str = "", *, labelnames: Sequence[str] = ()
    ) -> None:
        self.name = name
        self.help = help_text
        self.labelnames = tuple(labelnames)
        self._lock = threading.RLock()
        self._values: dict[tuple[str, ...], float] = {}

    def set(self, value: float, **labels: Any) -> None:
        key = _labels_key(self.labelnames, labels)
        with self._lock:
            self._values[key] = float(value)

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = _labels_key(self.labelnames, labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + float(amount)

    def value(self, **labels: Any) -> float:
        key = _labels_key(self.labelnames, labels)
        with self._lock:
            return self._values.get(key, 0.0)


class Histogram:
    DEFAULT_BUCKETS = (
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0,
        10.0,
        30.0,
        60.0,
    )

    def __init__(
        self,
        name: str,
        help_text: str = "",
        *,
        labelnames: Sequence[str] = (),
        buckets: Sequence[float] | None = None,
    ) -> None:
        self.name = name
        self.help = help_text
        self.labelnames = tuple(labelnames)
        self.buckets = tuple(
            sorted(float(b) for b in (buckets or self.DEFAULT_BUCKETS))
        )
        self._lock = threading.RLock()
        self._counts: dict[tuple[str, ...], list[int]] = {}
        self._sums: dict[tuple[str, ...], float] = {}
        self._totals: dict[tuple[str, ...], int] = {}

    def observe(self, value: float, **labels: Any) -> None:
        key = _labels_key(self.labelnames, labels)
        observed = float(value)
        with self._lock:
            counts = self._counts.setdefault(key, [0] * len(self.buckets))
            for index, bucket in enumerate(self.buckets):
                if observed <= bucket:
                    counts[index] += 1
            self._sums[key] = self._sums.get(key, 0.0) + observed
            self._totals[key] = self._totals.get(key, 0) + 1

    def count(self, **labels: Any) -> int:
        key = _labels_key(self.labelnames, labels)
        with self._lock:
            return self._totals.get(key, 0)

    def sum(self, **labels: Any) -> float:
        key = _labels_key(self.labelnames, labels)
        with self._lock:
            return self._sums.get(key, 0.0)


_MetricT = TypeVar("_MetricT", Counter, Gauge, Histogram)


class Metrics:
    """Small in-process metrics registry with Prometheus text exposition."""

    def __init__(self, *, prefix: str = "langtyped") -> None:
        self.prefix = prefix.strip("_")
        self._lock = threading.RLock()
        self._metrics: dict[str, Counter | Gauge | Histogram] = {}
        self._dynamic_counters: dict[
            tuple[str, tuple[tuple[str, str], ...]], float
        ] = {}
        self._dynamic_histograms: dict[
            tuple[str, tuple[tuple[str, str], ...]], Histogram
        ] = {}

    def _name(self, name: str) -> str:
        clean = name.strip("_")
        if not clean:
            raise ValueError("metric name must not be empty")
        return f"{self.prefix}_{clean}" if self.prefix else clean

    def _register(self, metric: _MetricT, *, force: bool = False) -> _MetricT:
        with self._lock:
            existing = self._metrics.get(metric.name)
            if existing is not None and not force:
                if type(existing) is not type(metric):
                    raise ValueError(
                        f"metric {metric.name!r} already registered as "
                        f"{type(existing).__name__}"
                    )
                return existing
            self._metrics[metric.name] = metric
            return metric

    def counter(
        self, name: str, help_text: str = "", *, labelnames: Sequence[str] = ()
    ) -> Counter:
        metric = Counter(self._name(name), help_text, labelnames=labelnames)
        return self._register(metric)

    def gauge(
        self, name: str, help_text: str = "", *, labelnames: Sequence[str] = ()
    ) -> Gauge:
        metric = Gauge(self._name(name), help_text, labelnames=labelnames)
        return self._register(metric)

    def histogram(
        self,
        name: str,
        help_text: str = "",
        *,
        labelnames: Sequence[str] = (),
        buckets: Sequence[float] | None = None,
    ) -> Histogram:
        metric = Histogram(
            self._name(name),
            help_text,
            labelnames=labelnames,
            buckets=buckets,
        )
        return self._register(metric)

    def _dynamic_name(self, name: str) -> str:
        if not self.prefix or name.startswith(f"{self.prefix}_"):
            return name
        return f"{self.prefix}_{name}"

    def increment(self, name: str, value: float = 1.0, **labels: Any) -> None:
        """Dynamic counter increment (reactifact-compatible convenience API)."""
        name = self._dynamic_name(name)
        key = (name, tuple(sorted((str(k), str(v)) for k, v in labels.items())))
        with self._lock:
            self._dynamic_counters[key] = self._dynamic_counters.get(key, 0.0) + float(
                value
            )

    def observe(self, name: str, value: float, **labels: Any) -> None:
        """Dynamic histogram observation (reactifact-compatible convenience API)."""
        name = self._dynamic_name(name)
        key = (name, tuple(sorted((str(k), str(v)) for k, v in labels.items())))
        with self._lock:
            histogram = self._dynamic_histograms.get(key)
            if histogram is None:
                histogram = Histogram(name, buckets=Histogram.DEFAULT_BUCKETS)
                self._dynamic_histograms[key] = histogram
        histogram.observe(value)

    def render(self) -> str:
        """Alias for :meth:`render_prometheus`."""
        return self.render_prometheus()

    def reset(self) -> None:
        with self._lock:
            self._dynamic_counters.clear()
            self._dynamic_histograms.clear()
            for metric in self._metrics.values():
                if isinstance(metric, Histogram):
                    metric._counts.clear()
                    metric._sums.clear()
                    metric._totals.clear()
                else:
                    metric._values.clear()

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            metrics = list(self._metrics.values())
            dynamic_counters = dict(self._dynamic_counters)
            dynamic_histograms = dict(self._dynamic_histograms)
        for metric in metrics:
            if metric.help:
                lines.append(f"# HELP {metric.name} {metric.help}")
            lines.append(f"# TYPE {metric.name} {type(metric).__name__.lower()}")
            if isinstance(metric, Histogram):
                with metric._lock:
                    keys = sorted(
                        set(metric._counts) | set(metric._totals) | set(metric._sums)
                    )
                for key in keys:
                    lines.extend(
                        _render_histogram_rows(
                            metric.name,
                            metric.labelnames,
                            key,
                            metric.buckets,
                            metric._counts.get(key, [0] * len(metric.buckets)),
                            metric._totals.get(key, 0),
                            metric._sums.get(key, 0.0),
                        )
                    )
            else:
                with metric._lock:
                    values = dict(metric._values)
                for key, value in sorted(values.items()):
                    suffix = _format_labels(metric.labelnames, key)
                    lines.append(f"{metric.name}{suffix} {_fmt(value)}")
        existing_names = set(self._metrics)
        dynamic_names = sorted(
            {name for name, _ in dynamic_counters}
            | {name for name, _ in dynamic_histograms}
        )
        for name in dynamic_names:
            if name in existing_names:
                continue
            hist_rows = sorted(
                (labels, hist)
                for (metric_name, labels), hist in dynamic_histograms.items()
                if metric_name == name
            )
            counter_rows = sorted(
                (labels, value)
                for (metric_name, labels), value in dynamic_counters.items()
                if metric_name == name
            )
            if hist_rows:
                lines.append(f"# TYPE {name} histogram")
                for labels, hist in hist_rows:
                    lines.extend(
                        _render_histogram_rows(
                            name,
                            (),
                            (),
                            hist.buckets,
                            hist._counts.get((), [0] * len(hist.buckets)),
                            hist._totals.get((), 0),
                            hist._sums.get((), 0.0),
                            extra_labels=dict(labels),
                        )
                    )
            if counter_rows:
                if not hist_rows:
                    lines.append(f"# TYPE {name} counter")
                for labels, value in counter_rows:
                    suffix = (
                        "{"
                        + ",".join(f'{key}="{_escape(value)}"' for key, value in labels)
                        + "}"
                        if labels
                        else ""
                    )
                    lines.append(f"{name}{suffix} {_fmt(value)}")
        return "\n".join(lines) + ("\n" if lines else "")

    def snapshot(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        with self._lock:
            metrics = list(self._metrics.values())
        for metric in metrics:
            if isinstance(metric, Histogram):
                with metric._lock:
                    keys = sorted(
                        set(metric._counts) | set(metric._totals) | set(metric._sums)
                    )
                result[metric.name] = {
                    ",".join(
                        f"{k}={v}" for k, v in zip(metric.labelnames, key, strict=False)
                    ): {
                        "count": metric._totals.get(key, 0),
                        "sum": metric._sums.get(key, 0.0),
                        "buckets": dict(
                            zip(
                                [str(b) for b in metric.buckets] + ["+Inf"],
                                [
                                    *(
                                        metric._counts.get(
                                            key, [0] * len(metric.buckets)
                                        )
                                    ),
                                    metric._totals.get(key, 0),
                                ],
                                strict=False,
                            )
                        ),
                    }
                    for key in keys
                }
            else:
                with metric._lock:
                    values = dict(metric._values)
                result[metric.name] = {
                    ",".join(
                        f"{k}={v}" for k, v in zip(metric.labelnames, key, strict=False)
                    ): value
                    for key, value in values.items()
                }
        with self._lock:
            dynamic_counters = dict(self._dynamic_counters)
            dynamic_histograms = dict(self._dynamic_histograms)
        for (name, labels), value in dynamic_counters.items():
            key_text = ",".join(f"{k}={v}" for k, v in labels)
            result.setdefault(name, {})[key_text] = value
        for (name, labels), hist in dynamic_histograms.items():
            key_text = ",".join(f"{k}={v}" for k, v in labels)
            result.setdefault(name, {})[key_text] = {
                "count": hist._totals.get((), 0),
                "sum": hist._sums.get((), 0.0),
                "buckets": dict(
                    zip(
                        [str(b) for b in hist.buckets] + ["+Inf"],
                        [
                            *hist._counts.get((), [0] * len(hist.buckets)),
                            hist._totals.get((), 0),
                        ],
                        strict=False,
                    )
                ),
            }
        return result


class MetricsTracer:
    """Observational tracer hook folding finished traces into ``Metrics``.

    Can be passed to :class:`langtyped.tracing.CompositeTracer`; it receives
    finished trace details via ``record_trace(detail)`` (also aliased as
    ``on_trace``) and records run/span counters and durations.
    """

    def __init__(self, metrics: Metrics) -> None:
        self.metrics = metrics
        self.traces = metrics.counter(
            "traces_total", "Total traces recorded", labelnames=("name", "status")
        )
        self.trace_duration = metrics.histogram(
            "trace_duration_seconds",
            "Trace duration in seconds",
            labelnames=("name", "status"),
        )
        self.spans = metrics.counter(
            "spans_total", "Total spans recorded", labelnames=("kind", "status")
        )
        self.span_duration = metrics.histogram(
            "span_duration_seconds",
            "Span duration in seconds",
            labelnames=("kind", "name"),
        )
        self.tool_calls = metrics.counter(
            "tool_calls_total", "Tool calls", labelnames=("tool", "status")
        )
        self.llm_calls = metrics.counter(
            "llm_calls_total", "LLM calls", labelnames=("model",)
        )
        self.llm_tokens = metrics.counter(
            "llm_tokens_total", "LLM tokens", labelnames=("model", "kind")
        )
        self.llm_cost = metrics.counter(
            "llm_cost_total", "LLM cost", labelnames=("model",)
        )
        self.llm_errors = metrics.counter(
            "llm_errors_total", "LLM calls that failed", labelnames=("model",)
        )
        self.tool_errors = metrics.counter(
            "tool_errors_total", "Tool calls that failed", labelnames=("tool",)
        )

    def record_trace(self, detail: Mapping[str, Any]) -> None:
        name = str(detail.get("name") or "unknown")
        status = str(detail.get("status") or "success")
        self.traces.inc(name=name, status=status)
        duration_ms = float(detail.get("duration_ms") or 0.0)
        self.trace_duration.observe(duration_ms / 1000.0, name=name, status=status)
        for span in detail.get("spans") or ():
            if not isinstance(span, Mapping):
                continue
            kind = str(span.get("kind") or "unknown")
            span_status = str(span.get("status") or "success")
            span_name = str(span.get("name") or "unknown")
            span_ms = float(span.get("duration_ms") or 0.0)
            self.spans.inc(kind=kind, status=span_status)
            self.span_duration.observe(span_ms / 1000.0, kind=kind, name=span_name)
            metadata = span.get("metadata")
            meta = metadata if isinstance(metadata, Mapping) else {}
            if kind == "tool":
                self.tool_calls.inc(tool=span_name, status=span_status)
                if span_status == "error":
                    self.tool_errors.inc(tool=span_name)
            elif kind == "llm":
                model = str(meta.get("model") or span_name)
                self.llm_calls.inc(model=model)
                if span_status == "error":
                    self.llm_errors.inc(model=model)
                usage_raw = meta.get("token_usage")
                usage = usage_raw if isinstance(usage_raw, Mapping) else {}
                prompt = (
                    usage.get("prompt_tokens")
                    if usage.get("prompt_tokens") is not None
                    else usage.get("input_tokens")
                )
                completion = (
                    usage.get("completion_tokens")
                    if usage.get("completion_tokens") is not None
                    else usage.get("output_tokens")
                )
                total = usage.get("total_tokens")
                if prompt is not None:
                    self.llm_tokens.inc(
                        amount=float(prompt), model=model, kind="prompt"
                    )
                if completion is not None:
                    self.llm_tokens.inc(
                        amount=float(completion), model=model, kind="completion"
                    )
                if prompt is None and completion is None and total is not None:
                    self.llm_tokens.inc(amount=float(total), model=model, kind="total")
                cost = meta.get("cost_usd")
                if isinstance(cost, (int, float)):
                    self.llm_cost.inc(amount=float(cost), model=model)

    # Alias used by generic tracer observers.
    on_trace = record_trace


def create_metrics_router(metrics: Metrics, *, path: str = "/metrics") -> Any:
    """Return a FastAPI router exposing Prometheus text at ``path``."""
    from ._extras import require_extra

    require_extra("metrics.create_metrics_router", "fastapi", "web")
    from fastapi import APIRouter
    from fastapi.responses import PlainTextResponse

    router = APIRouter(tags=["Metrics"])

    @router.get(path, include_in_schema=False)
    def metrics_endpoint() -> Any:
        return PlainTextResponse(
            metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return router


__all__ = [
    "Counter",
    "Gauge",
    "Histogram",
    "Metrics",
    "MetricsTracer",
    "create_metrics_router",
]
