"""Eval case execution and graph/callable evaluation runners."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from ..tracing.serialize import format_error
from .cases import EvalCase, load_cases
from .gate import Gate, GateResult, check_gate
from .metrics import MetricFn, MetricResult, exact_match, normalize_metric_result
from .report import CaseResult, EvalReport, load_report

if TYPE_CHECKING:
    from .api import Dataset, DatasetEvalReport, Evaluator, SummaryRule


def extract_value(result: Any, selector: Any) -> Any:
    """Extract the evaluated output from graph state/result.

    ``selector`` can be ``None`` (result itself), a callable, a field name, or a
    type (model class). On mappings, a string field takes the last list item
    when the field is a list.
    """
    if selector is None:
        return result
    if callable(selector) and not isinstance(selector, type):
        return selector(result)
    if isinstance(selector, str):
        value = (
            result[selector]
            if isinstance(result, Mapping)
            else getattr(result, selector)
        )
        if isinstance(value, list):
            return value[-1] if value else None
        return value
    if isinstance(selector, type):
        if isinstance(result, selector):
            return result
        if isinstance(result, Mapping):
            matches = [
                value for value in result.values() if isinstance(value, selector)
            ]
            if len(matches) == 1:
                return matches[0]
            list_matches = [
                item
                for value in result.values()
                if isinstance(value, list)
                for item in value
                if isinstance(item, selector)
            ]
            if len(list_matches) == 1:
                return list_matches[0]
            if not matches and not list_matches:
                raise TypeError(
                    f"extract_value: no field of type {selector!r} in graph state"
                )
            raise TypeError(
                f"extract_value: several fields match {selector!r}; pass a field name"
            )
    raise TypeError(
        f"extract_value: unsupported selector {selector!r}; pass None, a callable, "
        "a channel/field name or a model type"
    )


def _case_list(cases: Sequence[EvalCase] | str | Path) -> list[EvalCase]:
    return load_cases(cases) if isinstance(cases, (str, Path)) else list(cases)


def _metric_map(metrics: Mapping[str, MetricFn] | None) -> dict[str, MetricFn]:
    if metrics is not None:
        return dict(metrics)
    return {"exact_match": exact_match()}


def _build_case_result(
    case: EvalCase,
    *,
    started: float,
    output: Any,
    error: str | None,
    trace_id: str | None,
    metric_results: dict[str, MetricResult],
) -> CaseResult:
    duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
    passed = error is None and all(result.passed for result in metric_results.values())
    return CaseResult(
        case_id=case.id,
        passed=passed,
        output=output,
        metrics=metric_results,
        duration_ms=duration_ms,
        error=error,
        trace_id=trace_id,
        metadata=dict(case.metadata),
    )


def _run_case_sync(
    case: EvalCase,
    *,
    run: Callable[[EvalCase], Any],
    extractor: Callable[[Any, EvalCase], Any],
    metric_fns: Mapping[str, MetricFn],
    trace_id_getter: Callable[[Any], str | None] | None,
) -> CaseResult:
    started = time.perf_counter()
    output: Any = None
    error: str | None = None
    trace_id: str | None = None
    metric_results: dict[str, MetricResult] = {}
    try:
        raw_result = run(case)
        if inspect.isawaitable(raw_result):
            close = getattr(raw_result, "close", None)
            if callable(close):
                close()
            raise TypeError("run() returned an awaitable; use evaluate_async()")
        if trace_id_getter is not None:
            try:
                trace_id = trace_id_getter(raw_result)
            except Exception:  # noqa: BLE001
                trace_id = None
        output = extractor(raw_result, case)
        if inspect.isawaitable(output):
            raise TypeError("extract() returned an awaitable; use evaluate_async()")
        for metric_name, metric_fn in metric_fns.items():
            raw_metric = metric_fn(case, output)
            if inspect.isawaitable(raw_metric):
                close = getattr(raw_metric, "close", None)
                if callable(close):
                    close()
                raise TypeError(
                    f"metric {metric_name!r} returned an awaitable; "
                    "use evaluate_async()"
                )
            metric_results[metric_name] = normalize_metric_result(
                metric_name, raw_metric
            )
    except Exception as exc:  # noqa: BLE001 - case errors are eval data
        error = format_error(exc)
    return _build_case_result(
        case,
        started=started,
        output=output,
        error=error,
        trace_id=trace_id,
        metric_results=metric_results,
    )


async def _run_case_async(
    case: EvalCase,
    *,
    run: Callable[[EvalCase], Any],
    extractor: Callable[[Any, EvalCase], Any],
    metric_fns: Mapping[str, MetricFn],
    trace_id_getter: Callable[[Any], str | None] | None,
) -> CaseResult:
    started = time.perf_counter()
    output: Any = None
    error: str | None = None
    trace_id: str | None = None
    metric_results: dict[str, MetricResult] = {}
    try:
        raw_result = run(case)
        if inspect.isawaitable(raw_result):
            raw_result = await raw_result
        if trace_id_getter is not None:
            try:
                trace_id = trace_id_getter(raw_result)
            except Exception:  # noqa: BLE001
                trace_id = None
        output = extractor(raw_result, case)
        if inspect.isawaitable(output):
            output = await output
        for metric_name, metric_fn in metric_fns.items():
            raw_metric = metric_fn(case, output)
            if inspect.isawaitable(raw_metric):
                raw_metric = await raw_metric
            metric_results[metric_name] = normalize_metric_result(
                metric_name, raw_metric
            )
    except Exception as exc:  # noqa: BLE001 - case errors are eval data
        error = format_error(exc)
    return _build_case_result(
        case,
        started=started,
        output=output,
        error=error,
        trace_id=trace_id,
        metric_results=metric_results,
    )


@overload
def evaluate(
    cases: Dataset,
    target: Callable[[Mapping[str, Any]], Any],
    evaluators: Mapping[str, Evaluator] | Sequence[Evaluator] | None = None,
    *,
    extract: Callable[[Any], Any] | None = None,
    summary: Sequence[SummaryRule] | None = None,
    name: str = "eval",
    **kwargs: Any,
) -> DatasetEvalReport: ...


@overload
def evaluate(
    cases: Sequence[EvalCase] | str | Path,
    *,
    run: Callable[[EvalCase], Any],
    metrics: Mapping[str, MetricFn] | None = None,
    extract: Callable[[Any, EvalCase], Any] | None = None,
    trace_id_getter: Callable[[Any], str | None] | None = None,
    max_workers: int | None = None,
    name: str = "eval",
    metadata: Mapping[str, Any] | None = None,
) -> EvalReport: ...


def evaluate(
    cases: Any,
    *args: Any,
    run: Callable[[EvalCase], Any] | None = None,
    metrics: Any = None,
    extract: Any = None,
    trace_id_getter: Callable[[Any], str | None] | None = None,
    max_workers: int | None = None,
    name: str = "eval",
    metadata: Mapping[str, Any] | None = None,
    target: Any = None,
    evaluators: Any = None,
    summary: Any = None,
    **kwargs: Any,
) -> Any:
    """Run cases synchronously; use ``max_workers`` for thread-parallel runs.

    Also accepts ``evaluate(dataset, target, evaluators, ...)`` (the dataset
    experiment API) when the first argument is a :class:`Dataset`; the classic
    case-based call with keyword ``run=`` is unchanged.
    """
    from .api import Dataset, evaluate_dataset

    if isinstance(cases, Dataset) or args:
        resolved_target = args[0] if args else target
        resolved_evaluators = (
            args[1]
            if len(args) > 1
            else evaluators
            if evaluators is not None
            else metrics
        )
        if resolved_target is None:
            raise TypeError("evaluate(dataset, target, evaluators) requires a target")
        return evaluate_dataset(
            cases,
            resolved_target,
            resolved_evaluators or {},
            extract=extract,
            summary=summary,
            max_concurrency=int(kwargs.get("max_concurrency") or 1),
            on_result=kwargs.get("on_result"),
            name=name,
        )
    if run is None:
        raise TypeError("evaluate(cases, run=...) requires a run callable")
    if max_workers is not None and max_workers < 1:
        raise ValueError("max_workers must be >= 1 or None")
    case_list = _case_list(cases)
    metric_fns = _metric_map(metrics)
    extractor = extract or (lambda result, _case: result)

    def run_one(case: EvalCase) -> CaseResult:
        return _run_case_sync(
            case,
            run=run,
            extractor=extractor,
            metric_fns=metric_fns,
            trace_id_getter=trace_id_getter,
        )

    if max_workers is not None and max_workers > 1 and len(case_list) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(run_one, case_list))
    else:
        results = [run_one(case) for case in case_list]
    return EvalReport(cases=results, name=name, metadata=dict(metadata or {}))


async def evaluate_async(
    cases: Sequence[EvalCase] | str | Path,
    *,
    run: Callable[[EvalCase], Any],
    metrics: Mapping[str, MetricFn] | None = None,
    extract: Callable[[Any, EvalCase], Any] | None = None,
    trace_id_getter: Callable[[Any], str | None] | None = None,
    max_concurrency: int = 8,
    name: str = "eval",
    metadata: Mapping[str, Any] | None = None,
) -> EvalReport:
    """Run cases concurrently; awaits async runners, extractors and metrics."""
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1")
    case_list = _case_list(cases)
    metric_fns = _metric_map(metrics)
    extractor = extract or (lambda result, _case: result)
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run_one(case: EvalCase) -> CaseResult:
        async with semaphore:
            return await _run_case_async(
                case,
                run=run,
                extractor=extractor,
                metric_fns=metric_fns,
                trace_id_getter=trace_id_getter,
            )

    results = await asyncio.gather(*(run_one(case) for case in case_list))
    return EvalReport(cases=list(results), name=name, metadata=dict(metadata or {}))


def evaluate_graph(
    graph: Any,
    cases: Sequence[EvalCase] | str | Path,
    *,
    extract: Any = None,
    metrics: Mapping[str, MetricFn] | None = None,
    tracer: Any = None,
    name: str | None = None,
) -> EvalReport:
    """Evaluate any compiled LangGraph graph / runnable over a dataset."""
    target = tracer.wrap(graph, name=name) if tracer is not None else graph
    return evaluate(
        cases,
        run=lambda case: target.invoke(case.input),
        metrics=metrics,
        extract=lambda result, _case: extract_value(result, extract),
        name=name or "graph:eval",
    )


async def evaluate_graph_async(
    graph: Any,
    cases: Sequence[EvalCase] | str | Path,
    *,
    extract: Any = None,
    metrics: Mapping[str, MetricFn] | None = None,
    tracer: Any = None,
    max_concurrency: int = 8,
    name: str | None = None,
) -> EvalReport:
    """Async/concurrent form of :func:`evaluate_graph` (uses ``ainvoke``)."""
    target = tracer.wrap(graph, name=name) if tracer is not None else graph

    async def run_case(case: EvalCase) -> Any:
        result = target.ainvoke(case.input)
        if inspect.isawaitable(result):
            result = await result
        return result

    return await evaluate_async(
        cases,
        run=run_case,
        metrics=metrics,
        extract=lambda result, _case: extract_value(result, extract),
        max_concurrency=max_concurrency,
        name=name or "graph:eval",
    )


__all__ = [
    "CaseResult",
    "EvalReport",
    "Gate",
    "GateResult",
    "check_gate",
    "evaluate",
    "evaluate_async",
    "evaluate_graph",
    "evaluate_graph_async",
    "extract_value",
    "load_report",
]
