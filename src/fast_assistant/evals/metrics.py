"""Deterministic eval metrics (extensible with custom callables)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ..tracing.serialize import to_jsonable
from .cases import EvalCase


@dataclass(frozen=True)
class MetricResult:
    """Normalized result of one metric on one case."""

    name: str
    score: float
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "score": self.score,
            "passed": self.passed,
            "detail": self.detail,
        }


MetricReturn = MetricResult | float | int | bool
MetricFn = Callable[[EvalCase, Any], MetricReturn | Awaitable[MetricReturn]]


def normalize_metric_result(name: str, raw: Any) -> MetricResult:
    """Normalize custom metric return values to :class:`MetricResult`."""
    if isinstance(raw, MetricResult):
        return MetricResult(
            name=name,
            score=float(raw.score),
            passed=bool(raw.passed),
            detail=raw.detail,
        )
    if isinstance(raw, bool):
        return MetricResult(name=name, score=1.0 if raw else 0.0, passed=raw)
    if isinstance(raw, (int, float)):
        score = float(raw)
        return MetricResult(name=name, score=score, passed=score >= 1.0)
    raise TypeError(
        f"Metric {name!r} returned {type(raw).__name__}; expected MetricResult, "
        "bool or a numeric score"
    )


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    payload = to_jsonable(value)
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def exact_match(*, name: str = "exact_match") -> MetricFn:
    """Score 1.0 when actual equals ``case.expected`` after JSON normalization."""

    def metric(case: EvalCase, actual: Any) -> MetricResult:
        expected = to_jsonable(case.expected)
        got = to_jsonable(actual)
        ok = expected == got
        detail = "" if ok else f"expected {expected!r}, got {got!r}"
        return MetricResult(
            name=name, score=1.0 if ok else 0.0, passed=ok, detail=detail
        )

    return metric


def contains(*, name: str = "contains") -> MetricFn:
    """Score 1.0 when ``str(case.expected)`` occurs in the actual value."""

    def metric(case: EvalCase, actual: Any) -> MetricResult:
        expected = _as_text(case.expected)
        got = _as_text(actual)
        ok = expected in got
        detail = "" if ok else f"expected substring {expected!r} in {got!r}"
        return MetricResult(
            name=name, score=1.0 if ok else 0.0, passed=ok, detail=detail
        )

    return metric


def regex(
    pattern: str,
    *,
    name: str = "regex",
    flags: int = 0,
) -> MetricFn:
    """Score 1.0 when ``pattern`` matches the actual value as text."""
    compiled = re.compile(pattern, flags)

    def metric(case: EvalCase, actual: Any) -> MetricResult:
        got = _as_text(actual)
        match = compiled.search(got)
        ok = match is not None
        detail = "" if ok else f"pattern {pattern!r} did not match {got!r}"
        return MetricResult(
            name=name, score=1.0 if ok else 0.0, passed=ok, detail=detail
        )

    return metric


def numeric_tolerance(
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 0.0,
    name: str = "numeric_tolerance",
) -> MetricFn:
    """Score 1.0 when actual and expected numbers are close."""

    def metric(case: EvalCase, actual: Any) -> MetricResult:
        try:
            expected_num = float(case.expected)
            actual_num = float(actual)
        except (TypeError, ValueError):
            return MetricResult(
                name=name,
                score=0.0,
                passed=False,
                detail=f"expected number {case.expected!r}, got {actual!r}",
            )
        ok = math.isclose(actual_num, expected_num, abs_tol=abs_tol, rel_tol=rel_tol)
        detail = (
            "" if ok else f"expected {expected_num!r}±{abs_tol}, got {actual_num!r}"
        )
        return MetricResult(
            name=name, score=1.0 if ok else 0.0, passed=ok, detail=detail
        )

    return metric


__all__ = [
    "MetricFn",
    "MetricResult",
    "MetricReturn",
    "contains",
    "exact_match",
    "normalize_metric_result",
    "numeric_tolerance",
    "regex",
]
