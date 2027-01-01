"""Eval result/report models and JSON/HTML persistence."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..tracing.serialize import to_jsonable
from .metrics import MetricResult
from .report_html import render_report_html


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one eval case: extracted output, metric results, errors."""

    case_id: str
    passed: bool
    output: Any = None
    metrics: dict[str, MetricResult] = field(default_factory=dict)
    duration_ms: float = 0.0
    error: str | None = None
    trace_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "output": to_jsonable(self.output),
            "metrics": {
                name: result.to_dict() for name, result in self.metrics.items()
            },
            "duration_ms": self.duration_ms,
            "error": self.error,
            "trace_id": self.trace_id,
            "metadata": to_jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CaseResult:
        metrics = {
            str(name): MetricResult(
                name=str(item.get("name", name)),
                score=float(item.get("score", 0.0)),
                passed=bool(item.get("passed", False)),
                detail=str(item.get("detail", "")),
            )
            for name, item in (data.get("metrics") or {}).items()
        }
        return cls(
            case_id=str(data.get("case_id", "")),
            passed=bool(data.get("passed", False)),
            output=data.get("output"),
            metrics=metrics,
            duration_ms=float(data.get("duration_ms", 0.0)),
            error=data.get("error"),
            trace_id=data.get("trace_id"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class EvalReport:
    """Aggregate report over eval cases; JSON-serializable and gateable."""

    cases: list[CaseResult]
    name: str = "eval"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed(self) -> int:
        return sum(1 for case in self.cases if case.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def errors(self) -> int:
        return sum(1 for case in self.cases if case.error is not None)

    @property
    def pass_rate(self) -> float:
        return (self.passed / self.total) if self.total else 0.0

    @property
    def avg_duration_ms(self) -> float:
        if not self.cases:
            return 0.0
        return sum(case.duration_ms for case in self.cases) / len(self.cases)

    def metric_scores(self) -> dict[str, float]:
        names: list[str] = []
        for case in self.cases:
            for name in case.metrics:
                if name not in names:
                    names.append(name)
        scores: dict[str, float] = {}
        for name in names:
            values = [
                case.metrics[name].score for case in self.cases if name in case.metrics
            ]
            scores[name] = sum(values) / len(values) if values else 0.0
        return scores

    def metric_score(self, name: str) -> float:
        return self.metric_scores().get(name, 0.0)

    def passes(self, gate: Any | None = None) -> bool:
        if gate is not None:
            return bool(gate.check(self).passed)
        return self.failed == 0 and self.errors == 0

    def assert_passed(self, gate: Any | None = None) -> None:
        if gate is not None:
            gate.check(self).assert_passed()
            return
        if not self.passes():
            raise AssertionError(
                f"eval report {self.name!r} has {self.failed} failed case(s) "
                f"and {self.errors} error(s)"
            )

    def summary(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "pass_rate": self.pass_rate,
            "avg_duration_ms": self.avg_duration_ms,
            "metrics": self.metric_scores(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metadata": to_jsonable(self.metadata),
            "summary": self.summary(),
            "cases": [case.to_dict() for case in self.cases],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalReport:
        return cls(
            cases=[CaseResult.from_dict(item) for item in (data.get("cases") or [])],
            name=str(data.get("name", "eval")),
            metadata=dict(data.get("metadata") or {}),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_html(self) -> str:
        """Self-contained HTML report (summary, metrics and case table)."""
        return render_report_html(self)

    def save_html(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_html(), encoding="utf-8")


def load_report(path: str | Path) -> EvalReport:
    return EvalReport.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = ["CaseResult", "EvalReport", "load_report"]
