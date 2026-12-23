"""Baseline report comparison and regression gates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .runner import EvalReport, GateResult, load_report

_EPS = 1e-12


@dataclass(frozen=True)
class CaseDiff:
    status: Literal["improved", "regressed", "unchanged", "new", "removed"]
    case_id: str
    baseline_passed: bool | None = None
    current_passed: bool | None = None
    metric_deltas: dict[str, float] = field(default_factory=dict)
    baseline_error: str | None = None
    current_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "status": self.status,
            "baseline_passed": self.baseline_passed,
            "current_passed": self.current_passed,
            "metric_deltas": self.metric_deltas,
            "baseline_error": self.baseline_error,
            "current_error": self.current_error,
        }


@dataclass
class ReportDiff:
    baseline: EvalReport
    current: EvalReport
    cases: list[CaseDiff]
    pass_rate_delta: float
    metrics_delta: dict[str, float]

    @property
    def regressions(self) -> list[CaseDiff]:
        return [case for case in self.cases if case.status == "regressed"]

    @property
    def improvements(self) -> list[CaseDiff]:
        return [case for case in self.cases if case.status == "improved"]

    @property
    def new(self) -> list[CaseDiff]:
        return [case for case in self.cases if case.status == "new"]

    @property
    def removed(self) -> list[CaseDiff]:
        return [case for case in self.cases if case.status == "removed"]

    @property
    def has_regressions(self) -> bool:
        return bool(self.regressions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline.summary(),
            "current": self.current.summary(),
            "pass_rate_delta": self.pass_rate_delta,
            "metrics_delta": self.metrics_delta,
            "regressions": len(self.regressions),
            "improvements": len(self.improvements),
            "new": len(self.new),
            "removed": len(self.removed),
            "cases": [case.to_dict() for case in self.cases],
        }

    def to_text(self) -> str:
        lines = [
            f"baseline: {self.baseline.name} "
            f"pass_rate={self.baseline.pass_rate:.3f} "
            f"({self.baseline.passed}/{self.baseline.total})",
            f"current:  {self.current.name} "
            f"pass_rate={self.current.pass_rate:.3f} "
            f"({self.current.passed}/{self.current.total})",
            f"pass_rate_delta: {self.pass_rate_delta:+.3f}",
        ]
        if self.metrics_delta:
            metrics = ", ".join(
                f"{name} {delta:+.3f}"
                for name, delta in sorted(self.metrics_delta.items())
            )
            lines.append(f"metrics_delta: {metrics}")
        lines.append(
            f"regressions={len(self.regressions)} "
            f"improvements={len(self.improvements)} "
            f"new={len(self.new)} removed={len(self.removed)}"
        )
        for case in self.cases:
            if case.status == "unchanged":
                continue
            deltas = ", ".join(
                f"{name} {delta:+.3f}"
                for name, delta in sorted(case.metric_deltas.items())
                if abs(delta) > _EPS
            )
            suffix = f" ({deltas})" if deltas else ""
            lines.append(f"  [{case.status}] {case.case_id}{suffix}")
        return "\n".join(lines)


def _as_report(report: EvalReport | str | Path) -> EvalReport:
    return load_report(report) if isinstance(report, (str, Path)) else report


def compare_reports(
    baseline: EvalReport | str | Path,
    current: EvalReport | str | Path,
) -> ReportDiff:
    """Compare two reports by case id, pass status and metric scores."""
    base_report = _as_report(baseline)
    current_report = _as_report(current)
    base_by_id = {case.case_id: case for case in base_report.cases}
    current_by_id = {case.case_id: case for case in current_report.cases}

    ordered_ids: list[str] = [case.case_id for case in base_report.cases]
    for case in current_report.cases:
        if case.case_id not in base_by_id and case.case_id not in ordered_ids:
            ordered_ids.append(case.case_id)

    cases: list[CaseDiff] = []
    for case_id in ordered_ids:
        base_case = base_by_id.get(case_id)
        cur_case = current_by_id.get(case_id)
        if base_case is None and cur_case is not None:
            cases.append(
                CaseDiff(
                    status="new",
                    case_id=case_id,
                    current_passed=cur_case.passed,
                    current_error=cur_case.error,
                )
            )
            continue
        if cur_case is None and base_case is not None:
            cases.append(
                CaseDiff(
                    status="removed",
                    case_id=case_id,
                    baseline_passed=base_case.passed,
                    baseline_error=base_case.error,
                )
            )
            continue
        assert base_case is not None and cur_case is not None
        metric_names = [
            *base_case.metrics.keys(),
            *(name for name in cur_case.metrics if name not in base_case.metrics),
        ]
        deltas: dict[str, float] = {}
        for name in metric_names:
            base_score = (
                base_case.metrics[name].score if name in base_case.metrics else 0.0
            )
            cur_score = (
                cur_case.metrics[name].score if name in cur_case.metrics else 0.0
            )
            deltas[name] = cur_score - base_score
        if base_case.passed and not cur_case.passed:
            status: Literal["improved", "regressed", "unchanged"] = "regressed"
        elif not base_case.passed and cur_case.passed:
            status = "improved"
        else:
            status = "unchanged"
        cases.append(
            CaseDiff(
                status=status,
                case_id=case_id,
                baseline_passed=base_case.passed,
                current_passed=cur_case.passed,
                metric_deltas=deltas,
                baseline_error=base_case.error,
                current_error=cur_case.error,
            )
        )

    base_scores = base_report.metric_scores()
    cur_scores = current_report.metric_scores()
    metric_names_all = [
        *base_scores.keys(),
        *(name for name in cur_scores if name not in base_scores),
    ]
    metrics_delta = {
        name: cur_scores.get(name, 0.0) - base_scores.get(name, 0.0)
        for name in metric_names_all
    }
    return ReportDiff(
        baseline=base_report,
        current=current_report,
        cases=cases,
        pass_rate_delta=current_report.pass_rate - base_report.pass_rate,
        metrics_delta=metrics_delta,
    )


@dataclass(frozen=True)
class BaselineGate:
    """Regression thresholds vs a baseline eval report."""

    max_regressions: int = 0
    max_pass_rate_drop: float = 0.0
    max_metric_drops: Mapping[str, float] = field(default_factory=dict)
    fail_on_removed_cases: bool = False

    def __post_init__(self) -> None:
        if self.max_regressions < 0:
            raise ValueError("max_regressions must be >= 0")
        if self.max_pass_rate_drop < 0:
            raise ValueError("max_pass_rate_drop must be >= 0")
        for name, allowed in self.max_metric_drops.items():
            if allowed < 0:
                raise ValueError(f"max metric drop for {name!r} must be >= 0")

    def check(
        self,
        baseline: EvalReport | str | Path,
        current: EvalReport | str | Path,
    ) -> GateResult:
        diff = compare_reports(baseline, current)
        failures: list[str] = []
        if len(diff.regressions) > self.max_regressions:
            ids = ", ".join(case.case_id for case in diff.regressions)
            failures.append(
                f"regressions {len(diff.regressions)} > max "
                f"{self.max_regressions}: {ids}"
            )
        if diff.pass_rate_delta < -self.max_pass_rate_drop - _EPS:
            failures.append(
                f"pass_rate dropped by {-diff.pass_rate_delta:.3f} > allowed "
                f"{self.max_pass_rate_drop:.3f}"
            )
        for name, allowed_drop in self.max_metric_drops.items():
            delta = diff.metrics_delta.get(name, 0.0)
            if delta < -allowed_drop - _EPS:
                failures.append(
                    f"metric {name!r} dropped by {-delta:.3f} > allowed "
                    f"{allowed_drop:.3f}"
                )
        if self.fail_on_removed_cases and diff.removed:
            ids = ", ".join(case.case_id for case in diff.removed)
            failures.append(f"removed cases: {ids}")
        summary = {
            "pass_rate_delta": diff.pass_rate_delta,
            "metrics_delta": diff.metrics_delta,
            "regressions": len(diff.regressions),
            "regressions_ids": [case.case_id for case in diff.regressions],
            "improvements": len(diff.improvements),
            "new": len(diff.new),
            "removed": len(diff.removed),
            "baseline": diff.baseline.summary(),
            "current": diff.current.summary(),
            "gate": {
                "max_regressions": self.max_regressions,
                "max_pass_rate_drop": self.max_pass_rate_drop,
                "max_metric_drops": dict(self.max_metric_drops),
                "fail_on_removed_cases": self.fail_on_removed_cases,
            },
        }
        return GateResult(
            passed=not failures, failures=tuple(failures), summary=summary
        )


__all__ = [
    "BaselineGate",
    "CaseDiff",
    "ReportDiff",
    "compare_reports",
]
