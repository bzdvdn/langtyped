"""Eval gate thresholds and gate result checks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import GateFailure
from ..tracing.serialize import to_jsonable
from .report import EvalReport, load_report


@dataclass(frozen=True)
class Gate:
    """Threshold rules for a CI gate over an eval report."""

    min_pass_rate: float | None = None
    min_scores: Mapping[str, float] = field(default_factory=dict)
    max_errors: int | None = None
    max_avg_duration_ms: float | None = None

    def __post_init__(self) -> None:
        if self.min_pass_rate is not None and not 0.0 <= self.min_pass_rate <= 1.0:
            raise ValueError("min_pass_rate must be between 0 and 1")
        for metric, threshold in self.min_scores.items():
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"min score for {metric!r} must be between 0 and 1")
        if self.max_errors is not None and self.max_errors < 0:
            raise ValueError("max_errors must be >= 0")
        if self.max_avg_duration_ms is not None and self.max_avg_duration_ms < 0:
            raise ValueError("max_avg_duration_ms must be >= 0")

    def check(self, report: EvalReport) -> GateResult:
        failures: list[str] = []
        scores = report.metric_scores()
        if report.total == 0:
            failures.append("no cases evaluated")
        if self.min_pass_rate is not None and report.pass_rate < self.min_pass_rate:
            failures.append(
                f"pass_rate {report.pass_rate:.3f} < min {self.min_pass_rate:.3f} "
                f"({report.passed}/{report.total} passed)"
            )
        for metric_name, threshold in self.min_scores.items():
            if metric_name not in scores:
                failures.append(
                    f"metric {metric_name!r} was not computed (required >= {threshold:.3f})"
                )
            elif scores[metric_name] < threshold:
                failures.append(
                    f"metric {metric_name!r} score {scores[metric_name]:.3f} < "
                    f"min {threshold:.3f}"
                )
        if self.max_errors is not None and report.errors > self.max_errors:
            failures.append(f"errors {report.errors} > max {self.max_errors}")
        if (
            self.max_avg_duration_ms is not None
            and report.avg_duration_ms > self.max_avg_duration_ms
        ):
            failures.append(
                f"avg_duration_ms {report.avg_duration_ms:.1f} > max "
                f"{self.max_avg_duration_ms:.1f}"
            )
        summary = {
            **report.summary(),
            "gate": {
                "min_pass_rate": self.min_pass_rate,
                "min_scores": dict(self.min_scores),
                "max_errors": self.max_errors,
                "max_avg_duration_ms": self.max_avg_duration_ms,
            },
        }
        return GateResult(
            passed=not failures, failures=tuple(failures), summary=summary
        )


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: tuple[str, ...] = ()
    summary: dict[str, Any] = field(default_factory=dict)

    def assert_passed(self) -> None:
        if not self.passed:
            raise GateFailure(
                "Eval gate failed:\n"
                + "\n".join(f"- {failure}" for failure in self.failures)
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failures": list(self.failures),
            "summary": to_jsonable(self.summary),
        }


def check_gate(
    report: EvalReport | str | Path,
    gate: Gate,
    *,
    raise_on_fail: bool = False,
) -> GateResult:
    """Check a report or a saved report path against a :class:`Gate`."""
    loaded = load_report(report) if isinstance(report, (str, Path)) else report
    result = gate.check(loaded)
    if raise_on_fail:
        result.assert_passed()
    return result


__all__ = ["Gate", "GateResult", "check_gate"]
