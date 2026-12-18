"""Config-driven eval runs (`fast_assistant-eval run --config` / JSON/TOML)."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .baseline import BaselineGate, ReportDiff, compare_reports
from .cases import EvalCase
from .judge import llm_judge
from .metrics import (
    MetricFn,
    contains,
    exact_match,
    numeric_tolerance,
    regex,
)
from .runner import (
    EvalReport,
    Gate,
    GateResult,
    evaluate,
    evaluate_async,
    evaluate_graph,
    evaluate_graph_async,
    extract_value,
    load_report,
)


@dataclass
class EvalRunResult:
    report: EvalReport
    passed: bool
    gate_result: GateResult | None = None
    baseline_diff: ReportDiff | None = None
    baseline_result: GateResult | None = None
    report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "report_path": self.report_path,
            "report": self.report.to_dict(),
            "gate": self.gate_result.to_dict() if self.gate_result else None,
            "baseline_diff": (
                self.baseline_diff.to_dict() if self.baseline_diff else None
            ),
            "baseline_gate": (
                self.baseline_result.to_dict() if self.baseline_result else None
            ),
        }


def _resolve_ref(ref: str) -> Any:
    if not isinstance(ref, str) or ":" not in ref:
        raise ValueError(f"config reference must be 'module:attribute', got {ref!r}")
    module_name, attr_path = ref.split(":", 1)
    module = importlib.import_module(module_name)
    target: Any = module
    for part in attr_path.split("."):
        target = getattr(target, part)
    return target


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base_dir / path


def _resolve_selector(spec: Any) -> Any:
    if spec is None or isinstance(spec, str):
        return spec
    if isinstance(spec, Mapping):
        if "ref" not in spec:
            raise ValueError("selector mapping must contain 'ref'")
        return _resolve_ref(str(spec["ref"]))
    raise ValueError(
        f"selector must be a field name, null or {{'ref': 'module:attr'}}, got {spec!r}"
    )


def _load_cases_from_config(spec: Any, base_dir: Path) -> list[EvalCase] | Path:
    if isinstance(spec, str):
        return _resolve_path(spec, base_dir)
    if isinstance(spec, list):
        cases: list[EvalCase] = []
        for index, item in enumerate(spec):
            if not isinstance(item, Mapping):
                raise ValueError(f"config 'cases[{index}]' must be an object")
            cases.append(EvalCase.from_dict(item, index=index))
        return cases
    raise ValueError("config 'cases' must be a path string or a list of cases")


def _build_metric(name: str, spec: Any) -> MetricFn:
    if isinstance(spec, str):
        kind = spec
        options: dict[str, Any] = {}
    elif isinstance(spec, Mapping):
        options = dict(spec)
        default_kind = name if name in _KNOWN_METRICS else None
        kind = str(options.pop("type", default_kind or ""))
    else:
        raise ValueError(f"metric {name!r} must be a string or a mapping")
    if kind == "exact_match":
        return exact_match(name=name)
    if kind == "contains":
        return contains(name=name)
    if kind == "regex":
        pattern = options.get("pattern")
        if not isinstance(pattern, str):
            raise ValueError(f"metric {name!r} requires a 'pattern' string")
        return regex(pattern, name=name, flags=int(options.get("flags", 0)))
    if kind == "numeric_tolerance":
        return numeric_tolerance(
            name=name,
            abs_tol=float(options.get("abs_tol", 1e-6)),
            rel_tol=float(options.get("rel_tol", 0.0)),
        )
    if kind in ("llm_judge", "judge"):
        model_spec = options.get("model")
        if isinstance(model_spec, str):
            model: Any = _resolve_ref(model_spec)
        elif isinstance(model_spec, Mapping) and "ref" in model_spec:
            model = _resolve_ref(str(model_spec["ref"]))
        elif model_spec is not None:
            model = model_spec
        else:
            raise ValueError(f"metric {name!r} (llm_judge) requires 'model' reference")
        return llm_judge(
            model,
            rubric=str(options.get("rubric", "")),
            name=name,
            threshold=float(options.get("threshold", 0.5)),
            max_chars=int(options.get("max_chars", 8000)),
        )
    if kind == "custom":
        ref = options.get("ref")
        if not isinstance(ref, str):
            raise ValueError(f"metric {name!r} (custom) requires 'ref'")
        metric = _resolve_ref(ref)
        if not callable(metric):
            raise ValueError(f"custom metric {name!r} ref is not callable")
        return cast(MetricFn, metric)
    raise ValueError(f"unknown metric type {kind!r} for metric {name!r}")


_KNOWN_METRICS = {
    "exact_match",
    "contains",
    "regex",
    "numeric_tolerance",
    "llm_judge",
    "judge",
    "custom",
}


def _build_metrics(spec: Any) -> dict[str, MetricFn] | None:
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise ValueError("config 'metrics' must be a mapping")
    return {str(name): _build_metric(str(name), item) for name, item in spec.items()}


def _build_gate(spec: Any) -> Gate | None:
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise ValueError("config 'gate' must be a mapping")
    allowed = {"min_pass_rate", "min_scores", "max_errors", "max_avg_duration_ms"}
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"unknown gate keys: {', '.join(sorted(unknown))}")
    return Gate(
        min_pass_rate=spec.get("min_pass_rate"),
        min_scores={
            str(k): float(v) for k, v in (spec.get("min_scores") or {}).items()
        },
        max_errors=spec.get("max_errors"),
        max_avg_duration_ms=spec.get("max_avg_duration_ms"),
    )


def _build_baseline_gate(spec: Any) -> BaselineGate:
    if spec is None:
        return BaselineGate()
    if isinstance(spec, BaselineGate):
        return spec
    if not isinstance(spec, Mapping):
        raise ValueError("config 'baseline_gate' must be a mapping")
    allowed = {
        "max_regressions",
        "max_pass_rate_drop",
        "max_metric_drops",
        "fail_on_removed_cases",
    }
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"unknown baseline_gate keys: {', '.join(sorted(unknown))}")
    return BaselineGate(
        max_regressions=int(spec.get("max_regressions", 0)),
        max_pass_rate_drop=float(spec.get("max_pass_rate_drop", 0.0)),
        max_metric_drops={
            str(k): float(v) for k, v in (spec.get("max_metric_drops") or {}).items()
        },
        fail_on_removed_cases=bool(spec.get("fail_on_removed_cases", False)),
    )


def load_eval_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() == ".toml":
        loaded = tomllib.loads(text)
    else:
        loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError(f"{config_path}: config root must be an object/table")
    return loaded, config_path.parent


def run_eval_config(config_path: str | Path) -> EvalRunResult:
    """Load a JSON/TOML eval config and run evaluate + gates."""
    config, base_dir = load_eval_config(config_path)
    return run_eval_config_dict(config, base_dir=base_dir)


def run_eval_config_dict(
    config: Mapping[str, Any], *, base_dir: Path | None = None
) -> EvalRunResult:
    """Run an in-memory eval config mapping."""
    base = Path.cwd() if base_dir is None else Path(base_dir)
    if "cases" not in config:
        raise ValueError("config 'cases' is required")
    target_spec = config.get("target")
    if not isinstance(target_spec, str):
        raise ValueError("config 'target' must be a 'module:attribute' reference")
    target = _resolve_ref(target_spec)
    cases = _load_cases_from_config(config["cases"], base)
    metrics = _build_metrics(config.get("metrics"))
    selector = _resolve_selector(config.get("extract", config.get("output")))
    name = config.get("name")
    mode = str(config.get("mode", "sync")).lower()
    if mode not in ("sync", "async"):
        raise ValueError("config 'mode' must be 'sync' or 'async'")
    max_concurrency = int(config.get("max_concurrency", 8))
    tracer = (
        _resolve_ref(config["tracer"])
        if isinstance(config.get("tracer"), str)
        else None
    )

    async_mode = mode == "async"
    if hasattr(target, "invoke") or hasattr(target, "ainvoke"):
        if async_mode:
            report = asyncio.run(
                evaluate_graph_async(
                    target,
                    cases,
                    extract=selector,
                    metrics=metrics,
                    tracer=tracer,
                    max_concurrency=max_concurrency,
                    name=name,
                )
            )
        else:
            if not hasattr(target, "invoke"):
                raise ValueError(
                    "target graph has no invoke(); set config 'mode': 'async'"
                )
            report = evaluate_graph(
                target,
                cases,
                extract=selector,
                metrics=metrics,
                tracer=tracer,
                name=name,
            )
    elif callable(target):
        extractor = lambda result, _case: extract_value(result, selector)  # noqa: E731
        if async_mode:

            async def run_case_async(case: EvalCase) -> Any:
                result = target(case.input)
                if inspect.isawaitable(result):
                    return await result
                return result

            report = asyncio.run(
                evaluate_async(
                    cases,
                    run=run_case_async,
                    metrics=metrics,
                    extract=extractor,
                    max_concurrency=max_concurrency,
                    name=name or "callable:eval",
                )
            )
        else:
            report = evaluate(
                cases,
                run=lambda case: target(case.input),
                metrics=metrics,
                extract=extractor,
                name=name or "callable:eval",
            )
    else:
        raise ValueError(
            "config target must be a compiled graph/runnable or a callable"
        )

    report_path: str | None = None
    if isinstance(config.get("report"), str):
        path = _resolve_path(config["report"], base)
        report.save(path)
        report_path = str(path)

    gate_result: GateResult | None = None
    gate = _build_gate(config.get("gate"))
    if gate is not None:
        gate_result = gate.check(report)

    baseline_diff: ReportDiff | None = None
    baseline_result: GateResult | None = None
    baseline_spec = config.get("baseline")
    if baseline_spec is not None:
        if isinstance(baseline_spec, str):
            baseline_report = load_report(_resolve_path(baseline_spec, base))
        elif isinstance(baseline_spec, Mapping):
            baseline_report = EvalReport.from_dict(baseline_spec)
        else:
            raise ValueError("config 'baseline' must be a report path or mapping")
        baseline_diff = compare_reports(baseline_report, report)
        baseline_gate = _build_baseline_gate(config.get("baseline_gate"))
        baseline_result = baseline_gate.check(baseline_report, report)

    passed = (gate_result is None or gate_result.passed) and (
        baseline_result is None or baseline_result.passed
    )
    return EvalRunResult(
        report=report,
        passed=passed,
        gate_result=gate_result,
        baseline_diff=baseline_diff,
        baseline_result=baseline_result,
        report_path=report_path,
    )


__all__ = [
    "EvalRunResult",
    "load_eval_config",
    "run_eval_config",
    "run_eval_config_dict",
]
