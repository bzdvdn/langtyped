"""One-command contracts + scenarios + eval gate for CI (`langtyped check`)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .evals.config import run_eval_config
from .testing.scenarios import Scenario, run_scenarios


def _contracts_target(target: Any) -> Any | None:
    if callable(getattr(target, "contracts", None)):
        return target
    typed_graph = getattr(target, "typed_graph", None)
    if typed_graph is not None and callable(getattr(typed_graph, "contracts", None)):
        return typed_graph
    return None


def _check_contracts(target: Any) -> dict[str, Any]:
    provider = _contracts_target(target)
    if provider is None:
        return {
            "ran": False,
            "ok": True,
            "summary": "no contracts provider on target",
        }
    try:
        data = provider.contracts()
        if not isinstance(data, Mapping):
            raise TypeError("contracts() must return a mapping")
        json.dumps(dict(data))
        fields = data.get("fields")
        nodes = data.get("nodes")
        if not isinstance(fields, list) or not isinstance(nodes, list):
            raise ValueError("contracts() must include fields and nodes lists")
        summary = (
            f"{data.get('name', 'graph')}: {len(fields)} fields, "
            f"{len(nodes)} nodes, {len(data.get('types') or {})} types"
        )
        return {"ran": True, "ok": True, "summary": summary}
    except Exception as exc:  # noqa: BLE001 - contract validation report
        return {
            "ran": True,
            "ok": False,
            "summary": f"{type(exc).__name__}: {exc}",
        }


def _scenario_target(target: Any) -> tuple[Any, Any | None]:
    test_client = getattr(target, "test_client", None)
    if callable(test_client):
        client = test_client()
        return client, client
    graph = getattr(target, "graph", None)
    if graph is not None:
        return graph, None
    return target, None


def resolve_scenarios(value: Any) -> list[Scenario]:
    """Resolve a scenarios list/factory into validated ``Scenario`` objects."""
    if callable(value):
        value = value()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("scenarios must be a sequence of Scenario objects")
    scenarios: list[Scenario] = []
    for index, item in enumerate(value):
        if not isinstance(item, Scenario):
            raise TypeError(
                f"scenarios[{index}] must be a Scenario, got {type(item).__name__}"
            )
        scenarios.append(item)
    return scenarios


def _run_scenario_checks(
    target: Any,
    scenarios: Sequence[Scenario] | None,
) -> dict[str, Any]:
    if scenarios is None:
        return {
            "ran": False,
            "ok": True,
            "passed": 0,
            "total": 0,
            "pass_rate": 1.0,
            "failures": [],
        }
    subject, client = _scenario_target(target)
    try:
        report = run_scenarios(subject, list(scenarios))
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()
    failures = [
        {"name": item.name, "error": item.error}
        for item in report.results
        if not item.passed
    ]
    return {
        "ran": True,
        "ok": report.ok,
        "passed": report.passed,
        "total": report.total,
        "pass_rate": report.pass_rate,
        "failures": failures,
    }


def _run_eval_checks(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for path in paths:
        run_result = run_eval_config(path)
        summary = run_result.report.summary()
        results.append(
            {
                "config": str(path),
                "ran": True,
                "ok": bool(run_result.passed),
                "passed": int(summary["passed"]),
                "total": int(summary["total"]),
                "pass_rate": float(summary["pass_rate"]),
                "errors": int(summary["errors"]),
                "metrics": dict(summary["metrics"]),
                "report_path": run_result.report_path,
            }
        )
    return results


def run_check(
    target: Any,
    *,
    scenarios: Sequence[Scenario] | None = None,
    evals: Sequence[str | Path] = (),
    overall: float | None = None,
) -> dict[str, Any]:
    """Run contracts, scenarios and eval configs; return a JSON-safe report."""
    if overall is not None and not 0.0 <= overall <= 1.0:
        raise ValueError("overall must be between 0 and 1")
    contracts = _check_contracts(target)
    scenario_result = _run_scenario_checks(target, scenarios)
    eval_results = _run_eval_checks(evals)
    passed_cases = scenario_result["passed"] + sum(
        item["passed"] for item in eval_results
    )
    total_cases = scenario_result["total"] + sum(item["total"] for item in eval_results)
    if total_cases:
        overall_score = passed_cases / total_cases
    else:
        overall_score = 1.0 if contracts["ok"] else 0.0
    ok = bool(contracts["ok"] and scenario_result["ok"])
    ok = ok and all(item["ok"] for item in eval_results)
    if overall is not None:
        ok = ok and overall_score >= overall
    return {
        "ok": ok,
        "contracts": contracts,
        "scenarios": scenario_result,
        "evals": eval_results,
        "overall": round(overall_score, 6),
        "passed_cases": passed_cases,
        "total_cases": total_cases,
    }


def format_check(result: Mapping[str, Any]) -> str:
    lines: list[str] = []
    contracts = result.get("contracts") or {}
    if contracts.get("ran"):
        status = "PASS" if contracts.get("ok") else "FAIL"
        lines.append(f"contracts: {status} — {contracts.get('summary', '')}")
    else:
        lines.append("contracts: SKIP")
    scenarios = result.get("scenarios") or {}
    if scenarios.get("ran"):
        status = "PASS" if scenarios.get("ok") else "FAIL"
        lines.append(
            f"scenarios: {status} — {scenarios.get('passed', 0)}/"
            f"{scenarios.get('total', 0)} passed"
        )
        for failure in scenarios.get("failures") or []:
            lines.append(f"  - {failure.get('name')}: {failure.get('error')}")
    else:
        lines.append("scenarios: SKIP")
    eval_results = result.get("evals") or []
    if eval_results:
        for item in eval_results:
            status = "PASS" if item.get("ok") else "FAIL"
            lines.append(
                f"eval {item.get('config')}: {status} — "
                f"{item.get('passed', 0)}/{item.get('total', 0)} passed"
            )
    else:
        lines.append("evals: SKIP")
    lines.append(f"overall: {float(result.get('overall', 0.0)):.3f}")
    lines.append(f"check: {'PASS' if result.get('ok') else 'FAIL'}")
    return "\n".join(lines)


__all__ = ["format_check", "resolve_scenarios", "run_check"]
