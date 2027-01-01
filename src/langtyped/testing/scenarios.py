"""Lightweight scenario runner for any LangGraph graph or callable."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..injection.scope import aresource_scope, resource_scope
from ..tracing.serialize import format_error, to_jsonable


@dataclass(frozen=True)
class Scenario:
    """One declarative graph scenario with optional DI overrides and checks.

    ``expect`` can be a partial mapping (top-level field equality), a callable
    predicate receiving the final state, or a value compared by equality.
    ``assertions`` run after invocation and may raise or return ``False``.
    ``expect_error`` asserts that invocation raises a matching exception.
    """

    name: str
    input: Any = None
    expect: Any = None
    expect_error: type[BaseException] | tuple[type[BaseException], ...] | None = None
    overrides: Mapping[Any, Any] = field(default_factory=dict)
    config: Mapping[str, Any] = field(default_factory=dict)
    assertions: tuple[Callable[[Any], Any], ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    passed: bool
    state: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    output: Any = None
    trace_id: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    events: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "state": to_jsonable(self.state),
            "output": to_jsonable(self.output),
            "error": self.error,
            "duration_ms": self.duration_ms,
            "trace_id": self.trace_id,
            "tool_calls": to_jsonable(list(self.tool_calls)),
            "events": to_jsonable(list(self.events)),
            "metadata": to_jsonable(self.metadata),
        }


class ScenarioFailure(AssertionError):
    """Raised by :meth:`ScenarioReport.assert_all_passed`."""

    def __init__(self, report: ScenarioReport) -> None:
        self.report = report
        failed = [result for result in report.results if not result.passed]
        details = "; ".join(
            f"{result.name}: {result.error or 'failed'}" for result in failed
        )
        super().__init__(
            f"{len(failed)}/{report.total} scenarios failed"
            + (f": {details}" if details else "")
        )


@dataclass(frozen=True)
class ScenarioReport:
    results: tuple[ScenarioResult, ...]
    name: str = "scenarios"

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 1.0

    @property
    def ok(self) -> bool:
        return self.failed == 0

    def assert_all_passed(self) -> None:
        if not self.ok:
            raise ScenarioFailure(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": self.pass_rate,
            "ok": self.ok,
            "results": [result.to_dict() for result in self.results],
        }


def _state_value(state: Any, key: str) -> Any:
    if isinstance(state, Mapping):
        return state[key]
    return getattr(state, key)


def _check_expect(state: Any, expect: Any) -> str | None:
    if expect is None:
        return None
    if isinstance(expect, Mapping):
        for key, expected in expect.items():
            try:
                actual = _state_value(state, str(key))
            except (KeyError, AttributeError) as exc:
                return f"missing field {key!r}: {exc}"
            if callable(expected):
                outcome = expected(actual)
                if outcome is False or (outcome is not None and not bool(outcome)):
                    return f"field {key!r} predicate failed (got {actual!r})"
            elif actual != expected:
                return f"field {key!r}: expected {expected!r}, got {actual!r}"
        return None
    if callable(expect):
        outcome = expect(state)
        if outcome is False or (outcome is not None and not bool(outcome)):
            return f"expect(state) returned {outcome!r}"
        return None
    if state != expect:
        return f"expected {expect!r}, got {state!r}"
    return None


def _invoke_sync(target: Any, scenario: Scenario) -> Any:
    config = dict(scenario.config)
    with resource_scope(scenario.overrides or None):
        invoke = getattr(target, "invoke", None)
        if callable(invoke):
            if config:
                return invoke(scenario.input, config=config)
            return invoke(scenario.input)
        if callable(target):
            return target(scenario.input)
    raise TypeError(
        f"scenario target must expose invoke() or be callable, got {type(target).__name__}"
    )


async def _invoke_async(target: Any, scenario: Scenario) -> Any:
    config = dict(scenario.config)
    async with aresource_scope(scenario.overrides or None):
        ainvoke = getattr(target, "ainvoke", None)
        if callable(ainvoke):
            result = (
                ainvoke(scenario.input, config=config)
                if config
                else ainvoke(scenario.input)
            )
            return await result if inspect.isawaitable(result) else result
        if callable(target):
            result = target(scenario.input)
            return await result if inspect.isawaitable(result) else result
    raise TypeError(
        f"scenario target must expose ainvoke()/invoke() or be callable, got "
        f"{type(target).__name__}"
    )


def _finish_result(
    scenario: Scenario,
    *,
    started: float,
    state: Any,
    error: str | None,
    passed: bool,
) -> ScenarioResult:
    return ScenarioResult(
        name=scenario.name,
        passed=passed,
        state=state,
        error=error,
        duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
        metadata=dict(scenario.metadata),
    )


def _verify(scenario: Scenario, state: Any) -> str | None:
    try:
        failure = _check_expect(state, scenario.expect)
        if failure is not None:
            return failure
        for assertion in scenario.assertions:
            outcome = assertion(state)
            if inspect.isawaitable(outcome):
                close = getattr(outcome, "close", None)
                if callable(close):
                    close()
                return "assertion returned an awaitable; use arun_scenario()"
            if outcome is False:
                return "assertion returned False"
    except Exception as exc:  # noqa: BLE001 - scenario assertion failure
        return format_error(exc)
    return None


def run_scenario(target: Any, scenario: Scenario) -> ScenarioResult:
    """Run one scenario synchronously and return its result."""
    started = time.perf_counter()
    expected = scenario.expect_error
    try:
        state = _invoke_sync(target, scenario)
        if inspect.isawaitable(state):
            close = getattr(state, "close", None)
            if callable(close):
                close()
            raise TypeError(
                "target returned an awaitable; use arun_scenario() for async graphs"
            )
    except Exception as exc:
        error = format_error(exc)
        if expected is not None and isinstance(exc, expected):
            return _finish_result(
                scenario, started=started, state=None, error=error, passed=True
            )
        return _finish_result(
            scenario, started=started, state=None, error=error, passed=False
        )
    if expected is not None:
        return _finish_result(
            scenario,
            started=started,
            state=state,
            error=f"expected {expected!r} but invocation succeeded",
            passed=False,
        )
    failure = _verify(scenario, state)
    return _finish_result(
        scenario,
        started=started,
        state=state,
        error=failure,
        passed=failure is None,
    )


async def arun_scenario(target: Any, scenario: Scenario) -> ScenarioResult:
    """Run one scenario asynchronously (supports async graphs/assertions)."""
    started = time.perf_counter()
    expected = scenario.expect_error
    try:
        state = await _invoke_async(target, scenario)
    except Exception as exc:
        error = format_error(exc)
        if expected is not None and isinstance(exc, expected):
            return _finish_result(
                scenario, started=started, state=None, error=error, passed=True
            )
        return _finish_result(
            scenario, started=started, state=None, error=error, passed=False
        )
    if expected is not None:
        return _finish_result(
            scenario,
            started=started,
            state=state,
            error=f"expected {expected!r} but invocation succeeded",
            passed=False,
        )
    try:
        failure = _check_expect(state, scenario.expect)
        if failure is None:
            for assertion in scenario.assertions:
                outcome = assertion(state)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
                if outcome is False:
                    failure = "assertion returned False"
                    break
    except Exception as exc:  # noqa: BLE001 - scenario assertion failure
        failure = format_error(exc)
    return _finish_result(
        scenario,
        started=started,
        state=state,
        error=failure,
        passed=failure is None,
    )


def run_scenarios(
    target: Any,
    scenarios: Sequence[Scenario],
    *,
    name: str = "scenarios",
) -> ScenarioReport:
    """Run scenarios sequentially and return a report."""
    return ScenarioReport(
        results=tuple(run_scenario(target, scenario) for scenario in scenarios),
        name=name,
    )


async def arun_scenarios(
    target: Any,
    scenarios: Sequence[Scenario],
    *,
    name: str = "scenarios",
) -> ScenarioReport:
    """Async form of :func:`run_scenarios`."""
    results: list[ScenarioResult] = []
    for scenario in scenarios:
        results.append(await arun_scenario(target, scenario))
    return ScenarioReport(results=tuple(results), name=name)


__all__ = [
    "Scenario",
    "ScenarioFailure",
    "ScenarioReport",
    "ScenarioResult",
    "arun_scenario",
    "arun_scenarios",
    "run_scenario",
    "run_scenarios",
]
