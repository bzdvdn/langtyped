from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from typing import TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from fast_assistant import (
    BaselineGate,
    EvalCase,
    MetricResult,
    ReportDiff,
    Tracer,
    TraceStore,
    compare_reports,
    evaluate,
    evaluate_async,
    evaluate_graph_async,
    exact_match,
    llm_judge,
    run_eval_config,
    typed_node,
)
from fast_assistant.evals import parse_judge_output
from fast_assistant.evals.cli import main as eval_cli


class EvalQuestion(BaseModel):
    text: str


class EvalAnswer(BaseModel):
    text: str


def test_evaluate_async_parallel_preserves_order_and_awaits_metrics() -> None:
    cases = [EvalCase(str(i), i) for i in range(1, 5)]
    active = 0
    max_active = 0

    async def run(case: EvalCase) -> int:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        return int(case.input) * 2

    async def metric(case: EvalCase, actual: int) -> MetricResult:
        await asyncio.sleep(0.001)
        expected = int(case.input) * 2
        return MetricResult(
            name="double",
            score=1.0 if actual == expected else 0.0,
            passed=actual == expected,
        )

    report = asyncio.run(
        evaluate_async(
            cases,
            run=run,
            metrics={"double": metric},
            max_concurrency=2,
            name="async-eval",
        )
    )
    assert report.name == "async-eval"
    assert report.total == 4
    assert report.passed == 4
    assert [case.case_id for case in report.cases] == ["1", "2", "3", "4"]
    assert [case.output for case in report.cases] == [2, 4, 6, 8]
    assert all(case.metrics["double"].passed for case in report.cases)
    assert max_active == 2

    with pytest.raises(ValueError, match="max_concurrency"):
        asyncio.run(evaluate_async(cases, run=run, max_concurrency=0))


def test_evaluate_async_collects_errors_without_cancelling_others() -> None:
    cases = [EvalCase("ok", 1), EvalCase("bad", 2), EvalCase("ok2", 3)]

    async def run(case: EvalCase) -> int:
        await asyncio.sleep(0.005)
        if case.id == "bad":
            raise RuntimeError("case failed")
        return int(case.input)

    report = asyncio.run(evaluate_async(cases, run=run, metrics={}))
    assert report.total == 3
    assert report.passed == 2
    assert report.errors == 1
    failed = next(case for case in report.cases if case.error is not None)
    assert failed.case_id == "bad"
    assert "RuntimeError: case failed" in failed.error


def test_sync_evaluate_rejects_async_run_or_metric_and_supports_threads() -> None:
    cases = [EvalCase("a", 1), EvalCase("b", 2)]

    async def async_run(case: EvalCase) -> int:
        return int(case.input)

    report = evaluate(cases, run=async_run, metrics={})
    assert report.errors == 2
    assert all("use evaluate_async()" in (case.error or "") for case in report.cases)

    async def async_metric(case: EvalCase, actual: object) -> bool:
        return True

    report = evaluate(
        cases,
        run=lambda case: case.input,
        metrics={"async": async_metric},
    )
    assert report.errors == 2
    assert all("returned an awaitable" in (case.error or "") for case in report.cases)

    active = 0
    max_active = 0
    lock = threading.Lock()

    def blocking_run(case: EvalCase) -> int:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return int(case.input) * 3

    cases4 = [EvalCase(str(i), i, expected=i * 3) for i in range(1, 5)]
    threaded = evaluate(
        cases4,
        run=blocking_run,
        metrics={"exact_match": exact_match()},
        max_workers=2,
    )
    assert threaded.passed == 4
    assert [case.case_id for case in threaded.cases] == ["1", "2", "3", "4"]
    assert [case.output for case in threaded.cases] == [3, 6, 9, 12]
    assert max_active == 2

    with pytest.raises(ValueError, match="max_workers"):
        evaluate(cases4, run=blocking_run, max_workers=0)


def test_evaluate_graph_async_with_async_typed_node_and_tracer() -> None:
    class State(TypedDict, total=False):
        question: EvalQuestion
        answer: EvalAnswer

    async def answer_node(question: EvalQuestion) -> EvalAnswer:
        await asyncio.sleep(0.005)
        return EvalAnswer(text="A:" + question.text)

    builder = StateGraph(State)
    builder.add_node("answer", typed_node(answer_node, state_schema=State))
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    graph = builder.compile()

    store = TraceStore(":memory:")
    traced = Tracer(store).wrap(graph, name="async-graph")
    cases = [
        EvalCase(
            id="one",
            input={"question": {"text": "a"}},
            expected={"text": "A:a"},
        ),
        EvalCase(
            id="two",
            input={"question": {"text": "b"}},
            expected={"text": "A:b"},
        ),
    ]
    report = asyncio.run(
        evaluate_graph_async(
            traced,
            cases,
            extract="answer",
            metrics={"exact_match": exact_match()},
            max_concurrency=2,
        )
    )
    assert report.passed == 2
    assert report.errors == 0
    assert store.count_traces() == 2
    assert {trace["name"] for trace in store.list_traces()} == {"async-graph:ainvoke"}


def test_llm_judge_sync_callable_prompt_rubric_and_expected() -> None:
    prompts: list[str] = []

    def judge_model(prompt: str) -> str:
        prompts.append(prompt)
        if '"actual": "right"' in prompt:
            return '{"score": 1.0, "passed": true, "reason": "matches"}'
        return '{"score": 0.2, "reason": "wrong answer"}'

    cases = [EvalCase("ok", "q", "right"), EvalCase("bad", "q", "right")]
    report = evaluate(
        cases,
        run=lambda case: "right" if case.id == "ok" else "wrong",
        metrics={
            "judge": llm_judge(
                judge_model,
                rubric="must match expected",
                threshold=0.5,
            )
        },
    )
    assert len(prompts) == 2
    assert all(
        "must match expected" in prompt
        and '"input": "q"' in prompt
        and '"expected": "right"' in prompt
        and '"actual":' in prompt
        for prompt in prompts
    )
    by_id = {case.case_id: case for case in report.cases}
    assert by_id["ok"].passed is True
    assert by_id["ok"].metrics["judge"].score == 1.0
    assert by_id["ok"].metrics["judge"].detail == "matches"
    assert by_id["bad"].passed is False
    assert by_id["bad"].metrics["judge"].score == 0.2
    assert by_id["bad"].metrics["judge"].passed is False
    assert by_id["bad"].metrics["judge"].detail == "wrong answer"


def test_parse_judge_output_variants_and_thresholds() -> None:
    parsed = parse_judge_output(
        '```json\n{"score": 0.8, "passed": true, "reason": "good"}\n```'
    )
    assert parsed.score == 0.8
    assert parsed.passed is True
    assert parsed.detail == "good"

    parsed = parse_judge_output('Here is my verdict: {"score": 0.6} and text')
    assert parsed.score == 0.6
    assert parsed.passed is True  # default threshold 0.5

    assert parse_judge_output({"score": 0.6}, threshold=0.7).passed is False
    assert parse_judge_output({"score": 0.4, "passed": True}, threshold=0.5).passed
    assert parse_judge_output(True).score == 1.0
    assert parse_judge_output(False).passed is False
    assert parse_judge_output(0.3, threshold=0.5).passed is False
    assert parse_judge_output("Score: 0.9\nPassed: yes").passed is True

    with pytest.raises(ValueError, match="could not parse"):
        parse_judge_output("not a verdict")
    with pytest.raises(ValueError, match="between|in \\[0, 1\\]"):
        parse_judge_output({"score": 2.0})
        parse_judge_output({"score": 2.0})
    with pytest.raises(ValueError, match="needs 'score' or 'passed'"):
        parse_judge_output({"reason": "no score"})
    with pytest.raises(ValueError, match="not numeric"):
        parse_judge_output({"score": "high"})


def test_llm_judge_langchain_model_custom_parser_and_async_judge() -> None:
    model = FakeListChatModel(
        responses=['```json\n{"score": 0.9, "passed": true, "reason": "fine"}\n```']
    )
    report = evaluate(
        [EvalCase("c", "q", "expected")],
        run=lambda case: "expected",
        metrics={"judge": llm_judge(model, rubric="rubric")},
    )
    assert report.passed == 1
    assert report.cases[0].metrics["judge"].score == 0.9

    def parser(raw: str) -> dict[str, object]:
        return {"score": 1.0, "passed": True, "reason": f"custom:{raw}"}

    report = evaluate(
        [EvalCase("c2", "q", "e")],
        run=lambda case: "e",
        metrics={"judge": llm_judge(lambda prompt: "unstructured", parser=parser)},
    )
    assert report.passed == 1
    assert report.cases[0].metrics["judge"].detail == "custom:unstructured"

    async def async_judge(prompt: str) -> str:
        await asyncio.sleep(0.005)
        return '{"score": 1.0, "passed": true, "reason": "async"}'

    async_metric = llm_judge(async_judge, rubric="r")
    async_report = asyncio.run(
        evaluate_async(
            [EvalCase("a1", "x"), EvalCase("a2", "y")],
            run=lambda case: case.input,
            metrics={"judge": async_metric},
            max_concurrency=2,
        )
    )
    assert async_report.passed == 2

    sync_report = evaluate(
        [EvalCase("a1", "x")],
        run=lambda case: case.input,
        metrics={"judge": async_metric},
    )
    assert sync_report.errors == 1
    assert "use evaluate_async()" in (sync_report.cases[0].error or "")

    assert llm_judge(lambda prompt: "x", threshold=0.5) is not None
    with pytest.raises(ValueError, match="threshold"):
        llm_judge(lambda prompt: "x", threshold=1.5)


def _report(cases: list[EvalCase], answers: dict[str, object], *, name: str = "report"):
    return evaluate(
        cases,
        run=lambda case: answers[case.id],
        metrics={"exact_match": exact_match()},
        name=name,
    )


def test_compare_reports_diff_statuses_and_baseline_gate() -> None:
    baseline_cases = [
        EvalCase("stable", "x", "ok"),
        EvalCase("regress", "y", "ok"),
        EvalCase("improve", "z", "wanted"),
        EvalCase("removed", "r", "ok"),
    ]
    baseline = _report(
        baseline_cases,
        {"stable": "ok", "regress": "ok", "improve": "wrong", "removed": "ok"},
        name="baseline",
    )
    current_cases = [
        EvalCase("stable", "x", "ok"),
        EvalCase("regress", "y", "ok"),
        EvalCase("improve", "z", "wanted"),
        EvalCase("new", "n", "newval"),
    ]
    current = _report(
        current_cases,
        {"stable": "ok", "regress": "broken", "improve": "wanted", "new": "newval"},
        name="current",
    )
    diff = compare_reports(baseline, current)
    assert isinstance(diff, ReportDiff)
    assert [case.case_id for case in diff.regressions] == ["regress"]
    assert [case.case_id for case in diff.improvements] == ["improve"]
    assert [case.case_id for case in diff.new] == ["new"]
    assert [case.case_id for case in diff.removed] == ["removed"]
    assert diff.has_regressions is True
    assert diff.pass_rate_delta == pytest.approx(0.0)
    assert diff.metrics_delta["exact_match"] == pytest.approx(0.0)
    by_id = {case.case_id: case for case in diff.cases}
    assert by_id["regress"].metric_deltas["exact_match"] == -1.0
    assert by_id["improve"].metric_deltas["exact_match"] == 1.0
    assert by_id["stable"].status == "unchanged"
    assert "regress" in diff.to_text()
    assert diff.to_dict()["regressions"] == 1

    failed = BaselineGate().check(baseline, current)
    assert failed.passed is False
    assert "regressions 1 > max 0: regress" in failed.failures[0]
    assert BaselineGate(max_regressions=1).check(baseline, current).passed is True
    removed = BaselineGate(max_regressions=1, fail_on_removed_cases=True).check(
        baseline, current
    )
    assert removed.passed is False
    assert "removed cases: removed" in removed.failures[0]

    baseline2 = _report(
        [EvalCase("a", "a", "ok"), EvalCase("b", "b", "ok")],
        {"a": "ok", "b": "ok"},
    )
    current2 = _report(
        [EvalCase("a", "a", "ok"), EvalCase("b", "b", "ok")],
        {"a": "ok", "b": "bad"},
    )
    diff2 = compare_reports(baseline2, current2)
    assert diff2.pass_rate_delta == -0.5
    assert diff2.metrics_delta["exact_match"] == -0.5
    dropped = BaselineGate(
        max_regressions=1,
        max_pass_rate_drop=0.5,
        max_metric_drops={"exact_match": 0.4},
    ).check(baseline2, current2)
    assert dropped.passed is False
    assert "metric 'exact_match' dropped by 0.500" in dropped.failures[0]
    allowed = BaselineGate(
        max_regressions=1,
        max_pass_rate_drop=0.5,
        max_metric_drops={"exact_match": 0.6},
    ).check(baseline2, current2)
    assert allowed.passed is True

    with pytest.raises(ValueError, match="max_regressions"):
        BaselineGate(max_regressions=-1)
    with pytest.raises(ValueError, match="max_pass_rate_drop"):
        BaselineGate(max_pass_rate_drop=-0.1)
    with pytest.raises(ValueError, match="max metric drop"):
        BaselineGate(max_metric_drops={"exact_match": -0.1})


def test_cli_diff_exit_codes_and_json(tmp_path, capsys) -> None:
    baseline = _report(
        [EvalCase("a", "a", "ok"), EvalCase("b", "b", "ok")],
        {"a": "ok", "b": "ok"},
        name="base",
    )
    current = _report(
        [EvalCase("a", "a", "ok"), EvalCase("b", "b", "ok")],
        {"a": "ok", "b": "bad"},
        name="cur",
    )
    base_path = tmp_path / "baseline.json"
    current_path = tmp_path / "current.json"
    baseline.save(base_path)
    current.save(current_path)

    code = eval_cli(["diff", str(base_path), str(current_path)])
    out = capsys.readouterr().out
    assert code == 1
    assert "baseline gate: FAIL" in out
    assert "[regressed] b" in out
    assert "pass_rate_delta: -0.500" in out

    code = eval_cli(
        [
            "diff",
            str(base_path),
            str(current_path),
            "--max-regressions",
            "1",
            "--max-pass-rate-drop",
            "0.5",
            "--max-metric-drop",
            "exact_match=0.5",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["gate"]["passed"] is True
    assert payload["diff"]["pass_rate_delta"] == -0.5

    code = eval_cli(["diff", str(tmp_path / "missing.json"), str(current_path)])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_config_driven_runner_cli_with_gate_baseline_and_judge(
    tmp_path, monkeypatch, capsys
) -> None:
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "one",
                        "input": {"question": {"text": "hello"}},
                        "expected": {"text": "A:hello"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"
    config_path = tmp_path / "eval.json"
    config = {
        "name": "config-eval",
        "target": "examples.eval_gate:graph",
        "cases": "cases.json",
        "extract": "answer",
        "metrics": {"exact_match": {"type": "exact_match"}},
        "gate": {
            "min_pass_rate": 1.0,
            "min_scores": {"exact_match": 1.0},
            "max_errors": 0,
        },
        "report": "report.json",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    result = run_eval_config(config_path)
    assert result.passed is True
    assert result.report.passed == 1
    assert result.gate_result is not None
    assert result.gate_result.passed is True
    assert result.report_path == str(report_path)
    assert report_path.exists()

    # CLI run with JSON output and baseline gate against the saved report.
    config_baseline = dict(config)
    config_baseline["baseline"] = "report.json"
    config_baseline["baseline_gate"] = {"max_regressions": 0}
    baseline_config_path = tmp_path / "eval_baseline.json"
    baseline_config_path.write_text(json.dumps(config_baseline), encoding="utf-8")
    code = eval_cli(["run", str(baseline_config_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["passed"] is True
    assert payload["baseline_gate"]["passed"] is True
    assert payload["baseline_diff"]["regressions"] == 0

    # A regression against the baseline fails CI, even without a regular gate.
    bad_cases_path = tmp_path / "bad_cases.json"
    bad_cases_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "one",
                        "input": {"question": {"text": "hello"}},
                        "expected": {"text": "WRONG"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    config_bad = {
        "target": "examples.eval_gate:graph",
        "cases": "bad_cases.json",
        "extract": "answer",
        "metrics": {"exact_match": {"type": "exact_match"}},
        "baseline": "report.json",
        "baseline_gate": {"max_regressions": 0},
    }
    bad_config_path = tmp_path / "eval_bad.json"
    bad_config_path.write_text(json.dumps(config_bad), encoding="utf-8")
    code = eval_cli(["run", str(bad_config_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["passed"] is False
    assert payload["baseline_gate"]["passed"] is False

    # Config with llm_judge + custom metric + async mode + temp module refs.
    judge_module = tmp_path / "judge_mod.py"
    judge_module.write_text(
        "def judge(prompt: str) -> str:\n"
        '    return \'{"score": 1.0, "passed": true, "reason": "ok"}\'\n'
        "def custom_metric(case, actual):\n"
        "    return 1.0 if actual else 0.0\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("judge_mod", None)
    config_async = {
        "name": "async-judge",
        "mode": "async",
        "max_concurrency": 2,
        "target": "examples.eval_gate:graph",
        "cases": "cases.json",
        "extract": "answer",
        "metrics": {
            "judge": {
                "type": "llm_judge",
                "model": "judge_mod:judge",
                "rubric": "must contain A:",
                "threshold": 0.5,
            },
            "custom": {"type": "custom", "ref": "judge_mod:custom_metric"},
        },
        "gate": {
            "min_pass_rate": 1.0,
            "min_scores": {"judge": 1.0, "custom": 1.0},
            "max_errors": 0,
        },
        "report": "judge_report.json",
    }
    async_config_path = tmp_path / "eval_async.json"
    async_config_path.write_text(json.dumps(config_async), encoding="utf-8")
    async_result = run_eval_config(async_config_path)
    assert async_result.passed is True
    assert async_result.report.metric_score("judge") == 1.0
    assert async_result.report.metric_score("custom") == 1.0
    assert (tmp_path / "judge_report.json").exists()


def test_config_can_use_toml_and_callable_target(tmp_path, capsys) -> None:
    target_module = tmp_path / "target_mod.py"
    target_module.write_text(
        "def echo(value):\n    return 'echo:' + str(value)\n",
        encoding="utf-8",
    )
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "c1",
                        "input": "hi",
                        "expected": "echo:hi",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    config_path = tmp_path / "eval.toml"
    config_path.write_text(
        'name = "toml-callable"\n'
        'target = "target_mod:echo"\n'
        'cases = "cases.json"\n'
        "[metrics.exact_match]\n"
        'type = "exact_match"\n'
        "[gate]\n"
        "min_pass_rate = 1.0\n"
        "min_scores = { exact_match = 1.0 }\n"
        "max_errors = 0\n",
        encoding="utf-8",
    )
    monkeypatch_path = str(tmp_path)
    sys.path.insert(0, monkeypatch_path)
    sys.modules.pop("target_mod", None)
    try:
        code = eval_cli(["run", str(config_path)])
    finally:
        sys.path.remove(monkeypatch_path)
        sys.modules.pop("target_mod", None)
    out = capsys.readouterr().out
    assert code == 0
    assert "toml-callable: 1/1 passed" in out
    assert "overall: PASS" in out
