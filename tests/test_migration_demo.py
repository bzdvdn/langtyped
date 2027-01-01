from __future__ import annotations

import json
from typing import Any

import pytest
from examples.migration_demo.after_typed import build_after_graph, traced_graph
from examples.migration_demo.before_langgraph import build_before_graph
from examples.migration_demo.models import Decision, Question
from examples.migration_demo.run_demo import (
    CASES_PATH,
    evaluate_after,
    evaluate_before,
    main,
)

from langtyped import TraceStore
from langtyped.errors import GateFailure
from langtyped.evals import Gate, check_gate, load_cases


def materialize(case_input: dict[str, Any]) -> dict[str, Any]:
    return {"question": Question.model_validate(case_input["question"])}


def test_before_and_after_graphs_produce_identical_artifacts() -> None:
    before = build_before_graph()
    after = build_after_graph()
    for case in load_cases(CASES_PATH):
        assert isinstance(case.input, dict)
        before_state = before.invoke(materialize(case.input))
        after_state = after.invoke(case.input)  # raw JSON dicts: typed_node coerces
        assert after_state["question"] == case.input["question"]
        assert before_state["decision"] == after_state["decision"]
        assert before_state["reply"] == after_state["reply"]
        assert isinstance(after_state["decision"], Decision)
        assert case.expected == after_state["decision"].model_dump(mode="json")


def test_before_and_after_evaluations_match_and_pass_gate() -> None:
    before_report = evaluate_before()
    after_report = evaluate_after()
    assert before_report.total == after_report.total == 4
    assert before_report.passed == before_report.total
    assert after_report.passed == after_report.total
    assert after_report.metric_score("exact_match") == 1.0

    gate_result = check_gate(
        after_report,
        Gate(min_pass_rate=1.0, min_scores={"exact_match": 1.0}, max_errors=0),
    )
    assert gate_result.passed is True


def test_traced_graph_records_all_node_spans() -> None:
    store = TraceStore(":memory:")
    traced = traced_graph(store)
    state = traced.invoke(
        {"question": {"text": "Where is my refund for ORD-1?"}},
        config={"configurable": {"thread_id": "migration-test"}},
    )
    assert state["decision"].approved is True
    trace = store.list_traces()[0]
    assert trace["name"] == "support-typed:invoke"
    assert trace["status"] == "success"
    assert trace["thread_id"] == "migration-test"
    detail = store.get_trace(trace["id"])
    assert detail is not None
    span_names = {span["name"] for span in detail["spans"]}
    assert span_names == {"fetch_order", "retrieve_policy", "decide", "compose"}
    decide_span = next(span for span in detail["spans"] if span["name"] == "decide")
    assert decide_span["status"] == "success"
    assert decide_span["input"]["order"]["order_id"] == "ORD-1"
    assert decide_span["output"]["approved"] is True


def test_migration_demo_main_writes_trace_db_and_report(tmp_path, capsys) -> None:
    db_path = tmp_path / "migration.db"
    report_path = tmp_path / "report.json"
    code = main(["--db", str(db_path), "--report", str(report_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "parity: before == after" in out
    assert "eval parity: before 4/4 vs after 4/4" in out
    assert "gate: PASS" in out
    assert db_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["pass_rate"] == 1.0
    assert report["summary"]["metrics"]["exact_match"] == 1.0
    assert report["name"] == "support-after"

    # The saved report is accepted by the standalone CI gate CLI.
    from langtyped.evals.cli import main as eval_cli

    assert (
        eval_cli(
            [
                "gate",
                str(report_path),
                "--min-pass-rate",
                "1",
                "--min-score",
                "exact_match=1",
                "--max-errors",
                "0",
            ]
        )
        == 0
    )


def test_traced_demo_graph_traces_evaluation_runs(tmp_path) -> None:
    from langtyped import Tracer

    store = TraceStore(str(tmp_path / "eval_traces.db"))
    report = evaluate_after(tracer=Tracer(store))
    assert report.passed == 4
    traces = store.list_traces()
    assert len(traces) == 4
    assert {trace["name"] for trace in traces} == {"support-eval:invoke"}
    assert all(trace["status"] == "success" for trace in traces)
    detail = store.get_trace(traces[0]["id"])
    assert detail is not None
    assert len(detail["spans"]) == 4


def test_failure_in_before_like_node_is_reported_in_after(monkeypatch) -> None:
    from examples.migration_demo import after_typed

    # Force a deterministic computation error and ensure evals keep running.
    original = after_typed.decide_refund

    def broken(order, policy):
        if order.order_id == "ORD-2":
            raise RuntimeError("synthetic domain failure")
        return original(order, policy)

    monkeypatch.setattr(after_typed, "decide_refund", broken)
    report = evaluate_after()
    assert report.errors == 1
    assert report.passed == 3
    failed = next(case for case in report.cases if case.error is not None)
    assert "RuntimeError: synthetic domain failure" in failed.error
    result = check_gate(report, Gate(min_pass_rate=1.0, max_errors=0))
    assert result.passed is False
    assert any("errors 1 > max 0" in item for item in result.failures)
    with pytest.raises(GateFailure, match="Eval gate failed"):
        check_gate(report, Gate(min_pass_rate=1.0), raise_on_fail=True)
