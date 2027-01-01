"""End-to-end migration demo: parity, local trace dashboard, evals and gate.

Run:
    .venv/bin/python -m examples.migration_demo.run_demo
    .venv/bin/python -m examples.migration_demo.run_demo --dashboard
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langtyped import Tracer, TraceStore
from langtyped.evals import (
    EvalCase,
    EvalReport,
    Gate,
    check_gate,
    evaluate_graph,
    exact_match,
    load_cases,
)
from langtyped.tracing import trace_graph

from .after_typed import build_after_graph, traced_graph
from .before_langgraph import build_before_graph
from .models import Decision, Question

CASES_PATH = Path(__file__).with_name("cases.json")
SAMPLE_QUESTION = Question(text="Where is my refund for ORD-1?")


def _materialized_cases() -> list[EvalCase]:
    """Plain TypedDict graphs do not validate JSON dicts into Pydantic fields."""
    cases: list[EvalCase] = []
    for case in load_cases(CASES_PATH):
        raw = case.input
        question = (
            Question.model_validate(raw["question"])
            if isinstance(raw, Mapping)
            else Question.model_validate(raw)
        )
        cases.append(
            EvalCase(
                id=case.id,
                input={"question": question},
                expected=case.expected,
                metadata=case.metadata,
                tags=case.tags,
            )
        )
    return cases


def compare_once() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run both graphs on the sample question and assert identical artifacts."""
    question = {"question": SAMPLE_QUESTION}
    before = build_before_graph().invoke(question)
    after = build_after_graph().invoke(question)
    if before["decision"] != after["decision"]:
        raise AssertionError("before/after Decision parity failed")
    if before["reply"] != after["reply"]:
        raise AssertionError("before/after Reply parity failed")
    return before, after


def evaluate_before() -> EvalReport:
    return evaluate_graph(
        build_before_graph(),
        _materialized_cases(),
        extract=Decision,
        metrics={"exact_match": exact_match()},
        name="support-before",
    )


def evaluate_after(tracer: Tracer | None = None) -> EvalReport:
    graph: Any = build_after_graph()
    if tracer is not None:
        graph = trace_graph(graph, tracer=tracer, name="support-eval")
    # typed_node coerces JSON-shaped dicts into Question at the node boundary,
    # so the raw JSON dataset can be passed without materializing models.
    return evaluate_graph(
        graph,
        CASES_PATH,
        extract=Decision,
        metrics={"exact_match": exact_match()},
        name="support-after",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="migration-demo",
        description="LangGraph state-dict agent -> typed_node migration demo",
    )
    parser.add_argument("--db", default="migration_traces.db")
    parser.add_argument("--report", default="migration_report.json")
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    store = TraceStore(args.db)
    tracer = Tracer(store)

    compare_once()
    print("parity: before == after ✓")

    traced = traced_graph(store)
    sample = traced.invoke(
        {"question": SAMPLE_QUESTION},
        config={"configurable": {"thread_id": "migration-demo"}},
    )
    print("sample reply:", sample["reply"].text)
    latest = store.list_traces(limit=1)[0]
    detail = store.get_trace(latest["id"])
    assert detail is not None
    print(
        f"trace: {detail['name']} status={detail['status']} "
        f"spans={len(detail['spans'])} duration={detail['duration_ms']:.2f}ms"
    )
    for item in detail["spans"]:
        print(f"  - {item['name']:<16} {item['duration_ms']:6.2f}ms")

    before_report = evaluate_before()
    after_report = evaluate_after(tracer=tracer)
    if before_report.passed != after_report.passed:
        raise AssertionError("before/after eval parity failed")
    gate = check_gate(
        after_report,
        Gate(min_pass_rate=1.0, min_scores={"exact_match": 1.0}, max_errors=0),
    )
    print(
        f"eval parity: before {before_report.passed}/{before_report.total} vs "
        f"after {after_report.passed}/{after_report.total}"
    )
    print(
        f"gate: {'PASS' if gate.passed else 'FAIL'} · report: {args.report} "
        f"· traces db: {args.db} ({store.count_traces()} traces)"
    )
    gate.assert_passed()
    after_report.save(args.report)

    if args.dashboard:
        import uvicorn

        from langtyped.web import create_dashboard_app

        app = create_dashboard_app(store)
        print(f"dashboard: http://{args.host}:{args.port}/traces  (Ctrl+C to stop)")
        with contextlib.suppress(KeyboardInterrupt):
            uvicorn.run(
                app, host=args.host, port=args.port, timeout_graceful_shutdown=3
            )
    else:
        print(f"hint: langtyped-dashboard --db {args.db} --port {args.port}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
