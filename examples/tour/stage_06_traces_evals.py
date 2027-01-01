"""Stage 06 — traces, artifact flow, Scenario checks and trace→eval case."""

from __future__ import annotations

import asyncio
from typing import Any

from langtyped import ChatAssistant, TraceStore
from langtyped.evals import trace_to_case
from langtyped.testing import Scenario, run_scenarios

from .common import Answer, Question, build_typed_graph


def run() -> dict[str, Any]:
    store = TraceStore(":memory:")
    tg = build_typed_graph()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        output_field="answer",
        trace_store=store,
        trace_name="tour-traces",
    )
    try:
        event = asyncio.run(assistant.invoke("hello traces", "tour-6"))
        trace_id = str(event.data.get("trace_id") or "")
        trace = store.get_trace(trace_id)
        assert trace is not None
        case = trace_to_case(trace, case_id="tour-trace-case")
        with tg.test_client() as client:
            report = run_scenarios(
                client,
                [
                    Scenario(
                        "basic",
                        input={"question": {"text": "hi"}},
                        expect={"answer": Answer(text="A:hi")},
                    )
                ],
                name="tour",
            )
        report.assert_all_passed()
        flow = [
            {
                "artifact": item["artifact"],
                "producers": [ref["name"] for ref in item["producers"]],
                "consumers": [ref["name"] for ref in item["consumers"]],
            }
            for item in trace["artifact_flow"]
        ]
        result = {
            "trace_id": trace_id,
            "artifact_flow": flow,
            "eval_case": case.id,
            "scenarios_passed": report.passed,
            "scenarios_total": report.total,
        }
        print(f"trace:      {trace_id}")
        print(f"flow:       {flow}")
        print(f"eval case:  {case.id}")
        print(f"scenarios:  {report.passed}/{report.total} passed")
        return result
    finally:
        assistant.close()
        store.close()


if __name__ == "__main__":
    run()
