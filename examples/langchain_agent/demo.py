"""Offline demo: LangChain create_agent inside typed_node / TypedGraph.

Run: .venv/bin/python -m examples.langchain_agent
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from langtyped import Tracer, TraceStore
from langtyped.graph import provenance_report, state_hash, verify_provenance
from langtyped.replay import RecordingChatModel, ReplayChatModel
from langtyped.state import PROVENANCE_CHANNEL
from langtyped.tracing import trace_graph

from .agent import ScriptedSupportModel
from .models import FinalAnswer
from .pipeline import AgentWorkflowState, build_typed_agent_workflow
from .services import lookup_order, refund_policy

PROMPT = "Where is my refund for ORD-1042?"
MODEL_LABEL = "scripted-support"


def run_demo() -> dict[str, Any]:
    """Run the live/traced example and a record+replay cycle."""
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    typed_graph, graph, gateway = build_typed_agent_workflow()
    traced = trace_graph(graph, tracer=tracer, name="support-agent")
    state = traced.invoke(
        {"question": {"text": PROMPT}},
        config={"configurable": {"thread_id": "langchain-agent-demo"}},
    )
    answer = state["answer"]
    assert isinstance(answer, FinalAnswer)
    report = provenance_report(state, AgentWorkflowState, FinalAnswer)
    assert verify_provenance(state, AgentWorkflowState, FinalAnswer)
    trace = store.list_traces(limit=1)[0]
    detail = store.get_trace(trace["id"])
    assert detail is not None
    spans = detail["spans"]
    span_kinds = sorted({str(span["kind"]) for span in spans})
    trace_id = str(trace["id"])
    store.close()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        llm_path = root / "llm.jsonl"
        tools_path = root / "tools.jsonl"
        recorded_model = RecordingChatModel(
            ScriptedSupportModel(), llm_path, model_label=MODEL_LABEL
        )
        recorded_tools = [
            lookup_order.recording(tools_path),
            refund_policy.recording(tools_path),
        ]
        _, recorded_graph, recorded_gateway = build_typed_agent_workflow(
            model=recorded_model, tools=recorded_tools
        )
        recorded_state = recorded_graph.invoke({"question": {"text": PROMPT}})
        recorded_answer = recorded_state["answer"]
        recorded_hash = state_hash(recorded_state, AgentWorkflowState)

        replay_model = ReplayChatModel(llm_path, model_label=MODEL_LABEL)
        replay_tools = [
            lookup_order.replaying(tools_path),
            refund_policy.replaying(tools_path),
        ]
        _, replay_graph, replay_gateway = build_typed_agent_workflow(
            model=replay_model, tools=replay_tools
        )
        replay_state = replay_graph.invoke({"question": {"text": PROMPT}})
        replay_answer = replay_state["answer"]
        replay_hash = state_hash(replay_state, AgentWorkflowState)

    return {
        "answer": answer.text,
        "order_id": answer.order_id,
        "used_tools": answer.used_tools,
        "gateway_calls": gateway.calls,
        "provenance_records": len(state[PROVENANCE_CHANNEL]),
        "provenance_report_sources": report.sources,
        "trace_id": trace_id,
        "span_kinds": span_kinds,
        "span_names": sorted({str(span["name"]) for span in spans}),
        "replay_match": recorded_answer == replay_answer
        and recorded_hash == replay_hash,
        "recorded_tools_called": recorded_gateway.calls,
        "replay_tools_called": replay_gateway.calls,
        "replay_llm_calls": replay_model._llm_type,
    }


def main() -> None:
    result = run_demo()
    print("answer:", result["answer"])
    print("order_id:", result["order_id"], "used_tools:", result["used_tools"])
    print("provenance records:", result["provenance_records"])
    print("trace:", result["trace_id"], "span kinds:", result["span_kinds"])
    print("span names:", result["span_names"])
    print("record + replay match:", result["replay_match"])


if __name__ == "__main__":
    main()
