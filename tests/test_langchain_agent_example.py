from __future__ import annotations

import pytest
from examples.langchain_agent.agent import (
    ScriptedSupportModel,
    build_support_agent,
)
from examples.langchain_agent.demo import run_demo
from examples.langchain_agent.pipeline import build_typed_agent_workflow
from examples.langchain_agent.services import lookup_order, refund_policy
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from langtyped.replay import RecordingTool, ReplayMiss, ReplayTool
from langtyped.tools import TypedTool


def test_langchain_agent_example_runs_inside_typed_graph_with_traces_and_replay() -> (
    None
):
    assert isinstance(lookup_order, TypedTool)
    assert isinstance(refund_policy, TypedTool)
    result = run_demo()
    assert "ORD-1042" in result["answer"]
    assert "$89.00" in result["answer"]
    assert result["order_id"] == "ORD-1042"
    assert result["used_tools"] is True
    assert result["gateway_calls"] == 1
    assert result["provenance_records"] >= 3
    assert result["trace_id"]
    assert {"node", "llm", "tool"} <= set(result["span_kinds"])
    assert {"classify", "run_agent", "finalize"} <= set(result["span_names"])
    assert "lookup_order" in result["span_names"]
    assert result["replay_match"] is True
    assert result["recorded_tools_called"] == 1
    assert result["replay_tools_called"] == 1


def test_build_support_agent_uses_langchain_create_agent_and_handles_missing_id() -> (
    None
):
    agent = build_support_agent(ScriptedSupportModel())
    assert type(agent).__name__ == "CompiledStateGraph"
    result = agent.invoke(
        {"messages": [HumanMessage(content="hello without an order id")]}
    )
    assert "order id" in result["messages"][-1].content.lower()

    direct = create_agent(
        model=ScriptedSupportModel(),
        tools=[lookup_order, refund_policy],
        system_prompt="Use tools.",
    )
    assert type(direct).__name__ == "CompiledStateGraph"


def test_typed_agent_workflow_without_order_returns_typed_answer() -> None:
    _, graph, _ = build_typed_agent_workflow()
    state = graph.invoke({"question": {"text": "I need help"}})
    assert state["answer"].used_tools is False
    assert "order id" in state["answer"].text.lower()
    assert state["answer"].order_id is None


def test_recording_and_replay_tools_handle_langchain_tool_call_input(tmp_path) -> None:
    @tool
    def echo_order(order_id: str) -> str:
        """Echo an order id."""
        return f"order:{order_id}"

    path = tmp_path / "tools.jsonl"
    tool_call = {
        "name": "echo_order",
        "args": {"order_id": "ORD-1"},
        "id": "call_1",
        "type": "tool_call",
    }
    recorder = RecordingTool(echo_order, path)
    recorded = recorder.invoke(tool_call)
    assert getattr(recorded, "content", None) == "order:ORD-1"
    assert getattr(recorded, "tool_call_id", None) == "call_1"

    replay = ReplayTool(echo_order, path)
    replayed = replay.invoke(tool_call)
    assert getattr(replayed, "content", None) == "order:ORD-1"
    assert getattr(replayed, "tool_call_id", None) == "call_1"
    with pytest.raises(ReplayMiss):
        replay.invoke({**tool_call, "args": {"order_id": "ORD-2"}})
