from __future__ import annotations

import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel

from langtyped import ChatAssistant, tool
from langtyped.cli import _build_dev_app
from langtyped.cli import main as cli_main
from langtyped.testing import scripted_agent_model
from langtyped.web import create_chat_app


class Reply(BaseModel):
    text: str


def _call(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def _agent_assistant(
    tools: Sequence[Any],
    messages: Sequence[str | AIMessage],
    *,
    middleware: Sequence[Any] = (),
    **kwargs: Any,
) -> ChatAssistant:
    graph = create_agent(
        scripted_agent_model(messages),
        tools=tools,
        middleware=middleware,
        checkpointer=InMemorySaver(),
        **kwargs,
    )
    return ChatAssistant.from_agent(graph, trace_store=":memory:")


async def _answer_all(
    assistant: ChatAssistant, thread_id: str, **kwargs: Any
) -> list[Any]:
    return [event async for event in assistant.answer(thread_id, **kwargs)]


def test_from_agent_tool_loop_structured_output_and_checkpointer_validation() -> None:
    calls: list[str] = []

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up an order by id."""
        calls.append(order_id)
        return f"{order_id}: delivered"

    assistant = _agent_assistant(
        [lookup_order],
        [
            _call("lookup_order", {"order_id": "ORD-7"}),
            AIMessage(content="Order ORD-7 is delivered."),
        ],
        system_prompt="Use lookup_order.",
        name="support",
    )
    try:
        result = asyncio.run(assistant.invoke("Where is ORD-7?", "session-7"))
        assert result.kind == "reply"
        assert result.message == "Order ORD-7 is delivered."
        assert result.data["thread_id"].startswith("session-7:")
        assert result.data["trace_id"] is not None
        assert result.data["tool_runs"]
        assert result.data["tool_runs"][0]["tool"] == "lookup_order"
        assert result.data["tool_runs"][0]["ok"] is True
        assert result.data["tool_runs"][0]["input"] == {"order_id": "ORD-7"}
        assert calls == ["ORD-7"]
        history = assistant.history("session-7")
        assert [item["role"] for item in history] == ["user", "assistant"]
        assert history[-1]["text"] == "Order ORD-7 is delivered."
        assert assistant.pending_questions(session_id="session-7") == []

        # The checkpointer keeps multi-turn message history for the same session.
        again = asyncio.run(assistant.invoke("again", "session-7"))
        assert again.kind == "reply"
        assert again.message == "done"
    finally:
        assistant.close()
        assert assistant._closed is True

    blocks = _agent_assistant(
        [],
        [
            AIMessage(
                content=[
                    {"type": "text", "text": "block "},
                    {"type": "text", "text": "answer"},
                ]
            )
        ],
    )
    try:
        block_result = asyncio.run(blocks.invoke("hello", "blocks"))
        assert block_result.message == "block answer"
    finally:
        blocks.close()

    structured_model = scripted_agent_model(
        [_call("Reply", {"text": "structured answer"})]
    )
    structured_graph = create_agent(
        structured_model,
        response_format=Reply,
        checkpointer=InMemorySaver(),
    )
    structured = ChatAssistant.from_agent(structured_graph, trace_store=":memory:")
    try:
        output_result = asyncio.run(structured.invoke("hello", "out-1"))
        assert output_result.kind == "reply"
        assert output_result.data["reply"] == {"text": "structured answer"}
        assert output_result.message == "structured answer"
    finally:
        structured.close()

    checkpointless = create_agent(scripted_agent_model(["hi"]), tools=[lookup_order])
    with pytest.raises(
        ValueError, match="requires a graph compiled with a checkpointer"
    ):
        ChatAssistant.from_agent(checkpointless)


def test_langchain_hitl_approvals_via_assistant_and_native_resume() -> None:
    refunds: list[str] = []

    @tool
    def issue_refund(order_id: str) -> str:
        """Issue a refund."""
        refunds.append(order_id)
        return f"refunded:{order_id}"

    middleware = [HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})]
    assistant = _agent_assistant(
        [issue_refund],
        [
            _call("issue_refund", {"order_id": "ORD-1"}),
            AIMessage(content="Refund complete."),
        ],
        middleware=middleware,
        name="support",
    )
    try:
        first = asyncio.run(assistant.invoke("Refund ORD-1", "s1"))
        assert first.kind == "approval"
        assert "issue_refund" in first.message
        thread_id = first.data["thread_id"]
        request = first.data["request"]
        assert request["action_requests"][0]["name"] == "issue_refund"
        pending = assistant.pending_questions(session_id="s1")
        assert pending[0]["kind"] == "approval"
        assert refunds == []

        events = asyncio.run(_answer_all(assistant, thread_id, approved=True))
        assert events[-1].kind == "reply"
        assert events[-1].data["reply"]["text"] == "Refund complete."
        assert refunds == ["ORD-1"]
        assert assistant.pending_questions() == []
    finally:
        assistant.close()

    declined = _agent_assistant(
        [issue_refund],
        [
            _call("issue_refund", {"order_id": "ORD-2"}, "call_2"),
            AIMessage(content="Refund declined."),
        ],
        middleware=middleware,
    )
    try:
        first = asyncio.run(declined.invoke("Refund ORD-2", "s2"))
        events = asyncio.run(
            _answer_all(
                declined,
                first.data["thread_id"],
                approved=False,
                note="policy",
            )
        )
        assert events[-1].kind == "reply"
        assert events[-1].data["reply"]["text"] == "Refund declined."
        assert refunds == ["ORD-1"]
        history = declined.history("s2")
        assert any("Declined — policy" in item["text"] for item in history)
    finally:
        declined.close()

    # Raw LangChain decisions can be passed through assistant.answer(value=...).
    raw_assistant = _agent_assistant(
        [issue_refund],
        [
            _call("issue_refund", {"order_id": "ORD-3"}, "call_3"),
            AIMessage(content="Raw approved."),
        ],
        middleware=middleware,
    )
    try:
        first = asyncio.run(raw_assistant.invoke("Refund ORD-3", "s3"))
        events = asyncio.run(
            _answer_all(
                raw_assistant,
                first.data["thread_id"],
                value={"decisions": [{"type": "approve"}]},
                text="Approved via raw decisions",
            )
        )
        assert events[-1].data["reply"]["text"] == "Raw approved."
        assert refunds == ["ORD-1", "ORD-3"]
    finally:
        raw_assistant.close()

    # Native LangGraph HITL semantics stay untouched on the create_agent graph.
    direct_model = scripted_agent_model(
        [
            _call("issue_refund", {"order_id": "ORD-4"}, "call_4"),
            AIMessage(content="Refund four complete."),
        ]
    )
    direct_graph = create_agent(
        direct_model,
        tools=[issue_refund],
        middleware=middleware,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "raw-1"}}
    interrupted = direct_graph.invoke(
        {"messages": [HumanMessage(content="Refund ORD-4")]},
        config,
    )
    assert interrupted.get("__interrupt__")
    assert refunds == ["ORD-1", "ORD-3"]
    resumed = direct_graph.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}),
        config,
    )
    assert resumed["messages"][-1].content == "Refund four complete."
    assert refunds == ["ORD-1", "ORD-3", "ORD-4"]


def test_from_agent_chat_app_dev_target_and_fastapi() -> None:
    @tool
    def ping(text: str) -> str:
        """Echo text."""
        return "pong:" + text

    assistant = _agent_assistant(
        [ping],
        [AIMessage(content="Agent reply")],
        system_prompt="Reply politely.",
        name="quick-agent",
    )
    app = create_chat_app(assistant, title="Quick Agent")
    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            json={"message": "hi", "session_id": "s"},
        )
        assert response.status_code == 200
        assert "Agent reply" in response.text
        hitl = client.get("/api/hitl").json()
        assert hitl["available"] is True and hitl["items"] == []
        traces_page = client.get("/traces")
        assert traces_page.status_code == 200

    dev_assistant = _agent_assistant(
        [ping],
        [AIMessage(content="Dev reply")],
    )
    dev_app = _build_dev_app(dev_assistant)
    assert dev_app is not None
    with TestClient(dev_app) as client:
        response = client.post(
            "/api/chat",
            json={"message": "hello", "session_id": "dev"},
        )
        assert response.status_code == 200
        assert "Dev reply" in response.text
    assert dev_assistant._closed is True


def test_cli_new_demo_doctor_and_agent_scaffold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    assert cli_main(["demo"]) == 0
    demo_out = capsys.readouterr().out
    assert "answer: Order ORD-1042 is delivered." in demo_out
    assert "tools: lookup_order" in demo_out
    assert "trace:" in demo_out

    assert cli_main(["doctor"]) == 0
    doctor_out = capsys.readouterr().out
    assert "OK    Python" in doctor_out
    assert "LangGraph installed" in doctor_out
    assert "WARN" in doctor_out

    project = tmp_path / "my-agent"
    assert cli_main(["new", "agent", str(project)]) == 0
    out = capsys.readouterr().out
    assert "Created" in out
    assert (project / "pyproject.toml").read_text().count('name = "my-agent"') == 1
    main_py = (project / "main.py").read_text()
    assert "create_agent(" in main_py
    assert "ChatAssistant.from_agent(" in main_py
    assert "Agent(" not in main_py
    assert "checkpointer=InMemorySaver()" in main_py
    readme = (project / "README.md").read_text()
    assert "Traces" in readme
    assert "langtyped dev main:assistant" in readme
    assert "AGENTS.md" in readme
    assert "main:agent" not in readme
    agents_md = (project / "AGENTS.md").read_text()
    for marker in (
        "create_agent",
        "typed_node",
        "compose_state",
        "agent_state",
        "HumanInTheLoopMiddleware",
        "LangtypedIntegration",
        "Scenario",
        "langtyped check",
        "ToolCatalog",
        "assistant.mcp",
    ):
        assert marker in agents_md
    dockerfile = (project / "Dockerfile").read_text()
    assert "main:assistant" in dockerfile
    assert (project / "tests" / "test_tools.py").is_file()
    assert (project / ".env.example").is_file()
    assert cli_main(["new", str(project)]) == 2
    assert "not empty" in capsys.readouterr().err
    assert cli_main(["new", "unknown", str(tmp_path / "x")]) == 2
    assert "unknown template" in capsys.readouterr().err

    other = tmp_path / "short-name"
    assert cli_main(["new", str(other)]) == 0
    capsys.readouterr()
    assert (other / "tools.py").is_file()

    # Generated tools are immediately importable and runnable.
    monkeypatch.syspath_prepend(str(other))
    sys.modules.pop("tools", None)
    import importlib

    tools_module = importlib.import_module("tools")
    assert tools_module.lookup_order.invoke({"order_id": "ORD-1"}) == "ORD-1: delivered"
    sys.modules.pop("tools", None)


def test_agent_quickstart_example_runs_offline() -> None:
    from examples.agent_quickstart.demo import run_demo

    result = run_demo()
    assert result["answer"] == "Order ORD-1042 is delivered."
    assert result["tools"] == ["lookup_order", "issue_refund"]
    assert result["approvals"] == ["issue_refund"]
    assert result["trace_id"]
