from __future__ import annotations

import asyncio
import json
from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START
from pydantic import BaseModel

pytest.importorskip("mcp.server.fastmcp")

from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from langtyped import (  # noqa: E402
    ChatAssistant,
    TypedGraph,
    ask,
    assistant_state,
    create_mcp_server,
    tool,
)


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


@assistant_state(provenance=False, outbox=False)
class ReplyState(TypedDict, total=False):
    question: Question
    answer: Answer


@assistant_state(provenance=False, outbox=False)
class ClarifyState(TypedDict, total=False):
    question: Question
    answer: Answer


@assistant_state(provenance=False, outbox=False)
class ApprovalState(TypedDict, total=False):
    question: Question
    answer: Answer


def _reply_graph() -> TypedGraph:
    tg = TypedGraph(ReplyState)

    @tg.typed_node
    def answer(question: Question) -> Answer:
        return Answer(text="A:" + question.text)

    tg.add_edge(START, "answer").add_edge("answer", END)
    return tg


def _clarify_graph() -> TypedGraph:
    tg = TypedGraph(ClarifyState)

    @tg.typed_node
    def handle(question: Question) -> Answer:
        reply = ask({"question": "Which order?"}, kind="clarify")
        text = reply.get("text") if isinstance(reply, dict) else reply
        return Answer(text=f"{question.text}:{text}")

    tg.add_edge(START, "handle").add_edge("handle", END)
    return tg


def _approval_graph() -> TypedGraph:
    tg = TypedGraph(ApprovalState)

    @tg.typed_node
    def handle(question: Question) -> Answer:
        decision = ask(
            {"title": "Approve " + question.text + "?"},
            kind="approval",
        )
        approved = decision.get("approved") if isinstance(decision, dict) else None
        note = decision.get("note", "") if isinstance(decision, dict) else ""
        return Answer(text=f"{question.text}:{approved}:{note}")

    tg.add_edge(START, "handle").add_edge("handle", END)
    return tg


def _call_tool(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        content, structured = await server.call_tool(name, arguments)
        assert content and structured == json.loads(content[0].text)
        return dict(structured)

    return asyncio.run(run())


def test_mcp_graph_reply_contracts_and_resource() -> None:
    tg = _reply_graph()
    server = tg.mcp(
        input_model=Question,
        output_field="answer",
        trace_store=":memory:",
        trace_name="mcp-graph",
    )
    assert server.name == "mcp-graph"
    assert "Use `chat`" in (server.instructions or "")

    async def inspect() -> list[Any]:
        return await server.list_tools()

    tools = asyncio.run(inspect())
    assert [item.name for item in tools] == ["chat", "answer"]
    chat_schema = tools[0].inputSchema
    assert chat_schema["required"] == ["message"]
    assert set(chat_schema["properties"]) == {"message", "session_id"}
    assert tools[1].inputSchema["required"] == ["thread_id"]

    reply = _call_tool(server, "chat", {"message": "hello mcp", "session_id": "s1"})
    assert reply["status"] == "reply"
    assert reply["message"] == "A:hello mcp"
    assert reply["reply"] == {"text": "A:hello mcp"}
    assert reply["session_id"] == "s1"
    assert reply["thread_id"]
    assert reply["trace_id"]

    async def read() -> str:
        contents = await server.read_resource("langtyped://contracts")
        return str(contents[0].content)

    contracts = json.loads(asyncio.run(read()))
    assert contracts["name"] == "ReplyState"
    assert contracts["fields"]


def test_mcp_hitl_approval_clarification_and_value_resume() -> None:
    approval = ChatAssistant.from_typed_graph(
        _approval_graph(),
        input_model=Question,
        output_field="answer",
        trace_store=":memory:",
        trace_name="mcp-approval",
    )
    clarify = ChatAssistant.from_typed_graph(
        _clarify_graph(),
        input_model=Question,
        output_field="answer",
        trace_store=":memory:",
        trace_name="mcp-clarify",
    )
    try:
        approval_server = approval.mcp()
        first = _call_tool(
            approval_server, "chat", {"message": "ship", "session_id": "s-approval"}
        )
        assert first["status"] == "approval"
        assert first["message"] == "Approve ship?"
        assert first["request"] == {"title": "Approve ship?"}
        resumed = _call_tool(
            approval_server,
            "answer",
            {"thread_id": first["thread_id"], "approved": True, "note": "lgtm"},
        )
        assert resumed["status"] == "reply"
        assert resumed["message"] == "ship:True:lgtm"
        assert resumed["thread_id"] == first["thread_id"]

        clarify_server = clarify.mcp()
        question = _call_tool(
            clarify_server, "chat", {"message": "refund", "session_id": "s-clarify"}
        )
        assert question["status"] == "question"
        assert question["message"] == "Which order?"
        text_reply = _call_tool(
            clarify_server,
            "answer",
            {"thread_id": question["thread_id"], "text": "ORD-1"},
        )
        assert text_reply["message"] == "refund:ORD-1"

        question2 = _call_tool(
            clarify_server, "chat", {"message": "another", "session_id": "s-clarify"}
        )
        value_reply = _call_tool(
            clarify_server,
            "answer",
            {"thread_id": question2["thread_id"], "value": {"text": "ORD-2"}},
        )
        assert value_reply["message"] == "another:ORD-2"
    finally:
        approval.close()
        clarify.close()


def test_mcp_custom_names_defaults_validation_and_errors() -> None:
    @tool
    def ping(text: str) -> str:
        """Echo text."""
        return "pong:" + text

    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from langtyped.testing import scripted_agent_model

    graph = create_agent(
        scripted_agent_model([AIMessage(content="agent reply")]),
        tools=[ping],
        checkpointer=InMemorySaver(),
        name="agent-mcp",
    )
    assistant = ChatAssistant.from_agent(graph, trace_store=":memory:")
    try:
        assert create_mcp_server is not None
        server = assistant.mcp(
            name="custom-mcp",
            instructions="custom instructions",
            tool_name="send",
            answer_tool_name="resume",
            session_id="s0",
            host="127.0.0.1",
            port=9001,
        )
        assert server.name == "custom-mcp"
        assert server.instructions == "custom instructions"

        async def tool_names() -> list[str]:
            return [item.name for item in await server.list_tools()]

        assert asyncio.run(tool_names()) == ["send", "resume"]
        reply = _call_tool(server, "send", {"message": "hi"})
        assert reply["status"] == "reply" and reply["message"] == "agent reply"
        assert reply["session_id"] == "s0"

        async def resource_uris() -> list[str]:
            return [str(item.uri) for item in await server.list_resources()]

        assert asyncio.run(resource_uris()) == []

        with pytest.raises(ToolError, match="message must be a non-empty string"):
            _call_tool(server, "send", {"message": "   "})
        with pytest.raises(ToolError, match="thread_id must be a non-empty string"):
            _call_tool(server, "resume", {"thread_id": " "})
        with pytest.raises(ToolError, match="no pending question"):
            _call_tool(server, "resume", {"thread_id": "missing", "approved": True})

        with pytest.raises(TypeError, match="ChatAssistant-like"):
            create_mcp_server(object())
        with pytest.raises(ValueError, match="must be a non-empty string"):
            assistant.mcp(tool_name=" ")
        with pytest.raises(ValueError, match="must be different"):
            assistant.mcp(tool_name="same", answer_tool_name="same")
        with pytest.raises(ValueError, match="session_id must be a non-empty string"):
            assistant.mcp(session_id=" ")
    finally:
        assistant.close()


def test_mcp_error_event_becomes_tool_error() -> None:
    tg = TypedGraph(ReplyState)

    @tg.typed_node
    def boom(question: Question) -> Answer:
        raise RuntimeError("node exploded")

    tg.add_edge(START, "boom").add_edge("boom", END)
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_model=Question,
        output_field="answer",
        trace_store=":memory:",
    )
    try:
        server = assistant.mcp()
        with pytest.raises(ToolError, match="node exploded"):
            _call_tool(server, "chat", {"message": "fail"})
    finally:
        assistant.close()
