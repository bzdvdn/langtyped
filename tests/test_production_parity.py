from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Annotated, Any, TypedDict

import pytest
from fastapi.testclient import TestClient
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import (
    ChatAssistant,
    ChatEvent,
    Depends,
    Inject,
    ResourceRegistry,
    ToolCatalog,
    TypedGraph,
    ask,
    assistant_state,
    resource_scope,
    tool,
    use_resources,
)
from langtyped.outbox import Outbox
from langtyped.streaming import emit
from langtyped.testing import scripted_agent_model
from langtyped.web import ChatRoutes, SseFrame, create_chat_app


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str
    count: int = 0


class ClarifyRequest(BaseModel):
    question: str


class ClarifyReply(BaseModel):
    text: str


async def _collect(events: AsyncIterator[ChatEvent]) -> list[ChatEvent]:
    return [event async for event in events]


def _counter_assistant(
    *,
    thread_mode: str = "session",
    seen: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> ChatAssistant:
    @assistant_state(provenance=False, outbox=False)
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    tg = TypedGraph(State)

    @tg.typed_node
    def handle(question: Question, answer: Answer | None) -> Answer:
        return Answer(
            text=question.text,
            count=(answer.count if answer is not None else 0) + 1,
        )

    tg.add_edge(START, "handle").add_edge("handle", END)

    def builder(turn: Any) -> dict[str, Any]:
        if seen is not None:
            seen.append(
                {
                    "history": list(turn.history),
                    "state": turn.state,
                    "thread_id": turn.thread_id,
                }
            )
        return {"question": Question(text=turn.message)}

    return ChatAssistant.from_typed_graph(
        tg,
        input_builder=builder,
        output_field="answer",
        trace_store=":memory:",
        thread_mode=thread_mode,  # type: ignore[arg-type]
        **kwargs,
    )


def test_chat_assistant_stable_session_history_state_and_clear() -> None:
    seen: list[dict[str, Any]] = []
    assistant = _counter_assistant(seen=seen)
    try:
        first = asyncio.run(assistant.invoke("one", "s1"))
        assert first.kind == "reply"
        assert first.data["reply"] == {"text": "one", "count": 1}
        assert first.data["thread_id"] == "s1"
        assert seen[0]["history"] == []
        assert seen[0]["state"] is None

        second = asyncio.run(assistant.invoke("two", "s1"))
        assert second.data["reply"]["count"] == 2
        assert second.data["thread_id"] == "s1"
        assert [item["role"] for item in seen[1]["history"]] == [
            "user",
            "assistant",
        ]
        prior = seen[1]["state"]
        assert prior is not None
        prior_answer = prior["answer"]
        assert (
            prior_answer.count
            if hasattr(prior_answer, "count")
            else prior_answer["count"]
        ) == 1

        asyncio.run(assistant.aclear("s1"))
        third = asyncio.run(assistant.invoke("three", "s1"))
        assert third.data["reply"]["count"] == 1
        assert seen[2]["history"] == []
        assert seen[2]["state"] is None
        assert assistant.history("s1")[-1]["text"] == "three"
    finally:
        assistant.close()

    # Default turn mode keeps the legacy per-turn thread isolation.
    turn_assistant = _counter_assistant(thread_mode="turn")
    try:
        a = asyncio.run(turn_assistant.invoke("a", "s2"))
        b = asyncio.run(turn_assistant.invoke("b", "s2"))
        assert a.data["thread_id"] != b.data["thread_id"]
        assert b.data["reply"]["count"] == 1
    finally:
        turn_assistant.close()


def test_chat_assistant_session_lock_serializes_concurrent_turns() -> None:
    active = 0
    max_active = 0

    @assistant_state(provenance=False, outbox=False)
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    tg = TypedGraph(State)

    @tg.typed_node
    async def handle(question: Question, answer: Answer | None) -> Answer:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        return Answer(
            text=question.text,
            count=(answer.count if answer is not None else 0) + 1,
        )

    tg.add_edge(START, "handle").add_edge("handle", END)
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        output_field="answer",
        thread_mode="session",
        trace_store=":memory:",
    )

    async def run_both() -> list[ChatEvent]:
        return await asyncio.gather(
            assistant.invoke("a", "same"),
            assistant.invoke("b", "same"),
        )

    try:
        results = asyncio.run(run_both())
        assert all(event.kind == "reply" for event in results)
        assert sorted(event.data["reply"]["count"] for event in results) == [1, 2]
        assert max_active == 1
    finally:
        assistant.close()


def _hitl_assistant(**kwargs: Any) -> ChatAssistant:
    @assistant_state(provenance=False, outbox=False)
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    tg = TypedGraph(State)

    @tg.typed_node
    def handle(question: Question) -> Answer:
        if question.text != "help":
            return Answer(text="direct:" + question.text)
        reply = ask(
            ClarifyRequest(question="which?"),
            response_model=ClarifyReply,
            kind="clarify",
        )
        return Answer(text=reply.text)

    tg.add_edge(START, "handle").add_edge("handle", END)
    return ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        output_field="answer",
        trace_store=":memory:",
        thread_mode="session",
        **kwargs,
    )


def test_chat_assistant_pending_guard_and_secret_sanitization() -> None:
    assistant = _hitl_assistant(
        exclude_request_keys=("api_token", "token"),
        persist_context=False,
    )
    try:
        request = {
            "user": {"uid": "u1"},
            "api_token": "secret-token-123",
            "nested": {"token": "nested-secret-456", "ok": 1},
        }
        first = asyncio.run(assistant.invoke("help", "hitl", request=request))
        assert first.kind == "question"
        pending = assistant.pending_questions(session_id="hitl")
        assert len(pending) == 1
        record = pending[0]
        dumped = json.dumps(record)
        assert "secret-token-123" not in dumped
        assert "nested-secret-456" not in dumped
        assert "api_token" not in dumped
        assert "context" not in record

        trace = assistant.store.get_trace(str(first.data["trace_id"]))
        assert trace is not None
        trace_dump = json.dumps(trace)
        assert "secret-token-123" not in trace_dump
        assert "nested-secret-456" not in trace_dump

        with pytest.raises(ValueError, match="pending question"):
            asyncio.run(assistant.invoke("again", "hitl"))
        events = asyncio.run(
            _collect(assistant.answer(str(first.data["thread_id"]), text="answer"))
        )
        assert events[-1].kind == "reply"
        assert events[-1].message == "answer"
        assert assistant.pending_questions(session_id="hitl") == []
        after = asyncio.run(assistant.invoke("next", "hitl"))
        assert after.kind == "reply"
        assert after.message == "direct:next"
    finally:
        assistant.close()

    # Explicit request_filter controls the persisted/traced request shape.
    filtered = _hitl_assistant(
        request_filter=lambda raw: {"user": raw.get("user")},
    )
    try:
        request = {"user": {"uid": "u2"}, "api_token": "hidden", "extra": 1}
        asyncio.run(filtered.invoke("help", "hitl2", request=request))
        pending = filtered.pending_questions(session_id="hitl2")[0]
        turn_request = pending["turn_request"]
        assert set(turn_request) == {"user"}
        assert "hidden" not in json.dumps(pending)
    finally:
        filtered.close()


def test_chat_assistant_custom_events_reply_metadata_and_transport_hooks() -> None:
    @assistant_state(provenance=False, outbox=False)
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    tg = TypedGraph(State)

    @tg.typed_node
    def handle(question: Question) -> Answer:
        emit(
            {
                "kind": "status",
                "message": "Working",
                "data": {"progress": 1},
                "extra": "kept",
            }
        )
        emit({"stage": "legacy", "label": "Legacy stage", "extra": 2})
        return Answer(text="ok:" + question.text)

    tg.add_edge(START, "handle").add_edge("handle", END)

    def metadata_builder(_values: Any, payload: Any) -> dict[str, Any]:
        return {"contract": json.dumps({"answer": payload["text"]})}

    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        output_field="answer",
        trace_store=":memory:",
        thread_mode="session",
        exclude_request_keys=("api_token",),
        reply_metadata_builder=metadata_builder,
    )
    try:
        events = asyncio.run(_collect(assistant.stream("hi", "meta")))
        status = next(event for event in events if event.kind == "status")
        assert status.message == "Working"
        assert status.data["progress"] == 1
        assert status.data["extra"] == "kept"
        legacy = next(event for event in events if event.kind == "stage")
        assert legacy.message == "Legacy stage"
        assert legacy.data["stage"] == "legacy"
        assert legacy.data["extra"] == 2
        reply = next(event for event in events if event.kind == "reply")
        assert json.loads(reply.data["metadata"]["contract"]) == {"answer": "ok:hi"}
        history = assistant.history("meta")
        assert json.loads(history[-1]["metadata"]["contract"]) == {"answer": "ok:hi"}

        def sse_encoder(event: ChatEvent) -> Any:
            if event.kind in {"status", "stage"}:
                return SseFrame(event="status", data={"message": event.message})
            if event.kind == "reply":
                contract = event.data.get("metadata", {}).get("contract")
                return [
                    SseFrame(
                        event="content",
                        data={"reply": event.message, "contract": contract},
                    ),
                    SseFrame(event="done", data={}),
                ]
            if event.kind == "error":
                return [
                    SseFrame(event="error", data={"message": event.message}),
                    SseFrame(event="done", data={}),
                ]
            return None

        def json_builder(event: ChatEvent, _session_id: str) -> Any:
            return {
                "reply": event.message,
                "contract": event.data.get("metadata", {}).get("contract"),
            }

        def history_projector(session_id: str, messages: list[dict[str, Any]]) -> Any:
            rendered = []
            for item in messages:
                row = {"role": item["role"], "text": item["text"]}
                contract = (item.get("metadata") or {}).get("contract")
                if item["role"] == "assistant" and contract:
                    row["contract"] = contract
                rendered.append(row)
            return {"session_id": session_id, "messages": rendered}

        app = create_chat_app(
            assistant,
            title="Transport",
            chat_prefix="/api",
            chat_routes=ChatRoutes(
                chat="/chat",
                stream="/chat/stream",
                answer="/chat/answer",
                history="/runs/{session_id}",
                clear="/runs/{session_id}",
                health=None,
                chat_message_field="query",
                stream_message_field="message",
                default_session_id="default",
            ),
            request_factory=lambda request: {
                "api_token": "should-not-leak",
                "user": "u1",
            },
            sse_encoder=sse_encoder,
            json_builder=json_builder,
            history_projector=history_projector,
        )
        with TestClient(app) as client:
            json_response = client.post("/api/chat", json={"query": "json"})
            assert json_response.status_code == 200
            payload = json_response.json()
            assert payload["reply"] == "ok:json"
            assert json.loads(payload["contract"]) == {"answer": "ok:json"}
            assert client.post("/api/chat", json={}).status_code == 422

            stream_response = client.post(
                "/api/chat/stream",
                json={"message": "stream", "session_id": "st"},
            )
            assert stream_response.status_code == 200
            text = stream_response.text
            assert "event: status" in text
            assert "event: content" in text
            assert "event: done" in text
            assert "ok:stream" in text
            assert (
                client.post(
                    "/api/chat/stream", json={"query": "wrong-field"}
                ).status_code
                == 422
            )

            history_response = client.get("/api/runs/st")
            assert history_response.status_code == 200
            messages = history_response.json()["messages"]
            assert messages[0] == {"role": "user", "text": "stream"}
            assert messages[-1]["role"] == "assistant"
            assert messages[-1]["text"] == "ok:stream"
            assert json.loads(messages[-1]["contract"]) == {"answer": "ok:stream"}
            assert client.delete("/api/runs/st").json() == {"ok": True}
            assert client.get("/api/runs/st").json()["messages"] == []

            for item in assistant.store.list_traces(limit=20):
                trace = assistant.store.get_trace(item["id"])
                if trace is not None:
                    assert "should-not-leak" not in json.dumps(trace)
    finally:
        assistant.close()


class _KnowledgeService:
    def __init__(self, value: str) -> None:
        self.value = value

    def search(self, query: str) -> str:
        return f"{self.value}:{query}"


def test_tool_di_hidden_schema_registry_scope_and_metadata() -> None:
    @tool(
        inject_plain_classes=True,
        title="Search knowledge",
        group="knowledge",
        tags=["kb"],
        keywords=("docs", "rag"),
        when_to_use="For documentation questions.",
        mutating=False,
        requires_approval=False,
        schema_version="1",
        max_observation_chars=500,
        keep_recent_observations=2,
    )
    def search_tool(
        query: str,
        service: Annotated[_KnowledgeService, Inject()],
        optional: _KnowledgeService | None = None,
    ) -> str:
        """Search docs."""
        suffix = "" if optional is None else f"+{optional.value}"
        return service.search(query) + suffix

    assert list(search_tool.args_schema.model_json_schema()["properties"]) == ["query"]
    assert search_tool.title == "Search knowledge"
    assert search_tool.group == "knowledge"
    assert search_tool.keywords == ("docs", "rag")
    assert search_tool.when_to_use == "For documentation questions."
    assert search_tool.mutating is False
    assert search_tool.requires_approval is False
    assert search_tool.schema_version == "1"
    assert search_tool.max_observation_chars == 500
    assert search_tool.keep_recent_observations == 2

    registry = ResourceRegistry()
    registry.register(_KnowledgeService, _KnowledgeService("main"))
    with pytest.raises(Exception, match="Missing resource"):
        search_tool.invoke({"query": "q"})
    with use_resources(registry):
        assert search_tool.invoke({"query": "q"}) == "main:q+main"
        with resource_scope({_KnowledgeService: _KnowledgeService("override")}):
            assert search_tool.invoke({"query": "q"}) == "override:q+override"

    bound = ResourceRegistry()
    bound.register(_KnowledgeService, _KnowledgeService("bound"))

    @tool(resources=bound, inject_plain_classes=True)
    async def async_search(query: str, service: _KnowledgeService) -> str:
        """Async search."""
        return service.search(query)

    assert list(async_search.args_schema.model_json_schema()["properties"]) == ["query"]
    assert asyncio.run(async_search.ainvoke({"query": "a"})) == "bound:a"

    cleaned: list[str] = []

    def provider() -> Any:
        try:
            yield "dep-value"
        finally:
            cleaned.append("closed")

    @tool
    def dep_tool(query: str, value: Annotated[str, Depends(provider)]) -> str:
        """Dep tool."""
        return f"{query}:{value}"

    assert list(dep_tool.args_schema.model_json_schema()["properties"]) == ["query"]
    assert dep_tool.invoke({"query": "x"}) == "x:dep-value"
    assert cleaned == ["closed"]

    catalog = ToolCatalog(tools=[search_tool], resources=registry)
    assert catalog.invoke_tool_sync("search_tool", {"query": "cat"}) == "main:cat+main"
    assert (
        asyncio.run(catalog.ainvoke_tool("search_tool", {"query": "cat"}))
        == "main:cat+main"
    )

    @tool
    def agent_search(
        query: str, service: Annotated[_KnowledgeService, Inject()]
    ) -> str:
        """Search from an agent."""
        return service.search(query)

    call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "agent_search",
                "args": {"query": "agent"},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )
    graph = create_agent(
        scripted_agent_model([call, AIMessage(content="done")]),
        tools=[agent_search],
        checkpointer=InMemorySaver(),
    )
    agent_registry = ResourceRegistry()
    agent_registry.register(_KnowledgeService, _KnowledgeService("agent-svc"))
    assistant = ChatAssistant.from_agent(
        graph,
        resources=agent_registry,
        trace_store=":memory:",
    )
    try:
        result = asyncio.run(assistant.invoke("search", "tool-session"))
        assert result.kind == "reply"
        assert result.data["tool_runs"][0]["tool"] == "agent_search"
    finally:
        assistant.close()


def test_chat_assistant_awaits_async_outbox_dispatcher() -> None:
    @assistant_state(provenance=False, outbox=True)
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    tg = TypedGraph(State)
    delivered: list[str] = []

    @tg.typed_node
    def handle(question: Question, outbox: Outbox) -> Answer:
        outbox.act("notify", key="once", payload={"text": question.text})
        return Answer(text="A:" + question.text)

    tg.add_edge(START, "handle").add_edge("handle", END)

    async def async_dispatch(action: Any) -> None:
        await asyncio.sleep(0)
        delivered.append(str(action.kind))

    tg.register_dispatcher("notify", async_dispatch)
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        output_field="answer",
        trace_store=":memory:",
        thread_mode="session",
    )
    try:
        event = asyncio.run(assistant.invoke("hello", "outbox"))
        assert event.kind == "reply"
        assert event.message == "A:hello"
        assert event.data["outbox_warning"] is None
        assert delivered == ["notify"]
    finally:
        assistant.close()
