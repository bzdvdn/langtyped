from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from examples.knowledge_rag.assistant import run_assistant_demo
from examples.knowledge_rag.web import create_app
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _quiet_checkpoint_warnings() -> Any:
    logger = logging.getLogger("langgraph.checkpoint.serde.jsonplus")
    old = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(old)


def _events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def _of_kind(events: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    return next(event for event in events if event["kind"] == kind)


def test_rag_assistant_demo_cites_sources_and_traces_rag_steps() -> None:
    result = run_assistant_demo()
    reply = result["reply"]
    assert reply["used_tools"] is True
    assert "30 days" in reply["text"]
    assert "docs/refund.md" in reply["citations"]
    assert {"node", "llm", "tool"} <= set(result["span_kinds"])
    assert {"embedding", "index", "retriever"} <= set(result["span_kinds"])
    assert {"run_agent", "search_handbook", "knowledge.query"} <= set(
        result["span_names"]
    )
    assert result["trace_id"]


def test_rag_assistant_fastapi_sse_citations_traces_and_knowledge_ui() -> None:
    with TestClient(create_app(trace_store=":memory:")) as client:
        html = client.get("/").text
        assert "Knowledge RAG" in html
        assert "/traces" in html

        status = client.get("/api/knowledge/status").json()
        assert status["total_sources"] == 1
        assert status["sources"][0]["source_id"] == "handbook"
        assert client.get("/knowledge").status_code == 200

        response = client.post(
            "/api/chat",
            json={
                "message": "Do refunds over $200 need manager approval?",
                "session_id": "rag-web",
            },
        )
        assert response.status_code == 200
        events = _events(response.text)
        assert any(event["kind"] == "stage" for event in events)
        reply_event = _of_kind(events, "reply")
        data = reply_event["data"]
        assert data["reply"]["used_tools"] is True
        assert "docs/refund.md" in data["reply"]["citations"]
        assert "manager approval" in data["reply"]["text"].lower()
        assert data["trace_id"]

        trace = client.get("/api/traces/" + data["trace_id"]).json()
        span_names = {span["name"] for span in trace["spans"]}
        span_kinds = {span["kind"] for span in trace["spans"]}
        assert {"run_agent", "search_handbook", "knowledge.query"} <= span_names
        assert {"node", "tool", "retriever", "embedding", "index"} <= span_kinds

        history = client.get("/api/history?session_id=rag-web").json()["messages"]
        assert [item["role"] for item in history] == ["user", "assistant"]
        assert client.get("/traces").status_code == 200
        assert (
            client.get("/api/knowledge/search", params={"q": "refund"}).json()["count"]
            >= 1
        )
