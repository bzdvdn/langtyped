from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from examples.support_chat.web import create_app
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


def test_support_chat_fastapi_scenarios_approval_and_audit() -> None:
    with TestClient(create_app(trace_store=":memory:")) as client:
        assert client.get("/api/health").json() == {"ok": True}
        html = client.get("/").text
        assert "Northstar Support" in html

        # Auto-approved refund: no interrupt, stages streamed, provenance + trace.
        response = client.post(
            "/api/chat",
            json={
                "message": "Where is my refund for ORD-1042?",
                "session_id": "s-auto",
            },
        )
        assert response.status_code == 200
        events = _events(response.text)
        assert any(event["kind"] == "stage" for event in events)
        assert not any(event["kind"] == "approval" for event in events)
        reply = _of_kind(events, "reply")
        data = reply["data"]
        assert data["reply"]["approved"] is True
        assert "$89.00" in data["reply"]["text"]
        assert "ORD-1042" in data["reply"]["text"]
        assert data["trace_id"]
        assert data["provenance_records"] >= 4
        assert data["state_hash"]
        trace = client.get("/api/traces/" + data["trace_id"]).json()
        span_names = {span["name"] for span in trace["spans"]}
        assert {"fetch_order", "retrieve_policy", "decide", "finalize"} <= span_names
        columns = client.get("/api/columns").json()
        assert [item["label"] for item in columns["items"]] == [
            "Question",
            "Order",
            "Reply",
        ]
        assert trace["fields"]["Question"] == "Where is my refund for ORD-1042?"
        assert trace["fields"]["Order"] == "ORD-1042"
        assert "$89.00" in trace["fields"]["Reply"]

        # High amount requires manager approval; approve resumes and sends reply.
        events = _events(
            client.post(
                "/api/chat",
                json={"message": "Can I refund ORD-2087?", "session_id": "s-approve"},
            ).text
        )
        approval = _of_kind(events, "approval")
        assert approval["data"]["request"]["order_id"] == "ORD-2087"
        assert approval["data"]["request"]["amount_cents"] == 34900
        resumed = client.post(
            "/api/answer",
            json={
                "thread_id": approval["data"]["thread_id"],
                "approved": True,
                "note": "good will",
            },
        )
        reply = _of_kind(_events(resumed.text), "reply")
        assert reply["data"]["reply"]["approved"] is True
        assert "$349.00" in reply["data"]["reply"]["text"]
        assert "manager" in reply["data"]["reply"]["text"].lower()
        assert "good will" in reply["data"]["reply"]["text"]
        approved_trace = client.get("/api/traces/" + reply["data"]["trace_id"]).json()
        assert approved_trace["fields"]["Question"] == "Can I refund ORD-2087?"
        assert approved_trace["fields"]["Order"] == "ORD-2087"
        assert "$349.00" in approved_trace["fields"]["Reply"]

        # Manager decline path.
        events = _events(
            client.post(
                "/api/chat",
                json={"message": "Refund ORD-2087", "session_id": "s-decline"},
            ).text
        )
        approval = _of_kind(events, "approval")
        declined = client.post(
            "/api/answer",
            json={
                "thread_id": approval["data"]["thread_id"],
                "approved": False,
                "note": "outside promo",
            },
        )
        reply = _of_kind(_events(declined.text), "reply")
        assert reply["data"]["reply"]["approved"] is False
        assert "declined" in reply["data"]["reply"]["text"].lower()
        assert "outside promo" in reply["data"]["reply"]["text"]

        # Policy denial, in-transit, and not-found paths.
        for message, expected in [
            ("Refund ORD-3301 please", "outside our 30-day refund window"),
            ("Status of ORD-4410?", "in transit"),
            ("Refund ORD-9999", "couldn't find that order"),
        ]:
            events = _events(
                client.post(
                    "/api/chat",
                    json={"message": message, "session_id": "s-edge"},
                ).text
            )
            assert not any(event["kind"] == "approval" for event in events)
            reply = _of_kind(events, "reply")
            assert reply["data"]["reply"]["approved"] is False
            assert expected in reply["data"]["reply"]["text"]

        history = client.get("/api/history?session_id=s-auto").json()["messages"]
        assert [item["role"] for item in history] == ["user", "assistant"]

        bad = client.post("/api/answer", json={"thread_id": "x", "approved": "yes"})
        assert bad.status_code == 422
        missing = client.post(
            "/api/answer", json={"thread_id": "missing", "approved": True}
        )
        assert missing.status_code == 404
        trace_page = client.get("/traces")
        assert trace_page.status_code == 200
        assert "fast_assistant traces" in trace_page.text
        traces = client.get("/api/traces?limit=50").json()
        assert len(traces) >= 5
