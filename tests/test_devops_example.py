from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from examples.devops.web import create_app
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


def test_devops_fastapi_console_clarify_approval_guardrail_and_permissions() -> None:
    with TestClient(create_app(trace_store=":memory:", offline=True)) as client:
        assert client.get("/api/health").json() == {"ok": True}
        assert client.get("/api/config").json()["llm"]["enabled"] is False
        assert client.get("/api/config").json()["llm"]["provider"] == "offline"
        users = client.get("/api/users").json()["users"]
        assert {item["username"] for item in users} == {"admin1", "admin2"}
        assert "DevOps Assistant" in client.get("/").text

        # Clarification HITL: k8s diagnosis asks for namespace, then resumes.
        response = client.post(
            "/api/chat",
            json={"message": "pods are crashlooping", "session_id": "s-clarify"},
            headers={"X-User": "admin1"},
        )
        events = _events(response.text)
        assert any(event["kind"] == "stage" for event in events)
        question = _of_kind(events, "question")
        assert "namespace" in question["message"].lower()
        resumed = client.post(
            "/api/answer",
            json={"thread_id": question["data"]["thread_id"], "text": "production"},
            headers={"X-User": "admin1"},
        )
        reply = _of_kind(_events(resumed.text), "reply")
        data = reply["data"]
        assert "crashlooping" in data["reply"]["text"]
        assert "production" in data["reply"]["text"]
        assert data["trace_id"]
        assert data["provenance_records"] >= 4
        assert data["state_hash"]
        trace = client.get("/api/traces/" + data["trace_id"]).json()
        span_names = {span["name"] for span in trace["spans"]}
        assert {"k8s_diagnose", "respond_k8s"} <= span_names
        assert "respond" not in span_names
        flow = {item["artifact"]: item for item in trace["artifact_flow"]}
        assert "K8sSnapshot" in flow
        assert [item["name"] for item in flow["K8sSnapshot"]["producers"]] == [
            "k8s_diagnose"
        ]
        assert [item["name"] for item in flow["K8sSnapshot"]["consumers"]] == [
            "respond_k8s"
        ]
        assert "Intent" in flow
        assert {item["name"] for item in flow["Intent"]["consumers"]} == {
            "k8s_diagnose",
            "respond_k8s",
        }
        assert [item["name"] for item in flow["ChatReply"]["producers"]] == [
            "respond_k8s"
        ]
        assert flow["ChatReply"]["initial"] is False
        columns = client.get("/api/columns").json()
        assert [item["label"] for item in columns["items"]] == [
            "Question",
            "Intent",
            "Tool",
            "LLM",
            "Reply",
        ]
        assert trace["fields"]["Question"] == "pods are crashlooping"
        assert trace["fields"]["Intent"] == "k8s"
        assert trace["fields"]["Tool"] == "kubectl get pods"
        assert trace["fields"]["LLM"] == "offline"
        assert "production" in trace["fields"]["Reply"]
        assert trace["tool_spans"] == 1
        tool_spans = [span for span in trace["spans"] if span["kind"] == "tool"]
        assert tool_spans and tool_spans[0]["name"] == "kubectl get pods"
        assert tool_spans[0]["input"] == {"namespace": "production"}
        assert tool_spans[0]["output"]["namespace"] == "production"
        node_spans = {
            span["name"]: span["id"]
            for span in trace["spans"]
            if span["kind"] == "node"
        }
        assert tool_spans[0]["parent_id"] == node_spans["k8s_diagnose"]
        span_names_in_order = [span["name"] for span in trace["spans"]]
        assert span_names_in_order.index("k8s_diagnose") < span_names_in_order.index(
            "kubectl get pods"
        )
        notes = client.get("/api/notes", headers={"X-User": "admin1"}).json()["entries"]
        assert notes and "crashlooping" in notes[-1]["summary"]

        # Approval HITL: restart requires CHG ticket and explicit approval.
        events = _events(
            client.post(
                "/api/chat",
                json={
                    "message": "restart api in production CHG-2048",
                    "session_id": "s-approve",
                },
                headers={"X-User": "admin1"},
            ).text
        )
        approval = _of_kind(events, "approval")
        assert "restart" in approval["data"]["request"]["title"].lower()
        assert "production" in approval["data"]["request"]["title"].lower()
        accepted = client.post(
            "/api/answer",
            json={
                "thread_id": approval["data"]["thread_id"],
                "approved": True,
                "note": "change window approved",
            },
            headers={"X-User": "admin1"},
        )
        reply = _of_kind(_events(accepted.text), "reply")
        assert "restart" in reply["data"]["reply"]["text"].lower()
        assert "api" in reply["data"]["reply"]["text"]

        # Declined approval is recorded honestly.
        events = _events(
            client.post(
                "/api/chat",
                json={
                    "message": "restart api in production CHG-77",
                    "session_id": "s-decline",
                },
                headers={"X-User": "admin1"},
            ).text
        )
        approval = _of_kind(events, "approval")
        declined = client.post(
            "/api/answer",
            json={
                "thread_id": approval["data"]["thread_id"],
                "approved": False,
                "note": "freeze window",
            },
            headers={"X-User": "admin1"},
        )
        reply = _of_kind(_events(declined.text), "reply")
        assert "declined" in reply["data"]["reply"]["text"].lower()
        assert "freeze window" in reply["data"]["reply"]["text"]

        # Guardrail blocks destructive production change without CHG ticket.
        events = _events(
            client.post(
                "/api/chat",
                json={
                    "message": "restart api in production",
                    "session_id": "s-guard",
                },
                headers={"X-User": "admin1"},
            ).text
        )
        assert not any(event["kind"] == "approval" for event in events)
        reply = _of_kind(events, "reply")
        assert "guardrail" in reply["data"]["reply"]["text"].lower()
        assert "CHG" in reply["data"]["reply"]["text"]

        # GitLab specialist works for both roles.
        events = _events(
            client.post(
                "/api/chat",
                json={
                    "message": "show merge requests in platform/api",
                    "session_id": "s-gitlab",
                },
                headers={"X-User": "admin2"},
            ).text
        )
        reply = _of_kind(events, "reply")
        assert "platform/api" in reply["data"]["reply"]["text"]
        assert "!42" in reply["data"]["reply"]["text"]

        # Ansible is allowed for admin1 and denied for analyst admin2.
        events = _events(
            client.post(
                "/api/chat",
                json={
                    "message": "run playbook deploy.yml on web hosts",
                    "session_id": "s-ansible",
                },
                headers={"X-User": "admin1"},
            ).text
        )
        reply = _of_kind(events, "reply")
        assert "ok=4" in reply["data"]["reply"]["text"]

        events = _events(
            client.post(
                "/api/chat",
                json={
                    "message": "run playbook deploy.yml on web hosts",
                    "session_id": "s-ansible-denied",
                },
                headers={"X-User": "admin2"},
            ).text
        )
        reply = _of_kind(events, "reply")
        assert "access denied" in reply["data"]["reply"]["text"].lower()

        approval_404 = client.post(
            "/api/answer", json={"thread_id": "missing", "approved": True}
        )
        assert approval_404.status_code == 404
        unknown_chat = client.post(
            "/api/chat",
            json={"message": "hello"},
            headers={"X-User": "unknown"},
        )
        assert unknown_chat.status_code == 401
        traces = client.get("/api/traces?limit=50").json()
        assert len(traces) >= 5
        unknown = client.get("/api/notes", headers={"X-User": "unknown"})
        assert unknown.status_code == 401
