from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from examples.support.assistant import build_components
from examples.support.demo import run_demo
from examples.support.instrumentation import TracedOrderRepository
from examples.support.models import Reply
from examples.support.polish import Polisher, polish_is_safe
from examples.support.receipts import build_receipt
from examples.support.scenarios import SCENARIOS
from examples.support.scenarios import graph as scenario_graph
from examples.support.services import Clock, OrderRepository
from examples.support.web import create_app
from fastapi.testclient import TestClient

from langtyped import ChatEvent, Tracer, TraceStore
from langtyped.check import run_check


@pytest.fixture(autouse=True)
def _quiet_checkpoint_warnings() -> Any:
    logger = logging.getLogger("langgraph.checkpoint.serde.jsonplus")
    old = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(old)


class FakeClock(Clock):
    def __init__(self, start: datetime | None = None) -> None:
        self.current = start or datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self.current

    def advance(self, **kwargs: Any) -> None:
        self.current = self.current + timedelta(**kwargs)


class FakeBackend:
    def __init__(self, reply: str | Exception | Any) -> None:
        self.reply = reply
        self.calls = 0

    @property
    def enabled(self) -> bool:
        return True

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "provider": "fake",
            "model": "fake-polisher",
            "base_url": "",
            "timeout_s": 0.0,
        }

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 300,
        temperature: float = 0.0,
    ) -> str:
        self.calls += 1
        draft = str(messages[-1]["content"]).split("Draft reply:\n", 1)[-1]
        if isinstance(self.reply, Exception):
            raise self.reply
        if callable(self.reply):
            return str(self.reply(draft))
        return str(self.reply)


async def _events(events: Any) -> list[ChatEvent]:
    return [event async for event in events]


def _parse_sse(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def _kind(events: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    return next(event for event in events if event["kind"] == kind)


def test_support_auto_refund_trace_knowledge_receipt_and_ledger() -> None:
    comps = build_components(trace_store=":memory:", offline=True)
    assistant = comps.assistant
    try:
        event = asyncio.run(
            assistant.invoke("Where is my refund for ORD-1042?", "s-auto")
        )
        assert event.kind == "reply"
        reply = Reply.model_validate(event.data["reply"])
        assert reply.approved is True
        assert reply.amount_cents == 8900
        assert reply.order_id == "ORD-1042"
        assert reply.refund_key == "refund:ORD-1042"
        assert reply.approval_state == "not_required"
        assert reply.policy_version == comps.policies.policy_version
        assert reply.decision_hash
        assert reply.citations == ["policy.md"]
        assert reply.polish == "deterministic"
        assert "$89.00" in event.message and "ORD-1042" in event.message
        tool_runs = event.data["tool_runs"]
        assert tool_runs and tool_runs[0]["name"] == "orders.lookup"
        assert tool_runs[0]["ok"] is True
        assert tool_runs[0]["step"] == "fetch_order"
        assert tool_runs[0]["input"] == {"text": "Where is my refund for ORD-1042?"}

        trace_id = str(event.data["trace_id"])
        trace = assistant.store.get_trace(trace_id)
        assert trace is not None
        span_names = {span["name"] for span in trace["spans"]}
        assert {"fetch_order", "retrieve_policy", "decide", "finalize"} <= span_names
        assert "orders.lookup" in span_names
        assert "knowledge.query" in span_names
        kinds = {span["kind"] for span in trace["spans"]}
        assert {"tool", "retriever", "embedding", "index"} <= kinds
        flow = {item["artifact"]: item for item in trace["artifact_flow"]}
        assert {"Question", "Order", "Policy", "Decision", "Reply"} <= set(flow)
        assert flow["Decision"]["producers"][0]["name"] == "decide"

        receipt = comps.receipts.get("s-auto")
        assert receipt is not None
        assert receipt.state_hash == event.data["state_hash"]
        assert receipt.provenance_records == event.data["provenance_records"]
        assert receipt.approval_state == "not_required"
        assert receipt.ledger is not None
        assert receipt.ledger.refund_key == "refund:ORD-1042"
        assert receipt.provider == "offline"
        assert receipt.model == "deterministic"
        assert receipt.prompt_version == "support-reply-v1"
        assert receipt.code_version
        assert "$89.00" in receipt.summary()
        assert comps.ledger.get("refund:ORD-1042") == receipt.ledger
        assert comps.ledger.count() == 1
    finally:
        assistant.close()


def test_support_denied_in_transit_and_unknown_paths() -> None:
    comps = build_components(trace_store=":memory:", offline=True)
    assistant = comps.assistant
    try:
        cases = [
            ("Refund ORD-3301 please", "ORD-3301", "outside the 30-day refund window"),
            ("Status of ORD-4410?", "ORD-4410", "in transit"),
            ("Refund ORD-9999", "ORD-9999", "couldn't find order ORD-9999"),
        ]
        for index, (message, order_id, expected) in enumerate(cases):
            event = asyncio.run(assistant.invoke(message, f"s-edge-{index}"))
            reply = Reply.model_validate(event.data["reply"])
            assert event.kind == "reply"
            assert reply.approved is False
            assert reply.order_id == order_id
            assert expected in event.message
            receipt = comps.receipts.get(f"s-edge-{index}")
            assert receipt is not None
            assert receipt.approved is False
            assert receipt.ledger is None
        assert comps.ledger.count() == 0
    finally:
        assistant.close()


def test_support_approval_decline_duplicate_stale_and_expiry() -> None:
    # Decline then valid approval, then a duplicate approved refund reuses key.
    comps = build_components(trace_store=":memory:", offline=True)
    assistant = comps.assistant
    try:
        declined = asyncio.run(assistant.invoke("Can I refund ORD-2087?", "s-decline"))
        assert declined.kind == "approval"
        request = declined.data["request"]
        assert request["title"] == "Approve $349.00 refund for ORD-2087?"
        assert request["decision_hash"]
        assert request["expires_at"]
        response = asyncio.run(
            _events(
                assistant.answer(
                    str(declined.data["thread_id"]),
                    approved=False,
                    note="outside promo",
                )
            )
        )
        declined_reply = Reply.model_validate(response[-1].data["reply"])
        assert declined_reply.approved is False
        assert declined_reply.approval_state == "rejected"
        assert "outside promo" in declined_reply.text
        assert comps.ledger.count() == 0
        decline_receipt = comps.receipts.get("s-decline")
        assert decline_receipt is not None and decline_receipt.ledger is None

        approved = asyncio.run(assistant.invoke("Can I refund ORD-2087?", "s-approve"))
        assert approved.kind == "approval"
        resumed = asyncio.run(
            _events(
                assistant.answer(
                    str(approved.data["thread_id"]),
                    approved=True,
                    note="good will",
                )
            )
        )
        reply = Reply.model_validate(resumed[-1].data["reply"])
        assert reply.approved is True
        assert reply.approval_state == "approved"
        assert reply.refund_key == "refund:ORD-2087"
        assert reply.amount_cents == 34900
        assert "good will" in reply.text and "$349.00" in reply.text
        receipt = comps.receipts.get("s-approve")
        assert receipt is not None
        assert receipt.approval_state == "approved"
        assert receipt.approval_note == "good will"
        assert receipt.ledger is not None
        assert comps.ledger.count() == 1
        first_intent = comps.ledger.get("refund:ORD-2087")
        assert first_intent is not None

        duplicate = asyncio.run(
            assistant.invoke("I still need ORD-2087 refunded", "s-dup")
        )
        assert duplicate.kind == "approval"
        duplicate_resumed = asyncio.run(
            _events(
                assistant.answer(
                    str(duplicate.data["thread_id"]),
                    approved=True,
                    note="second approval",
                )
            )
        )
        duplicate_reply = Reply.model_validate(duplicate_resumed[-1].data["reply"])
        assert duplicate_reply.approved is True
        assert duplicate_reply.refund_key == "refund:ORD-2087"
        assert comps.ledger.count() == 1
        assert comps.ledger.get("refund:ORD-2087") == first_intent
        duplicate_receipt = comps.receipts.get("s-dup")
        assert duplicate_receipt is not None
        assert duplicate_receipt.ledger == first_intent
    finally:
        assistant.close()

    # Stale approval: policy changes between approval request and resume.
    stale_comps = build_components(trace_store=":memory:", offline=True)
    stale_assistant = stale_comps.assistant
    try:
        first = asyncio.run(stale_assistant.invoke("Can I refund ORD-2087?", "s-stale"))
        assert first.kind == "approval"
        old_request = first.data["request"]
        stale_comps.policies.update_rules(approval_threshold_cents=10000)
        resumed = asyncio.run(
            _events(
                stale_assistant.answer(
                    str(first.data["thread_id"]),
                    approved=True,
                    note="too late",
                )
            )
        )
        stale_reply = Reply.model_validate(resumed[-1].data["reply"])
        assert stale_reply.approved is False
        assert stale_reply.approval_state == "stale"
        assert "stale" in stale_reply.text
        assert stale_reply.decision_hash == old_request["decision_hash"]
        assert stale_comps.ledger.count() == 0
        stale_receipt = stale_comps.receipts.get("s-stale")
        assert stale_receipt is not None
        assert stale_receipt.approval_state == "stale"
        assert stale_receipt.ledger is None
    finally:
        stale_assistant.close()

    # Expired approval: clock advances past the TTL between request and resume.
    clock = FakeClock()
    expired_comps = build_components(trace_store=":memory:", offline=True, clock=clock)
    expired_assistant = expired_comps.assistant
    try:
        first = asyncio.run(
            expired_assistant.invoke("Can I refund ORD-2087?", "s-expired")
        )
        assert first.kind == "approval"
        clock.advance(seconds=901)
        resumed = asyncio.run(
            _events(
                expired_assistant.answer(
                    str(first.data["thread_id"]),
                    approved=True,
                )
            )
        )
        expired_reply = Reply.model_validate(resumed[-1].data["reply"])
        assert expired_reply.approved is False
        assert expired_reply.approval_state == "expired"
        assert "expired" in expired_reply.text
        assert expired_comps.ledger.count() == 0
        expired_receipt = expired_comps.receipts.get("s-expired")
        assert expired_receipt is not None
        assert expired_receipt.approval_state == "expired"
        assert expired_receipt.ledger is None
    finally:
        expired_assistant.close()


def test_support_guarded_llm_polish_falls_back_on_unsafe_output() -> None:
    def run_with_backend(backend: FakeBackend) -> tuple[Reply, Any]:
        comps = build_components(
            trace_store=":memory:",
            offline=True,
            polisher=Polisher(backend),
        )
        try:
            event = asyncio.run(
                comps.assistant.invoke("Where is my refund for ORD-1042?", "s-llm")
            )
            reply = Reply.model_validate(event.data["reply"])
            receipt = build_receipt(
                session_id="s-llm",
                reply=reply,
                event_data=event.data,
                ledger=comps.ledger,
                polisher=comps.polisher,
                clock=comps.clock,
            )
            return reply, receipt
        finally:
            comps.assistant.close()

    valid_backend = FakeBackend(lambda draft: "Polished: " + draft)
    reply, receipt = run_with_backend(valid_backend)
    assert valid_backend.calls == 1
    assert reply.polish == "llm"
    assert reply.text.startswith("Polished:")
    assert "ORD-1042" in reply.text and "$89.00" in reply.text
    assert receipt.polish == "llm"
    assert receipt.provider == "fake"
    assert receipt.model == "fake-polisher"

    wrong_amount = FakeBackend(lambda draft: draft.replace("$89.00", "$999.00"))
    reply, receipt = run_with_backend(wrong_amount)
    assert reply.polish == "fallback"
    assert "$999.00" not in reply.text
    assert "$89.00" in reply.text
    assert receipt.polish == "fallback"

    dropped_order = FakeBackend("Polished: your refund is approved.")
    reply, _ = run_with_backend(dropped_order)
    assert reply.polish == "fallback"
    assert "ORD-1042" in reply.text

    failed_backend = FakeBackend(RuntimeError("provider down"))
    reply, receipt = run_with_backend(failed_backend)
    assert reply.polish == "fallback"
    assert "$89.00" in reply.text
    assert receipt.polish == "fallback"

    draft = (
        "Refund of $89.00 for order ORD-1042 is approved. "
        "Policy: refunds within 30 days."
    )
    assert polish_is_safe("Polished: " + draft, draft) is True
    assert polish_is_safe(draft.replace("$89.00", "$98.00"), draft) is False
    assert polish_is_safe(draft.replace("ORD-1042", "ORD-9999"), draft) is False
    assert polish_is_safe(draft + " Fees bring it to $1,000.00.", draft) is False
    assert polish_is_safe(draft + " Also €89.00.", draft) is False
    assert polish_is_safe(draft + " The $89.00 refund is approved.", draft) is False
    assert polish_is_safe("", draft) is False


def test_support_web_app_receipt_ledger_columns_and_approval() -> None:
    with TestClient(
        create_app(
            trace_store=":memory:",
            ledger_db=":memory:",
            offline=True,
        )
    ) as client:
        assert client.get("/api/health").json() == {"ok": True}
        root = client.get("/").text
        assert "Northstar Support" in root
        config = client.get("/api/support/config").json()
        assert config["llm"]["enabled"] is False
        assert config["policy"]["window_days"] == 30
        assert config["policy"]["approval_threshold_cents"] == 20000
        assert config["policy_version"]

        response = client.post(
            "/api/chat",
            json={
                "message": "Where is my refund for ORD-1042?",
                "session_id": "web-auto",
            },
        )
        assert response.status_code == 200
        events = _parse_sse(response.text)
        assert any(event["kind"] == "stage" for event in events)
        reply = _kind(events, "reply")
        assert "$89.00" in reply["data"]["reply"]["text"]
        assert reply["data"]["state_hash"]

        receipt = client.get("/api/support/receipt/web-auto").json()
        assert receipt["approval_state"] == "not_required"
        assert receipt["ledger"]["refund_key"] == "refund:ORD-1042"
        assert receipt["state_hash"] == reply["data"]["state_hash"]
        assert receipt["provider"] == "offline"
        by_trace = client.get(
            "/api/support/receipt/" + reply["data"]["trace_id"]
        ).json()
        assert by_trace["session_id"] == "web-auto"
        assert client.get("/api/support/receipt/missing").status_code == 404

        ledger = client.get("/api/support/ledger").json()
        assert ledger["count"] == 1
        assert ledger["items"][0]["refund_key"] == "refund:ORD-1042"
        entry = client.get("/api/support/ledger/ORD-1042").json()
        assert entry["amount_cents"] == 8900
        assert client.get("/api/support/ledger/ORD-0000").status_code == 404

        columns = client.get("/api/columns").json()
        assert [item["label"] for item in columns["items"]] == [
            "Question",
            "Order",
            "Refund key",
            "Outcome",
            "Reply",
        ]
        trace = client.get("/api/traces/" + reply["data"]["trace_id"]).json()
        assert trace["fields"]["Question"] == "Where is my refund for ORD-1042?"
        assert trace["fields"]["Order"] == "ORD-1042"
        assert trace["fields"]["Refund key"] == "refund:ORD-1042"
        assert trace["fields"]["Outcome"] == "not_required"
        assert "$89.00" in trace["fields"]["Reply"]

        approval_events = _parse_sse(
            client.post(
                "/api/chat",
                json={
                    "message": "Can I refund ORD-2087?",
                    "session_id": "web-approve",
                },
            ).text
        )
        approval = _kind(approval_events, "approval")
        assert approval["data"]["request"]["amount_cents"] == 34900
        resumed = _parse_sse(
            client.post(
                "/api/answer",
                json={
                    "thread_id": approval["data"]["thread_id"],
                    "approved": True,
                    "note": "approved in UI",
                },
            ).text
        )
        resumed_reply = _kind(resumed, "reply")
        assert resumed_reply["data"]["reply"]["approved"] is True
        assert "$349.00" in resumed_reply["data"]["reply"]["text"]
        approved_receipt = client.get("/api/support/receipt/web-approve").json()
        assert approved_receipt["approval_state"] == "approved"
        assert approved_receipt["approval_note"] == "approved in UI"
        assert approved_receipt["ledger"]["refund_key"] == "refund:ORD-2087"
        assert client.get("/api/support/ledger").json()["count"] == 2
        assert client.get("/traces").status_code == 200
        assert client.get("/contracts/").status_code == 200


def test_support_scenarios_demo_and_check_gate() -> None:
    result = run_check(scenario_graph, scenarios=SCENARIOS)
    assert result["ok"] is True
    assert result["contracts"]["ok"] is True
    assert result["scenarios"]["ran"] is True
    assert result["scenarios"]["passed"] == result["scenarios"]["total"] == 4

    demo = run_demo(":memory:")
    assert demo["auto"]["reply"]["approved"] is True
    assert demo["approve"]["reply"]["approval_state"] == "approved"
    assert demo["decline"]["reply"]["approval_state"] == "rejected"
    assert demo["window"]["reply"]["approved"] is False
    assert demo["transit"]["reply"]["approved"] is False
    assert demo["unknown"]["reply"]["approved"] is False
    assert len(demo["ledger"]) == 2
    assert {item["refund_key"] for item in demo["ledger"]} == {
        "refund:ORD-1042",
        "refund:ORD-2087",
    }


def test_support_order_repository_stays_pure_and_proxy_adds_tool_span() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    raw = OrderRepository.from_file()
    traced_orders = TracedOrderRepository(raw)
    try:
        with tracer.trace("raw"):
            assert raw.lookup("Where is ORD-1042?").order_id == "ORD-1042"
        raw_trace = store.get_trace(store.list_traces()[0]["id"])
        assert raw_trace is not None
        assert raw_trace["spans"] == []

        with tracer.trace("proxy"):
            assert traced_orders.lookup("Where is ORD-1042?").order_id == "ORD-1042"
        proxy_trace = store.get_trace(store.list_traces(kind="tool")[0]["id"])
        assert proxy_trace is not None
        assert len(proxy_trace["spans"]) == 1
        span = proxy_trace["spans"][0]
        assert span["name"] == "orders.lookup"
        assert span["kind"] == "tool"
        assert span["input"] == {"text": "Where is ORD-1042?"}
        assert span["output"]["order_id"] == "ORD-1042"
        assert span["metadata"]["provider"] == "order_book"
        assert span["status"] == "success"
    finally:
        store.close()
