from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fast_assistant import TraceColumn, TraceStore
from fast_assistant.tracing.columns import extract_columns
from fast_assistant.web import create_trace_router


def _seeded() -> tuple[TraceStore, str, str, str]:
    store = TraceStore(":memory:")
    first = store.create_trace(
        "first",
        {"question": {"text": "Why did pods fail?"}, "tags": ["prod"]},
        thread_id="thread-a",
        metadata={"session_id": "sess-1"},
    )
    store.add_span(
        first,
        "route",
        kind="node",
        input={"question": {"text": "Why did pods fail?"}},
        output={"domain": "k8s", "approved": False, "steps": [{"title": "plan"}]},
        metadata={"step": 1},
    )
    store.add_span(
        first,
        "lookup_order",
        kind="tool",
        input={"order_id": "ORD-1"},
        output='{"status": "delivered", "items": [{"id": "a1"}]}',
        metadata={"tool": "lookup_order"},
    )
    store.add_span(
        first,
        "second_tool",
        kind="tool",
        input={"order_id": "ORD-2"},
        output={"status": "pending"},
        metadata={"cached": True},
    )
    store.finish_trace(
        first,
        status="success",
        output={"reply": "First reply", "score": 3},
        duration_ms=12,
    )

    second = store.create_trace(
        "second",
        {"question": {"text": "Second question?"}},
        thread_id="thread-b",
        metadata={"session_id": "sess-1"},
    )
    store.add_span(
        second,
        "route",
        kind="node",
        input={"question": {"text": "Second question?"}},
        output={"domain": "gitlab"},
    )
    store.finish_trace(
        second,
        status="success",
        output={"reply": "Done"},
        duration_ms=20,
    )

    third = store.create_trace(
        "third",
        {"question": {"text": "Thread only?"}},
        thread_id="thread-x",
    )
    store.finish_trace(third, status="error", error="boom", duration_ms=5)
    return store, first, second, third


def test_trace_column_validation_and_extraction_paths() -> None:
    with pytest.raises(ValueError, match="label"):
        TraceColumn(label="  ")
    with pytest.raises(ValueError, match="direction"):
        TraceColumn(label="Bad", direction="sideways")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scope"):
        TraceColumn(label="Bad", scope="global")  # type: ignore[arg-type]

    store, first, second, third = _seeded()
    columns = [
        TraceColumn(label="Question", field="question.text", direction="input"),
        TraceColumn(label="Reply", field="reply", direction="output"),
        TraceColumn(label="AnyScore", field="score", direction="any"),
        TraceColumn(label="Domain", span="route", field="domain", direction="output"),
        TraceColumn(label="Approved", span="route", field="approved"),
        TraceColumn(label="Plan", span="route", field="steps.title"),
        TraceColumn(
            label="RouteStep", span="route", field="step", direction="metadata"
        ),
        TraceColumn(
            label="FirstTool",
            kind="tool",
            field="order_id",
            direction="input",
            index=0,
        ),
        TraceColumn(
            label="LastToolStatus",
            kind="tool",
            field="status",
            direction="any",
            index=-1,
        ),
        TraceColumn(label="NamedTool", span="lookup_order", field="items.id"),
        TraceColumn(label="WholeOutput", span="route", direction="output", field=""),
        TraceColumn(label="Missing", span="route", field="nope", default="n/a"),
        TraceColumn(
            label="OutOfRange", kind="tool", field="order_id", index=99, default="none"
        ),
        TraceColumn(label="RunAlias", field="reply", direction="output", scope="run"),
    ]
    page = store.query_traces(limit=10, columns=columns)
    first_item = next(item for item in page["items"] if item["id"] == first)
    fields = first_item["fields"]
    assert fields["Question"] == "Why did pods fail?"
    assert fields["Reply"] == "First reply"
    assert fields["AnyScore"] == "3"
    assert fields["Domain"] == "k8s"
    assert fields["Approved"] == "false"
    assert fields["Plan"] == "plan"
    assert fields["RouteStep"] == "1"
    assert fields["FirstTool"] == "ORD-1"
    assert fields["LastToolStatus"] == "pending"
    assert fields["NamedTool"] == "a1"
    assert (
        fields["WholeOutput"]
        == '{"domain": "k8s", "approved": false, "steps": [{"title": "plan"}]}'
    )
    assert fields["Missing"] == "n/a"
    assert fields["OutOfRange"] == "none"
    assert fields["RunAlias"] == "First reply"
    assert first_item["tool_spans"] == 2
    assert first_item["llm_spans"] == 0

    second_item = next(item for item in page["items"] if item["id"] == second)
    assert second_item["fields"]["Domain"] == "gitlab"
    assert second_item["fields"]["Plan"] == "—"
    third_item = next(item for item in page["items"] if item["id"] == third)
    assert third_item["fields"]["Reply"] == "—"
    assert third_item["tool_spans"] == 0

    detail_fields = store.field_values(first, columns)
    assert detail_fields == fields
    assert store.field_values("missing", columns) == {}
    assert store.field_values(first, []) == {}

    # Session-scoped columns read across traces chronologically.
    session_columns = [
        TraceColumn(
            label="SessionQuestion",
            span="route",
            field="question.text",
            direction="input",
            index=0,
            scope="session",
        ),
        TraceColumn(
            label="SessionReply",
            field="reply",
            direction="output",
            index=-1,
            scope="session",
        ),
    ]
    session_page = store.query_traces(session_id="sess-1", columns=session_columns)
    rows = {item["id"]: item["fields"] for item in session_page["items"]}
    assert rows[first] == {
        "SessionQuestion": "Why did pods fail?",
        "SessionReply": "Done",
    }
    assert rows[second] == {
        "SessionQuestion": "Why did pods fail?",
        "SessionReply": "Done",
    }
    # Thread-only traces form a session fallback too.
    thread_page = store.query_traces(session_id="thread-x", columns=session_columns)
    assert thread_page["items"][0]["fields"]["SessionQuestion"] == "—"
    store.close()


def test_row_alias_scope_and_json_string_walk_direct() -> None:
    trace = {"input": {"q": "hi"}, "output": '{"answer": {"text": "ok"}}'}
    spans = [
        {
            "name": "tool",
            "kind": "tool",
            "input": {"arg": 1},
            "output": '{"result": [{"value": 42}]}',
        }
    ]
    columns = [
        TraceColumn(label="Q", field="q", direction="input", scope="run"),
        TraceColumn(label="A", field="answer.text", direction="output"),
        TraceColumn(label="ToolVal", kind="tool", field="result.value"),
    ]
    assert extract_columns(trace, spans, columns) == {
        "Q": "hi",
        "A": "ok",
        "ToolVal": "42",
    }


def test_router_columns_api_list_detail_export_and_validation() -> None:
    store, first, second, _third = _seeded()
    columns = [
        TraceColumn(label="Question", field="question.text", direction="input"),
        TraceColumn(label="Reply", field="reply", direction="output"),
        TraceColumn(label="ToolStatus", kind="tool", field="status", default="—"),
    ]
    app = FastAPI()
    app.include_router(create_trace_router(store, columns=columns))
    with TestClient(app) as client:
        columns_response = client.get("/api/columns")
        assert columns_response.status_code == 200
        body = columns_response.json()
        assert body["total"] == 3
        assert [item["label"] for item in body["items"]] == [
            "Question",
            "Reply",
            "ToolStatus",
        ]
        listing = client.get("/api/traces", params={"session_id": "sess-1"}).json()
        by_id = {item["id"]: item for item in listing["items"]}
        assert by_id[first]["fields"] == {
            "Question": "Why did pods fail?",
            "Reply": "First reply",
            "ToolStatus": "pending",
        }
        assert by_id[second]["fields"] == {
            "Question": "Second question?",
            "Reply": "Done",
            "ToolStatus": "—",
        }
        detail = client.get(f"/api/traces/{first}").json()
        assert detail["fields"] == by_id[first]["fields"]
        exported = client.get("/api/traces/export").json()
        export_first = next(item for item in exported["items"] if item["id"] == first)
        assert export_first["fields"]["Question"] == "Why did pods fail?"
        assert export_first["fields"]["Reply"] == "First reply"

        # UI loads /api/columns and includes the column chooser/fields card.
        list_html = client.get("/traces").text
        assert "/api/columns" in list_html
        assert "choose columns" in list_html
        assert "col-menu" in list_html
        assert "tools" in list_html
        detail_html = client.get(f"/traces/{first}").text
        assert 'id="fields-card"' in detail_html
        assert "configured columns" in detail_html
        assert 'id="chain"' in detail_html
        assert "nested-spans" in detail_html
        assert "Received artifacts" in detail_html
        assert "Tool result" in detail_html
        assert "data-span-id" in detail_html
        assert 'id="data-modal"' in detail_html
        assert "adata-preview" in detail_html
        assert "openArtifactModal" in detail_html
        assert "artifact-block" in detail_html

    with pytest.raises(ValueError, match="unique"):
        create_trace_router(
            store,
            columns=[
                TraceColumn(label="Same", field="reply"),
                TraceColumn(label="Same", field="reply"),
            ],
        )
    store.close()
