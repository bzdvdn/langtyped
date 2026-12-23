from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from langtyped import TraceStore
from langtyped.web import create_dashboard_app, create_trace_router


def _seeded_store() -> tuple[TraceStore, str, str, str]:
    store = TraceStore(":memory:")
    first = store.create_trace(
        "alpha",
        {"question": "hello"},
        thread_id="thread-a",
        metadata={"session_id": "sess-a"},
    )
    store.add_span(
        first,
        "chat-model",
        kind="llm",
        metadata={
            "token_usage": {"prompt_tokens": 4, "completion_tokens": 6},
            "cost_usd": 0.01,
        },
    )
    store.add_span(first, "lookup-tool", kind="tool")
    store.finish_trace(first, status="success", duration_ms=10)

    second = store.create_trace(
        "beta",
        {"question": "second"},
        thread_id="thread-b",
        metadata={"session_id": "sess-a"},
    )
    store.add_span(second, "broken-tool", kind="tool", status="error", error="boom")
    store.finish_trace(second, status="error", error="failed", duration_ms=20)

    third = store.create_trace("gamma", {"question": "third"}, thread_id="thread-c")
    store.finish_trace(third, status="success", duration_ms=30)
    return store, first, second, third


def test_store_query_stats_sessions_tags_and_span_paging() -> None:
    store, first, second, third = _seeded_store()

    page = store.query_traces(limit=2)
    assert page["total"] == 3
    by_id = {item["id"]: item for item in page["items"]}
    assert by_id[second]["tokens"] == 0
    all_items = {item["id"]: item for item in store.query_traces()["items"]}
    assert all_items[first]["tokens"] == 10
    assert page["limit"] == 2 and page["offset"] == 0
    assert len(page["items"]) == 2
    stats = page["stats"]
    assert stats["traces"] == 3
    assert stats["success"] == 2
    assert stats["errors"] == 1
    assert stats["duration_ms"] == 60.0
    assert stats["avg_duration_ms"] == 20.0
    assert stats["spans"] == 3
    assert stats["llm_spans"] == 1
    assert stats["tool_spans"] == 2
    assert stats["tokens"] == 10
    assert stats["cost_usd"] == 0.01

    page2 = store.query_traces(limit=2, offset=2)
    assert len(page2["items"]) == 1
    assert page2["total"] == 3

    slowest = store.query_traces(sort="duration_ms", order="desc")
    assert [item["id"] for item in slowest["items"]] == [third, second, first]
    fastest = store.query_traces(sort="duration_ms", order="asc")
    assert [item["id"] for item in fastest["items"]] == [first, second, third]
    by_name = store.query_traces(sort="name", order="asc", limit=2)
    assert [item["name"] for item in by_name["items"]] == ["alpha", "beta"]

    by_session = store.query_traces(session_id="sess-a")
    assert {item["id"] for item in by_session["items"]} == {first, second}
    assert by_session["total"] == 2
    # Traces without metadata.session_id fall back to thread_id for sessions.
    assert [
        item["id"] for item in store.query_traces(session_id="thread-c")["items"]
    ] == [third]
    assert [
        item["id"] for item in store.query_traces(query="broken-tool")["items"]
    ] == [second]
    assert store.query_traces(query="no-such-text")["items"] == []
    assert [item["id"] for item in store.query_traces(status="error")["items"]] == [
        second
    ]

    with pytest.raises(ValueError, match="limit"):
        store.query_traces(limit=0)
    with pytest.raises(ValueError, match="offset"):
        store.query_traces(offset=-1)
    with pytest.raises(ValueError, match="order"):
        store.query_traces(order="sideways")
    with pytest.raises(ValueError, match="unsupported sort"):
        store.query_traces(sort="secret")

    # Review tags persist, filter and cascade on delete.
    assert store.tag_trace(first, "needs-review", "check prompt") is True
    assert store.tag_trace(first, "regression") is True
    assert store.tag_trace(first, "needs-review", "updated note") is True
    assert store.tag_trace(second, "needs-review") is True
    assert store.tag_trace("missing", "x") is False
    with pytest.raises(ValueError, match="empty"):
        store.tag_trace(first, "   ")
    with pytest.raises(ValueError, match="64"):
        store.tag_trace(first, "x" * 65)
    tags = {item["tag"]: item for item in store.list_tags(first)}
    assert set(tags) == {"needs-review", "regression"}
    assert tags["needs-review"]["note"] == "updated note"
    vocab = {item["tag"]: item["count"] for item in store.list_tag_vocabulary()}
    assert vocab == {"needs-review": 2, "regression": 1}
    tagged = store.query_traces(tag="needs-review")
    assert {item["id"] for item in tagged["items"]} == {first, second}
    tag_map = {
        item["id"]: {tag["tag"] for tag in item["tags"]} for item in tagged["items"]
    }
    assert tag_map[first] == {"needs-review", "regression"}
    assert tag_map[second] == {"needs-review"}
    assert [item["id"] for item in store.query_traces(tag="regression")["items"]] == [
        first
    ]
    assert store.remove_tag(first, "regression") is True
    assert store.remove_tag(first, "regression") is False

    # Span paging returns the requested window and full span_total.
    limited = store.get_trace(first, span_limit=1, span_offset=1)
    assert limited is not None
    assert limited["span_total"] == 2
    assert len(limited["spans"]) == 1
    assert limited["spans"][0]["name"] == "lookup-tool"
    assert [item["tag"] for item in limited["tags"]] == ["needs-review"]
    assert limited["session_id"] == "sess-a"
    with pytest.raises(ValueError, match="span_limit"):
        store.get_trace(first, span_limit=-1)

    sessions = store.sessions()
    assert sessions["total"] == 2
    by_id = {item["session_id"]: item for item in sessions["items"]}
    assert by_id["sess-a"]["trace_count"] == 2
    assert by_id["sess-a"]["error_count"] == 1
    assert by_id["sess-a"]["duration_ms"] == 30.0
    assert by_id["sess-a"]["tokens"] == 10
    assert by_id["thread-c"]["trace_count"] == 1
    assert store.sessions(query="sess")["total"] == 1

    assert store.tag_traces([first, second, "missing"], "bulk", "same note") == 2
    bulk_items = {
        item["id"]: {tag["tag"] for tag in item["tags"]}
        for item in store.query_traces(tag="bulk")["items"]
    }
    assert bulk_items == {
        first: {"bulk", "needs-review"},
        second: {"bulk", "needs-review"},
    }
    assert store.untag_traces([first, "missing"], "bulk") == 1
    assert [item["id"] for item in store.query_traces(tag="bulk")["items"]] == [second]
    assert store.tag_traces([], "x") == 0
    assert store.untag_traces([], "x") == 0

    deleted = store.delete_session("sess-a")
    assert deleted == 2
    assert store.delete_session("sess-a") == 0
    assert store.count_traces() == 1
    assert store.get_trace(first) is None
    assert store.list_tags(first) == []
    assert store.list_tag_vocabulary() == []
    assert [item["id"] for item in store.list_traces()] == [third]
    store.close()


def test_trace_router_pagination_export_tags_sessions_and_deep_links() -> None:
    store, first, second, third = _seeded_store()
    store.tag_trace(first, "needs-review", "check")
    app = FastAPI()
    app.include_router(create_trace_router(store, export_limit=2))
    with TestClient(app) as client:
        listing = client.get("/api/traces?limit=1&offset=1").json()
        assert listing["total"] == 3
        assert listing["limit"] == 1 and listing["offset"] == 1
        assert len(listing["items"]) == 1
        assert listing["stats"]["traces"] == 3
        assert listing["stats"]["tokens"] == 10

        filtered = client.get("/api/traces", params={"session_id": "sess-a"})
        assert {item["id"] for item in filtered.json()["items"]} == {first, second}
        tagged = client.get("/api/traces", params={"tag": "needs-review"}).json()
        assert [item["id"] for item in tagged["items"]] == [first]
        searched = client.get("/api/traces", params={"q": "broken-tool"}).json()
        assert [item["id"] for item in searched["items"]] == [second]
        sorted_page = client.get(
            "/api/traces", params={"sort": "duration_ms", "order": "asc"}
        ).json()
        assert [item["id"] for item in sorted_page["items"]] == [
            first,
            second,
            third,
        ]
        assert client.get("/api/traces?sort=secret").status_code == 422
        assert client.get("/api/traces?order=sideways").status_code == 422
        assert client.get("/api/traces?limit=999999").status_code == 422

        exported = client.get("/api/traces/export?tag=needs-review")
        assert exported.status_code == 200
        assert (
            exported.headers["content-disposition"]
            == 'attachment; filename="langtyped-traces.json"'
        )
        bundle = exported.json()
        assert bundle["count"] == 1
        assert bundle["total"] == 1
        assert bundle["filters"]["tag"] == "needs-review"
        assert bundle["items"][0]["id"] == first
        assert len(bundle["items"][0]["spans"]) == 2
        assert "exported_at" in bundle
        # export_limit caps the bundle even if the caller asks for more.
        capped = client.get("/api/traces/export?limit=1000").json()
        assert capped["count"] == 2
        assert capped["total"] == 3

        detail = client.get(f"/api/traces/{first}?span_limit=1&span_offset=1").json()
        assert detail["span_total"] == 2
        assert len(detail["spans"]) == 1
        assert detail["spans"][0]["name"] == "lookup-tool"

        # Tags API.
        add = client.post(
            f"/api/traces/{second}/tags",
            json={"tag": "regression", "note": "needs a test"},
        )
        assert add.status_code == 200
        assert add.json()["tagged"] is True
        assert (
            client.post(f"/api/traces/{second}/tags", json={"tag": "   "}).status_code
            == 400
        )
        assert (
            client.post("/api/traces/missing/tags", json={"tag": "x"}).status_code
            == 404
        )
        listed_tags = client.get(f"/api/traces/{second}/tags").json()["items"]
        assert [(item["tag"], item["note"]) for item in listed_tags] == [
            ("regression", "needs a test")
        ]
        vocab = {
            item["tag"]: item["count"]
            for item in client.get("/api/tags").json()["items"]
        }
        assert vocab == {"needs-review": 1, "regression": 1}
        removed = client.delete(f"/api/traces/{second}/tags/regression")
        assert removed.json()["untagged"] == 1
        assert (
            client.delete(f"/api/traces/{second}/tags/regression").json()["untagged"]
            == 0
        )
        assert client.delete("/api/traces/missing/tags/x").status_code == 404

        # Bulk tag endpoints.
        bulk = client.post(
            "/api/traces/tags",
            json={"run_ids": [first, second], "tag": "bulk", "note": "batch"},
        )
        assert bulk.status_code == 200
        assert bulk.json()["tagged"] == 2
        assert client.get("/api/traces?tag=bulk").json()["total"] == 2
        assert (
            client.post(
                "/api/traces/tags",
                json={"run_ids": ["missing"], "tag": "bulk"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/traces/tags",
                json={"run_ids": [first], "tag": "   "},
            ).status_code
            == 400
        )
        bulk_remove = client.post(
            "/api/traces/tags/remove",
            json={"run_ids": [first], "tag": "bulk"},
        )
        assert bulk_remove.json()["untagged"] == 1
        assert client.get("/api/traces?tag=bulk").json()["total"] == 1

        # Sessions API.
        sessions = client.get("/api/sessions").json()
        assert sessions["total"] == 2
        session_ids = {item["session_id"]: item for item in sessions["items"]}
        assert session_ids["sess-a"]["trace_count"] == 2
        assert client.get("/api/sessions?q=sess").json()["total"] == 1

        # HTML pages and deep links.
        traces_page = client.get("/traces")
        assert traces_page.status_code == 200
        assert "langtyped traces" in traces_page.text
        assert 'const BASE = "";' in traces_page.text
        detail_page = client.get(f"/traces/{first}")
        assert detail_page.status_code == 200
        assert "langtyped traces" in detail_page.text
        assert f"const TRACE_ID = {json.dumps(first)};" in detail_page.text
        assert "Review" in detail_page.text
        assert "Work" in detail_page.text
        assert "spanTypeNames" in detail_page.text
        assert "step-chip" in detail_page.text
        assert client.get("/traces/missing").status_code == 404
        sessions_page = client.get("/sessions")
        assert sessions_page.status_code == 200
        assert "langtyped sessions" in sessions_page.text
        assert "Search sessions" in sessions_page.text

        deleted_session = client.delete("/api/sessions/sess-a")
        assert deleted_session.json() == {"deleted": 2, "session_id": "sess-a"}
        assert client.delete("/api/sessions/sess-a").status_code == 404
        assert client.get(f"/api/traces/{first}").status_code == 404
    store.close()


def test_trace_router_mount_prefix_within_outer_app() -> None:
    store = TraceStore(":memory:")
    trace_id = store.create_trace("mounted", thread_id="mounted-thread")
    store.finish_trace(trace_id, status="success")
    app = FastAPI()
    app.include_router(create_trace_router(store), prefix="/ops")
    with TestClient(app) as client:
        page = client.get("/ops/traces")
        assert page.status_code == 200
        assert 'const BASE = "/ops";' in page.text
        assert 'href="/ops/traces"' in page.text
        assert 'href="/ops/sessions"' in page.text
        assert client.get("/ops/sessions").status_code == 200
        assert client.get(f"/ops/traces/{trace_id}").status_code == 200
        assert client.get("/ops/api/traces").json()["total"] == 1
        assert client.get("/ops/api/tags").status_code == 200
        assert client.get("/ops/api/sessions").json()["total"] == 1
        assert client.get("/traces").status_code == 404
    store.close()


def test_trace_router_prefix_parameter_and_basic_auth_on_all_endpoints() -> None:
    store = TraceStore(":memory:")
    trace_id = store.create_trace("secure", thread_id="sess-secure")
    store.finish_trace(trace_id, status="success")
    app = FastAPI()
    app.include_router(
        create_trace_router(
            store,
            prefix="/dash",
            username="admin",
            password="secret",
        )
    )
    with TestClient(app) as client:
        for path in (
            "/dash/api/traces",
            "/dash/api/traces/export",
            "/dash/api/tags",
            "/dash/api/sessions",
            f"/dash/api/traces/{trace_id}/tags",
            "/dash/traces",
            "/dash/sessions",
        ):
            assert client.get(path).status_code == 401, path
        assert (
            client.post(
                f"/dash/api/traces/{trace_id}/tags",
                json={"tag": "x"},
            ).status_code
            == 401
        )
        # Mutation endpoints also require auth even with valid JSON.
        assert client.delete(f"/dash/api/traces/{trace_id}").status_code == 401
        auth = ("admin", "secret")
        page = client.get("/dash/traces", auth=auth)
        assert page.status_code == 200
        assert 'const BASE = "/dash";' in page.text
        assert client.get("/dash/api/traces", auth=auth).json()["total"] == 1
        tagged = client.post(
            f"/dash/api/traces/{trace_id}/tags",
            json={"tag": "reviewed"},
            auth=auth,
        )
        assert tagged.status_code == 200
        assert client.get("/dash/api/tags", auth=auth).json()["total"] == 1
        assert client.get("/dash/api/sessions", auth=auth).json()["total"] == 1
    store.close()


def test_trace_router_rejects_invalid_configuration() -> None:
    store = TraceStore(":memory:")
    with pytest.raises(ValueError, match="together"):
        create_trace_router(store, username="admin")
    with pytest.raises(ValueError, match="export_limit"):
        create_trace_router(store, export_limit=0)
    with pytest.raises(ValueError, match="max_detail_spans"):
        create_trace_router(store, max_detail_spans=0)
    with pytest.raises(ValueError, match="sse_poll_interval"):
        create_trace_router(store, sse_poll_interval=0)
    store.close()


def test_dashboard_export_does_not_leak_other_traces_and_handles_auth() -> None:
    store = TraceStore(":memory:")
    trace_id = store.create_trace("export-me", {"secret": "value"})
    store.add_span(trace_id, "step", kind="node", input={"a": 1})
    store.finish_trace(trace_id, status="success")
    with TestClient(create_dashboard_app(store)) as client:
        export = client.get("/api/traces/export")
        assert export.status_code == 200
        payload = json.loads(export.text)
        assert payload["count"] == 1
        assert payload["items"][0]["input"] == {"secret": "value"}
        assert payload["items"][0]["spans"][0]["input"] == {"a": 1}
    store.close()
