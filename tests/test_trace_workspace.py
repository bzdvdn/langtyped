from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from langtyped import TraceStore
from langtyped.web import create_trace_router


def _seeded_store() -> TraceStore:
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
    return store


def test_store_fts_cursor_facets_and_saved_views() -> None:
    store = _seeded_store()
    try:
        assert [item["name"] for item in store.list_traces(query="lookup-tool")] == [
            "alpha"
        ]
        assert [item["name"] for item in store.list_traces(query="boom")] == ["beta"]
        assert [item["name"] for item in store.list_traces(query="second")] == ["beta"]
        assert store.list_traces(query="no-such-text") == []

        # Keyset pagination for the default sort and for a non-default sort.
        page1 = store.query_traces(limit=2)
        assert len(page1["items"]) == 2
        assert page1["next_cursor"]
        page2 = store.query_traces(limit=2, cursor=page1["next_cursor"])
        assert page2["next_cursor"] is None
        seen = [item["id"] for item in page1["items"] + page2["items"]]
        assert len(seen) == len(set(seen)) == 3

        asc1 = store.query_traces(limit=1, sort="duration_ms", order="asc")
        asc2 = store.query_traces(
            limit=2,
            sort="duration_ms",
            order="asc",
            cursor=asc1["next_cursor"],
        )
        assert asc1["items"][0]["name"] == "alpha"
        assert [item["name"] for item in asc2["items"]] == ["beta", "gamma"]

        filtered = store.query_traces(limit=1, session_id="sess-a")
        assert filtered["next_cursor"]
        filtered2 = store.query_traces(
            limit=2, session_id="sess-a", cursor=filtered["next_cursor"]
        )
        assert len(filtered["items"] + filtered2["items"]) == 2

        with pytest.raises(ValueError, match="invalid cursor"):
            store.query_traces(cursor="not-a-cursor")
        with pytest.raises(ValueError, match="does not match"):
            store.query_traces(sort="name", cursor=page1["next_cursor"])

        facets = store.facets()
        assert facets["total"] == 3
        statuses = {item["value"]: item["count"] for item in facets["statuses"]}
        assert statuses == {"success": 2, "error": 1}
        kinds = {item["value"]: item["count"] for item in facets["kinds"]}
        assert kinds == {"tool": 2, "llm": 1}

        view = store.save_saved_view("Errors", {"status": "error", "limit": 25})
        assert view["name"] == "Errors"
        assert view["params"] == {"status": "error", "limit": 25}
        updated = store.save_saved_view(
            "Errors renamed",
            {"status": "error", "q": "boom"},
            view_id=view["id"],
        )
        assert updated["id"] == view["id"]
        assert updated["created_at"] == view["created_at"]
        listed = store.list_saved_views()
        assert [item["name"] for item in listed] == ["Errors renamed"]
        assert store.delete_saved_view(view["id"]) is True
        assert store.delete_saved_view(view["id"]) is False
        with pytest.raises(ValueError, match="empty"):
            store.save_saved_view("   ")
        with pytest.raises(ValueError, match="100"):
            store.save_saved_view("x" * 101)

        # Deleting traces also removes their FTS rows.
        second = store.query_traces(query="boom")["items"][0]
        assert store.delete_trace(second["id"]) is True
        assert store.query_traces(query="boom")["items"] == []
    finally:
        store.close()


def test_router_workspace_api_and_pages() -> None:
    store = _seeded_store()
    store.tag_trace(store.query_traces(query="lookup-tool")["items"][0]["id"], "review")
    app = FastAPI()
    app.include_router(create_trace_router(store))
    with TestClient(app) as client:
        facets = client.get("/api/facets").json()
        assert facets["total"] == 3
        assert {item["value"] for item in facets["statuses"]} == {
            "success",
            "error",
        }

        created = client.post(
            "/api/saved-views",
            json={"name": "Errors", "params": {"status": "error"}},
        )
        assert created.status_code == 200
        view = created.json()
        assert view["name"] == "Errors"
        listed = client.get("/api/saved-views").json()
        assert listed["total"] == 1
        assert listed["items"][0]["id"] == view["id"]
        assert client.post("/api/saved-views", json={"name": "   "}).status_code == 400
        assert client.delete(f"/api/saved-views/{view['id']}").status_code == 200
        assert client.delete(f"/api/saved-views/{view['id']}").status_code == 404

        first_page = client.get("/api/traces?limit=2").json()
        assert first_page["next_cursor"]
        second_page = client.get(
            "/api/traces",
            params={"limit": 2, "cursor": first_page["next_cursor"]},
        ).json()
        ids = [item["id"] for item in first_page["items"] + second_page["items"]]
        assert len(ids) == len(set(ids)) == 3
        assert client.get("/api/traces?cursor=bad").status_code == 400

        all_items = client.get("/api/traces").json()["items"]
        first_id, second_id = all_items[0]["id"], all_items[1]["id"]
        compared = client.get(
            "/api/traces/compare", params={"ids": f"{first_id},{second_id}"}
        )
        assert compared.status_code == 200
        assert compared.json()["total"] == 2
        assert client.get("/api/traces/compare?ids=" + first_id).status_code == 400
        assert (
            client.get(
                "/api/traces/compare",
                params={"ids": f"{first_id},missing"},
            ).status_code
            == 404
        )
        assert (
            client.get(
                "/api/traces/compare",
                params={"ids": ",".join(f"id{i}" for i in range(5))},
            ).status_code
            == 400
        )

        traces_page = client.get("/traces")
        assert traces_page.status_code == 200
        assert "langtyped traces" in traces_page.text
        assert "Search traces" in traces_page.text

        detail_page = client.get(f"/traces/{first_id}")
        assert detail_page.status_code == 200
        assert "langtyped traces" in detail_page.text
        assert "Work" in detail_page.text
        assert "Review" in detail_page.text
        assert "Artifact flow" in detail_page.text
        assert "renderArtifactFlow" in detail_page.text
        assert "run-stats" in detail_page.text
        assert 'id="payloads-card"' in detail_page.text
        assert '<details class="card" id="payloads-card">' in detail_page.text
        assert "toggle-timeline" in detail_page.text
        assert "timeline-wrap" in detail_page.text


def test_saved_views_and_facets_require_auth_when_configured() -> None:
    store = TraceStore(":memory:")
    trace_id = store.create_trace("secure")
    store.finish_trace(trace_id)
    app = FastAPI()
    app.include_router(create_trace_router(store, username="admin", password="secret"))
    with TestClient(app) as client:
        for path in ("/api/facets", "/api/saved-views"):
            assert client.get(path).status_code == 401
        assert client.post("/api/saved-views", json={"name": "x"}).status_code == 401
        auth = ("admin", "secret")
        assert client.get("/api/facets", auth=auth).status_code == 200
        assert client.get("/api/saved-views", auth=auth).status_code == 200
    store.close()
