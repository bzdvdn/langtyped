from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from fast_assistant import Tracer, TraceStore
from fast_assistant.web import create_dashboard_app


def test_store_query_filter_prune_and_span_cascade() -> None:
    store = TraceStore(":memory:")
    first = store.create_trace("alpha", {"note": "needle here"})
    store.add_span(first, "work", input={"x": 1}, output={"y": 2})
    store.finish_trace(first, status="success", output={"ok": True})

    second = store.create_trace("beta", {"note": "other"})
    store.add_span(second, "work")
    store.finish_trace(second, status="error", error="boom")

    third = store.create_trace("gamma", {"note": "third"})
    store.finish_trace(third, status="success")

    assert [item["id"] for item in store.list_traces(query="needle")] == [first]
    assert [item["id"] for item in store.list_traces(query="alpha")] == [first]
    assert [item["id"] for item in store.list_traces(status="error")] == [second]
    assert len(store.list_traces(limit=2)) == 2
    assert store.get_trace(first) is not None
    assert len(store.get_trace(first)["spans"]) == 1

    with pytest.raises(ValueError, match="max_age_days or keep_last"):
        store.prune()
    with pytest.raises(ValueError, match="max_age_days"):
        store.prune(max_age_days=-1)
    with pytest.raises(ValueError, match="keep_last"):
        store.prune(keep_last=-1)

    deleted = store.prune(keep_last=2)
    assert deleted == 1
    assert store.count_traces() == 2
    assert store.get_trace(first) is None
    assert store.get_trace(second) is not None
    assert store.get_trace(third) is not None

    assert store.prune(keep_last=0) == 2
    assert store.count_traces() == 0
    recent = store.create_trace("recent")
    store.finish_trace(recent, status="success")
    assert store.prune(max_age_days=0) == 1
    assert store.count_traces() == 0
    store.close()


def test_fastapi_trace_router_search_delete_and_prune_api() -> None:
    store = TraceStore(":memory:")
    needle = store.create_trace("alpha", {"note": "findme"})
    store.finish_trace(needle, status="success")
    broken = store.create_trace("beta", {"note": "nothing"})
    store.finish_trace(broken, status="error", error="boom")

    with TestClient(create_dashboard_app(store)) as client:
        html = client.get("/traces").text
        assert "fast_assistant traces" in html
        assert "Search traces" in html
        assert "Prune…" in html
        assert "Delete trace" in html
        assert client.get("/api/traces?q=findme").json()["items"][0]["id"] == needle
        assert client.get("/api/traces?q=nomatch").json()["items"] == []
        assert client.get("/api/traces?status=error").json()["items"][0]["id"] == broken
        assert client.get("/api/traces?status=error&q=findme").json()["items"] == []

        deleted = client.delete(f"/api/traces/{broken}")
        assert deleted.json() == {"deleted": True, "id": broken}
        assert store.count_traces() == 1
        assert client.delete(f"/api/traces/{broken}").status_code == 404

        pruned = client.post("/api/prune?max_age_days=0")
        assert pruned.json()["deleted"] == 1
        assert store.count_traces() == 0
        assert client.post("/api/prune?keep_last=-1").status_code == 400


def test_dashboard_startup_retention_prunes_old_traces() -> None:
    store = TraceStore(":memory:")
    for index in range(3):
        trace_id = store.create_trace(f"t{index}", {"index": index})
        store.finish_trace(trace_id, status="success")
    ids = [item["id"] for item in store.list_traces(limit=10)]
    newest = ids[0]

    app = create_dashboard_app(store, keep_last=1)
    assert store.count_traces() == 1
    assert store.list_traces()[0]["id"] == newest
    with TestClient(app) as client:
        traces = client.get("/api/traces?limit=10").json()["items"]
        assert [item["id"] for item in traces] == [newest]
        assert client.get("/health").json() == {"ok": True, "traces": 1}

    store2 = TraceStore(":memory:")
    tracer = Tracer(store2)
    for _ in range(2):
        trace_id = tracer.store.create_trace("old")
        tracer.store.finish_trace(trace_id, status="success")
    assert tracer.prune(keep_last=1) == 1
    assert store2.count_traces() == 1
    assert store2.prune(max_age_days=0) == 1
    assert store2.count_traces() == 0
