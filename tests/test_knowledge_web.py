from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from langtyped import TraceStore
from langtyped.knowledge import (
    HashEmbedder,
    InMemoryConnector,
    KnowledgeBase,
    MemoryIndex,
    SectionsChunker,
    SourceError,
)
from langtyped.web import create_dashboard_app, create_knowledge_router


def _kb() -> KnowledgeBase:
    kb = KnowledgeBase(
        MemoryIndex(),
        HashEmbedder(64),
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    kb.add_markdown(
        "# Refund Policy\n\nRefunds within 30 days of delivery.",
        uri="docs/refund.md",
        source_id="handbook",
    )
    return kb


def _app(kb: KnowledgeBase, **kwargs: object) -> FastAPI:
    app = FastAPI()
    app.include_router(create_knowledge_router(kb, **kwargs))  # type: ignore[arg-type]
    return app


def test_knowledge_router_status_search_sync_and_delete() -> None:
    kb = _kb()
    connector = InMemoryConnector(
        {"docs/new.md": "# New\n\nFresh connector content."},
        source_id="connector",
    )

    def sync_handbook() -> dict[str, object]:
        report = kb.add_markdown(
            "# FAQ\n\nUpdated handbook page.",
            uri="docs/faq.md",
            source_id="handbook",
            incremental=True,
        )
        return report.to_dict()

    app = _app(
        kb,
        connectors={"connector": connector},
        sync={"handbook": sync_handbook},
    )
    with TestClient(app) as client:
        status = client.get("/api/knowledge/status").json()
        assert status["total_sources"] == 1
        assert status["documents"] == 1
        assert status["chunks"] >= 1
        assert status["embedder"] == "hash:64"
        assert status["chunker"] == "sections:60:5"
        assert status["index"]["backend"] == "memory"
        assert status["index"]["metadata"]["embedder"] == "hash:64"
        handbook = status["sources"][0]
        assert handbook["source_id"] == "handbook"
        assert handbook["documents"] == 1
        assert handbook["chunks"] >= 1
        assert handbook["syncable"] is True
        assert handbook["last_ingest_at"]
        assert status["syncable"] == ["connector", "handbook"]

        search = client.get(
            "/api/knowledge/search",
            params={"q": "refund 30 days", "top_k": 2, "hybrid": "true"},
        ).json()
        assert search["count"] >= 1
        assert search["hits"][0]["source_uri"] == "docs/refund.md"
        assert search["hits"][0]["title"] == "Refund Policy"
        assert search["hits"][0]["score_kind"] == "rrf"
        assert "[1]" in search["context"]
        filtered = client.get(
            "/api/knowledge/search",
            params={"q": "refund", "source_id": "missing"},
        ).json()
        assert filtered["count"] == 0
        assert (
            client.get("/api/knowledge/search", params={"q": "   "}).status_code == 400
        )
        assert (
            client.get(
                "/api/knowledge/search", params={"q": "x", "top_k": 999}
            ).status_code
            == 422
        )

        page = client.get("/knowledge")
        assert page.status_code == 200
        assert "langtyped knowledge" in page.text
        assert "Retrieval playground" in page.text
        assert "Sources" in page.text
        assert "Sync jobs" in page.text
        assert "/api/knowledge/status" in page.text
        assert "/api/knowledge/jobs" in page.text

        synced = client.post(
            "/api/knowledge/sync", json={"source_id": "handbook"}
        ).json()
        assert synced["source_id"] == "handbook"
        assert synced["report"]["changed"] == 1
        jobs = client.get("/api/knowledge/jobs").json()
        assert jobs["total"] == 1
        assert jobs["items"][0]["source_id"] == "handbook"
        assert jobs["items"][0]["status"] == "success"
        connector_sync = client.post(
            "/api/knowledge/sync", json={"source_id": "connector"}
        ).json()
        assert connector_sync["report"]["documents"] == 1
        status2 = client.get("/api/knowledge/status").json()
        by_source = {item["source_id"]: item for item in status2["sources"]}
        assert by_source["handbook"]["documents"] == 2
        assert by_source["connector"]["documents"] == 1
        assert by_source["connector"]["last_report"]["connector"] == "InMemoryConnector"

        all_synced = client.post("/api/knowledge/sync", json={}).json()
        assert set(all_synced["results"]) == {"connector", "handbook"}
        assert (
            client.post(
                "/api/knowledge/sync", json={"source_id": "missing"}
            ).status_code
            == 404
        )
        assert (
            client.post("/api/knowledge/sync", json={"source_id": "  "}).status_code
            == 400
        )

        deleted = client.delete("/api/knowledge/sources/connector").json()
        assert deleted["deleted"] >= 1
        assert deleted["source_id"] == "connector"
        assert client.delete("/api/knowledge/sources/connector").status_code == 404
        status3 = client.get("/api/knowledge/status").json()
        assert [item["source_id"] for item in status3["sources"]] == ["handbook"]


def test_knowledge_router_without_sync_and_auth_and_dashboard() -> None:
    kb = _kb()
    app = _app(kb)
    with TestClient(app) as client:
        assert client.post("/api/knowledge/sync", json={}).status_code == 400
        assert (
            client.post(
                "/api/knowledge/sync", json={"source_id": "handbook"}
            ).status_code
            == 404
        )
        status = client.get("/api/knowledge/status").json()
        assert status["sources"][0]["syncable"] is False

    secured = _app(kb, username="admin", password="secret")
    with TestClient(secured) as client:
        assert client.get("/api/knowledge/status").status_code == 401
        assert client.get("/knowledge").status_code == 401
        assert (
            client.get("/api/knowledge/status", auth=("admin", "wrong")).status_code
            == 401
        )
        assert (
            client.get("/api/knowledge/status", auth=("admin", "secret")).status_code
            == 200
        )

    def failing_sync() -> dict[str, object]:
        raise SourceError("upstream unavailable")

    failing_app = _app(kb, sync={"handbook": failing_sync})
    with TestClient(failing_app) as client:
        response = client.post("/api/knowledge/sync", json={"source_id": "handbook"})
        assert response.status_code == 502
        assert "upstream unavailable" in response.json()["detail"]["error"]
        jobs = client.get("/api/knowledge/jobs").json()
        assert jobs["items"][0]["status"] == "error"
        assert "upstream unavailable" in jobs["items"][0]["error"]

    with pytest.raises(ValueError, match="both connectors and sync"):
        _app(
            kb,
            connectors={"handbook": InMemoryConnector({}, source_id="handbook")},
            sync={"handbook": lambda: {}},
        )
    with pytest.raises(ValueError, match="username and password"):
        _app(kb, username="admin")

    with TestClient(
        create_dashboard_app(TraceStore(":memory:"), knowledge=kb)
    ) as client:
        assert client.get("/knowledge").status_code == 200
        assert client.get("/api/knowledge/status").json()["total_sources"] == 1
    with TestClient(create_dashboard_app(TraceStore(":memory:"))) as client:
        response = client.get("/knowledge", follow_redirects=False)
        assert response.status_code in {302, 307}
        assert response.headers["location"].endswith("/traces")
