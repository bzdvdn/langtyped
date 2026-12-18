from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
import pytest

from fast_assistant import (
    ConfluenceConnector,
    Document,
    FilesystemConnector,
    GitLabConnector,
    HttpConnector,
    InMemoryConnector,
    KnowledgeBase,
    MemoryIndex,
    RetryPolicy,
    S3Connector,
    SourceError,
)
from fast_assistant.knowledge import (
    ConfigError,
    HashEmbedder,
    SectionsChunker,
    extract_document,
    has_listing,
)


class CountingEmbedder(HashEmbedder):
    def __init__(self, dimensions: int = 64) -> None:
        super().__init__(dimensions=dimensions)
        self.document_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return super().embed_documents(texts)


class RecordingMemoryConnector(InMemoryConnector):
    def __init__(self, documents: dict[str, str], **kwargs: Any) -> None:
        super().__init__(documents, **kwargs)
        self.fetches: list[set[str] | None] = []

    async def fetch(self, *, uris: set[str] | None = None) -> list[Any]:
        self.fetches.append(uris)
        return await super().fetch(uris=uris)


def test_in_memory_connector_incremental_sync_and_extractors() -> None:
    embedder = CountingEmbedder()
    kb = KnowledgeBase(
        MemoryIndex(),
        embedder,
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    connector = RecordingMemoryConnector(
        {
            "docs/refund.md": "# Refund Policy\n\nRefunds within 30 days.",
            "docs/runbook.md": "# Runbook\n\nCrashLoopBackOff fix: restart pods.",
        },
        source_id="handbook",
    )
    assert has_listing(connector)

    first = kb.ingest_connector(connector)
    assert first.source_id == "handbook"
    assert first.documents == 2
    assert first.changed == 2
    assert first.skipped == 0
    assert first.chunks >= 2
    assert connector.fetches == [{"docs/refund.md", "docs/runbook.md"}]
    calls_after_first = embedder.document_calls

    hits = kb.search("refund days", top_k=2, source_id="handbook", hybrid=True)
    assert hits and hits[0].source_uri == "docs/refund.md"
    calls_after_search = embedder.document_calls

    second = kb.ingest_connector(connector)
    assert second.documents == 2
    assert second.changed == 0
    assert second.skipped == 2
    assert second.chunks == 0
    assert len(connector.fetches) == 1
    assert embedder.document_calls == calls_after_search
    assert calls_after_search >= calls_after_first

    connector.put("docs/refund.md", "# Refund Policy\n\nRefunds within 45 days.")
    connector.delete("docs/runbook.md")
    third = kb.ingest_connector(connector)
    assert connector.fetches[-1] == {"docs/refund.md"}
    assert third.documents == 1
    assert third.changed == 1
    assert third.deleted >= 1
    assert "docs/runbook.md" not in kb.index.document_hashes("handbook")
    updated = kb.search("refund 45 days", top_k=2, source_id="handbook")
    assert updated and "45 days" in updated[0].text
    deleted_hits = kb.search(
        "CrashLoopBackOff", top_k=2, source_id="handbook", hybrid=True
    )
    assert all(hit.source_uri != "docs/runbook.md" for hit in deleted_hits)

    # Async use works, and calling the sync helper inside a loop is rejected.
    async def run_async() -> None:
        report = await kb.aingest_connector(connector)
        assert report.source_id == "handbook"
        with pytest.raises(ConfigError, match="active event loop"):
            kb.ingest_connector(connector)

    asyncio.run(run_async())

    # Per-document extraction failures can be skipped and retried next run.
    kb2 = KnowledgeBase(MemoryIndex(), HashEmbedder(32))
    flaky = InMemoryConnector(
        {"ok.md": "# OK\n\nhello", "bad.json": '{"a": 1}'},
        source_id="flaky",
    )

    def extractor(raw: Any) -> Document:
        if raw.uri.endswith(".json"):
            raise SourceError("cannot parse json")
        return extract_document(raw)

    partial = kb2.ingest_connector(flaky, extractor=extractor, on_error="skip")
    assert partial.documents == 1
    assert partial.changed == 1
    assert "ok.md" in kb2.index.document_hashes("flaky")
    assert "bad.json" not in kb2.index.document_hashes("flaky")

    def fixed_extractor(raw: Any) -> Document:
        return extract_document(raw)

    retried = kb2.ingest_connector(flaky, extractor=fixed_extractor, on_error="skip")
    assert retried.documents == 2
    assert retried.changed == 1
    assert retried.skipped == 1
    assert "bad.json" in kb2.index.document_hashes("flaky")

    with pytest.raises(SourceError, match="cannot parse json"):
        kb2.ingest_connector(
            InMemoryConnector({"bad.json": "{}"}, source_id="strict"),
            extractor=extractor,
        )


def test_in_memory_connector_metadata_and_close() -> None:
    kb = KnowledgeBase(MemoryIndex(), HashEmbedder(32))
    connector = InMemoryConnector({"a.md": "# A\n\nBody"}, source_id="meta")
    report = kb.ingest_connector(
        connector,
        metadata={"product": "northstar"},
        close=True,
    )
    assert report.changed == 1
    hits = kb.search("body", top_k=1, source_id="meta")
    assert hits and hits[0].metadata["product"] == "northstar"
    raw = asyncio.run(connector.fetch(uris={"missing.md"}))
    assert raw == []
    assert connector.delete("a.md") is True
    assert connector.delete("a.md") is False


def test_filesystem_connector_listing_fetch_and_missing_root(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("# Guide\n\nDeploy steps.", "utf-8")
    (tmp_path / "notes.txt").write_text("plain notes", "utf-8")
    (tmp_path / "image.png").write_bytes(b"png")
    (tmp_path / ".secret.md").write_text("# Secret", "utf-8")

    connector = FilesystemConnector(tmp_path, source_id="local")
    import hashlib as _hashlib

    async def scenario() -> None:
        metas = await connector.list_documents()
        assert [meta.uri for meta in metas] == ["docs/guide.md", "notes.txt"]
        assert (
            metas[0].fingerprint
            == _hashlib.sha256((tmp_path / "docs/guide.md").read_bytes()).hexdigest()
        )
        raws = await connector.fetch(uris={"notes.txt"})
        assert len(raws) == 1
        assert raws[0].uri == "notes.txt"
        assert raws[0].text() == "plain notes"
        assert raws[0].metadata["title"] == "notes"

    asyncio.run(scenario())

    hidden = FilesystemConnector(tmp_path, include_hidden=True)
    assert ".secret.md" in {meta.uri for meta in asyncio.run(hidden.list_documents())}

    kb = KnowledgeBase(MemoryIndex(), HashEmbedder(32))
    report = kb.ingest_connector(FilesystemConnector(tmp_path))
    assert report.source_id == "filesystem"
    assert report.documents == 2
    assert kb.search("Deploy steps", top_k=1) != []

    with pytest.raises(SourceError, match="does not exist"):
        asyncio.run(FilesystemConnector(tmp_path / "missing").list_documents())


def test_gitlab_connector_group_listing_fetch_and_globs() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("PRIVATE-TOKEN") == "glpat-test"
        raw_path = request.url.raw_path.decode().split("?", 1)[0]
        seen.append(f"{request.method} {unquote(raw_path)}")
        path = raw_path
        if path == "/api/v4/groups/team/projects":
            assert request.url.params["per_page"] == "100"
            if request.url.params.get("page") == "1":
                return httpx.Response(
                    200,
                    json=[
                        {"path_with_namespace": "team/api"},
                        {"path_with_namespace": "team/web"},
                        {"path_with_namespace": "other/skip"},
                    ],
                    headers={"x-next-page": "2"},
                )
            return httpx.Response(200, json=[{"path_with_namespace": "team/docs"}])
        if path == "/api/v4/projects/team%2Fapi/repository/tree":
            params = request.url.params
            assert params["ref"] == "main"
            if params.get("path"):
                return httpx.Response(200, json=[])
            return httpx.Response(
                200,
                json=[
                    {"type": "tree", "id": "t", "path": "docs"},
                    {"type": "blob", "id": "sha-readme", "path": "README.md"},
                    {"type": "blob", "id": "sha-guide", "path": "docs/guide.md"},
                    {"type": "blob", "id": "sha-img", "path": "logo.png"},
                    {"type": "blob", "id": "sha-notes", "path": "notes.txt"},
                ],
            )
        if path == "/api/v4/projects/team%2Fdocs/repository/tree":
            return httpx.Response(
                200,
                json=[{"type": "blob", "id": "sha-handbook", "path": "handbook.md"}],
            )
        if path == "/api/v4/projects/team%2Fapi/repository/files/README.md/raw":
            assert request.url.params["ref"] == "main"
            return httpx.Response(
                200,
                content=b"# API\n\nRefund endpoint docs.",
                headers={"content-type": "text/plain"},
            )
        if path == "/api/v4/projects/team%2Fapi/repository/files/docs%2Fguide.md/raw":
            return httpx.Response(
                200, content=b"# Guide\n\nPods.", headers={"content-type": "text/plain"}
            )
        if path == "/api/v4/projects/team%2Fapi/repository/files/notes.txt/raw":
            return httpx.Response(200, content=b"notes from api")
        if path == "/api/v4/projects/team%2Fdocs/repository/files/handbook.md/raw":
            return httpx.Response(200, content=b"# Handbook\n\nTeam handbook.")
        return httpx.Response(404, json={"message": "not found"})

    async def scenario() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            connector = GitLabConnector(
                group="team",
                api_base="https://gitlab.example/api/v4",
                token="glpat-test",
                extensions=(".md", ".txt"),
                project_include_globs=["team/*"],
                project_exclude_globs=["team/web"],
                client=client,
            )
            assert connector.source_id == "gitlab:team"
            metas = await connector.list_documents()
            assert [meta.uri for meta in metas] == [
                "https://gitlab.example/team/api/-/blob/main/README.md",
                "https://gitlab.example/team/api/-/blob/main/docs/guide.md",
                "https://gitlab.example/team/api/-/blob/main/notes.txt",
                "https://gitlab.example/team/docs/-/blob/main/handbook.md",
            ]
            by_uri = {meta.uri: meta for meta in metas}
            readme = "https://gitlab.example/team/api/-/blob/main/README.md"
            assert by_uri[readme].fingerprint == "sha-readme"
            assert by_uri[readme].content_type == "text/markdown"
            assert by_uri[readme].step_id == "team/api::README.md"

            fetched = await connector.fetch(uris={readme})
            assert len(fetched) == 1
            raw = fetched[0]
            assert raw.uri == readme
            assert raw.data == b"# API\n\nRefund endpoint docs."
            assert raw.metadata["project"] == "team/api"
            assert raw.metadata["path"] == "README.md"
            assert raw.metadata["title"] == "README"
            assert raw.metadata["sourceUrl"] == readme
            assert not any("team/web" in entry for entry in seen)

            kb = KnowledgeBase(MemoryIndex(), HashEmbedder(32))
            report = await kb.aingest_connector(connector, replace=True)
            assert report.documents == 4
            hits = kb.search("Refund endpoint", top_k=2, source_id="gitlab:team")
            assert hits and hits[0].source_uri == readme

    asyncio.run(scenario())


def test_gitlab_connector_last_commit_globs_and_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.raw_path.decode().split("?", 1)[0]
        if "team%2Fdenied" in path:
            return httpx.Response(401, json={"message": "unauthorized"})
        if path.endswith("/repository/tree"):
            assert request.url.params["with_last_commit"] == "true"
            assert "recursive" not in request.url.params
            if request.url.params.get("path") == "docs":
                return httpx.Response(200, json=[])
            return httpx.Response(
                200,
                json=[
                    {"type": "tree", "id": "t", "path": "docs"},
                    {
                        "type": "blob",
                        "id": "sha1",
                        "path": "README.md",
                        "last_commit": {"committed_date": "2026-01-02T03:04:05Z"},
                    },
                    {"type": "blob", "id": "sha2", "path": "notes.txt"},
                ],
            )
        if path.endswith("/repository/files/README.md/raw"):
            return httpx.Response(200, content=b"# Readme")
        return httpx.Response(401, json={"message": "unauthorized"})

    async def scenario() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            connector = GitLabConnector(
                "team/api",
                api_base="https://gitlab.example/api/v4",
                include_last_commit=True,
                globs=["**/*.md"],
                client=client,
            )
            metas = await connector.list_documents()
            assert [meta.uri for meta in metas] == [
                "https://gitlab.example/team/api/-/blob/main/README.md"
            ]
            assert metas[0].updated_at is not None
            assert metas[0].updated_at.year == 2026
            raw = (await connector.fetch())[0]
            assert raw.metadata["last_commit_date"] == "2026-01-02T03:04:05+00:00"

            with pytest.raises(SourceError) as exc_info:
                await GitLabConnector(
                    "team/denied",
                    api_base="https://gitlab.example/api/v4",
                    client=client,
                ).list_documents()
            assert exc_info.value.status_code == 401

    asyncio.run(scenario())
    with pytest.raises(ValueError, match="project= or group="):
        GitLabConnector()


def test_confluence_connector_card_full_and_spaces() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = unquote(request.url.path)
        calls.append(path)
        assert request.headers.get("Authorization") == "Bearer conf-token"
        if path == "/rest/api/content":
            assert request.url.params["spaceKey"] == "ENG"
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "101",
                            "title": "Runbook",
                            "version": {"number": 7},
                            "space": {"key": "ENG", "name": "Engineering"},
                        }
                    ]
                },
            )
        if path == "/rest/api/content/101/child/page":
            return httpx.Response(
                200, json={"results": [{"id": "102", "title": "Rollout"}]}
            )
        if path == "/rest/api/content/101":
            return httpx.Response(
                200,
                json={
                    "id": "101",
                    "title": "Runbook",
                    "version": {"number": 7},
                    "space": {"key": "ENG", "name": "Engineering"},
                    "body": {
                        "storage": {
                            "value": (
                                "<h1>Pods</h1><p>CrashLoopBackOff fix: restart pods.</p>"
                                "<h2>Restart</h2><p>Use kubectl.</p>"
                                '<ac:structured-macro ac:name="children"/>'
                            )
                        }
                    },
                },
            )
        if path == "/rest/api/content/202":
            return httpx.Response(
                200,
                json={
                    "id": "202",
                    "title": "Other",
                    "version": {"number": 1},
                    "space": {"key": "OTHER", "name": "Other Space"},
                },
            )
        return httpx.Response(404, json={"message": "not found"})

    async def scenario() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            connector = ConfluenceConnector(
                "https://wiki.example",
                token="conf-token",
                spaces=["ENG"],
                mode="card",
                include_children="auto",
                client=client,
            )
            metas = await connector.list_documents()
            assert len(metas) == 1
            assert metas[0].uri == "confluence://101"
            assert metas[0].fingerprint == "7"
            assert metas[0].content_type == "text/markdown"

            raw = (await connector.fetch(uris={"confluence://101"}))[0]
            text = raw.text()
            assert raw.content_type == "text/markdown"
            assert "# Runbook" in text
            assert "- Space: Engineering" in text
            assert "## Sections" in text
            assert "- Pods" in text
            assert "## Excerpt" in text
            assert "CrashLoopBackOff fix" in text
            assert "## Child pages" in text
            assert "- Rollout" in text
            assert raw.metadata["sourceUrl"] == (
                "https://wiki.example/pages/viewpage.action?pageId=101"
            )
            assert raw.metadata["documentId"] == "confluence://101"

            full = ConfluenceConnector(
                "https://wiki.example",
                token="conf-token",
                spaces=["ENG"],
                mode="full",
                include_children=False,
                client=client,
            )
            full_raw = (await full.fetch(uris={"confluence://101"}))[0]
            assert full_raw.content_type == "text/html"
            html = full_raw.text()
            assert "<h1>Pods</h1>" in html
            assert "Child pages" not in html
            document = extract_document(full_raw)
            assert any(
                "CrashLoopBackOff" in section.body for section in document.sections
            )

            restricted = ConfluenceConnector(
                "https://wiki.example",
                token="conf-token",
                spaces=["ENG"],
                page_ids=["202"],
                allowed_spaces=["ENG"],
                client=client,
            )
            uris = {meta.uri for meta in await restricted.list_documents()}
            assert "confluence://202" not in uris

    asyncio.run(scenario())
    assert calls.count("/rest/api/content/101/child/page") == 1
    with pytest.raises(ValueError, match="needs spaces="):
        ConfluenceConnector("https://wiki.example")
    with pytest.raises(ValueError, match="mode must be"):
        ConfluenceConnector("https://wiki.example", spaces=["ENG"], mode="bad")  # type: ignore[arg-type]


class _FakeBody:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self) -> bytes:
        return self.data


class _FakePaginator:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self.pages = pages

    def paginate(self, **kwargs: Any) -> Any:
        assert kwargs == {"Bucket": "docs-bucket", "Prefix": "docs/"}
        return iter(self.pages)


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str, str | None]] = {
            "docs/refund.md": (b"# Refund\n\n30 days", "etag-1", "text/markdown"),
            "docs/ops.txt": (b"Kubernetes pods rollout", "etag-2", None),
            "docs/logo.png": (b"png", "etag-img", "image/png"),
        }
        self.get_keys: list[str] = []
        self.closed = False

    def get_paginator(self, name: str) -> _FakePaginator:
        assert name == "list_objects_v2"
        contents = [
            {"Key": key, "ETag": f'"{etag}"'}
            for key, (_data, etag, _ct) in sorted(self.objects.items())
        ]
        return _FakePaginator([{"Contents": contents[:2]}, {"Contents": contents[2:]}])

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        assert Bucket == "docs-bucket"
        self.get_keys.append(Key)
        data, _etag, content_type = self.objects[Key]
        result: dict[str, Any] = {"Body": _FakeBody(data)}
        if content_type is not None:
            result["ContentType"] = content_type
        return result

    def close(self) -> None:
        self.closed = True


def test_s3_connector_listing_fetch_and_incremental_sync() -> None:
    client = _FakeS3Client()
    connector = S3Connector(
        "docs-bucket",
        prefix="docs/",
        extensions=[".md", ".txt"],
        client=client,
        source_id="bucket",
    )

    async def scenario() -> None:
        metas = await connector.list_documents()
        assert [meta.uri for meta in metas] == ["docs/ops.txt", "docs/refund.md"]
        by_uri = {meta.uri: meta for meta in metas}
        assert by_uri["docs/refund.md"].fingerprint == "etag-1"
        assert by_uri["docs/refund.md"].content_type == "text/markdown"
        assert by_uri["docs/ops.txt"].content_type == "text/plain"

        raws = await connector.fetch(uris={"docs/refund.md"})
        assert len(raws) == 1
        assert raws[0].data == b"# Refund\n\n30 days"
        assert raws[0].metadata["sourceUrl"] == "s3://docs-bucket/docs/refund.md"
        assert raws[0].metadata["title"] == "refund"
        await connector.aclose()
        assert client.closed

    asyncio.run(scenario())

    client = _FakeS3Client()
    connector = S3Connector(
        "docs-bucket", prefix="docs/", extensions=[".md", ".txt"], client=client
    )
    kb = KnowledgeBase(MemoryIndex(), HashEmbedder(32))
    first = kb.ingest_connector(connector, source_id="bucket")
    assert first.documents == 2 and first.changed == 2
    assert client.get_keys == ["docs/ops.txt", "docs/refund.md"]

    client.get_keys.clear()
    second = kb.ingest_connector(connector, source_id="bucket")
    assert second.documents == 2
    assert second.changed == 0 and second.skipped == 2
    assert client.get_keys == []

    client.objects["docs/refund.md"] = (
        b"# Refund\n\n45 days",
        "etag-3",
        "text/markdown",
    )
    del client.objects["docs/ops.txt"]
    client.get_keys.clear()
    third = kb.ingest_connector(connector, source_id="bucket")
    assert client.get_keys == ["docs/refund.md"]
    assert third.documents == 1
    assert third.changed == 1
    assert third.deleted >= 1
    hits = kb.search("refund 45 days", top_k=1, source_id="bucket")
    assert hits and "45 days" in hits[0].text


def test_http_connector_sitemap_head_fallback_and_sync() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://site.example/sitemap.xml":
            return httpx.Response(
                200,
                content=(
                    b'<?xml version="1.0"?>'
                    b"<urlset>"
                    b"<url><loc>https://site.example/docs/a</loc></url>"
                    b"<url><loc>https://site.example/docs/b</loc></url>"
                    b"</urlset>"
                ),
                headers={"content-type": "application/xml"},
            )
        if url == "https://site.example/docs/a":
            if request.method == "HEAD":
                return httpx.Response(
                    200,
                    headers={
                        "etag": "v1",
                        "content-type": "text/markdown; charset=utf-8",
                    },
                )
            return httpx.Response(
                200,
                content=b"# A\n\nHTTP connector refund guide.",
                headers={"content-type": "text/markdown"},
            )
        if url == "https://site.example/docs/b":
            if request.method == "HEAD":
                return httpx.Response(405)
            return httpx.Response(
                200,
                content=b"# B\n\nCrashLoopBackOff fallback body.",
                headers={"content-type": "text/markdown"},
            )
        return httpx.Response(404)

    async def scenario() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            connector = HttpConnector(
                urls=["https://site.example/docs/a"],
                sitemap="https://site.example/sitemap.xml",
                client=client,
                source_id="web",
            )
            metas = await connector.list_documents()
            assert [meta.uri for meta in metas] == [
                "https://site.example/docs/a",
                "https://site.example/docs/b",
            ]
            by_uri = {meta.uri: meta for meta in metas}
            assert by_uri["https://site.example/docs/a"].fingerprint == "v1"
            assert by_uri["https://site.example/docs/a"].content_type == "text/markdown"
            assert (
                by_uri["https://site.example/docs/b"].fingerprint
                == hashlib.sha256(b"# B\n\nCrashLoopBackOff fallback body.").hexdigest()
            )

            raws = await connector.fetch(uris={"https://site.example/docs/b"})
            assert len(raws) == 1
            assert raws[0].metadata["title"] == "b"
            assert "CrashLoopBackOff" in raws[0].text()

            kb = KnowledgeBase(MemoryIndex(), HashEmbedder(32))
            report = await kb.aingest_connector(connector)
            assert report.source_id == "web"
            assert report.documents == 2
            assert kb.search("HTTP connector refund", top_k=1, source_id="web") != []

    asyncio.run(scenario())
    with pytest.raises(ValueError, match="needs urls= or sitemap="):
        HttpConnector()


def test_gcs_and_azure_connectors_with_injected_clients() -> None:
    from fast_assistant import AzureBlobConnector, GcsConnector

    class FakeGcsBlob:
        def __init__(self, name: str, data: bytes, content_type: str) -> None:
            self.name = name
            self.data = data
            self.content_type = content_type
            self.generation = "gen-1"
            self.etag = "etag-1"

        def download_as_bytes(self) -> bytes:
            return self.data

    class FakeGcsBucket:
        def __init__(self, blobs: dict[str, FakeGcsBlob]) -> None:
            self.blobs = blobs

        def blob(self, name: str) -> FakeGcsBlob:
            return self.blobs[name]

    class FakeGcsClient:
        def __init__(self) -> None:
            self.blobs = {
                "docs/a.md": FakeGcsBlob("docs/a.md", b"# A", "text/markdown"),
                "docs/image.png": FakeGcsBlob("docs/image.png", b"png", "image/png"),
            }
            self.closed = False

        def list_blobs(self, bucket: str, prefix: str = "") -> list[FakeGcsBlob]:
            assert bucket == "gcs-bucket"
            return [b for name, b in self.blobs.items() if name.startswith(prefix)]

        def bucket(self, name: str) -> FakeGcsBucket:
            assert name == "gcs-bucket"
            return FakeGcsBucket(self.blobs)

        def close(self) -> None:
            self.closed = True

    gcs_client = FakeGcsClient()
    gcs = GcsConnector(
        "gcs-bucket",
        prefix="docs/",
        extensions=[".md"],
        client=gcs_client,
        source_id="gcs-src",
    )

    async def gcs_scenario() -> None:
        metas = await gcs.list_documents()
        assert [meta.uri for meta in metas] == ["docs/a.md"]
        assert metas[0].fingerprint == "gen-1"
        assert metas[0].content_type == "text/markdown"
        raw = (await gcs.fetch(uris={"docs/a.md"}))[0]
        assert raw.data == b"# A"
        assert raw.metadata["sourceUrl"] == "gs://gcs-bucket/docs/a.md"
        await gcs.aclose()
        assert gcs_client.closed

    asyncio.run(gcs_scenario())

    class FakeAzureSettings:
        def __init__(self, content_type: str | None) -> None:
            self.content_type = content_type

    class FakeAzureBlob:
        def __init__(self, name: str, data: bytes, content_type: str | None) -> None:
            self.name = name
            self.data = data
            self.etag = '"az-etag"'
            self.content_settings = FakeAzureSettings(content_type)

    class FakeAzureDownloader:
        def __init__(self, data: bytes) -> None:
            self.data = data

        def readall(self) -> bytes:
            return self.data

    class FakeAzureContainer:
        def __init__(self, blobs: dict[str, FakeAzureBlob]) -> None:
            self.blobs = blobs

        def list_blobs(self, name_starts_with: str = "") -> list[FakeAzureBlob]:
            return [
                b for name, b in self.blobs.items() if name.startswith(name_starts_with)
            ]

        def download_blob(self, name: str) -> FakeAzureDownloader:
            return FakeAzureDownloader(self.blobs[name].data)

    class FakeAzureClient:
        def __init__(self) -> None:
            self.container = FakeAzureContainer(
                {
                    "docs/a.txt": FakeAzureBlob(
                        "docs/a.txt", b"azure body", "text/plain"
                    ),
                    "docs/skip.png": FakeAzureBlob("docs/skip.png", b"png", None),
                }
            )
            self.closed = False

        def get_container_client(self, container: str) -> FakeAzureContainer:
            assert container == "az-container"
            return self.container

        def close(self) -> None:
            self.closed = True

    azure_client = FakeAzureClient()
    azure = AzureBlobConnector(
        "az-container",
        prefix="docs/",
        extensions=[".txt"],
        client=azure_client,
        source_id="azure-src",
    )

    async def azure_scenario() -> None:
        metas = await azure.list_documents()
        assert [meta.uri for meta in metas] == ["docs/a.txt"]
        assert metas[0].fingerprint == "az-etag"
        assert metas[0].content_type == "text/plain"
        raw = (await azure.fetch(uris={"docs/a.txt"}))[0]
        assert raw.data == b"azure body"
        assert raw.metadata["sourceUrl"] == "azure://az-container/docs/a.txt"
        await azure.aclose()
        assert azure_client.closed

    asyncio.run(azure_scenario())


def test_http_connector_retry_backoff_and_exhaustion() -> None:
    calls: list[str] = []
    failures = {"left": 2}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/retry":
            if failures["left"] > 0:
                failures["left"] -= 1
                return httpx.Response(503, headers={"retry-after": "0"})
            return httpx.Response(200, content=b"# Retry\n\nRecovered.")
        if request.url.path == "/always":
            return httpx.Response(429)
        return httpx.Response(404)

    async def scenario() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            connector = HttpConnector(
                ["https://retry.example/retry"],
                client=client,
                retry=RetryPolicy(attempts=3, base_delay=0.0, max_delay=0.0),
            )
            raws = await connector.fetch()
            assert len(raws) == 1 and "Recovered" in raws[0].text()
            assert calls == ["GET /retry", "GET /retry", "GET /retry"]

            calls.clear()
            always = HttpConnector(
                ["https://retry.example/always"],
                client=client,
                retry=RetryPolicy(attempts=2, base_delay=0.0, max_delay=0.0),
            )
            with pytest.raises(SourceError) as exc_info:
                await always.fetch()
            assert exc_info.value.status_code == 429
            assert calls == ["GET /always", "GET /always"]

            calls.clear()
            no_retry = HttpConnector(
                ["https://retry.example/always"], client=client, retry=None
            )
            with pytest.raises(SourceError):
                await no_retry.fetch()
            assert calls == ["GET /always"]

    asyncio.run(scenario())


def test_retry_policy_validation_and_delay() -> None:
    policy = RetryPolicy(attempts=4, base_delay=0.5, max_delay=2.0, multiplier=2.0)
    assert policy.delay(1) == 0.5
    assert policy.delay(2) == 1.0
    assert policy.delay(3) == 2.0
    assert policy.delay(1, retry_after=0.0) == 0.0
    assert policy.delay(1, retry_after=99.0) == 2.0
    assert policy.should_retry_status(503)
    assert not policy.should_retry_status(404)
    with pytest.raises(ValueError):
        RetryPolicy(attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(base_delay=-1)
    with pytest.raises(ValueError):
        RetryPolicy(multiplier=0.5)
    with pytest.raises(ValueError):
        RetryPolicy(jitter=2.0)
    with pytest.raises(ValueError):
        RetryPolicy(statuses=(99,))


def test_confluence_page_id_normalization_and_s3_retry() -> None:
    connector = ConfluenceConnector(
        "https://wiki.example",
        page_ids=[
            "101",
            "https://wiki.example/pages/viewpage.action?pageId=101",
            "https://wiki.example/wiki/spaces/ENG/pages/202/Runbook",
        ],
    )
    assert connector.page_ids == ("101", "202")
    with pytest.raises(ValueError, match="invalid Confluence page id"):
        ConfluenceConnector("https://wiki.example", page_ids=["not-a-page"])

    class FlakyS3(_FakeS3Client):
        def __init__(self) -> None:
            super().__init__()
            self.failed = False

        def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            if not self.failed:
                self.failed = True
                raise RuntimeError("temporary outage")
            return super().get_object(Bucket=Bucket, Key=Key)

    client = FlakyS3()
    s3 = S3Connector(
        "docs-bucket",
        prefix="docs/",
        extensions=[".md"],
        client=client,
        retry=RetryPolicy(attempts=2, base_delay=0.0, max_delay=0.0),
    )
    raw = asyncio.run(s3.fetch(uris={"docs/refund.md"}))
    assert raw[0].data.startswith(b"# Refund")
    assert client.failed
