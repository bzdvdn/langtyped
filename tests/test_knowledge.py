from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from fast_assistant import (
    Tracer,
    TraceStore,
    TypedTool,
    format_context,
)
from fast_assistant.knowledge import (
    MMR,
    AutoChunker,
    CachingEmbedder,
    Chunk,
    ConfigError,
    Document,
    HashEmbedder,
    InMemoryEmbeddingCache,
    KnowledgeBase,
    KnowledgeIndexError,
    LangChainEmbedder,
    MemoryIndex,
    RetrievalCase,
    SearchHit,
    SectionsChunker,
    SizeChunker,
    SqliteIndex,
    chunk_key,
    cosine_similarity,
    document_key,
    embedder_signature,
    ensure_embedder,
    evaluate_kb,
    evaluate_retrieval,
    init_embedder,
    max_per_document,
    mmr_select,
    query,
    reciprocal_rank_fusion,
    retrieval_metrics,
)


def test_document_markdown_sections_fingerprint_and_chunkers() -> None:
    markdown = """# Refund Policy

Refunds are available within 30 days of delivery.

## Exceptions

Refunds above $200 require manager approval.
"""
    document = Document.from_markdown(
        uri="docs/refund.md", text=markdown, metadata={"product": "shop"}
    )
    assert document.title == "Refund Policy"
    assert [section.heading for section in document.sections] == [
        "Refund Policy",
        "Exceptions",
    ]
    assert "30 days" in document.sections[0].body
    assert document.to_text().startswith("# Refund Policy")
    assert document.fingerprint() == document.fingerprint()
    changed = Document.from_markdown(
        uri="docs/refund.md",
        text=markdown + "\nMore text",
        metadata={"product": "shop"},
    )
    assert changed.fingerprint() != document.fingerprint()

    plain = Document.from_text(uri="notes.txt", text="hello world", title="Notes")
    assert plain.title == "Notes"
    assert plain.sections[0].body == "hello world"

    chunker = SectionsChunker(max_tokens=40, overlap=5)
    chunks = chunker.chunk(document)
    assert chunks
    assert chunks[0].source_uri == "docs/refund.md"
    assert chunks[0].metadata["title"] == "Refund Policy"
    assert chunks[0].metadata["product"] == "shop"
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunker.signature == "sections:40:5"

    long_doc = Document.from_text(uri="long", text="word " * 200, title="Long")
    overflow = SectionsChunker(max_tokens=20, overlap=5).chunk(long_doc)
    assert len(overflow) > 1
    assert all("Long" in chunk.metadata["title"] for chunk in overflow)
    assert overflow[1].metadata["chunk_index"] == 1

    sized = SizeChunker(max_chars=30, overlap_chars=5).chunk(long_doc)
    assert len(sized) > 1
    assert sized[0].metadata["title"] == "Long"
    auto = AutoChunker(max_tokens=30, overlap=5).chunk(document)
    assert len(auto) >= 2
    assert AutoChunker().signature.startswith("auto:")

    with pytest.raises(ConfigError):
        SectionsChunker(max_tokens=0)
    with pytest.raises(ConfigError):
        SizeChunker(max_chars=0)
    with pytest.raises(ConfigError):
        SizeChunker(overlap_chars=-1)


def test_hash_caching_and_langchain_embedders() -> None:
    embedder = HashEmbedder(dimensions=32)
    vectors = embedder.embed_documents(["refund policy", "kubernetes pods"])
    assert len(vectors) == 2
    assert all(len(vector) == 32 for vector in vectors)
    assert vectors[0] == embedder.embed_documents(["refund policy"])[0]
    assert cosine_similarity(
        vectors[0], embedder.embed_query("refund policy")
    ) == pytest.approx(1.0)
    assert embedder.embed_query("") == [0.0] * 32
    assert embedder_signature(embedder) == "hash:32"
    with pytest.raises(ConfigError):
        HashEmbedder(dimensions=0)

    class CountingEmbedder:
        signature = "counting"

        def __init__(self) -> None:
            self.calls = 0

        def embed_documents(self, texts: Any) -> list[list[float]]:
            self.calls += 1
            return [[float(len(text))] for text in texts]

        def embed_query(self, text: str) -> list[float]:
            return [float(len(text))]

    counting = CountingEmbedder()
    cache = InMemoryEmbeddingCache()
    cached = CachingEmbedder(counting, cache=cache)
    assert cached.embed_documents(["aa", "bbb"]) == [[2.0], [3.0]]
    assert cached.cache_misses == 2 and cached.cache_hits == 0
    assert counting.calls == 1
    assert cached.embed_documents(["bbb", "aa", "cc"]) == [[3.0], [2.0], [2.0]]
    assert cached.cache_hits == 2 and cached.cache_misses == 3
    assert counting.calls == 2
    assert cached.embed_query("aa") == [2.0]
    assert cached.signature == "counting"

    from langchain_core.embeddings import Embeddings

    class FakeLangChainEmbeddings(Embeddings):
        model = "lc-model"

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0]

    fake = FakeLangChainEmbeddings()
    adapter = LangChainEmbedder(fake)
    assert (
        adapter.signature
        == embedder_signature(fake)
        == "FakeLangChainEmbeddings:lc-model"
    )
    assert adapter.embed_documents(["a"]) == [[1.0]]
    assert adapter.embed_query("a") == [1.0]
    assert ensure_embedder(fake) is fake
    with pytest.raises(ConfigError, match="embed_documents"):
        ensure_embedder(object())

    # Real LangChain provider construction through init_embeddings (no network call).
    provider = init_embedder(
        "openai:text-embedding-3-small",
        api_key="test-key",
        base_url="http://localhost:9/v1",
    )
    assert callable(getattr(provider, "embed_documents", None))
    assert callable(getattr(provider, "embed_query", None))
    assert "text-embedding-3-small" in embedder_signature(provider)
    wrapped = LangChainEmbedder(provider)  # type: ignore[arg-type]
    assert "text-embedding-3-small" in wrapped.signature

    # LangChain provider objects are accepted directly by KnowledgeBase.
    direct_kb = KnowledgeBase(MemoryIndex(), provider)
    assert direct_kb.embedder is provider
    with pytest.raises(ConfigError):
        init_embedder("  ")
    with pytest.raises(ConfigError):
        init_embedder("definitely-missing:model")


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_indexes_dense_keyword_filters_reconcile_and_dimensions(
    backend: str, tmp_path: Path
) -> None:
    index: Any
    if backend == "memory":
        index = MemoryIndex(dimensions=2)
    else:
        index = SqliteIndex(tmp_path / "knowledge.db", dimensions=2)
    try:
        chunk_a = Chunk(
            text="refund policy within 30 days",
            source_uri="docs/refund.md",
            metadata={"title": "Refund", "lang": "en"},
        )
        chunk_b = Chunk(
            text="kubernetes pods crashlooping rollout restart",
            source_uri="docs/ops.md",
            metadata={"title": "Ops", "lang": "en"},
        )
        chunk_ru = Chunk(
            text="возврат денег в течение 30 дней",
            source_uri="docs/refund-ru.md",
            metadata={"title": "Возврат", "lang": "ru"},
        )
        index.upsert(chunk_a, [1.0, 0.0], source_id="s1", document_hash="h1")
        index.upsert_batch(
            [
                (chunk_b, [0.0, 1.0], "h2"),
                (chunk_ru, [0.9, 0.1], "h3"),
            ],
            source_id="s1",
        )
        # Idempotent upsert by deterministic point id.
        index.upsert(chunk_a, [1.0, 0.0], source_id="s1", document_hash="h1")
        assert index.count() == 3
        assert index.document_hashes("s1") == {
            "docs/refund.md": "h1",
            "docs/ops.md": "h2",
            "docs/refund-ru.md": "h3",
        }

        dense = index.search([1.0, 0.0], top_k=2)
        assert [hit.source_uri for hit in dense] == [
            "docs/refund.md",
            "docs/refund-ru.md",
        ]
        assert dense[0].score == pytest.approx(1.0)
        assert dense[0].dense_rank == 1
        assert dense[0].score_kind == "dense"
        filtered = index.search([1.0, 0.0], top_k=5, filters={"lang": "ru"})
        assert [hit.source_uri for hit in filtered] == ["docs/refund-ru.md"]
        assert index.search([1.0, 0.0], source_id="other") == []

        keyword = index.keyword_search("rollout restart", top_k=2)
        assert keyword and keyword[0].source_uri == "docs/ops.md"
        assert keyword[0].score_kind == "keyword"
        assert keyword[0].keyword_rank == 1
        # Cyrillic tokenization works too.
        ru = index.keyword_search("возврат денег")
        assert ru and ru[0].source_uri == "docs/refund-ru.md"
        assert index.keyword_search("   ") == []
        assert index.keyword_search("nomatchword") == []

        # Changed document removes stale chunks only for that URI.
        changed_chunk = Chunk(
            text="refund policy updated within 14 days",
            source_uri="docs/refund.md",
            metadata={"title": "Refund", "lang": "en"},
        )
        index.upsert(changed_chunk, [1.0, 0.0], source_id="s1", document_hash="h1-new")
        deleted = index.reconcile(
            "s1",
            {
                "docs/refund.md": "h1-new",
                "docs/ops.md": "h2",
            },
        )
        # Old refund.md chunk and removed refund-ru doc are stale.
        assert deleted == 2
        assert index.count() == 2
        assert set(index.document_hashes("s1")) == {"docs/refund.md", "docs/ops.md"}
        assert index.delete_source("s1") == 2
        assert index.count() == 0
        assert index.delete_source("s1") == 0

        with pytest.raises(ConfigError, match="dimensional"):
            index.upsert(chunk_a, [1.0, 2.0, 3.0], source_id="s1", document_hash="x")
        with pytest.raises(ConfigError):
            index.search([])
        with pytest.raises(ConfigError):
            index.search([float("nan"), 1.0])
        with pytest.raises(ConfigError):
            index.search([1.0, 1.0], top_k=0)
        with pytest.raises(ConfigError):
            index.search([1.0, 1.0, 1.0])
        with pytest.raises(ConfigError):
            index.keyword_search("a", top_k=0)
    finally:
        index.close()

    if backend == "sqlite":
        reopened = SqliteIndex(tmp_path / "knowledge.db")
        assert reopened.count() == 0
        reopened.upsert(
            Chunk(text="persisted", source_uri="u", metadata={}),
            [1.0],
            source_id="persist",
            document_hash="h",
        )
        reopened.close()
        reopened.close()
        with pytest.raises(KnowledgeIndexError):
            reopened.count()
        check = SqliteIndex(tmp_path / "knowledge.db")
        assert check.count() == 1
        check.close()


def test_rerank_fusion_mmr_max_per_document_helpers() -> None:
    dense = [
        SearchHit(
            text="a",
            source_uri="doc1",
            metadata={"title": "A", "document_id": "doc1"},
            score=0.9,
            dense_rank=1,
            score_kind="dense",
        ),
        SearchHit(
            text="b",
            source_uri="doc1",
            metadata={"title": "A", "document_id": "doc1"},
            score=0.8,
            dense_rank=2,
            score_kind="dense",
        ),
    ]
    keyword = [
        SearchHit(
            text="b",
            source_uri="doc1",
            metadata={"title": "A", "document_id": "doc1"},
            score=2.5,
            keyword_rank=1,
            score_kind="keyword",
        ),
        SearchHit(
            text="c",
            source_uri="doc2",
            metadata={"title": "C", "document_id": "doc2"},
            score=1.5,
            keyword_rank=2,
            score_kind="keyword",
        ),
    ]
    fused = reciprocal_rank_fusion(dense, keyword)
    assert len(fused) == 3
    assert fused[0].text == "b"
    assert fused[0].score_kind == "rrf"
    assert fused[0].dense_rank == 2 and fused[0].keyword_rank == 1
    assert document_key(fused[0]) == "doc1"
    assert chunk_key(fused[0]) == fused[0].chunk_id
    with pytest.raises(ConfigError):
        reciprocal_rank_fusion(dense, k=0)

    capped = max_per_document(fused, 1)
    assert [hit.text for hit in capped] == ["b", "c"]
    with pytest.raises(ConfigError):
        max_per_document(fused, 0)

    query_vector = [1.0, 0.0]
    hits = [
        SearchHit(text="same", source_uri="d1", score=0.99),
        SearchHit(text="same2", source_uri="d1", score=0.98),
        SearchHit(text="different", source_uri="d2", score=0.90),
    ]
    vectors = [[1.0, 0.0], [0.99, 0.1], [0.8, 0.6]]
    selected = mmr_select(query_vector, hits, vectors, limit=2, lambda_=0.3)
    assert selected[0].text == "same"
    assert selected[1].text == "different"
    with pytest.raises(ConfigError):
        MMR(lambda_=2.0)
    with pytest.raises(ConfigError):
        mmr_select(query_vector, hits, vectors[:2], limit=2, lambda_=0.5)
    with pytest.raises(ConfigError):
        mmr_select(query_vector, hits, vectors, limit=0, lambda_=0.5)


def test_knowledge_base_ingest_search_hybrid_rerank_mmr_and_tool(
    tmp_path: Path,
) -> None:
    markdown_docs = {
        "docs/refund.md": """# Refund Policy

Refunds are available within 30 days of delivery for delivered orders.

## Approval

Refunds above $200 require manager approval.
""",
        "docs/ops.md": """# Ops Runbook

## Kubernetes

Pods in CrashLoopBackOff usually have a low memory limit.

## GitLab

Merge requests are listed per project.
""",
        "docs/shipping.md": """# Shipping

Orders usually ship within two business days.
""",
    }
    kb = KnowledgeBase(
        index=MemoryIndex(),
        embedder=HashEmbedder(dimensions=128),
        chunker=SectionsChunker(max_tokens=80, overlap=10),
        source="handbook",
    )
    report = kb.ingest(
        [
            Document.from_markdown(uri=uri, text=text, metadata={"product": "shop"})
            for uri, text in markdown_docs.items()
        ],
        source_id="handbook",
        replace=True,
    )
    assert report.documents == 3
    assert report.changed == 3 and report.skipped == 0
    assert report.chunks == 5
    assert report.deleted == 0
    assert kb.count() == 5
    assert "duration_ms" in report.to_dict()

    # Incremental ingest skips unchanged docs.
    incremental = kb.ingest(
        [
            Document.from_markdown(uri=uri, text=text, metadata={"product": "shop"})
            for uri, text in markdown_docs.items()
        ],
        source_id="handbook",
        replace=True,
        incremental=True,
    )
    assert incremental.chunks == 0
    assert incremental.skipped == 3
    assert incremental.changed == 0

    dense = kb.search("manager approval refund", top_k=2)
    assert dense and dense[0].source_uri == "docs/refund.md"
    hybrid = kb.search("how long for a refund", top_k=3, hybrid=True)
    assert hybrid and all(hit.score_kind == "rrf" for hit in hybrid)
    assert hybrid[0].source_uri == "docs/refund.md"
    forbidden = kb.search("refund", top_k=5, filters={"product": "other"})
    assert forbidden == []
    assert (
        kb.search("pods crashloopbackoff", top_k=1, source_id="handbook")[0].source_uri
        == "docs/ops.md"
    )
    assert kb.search("pods", top_k=1, source_id="missing") == []

    with pytest.raises(ConfigError, match="empty"):
        kb.search("   ")
    with pytest.raises(ConfigError, match="hybrid"):
        kb.search("refund", hybrid=True, min_score=0.1)
    with pytest.raises(ConfigError, match="top_k"):
        kb.search("refund", top_k=0)

    capped = kb.search("refund policy", top_k=3, max_per_document=1)
    assert len({hit.source_uri for hit in capped}) == len(capped)

    reranked = kb.search(
        "refund policy",
        top_k=2,
        rerank=lambda _q, hits: list(reversed(hits)),
    )
    assert reranked[0].score_kind == "rerank"
    assert reranked[0].rerank_rank == 1
    assert [hit.rerank_rank for hit in reranked] == [1, 2]

    diverse = kb.search("refund policy kubernetes", top_k=2, mmr=MMR(lambda_=0.5))
    assert len(diverse) == 2

    # Update one document: old chunks are reconciled away.
    updated = kb.ingest(
        [
            Document.from_markdown(
                uri="docs/refund.md",
                text="# Refund Policy\n\nRefunds are available within 14 days.",
                metadata={"product": "shop"},
            )
        ],
        source_id="handbook",
        replace=False,
    )
    assert updated.changed == 1
    assert updated.deleted >= 1
    assert kb.count() == 4  # 1 updated + 2 ops + 1 shipping
    updated_hits = kb.search("refund 14 days", top_k=4)
    assert any("14 days" in hit.text for hit in updated_hits)
    assert all("30 days" not in hit.text for hit in updated_hits)

    # add_text / add_markdown / add_file / add_directory.
    kb.add_text("Standalone note about paging.", uri="notes/paging.txt", title="Paging")
    assert kb.search("paging note", top_k=1)[0].source_uri == "notes/paging.txt"
    kb.add_markdown("# Faq\n\nUse the dashboard.", uri="docs/faq.md")
    assert kb.search("dashboard faq", top_k=1)[0].source_uri == "docs/faq.md"

    files = tmp_path / "corpus"
    files.mkdir()
    (files / "a.md").write_text(
        "# A\n\nAlpha document about refunds.", encoding="utf-8"
    )
    (files / "b.txt").write_text("Beta document about kubernetes.", encoding="utf-8")
    (files / "ignore.bin").write_bytes(b"\x00\x01")
    directory_report = kb.add_directory(files, source_id="files")
    assert directory_report.documents == 2
    assert kb.search("alpha refunds", top_k=1)[0].source_uri == str(files / "a.md")
    single = kb.add_file(files / "b.txt", source_id="single")
    assert single.chunks == 1
    assert kb.search("beta kubernetes", top_k=1)[0].source_uri == str(files / "b.txt")
    with pytest.raises(ConfigError):
        kb.add_file(tmp_path / "missing.txt")
    with pytest.raises(ConfigError):
        kb.add_directory(tmp_path / "missing-dir")

    # Context formatting has citations and respects the budget.
    hits = kb.search("refund", top_k=2, hybrid=True)
    context = format_context(hits, max_chars=500)
    assert "[1] Refund Policy" in context
    assert "docs/refund.md" in context
    assert len(context) <= 500
    assert format_context([]) == ""
    with pytest.raises(ConfigError):
        format_context(hits, max_chars=0)

    # Query a bare index with an explicit embedder.
    bare = query(
        kb.index, "refund policy", embedder=HashEmbedder(dimensions=128), top_k=1
    )
    assert bare and bare[0].source_uri == "docs/refund.md"
    with pytest.raises(ConfigError, match="embedder"):
        query(kb.index, "refund")

    # as_tool returns a TypedTool usable by LangChain create_agent.
    tool = kb.as_tool(name="search_handbook", top_k=2, hybrid=True)
    assert isinstance(tool, TypedTool)
    assert tool.name == "search_handbook"
    tool_output = tool.invoke({"query": "manager approval refund"})
    assert "docs/refund.md" in str(tool_output)

    # Async convenience wrappers and lifecycle helpers.
    extra = Document.from_markdown(uri="docs/async.md", text="# Async\n\nAsync doc.")
    report_async = asyncio.run(kb.aingest([extra], source_id="handbook"))
    assert report_async.chunks == 1
    hits_async = asyncio.run(kb.asearch("async doc", top_k=1))
    assert hits_async and hits_async[0].source_uri == "docs/async.md"
    assert kb.delete_source("handbook") >= 1
    kb.close()
    asyncio.run(kb.aclose())


def test_knowledge_operations_are_traced_with_nested_spans() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    kb = KnowledgeBase(
        index=MemoryIndex(),
        embedder=HashEmbedder(dimensions=64),
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    with tracer.trace("rag", {"q": "refund"}) as active:
        kb.add_markdown(
            "# Refund\n\nRefunds within 30 days.\n\n## Approval\n\nAbove $200 needs manager.",
            uri="docs/refund.md",
        )
        hits = kb.search("refund window", top_k=2, hybrid=True)
        active.set_output({"hits": len(hits)})
    trace = store.get_trace(store.list_traces(limit=1)[0]["id"])
    assert trace is not None
    spans = trace["spans"]
    kinds = {span["kind"] for span in spans}
    assert {"retriever", "embedding", "index"} <= kinds
    names = {span["name"] for span in spans}
    assert {
        "knowledge.ingest",
        "knowledge.embeddings.embed_documents",
        "knowledge.index.upsert",
        "knowledge.index.reconcile",
        "knowledge.query",
        "knowledge.embeddings.embed_query",
        "knowledge.index.search",
        "knowledge.index.keyword_search",
    } <= names
    by_name = {span["name"]: span for span in spans}
    query_span = by_name["knowledge.query"]
    assert query_span["kind"] == "retriever"
    assert query_span["input"]["query"] == "refund window"
    assert by_name["knowledge.embeddings.embed_query"]["parent_id"] == query_span["id"]
    assert by_name["knowledge.index.search"]["parent_id"] == query_span["id"]
    assert by_name["knowledge.index.keyword_search"]["parent_id"] == query_span["id"]
    assert query_span["output"]["hits"] == 2

    # Without an active trace the same calls still work.
    assert kb.search("refund", top_k=1)
    store.close()


def test_retrieval_evaluation_metrics_and_report() -> None:
    metrics = retrieval_metrics(["d1", "d2"], ["d2", "d3", "d1"], k=3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx(1.0)
    assert metrics["hit_rate"] == 1.0
    expected_ndcg = (1.0 + 1.0 / 2.0) / (1.0 + 1.0 / 1.584962500721156)
    assert metrics["ndcg"] == pytest.approx(expected_ndcg)
    empty = retrieval_metrics([], ["d1"], k=2)
    assert all(value == 0.0 for value in empty.values())
    with pytest.raises(ConfigError):
        retrieval_metrics(["a"], ["a"], k=0)

    def hit(uri: str, text: str = "t", **metadata: Any) -> SearchHit:
        return SearchHit(text=text, source_uri=uri, metadata=metadata, score=1.0)

    assert document_key(hit("u", document_id="d")) == "d"
    assert document_key(hit("u")) == "u"
    assert chunk_key(hit("u")) == hit("u").chunk_id

    cases = [
        RetrievalCase(query="q1", relevant=["d1"], name="first"),
        RetrievalCase(query="q2", relevant=["d2", "d3"]),
    ]

    def retrieve(query: str, limit: int) -> list[SearchHit]:
        if query == "q1":
            return [hit("d1"), hit("x")]
        return [hit("x"), hit("d2")]

    def key(item: SearchHit) -> str:
        if item.source_uri == "d1":
            return "d1"
        if item.source_uri == "d2":
            return "d2"
        if item.source_uri == "d3":
            return "d3"
        return item.source_uri

    report = evaluate_retrieval(cases, retrieve, k=2, key=key)
    assert report.k == 2
    assert report.hit_rate == 1.0
    assert report.mrr == pytest.approx((1.0 + 0.5) / 2)
    assert report.cases[0].name == "first"
    assert report.cases[1].name == "case-2"
    data = report.to_dict()
    assert data["metrics"]["mrr"] == pytest.approx(report.mrr)
    assert len(data["cases"]) == 2
    rendered = report.render()
    assert "retrieval · k=2" in rendered and "first" in rendered
    with pytest.raises(ConfigError):
        evaluate_retrieval(cases, retrieve, k=0)
    with pytest.raises(ConfigError):
        evaluate_retrieval([], retrieve, k=2)

    kb = KnowledgeBase(
        index=MemoryIndex(),
        embedder=HashEmbedder(dimensions=64),
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    kb.add_markdown("# Refund\n\nRefund within 30 days.", uri="docs/refund.md")
    kb_report = evaluate_kb(
        kb,
        [RetrievalCase("refund window", ("docs/refund.md",))],
        k=1,
        hybrid=True,
    )
    assert kb_report.hit_rate == 1.0 and kb_report.recall == 1.0
    kb.close()
