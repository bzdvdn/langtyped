from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document as LangChainDocument

from langtyped.evals import JudgeCache
from langtyped.knowledge import (
    ConfigError,
    HashEmbedder,
    InMemoryConnector,
    KnowledgeBase,
    LangChainReranker,
    LangChainVectorStoreIndex,
    MemoryIndex,
    RagAnswer,
    RagCase,
    SectionsChunker,
    cosine_similarity,
    evaluate_rag,
    evaluate_rag_async,
)


class FakeVectorStore:
    """Small provider-shaped LangChain vector store used to test the adapter."""

    def __init__(self, embedder: Any) -> None:
        self.embedder = embedder
        self.documents: dict[str, LangChainDocument] = {}
        self.vectors: dict[str, list[float]] = {}
        self.deleted: list[list[str]] = []

    def add_documents(
        self, documents: list[LangChainDocument], **kwargs: Any
    ) -> list[str]:
        ids = list(kwargs.get("ids") or [])
        if len(ids) != len(documents):
            ids = [
                str(doc.id or f"generated-{index}")
                for index, doc in enumerate(documents)
            ]
        vectors = self.embedder.embed_documents([doc.page_content for doc in documents])
        for doc_id, doc, vector in zip(ids, documents, vectors, strict=True):
            self.documents[doc_id] = doc
            self.vectors[doc_id] = vector
        return ids

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool:
        selected = list(ids or [])
        self.deleted.append(selected)
        for doc_id in selected:
            self.documents.pop(doc_id, None)
            self.vectors.pop(doc_id, None)
        return True

    def similarity_search_with_score_by_vector(
        self, vector: list[float], k: int = 4, **kwargs: Any
    ) -> list[tuple[LangChainDocument, float]]:
        scored = [
            (cosine_similarity(vector, stored), doc)
            for doc_id, doc in self.documents.items()
            if (stored := self.vectors[doc_id]) is not None
        ]
        scored.sort(key=lambda item: (-item[0], item[1].page_content))
        return [(doc, score) for score, doc in scored[:k]]


class RankOnlyVectorStore:
    def __init__(self) -> None:
        self.documents: dict[str, LangChainDocument] = {}

    def add_documents(
        self, documents: list[LangChainDocument], **kwargs: Any
    ) -> list[str]:
        ids = list(kwargs.get("ids") or [str(doc.id) for doc in documents])
        for doc_id, document in zip(ids, documents, strict=True):
            self.documents[doc_id] = document
        return ids

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool:
        for doc_id in ids or []:
            self.documents.pop(doc_id, None)
        return True

    def similarity_search_by_vector(
        self, embedding: list[float], k: int = 4, **kwargs: Any
    ) -> list[LangChainDocument]:
        return list(reversed(list(self.documents.values())))[:k]


def test_langchain_vector_store_index_dense_hybrid_sync_and_reset(
    tmp_path: Path,
) -> None:
    embedder = HashEmbedder(64)
    store = FakeVectorStore(embedder)
    state_path = tmp_path / "state.db"
    index = LangChainVectorStoreIndex(store, state_path=state_path)
    kb = KnowledgeBase(
        index,
        embedder,
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    kb.add_markdown(
        "# Refund\n\nRefunds within 30 days.",
        uri="refund.md",
        metadata={"product": "shop"},
        source_id="docs",
    )
    kb.add_markdown(
        "# Runbook\n\nCrashLoopBackOff pods restart.",
        uri="runbook.md",
        metadata={"product": "ops"},
        source_id="docs",
    )
    assert len(store.documents) == 2

    dense = kb.search("refund 30 days", top_k=2, source_id="docs")
    assert dense and dense[0].source_uri == "refund.md"
    assert dense[0].score_kind == "dense"
    hybrid = kb.search("refund 30 days", top_k=2, source_id="docs", hybrid=True)
    assert hybrid and hybrid[0].source_uri == "refund.md"
    assert any(hit.score_kind == "rrf" for hit in hybrid)
    filtered = kb.search("pods", top_k=2, filters={"product": "ops"}, source_id="docs")
    assert filtered and filtered[0].source_uri == "runbook.md"
    assert kb.search("refund", top_k=2, source_id="other") == []

    # Updating a document deletes stale vector ids and adds the new chunks.
    old_ids = set(store.documents)
    kb.add_markdown(
        "# Refund\n\nRefunds within 45 days.",
        uri="refund.md",
        metadata={"product": "shop"},
        source_id="docs",
    )
    assert len(store.documents) == 2
    assert set(store.documents) != old_ids
    assert kb.search("refund 45 days", top_k=1, source_id="docs")

    # A fresh adapter over the same state file retains incremental hashes.
    fresh = KnowledgeBase(
        LangChainVectorStoreIndex(store, state_path=state_path),
        embedder,
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    assert "refund.md" in fresh.index.document_hashes("docs")
    assert fresh.index.listing_fingerprints("docs") == {}
    fresh.index.set_listing_fingerprints("docs", {"refund.md": "fp"})
    assert fresh.index.listing_fingerprints("docs") == {"refund.md": "fp"}

    # Connector incremental sync works with the adapter too.
    connector = InMemoryConnector(
        {"a.md": "# A\n\nalpha content", "b.md": "# B\n\nbeta content"},
        source_id="mem",
    )
    synced = fresh.ingest_connector(connector)
    assert synced.documents == 2 and synced.changed == 2
    second = fresh.ingest_connector(connector)
    assert second.changed == 0 and second.skipped == 2
    connector.delete("a.md")
    removed = fresh.ingest_connector(connector)
    assert removed.deleted_documents == 1
    assert all(
        doc.metadata.get("_langtyped_uri") != "a.md" for doc in store.documents.values()
    )

    # delete_source removes vector ids and state points.
    assert fresh.delete_source("mem") >= 1
    assert fresh.count() == 2  # refund.md + runbook.md from source "docs"
    assert all(
        doc.metadata.get("_langtyped_source_id") != "mem"
        for doc in store.documents.values()
    )

    # reset clears vector ids and allows a different embedder signature.
    fresh.index.reset()
    assert store.documents == {}
    reset_kb = KnowledgeBase(
        fresh.index,
        HashEmbedder(32),
        chunker=SectionsChunker(max_tokens=60, overlap=5),
        reset=True,
    )
    assert reset_kb.count() == 0
    assert reset_kb.index.metadata()["embedder"] == "hash:32"
    reset_kb.close()

    rank_only = KnowledgeBase(
        LangChainVectorStoreIndex(RankOnlyVectorStore()),
        HashEmbedder(32),
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    rank_only.add_markdown("# A\n\nfirst", uri="a.md")
    rank_only.add_markdown("# B\n\nsecond", uri="b.md")
    ranked = rank_only.search("anything", top_k=2)
    assert [hit.score for hit in ranked] == [1.0, 0.5]
    assert ranked[0].source_uri == "b.md"
    rank_only.close()


def test_langchain_reranker_adapter_and_errors() -> None:
    class FakeCompressor:
        def compress_documents(
            self, documents: list[LangChainDocument], query: str
        ) -> list[LangChainDocument]:
            assert query == "refund"
            output = []
            for rank, document in enumerate(reversed(documents), start=1):
                output.append(
                    LangChainDocument(
                        id=document.id,
                        page_content=document.page_content,
                        metadata={
                            **document.metadata,
                            "relevance_score": 1.0 / rank,
                        },
                    )
                )
            return output

    kb = KnowledgeBase(
        index=MemoryIndex(),
        embedder=HashEmbedder(64),
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    kb.add_markdown("# Refund\n\nRefund within 30 days.", uri="refund.md")
    kb.add_markdown("# Runbook\n\nPods restart.", uri="runbook.md")
    reranked = kb.search(
        "refund",
        top_k=2,
        rerank=LangChainReranker(FakeCompressor(), top_k=1),
    )
    assert len(reranked) == 1
    assert reranked[0].score_kind == "rerank"
    assert reranked[0].rerank_rank == 1
    assert reranked[0].score == 1.0

    plain = kb.search(
        "refund",
        top_k=2,
        rerank=LangChainReranker(lambda _q, hits: list(reversed(hits))),
    )
    assert [hit.source_uri for hit in plain][0] != reranked[0].source_uri or len(
        plain
    ) == 2

    with pytest.raises(ConfigError, match="reranker"):
        LangChainReranker(object())
    with pytest.raises(ConfigError, match="top_k"):
        LangChainReranker(FakeCompressor(), top_k=0)


def test_evaluate_rag_retrieval_and_llm_judge_metrics() -> None:
    kb = KnowledgeBase(
        index=MemoryIndex(),
        embedder=HashEmbedder(64),
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    kb.add_markdown(
        "# Refund\n\nRefunds within 30 days of delivery.", uri="docs/refund.md"
    )
    kb.add_markdown(
        "# Runbook\n\nRestart pods with kubectl rollout restart.",
        uri="docs/runbook.md",
    )
    prompts: list[str] = []

    def judge(prompt: str) -> dict[str, Any]:
        prompts.append(prompt)
        return {"score": 1.0, "passed": True, "reason": "grounded"}

    def answer(query: str, hits: Any) -> RagAnswer:
        assert query
        return RagAnswer(
            answer="Refunds are available within 30 days.",
            contexts=tuple(hit.text for hit in hits),
            sources=tuple(hit.source_uri for hit in hits),
        )

    cache = JudgeCache()
    report = evaluate_rag(
        kb,
        [
            RagCase(
                "How long is the refund window?",
                expected="30 days",
                relevant=("docs/refund.md",),
                name="refund",
            )
        ],
        answer,
        k=2,
        judge=judge,
        judge_cache=cache,
        search_kwargs={"hybrid": True},
    )
    assert report.total == 1
    assert report.passed == 1
    assert report.cases[0].case_id == "refund"
    assert report.cases[0].output.answer == "Refunds are available within 30 days."
    scores = report.metric_scores()
    assert scores["retrieval_hit_rate"] == 1.0
    assert scores["retrieval_recall"] == 1.0
    assert scores["retrieval_mrr"] == 1.0
    assert scores["faithfulness"] == 1.0
    assert scores["answer_relevance"] == 1.0
    assert len(prompts) == 2
    assert cache.stats()["size"] == 2
    assert "contexts" in prompts[0].lower()
    assert "question" in prompts[1].lower()

    # Re-running with the same cache does not call the judge again.
    cached_report = evaluate_rag(
        kb,
        [
            RagCase(
                "How long is the refund window?",
                expected="30 days",
                relevant=("docs/refund.md",),
                name="refund",
            )
        ],
        answer,
        k=2,
        judge=judge,
        judge_cache=cache,
        search_kwargs={"hybrid": True},
    )
    assert cached_report.passed == 1
    assert len(prompts) == 2

    # String answers are accepted and contexts are attached from hits.
    string_report = evaluate_rag(
        kb,
        [RagCase("refund window", relevant=("docs/refund.md",))],
        lambda _q, _hits: "Refunds within 30 days.",
        k=1,
        search_kwargs={"hybrid": True},
    )
    assert string_report.passed == 1
    assert string_report.metric_scores()["retrieval_hit_rate"] == 1.0

    with pytest.raises(ConfigError, match="judge model"):
        evaluate_rag(kb, [RagCase("refund")], answer, k=1)
    with pytest.raises(ConfigError, match="RagCase.query"):
        evaluate_rag(
            kb,
            [RagCase("  ")],
            answer,
            k=1,
            judge=judge,
        )

    async def async_judge(prompt: str) -> str:
        assert prompt
        return json.dumps({"score": 0.8, "passed": True, "reason": "ok"})

    async def async_answer(query: str, hits: Any) -> str:
        assert query and hits
        return "Async answer"

    async_report = asyncio.run(
        evaluate_rag_async(
            kb,
            [RagCase("refund window", relevant=("docs/refund.md",))],
            async_answer,
            k=1,
            judge=async_judge,
            search_kwargs={"hybrid": True},
        )
    )
    assert async_report.passed == 1
    assert async_report.metric_scores()["faithfulness"] == 0.8
