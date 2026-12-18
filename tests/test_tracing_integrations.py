from __future__ import annotations

import asyncio
import json
from typing import Any, TypedDict

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from fast_assistant import (
    ModelPrice,
    Pricing,
    ResourceRegistry,
    TracedEmbeddings,
    TracedIndex,
    TracedVectorStore,
    Tracer,
    TraceStore,
    traced,
    typed_node,
)
from fast_assistant.web import create_dashboard_app


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class FakeRetriever(BaseRetriever):
    docs: list[Document] = Field(default_factory=list)
    fail: bool = False

    def _get_relevant_documents(
        self, query: str, *, run_manager: Any
    ) -> list[Document]:
        if self.fail:
            raise RuntimeError("retriever failed with sk-retrieversecret123456")
        return self.docs


def test_retriever_callbacks_auto_span_success_and_error() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    store = TraceStore(":memory:")
    tracer = Tracer(store)
    retriever = FakeRetriever(
        docs=[
            Document(
                page_content="Refund is available within 14 days of delivery.",
                metadata={"source": "refund-policy.md", "page": 2},
            ),
            Document(
                page_content="A second matching document with a much longer body.",
                metadata={"source": "faq.md"},
            ),
        ]
    )
    registry = ResourceRegistry()
    registry.register(FakeRetriever, retriever)

    def answer(question: Question, retriever: FakeRetriever) -> Answer:
        docs = retriever.invoke(question.text)
        return Answer(text=str(len(docs)))

    builder = StateGraph(State)
    builder.add_node(
        "answer",
        typed_node(answer, state_schema=State, registry=registry),
    )
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    traced = tracer.wrap(builder.compile(), name="rag-app")
    state = traced.invoke({"question": Question(text="refund policy")})
    assert state["answer"] == Answer(text="2")
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    node_span = next(item for item in detail["spans"] if item["kind"] == "node")
    retriever_span = next(
        item for item in detail["spans"] if item["kind"] == "retriever"
    )
    assert retriever_span["parent_id"] == node_span["id"]
    assert retriever_span["status"] == "success"
    assert retriever_span["input"] == {"query": "refund policy"}
    output = retriever_span["output"]
    assert output["count"] == 2
    assert output["documents"][0]["source"] == "refund-policy.md"
    assert "Refund is available" in output["documents"][0]["preview"]
    assert output["documents"][0]["metadata"]["page"] == 2

    retriever.fail = True
    with pytest.raises(RuntimeError, match="retriever failed"):
        traced.invoke({"question": Question(text="fail please")})
    error_trace = store.list_traces()[0]
    assert error_trace["status"] == "error"
    error_detail = store.get_trace(error_trace["id"])
    assert error_detail is not None
    error_span = next(
        item for item in error_detail["spans"] if item["kind"] == "retriever"
    )
    assert error_span["status"] == "error"
    assert "[redacted]" in error_span["error"]
    assert "sk-retrieversecret123456" not in str(error_detail)


class FakeEmbedder:
    model = "fake-embed"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail or any("boom" in text for text in texts):
            raise ValueError("embed failed with sk-embedsecret12345678")
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return [0.4, 0.5, 0.6]


class AsyncEmbedder:
    model = "async-embed"

    def __init__(self) -> None:
        self.calls = 0

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        await asyncio.sleep(0)
        return [[1.0, 2.0] for _ in texts]

    async def aembed_query(self, text: str) -> list[float]:
        self.calls += 1
        await asyncio.sleep(0)
        return [3.0, 4.0]


def test_traced_embeddings_spans_cost_and_no_raw_vectors() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    store = TraceStore(":memory:")
    pricing = Pricing({"fake-embed": ModelPrice(1.0, 0.0)})
    tracer = Tracer(store, pricing=pricing)
    embedder = FakeEmbedder()
    wrapped = TracedEmbeddings(
        embedder,
        name="docs",
        token_counter=lambda texts: sum(len(str(text).split()) for text in texts),
    )
    registry = ResourceRegistry()
    registry.register(TracedEmbeddings, wrapped)

    def answer(question: Question, embeddings: TracedEmbeddings) -> Answer:
        vectors = embeddings.embed_documents(["hello world", "other"])
        query_vector = embeddings.embed_query("hello world")
        return Answer(text=f"{len(vectors)}:{len(query_vector)}")

    builder = StateGraph(State)
    builder.add_node(
        "answer",
        typed_node(answer, state_schema=State, registry=registry),
    )
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    traced = tracer.wrap(builder.compile(), name="embed-app")
    state = traced.invoke({"question": Question(text="embed")})
    assert state["answer"] == Answer(text="2:3")
    assert embedder.calls == 2
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    node_span = next(item for item in detail["spans"] if item["kind"] == "node")
    embeddings_spans = [item for item in detail["spans"] if item["kind"] == "embedding"]
    assert [item["name"] for item in embeddings_spans] == [
        "docs.embed_documents",
        "docs.embed_query",
    ]
    docs_span, query_span = embeddings_spans
    assert docs_span["parent_id"] == node_span["id"]
    assert query_span["parent_id"] == node_span["id"]
    assert docs_span["input"] == {
        "count": 2,
        "preview": ["hello world", "other"],
    }
    assert docs_span["output"] == {"count": 2, "dimensions": 3}
    assert query_span["input"] == {"query": "hello world"}
    assert query_span["output"] == {"count": 1, "dimensions": 3}
    assert docs_span["metadata"]["model"] == "fake-embed"
    assert docs_span["metadata"]["token_usage"] == {"prompt_tokens": 3}
    assert docs_span["metadata"]["cost_usd"] == pytest.approx(3e-6)
    assert query_span["metadata"]["cost_usd"] == pytest.approx(2e-6)
    raw = json.dumps(detail)
    assert "[0.1, 0.2, 0.3]" not in raw
    assert "[0.4, 0.5, 0.6]" not in raw
    assert "0.2" not in str(docs_span["output"])
    assert "embedder" in docs_span["metadata"]


def test_traced_embeddings_error_and_async_methods() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    failing = TracedEmbeddings(FakeEmbedder(fail=True), name="docs")
    with (
        pytest.raises(ValueError, match="embed failed"),
        tracer.trace("embed-error"),
    ):
        failing.embed_documents(["boom"])
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    span_item = detail["spans"][0]
    assert span_item["kind"] == "embedding"
    assert span_item["status"] == "error"
    assert "[redacted]" in span_item["error"]
    assert "sk-embedsecret12345678" not in str(detail)

    async_embedder = AsyncEmbedder()
    wrapped = TracedEmbeddings(async_embedder, name="async-docs")

    async def run_async() -> tuple[int, int]:
        docs = await wrapped.aembed_documents(["a", "b"])
        vector = await wrapped.aembed_query("q")
        return len(docs), len(vector)

    with tracer.trace("async-embed"):
        assert asyncio.run(run_async()) == (2, 2)
    assert async_embedder.calls == 2
    async_detail = store.get_trace(store.list_traces()[0]["id"])
    assert async_detail is not None
    async_spans = [
        item for item in async_detail["spans"] if item["kind"] == "embedding"
    ]
    assert [item["name"] for item in async_spans] == [
        "async-docs.embed_documents",
        "async-docs.embed_query",
    ]
    assert async_spans[0]["output"] == {"count": 2, "dimensions": 2}
    assert async_spans[1]["output"] == {"count": 1, "dimensions": 2}
    assert async_spans[0]["metadata"]["model"] == "async-embed"


class FakeVectorStore:
    def __init__(self) -> None:
        self.docs: dict[str, Document] = {}

    def add_documents(self, documents: list[Document], **kwargs: Any) -> list[str]:
        ids: list[str] = []
        for index, doc in enumerate(documents):
            doc_id = str(doc.metadata.get("id", index))
            self.docs[doc_id] = doc
            ids.append(doc_id)
        return ids

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> int:
        removed = 0
        for doc_id in ids or []:
            if self.docs.pop(doc_id, None) is not None:
                removed += 1
        return removed

    def similarity_search(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[Document]:
        return [
            Document(
                page_content=f"hit {index}: {query}",
                metadata={"source": f"doc-{index}.md"},
            )
            for index in range(min(k, 2))
        ]

    def similarity_search_with_score(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        return [
            (doc, 0.5 + index / 10)
            for index, doc in enumerate(self.similarity_search(query, k=k))
        ]

    def extra(self) -> str:
        return "delegated"


def test_traced_vector_store_operations_and_delegation() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    raw_store = FakeVectorStore()
    wrapped = TracedVectorStore(raw_store, name="kb", collection="docs")
    assert isinstance(wrapped, TracedIndex)

    with tracer.trace("index-ops") as active:
        ids = wrapped.add_documents(
            [
                Document(page_content="alpha", metadata={"id": "1", "source": "a.md"}),
                Document(page_content="beta", metadata={"id": "2", "source": "b.md"}),
            ]
        )
        assert ids == ["1", "2"]
        hits = wrapped.similarity_search("hello", k=2)
        assert [doc.metadata["source"] for doc in hits] == ["doc-0.md", "doc-1.md"]
        scored = wrapped.similarity_search_with_score("hello", k=1)
        assert scored[0][1] == 0.5
        removed = wrapped.delete(["1"])
        assert removed == 1
        assert wrapped.extra() == "delegated"
        active.set_output({"ids": ids, "removed": removed})

    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    spans = detail["spans"]
    assert all(item["kind"] == "index" for item in spans)
    assert [item["name"] for item in spans] == [
        "kb.add_documents",
        "kb.similarity_search",
        "kb.similarity_search_with_score",
        "kb.delete",
    ]
    add_span = spans[0]
    assert add_span["input"]["count"] == 2
    assert add_span["input"]["documents"][0]["source"] == "a.md"
    assert add_span["output"] == {"count": 2, "ids": ["1", "2"]}
    assert add_span["metadata"]["collection"] == "docs"
    assert add_span["metadata"]["store"] == "FakeVectorStore"
    search_span = spans[1]
    assert search_span["input"] == {"query": "hello", "k": 2, "filter": None}
    assert search_span["output"]["count"] == 2
    assert search_span["output"]["documents"][0]["source"] == "doc-0.md"
    scored_span = spans[2]
    assert scored_span["output"]["documents"][0]["score"] == 0.5
    delete_span = spans[3]
    assert delete_span["input"]["ids"] == {"count": 1, "ids": ["1"]}
    assert delete_span["output"] == {"result": 1}


def test_traced_decorator_sync_async_and_error() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)

    @traced(kind="index", name="index.rebuild")
    def rebuild(folder: str, *, force: bool = False) -> dict[str, Any]:
        return {"folder": folder, "force": force}

    @traced(kind="ingest")
    async def ingest(doc_id: str) -> str:
        await asyncio.sleep(0)
        return f"ingested:{doc_id}"

    @traced(kind="index")
    def failing() -> None:
        raise RuntimeError("rebuild failed")

    with tracer.trace("decorated") as active:
        assert rebuild("kb", force=True) == {"folder": "kb", "force": True}
        assert asyncio.run(ingest("d1")) == "ingested:d1"
        with pytest.raises(RuntimeError, match="rebuild failed"):
            failing()
        active.set_output("done")

    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    spans = detail["spans"]
    assert [item["kind"] for item in spans] == ["index", "ingest", "index"]
    rebuild_span, ingest_span, failing_span = spans
    assert rebuild_span["name"] == "index.rebuild"
    assert rebuild_span["input"] == {"args": ["kb"], "kwargs": {"force": True}}
    assert rebuild_span["output"] == {"folder": "kb", "force": True}
    assert rebuild_span["status"] == "success"
    assert ingest_span["name"].endswith("ingest")
    assert ingest_span["output"] == "ingested:d1"
    assert failing_span["status"] == "error"
    assert "RuntimeError: rebuild failed" in failing_span["error"]


def test_store_and_dashboard_filter_traces_by_span_kind() -> None:
    store = TraceStore(":memory:")
    embedding_trace = store.create_trace("embedding-job")
    store.add_span(
        embedding_trace, "docs.embed_documents", kind="embedding", duration_ms=1.0
    )
    store.finish_trace(embedding_trace, status="success")

    llm_trace = store.create_trace("llm-job")
    store.add_span(llm_trace, "chat", kind="llm", duration_ms=1.0)
    store.finish_trace(llm_trace, status="success")

    assert [item["id"] for item in store.list_traces(kind="embedding")] == [
        embedding_trace
    ]
    assert [item["id"] for item in store.list_traces(kind="llm")] == [llm_trace]
    assert store.list_traces(kind="index") == []

    with TestClient(create_dashboard_app(store)) as client:
        traces = client.get("/api/traces?kind=embedding").json()["items"]
        assert [item["id"] for item in traces] == [embedding_trace]
        html = client.get("/traces").text
        assert 'id="kind"' in html
        assert '<option value="embedding">embedding</option>' in html
        assert "kind-embedding" in html
        assert 'kind="kind"' not in html  # sanity: class built in JS template
