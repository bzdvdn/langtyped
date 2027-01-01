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

from langtyped import ResourceRegistry, Tracer, TraceStore, typed_node
from langtyped.tracing import (
    ModelPrice,
    Pricing,
    TraceCall,
    TracedEmbeddings,
    TracedIndex,
    TracedProxy,
    TracedVectorStore,
    collect_tool_runs,
    current_tool_runs,
    traced,
    traced_resource,
)
from langtyped.web import create_dashboard_app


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


def test_traced_selectors_fast_path_async_and_safe_fallback() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    selector_calls = 0

    def counting_input(text: str) -> dict[str, Any]:
        nonlocal selector_calls
        selector_calls += 1
        return {"text": text}

    @traced(
        name="orders.lookup",
        kind="tool",
        input_selector=counting_input,
        output_selector=lambda answer: answer.model_dump(mode="json"),
        metadata={"provider": "order_book"},
    )
    def lookup(text: str) -> Answer:
        return Answer(text="A:" + text)

    # No active trace: direct call, selectors are not invoked.
    assert lookup("ORD-1") == Answer(text="A:ORD-1")
    assert selector_calls == 0

    class Orders:
        @traced(
            name="orders.method",
            kind="tool",
            input_selector=lambda self, text: {"text": text},
            output_selector=lambda result: {"value": result},
            metadata=lambda self, text: {"provider": "method"},
        )
        def lookup(self, text: str) -> str:
            return "m:" + text

    @traced(
        kind="tool",
        name="aecho",
        input_selector=lambda value: {"value": value},
        output_selector=lambda result: {"echo": result},
        metadata={"static": True},
    )
    async def aecho(value: str) -> str:
        await asyncio.sleep(0)
        return "async:" + value

    @traced(
        kind="tool",
        name="fragile-selectors",
        input_selector=lambda *_args, **_kwargs: 1 / 0,
        output_selector=lambda _result: 1 / 0,
        metadata=lambda *_args, **_kwargs: 1 / 0,
    )
    def fragile(value: int) -> int:
        return value * 2

    with tracer.trace("selectors") as active:
        assert lookup("ORD-2") == Answer(text="A:ORD-2")
        assert Orders().lookup("x") == "m:x"
        assert asyncio.run(aecho("y")) == "async:y"
        assert fragile(3) == 6
        active.set_output("ok")

    assert selector_calls == 1
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    spans = {span["name"]: span for span in detail["spans"]}
    lookup_span = spans["orders.lookup"]
    assert lookup_span["kind"] == "tool"
    assert lookup_span["input"] == {"text": "ORD-2"}
    assert lookup_span["output"] == {"text": "A:ORD-2"}
    assert lookup_span["metadata"]["provider"] == "order_book"

    method_span = spans["orders.method"]
    assert method_span["input"] == {"text": "x"}
    assert method_span["output"] == {"value": "m:x"}
    assert method_span["metadata"]["provider"] == "method"

    async_span = spans["aecho"]
    assert async_span["input"] == {"value": "y"}
    assert async_span["output"] == {"echo": "async:y"}
    assert async_span["metadata"]["static"] is True

    fragile_span = spans["fragile-selectors"]
    assert fragile_span["status"] == "success"
    assert fragile_span["input"] == {"args": [3], "kwargs": {}}
    assert fragile_span["output"] == 6


def test_traced_resource_proxy_traces_selected_methods_only() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)

    class Catalog:
        @property
        def size(self) -> int:
            return 2

        def get(self, key: str) -> dict[str, str]:
            return {"key": key}

        async def aget(self, key: str) -> str:
            await asyncio.sleep(0)
            return "async:" + key

        def untraced(self, value: int) -> int:
            return value + 1

    raw = Catalog()
    proxy = traced_resource(
        raw,
        label="catalog",
        calls={
            "get": TraceCall(
                kind="tool",
                input_selector=lambda key: {"key": key},
                output_selector=lambda result: {"found": result["key"]},
                metadata={"backend": "memory"},
            ),
            "aget": {
                "name": "catalog.aget",
                "kind": "tool",
                "input_selector": lambda key: {"key": key},
            },
        },
    )
    assert isinstance(proxy, TracedProxy)
    assert proxy.size == 2
    assert proxy.untraced(4) == 5
    assert raw.get("plain") == {"key": "plain"}

    with tracer.trace("proxy") as active:
        assert proxy.get("a") == {"key": "a"}
        assert asyncio.run(proxy.aget("b")) == "async:b"
        active.set_output("ok")

    assert [item["name"] for item in store.list_traces()] == ["proxy"]
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    spans = detail["spans"]
    assert [item["name"] for item in spans] == ["catalog.get", "catalog.aget"]
    get_span, aget_span = spans
    assert get_span["kind"] == "tool"
    assert get_span["input"] == {"key": "a"}
    assert get_span["output"] == {"found": "a"}
    assert get_span["metadata"]["backend"] == "memory"
    assert aget_span["input"] == {"key": "b"}
    assert aget_span["output"] == "async:b"

    with pytest.raises(ValueError, match="non-empty mapping"):
        traced_resource(raw, calls={})
    with pytest.raises(AttributeError, match="no attribute"):
        traced_resource(raw, calls={"missing": TraceCall()})
    with pytest.raises(TypeError, match="not callable"):
        traced_resource(raw, calls={"size": TraceCall()})
    with pytest.raises(TypeError, match="TraceCall or mapping"):
        traced_resource(raw, calls={"get": "bad"})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="metadata"):
        TraceCall(metadata="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind"):
        TraceCall(kind="")
    with pytest.raises(TypeError, match="input_selector"):
        TraceCall(input_selector="bad")  # type: ignore[arg-type]


def test_tool_run_aggregates_for_traced_tool_calls() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)

    @traced(
        name="orders.lookup",
        kind="tool",
        input_selector=lambda text: {"text": text},
        output_selector=lambda value: {"order_id": value},
        metadata={"source": "orders"},
    )
    def lookup(text: str) -> str:
        return "ORD-1"

    @traced(name="orders.fail", kind="tool")
    def failing() -> None:
        raise RuntimeError("lookup failed")

    with collect_tool_runs() as log:
        assert current_tool_runs() == []
        with tracer.trace("turn"):
            assert lookup("ORD-1") == "ORD-1"
            with pytest.raises(RuntimeError, match="lookup failed"):
                failing()
        runs = current_tool_runs()
        assert len(runs) == 2
        assert len(log) == 2
        assert list(log) == runs

    assert runs[0].name == runs[0].tool == "orders.lookup"
    assert runs[0].ok is True
    assert runs[0].status == "success"
    assert runs[0].input == {"text": "ORD-1"}
    assert runs[0].output == {"order_id": "ORD-1"}
    assert runs[0].duration_ms >= 0
    assert runs[0].trace_id
    assert runs[0].span_id
    assert runs[0].step is None
    assert runs[0].metadata["source"] == "orders"
    run_dict = runs[0].to_dict()
    assert run_dict["tool"] == "orders.lookup"
    assert run_dict["ok"] is True
    assert run_dict["output"] == {"order_id": "ORD-1"}

    assert runs[1].name == "orders.fail"
    assert runs[1].ok is False
    assert runs[1].status == "error"
    assert runs[1].error and "RuntimeError: lookup failed" in runs[1].error
    assert current_tool_runs() == []
    store.close()
