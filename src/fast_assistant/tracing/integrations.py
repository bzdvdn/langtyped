"""Trace wrappers/decorators for embeddings, vector stores/indexes and custom calls."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from typing import Any, TypeVar, cast, overload

from .tracer import span

F = TypeVar("F", bound=Callable[..., Any])


def _infer_model(embedder: Any) -> str | None:
    for attribute in ("model", "model_name", "model_id"):
        value = getattr(embedder, attribute, None)
        if isinstance(value, str) and value:
            return value
    return None


def _vectors_summary(vectors: Any) -> dict[str, Any]:
    items = list(vectors)
    dimensions: int | None = None
    if items:
        first = items[0]
        try:
            dimensions = len(first)
        except TypeError:
            dimensions = None
    return {"count": len(items), "dimensions": dimensions}


class TracedEmbeddings:
    """Wrap any embedder with ``embed_documents``/``embed_query`` in spans.

    Records only counts, dimensions and a bounded text preview (never raw
    vectors). Optional ``token_counter`` adds ``token_usage.prompt_tokens`` so
    a configured :class:`~fast_assistant.tracing.pricing.Pricing` attaches
    ``cost_usd`` to embedding spans. Unknown attributes are delegated.
    """

    def __init__(
        self,
        embedder: Any,
        *,
        name: str = "embeddings",
        model: str | None = None,
        token_counter: Callable[[Sequence[str]], int] | None = None,
        preview_chars: int = 200,
    ) -> None:
        self.embedder = embedder
        self.name = name
        self.model = model or _infer_model(embedder)
        self.token_counter = token_counter
        self.preview_chars = preview_chars

    def __getattr__(self, item: str) -> Any:
        return getattr(self.embedder, item)

    def _metadata(self, texts: Sequence[str]) -> dict[str, Any]:
        metadata: dict[str, Any] = {"embedder": type(self.embedder).__name__}
        if self.model:
            metadata["model"] = self.model
        if self.token_counter is not None:
            tokens = self.token_counter(texts)
            metadata["token_usage"] = {"prompt_tokens": int(tokens)}
        return metadata

    def _preview(self, texts: Sequence[str]) -> list[str]:
        return [str(text)[: self.preview_chars] for text in texts[:20]]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        text_list = list(texts)
        with span(
            f"{self.name}.embed_documents",
            kind="embedding",
            input={"count": len(text_list), "preview": self._preview(text_list)},
            metadata=self._metadata(text_list),
        ) as item:
            vectors = self.embedder.embed_documents(text_list)
            item.set_output(_vectors_summary(vectors))
            return cast(list[list[float]], vectors)

    def embed_query(self, text: str) -> list[float]:
        with span(
            f"{self.name}.embed_query",
            kind="embedding",
            input={"query": str(text)[: self.preview_chars]},
            metadata=self._metadata([text]),
        ) as item:
            vector = self.embedder.embed_query(text)
            item.set_output(_vectors_summary([vector]))
            return cast(list[float], vector)

    async def aembed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        text_list = list(texts)
        with span(
            f"{self.name}.embed_documents",
            kind="embedding",
            input={"count": len(text_list), "preview": self._preview(text_list)},
            metadata=self._metadata(text_list),
        ) as item:
            async_method = getattr(self.embedder, "aembed_documents", None)
            if callable(async_method):
                vectors = await async_method(text_list)
            else:
                vectors = await asyncio.to_thread(
                    self.embedder.embed_documents, text_list
                )
            item.set_output(_vectors_summary(vectors))
            return cast(list[list[float]], vectors)

    async def aembed_query(self, text: str) -> list[float]:
        with span(
            f"{self.name}.embed_query",
            kind="embedding",
            input={"query": str(text)[: self.preview_chars]},
            metadata=self._metadata([text]),
        ) as item:
            async_method = getattr(self.embedder, "aembed_query", None)
            if callable(async_method):
                vector = await async_method(text)
            else:
                vector = await asyncio.to_thread(self.embedder.embed_query, text)
            item.set_output(_vectors_summary([vector]))
            return cast(list[float], vector)


class TracedVectorStore:
    """Wrap a vector store/index with spans for add/delete/search operations.

    Any other attribute (including ``as_retriever``) is delegated to the
    wrapped store; LangChain retrievers reached that way are covered by the
    callback handler's ``retriever`` spans.
    """

    def __init__(
        self,
        store: Any,
        *,
        name: str = "index",
        kind: str = "index",
        collection: str | None = None,
        preview_chars: int = 200,
    ) -> None:
        self.store = store
        self.name = name
        self.kind = kind
        self.collection = collection
        self.preview_chars = preview_chars

    def __getattr__(self, item: str) -> Any:
        return getattr(self.store, item)

    def _metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {"store": type(self.store).__name__}
        if self.collection:
            metadata["collection"] = self.collection
        return metadata

    def _document_preview(self, doc: Any) -> dict[str, Any]:
        if isinstance(doc, Mapping):
            content = doc.get("page_content", doc.get("content", ""))
            metadata = doc.get("metadata")
        else:
            content = getattr(doc, "page_content", getattr(doc, "content", ""))
            metadata = getattr(doc, "metadata", None)
        meta = dict(metadata) if isinstance(metadata, Mapping) else {}
        source = (
            meta.get("source")
            or meta.get("file_path")
            or meta.get("title")
            or meta.get("url")
        )
        return {
            "source": source,
            "preview": str(content)[: self.preview_chars],
            "metadata": meta,
        }

    def add_documents(self, documents: Sequence[Any], **kwargs: Any) -> Any:
        docs = list(documents)
        with span(
            f"{self.name}.add_documents",
            kind=self.kind,
            input={
                "count": len(docs),
                "documents": [self._document_preview(doc) for doc in docs[:5]],
                "kwargs": kwargs,
            },
            metadata=self._metadata(),
        ) as item:
            result = self.store.add_documents(docs, **kwargs)
            if isinstance(result, list):
                output: dict[str, Any] = {
                    "count": len(result),
                    "ids": result[:50],
                }
            else:
                output = {"result": result}
            item.set_output(output)
            return result

    def delete(self, ids: Any = None, **kwargs: Any) -> Any:
        ids_preview: Any = ids
        if isinstance(ids, (list, tuple, set)):
            ids_list = list(ids)
            ids_preview = {
                "count": len(ids_list),
                "ids": ids_list[:50],
            }
        with span(
            f"{self.name}.delete",
            kind=self.kind,
            input={"ids": ids_preview, "kwargs": kwargs},
            metadata=self._metadata(),
        ) as item:
            result = self.store.delete(ids=ids, **kwargs)
            item.set_output({"result": result})
            return result

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> Any:
        with span(
            f"{self.name}.similarity_search",
            kind=self.kind,
            input={
                "query": str(query)[: self.preview_chars],
                "k": k,
                "filter": kwargs.get("filter"),
            },
            metadata=self._metadata(),
        ) as item:
            documents = self.store.similarity_search(query, k=k, **kwargs)
            item.set_output(
                {
                    "count": len(documents),
                    "documents": [
                        self._document_preview(doc) for doc in documents[:10]
                    ],
                }
            )
            return documents

    def similarity_search_with_score(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> Any:
        with span(
            f"{self.name}.similarity_search_with_score",
            kind=self.kind,
            input={
                "query": str(query)[: self.preview_chars],
                "k": k,
                "filter": kwargs.get("filter"),
            },
            metadata=self._metadata(),
        ) as item:
            results = self.store.similarity_search_with_score(query, k=k, **kwargs)
            pairs = list(results)
            item.set_output(
                {
                    "count": len(pairs),
                    "documents": [
                        {
                            **self._document_preview(doc),
                            "score": float(score)
                            if isinstance(score, (int, float))
                            else score,
                        }
                        for doc, score in pairs[:10]
                    ],
                }
            )
            return results


TracedIndex = TracedVectorStore


def _call_input(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if not args and not kwargs:
        return None
    return {"args": list(args), "kwargs": kwargs}


@overload
def traced(fn: F) -> F: ...


@overload
def traced(
    fn: None = None,
    *,
    name: str | None = None,
    kind: str = "index",
    metadata: Mapping[str, Any] | None = None,
) -> Callable[[F], F]: ...


def traced(
    fn: F | None = None,
    *,
    name: str | None = None,
    kind: str = "index",
    metadata: Mapping[str, Any] | None = None,
) -> Any:
    """Decorator recording a span around a sync or async function call.

    Usage: ``@traced(kind="index", name="index.rebuild")`` or bare ``@traced``
    (defaults to ``kind="index"``). Arguments/result are stored as span
    input/output (redacted and size-bounded by the tracer).
    """

    def decorate(func: F) -> F:
        span_name = name or getattr(
            func, "__qualname__", getattr(func, "__name__", "call")
        )
        base_metadata = dict(metadata or {})
        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with span(
                    span_name,
                    kind=kind,
                    input=_call_input(args, kwargs),
                    metadata=base_metadata,
                ) as item:
                    result = await func(*args, **kwargs)
                    item.set_output(result)
                    return result

            return cast(F, async_wrapper)

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with span(
                span_name,
                kind=kind,
                input=_call_input(args, kwargs),
                metadata=base_metadata,
            ) as item:
                result = func(*args, **kwargs)
                item.set_output(result)
                return result

        return cast(F, sync_wrapper)

    if fn is not None:
        return decorate(fn)
    return decorate


__all__ = ["TracedEmbeddings", "TracedIndex", "TracedVectorStore", "traced"]
