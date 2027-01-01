"""Trace wrappers/decorators for embeddings, vector stores/indexes and custom calls."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Any, TypeVar, cast, overload

from .tracer import current_trace, span

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")
_log = logging.getLogger(__name__)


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
    a configured :class:`~langtyped.tracing.pricing.Pricing` attaches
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


@dataclass(frozen=True)
class TraceCall:
    """Per-method tracing policy for :class:`TracedProxy`."""

    name: str | None = None
    kind: str = "tool"
    input_selector: Callable[..., Any] | None = None
    output_selector: Callable[[Any], Any] | None = None
    metadata: Mapping[str, Any] | Callable[..., Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        _validate_trace_options(
            name=self.name,
            kind=self.kind,
            metadata=self.metadata,
            input_selector=self.input_selector,
            output_selector=self.output_selector,
        )


class TracedProxy:
    """Opt-in proxy that applies :func:`traced` to selected methods.

    The wrapped target stays a normal object; only methods named in ``calls``
    are instrumented. Unconfigured attributes are delegated unchanged. This is
    intended for explicit composition at a service boundary (or in a graph
    wiring module), never for automatic DI interception.
    """

    def __init__(
        self,
        target: Any,
        *,
        calls: Mapping[str, TraceCall | Mapping[str, Any]],
        label: str | None = None,
    ) -> None:
        if not isinstance(calls, Mapping) or not calls:
            raise ValueError("calls must be a non-empty mapping")
        normalized: dict[str, TraceCall] = {}
        for method_name, config in calls.items():
            if not isinstance(method_name, str) or not method_name:
                raise TypeError("TracedProxy method names must be non-empty strings")
            if isinstance(config, TraceCall):
                call_config = config
            elif isinstance(config, Mapping):
                try:
                    call_config = TraceCall(**dict(config))
                except TypeError as exc:
                    raise TypeError(
                        f"TracedProxy call config for {method_name!r} is invalid: {exc}"
                    ) from exc
            else:
                raise TypeError(
                    f"TracedProxy call config for {method_name!r} must be a "
                    "TraceCall or mapping"
                )
            try:
                method = getattr(target, method_name)
            except AttributeError as exc:
                raise AttributeError(
                    f"TracedProxy: {type(target).__name__} has no attribute "
                    f"{method_name!r}"
                ) from exc
            if not callable(method):
                raise TypeError(
                    f"TracedProxy: {type(target).__name__}.{method_name} is not "
                    "callable"
                )
            normalized[method_name] = call_config
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_label", label or type(target).__name__)
        object.__setattr__(self, "_calls", normalized)
        object.__setattr__(self, "_wrapped", {})

    def __getattr__(self, name: str) -> Any:
        calls: Mapping[str, TraceCall] = object.__getattribute__(self, "_calls")
        if name not in calls:
            target = object.__getattribute__(self, "_target")
            return getattr(target, name)
        cache: dict[str, Any] = object.__getattribute__(self, "_wrapped")
        if name not in cache:
            target = object.__getattribute__(self, "_target")
            config = calls[name]
            label = object.__getattribute__(self, "_label")
            method = getattr(target, name)
            cache[name] = traced(
                name=config.name or f"{label}.{name}",
                kind=config.kind,
                metadata=config.metadata,
                input_selector=config.input_selector,
                output_selector=config.output_selector,
            )(method)
        return cache[name]

    def __dir__(self) -> list[str]:
        target = object.__getattribute__(self, "_target")
        calls: Mapping[str, TraceCall] = object.__getattribute__(self, "_calls")
        return sorted(set(dir(target)) | set(calls))

    def __repr__(self) -> str:
        target = object.__getattribute__(self, "_target")
        calls: Mapping[str, TraceCall] = object.__getattribute__(self, "_calls")
        return f"TracedProxy({type(target).__name__}, calls={sorted(calls)!r})"


def traced_resource(
    target: T,
    *,
    calls: Mapping[str, TraceCall | Mapping[str, Any]],
    label: str | None = None,
) -> T:
    """Return a typed proxy that traces selected methods of ``target``.

    ``calls`` maps method names to :class:`TraceCall` (or equivalent mapping).
    Selectors receive only the call arguments because methods are bound.
    Unconfigured attributes and methods are delegated unchanged.
    """
    return cast(T, TracedProxy(target, calls=calls, label=label))


def _validate_trace_options(
    *,
    name: str | None = None,
    kind: str = "index",
    metadata: Mapping[str, Any] | Callable[..., Mapping[str, Any]] | None = None,
    input_selector: Callable[..., Any] | None = None,
    output_selector: Callable[[Any], Any] | None = None,
) -> None:
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("name must be a non-empty string or None")
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("kind must be a non-empty string")
    if (
        metadata is not None
        and not isinstance(metadata, Mapping)
        and not callable(metadata)
    ):
        raise TypeError("metadata must be a mapping or callable")
    if input_selector is not None and not callable(input_selector):
        raise TypeError("input_selector must be callable")
    if output_selector is not None and not callable(output_selector):
        raise TypeError("output_selector must be callable")


def _safe_input(
    selector: Callable[..., Any] | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    if selector is None:
        return _call_input(args, kwargs)
    try:
        return selector(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - tracing must not break the call
        _log.warning("traced input_selector failed; using defaults: %s", exc)
        return _call_input(args, kwargs)


def _safe_output(
    selector: Callable[[Any], Any] | None,
    result: Any,
) -> Any:
    if selector is None:
        return result
    try:
        return selector(result)
    except Exception as exc:  # noqa: BLE001 - tracing must not break the call
        _log.warning("traced output_selector failed; using raw result: %s", exc)
        return result


def _safe_metadata(
    static: Mapping[str, Any],
    selector: Callable[..., Mapping[str, Any]] | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    result = dict(static)
    if selector is None:
        return result
    try:
        extra = selector(*args, **kwargs)
        if extra is None:
            return result
        if not isinstance(extra, Mapping):
            raise TypeError("metadata selector must return a mapping or None")
        result.update(extra)
    except Exception as exc:  # noqa: BLE001 - tracing must not break the call
        _log.warning("traced metadata selector failed; using static metadata: %s", exc)
    return result


@overload
def traced(fn: F) -> F: ...


@overload
def traced(
    fn: None = None,
    *,
    name: str | None = None,
    kind: str = "index",
    metadata: Mapping[str, Any] | Callable[..., Mapping[str, Any]] | None = None,
    input_selector: Callable[..., Any] | None = None,
    output_selector: Callable[[Any], Any] | None = None,
) -> Callable[[F], F]: ...


def traced(
    fn: F | None = None,
    *,
    name: str | None = None,
    kind: str = "index",
    metadata: Mapping[str, Any] | Callable[..., Mapping[str, Any]] | None = None,
    input_selector: Callable[..., Any] | None = None,
    output_selector: Callable[[Any], Any] | None = None,
) -> Any:
    """Decorator recording a span around a sync or async function call.

    Usage::

        @traced(kind="tool", name="orders.lookup",
                input_selector=lambda text: {"text": text},
                output_selector=lambda order: order.model_dump(mode="json"),
                metadata={"provider": "order_book"})
        def lookup(text: str) -> Order: ...

    Defaults remain backwards compatible: span name from ``__qualname__``,
    ``kind="index"``, input ``{"args": ..., "kwargs": ...}`` (or ``None`` for no
    args) and raw result output. Selectors receive the original call's
    ``*args, **kwargs`` and are only invoked while a trace is active; outside a
    trace the decorated function runs directly. Selector errors never fail the
    business call — the tracer logs a warning and falls back to defaults.
    """
    _validate_trace_options(
        name=name,
        kind=kind,
        metadata=metadata,
        input_selector=input_selector,
        output_selector=output_selector,
    )
    if isinstance(metadata, Mapping):
        static_metadata = dict(metadata)
        metadata_selector = None
    elif callable(metadata):
        static_metadata = {}
        metadata_selector = metadata
    else:
        static_metadata = {}
        metadata_selector = None

    def decorate(func: F) -> F:
        span_name = name or getattr(
            func, "__qualname__", getattr(func, "__name__", "call")
        )
        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                if current_trace() is None:
                    return await func(*args, **kwargs)
                span_input = _safe_input(input_selector, args, kwargs)
                span_metadata = _safe_metadata(
                    static_metadata, metadata_selector, args, kwargs
                )
                with span(
                    span_name,
                    kind=kind,
                    input=span_input,
                    metadata=span_metadata,
                ) as item:
                    result = await func(*args, **kwargs)
                    item.set_output(_safe_output(output_selector, result))
                    return result

            return cast(F, async_wrapper)

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            if current_trace() is None:
                return func(*args, **kwargs)
            span_input = _safe_input(input_selector, args, kwargs)
            span_metadata = _safe_metadata(
                static_metadata, metadata_selector, args, kwargs
            )
            with span(
                span_name,
                kind=kind,
                input=span_input,
                metadata=span_metadata,
            ) as item:
                result = func(*args, **kwargs)
                item.set_output(_safe_output(output_selector, result))
                return result

        return cast(F, sync_wrapper)

    if fn is not None:
        return decorate(fn)
    return decorate


__all__ = [
    "TraceCall",
    "TracedEmbeddings",
    "TracedIndex",
    "TracedProxy",
    "TracedVectorStore",
    "traced",
    "traced_resource",
]
