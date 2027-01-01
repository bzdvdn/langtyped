"""LangGraph graph proxy adding root traces and implicit per-run scopes."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..injection.scope import aresource_scope, current_scope, resource_scope
from .store import TraceStore

if TYPE_CHECKING:
    from .tracer import Tracer


@contextmanager
def _ensure_run_scope() -> Iterator[None]:
    """Open a per-run resource scope when the caller did not open one."""
    if current_scope() is not None:
        yield
    else:
        with resource_scope():
            yield


@asynccontextmanager
async def _ensure_run_scope_async() -> AsyncIterator[None]:
    """Async per-run scope so async dependency cleanup can be awaited."""
    if current_scope() is not None:
        yield
    else:
        async with aresource_scope():
            yield


def _config_ids(config: Any) -> tuple[str | None, str | None]:
    if not isinstance(config, Mapping):
        return None, None
    thread_id: str | None = None
    configurable = config.get("configurable")
    if isinstance(configurable, Mapping) and configurable.get("thread_id") is not None:
        thread_id = str(configurable["thread_id"])
    run_id = config.get("run_id")
    return thread_id, (str(run_id) if run_id is not None else None)


def _graph_name(graph: Any, default: str = "graph") -> str:
    name = getattr(graph, "name", None)
    if isinstance(name, str) and name:
        return name
    getter = getattr(graph, "get_name", None)
    if callable(getter):
        try:
            value = getter()
        except Exception:  # noqa: BLE001
            value = None
        if isinstance(value, str) and value:
            return value
    return default


class TracedGraph:
    """Thin proxy around any LangGraph graph adding root traces and spans.

    Delegates every other attribute to the wrapped graph, so it can be used
    with existing code that calls ``invoke/ainvoke/stream/astream`` or inspects
    the compiled graph. Typed nodes record their own spans when called inside.
    """

    def __init__(self, tracer: Tracer, graph: Any, *, name: str | None = None) -> None:
        self._tracer = tracer
        self._graph = graph
        self.name = name or _graph_name(graph)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._graph, item)

    def _trace_scope(self, action: str, input: Any, config: Any) -> Any:
        thread_id, run_id = _config_ids(config)
        return self._tracer.trace(
            f"{self.name}:{action}",
            input,
            thread_id=thread_id,
            run_id=run_id,
            metadata={"action": action, "graph": self.name},
        )

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        with _ensure_run_scope(), self._trace_scope("invoke", input, config) as active:
            result = self._graph.invoke(
                input, config=self._tracer.with_callbacks(config), **kwargs
            )
            active.set_output(result)
            if isinstance(result, Mapping) and "__interrupt__" in result:
                active.set_status("interrupted")
            return result

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        async with _ensure_run_scope_async():
            with self._trace_scope("ainvoke", input, config) as active:
                result = await self._graph.ainvoke(
                    input, config=self._tracer.with_callbacks(config), **kwargs
                )
                active.set_output(result)
                if isinstance(result, Mapping) and "__interrupt__" in result:
                    active.set_status("interrupted")
                return result

    def stream(self, input: Any, config: Any = None, **kwargs: Any) -> Iterator[Any]:
        with _ensure_run_scope(), self._trace_scope("stream", input, config) as active:
            count = 0
            last: Any = None
            graph_config = self._tracer.with_callbacks(config)
            for chunk in self._graph.stream(input, config=graph_config, **kwargs):
                count += 1
                last = chunk
                yield chunk
            active.set_output({"chunks": count, "last": last})

    async def astream(
        self, input: Any, config: Any = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        async with _ensure_run_scope_async():
            with self._trace_scope("astream", input, config) as active:
                count = 0
                last: Any = None
                graph_config = self._tracer.with_callbacks(config)
                async for chunk in self._graph.astream(
                    input, config=graph_config, **kwargs
                ):
                    count += 1
                    last = chunk
                    yield chunk
                active.set_output({"chunks": count, "last": last})


def trace_graph(
    graph: Any,
    tracer: Tracer | None = None,
    *,
    name: str | None = None,
    store: TraceStore | str | Path | None = None,
) -> TracedGraph:
    """Wrap a compiled LangGraph graph with local tracing in one call."""
    if tracer is None:
        from .tracer import Tracer

        tracer = Tracer(store if store is not None else "langtyped_traces.db")
    return tracer.wrap(graph, name=name)


__all__ = ["TracedGraph", "trace_graph"]
