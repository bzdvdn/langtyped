"""In-process test client for ``TypedGraph`` / compiled LangGraph graphs."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Iterator, Mapping
from pathlib import Path
from typing import Any, Self

from ..injection.scope import aresource_scope, resource_scope


class GraphTestClient:
    """FastAPI-style in-process client for one compiled graph/app.

    Compiles a :class:`~langtyped.graph.TypedGraph` with an ephemeral
    ``InMemorySaver`` by default, applies scenario/test dependency overrides
    through ``resource_scope`` and optionally records traces.
    """

    def __init__(
        self,
        graph: Any,
        *,
        overrides: Mapping[Any, Any] | None = None,
        checkpointer: Any | None = None,
        trace_store: Any | None = None,
        config: Mapping[str, Any] | None = None,
        compile_kwargs: Mapping[str, Any] | None = None,
        thread_id: str = "test-thread",
    ) -> None:
        self.typed_graph = (
            graph
            if callable(getattr(graph, "compile", None))
            and hasattr(graph, "state_schema")
            else None
        )
        self._owns_store = False
        self._trace_store: Any = None
        if self.typed_graph is not None:
            options = dict(compile_kwargs or {})
            if checkpointer is None and "checkpointer" not in options:
                from langgraph.checkpoint.memory import InMemorySaver

                checkpointer = InMemorySaver()
            if checkpointer is not None:
                options.setdefault("checkpointer", checkpointer)
            compiled = self.typed_graph.compile(**options)
        else:
            compiled = graph
        if trace_store is not None:
            from ..tracing import Tracer

            tracer = Tracer(trace_store)
            self._trace_store = tracer.store
            self._owns_store = isinstance(trace_store, (str, Path))
            compiled = tracer.wrap(compiled, name="test")
        self.graph = compiled
        self.overrides: dict[Any, Any] = dict(overrides or {})
        self._base_config: dict[str, Any] = dict(config or {})
        self.thread_id = thread_id
        self._has_checkpointer = getattr(self.graph, "checkpointer", None) is not None
        self._closed = False

    @property
    def trace_store(self) -> Any:
        return self._trace_store

    def _config_for(
        self,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        merged = dict(self._base_config)
        if config:
            for key, value in config.items():
                if key == "configurable" and isinstance(value, Mapping):
                    current = dict(merged.get("configurable") or {})
                    current.update(value)
                    merged["configurable"] = current
                else:
                    merged[key] = value
        if thread_id is not None or self._has_checkpointer:
            configurable = dict(merged.get("configurable") or {})
            if thread_id is not None:
                configurable["thread_id"] = thread_id
            else:
                configurable.setdefault("thread_id", self.thread_id)
            merged["configurable"] = configurable
        return merged

    def invoke(
        self,
        payload: Any,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        with resource_scope(self.overrides or None):
            return self.graph.invoke(
                payload,
                config=self._config_for(thread_id=thread_id, config=config),
                **kwargs,
            )

    def stream(
        self,
        payload: Any,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        def _iterator() -> Iterator[Any]:
            with resource_scope(self.overrides or None):
                iterator = self.graph.stream(
                    payload,
                    config=self._config_for(thread_id=thread_id, config=config),
                    **kwargs,
                )
                yield from iterator

        return _iterator()

    def resume(
        self,
        value: Any,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        from langgraph.types import Command

        return self.invoke(
            Command(resume=value), thread_id=thread_id, config=config, **kwargs
        )

    async def ainvoke(
        self,
        payload: Any,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        async with aresource_scope(self.overrides or None):
            result = self.graph.ainvoke(
                payload,
                config=self._config_for(thread_id=thread_id, config=config),
                **kwargs,
            )
            return await result if inspect.isawaitable(result) else result

    async def astream(
        self,
        payload: Any,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        async with aresource_scope(self.overrides or None):
            iterator = self.graph.astream(
                payload,
                config=self._config_for(thread_id=thread_id, config=config),
                **kwargs,
            )
            if hasattr(iterator, "__aiter__"):
                async for chunk in iterator:
                    yield chunk
            else:
                result = await iterator if inspect.isawaitable(iterator) else iterator
                for chunk in result:
                    yield chunk

    async def aresume(
        self,
        value: Any,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        from langgraph.types import Command

        return await self.ainvoke(
            Command(resume=value), thread_id=thread_id, config=config, **kwargs
        )

    def get_state(
        self,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> Any:
        return self.graph.get_state(
            self._config_for(thread_id=thread_id, config=config)
        )

    async def aget_state(
        self,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> Any:
        result = self.graph.aget_state(
            self._config_for(thread_id=thread_id, config=config)
        )
        return await result if inspect.isawaitable(result) else result

    def history(
        self,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
        state_schema: Any | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        from ..replay import checkpoint_history

        schema = state_schema or getattr(self.typed_graph, "state_schema", None)
        if schema is None:
            raise ValueError("history() requires state_schema= for raw graphs")
        return checkpoint_history(
            self.graph,
            self._config_for(thread_id=thread_id, config=config),
            state_schema=schema,
            limit=limit,
        )

    def assert_state(
        self,
        state: Any,
        expected: Mapping[str, Any] | None = None,
        **fields: Any,
    ) -> Any:
        checks = dict(expected or {})
        checks.update(fields)
        for key, value in checks.items():
            actual = (
                state[key] if isinstance(state, Mapping) else getattr(state, str(key))
            )
            if actual != value:
                raise AssertionError(
                    f"state field {key!r}: expected {value!r}, got {actual!r}"
                )
        return state

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_store and self._trace_store is not None:
            self._trace_store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


__all__ = ["GraphTestClient"]
