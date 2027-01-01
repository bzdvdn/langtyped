"""Generic ScenarioLab over LangGraph graphs, TypedGraphs, assistants or callables.

Unlike a framework runtime, the lab owns only test-side concerns: deterministic
record/replay wrapping of chat-model resources, resource/tool fault injection,
isolated errors and tracing. A fresh resource scope/checkpoint state is used
per ``run()``; multi-turn sessions reuse one checkpointer/thread via
``lab.scenario()``.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel

from ..injection.registry import ResourceRegistry, current_resource_registry
from ..injection.scope import resource_scope
from ..replay.models import RecordingChatModel, ReplayChatModel
from ..testing.scenarios import ScenarioResult
from ..tracing.serialize import format_error, to_jsonable
from ..tracing.tool_runs import collect_tool_runs
from .faults import faulty_tool

Mode = Literal["live", "record", "replay"]
UNSET = object()


def mode_from_env(default: Mode = "live") -> Mode:
    import os

    value = (
        (os.getenv("LANGTYPED_SCENARIO_MODE") or os.getenv("SCENARIO_MODE") or default)
        .strip()
        .lower()
    )
    if value not in ("live", "record", "replay"):
        raise ValueError(f"scenario mode must be live/record/replay, got {value!r}")
    return value  # type: ignore[return-value]


@dataclass
class ToolFault:
    tool_name: str
    error: BaseException | Callable[[], BaseException] | None = None
    times: int | None = None
    when: Callable[[dict[str, Any]], bool] | None = None
    delay: float = 0.0
    stub_text: str | None = None
    stub_error: str | None = None


@dataclass
class ResourceFault:
    resource: Any
    error: BaseException | Callable[[], BaseException] | None = None
    method: str | None = None
    times: int | None = None
    when: Callable[[tuple[Any, ...], dict[str, Any]], bool] | None = None
    delay: float = 0.0
    returns: Any = UNSET
    side_effect: Any = None


class AssertionFailure(AssertionError):
    """Raised by scenario assertion helpers."""


class _FaultyResourceProxy:
    def __init__(self, target: Any, fault: ResourceFault) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_fault", fault)
        object.__setattr__(self, "_remaining", fault.times)
        object.__setattr__(self, "_side_index", 0)

    def _should_fault(
        self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> bool:
        fault: ResourceFault = object.__getattribute__(self, "_fault")
        if fault.method is not None and method != fault.method:
            return False
        if fault.when is not None:
            try:
                return bool(fault.when(args, kwargs))
            except Exception:  # noqa: BLE001
                return False
        return True

    def _consume(self) -> bool:
        remaining = object.__getattribute__(self, "_remaining")
        if remaining is None:
            return True
        if remaining <= 0:
            return False
        object.__setattr__(self, "_remaining", remaining - 1)
        return True

    def _result(self) -> Any:
        fault: ResourceFault = object.__getattribute__(self, "_fault")
        if fault.returns is not UNSET:
            return fault.returns
        if fault.side_effect is not None:
            effect = fault.side_effect
            if callable(effect):
                return effect()
            if isinstance(effect, Sequence) and not isinstance(effect, (str, bytes)):
                index = object.__getattribute__(self, "_side_index")
                item = effect[index] if index < len(effect) else effect[-1]
                object.__setattr__(self, "_side_index", index + 1)
                if isinstance(item, BaseException):
                    raise item
                return item
            if isinstance(effect, BaseException):
                raise effect
            return effect
        return fault.error

    def _wrap(self, name: str, attr: Any) -> Any:
        if not callable(attr):
            return attr
        proxy = self

        def sync_call(*args: Any, **kwargs: Any) -> Any:
            fault: ResourceFault = object.__getattribute__(proxy, "_fault")
            should = proxy._should_fault(name, args, kwargs) and proxy._consume()
            if fault.delay and should:
                time.sleep(fault.delay)
            if should:
                has_stub = fault.returns is not UNSET or fault.side_effect is not None
                if has_stub:
                    return proxy._result()
                error = fault.error() if callable(fault.error) else fault.error
                if isinstance(error, BaseException):
                    raise error
                if error is not None:
                    raise RuntimeError(str(error))
            return attr(*args, **kwargs)

        async def async_call(*args: Any, **kwargs: Any) -> Any:
            fault: ResourceFault = object.__getattribute__(proxy, "_fault")
            should = proxy._should_fault(name, args, kwargs) and proxy._consume()
            if fault.delay and should:
                await asyncio.sleep(fault.delay)
            if should:
                has_stub = fault.returns is not UNSET or fault.side_effect is not None
                if has_stub:
                    result = proxy._result()
                    if inspect.isawaitable(result):
                        return await result
                    return result
                error = fault.error() if callable(fault.error) else fault.error
                if isinstance(error, BaseException):
                    raise error
                if error is not None:
                    raise RuntimeError(str(error))
            result = attr(*args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return result

        # Chaining async methods from sync code isn't knowable up front; a
        # sync method wrapper handles normal sync calls and async method callers
        # are handled by _AsyncMethodProxy if needed. Most resources are sync.
        if inspect.iscoroutinefunction(attr):
            return async_call
        return sync_call

    def __getattr__(self, name: str) -> Any:
        target = object.__getattribute__(self, "_target")
        attr = getattr(target, name)
        return self._wrap(name, attr)

    def __repr__(self) -> str:
        target = object.__getattribute__(self, "_target")
        return f"FaultyProxy({target!r})"


def _key_matches(candidate: Any, key: Any) -> bool:
    if candidate is key:
        return True
    if candidate == key:
        return True
    name = getattr(key, "__name__", str(key))
    cname = getattr(candidate, "__name__", str(candidate))
    return cname == name or cname == str(key) or name == str(candidate)


def _wrap_tool_value(value: Any, fault: ToolFault) -> Any:
    if isinstance(value, list):
        changed = False
        items = []
        for item in value:
            wrapped = _wrap_tool_value(item, fault)
            changed = changed or wrapped is not item
            items.append(wrapped)
        return items if changed else value
    if isinstance(value, dict):
        changed = False
        items_dict: dict[Any, Any] = {}
        for key, item in value.items():
            wrapped = _wrap_tool_value(item, fault)
            changed = changed or wrapped is not item
            items_dict[key] = wrapped
        return items_dict if changed else value
    if str(getattr(value, "name", "")) != fault.tool_name:
        return value
    if fault.stub_text is not None or fault.stub_error is not None:
        if fault.stub_error:
            return faulty_tool(
                value,
                always_fail=True,
                error=fault.stub_error,
            )
        return value
    if fault.times == 0:
        return value
    error_value = fault.error() if callable(fault.error) else fault.error
    if not isinstance(error_value, BaseException):
        error_value = None
    return faulty_tool(
        value,
        fail_times=fault.times or 0,
        always_fail=fault.times is None,
        error=error_value,
    )


class ScenarioLab:
    """Run a graph/callable repeatedly with faults, overrides and record/replay.

    ``target`` may be a :class:`~langtyped.graph.TypedGraph`, compiled
    LangGraph graph/runnable, :class:`~langtyped.chat.ChatAssistant`, or a
    plain callable. ``mode="record"`` wraps chat-model resources in
    ``RecordingChatModel``; ``"replay"`` serves responses from the JSONL file
    and raises ``ReplayMiss`` on divergence.
    """

    def __init__(
        self,
        target: Any,
        *,
        mode: Mode = "live",
        recording_path: str | Path = "scenario_calls.jsonl",
        checkpointer: Any | None = None,
        trace_store: Any | None = None,
        overrides: Mapping[Any, Any] | None = None,
        resources: Mapping[Any, Any] | ResourceRegistry | None = None,
        isolate_errors: bool = True,
        config: Mapping[str, Any] | None = None,
        thread_id: str = "scenario",
        name: str | None = None,
    ) -> None:
        if mode not in ("live", "record", "replay"):
            raise ValueError("mode must be 'live', 'record' or 'replay'")
        self.target = target
        self.mode: Mode = mode
        self.recording_path = Path(recording_path)
        self.isolate_errors = bool(isolate_errors)
        self.name = name or getattr(target, "__name__", None) or type(target).__name__
        self._base_config = dict(config or {})
        self._base_overrides: dict[Any, Any] = dict(overrides or {})
        if resources is not None:
            if isinstance(resources, ResourceRegistry):
                for key in tuple(resources.keys()):
                    value = resources.get(key)
                    if value is not None:
                        self._base_overrides.setdefault(key, value)
            else:
                for key, value in resources.items():
                    self._base_overrides.setdefault(key, value)
        self._tool_faults: list[ToolFault] = []
        self._resource_faults: list[ResourceFault] = []
        self._owns_assistant = False
        self._owns_trace_store = False
        self._tracer: Any | None = None
        self._typed_graph = (
            target
            if hasattr(target, "state_schema") and hasattr(target, "compile")
            else None
        )
        self._checkpointer = checkpointer
        if self._typed_graph is not None and checkpointer is None:
            from langgraph.checkpoint.memory import InMemorySaver

            self._checkpointer = InMemorySaver()
        if trace_store is not None:
            from ..tracing import Tracer

            self._tracer = Tracer(trace_store)
            self._owns_trace_store = isinstance(trace_store, (str, Path))
        self.thread_id = thread_id
        self._graph_cache: dict[str, Any] = {}
        self._closed = False

    # ------------------------------------------------------------- fault API
    def fail(
        self,
        tool_name: str,
        error: BaseException | Callable[[], BaseException],
        *,
        times: int | None = None,
        when: Callable[[dict[str, Any]], bool] | None = None,
        delay: float = 0.0,
    ) -> None:
        self._tool_faults.append(
            ToolFault(
                tool_name=tool_name,
                error=error,
                times=times,
                when=when,
                delay=delay,
            )
        )

    fail_tool = fail

    def stub_tool(
        self,
        tool_name: str,
        *,
        text: str = "",
        error: str | None = None,
        times: int | None = None,
        when: Callable[[dict[str, Any]], bool] | None = None,
        delay: float = 0.0,
    ) -> None:
        self._tool_faults.append(
            ToolFault(
                tool_name=tool_name,
                times=times,
                when=when,
                delay=delay,
                stub_text=text,
                stub_error=error,
            )
        )

    def fail_resource(
        self,
        resource: Any,
        error: BaseException | Callable[[], BaseException],
        *,
        method: str | None = None,
        times: int | None = None,
        when: Callable[[tuple[Any, ...], dict[str, Any]], bool] | None = None,
        delay: float = 0.0,
    ) -> None:
        self._resource_faults.append(
            ResourceFault(
                resource=resource,
                error=error,
                method=method,
                times=times,
                when=when,
                delay=delay,
            )
        )

    def stub_resource(
        self,
        resource: Any,
        *,
        returns: Any = UNSET,
        side_effect: Any = None,
        method: str | None = None,
        times: int | None = None,
        when: Callable[[tuple[Any, ...], dict[str, Any]], bool] | None = None,
        delay: float = 0.0,
    ) -> None:
        self._resource_faults.append(
            ResourceFault(
                resource=resource,
                method=method,
                times=times,
                returns=returns,
                side_effect=side_effect,
                when=when,
                delay=delay,
            )
        )

    # ----------------------------------------------------------- build/run
    @property
    def registry(self) -> ResourceRegistry | None:
        if self._typed_graph is not None:
            return getattr(self._typed_graph, "registry", None)
        return None

    def _known_resources(self) -> dict[Any, Any]:
        values: dict[Any, Any] = {}
        registry = self.registry
        if registry is not None:
            for key in tuple(registry.keys()):
                value = registry.get(key)
                if value is not None:
                    values[key] = value
        active = current_resource_registry()
        if active is not None:
            for key in tuple(active.keys()):
                value = active.get(key)
                if value is not None:
                    values.setdefault(key, value)
        values.update(self._base_overrides)
        return values

    def _wrap_mode_model(self, value: Any) -> Any:
        if not isinstance(value, BaseChatModel) or self.mode == "live":
            return value
        if isinstance(value, (RecordingChatModel, ReplayChatModel)):
            return value
        if self.mode == "record":
            return RecordingChatModel(value, self.recording_path)
        return ReplayChatModel(self.recording_path)

    def _build_overrides(self) -> dict[Any, Any]:
        known = self._known_resources()
        overrides: dict[Any, Any] = dict(self._base_overrides)
        for key, value in known.items():
            if key not in overrides:
                overrides[key] = self._wrap_mode_model(value)
        for key in list(overrides):
            overrides[key] = self._wrap_mode_model(overrides[key])
        # Apply queued resource faults.
        queued = self._resource_faults
        self._resource_faults = []
        for resource_fault in queued:
            matched: list[Any] = [
                key for key in overrides if _key_matches(key, resource_fault.resource)
            ]
            if not matched:
                matched = [
                    key for key in known if _key_matches(key, resource_fault.resource)
                ]
            for key in matched:
                current = overrides.get(key, known.get(key))
                if current is not None:
                    overrides[key] = _FaultyResourceProxy(current, resource_fault)
        # Apply queued tool faults to tool-like resources.
        tool_queued = self._tool_faults
        self._tool_faults = []
        for tool_fault in tool_queued:
            for key, value in list(overrides.items()):
                overrides[key] = _wrap_tool_value(value, tool_fault)
        return overrides

    def _compiled(self) -> Any:
        key = "compiled"
        if key in self._graph_cache:
            return self._graph_cache[key]
        target = self.target
        if self._typed_graph is not None:
            options: dict[str, Any] = {}
            if self._checkpointer is not None:
                options["checkpointer"] = self._checkpointer
            target = self._typed_graph.compile(**options)
        if self._tracer is not None:
            target = self._tracer.wrap(target, name=self.name)
        self._graph_cache[key] = target
        return target

    def _config_for(
        self,
        *,
        thread_id: str | None,
        config: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        merged = {
            k: copy.deepcopy(v) if k == "configurable" else v
            for k, v in self._base_config.items()
        }
        if config:
            for key, value in config.items():
                if key == "configurable" and isinstance(value, Mapping):
                    current = dict(merged.get("configurable") or {})
                    current.update(value)
                    merged["configurable"] = current
                else:
                    merged[key] = value
        if thread_id is not None or self._checkpointer is not None:
            configurable = dict(merged.get("configurable") or {})
            configurable.setdefault("thread_id", thread_id or self.thread_id)
            merged["configurable"] = configurable
        return merged

    async def run(
        self,
        *seed: Any,
        input: Any = UNSET,
        config: Mapping[str, Any] | None = None,
        overrides: Mapping[Any, Any] | None = None,
        thread_id: str | None = None,
        request: Mapping[str, Any] | None = None,
    ) -> ScenarioResult:
        """Run one turn and return a :class:`ScenarioResult`."""
        started = time.perf_counter()
        payload = (
            input
            if input is not UNSET
            else (seed[0] if len(seed) == 1 else seed if seed else None)
        )
        turn_overrides = self._build_overrides()
        if overrides:
            turn_overrides.update(overrides)
        state: Any = None
        output: Any = None
        error_text: str | None = None
        trace_id: str | None = None
        tool_calls: tuple[dict[str, Any], ...] = ()
        events: tuple[dict[str, Any], ...] = ()
        target = self.target
        try:
            with resource_scope(turn_overrides or None):  # noqa: SIM117
                with collect_tool_runs() as run_log:
                    if (
                        hasattr(target, "invoke")
                        and callable(target.invoke)
                        and not (self._typed_graph is not None)
                        and not (
                            self._tracer is not None and hasattr(target, "get_graph")
                        )
                    ):
                        invoke = target.invoke
                        try:
                            sig = inspect.signature(invoke)
                            supports_request = "request" in sig.parameters
                        except (TypeError, ValueError):
                            supports_request = False
                        kwargs: dict[str, Any] = {}
                        if request is not None and supports_request:
                            kwargs["request"] = request
                        cfg = self._config_for(thread_id=thread_id, config=config)
                        try:
                            result = (
                                invoke(payload, config=cfg, **kwargs)
                                if cfg
                                else invoke(payload, **kwargs)
                            )
                        except TypeError:
                            result = (
                                invoke(payload, **kwargs) if kwargs else invoke(payload)
                            )
                        if inspect.isawaitable(result):
                            result = await result
                    elif self._typed_graph is not None or hasattr(target, "invoke"):
                        compiled = self._compiled()
                        cfg = self._config_for(thread_id=thread_id, config=config)
                        ainvoke = getattr(compiled, "ainvoke", None)
                        if callable(ainvoke):
                            result = await ainvoke(payload, config=cfg)
                        else:
                            result = compiled.invoke(payload, config=cfg)
                            if inspect.isawaitable(result):
                                result = await result
                    elif callable(target):
                        result = target(payload)
                        if inspect.isawaitable(result):
                            result = await result
                    else:
                        raise TypeError(
                            f"ScenarioLab target must be a graph/assistant/callable, got {type(target).__name__}"
                        )
                    if hasattr(result, "kind") and hasattr(result, "data"):
                        # ChatAssistant event
                        from ..chat.assistant import ChatEvent

                        if isinstance(result, ChatEvent):
                            events = (
                                {
                                    "kind": result.kind,
                                    "message": result.message,
                                    "data": to_jsonable(result.data),
                                },
                            )
                            output = result.data
                            state = result.data
                            trace_id = (
                                result.data.get("trace_id")
                                if isinstance(result.data, dict)
                                else None
                            )
                            raw_runs = (
                                result.data.get("tool_runs")
                                if isinstance(result.data, dict)
                                else None
                            )
                            if isinstance(raw_runs, list):
                                tool_calls = tuple(
                                    item for item in raw_runs if isinstance(item, dict)
                                )
                    else:
                        state = result
                        output = result
                    if not tool_calls:
                        tool_calls = tuple(run.to_dict() for run in run_log.snapshot())
                    if trace_id is None and self._tracer is not None:
                        traces = self._tracer.store.list_traces(limit=1)
                        if traces:
                            trace_id = traces[0]["id"]
            passed = error_text is None
        except Exception as exc:  # noqa: BLE001 - scenarios collect failures
            if not self.isolate_errors:
                raise
            error_text = format_error(exc)
            passed = False
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return ScenarioResult(
            name=self.name,
            passed=passed,
            state=state,
            error=error_text,
            duration_ms=duration_ms,
            metadata={"mode": self.mode, "thread_id": thread_id or self.thread_id},
            output=output,
            trace_id=trace_id,
            tool_calls=tool_calls,
            events=events,
        )

    def run_sync(
        self,
        *seed: Any,
        input: Any = UNSET,
        config: Mapping[str, Any] | None = None,
        overrides: Mapping[Any, Any] | None = None,
        thread_id: str | None = None,
        request: Mapping[str, Any] | None = None,
    ) -> ScenarioResult:
        return asyncio.run(
            self.run(
                *seed,
                input=input,
                config=config,
                overrides=overrides,
                thread_id=thread_id,
                request=request,
            )
        )

    def scenario(
        self,
        *,
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> LabScenario:
        return LabScenario(
            self,
            thread_id=thread_id or self.thread_id,
            config=dict(config or {}),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if (
            hasattr(self.target, "close")
            and getattr(self.target, "typed_graph", None) is not None
        ):
            with contextlib.suppress(Exception):
                self.target.close()
        if self._owns_trace_store and self._tracer is not None:
            self._tracer.close()

    def __enter__(self) -> ScenarioLab:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class LabScenario:
    """Multi-turn scenario sharing one lab, checkpointer and thread id."""

    def __init__(
        self,
        lab: ScenarioLab,
        *,
        thread_id: str,
        config: Mapping[str, Any],
    ) -> None:
        self.lab = lab
        self.thread_id = thread_id
        self._config = dict(config)
        self.turns: list[ScenarioResult] = []

    async def turn(
        self,
        payload: Any = None,
        *,
        input: Any = UNSET,
        request: Mapping[str, Any] | None = None,
    ) -> ScenarioResult:
        result = await self.lab.run(
            payload if input is UNSET else input,
            config=self._config,
            thread_id=self.thread_id,
            request=request,
        )
        self.turns.append(result)
        return result

    def turn_sync(
        self,
        payload: Any = None,
        *,
        input: Any = UNSET,
        request: Mapping[str, Any] | None = None,
    ) -> ScenarioResult:
        return asyncio.run(self.turn(payload, input=input, request=request))

    @property
    def state(self) -> Any:
        return self.turns[-1].state if self.turns else None

    @property
    def last(self) -> ScenarioResult | None:
        return self.turns[-1] if self.turns else None


__all__ = [
    "AssertionFailure",
    "LabScenario",
    "Mode",
    "ResourceFault",
    "ScenarioLab",
    "ToolFault",
    "UNSET",
    "mode_from_env",
]
