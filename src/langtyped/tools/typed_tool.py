"""Typed LangChain tool decorator with DI, metadata and record/replay helpers."""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    Literal,
    cast,
    get_type_hints,
    overload,
)
from uuid import UUID

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, create_model

from ..annotations import Depends, Inject, ResourceKey
from ..errors import MissingResourceError
from ..graph.compiler import _capture_localns
from ..graph.signature import parse_annotation
from ..injection import (
    ResourceRegistry,
    current_resource_registry,
    resolve_dependency_async,
    resolve_dependency_sync,
    resolve_resource,
    resolve_resource_async,
)
from ..replay.tools import RecordingTool, ReplayTool
from ..state.channels import is_typeddict_type

ToolFunction = Callable[..., Any]
_UNSET = object()
_SCALAR_TYPES = {
    str,
    int,
    float,
    complex,
    bool,
    bytes,
    bytearray,
    dict,
    list,
    tuple,
    set,
    frozenset,
    object,
    type(None),
    Any,
    date,
    datetime,
    time,
    timedelta,
    Path,
    Decimal,
    UUID,
}


class TypedTool(StructuredTool):
    """LangChain-compatible ``StructuredTool`` produced by :func:`typed_tool`.

    Behaves like a normal LangChain tool (usable directly with
    ``create_agent``, ``ToolNode``, callbacks and tracing) and additionally
    exposes langtyped record/replay wrappers and metadata attributes used by
    ``ToolCatalog``/``ToolLoopMiddleware``.
    """

    def recording(self, path: str | Path) -> RecordingTool:
        """Return a recording wrapper for this tool call."""
        return RecordingTool(self, path)

    def replaying(self, path: str | Path) -> ReplayTool:
        """Return a replay wrapper for this tool call."""
        return ReplayTool(self, path)

    def _meta(self) -> Mapping[str, Any]:
        return self.metadata or {}

    @property
    def title(self) -> str:
        return str(self._meta().get("title") or self.name)

    @property
    def group(self) -> str:
        return str(self._meta().get("group") or "")

    @property
    def keywords(self) -> tuple[str, ...]:
        raw = self._meta().get("keywords") or ()
        if isinstance(raw, str):
            return (raw,)
        try:
            return tuple(str(item) for item in raw)
        except TypeError:
            return ()

    @property
    def when_to_use(self) -> str:
        return str(self._meta().get("when_to_use") or "")

    @property
    def mutating(self) -> bool:
        return bool(self._meta().get("mutating", False))

    @property
    def requires_approval(self) -> bool:
        return bool(self._meta().get("requires_approval", False))

    @property
    def schema_version(self) -> str:
        return str(self._meta().get("schema_version") or "1")

    @property
    def max_observation_chars(self) -> int | None:
        value = self._meta().get("max_observation_chars")
        return int(value) if value is not None else None

    @property
    def keep_recent_observations(self) -> int | None:
        value = self._meta().get("keep_recent_observations")
        return int(value) if value is not None else None


@dataclasses.dataclass(frozen=True)
class _ToolParam:
    name: str
    kind: Literal["visible", "injected"]
    annotation: Any
    default: Any = _UNSET
    resource_key: Any = None
    provider: Callable[..., Any] | None = None
    provider_scope: Literal["run", "call"] = "run"
    optional: bool = False


def _normalize_registry(
    resources: ResourceRegistry | Mapping[Any, Any] | None,
) -> ResourceRegistry | None:
    if resources is None:
        return None
    if isinstance(resources, ResourceRegistry):
        return resources
    if isinstance(resources, Mapping):
        registry = ResourceRegistry()
        for key, value in resources.items():
            registry.register(key, value)
        return registry
    raise TypeError("resources must be a ResourceRegistry, mapping or None")


def _is_injectable_plain_class(
    base: Any,
    *,
    registry: ResourceRegistry | None,
    inject_plain_classes: bool,
) -> bool:
    if not isinstance(base, type) or base in _SCALAR_TYPES:
        return False
    if is_typeddict_type(base):
        return False
    try:
        if issubclass(base, (BaseModel, Enum)):
            return False
    except TypeError:
        return False
    if dataclasses.is_dataclass(base):
        return False
    if registry is not None and registry.has(base):
        return True
    return inject_plain_classes


def _analyze_tool_params(
    func: ToolFunction,
    *,
    tool_name: str,
    registry: ResourceRegistry | None,
    inject_plain_classes: bool,
) -> list[_ToolParam]:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"typed_tool {tool_name!r}: cannot inspect signature: {exc}"
        ) from exc
    try:
        hints = get_type_hints(
            func,
            localns=_capture_localns(func),
            include_extras=True,
        )
    except Exception:  # noqa: BLE001 - fall back to raw annotations
        hints = dict(getattr(func, "__annotations__", {}) or {})
    params: list[_ToolParam] = []
    for pname, parameter in signature.parameters.items():
        annotation = hints.get(pname, parameter.annotation)
        if annotation is inspect.Parameter.empty:
            annotation = Any
        base, metadata, optional = parse_annotation(annotation)
        depends_marker = next(
            (item for item in metadata if isinstance(item, Depends)), None
        )
        key_marker = next(
            (item for item in metadata if isinstance(item, ResourceKey)), None
        )
        explicit_inject = depends_marker is not None or any(
            isinstance(item, Inject) for item in metadata
        )
        if explicit_inject or key_marker is not None:
            key = key_marker if key_marker is not None else base
            params.append(
                _ToolParam(
                    name=pname,
                    kind="injected",
                    annotation=annotation,
                    default=(
                        parameter.default
                        if parameter.default is not inspect.Parameter.empty
                        else _UNSET
                    ),
                    resource_key=key,
                    provider=(
                        depends_marker.provider if depends_marker is not None else None
                    ),
                    provider_scope=(
                        depends_marker.scope if depends_marker is not None else "run"
                    ),
                    optional=optional,
                )
            )
            continue
        if _is_injectable_plain_class(
            base, registry=registry, inject_plain_classes=inject_plain_classes
        ):
            params.append(
                _ToolParam(
                    name=pname,
                    kind="injected",
                    annotation=annotation,
                    default=(
                        parameter.default
                        if parameter.default is not inspect.Parameter.empty
                        else _UNSET
                    ),
                    resource_key=base,
                    optional=optional,
                )
            )
            continue
        params.append(
            _ToolParam(
                name=pname,
                kind="visible",
                annotation=annotation,
                default=(
                    parameter.default
                    if parameter.default is not inspect.Parameter.empty
                    else _UNSET
                ),
                optional=optional,
            )
        )
    return params


def _build_visible_schema(
    tool_name: str, visible: Sequence[_ToolParam]
) -> type[BaseModel]:
    fields: dict[str, Any] = {}
    for param in visible:
        if param.default is _UNSET:
            fields[param.name] = (param.annotation, ...)
        else:
            fields[param.name] = (param.annotation, param.default)
    return create_model(
        f"{tool_name}Args",
        **fields,
    )


def _resolve_injected_sync(
    param: _ToolParam,
    *,
    registry: ResourceRegistry,
    tool_name: str,
    cleanups: list[Callable[[], Any]],
) -> Any:
    if param.provider is not None:
        return resolve_dependency_sync(
            param.provider,
            registry=registry,
            scope=param.provider_scope,
            resource_key=param.resource_key,
            cleanups=cleanups,
            node=tool_name,
            parameter=param.name,
        )
    try:
        return resolve_resource(
            param.resource_key,
            registry,
            node=tool_name,
            parameter=param.name,
            optional=param.optional,
        )
    except MissingResourceError:
        if param.default is not _UNSET:
            return param.default
        raise


async def _resolve_injected_async(
    param: _ToolParam,
    *,
    registry: ResourceRegistry,
    tool_name: str,
    cleanups: list[Callable[[], Any]],
) -> Any:
    if param.provider is not None:
        return await resolve_dependency_async(
            param.provider,
            registry=registry,
            scope=param.provider_scope,
            resource_key=param.resource_key,
            cleanups=cleanups,
            node=tool_name,
            parameter=param.name,
        )
    try:
        return await resolve_resource_async(
            param.resource_key,
            registry,
            node=tool_name,
            parameter=param.name,
            optional=param.optional,
        )
    except MissingResourceError:
        if param.default is not _UNSET:
            return param.default
        raise


def _run_sync_cleanups(cleanups: Sequence[Callable[[], Any]]) -> None:
    for cleanup in reversed(cleanups):
        result = cleanup()
        if inspect.isawaitable(result):
            close = getattr(result, "close", None)
            if callable(close):
                close()
            raise RuntimeError("async tool dependency cleanup requires an async tool")


async def _run_async_cleanups(cleanups: Sequence[Callable[[], Any]]) -> None:
    for cleanup in reversed(cleanups):
        result = cleanup()
        if inspect.isawaitable(result):
            await result


def _wrap_with_di(
    func: ToolFunction,
    *,
    tool_name: str,
    params: Sequence[_ToolParam],
    registry: ResourceRegistry | None,
) -> tuple[Callable[..., Any], type[BaseModel]]:
    visible = [param for param in params if param.kind == "visible"]
    injected = [param for param in params if param.kind == "injected"]
    args_model = _build_visible_schema(tool_name, visible)
    call_signature = inspect.signature(func)
    for parameter in call_signature.parameters.values():
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(
                f"typed_tool {tool_name!r}: injected tool parameters require "
                "positional-or-keyword or keyword-only parameters"
            )

    def prepare_call_kwargs(provided: Mapping[str, Any]) -> dict[str, Any]:
        call_kwargs: dict[str, Any] = {}
        for param in visible:
            if param.name in provided:
                call_kwargs[param.name] = provided[param.name]
            elif param.default is not _UNSET:
                call_kwargs[param.name] = param.default
        return call_kwargs

    def active_registry() -> ResourceRegistry:
        return registry or current_resource_registry() or ResourceRegistry()

    if inspect.iscoroutinefunction(func):

        async def async_wrapper(**kwargs: Any) -> Any:
            call_kwargs = prepare_call_kwargs(kwargs)
            cleanups: list[Callable[[], Any]] = []
            reg = active_registry()
            try:
                for param in injected:
                    call_kwargs[param.name] = await _resolve_injected_async(
                        param,
                        registry=reg,
                        tool_name=tool_name,
                        cleanups=cleanups,
                    )
                return await func(**call_kwargs)
            finally:
                await _run_async_cleanups(cleanups)

        async_wrapper.__name__ = getattr(func, "__name__", tool_name)
        async_wrapper.__doc__ = getattr(func, "__doc__", None)
        return async_wrapper, args_model

    def sync_wrapper(**kwargs: Any) -> Any:
        call_kwargs = prepare_call_kwargs(kwargs)
        cleanups: list[Callable[[], Any]] = []
        reg = active_registry()
        try:
            for param in injected:
                call_kwargs[param.name] = _resolve_injected_sync(
                    param,
                    registry=reg,
                    tool_name=tool_name,
                    cleanups=cleanups,
                )
            return func(**call_kwargs)
        finally:
            _run_sync_cleanups(cleanups)

    sync_wrapper.__name__ = getattr(func, "__name__", tool_name)
    sync_wrapper.__doc__ = getattr(func, "__doc__", None)
    return sync_wrapper, args_model


def _merge_metadata(
    metadata: dict[str, Any] | None,
    *,
    title: str,
    group: str,
    keywords: Sequence[str],
    when_to_use: str,
    mutating: bool,
    requires_approval: bool,
    schema_version: str,
    max_observation_chars: int | None,
    keep_recent_observations: int | None,
) -> dict[str, Any] | None:
    if metadata is None and not any(
        (
            title,
            group,
            keywords,
            when_to_use,
            mutating,
            requires_approval,
            schema_version,
            max_observation_chars is not None,
            keep_recent_observations is not None,
        )
    ):
        return None
    merged = dict(metadata or {})
    if title:
        merged["title"] = title
    if group:
        merged["group"] = group
    if keywords:
        merged["keywords"] = list(keywords)
    if when_to_use:
        merged["when_to_use"] = when_to_use
    if mutating:
        merged["mutating"] = True
    if requires_approval:
        merged["requires_approval"] = True
    if schema_version:
        merged["schema_version"] = schema_version
    if max_observation_chars is not None:
        merged["max_observation_chars"] = int(max_observation_chars)
    if keep_recent_observations is not None:
        merged["keep_recent_observations"] = int(keep_recent_observations)
    return merged


def _build_tool(
    func: ToolFunction,
    *,
    name: str | None,
    description: str | None,
    args_schema: Any,
    return_direct: bool,
    response_format: Literal["content", "content_and_artifact"],
    parse_docstring: bool,
    error_on_invalid_docstring: bool,
    tags: list[str] | None,
    metadata: dict[str, Any] | None,
    extras: dict[str, Any] | None,
    resources: ResourceRegistry | Mapping[Any, Any] | None,
    inject_plain_classes: bool,
    title: str,
    group: str,
    keywords: Sequence[str],
    when_to_use: str,
    mutating: bool,
    requires_approval: bool,
    schema_version: str,
    max_observation_chars: int | None,
    keep_recent_observations: int | None,
) -> TypedTool:
    tool_name = name or getattr(func, "__name__", None)
    if not tool_name or not isinstance(tool_name, str):
        raise ValueError("typed_tool requires a function with __name__ or name=...")
    registry = _normalize_registry(resources)
    params = _analyze_tool_params(
        func,
        tool_name=tool_name,
        registry=registry,
        inject_plain_classes=inject_plain_classes,
    )
    injected = [param for param in params if param.kind == "injected"]
    effective_metadata = _merge_metadata(
        metadata,
        title=title,
        group=group,
        keywords=keywords,
        when_to_use=when_to_use,
        mutating=mutating,
        requires_approval=requires_approval,
        schema_version=schema_version,
        max_observation_chars=max_observation_chars,
        keep_recent_observations=keep_recent_observations,
    )
    tool_func: ToolFunction | None
    coroutine: ToolFunction | None
    effective_schema = args_schema
    call_target: ToolFunction = func
    if injected:
        if inspect.iscoroutinefunction(func):
            wrapped, generated_schema = _wrap_with_di(
                func,
                tool_name=tool_name,
                params=params,
                registry=registry,
            )
            coroutine = wrapped
            tool_func = None
        else:
            wrapped, generated_schema = _wrap_with_di(
                func,
                tool_name=tool_name,
                params=params,
                registry=registry,
            )
            tool_func = wrapped
            coroutine = None
        call_target = wrapped
        if effective_schema is None:
            effective_schema = generated_schema
    elif inspect.iscoroutinefunction(func):
        tool_func = None
        coroutine = func
    else:
        tool_func = func
        coroutine = None
    _ = call_target
    kwargs: dict[str, Any] = {}
    if tags is not None:
        kwargs["tags"] = tags
    if effective_metadata is not None:
        kwargs["metadata"] = effective_metadata
    if extras is not None:
        kwargs["extras"] = extras
    return cast(
        TypedTool,
        TypedTool.from_function(
            tool_func,
            coroutine,
            name=tool_name,
            description=description,
            return_direct=return_direct,
            args_schema=effective_schema,
            response_format=response_format,
            parse_docstring=parse_docstring,
            error_on_invalid_docstring=error_on_invalid_docstring,
            **kwargs,
        ),
    )


@overload
def typed_tool(
    func: ToolFunction,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
    resources: ResourceRegistry | Mapping[Any, Any] | None = None,
    inject_plain_classes: bool = False,
    title: str = "",
    group: str = "",
    keywords: Sequence[str] = (),
    when_to_use: str = "",
    mutating: bool = False,
    requires_approval: bool = False,
    schema_version: str = "",
    max_observation_chars: int | None = None,
    keep_recent_observations: int | None = None,
) -> TypedTool: ...


@overload
def typed_tool(
    func: None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
    resources: ResourceRegistry | Mapping[Any, Any] | None = None,
    inject_plain_classes: bool = False,
    title: str = "",
    group: str = "",
    keywords: Sequence[str] = (),
    when_to_use: str = "",
    mutating: bool = False,
    requires_approval: bool = False,
    schema_version: str = "",
    max_observation_chars: int | None = None,
    keep_recent_observations: int | None = None,
) -> Callable[[ToolFunction], TypedTool]: ...


def typed_tool(
    func: ToolFunction | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
    resources: ResourceRegistry | Mapping[Any, Any] | None = None,
    inject_plain_classes: bool = False,
    title: str = "",
    group: str = "",
    keywords: Sequence[str] = (),
    when_to_use: str = "",
    mutating: bool = False,
    requires_approval: bool = False,
    schema_version: str = "",
    max_observation_chars: int | None = None,
    keep_recent_observations: int | None = None,
) -> TypedTool | Callable[[ToolFunction], TypedTool]:
    """Turn a typed function into a LangChain ``TypedTool``.

    Drop-in replacement for LangChain's ``@tool`` decorator in langtyped
    projects. Schema inference, docstring descriptions, sync/async functions,
    validation errors and callbacks behave like ``StructuredTool``; in
    addition the returned tool has ``.recording(path)`` and
    ``.replaying(path)`` helpers for langtyped record/replay.

    Inject collaborators with ``Annotated[T, Injected]`` / ``Depends(...)`` /
    ``ResourceKey`` or with ``inject_plain_classes=True`` for plain-class
    collaborator parameters. Injected parameters are hidden from the model
    schema and resolved from ``resources=`` or the active ``use_resources(...)``
    registry (plus ``resource_scope(overrides)``).
    """

    def decorate(target: ToolFunction) -> TypedTool:
        return _build_tool(
            target,
            name=name,
            description=description,
            args_schema=args_schema,
            return_direct=return_direct,
            response_format=response_format,
            parse_docstring=parse_docstring,
            error_on_invalid_docstring=error_on_invalid_docstring,
            tags=tags,
            metadata=metadata,
            extras=extras,
            resources=resources,
            inject_plain_classes=inject_plain_classes,
            title=title,
            group=group,
            keywords=keywords,
            when_to_use=when_to_use,
            mutating=mutating,
            requires_approval=requires_approval,
            schema_version=schema_version,
            max_observation_chars=max_observation_chars,
            keep_recent_observations=keep_recent_observations,
        )

    if func is not None:
        if not callable(func):
            raise TypeError("typed_tool expects a callable")
        return decorate(func)
    return decorate


@overload
def tool(
    func: ToolFunction,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
    resources: ResourceRegistry | Mapping[Any, Any] | None = None,
    inject_plain_classes: bool = False,
    title: str = "",
    group: str = "",
    keywords: Sequence[str] = (),
    when_to_use: str = "",
    mutating: bool = False,
    requires_approval: bool = False,
    schema_version: str = "",
    max_observation_chars: int | None = None,
    keep_recent_observations: int | None = None,
) -> TypedTool: ...


@overload
def tool(
    func: None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
    resources: ResourceRegistry | Mapping[Any, Any] | None = None,
    inject_plain_classes: bool = False,
    title: str = "",
    group: str = "",
    keywords: Sequence[str] = (),
    when_to_use: str = "",
    mutating: bool = False,
    requires_approval: bool = False,
    schema_version: str = "",
    max_observation_chars: int | None = None,
    keep_recent_observations: int | None = None,
) -> Callable[[ToolFunction], TypedTool]: ...


def tool(
    func: ToolFunction | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
    resources: ResourceRegistry | Mapping[Any, Any] | None = None,
    inject_plain_classes: bool = False,
    title: str = "",
    group: str = "",
    keywords: Sequence[str] = (),
    when_to_use: str = "",
    mutating: bool = False,
    requires_approval: bool = False,
    schema_version: str = "",
    max_observation_chars: int | None = None,
    keep_recent_observations: int | None = None,
) -> TypedTool | Callable[[ToolFunction], TypedTool]:
    """Friendly drop-in alias for :func:`typed_tool`."""

    def decorate(target: ToolFunction) -> TypedTool:
        return typed_tool(
            target,
            name=name,
            description=description,
            args_schema=args_schema,
            return_direct=return_direct,
            response_format=response_format,
            parse_docstring=parse_docstring,
            error_on_invalid_docstring=error_on_invalid_docstring,
            tags=tags,
            metadata=metadata,
            extras=extras,
            resources=resources,
            inject_plain_classes=inject_plain_classes,
            title=title,
            group=group,
            keywords=keywords,
            when_to_use=when_to_use,
            mutating=mutating,
            requires_approval=requires_approval,
            schema_version=schema_version,
            max_observation_chars=max_observation_chars,
            keep_recent_observations=keep_recent_observations,
        )

    if func is not None:
        if not callable(func):
            raise TypeError("tool expects a callable")
        return decorate(func)
    return decorate


__all__ = ["ToolFunction", "TypedTool", "tool", "typed_tool"]
