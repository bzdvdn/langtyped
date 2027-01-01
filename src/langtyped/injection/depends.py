"""FastAPI-style ``Depends(provider)`` resolution with nested deps and cleanup."""

from __future__ import annotations

import inspect
import types
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import (
    Annotated,
    Any,
    Literal,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

from ..annotations import Depends, ResourceKey
from ..errors import ContractError, MissingResourceError
from .registry import ResourceRegistry, resolve_resource, resolve_resource_async
from .scope import current_scope

_UNSET = object()


@dataclass(frozen=True)
class _DependencyParam:
    name: str
    kind: Literal["runtime", "config", "context", "provider", "resource"]
    key: Any = None
    provider: Callable[..., Any] | None = None
    scope: Literal["run", "call"] = "run"
    optional: bool = False
    default: Any = _UNSET


def _parse_annotation(annotation: Any) -> tuple[Any, list[Any], bool]:
    metadata: list[Any] = []
    while get_origin(annotation) is Annotated:
        args = get_args(annotation)
        metadata.extend(args[1:])
        annotation = args[0]
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = get_args(annotation)
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1 and len(non_none) < len(args):
            inner, inner_meta, _ = _parse_annotation(non_none[0])
            return inner, [*metadata, *inner_meta], True
    return annotation, metadata, False


def _first(metadata: list[Any], cls: type[Any]) -> Any | None:
    for item in metadata:
        if isinstance(item, cls):
            return item
    return None


def _provider_name(provider: Callable[..., Any]) -> str:
    return str(getattr(provider, "__name__", None) or repr(provider))


def _provider_params_uncached(
    provider: Callable[..., Any],
) -> tuple[_DependencyParam, ...]:
    try:
        signature = inspect.signature(provider)
    except (TypeError, ValueError) as exc:
        raise ContractError(
            f"Depends provider {_provider_name(provider)!r}: cannot inspect "
            f"signature: {exc}"
        ) from exc
    if not signature.parameters:
        return ()
    try:
        hints = get_type_hints(provider, include_extras=True)
    except Exception:  # noqa: BLE001 - fall back to raw annotations for simple providers
        hints = dict(getattr(provider, "__annotations__", {}) or {})
    params: list[_DependencyParam] = []
    for pname, parameter in signature.parameters.items():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.POSITIONAL_ONLY,
        ):
            raise ContractError(
                f"Depends provider {_provider_name(provider)!r}: parameter "
                f"{pname!r} must be positional-or-keyword or keyword-only"
            )
        has_default = parameter.default is not inspect.Parameter.empty
        default: Any = parameter.default if has_default else _UNSET
        annotation = hints.get(pname)
        if annotation is None:
            if pname in ("runtime", "config", "context"):
                kind: Literal["runtime", "config", "context"] = pname  # type: ignore[assignment]
                params.append(
                    _DependencyParam(pname, kind, optional=False, default=default)
                )
                continue
            raise ContractError(
                f"Depends provider {_provider_name(provider)!r}: parameter "
                f"{pname!r} is missing a type annotation"
            )
        base, metadata, optional = _parse_annotation(annotation)
        depends = _first(metadata, Depends)
        key_marker = _first(metadata, ResourceKey)
        if base is Runtime or get_origin(base) is Runtime:
            params.append(
                _DependencyParam(pname, "runtime", optional=optional, default=default)
            )
            continue
        if base is RunnableConfig:
            params.append(
                _DependencyParam(pname, "config", optional=optional, default=default)
            )
            continue
        if (base is Any or base is object) and pname in (
            "runtime",
            "config",
            "context",
        ):
            kind = pname  # type: ignore[assignment]
            params.append(
                _DependencyParam(pname, kind, optional=optional, default=default)
            )
            continue
        if depends is not None and depends.provider is not None:
            params.append(
                _DependencyParam(
                    pname,
                    "provider",
                    key=key_marker if key_marker is not None else base,
                    provider=depends.provider,
                    scope=depends.scope,
                    optional=optional,
                    default=default,
                )
            )
            continue
        key = key_marker if key_marker is not None else base
        if key is Any or key is object or isinstance(key, str):
            raise ContractError(
                f"Depends provider {_provider_name(provider)!r}: parameter "
                f"{pname!r} needs a concrete dependency type or Depends(provider)"
            )
        params.append(
            _DependencyParam(
                pname, "resource", key=key, optional=optional, default=default
            )
        )
    return tuple(params)


@lru_cache(maxsize=512)
def _cached_provider_params(
    provider: Callable[..., Any],
) -> tuple[_DependencyParam, ...]:
    return _provider_params_uncached(provider)


def _provider_params(
    provider: Callable[..., Any],
) -> tuple[_DependencyParam, ...]:
    try:
        return _cached_provider_params(provider)
    except TypeError:
        return _provider_params_uncached(provider)


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _registry_has(registry: ResourceRegistry, key: Any) -> bool:
    if not _hashable(key):
        return False
    try:
        return registry.has(key)
    except TypeError:
        return False


def _override_value(
    provider: Callable[..., Any],
    resource_key: Any,
    *,
    node: str,
    parameter: str,
) -> tuple[bool, Any]:
    scope = current_scope()
    if scope is None:
        return False, None
    for key in (provider, resource_key):
        if key is None or not _hashable(key):
            continue
        if key in scope.overrides:
            return True, scope.overrides[key]
    return False, None


def _resource_sync(
    param: _DependencyParam,
    *,
    registry: ResourceRegistry,
    runtime: Any,
    config: Any,
    node: str,
    parameter: str,
) -> Any:
    if param.optional:
        return resolve_resource(
            param.key,
            registry,
            runtime,
            config,
            node=node,
            parameter=parameter,
            optional=True,
        )
    try:
        return resolve_resource(
            param.key,
            registry,
            runtime,
            config,
            node=node,
            parameter=parameter,
        )
    except MissingResourceError:
        if param.default is not _UNSET:
            return param.default
        raise


async def _resource_async(
    param: _DependencyParam,
    *,
    registry: ResourceRegistry,
    runtime: Any,
    config: Any,
    node: str,
    parameter: str,
) -> Any:
    if param.optional:
        return await resolve_resource_async(
            param.key,
            registry,
            runtime,
            config,
            node=node,
            parameter=parameter,
            optional=True,
        )
    try:
        return await resolve_resource_async(
            param.key,
            registry,
            runtime,
            config,
            node=node,
            parameter=parameter,
        )
    except MissingResourceError:
        if param.default is not _UNSET:
            return param.default
        raise


def resolve_dependency_sync(
    provider: Callable[..., Any],
    *,
    registry: ResourceRegistry,
    runtime: Any = None,
    config: Any = None,
    scope: Literal["run", "call"] = "run",
    resource_key: Any = None,
    cleanups: list[Callable[[], Any]],
    node: str = "",
    parameter: str = "",
    stack: tuple[Any, ...] = (),
) -> Any:
    """Resolve one ``Depends(provider)`` synchronously (supports yield cleanup)."""
    if not callable(provider):
        raise TypeError("Depends provider must be callable")
    if any(item is provider for item in stack):
        name = _provider_name(provider)
        raise ContractError(f"circular dependency in Depends provider {name!r}")
    run_scope = current_scope()
    overridden, override = _override_value(
        provider, resource_key, node=node, parameter=parameter
    )
    if overridden:
        if callable(override) and override is not provider:
            return resolve_dependency_sync(
                override,
                registry=registry,
                runtime=runtime,
                config=config,
                scope=scope,
                resource_key=resource_key,
                cleanups=cleanups,
                node=node,
                parameter=parameter,
                stack=(*stack, provider),
            )
        if callable(override) and override is provider:
            pass
        else:
            return override
    if _registry_has(registry, provider):
        return resolve_resource(
            provider,
            registry,
            runtime,
            config,
            node=node,
            parameter=parameter,
        )
    cache_key: tuple[Any, ...] | None = (
        ("__depends__", provider) if scope == "run" and run_scope is not None else None
    )
    if (
        cache_key is not None
        and run_scope is not None
        and _hashable(provider)
        and cache_key in run_scope.cache
    ):
        return run_scope.cache[cache_key]

    kwargs: dict[str, Any] = {}
    for param in _provider_params(provider):
        if param.kind == "runtime":
            kwargs[param.name] = runtime
        elif param.kind == "config":
            kwargs[param.name] = config
        elif param.kind == "context":
            kwargs[param.name] = getattr(runtime, "context", None) if runtime else None
        elif param.kind == "provider":
            assert param.provider is not None
            kwargs[param.name] = resolve_dependency_sync(
                param.provider,
                registry=registry,
                runtime=runtime,
                config=config,
                scope=param.scope,
                resource_key=param.key,
                cleanups=cleanups,
                node=node,
                parameter=f"{parameter}.{param.name}" if parameter else param.name,
                stack=(*stack, provider),
            )
        else:
            kwargs[param.name] = _resource_sync(
                param,
                registry=registry,
                runtime=runtime,
                config=config,
                node=node,
                parameter=f"{parameter}.{param.name}" if parameter else param.name,
            )
    result = provider(**kwargs)
    if inspect.isasyncgen(result):
        raise TypeError(
            f"Depends provider {_provider_name(provider)!r} is an async generator; "
            "use an async node or graph"
        )
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()
        raise TypeError(
            f"Depends provider {_provider_name(provider)!r} is async; "
            "use an async node or graph"
        )
    cleanup: Callable[[], Any] | None = None
    if inspect.isgenerator(result):
        try:
            value = next(result)
        except StopIteration as exc:
            raise RuntimeError(
                f"Depends provider generator {_provider_name(provider)!r} "
                "did not yield a value"
            ) from exc

        def close_generator(gen: Any = result) -> None:
            gen.close()

        cleanup = close_generator
    else:
        value = result
    if cleanup is not None:
        if scope == "run" and run_scope is not None:
            run_scope.cleanups.append(cleanup)
        else:
            cleanups.append(cleanup)
    if cache_key is not None and run_scope is not None and _hashable(provider):
        run_scope.cache[cache_key] = value
    return value


async def resolve_dependency_async(
    provider: Callable[..., Any],
    *,
    registry: ResourceRegistry,
    runtime: Any = None,
    config: Any = None,
    scope: Literal["run", "call"] = "run",
    resource_key: Any = None,
    cleanups: list[Callable[[], Any]],
    node: str = "",
    parameter: str = "",
    stack: tuple[Any, ...] = (),
) -> Any:
    """Resolve one ``Depends(provider)`` asynchronously (sync/async yields)."""
    if not callable(provider):
        raise TypeError("Depends provider must be callable")
    if any(item is provider for item in stack):
        name = _provider_name(provider)
        raise ContractError(f"circular dependency in Depends provider {name!r}")
    run_scope = current_scope()
    overridden, override = _override_value(
        provider, resource_key, node=node, parameter=parameter
    )
    if overridden:
        if callable(override) and override is not provider:
            return await resolve_dependency_async(
                override,
                registry=registry,
                runtime=runtime,
                config=config,
                scope=scope,
                resource_key=resource_key,
                cleanups=cleanups,
                node=node,
                parameter=parameter,
                stack=(*stack, provider),
            )
        if callable(override) and override is provider:
            pass
        else:
            return override
    if _registry_has(registry, provider):
        return await resolve_resource_async(
            provider,
            registry,
            runtime,
            config,
            node=node,
            parameter=parameter,
        )
    cache_key: tuple[Any, ...] | None = (
        ("__depends__", provider) if scope == "run" and run_scope is not None else None
    )
    if (
        cache_key is not None
        and run_scope is not None
        and _hashable(provider)
        and cache_key in run_scope.cache
    ):
        return run_scope.cache[cache_key]

    kwargs: dict[str, Any] = {}
    for param in _provider_params(provider):
        if param.kind == "runtime":
            kwargs[param.name] = runtime
        elif param.kind == "config":
            kwargs[param.name] = config
        elif param.kind == "context":
            kwargs[param.name] = getattr(runtime, "context", None) if runtime else None
        elif param.kind == "provider":
            assert param.provider is not None
            kwargs[param.name] = await resolve_dependency_async(
                param.provider,
                registry=registry,
                runtime=runtime,
                config=config,
                scope=param.scope,
                resource_key=param.key,
                cleanups=cleanups,
                node=node,
                parameter=f"{parameter}.{param.name}" if parameter else param.name,
                stack=(*stack, provider),
            )
        else:
            kwargs[param.name] = await _resource_async(
                param,
                registry=registry,
                runtime=runtime,
                config=config,
                node=node,
                parameter=f"{parameter}.{param.name}" if parameter else param.name,
            )
    result = provider(**kwargs)
    if inspect.isawaitable(result):
        result = await result
    cleanup: Callable[[], Any] | None = None
    if inspect.isasyncgen(result):
        try:
            value = await result.__anext__()
        except StopAsyncIteration as exc:
            raise RuntimeError(
                f"Depends provider generator {_provider_name(provider)!r} "
                "did not yield a value"
            ) from exc

        async def aclose(gen: Any = result) -> None:
            await gen.aclose()

        cleanup = aclose
    elif inspect.isgenerator(result):
        try:
            value = next(result)
        except StopIteration as exc:
            raise RuntimeError(
                f"Depends provider generator {_provider_name(provider)!r} "
                "did not yield a value"
            ) from exc

        def close_sync(gen: Any = result) -> None:
            gen.close()

        cleanup = close_sync
    else:
        value = result
    if cleanup is not None:
        if scope == "run" and run_scope is not None:
            run_scope.cleanups.append(cleanup)
        else:
            cleanups.append(cleanup)
    if cache_key is not None and run_scope is not None and _hashable(provider):
        run_scope.cache[cache_key] = value
    return value


__all__ = ["resolve_dependency_async", "resolve_dependency_sync"]
