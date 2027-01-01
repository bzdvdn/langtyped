"""Typed dependency registry and async/sync resolution."""

from __future__ import annotations

import contextvars
import inspect
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

from ..errors import MissingResourceError
from .context import _lookup_context
from .scope import _ACTIVE_SCOPE

_MISSING = object()


_ACTIVE_REGISTRY: contextvars.ContextVar[ResourceRegistry | None] = (
    contextvars.ContextVar("langtyped_active_registry", default=None)
)


@dataclass(frozen=True)
class ResourceFactory:
    fn: Callable[..., Any]
    scope: Literal["run", "call"] = "run"


class ResourceRegistry:
    """Registry of collaborators keyed by type, ``ResourceKey`` or name."""

    def __init__(self) -> None:
        self._values: dict[Any, Any] = {}
        self._factories: dict[Any, ResourceFactory] = {}

    def register(self, key: Any, value: Any) -> None:
        _validate_key(key)
        self._factories.pop(key, None)
        self._values[key] = value

    def override(self, key: Any, value: Any) -> None:
        """Replace or add a static registration (useful in tests)."""
        self.register(key, value)

    def factory(
        self,
        key: Any,
        fn: Callable[..., Any],
        *,
        scope: Literal["run", "call"] = "run",
    ) -> None:
        """Register a lazily built resource.

        ``scope="run"`` (default) caches the value for one run scope;
        ``scope="call"`` rebuilds per node invocation. A factory may take no
        arguments or keyword arguments named ``runtime``, ``context``, ``config``.
        """
        _validate_key(key)
        if not callable(fn):
            raise TypeError(f"Resource factory for {key!r} must be callable")
        if scope not in ("run", "call"):
            raise ValueError("factory scope must be 'run' or 'call'")
        self._values.pop(key, None)
        self._factories[key] = ResourceFactory(fn=fn, scope=scope)

    def has(self, key: Any) -> bool:
        return key in self._values or key in self._factories

    def factory_for(self, key: Any) -> ResourceFactory | None:
        return self._factories.get(key)

    def has_value(self, key: Any) -> bool:
        return key in self._values

    def get(self, key: Any, default: Any = _MISSING) -> Any:
        if key in self._values:
            return self._values[key]
        if default is _MISSING:
            return None
        return default

    def require(self, key: Any, *, node: str = "", parameter: str = "") -> Any:
        if key in self._values:
            return self._values[key]
        factory = self._factories.get(key)
        if factory is not None:
            return _invoke_factory(factory.fn, None, None)
        raise _missing_resource(key, node=node, parameter=parameter)

    def keys(self) -> tuple[Any, ...]:
        return tuple(self._values.keys()) + tuple(self._factories.keys())

    def __contains__(self, key: Any) -> bool:
        return self.has(key)

    def __len__(self) -> int:
        return len(self._values) + len(self._factories)

    def copy(self) -> ResourceRegistry:
        other = ResourceRegistry()
        other._values = dict(self._values)
        other._factories = dict(self._factories)
        return other


@contextmanager
def use_resources(registry: ResourceRegistry) -> Generator[ResourceRegistry]:
    """Bind a default ``ResourceRegistry`` for tools/helpers in this context.

    ``resource_scope(overrides)`` still wins for per-run values resolved through
    :func:`resolve_resource`; this only provides the base registry when a tool
    has no explicit ``resources=`` binding.
    """
    if not isinstance(registry, ResourceRegistry):
        raise TypeError("use_resources() requires a ResourceRegistry")
    token = _ACTIVE_REGISTRY.set(registry)
    try:
        yield registry
    finally:
        _ACTIVE_REGISTRY.reset(token)


def current_resource_registry() -> ResourceRegistry | None:
    """Return the registry bound with :func:`use_resources`, if any."""
    return _ACTIVE_REGISTRY.get()


def resolve_resource(
    key: Any,
    registry: ResourceRegistry,
    runtime: Any = None,
    config: Any = None,
    *,
    node: str = "",
    parameter: str = "",
    optional: bool = False,
) -> Any:
    """Resolve one injected value: overrides > static > factory > context."""
    scope = _ACTIVE_SCOPE.get()
    if scope is not None and key in scope.overrides:
        return scope.overrides[key]
    if registry.has_value(key):
        return registry.get(key)
    factory = registry.factory_for(key)
    if factory is not None:
        if factory.scope == "run" and scope is not None:
            if key in scope.cache:
                return scope.cache[key]
            value = _invoke_factory(factory.fn, runtime, config)
            scope.cache[key] = value
            return value
        return _invoke_factory(factory.fn, runtime, config)
    if runtime is not None:
        found, value = _lookup_context(getattr(runtime, "context", None), key)
        if found:
            return value
    if optional:
        return None
    raise _missing_resource(key, node=node, parameter=parameter)


async def resolve_resource_async(
    key: Any,
    registry: ResourceRegistry,
    runtime: Any = None,
    config: Any = None,
    *,
    node: str = "",
    parameter: str = "",
    optional: bool = False,
) -> Any:
    """Async form of :func:`resolve_resource` supporting async factories."""
    scope = _ACTIVE_SCOPE.get()
    if scope is not None and key in scope.overrides:
        return scope.overrides[key]
    if registry.has_value(key):
        return registry.get(key)
    factory = registry.factory_for(key)
    if factory is not None:
        if factory.scope == "run" and scope is not None:
            if key in scope.cache:
                return scope.cache[key]
            value = await _invoke_factory_async(factory.fn, runtime, config)
            scope.cache[key] = value
            return value
        return await _invoke_factory_async(factory.fn, runtime, config)
    if runtime is not None:
        found, value = _lookup_context(getattr(runtime, "context", None), key)
        if found:
            return value
    if optional:
        return None
    raise _missing_resource(key, node=node, parameter=parameter)


def _missing_resource(
    key: Any, *, node: str = "", parameter: str = ""
) -> MissingResourceError:
    where = ""
    if node:
        where = f" in node {node!r}"
        if parameter:
            where += f" parameter {parameter!r}"
    return MissingResourceError(
        f"Missing resource {key!r}{where}. Register it with "
        "registry.register(key, value) or registry.factory(key, fn), provide it "
        "via LangGraph context_schema, or annotate the parameter as optional "
        "(T | None) for an honest None fallback."
    )


def _factory_kwargs(
    fn: Callable[..., Any], runtime: Any, config: Any
) -> dict[str, Any]:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    kwargs: dict[str, Any] = {}
    for name, parameter in signature.parameters.items():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name == "runtime":
            kwargs[name] = runtime
        elif name == "context":
            kwargs[name] = (
                getattr(runtime, "context", None) if runtime is not None else None
            )
        elif name == "config":
            kwargs[name] = config
        elif parameter.default is inspect.Parameter.empty:
            raise TypeError(
                f"Unsupported resource factory parameter {name!r} for {fn!r}; "
                "factories may accept no arguments or keyword arguments named "
                "runtime, context, config"
            )
    return kwargs


def _invoke_factory(fn: Callable[..., Any], runtime: Any, config: Any) -> Any:
    result = fn(**_factory_kwargs(fn, runtime, config))
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()
        raise TypeError(
            f"Resource factory {fn!r} is async and can only be used by an async "
            "node (or async graph invocation)"
        )
    return result


async def _invoke_factory_async(
    fn: Callable[..., Any], runtime: Any, config: Any
) -> Any:
    result = fn(**_factory_kwargs(fn, runtime, config))
    if inspect.isawaitable(result):
        return await result
    return result


def _validate_key(key: Any) -> None:
    if key is None:
        raise TypeError("Resource key must not be None")
    try:
        hash(key)
    except TypeError as exc:
        raise TypeError(f"Resource key {key!r} must be hashable") from exc


__all__ = [
    "ResourceFactory",
    "ResourceRegistry",
    "resolve_resource",
    "resolve_resource_async",
]
