"""Dependency injection: annotations, scopes, factories and context resolution."""

from __future__ import annotations

from .context import context_supports_key
from .depends import resolve_dependency_async, resolve_dependency_sync
from .registry import (
    ResourceFactory,
    ResourceRegistry,
    current_resource_registry,
    resolve_resource,
    resolve_resource_async,
    use_resources,
)
from .scope import RunScope, aresource_scope, current_scope, resource_scope

__all__ = [
    "ResourceFactory",
    "ResourceRegistry",
    "RunScope",
    "aresource_scope",
    "context_supports_key",
    "current_resource_registry",
    "current_scope",
    "resolve_dependency_async",
    "resolve_dependency_sync",
    "resolve_resource",
    "resolve_resource_async",
    "resource_scope",
    "use_resources",
]
