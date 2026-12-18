"""Dependency injection: annotations, scopes, factories and context resolution."""

from __future__ import annotations

from .context import context_supports_key
from .registry import (
    ResourceFactory,
    ResourceRegistry,
    resolve_resource,
    resolve_resource_async,
)
from .scope import RunScope, current_scope, resource_scope

__all__ = [
    "ResourceFactory",
    "ResourceRegistry",
    "RunScope",
    "context_supports_key",
    "current_scope",
    "resolve_resource",
    "resolve_resource_async",
    "resource_scope",
]
