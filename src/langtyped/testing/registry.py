"""``@scenario`` registration and collection for scenario CLIs/tests."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

ScenarioFunc = Callable[[], "Awaitable[None] | None"]


@dataclass(frozen=True)
class ScenarioCase:
    name: str
    func: ScenarioFunc


_REGISTRY: list[ScenarioCase] = []


def scenario(name: str | None = None) -> Callable[[ScenarioFunc], ScenarioFunc]:
    """Register a zero-arg scenario function by name."""

    def decorator(func: ScenarioFunc) -> ScenarioFunc:
        _REGISTRY.append(ScenarioCase(name=name or func.__name__, func=func))
        return func

    return decorator


def collect(modules: list[str]) -> list[ScenarioCase]:
    """Import/reimport modules and return their registered ``@scenario`` cases."""
    _REGISTRY.clear()
    for module_name in modules:
        try:
            _reimport(module_name)
        except ModuleNotFoundError as exc:
            raise SystemExit(f"could not import {module_name!r}: {exc}") from exc
    return list(_REGISTRY)


def _reimport(module_name: str) -> None:
    if module_name not in sys.modules:
        importlib.import_module(module_name)
        return
    prefix = f"{module_name}."
    tree = [
        name for name in sys.modules if name == module_name or name.startswith(prefix)
    ]
    for name in sorted(tree, key=lambda item: item.count("."), reverse=True):
        module = sys.modules.get(name)
        if module is not None:
            importlib.reload(module)


__all__ = ["ScenarioCase", "collect", "scenario"]
