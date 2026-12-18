"""Optional dependency guards with actionable error messages."""

from __future__ import annotations

import importlib
from types import ModuleType


def require_extra(feature: str, module: str, extra: str = "web") -> ModuleType:
    """Import and return an optional module or explain which extra to install."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            f"{feature} requires optional dependency {module!r}; "
            f"install it with: pip install 'fast_assistant[{extra}]'"
        ) from exc


__all__ = ["require_extra"]
