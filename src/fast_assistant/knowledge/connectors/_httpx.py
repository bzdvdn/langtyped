"""Lazy httpx access for optional HTTP-backed connectors."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from ..._extras import require_extra


def load_httpx(feature: str) -> Any:
    """Import httpx or raise an actionable ``knowledge`` extra error."""
    module: ModuleType = require_extra(feature, "httpx", "knowledge")
    return module


__all__ = ["load_httpx"]
