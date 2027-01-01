"""Shared template loading and sub-path base rendering for web routers."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

TEMPLATE_DIR = Path(__file__).parent / "templates"


def mount_base(request: Any, marker: str) -> str:
    """Path prefix before the route marker, including ASGI ``root_path``."""
    root_path = str(request.scope.get("root_path", "") or "")
    path = str(request.url.path)
    index = path.rfind(marker)
    prefix = path[:index] if index > 0 else ""
    return (root_path + prefix).rstrip("/")


def render_template(
    template: str,
    styles: str,
    base: str,
    *,
    show_contracts: bool = True,
    extra: Mapping[str, str] | None = None,
) -> str:
    text = template
    if not show_contracts:
        start_marker = "<!-- CONTRACTS_NAV_START -->"
        end_marker = "<!-- CONTRACTS_NAV_END -->"
        start = text.find(start_marker)
        end = text.find(end_marker)
        if start != -1 and end != -1 and end > start:
            text = text[:start] + text[end + len(end_marker) :]
    safe_base = html.escape(base, quote=True)
    js_base = json.dumps(base).replace("</", "<\\/")
    text = (
        text.replace("__STYLES__", styles)
        .replace("__BASE_JSON__", js_base)
        .replace("__BASE__", safe_base)
    )
    for key, value in (extra or {}).items():
        text = text.replace(f"__{key}__", value)
    return text


def load_template(name: str) -> str:
    return (TEMPLATE_DIR / name).read_text(encoding="utf-8")


def load_styles() -> str:
    return (TEMPLATE_DIR / "traces.css").read_text(encoding="utf-8")


__all__ = [
    "TEMPLATE_DIR",
    "load_styles",
    "load_template",
    "mount_base",
    "render_template",
]
