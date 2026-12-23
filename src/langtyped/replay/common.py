"""Shared JSONL storage and replay error types."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_RECORD_LOCK = threading.RLock()


class ReplayMiss(RuntimeError):
    """A replaying request does not match the recording."""


def _append_jsonl(path: Path, entry: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _RECORD_LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(entry, ensure_ascii=False, sort_keys=True, default=str) + "\n"
        )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entries.append(json.loads(line))
    return entries


__all__ = [
    "ReplayMiss",
    "_RECORD_LOCK",
    "_append_jsonl",
    "_load_jsonl",
]
