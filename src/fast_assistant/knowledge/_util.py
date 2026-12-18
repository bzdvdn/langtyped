"""Small shared helpers for knowledge chunking, embeddings and BM25."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word/digit tokens (Latin + Cyrillic)."""
    return _TOKEN_RE.findall(text.lower())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def matches_filters(
    metadata: Mapping[str, Any], filters: Mapping[str, Any] | None
) -> bool:
    if not filters:
        return True
    return all(str(metadata.get(key)) == str(value) for key, value in filters.items())


_FORMAT_TYPES: dict[str, str] = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
    ".csv": "text/csv",
    ".json": "application/json",
    ".xml": "application/xml",
    ".pdf": "application/pdf",
    ".docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    ),
}


def content_type_for(key: str) -> str:
    """Best-effort content type from a suffix, then :mod:`mimetypes`."""
    suffix = Path(key).suffix.lower()
    if suffix in _FORMAT_TYPES:
        return _FORMAT_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(key)
    return guessed or "application/octet-stream"


def matches_extensions(key: str, extensions: tuple[str, ...] | None) -> bool:
    """Whether ``key`` ends with one of the allowed extensions."""
    if not extensions:
        return True
    return key.lower().endswith(extensions)
