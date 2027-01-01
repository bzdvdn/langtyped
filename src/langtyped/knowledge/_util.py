"""Small shared helpers for knowledge chunking, embeddings and BM25."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
from collections.abc import Mapping, Sequence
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


def acl_principals_from_metadata(metadata: Mapping[str, Any]) -> list[str]:
    raw = metadata.get("acl")
    if raw is None:
        raw = metadata.get("ACL")
    if raw is None or raw == "":
        return []
    if isinstance(raw, (str, bytes)):
        return [raw.decode() if isinstance(raw, bytes) else raw]
    if isinstance(raw, (list, tuple, set, frozenset)):
        return [str(item) for item in raw]
    return [str(raw)]


def acl_allows(
    metadata: Mapping[str, Any],
    principals: Sequence[str] | None,
    *,
    allow_public: bool = True,
) -> bool:
    """Whether chunk metadata is readable by ``principals``.

    ``principals=None`` disables filtering (backward-compatible default). A
    chunk without ``acl``/``ACL`` is public and allowed unless
    ``allow_public=False``.
    """
    if principals is None:
        return True
    acl = acl_principals_from_metadata(metadata)
    if not acl:
        return allow_public
    allowed = {str(item) for item in principals}
    return bool(allowed.intersection(acl))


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
