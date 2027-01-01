"""Typed values flowing through the knowledge/RAG layer.

The pipeline is linear and explicit::

    Document -> Chunk -> vector -> Index/SearchHit

Helpers such as :meth:`Document.from_markdown` and
:func:`chunk_point_id` keep ingestion and retrieval deterministic.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ._util import canonical_json, sha256_text

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class Section(BaseModel):
    """Heading-anchored block of a document."""

    model_config = ConfigDict(frozen=True)

    heading: str = ""
    body: str = ""


class Document(BaseModel):
    """Canonical document ready for chunking."""

    model_config = ConfigDict(frozen=True)

    uri: str
    title: str = ""
    sections: tuple[Section, ...] = Field(default_factory=tuple)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_text(
        cls,
        *,
        uri: str,
        text: str,
        title: str = "",
        heading: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Document:
        """Build a single-section document from plain text."""
        return cls(
            uri=uri,
            title=title or heading or uri,
            sections=(Section(heading=heading, body=text.strip()),),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_markdown(
        cls,
        *,
        uri: str,
        text: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Document:
        """Parse ``#``/``##`` headings into sections."""
        parsed_title, sections = parse_markdown_sections(text)
        resolved_title = title or parsed_title or uri
        return cls(
            uri=uri,
            title=resolved_title,
            sections=sections,
            metadata=dict(metadata or {}),
        )

    @property
    def id(self) -> str:
        """Alias for ``uri`` used by document stores and archive adapters."""
        return self.uri

    @property
    def content(self) -> str:
        """Flat document text (alias for :meth:`to_text`)."""
        return self.to_text()

    def to_text(self) -> str:
        """Render all sections as markdown-like text."""
        blocks: list[str] = []
        for section in self.sections:
            if section.heading:
                blocks.append(f"# {section.heading}\n\n{section.body}".strip())
            elif section.body:
                blocks.append(section.body.strip())
        return "\n\n".join(blocks)

    def fingerprint(self) -> str:
        """Deterministic content fingerprint for incremental ingestion."""
        payload = {
            "title": self.title,
            "sections": [section.model_dump(mode="json") for section in self.sections],
            "metadata": self.metadata,
        }
        return sha256_text(canonical_json(payload))


class DocumentMeta(BaseModel):
    """Cheap listing metadata exposed by a connector before fetching bodies."""

    model_config = ConfigDict(frozen=True)

    uri: str
    step_id: str = ""
    fingerprint: str = ""
    content_type: str | None = None
    updated_at: datetime | None = None


class RawDocument(BaseModel):
    """Fetched bytes from a connector, before extraction into a Document."""

    model_config = ConfigDict(frozen=True)

    step_id: str = ""
    uri: str
    content_type: str = "text/markdown"
    data: bytes
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_text(
        cls,
        *,
        step_id: str = "",
        uri: str,
        text: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
        content_type: str = "text/markdown",
    ) -> RawDocument:
        values = dict(metadata or {})
        if title:
            values.setdefault("title", title)
        return cls(
            step_id=step_id or uri,
            uri=uri,
            content_type=content_type,
            data=text.encode("utf-8"),
            metadata=values,
        )

    def text(self, *, encoding: str = "utf-8") -> str:
        return self.data.decode(encoding, errors="replace")

    def fingerprint(self) -> str:
        digest = sha256_text(self.text() + "\n" + self.content_type)
        return sha256_text(digest + "\n" + canonical_json(self.metadata))


class Chunk(BaseModel):
    """Embeddable piece of a document."""

    model_config = ConfigDict(frozen=True)

    text: str
    source_uri: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchHit(BaseModel):
    """One ranked retrieval result."""

    model_config = ConfigDict(frozen=True)

    text: str
    source_uri: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float
    dense_rank: int | None = None
    keyword_rank: int | None = None
    rerank_rank: int | None = None
    score_kind: Literal["dense", "keyword", "rrf", "mmr", "rerank"] = "dense"

    @property
    def chunk_id(self) -> str:
        """Stable point id used by the index for this chunk."""
        index = self.metadata.get("chunk_index")
        return point_id(
            self.source_uri,
            self.text,
            chunk_index=index if isinstance(index, (int, str)) else None,
        )

    @property
    def title(self) -> str:
        return str(self.metadata.get("title") or self.source_uri)

    @property
    def heading(self) -> str:
        return str(self.metadata.get("heading") or "")


@dataclass(frozen=True)
class SyncJob:
    """Persistent record of one connector sync attempt."""

    job_id: str
    source_id: str
    connector: str
    status: str
    started_at: str
    finished_at: str
    duration_ms: float
    documents: int = 0
    chunks: int = 0
    changed: int = 0
    skipped: int = 0
    deleted: int = 0
    deleted_documents: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "source_id": self.source_id,
            "connector": self.connector,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "documents": self.documents,
            "chunks": self.chunks,
            "changed": self.changed,
            "skipped": self.skipped,
            "deleted": self.deleted,
            "deleted_documents": self.deleted_documents,
            "error": self.error,
        }


@dataclass(frozen=True)
class IngestReport:
    """Outcome of one knowledge ingestion call."""

    source_id: str
    documents: int
    chunks: int
    changed: int = 0
    skipped: int = 0
    deleted: int = 0
    deleted_documents: int = 0
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "documents": self.documents,
            "chunks": self.chunks,
            "changed": self.changed,
            "skipped": self.skipped,
            "deleted": self.deleted,
            "deleted_documents": self.deleted_documents,
            "duration_ms": self.duration_ms,
        }


def point_id(
    source_uri: str,
    chunk_text: str,
    *,
    chunk_index: int | str | None = None,
) -> str:
    """Deterministic point id so identical content replaces, not duplicates."""
    identity = source_uri if chunk_index is None else f"{source_uri}#{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{identity}\n{chunk_text}"))


def chunk_point_id(chunk: Chunk) -> str:
    """Deterministic point id for a chunk (uses ``metadata.chunk_index``)."""
    index = chunk.metadata.get("chunk_index")
    return point_id(
        chunk.source_uri,
        chunk.text,
        chunk_index=index if isinstance(index, (int, str)) else None,
    )


def parse_markdown_sections(text: str) -> tuple[str, tuple[Section, ...]]:
    """Split markdown by headings; returns ``(title, sections)``."""
    title = ""
    heading = ""
    body_lines: list[str] = []
    sections: list[Section] = []

    def flush() -> None:
        nonlocal body_lines
        body = "\n".join(body_lines).strip()
        if body or heading:
            sections.append(Section(heading=heading, body=body))
        body_lines = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match is not None:
            flush()
            level = len(match.group(1))
            heading_text = match.group(2).strip()
            if level == 1 and not title:
                title = heading_text
            heading = heading_text
        else:
            body_lines.append(line)
    flush()
    if not sections:
        sections = [Section(heading="", body=text.strip())]
    return title, tuple(sections)


__all__ = [
    "Chunk",
    "Document",
    "DocumentMeta",
    "IngestReport",
    "RawDocument",
    "SearchHit",
    "Section",
    "SyncJob",
    "chunk_point_id",
    "parse_markdown_sections",
    "point_id",
]
