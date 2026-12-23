"""Chunking: :class:`Document` -> list[:class:`Chunk`] with stable metadata."""

from __future__ import annotations

from typing import Protocol

from .errors import ConfigError
from .models import Chunk, Document, Section


class Chunker(Protocol):
    """Splits documents into embeddable chunks."""

    @property
    def signature(self) -> str: ...

    def chunk(self, document: Document) -> list[Chunk]:
        """Split one document into chunks in reading order."""
        ...


class AutoChunker:
    """Paragraph-aware token-budget chunking with overlap.

    Approximates tokens as ``len(text) // 4``; splits on paragraph boundaries
    and carries trailing overlap tokens between chunks.
    """

    def __init__(self, max_tokens: int = 500, overlap: int = 50) -> None:
        if max_tokens < 1:
            raise ConfigError("max_tokens must be >= 1")
        self.max_tokens = max_tokens
        self.overlap = max(0, min(overlap, max_tokens))

    @property
    def signature(self) -> str:
        return f"auto:{self.max_tokens}:{self.overlap}"

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section_index, section in enumerate(document.sections):
            text = section_text(document, section)
            for part in _split_text(text, self.max_tokens, self.overlap):
                if not part.strip():
                    continue
                chunks.append(
                    Chunk(
                        text=part,
                        source_uri=document.uri,
                        metadata=_chunk_metadata(
                            document, section_index, section.heading, len(chunks)
                        ),
                    )
                )
        return chunks


class SectionsChunker:
    """One chunk per section (heading-aligned), with overflow splitting."""

    def __init__(self, max_tokens: int = 500, overlap: int = 50) -> None:
        if max_tokens < 1:
            raise ConfigError("max_tokens must be >= 1")
        self.max_tokens = max_tokens
        self.overlap = max(0, min(overlap, max_tokens))

    @property
    def signature(self) -> str:
        return f"sections:{self.max_tokens}:{self.overlap}"

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section_index, section in enumerate(document.sections):
            text = section_text(document, section)
            for index, part in enumerate(
                _split_text(text, self.max_tokens, self.overlap)
            ):
                if not part.strip():
                    continue
                if (
                    index > 0
                    and section.heading
                    and not part.startswith(f"# {section.heading}")
                ):
                    part = f"# {section.heading}\n\n{part}"
                chunks.append(
                    Chunk(
                        text=part,
                        source_uri=document.uri,
                        metadata=_chunk_metadata(
                            document, section_index, section.heading, len(chunks)
                        ),
                    )
                )
        return chunks


class SizeChunker:
    """Character-budget chunker for unstructured sources."""

    def __init__(self, max_chars: int = 2000, overlap_chars: int = 200) -> None:
        if max_chars < 1:
            raise ConfigError("max_chars must be >= 1")
        if overlap_chars < 0:
            raise ConfigError("overlap_chars must be >= 0")
        self.max_chars = max_chars
        self.overlap_chars = min(overlap_chars, max_chars // 2)

    @property
    def signature(self) -> str:
        return f"size:{self.max_chars}:{self.overlap_chars}"

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section_index, section in enumerate(document.sections):
            text = section_text(document, section)
            for part in _split_by_chars(text, self.max_chars, self.overlap_chars):
                if not part.strip():
                    continue
                chunks.append(
                    Chunk(
                        text=part,
                        source_uri=document.uri,
                        metadata=_chunk_metadata(
                            document, section_index, section.heading, len(chunks)
                        ),
                    )
                )
        return chunks


def _chunk_metadata(
    document: Document, section_index: int, heading: str, chunk_index: int
) -> dict[str, object]:
    metadata: dict[str, object] = dict(document.metadata)
    metadata.update(
        {
            "title": document.title,
            "heading": heading,
            "section_index": section_index,
            "chunk_index": chunk_index,
        }
    )
    return metadata


def section_text(document: Document, section: Section) -> str:
    """Render one section as markdown-ish text."""
    if not section.body:
        return ""
    if not section.heading:
        return section.body
    return f"# {section.heading}\n\n{section.body}"


def document_text(document: Document) -> str:
    """Render all document sections joined into one text body."""
    return "\n\n".join(
        block
        for block in (section_text(document, section) for section in document.sections)
        if block
    )


def _split_text(text: str, max_tokens: int, overlap: int) -> list[str]:
    budget = max_tokens * 4
    overlap_chars = overlap * 4
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    if not paragraphs:
        return chunks
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > budget:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(paragraph, budget))
            continue
        if current and len(current) + 2 + len(paragraph) > budget:
            chunks.append(current)
            current = _tail(current, overlap_chars)
        current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return [chunk for chunk in chunks if chunk.strip()]


def _hard_split(text: str, budget: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > budget:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, chars: int) -> str:
    if len(text) <= chars:
        return ""
    window = text[-chars:].lstrip()
    boundary = window.find(" ")
    if boundary > 0:
        window = window[boundary:].lstrip()
    return window


def _split_by_chars(text: str, size: int, overlap_chars: int) -> list[str]:
    size = max(1, size)
    if len(text) <= size:
        return [text] if text.strip() else []
    parts: list[str] = []
    position = 0
    length = len(text)
    while position < length:
        end = min(position + size, length)
        if end < length:
            boundary = text.rfind(" ", position, end)
            if boundary > position:
                end = boundary
        part = text[position:end]
        if part.strip():
            parts.append(part)
        if end >= length:
            break
        next_position = end - overlap_chars if overlap_chars > 0 else end
        if next_position <= position:
            next_position = end
        position = next_position
        while position < length and text[position] in " \t\n":
            position += 1
    return parts


__all__ = [
    "AutoChunker",
    "Chunker",
    "SectionsChunker",
    "SizeChunker",
    "document_text",
    "section_text",
]
