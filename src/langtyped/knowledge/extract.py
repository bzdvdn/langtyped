"""Turn fetched :class:`RawDocument` bytes into a typed :class:`Document`."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .._extras import require_extra
from ._util import content_type_for
from .errors import SourceError
from .models import Document, RawDocument, Section

_HEADINGS = {f"h{level}": level for level in range(1, 7)}


def decode_text(raw: RawDocument) -> str:
    return raw.data.decode("utf-8", errors="replace")


class _HTMLMarkdownParser(HTMLParser):
    """Minimal HTML -> heading sections/text with lists and code preserved."""

    _SKIP = {"script", "style", "noscript", "head", "title"}
    _BLOCKS = {
        "p",
        "div",
        "section",
        "article",
        "li",
        "tr",
        "br",
        "pre",
        "blockquote",
        "table",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, int, str]] = []
        self._heading_level = 0
        self._heading_text: list[str] = []
        self._text: list[str] = []
        self._skip_depth = 0
        self._in_pre = False
        self._in_li = False

    def _flush_text(self) -> None:
        text = " ".join("".join(self._text).split()).strip()
        if text:
            self.blocks.append(("text", 0, text))
        self._text = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in _HEADINGS:
            self._flush_text()
            self._heading_level = _HEADINGS[tag]
            self._heading_text = []
        elif tag == "pre":
            self._flush_text()
            self._in_pre = True
        elif tag == "li":
            self._flush_text()
            self._in_li = True
            self._text.append("- ")
        elif tag in self._BLOCKS:
            self._flush_text()
            if tag == "br":
                self.blocks.append(("text", 0, ""))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in _HEADINGS and self._heading_level:
            text = " ".join("".join(self._heading_text).split()).strip()
            if text:
                self.blocks.append(("heading", self._heading_level, text))
            self._heading_level = 0
            self._heading_text = []
        elif tag == "pre":
            self._flush_text()
            self._in_pre = False
        elif tag == "li":
            self._flush_text()
            self._in_li = False
        elif tag in self._BLOCKS:
            self._flush_text()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._heading_level:
            self._heading_text.append(data)
        else:
            self._text.append(data)


def html_to_document(
    *,
    uri: str,
    text: str,
    title: str = "",
    metadata: dict[str, Any] | None = None,
) -> Document:
    """Extract heading-aligned sections from HTML using the standard library."""
    parser = _HTMLMarkdownParser()
    parser.feed(text)
    parser.close()
    parser._flush_text()
    sections: list[Section] = []
    heading = ""
    body: list[str] = []
    resolved_title = title

    def flush() -> None:
        content = "\n".join(line for line in body if line)
        if heading or content:
            sections.append(Section(heading=heading, body=content))
        body.clear()

    for kind, level, value in parser.blocks:
        if kind == "heading":
            flush()
            heading = value
            if level == 1 and not resolved_title:
                resolved_title = value
        else:
            if value:
                body.append(value)
    flush()
    if not sections:
        sections = [Section(heading="", body="")]
    return Document(
        uri=uri,
        title=resolved_title or uri,
        sections=tuple(sections),
        metadata=dict(metadata or {}),
    )


_DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_PPTX_TYPE = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


def _fallback_title(raw: RawDocument) -> str:
    metadata_title = str(raw.metadata.get("title") or "").strip()
    if metadata_title:
        return metadata_title
    name = raw.uri.rsplit("/", 1)[-1]
    stem = Path(name).stem
    return stem or raw.uri


def _guarded(
    raw: RawDocument, extractor: Callable[[RawDocument], Document]
) -> Document:
    try:
        return extractor(raw)
    except (SourceError, ImportError):
        raise
    except Exception as exc:  # noqa: BLE001 — provider parser errors are domain errors
        raise SourceError(f"could not extract {raw.uri!r}: {exc}") from exc


def _pdf_document(raw: RawDocument) -> Document:
    pypdf = require_extra("PDF extraction", "pypdf", "knowledge-pdf")
    reader = pypdf.PdfReader(io.BytesIO(raw.data))
    title = _fallback_title(raw)
    try:
        metadata_title = str(reader.metadata.title or "").strip()
        if metadata_title:
            title = metadata_title
    except Exception:  # noqa: BLE001 — optional PDF metadata
        pass
    sections: list[Section] = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        sections.append(Section(heading=f"Page {index}", body=text))
    if not sections:
        sections = [Section(heading="", body="")]
    return Document(
        uri=raw.uri,
        title=title,
        sections=tuple(sections),
        metadata={**raw.metadata, "pages": len(sections)},
    )


def _docx_document(raw: RawDocument) -> Document:
    docx = require_extra("DOCX extraction", "docx", "knowledge-office")
    document = docx.Document(io.BytesIO(raw.data))
    sections: list[Section] = []
    heading = ""
    body: list[str] = []

    def flush() -> None:
        content = "\n\n".join(line for line in body if line)
        if heading or content:
            sections.append(Section(heading=heading, body=content))
        body.clear()

    for paragraph in document.paragraphs:
        text = str(paragraph.text or "").strip()
        if not text:
            continue
        style = ""
        if getattr(paragraph, "style", None) is not None:
            style = str(paragraph.style.name or "")
        lowered = style.lower()
        level_match = re.search(r"(\d+)", style)
        if lowered == "title":
            flush()
            heading = text
            continue
        if lowered.startswith("heading") and level_match is not None:
            flush()
            heading = text
            continue
        body.append(text)
    for table in document.tables:
        rows = [
            " | ".join(str(cell.text or "").strip() for cell in row.cells)
            for row in table.rows
        ]
        rows = [row for row in rows if row.strip(" |")]
        if rows:
            body.append("\n".join(rows))
    flush()
    if not sections:
        sections = [Section(heading="", body="")]
    return Document(
        uri=raw.uri,
        title=_fallback_title(raw),
        sections=tuple(sections),
        metadata=dict(raw.metadata),
    )


def _xlsx_document(raw: RawDocument) -> Document:
    openpyxl = require_extra("XLSX extraction", "openpyxl", "knowledge-office")
    workbook = openpyxl.load_workbook(
        io.BytesIO(raw.data), read_only=True, data_only=True
    )
    try:
        sections: list[Section] = []
        for sheet in workbook.worksheets:
            rows: list[str] = []
            for row in sheet.iter_rows(values_only=True):
                values = [str(value) for value in row if value is not None]
                if values:
                    rows.append("\t".join(values))
            sections.append(Section(heading=str(sheet.title), body="\n".join(rows)))
        if not sections:
            sections = [Section(heading="", body="")]
    finally:
        workbook.close()
    return Document(
        uri=raw.uri,
        title=_fallback_title(raw),
        sections=tuple(sections),
        metadata=dict(raw.metadata),
    )


def _pptx_document(raw: RawDocument) -> Document:
    pptx = require_extra("PPTX extraction", "pptx", "knowledge-office")
    presentation = pptx.Presentation(io.BytesIO(raw.data))
    sections: list[Section] = []
    for index, slide in enumerate(presentation.slides, start=1):
        title = ""
        try:
            title_shape = slide.shapes.title
            if title_shape is not None:
                title = str(title_shape.text or "").strip()
        except Exception:  # noqa: BLE001 — optional slide title placeholder
            title = ""
        texts: list[str] = []
        for shape in slide.shapes:
            if not getattr(shape, "has_text_frame", False):
                continue
            text = str(shape.text_frame.text or "").strip()
            if text and text != title:
                texts.append(text)
        sections.append(
            Section(heading=title or f"Slide {index}", body="\n\n".join(texts))
        )
    if not sections:
        sections = [Section(heading="", body="")]
    return Document(
        uri=raw.uri,
        title=_fallback_title(raw),
        sections=tuple(sections),
        metadata={**raw.metadata, "slides": len(sections)},
    )


def extract_document(raw: RawDocument) -> Document:
    """Convert connector bytes into a Document (markdown/text/html/json/csv)."""
    metadata = dict(raw.metadata)
    title = str(metadata.get("title") or "")
    content_type = (raw.content_type or "").split(";", 1)[0].strip().lower()
    if not content_type or content_type == "application/octet-stream":
        content_type = content_type_for(raw.uri)
    try:
        if content_type in {"text/markdown", "text/x-markdown"}:
            return Document.from_markdown(
                uri=raw.uri, text=decode_text(raw), title=title, metadata=metadata
            )
        if content_type.startswith("text/plain") or content_type in {
            "text/csv",
            "application/xml",
            "text/xml",
        }:
            return Document.from_text(
                uri=raw.uri, text=decode_text(raw), title=title, metadata=metadata
            )
        if content_type in {"text/html", "application/xhtml+xml"}:
            return html_to_document(
                uri=raw.uri,
                text=decode_text(raw),
                title=title,
                metadata=metadata,
            )
        if content_type == "application/json":
            try:
                pretty = json.dumps(
                    json.loads(decode_text(raw)), ensure_ascii=False, indent=2
                )
            except json.JSONDecodeError:
                pretty = decode_text(raw)
            return Document.from_text(
                uri=raw.uri, text=pretty, title=title, metadata=metadata
            )
    except (UnicodeDecodeError, ValueError) as exc:
        raise SourceError(f"could not extract {raw.uri!r}: {exc}") from exc
    if content_type == "application/pdf":
        return _guarded(raw, _pdf_document)
    if content_type == _DOCX_TYPE:
        return _guarded(raw, _docx_document)
    if content_type == _XLSX_TYPE:
        return _guarded(raw, _xlsx_document)
    if content_type == _PPTX_TYPE:
        return _guarded(raw, _pptx_document)
    raise SourceError(
        f"unsupported content type {raw.content_type!r} for {raw.uri!r}; "
        "pass extractor= to KnowledgeBase.ingest_connector"
    )


__all__ = ["decode_text", "extract_document", "html_to_document"]
