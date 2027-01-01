"""Async ingestion pipeline wrapper and provider connector adapter."""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .archive import DocumentArchive
from .base import KnowledgeBase
from .chunk import Chunker
from .embed import Embedder
from .index import Indexer
from .models import Document, IngestReport, RawDocument


class ProviderConnector:
    """Adapt document providers (``async get_documents``) to a Connector."""

    def __init__(
        self,
        source_id: str,
        providers: Sequence[Any],
        *,
        content_type: str = "text/markdown",
    ) -> None:
        if not source_id.strip():
            raise ValueError("ProviderConnector source_id must not be empty")
        self.source_id = source_id.strip()
        self.providers = list(providers)
        self.content_type = content_type

    async def fetch(self) -> list[RawDocument]:
        raw_documents: list[RawDocument] = []
        for provider in self.providers:
            getter: Any = getattr(provider, "get_documents", None)
            if not callable(getter):
                continue
            result: Any = getter(modified_since=None)
            if inspect.isawaitable(result):
                result = await result
            resolved: Any = result
            for item in resolved or []:
                raw_documents.append(self._to_raw(item))
        return raw_documents

    def _to_raw(self, item: Any) -> RawDocument:
        if isinstance(item, Document):
            text = item.to_text()
            uri = item.uri
            title = item.title
            metadata = dict(item.metadata)
        elif isinstance(item, RawDocument):
            return item
        else:
            uri = str(
                getattr(item, "id", None)
                or getattr(item, "uri", None)
                or getattr(item, "document_id", "")
            )
            title = str(getattr(item, "title", "") or "")
            text_value = getattr(item, "content", None)
            if text_value is None:
                text_value = getattr(item, "text", "")
            text = str(text_value or "")
            raw_metadata = getattr(item, "metadata", None)
            metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
        metadata.setdefault("title", title)
        return RawDocument.from_text(
            step_id=uri,
            uri=uri,
            text=text,
            title=title,
            metadata=metadata,
            content_type=self.content_type,
        )


class KnowledgePipeline:
    """Thin async pipeline over :meth:`KnowledgeBase.aingest_connector`.

    Accepts a connector, embedder, index and optional archive. ``run()``
    returns an :class:`IngestReport`; archive writes/reconciliation happen
    during ingestion. ``state_path`` is accepted for compatibility with callers
    that pass a state file path (the index itself stores hashes/fingerprints).
    """

    def __init__(
        self,
        connector: Any,
        *,
        embedder: Embedder,
        index: Indexer,
        chunker: Chunker | None = None,
        archive: DocumentArchive | None = None,
        source_id: str | None = None,
        batch_size: int = 64,
        trace: bool = True,
    ) -> None:
        self.connector = connector
        self.embedder = embedder
        self.index = index
        self.chunker = chunker
        self.archive = archive
        self.source_id = source_id or getattr(connector, "source_id", None)
        self.batch_size = batch_size
        self.trace = trace
        self._closed = False

    def _knowledge(self) -> KnowledgeBase:
        return KnowledgeBase(
            self.index,
            self.embedder,
            chunker=self.chunker,
            source=self.source_id or "default",
            batch_size=self.batch_size,
            trace=self.trace,
            archive=self.archive,
        )

    async def run(
        self,
        *,
        incremental: bool = True,
        state_path: str | Path | None = None,
        **kwargs: Any,
    ) -> IngestReport:
        del state_path
        kb = self._knowledge()
        options: dict[str, Any] = {
            "source_id": self.source_id,
            "incremental": incremental,
            **kwargs,
        }
        report = await kb.aingest_connector(self.connector, **options)
        await kb.aflush_archive()
        return report

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.archive is not None:
            closer = getattr(self.archive, "aclose", None)
            if callable(closer):
                result: Any = closer()
                if inspect.isawaitable(result):
                    await result
        closer = getattr(self.index, "aclose", None) or getattr(
            self.index, "close", None
        )
        if callable(closer):
            with contextlib.suppress(Exception):
                close_result: Any = closer()
                if inspect.isawaitable(close_result):
                    await close_result

    async def __aenter__(self) -> KnowledgePipeline:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


__all__ = ["KnowledgePipeline", "ProviderConnector"]
