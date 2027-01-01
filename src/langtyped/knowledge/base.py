"""High-level knowledge base: ingest documents, embed/chunk/index, search."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from langchain_core.embeddings import Embeddings

from ..tracing import span
from ..tracing.integrations import TracedEmbeddings
from ._util import acl_allows
from .archive import DocumentArchive
from .chunk import Chunker, SectionsChunker
from .connectors import Connector, ListingConnector, has_listing
from .embed import Embedder, embedder_signature, ensure_embedder
from .errors import ConfigError
from .extract import extract_document
from .index import Indexer
from .models import (
    Chunk,
    Document,
    DocumentMeta,
    IngestReport,
    RawDocument,
    SearchHit,
    SyncJob,
)
from .retrieval import (
    MMR,
    mmr_select,
    reciprocal_rank_fusion,
)
from .retrieval import max_per_document as apply_max_per_document

if TYPE_CHECKING:
    from ..tools import TypedTool

RerankFn = Callable[[str, Sequence[SearchHit]], Sequence[SearchHit]]


def _accepts_principal(method: Any) -> bool:
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    if "principals" in signature.parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _embedder_signature(embedder: Embedder) -> str:
    return embedder_signature(embedder)


def _hit_preview(hit: SearchHit) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk_id,
        "source_uri": hit.source_uri,
        "title": hit.title,
        "heading": hit.heading,
        "score": round(float(hit.score), 6),
        "kind": hit.score_kind,
        "preview": hit.text[:200],
    }


def format_context(
    hits: Sequence[SearchHit],
    *,
    max_chars: int = 4000,
) -> str:
    """Render hits as numbered RAG context passages with source citations."""
    if max_chars < 1:
        raise ConfigError("max_chars must be >= 1")
    blocks: list[str] = []
    used = 0
    for rank, hit in enumerate(hits, start=1):
        header = f"[{rank}] {hit.title}"
        if hit.heading:
            header += f" · {hit.heading}"
        header += f" — {hit.source_uri}"
        body = hit.text.strip()
        if not body:
            continue
        separator = 2 if blocks else 0
        remaining = max_chars - used - separator
        if remaining <= len(header) + 2:
            break
        block_budget = remaining - len(header) - 1
        if len(body) > block_budget:
            body = body[: max(0, block_budget - 1)].rstrip() + "…"
        block = f"{header}\n{body}"
        blocks.append(block)
        used += separator + len(block)
        if used >= max_chars:
            break
    return "\n\n".join(blocks)[:max_chars]


async def _await_value(value: Any) -> Any:
    return await value


def _archive_call_sync(
    archive: Any, sync_name: str, async_name: str, *args: Any, **kwargs: Any
) -> Any:
    """Call archive write/reconcile from a sync method if possible.

    Archive implementations expose async methods (and optional ``*_sync``
    shortcuts). When called inside a running event loop we schedule the
    coroutine instead of blocking the loop; callers that need deterministic
    completion can await :meth:`KnowledgeBase.aflush_archive`.
    """
    sync_method = getattr(archive, sync_name, None)
    if callable(sync_method):
        return sync_method(*args, **kwargs)
    async_method = getattr(archive, async_name, None)
    if callable(async_method):
        coro = async_method(*args, **kwargs)
        if inspect.isawaitable(coro):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(_await_value(coro))
            return coro
        return coro
    return None


class KnowledgeBase:
    """Code-first RAG block: documents -> chunks -> embeddings -> index -> hits.

    Example::

        kb = KnowledgeBase(
            index=SqliteIndex("knowledge.db"),
            embedder=HashEmbedder(),
            chunker=SectionsChunker(max_tokens=200, overlap=40),
        )
        kb.add_markdown(uri="docs/refund.md", text=markdown)
        hits = kb.search("refund window", top_k=3, hybrid=True)
        prompt_context = format_context(hits)
        tool = kb.as_tool()  # usable in create_agent(...)

    All embedding/indexing/retrieval calls are traced under the active trace
    (``embedding``, ``index`` and ``retriever`` spans), so RAG chains show up
    in the langtyped trace dashboard with nested artifacts.
    """

    def __init__(
        self,
        index: Indexer,
        embedder: Embedder | Embeddings,
        *,
        chunker: Chunker | None = None,
        source: str = "default",
        batch_size: int = 64,
        trace: bool = True,
        reset: bool = False,
        archive: DocumentArchive | None = None,
        acl_principals: Sequence[str] | None = None,
        acl_required: bool = False,
        acl_allow_public: bool = True,
        acl_overfetch: int = 4,
        metrics: Any | None = None,
    ) -> None:
        if not source.strip():
            raise ConfigError("source must not be empty")
        if batch_size < 1:
            raise ConfigError("batch_size must be >= 1")
        self.index = index
        self.embedder = ensure_embedder(embedder)
        self.chunker: Chunker = chunker or SectionsChunker()
        self.source = source.strip()
        self.batch_size = batch_size
        self.archive = archive
        self.acl_principals = (
            tuple(str(item) for item in acl_principals)
            if acl_principals is not None
            else None
        )
        if (
            isinstance(acl_overfetch, bool)
            or not isinstance(acl_overfetch, int)
            or acl_overfetch < 1
        ):
            raise ConfigError("acl_overfetch must be >= 1")
        self.acl_required = bool(acl_required)
        self.acl_allow_public = bool(acl_allow_public)
        self.acl_overfetch = acl_overfetch
        self.metrics = metrics
        self._ingest_counter = (
            metrics.counter(
                "knowledge_ingest_total",
                "Knowledge ingestion runs",
                labelnames=("outcome",),
            )
            if metrics is not None
            else None
        )
        self._ingest_duration = (
            metrics.histogram(
                "knowledge_ingest_duration_seconds",
                "Knowledge ingestion duration in seconds",
                labelnames=("outcome",),
            )
            if metrics is not None
            else None
        )
        self._ingest_chunks = (
            metrics.counter("knowledge_chunks_total", "Chunks indexed")
            if metrics is not None
            else None
        )
        self._search_counter = (
            metrics.counter(
                "knowledge_search_total",
                "Knowledge search runs",
                labelnames=("outcome",),
            )
            if metrics is not None
            else None
        )
        self._search_duration = (
            metrics.histogram(
                "knowledge_search_duration_seconds",
                "Knowledge search duration in seconds",
                labelnames=("outcome",),
            )
            if metrics is not None
            else None
        )
        self._search_hits = (
            metrics.counter("knowledge_search_hits_total", "Knowledge search hits")
            if metrics is not None
            else None
        )
        self._retrieval_duration = (
            metrics.histogram(
                "knowledge_retrieval_duration_seconds",
                "Knowledge retrieval duration in seconds",
                labelnames=("hybrid",),
            )
            if metrics is not None
            else None
        )
        self._connector_counter = (
            metrics.counter(
                "knowledge_connector_total",
                "Knowledge connector sync runs",
                labelnames=("connector", "outcome"),
            )
            if metrics is not None
            else None
        )
        self._connector_duration = (
            metrics.histogram(
                "knowledge_connector_duration_seconds",
                "Knowledge connector sync duration in seconds",
                labelnames=("connector", "outcome"),
            )
            if metrics is not None
            else None
        )
        self._archive_tasks: list[Any] = []
        self._configure_index(reset=reset)
        self._embedder: Embedder = (
            cast(
                Embedder,
                TracedEmbeddings(self.embedder, name="knowledge.embeddings"),
            )
            if trace
            else self.embedder
        )

    @contextlib.contextmanager
    def _metrics_operation(self, kind: str, *, hybrid: bool | None = None) -> Any:
        if self.metrics is None:
            yield
            return
        counter = getattr(self, f"_{kind}_counter", None)
        duration = getattr(self, f"_{kind}_duration", None)
        started = time.perf_counter()
        outcome = "error"
        try:
            yield
        except BaseException:
            raise
        else:
            outcome = "success"
        finally:
            elapsed = time.perf_counter() - started
            if counter is not None:
                counter.inc(outcome=outcome)
            if duration is not None:
                duration.observe(elapsed, outcome=outcome)
            if (
                kind == "search"
                and hybrid is not None
                and self._retrieval_duration is not None
            ):
                self._retrieval_duration.observe(
                    elapsed,
                    hybrid="true" if hybrid else "false",
                )

    def _record_connector_metrics(
        self, connector_name: str, started_perf: float, *, ok: bool
    ) -> None:
        outcome = "success" if ok else "error"
        elapsed = time.perf_counter() - started_perf
        if self._connector_counter is not None:
            self._connector_counter.inc(connector=connector_name, outcome=outcome)
        if self._connector_duration is not None:
            self._connector_duration.observe(
                elapsed, connector=connector_name, outcome=outcome
            )

    def _configure_index(self, *, reset: bool) -> None:
        """Check or persist embedder/chunker signatures on supporting indexes."""
        get_metadata = getattr(self.index, "metadata", None)
        set_metadata = getattr(self.index, "set_metadata", None)
        if not callable(get_metadata) or not callable(set_metadata):
            return
        if reset:
            reset_index = getattr(self.index, "reset", None)
            if callable(reset_index):
                reset_index()
        metadata_raw: Any = get_metadata()
        stored = {str(key): str(value) for key, value in dict(metadata_raw).items()}
        embedder = _embedder_signature(self.embedder)
        previous = stored.get("embedder")
        if previous and previous != embedder:
            raise ConfigError(
                f"knowledge index was built with embedder {previous!r}, but this "
                f"KnowledgeBase uses {embedder!r}; pass reset=True to clear the "
                "index and reindex, or use a separate index"
            )
        if previous != embedder:
            set_metadata({"embedder": embedder})

    def _archive_pending(self, coro: Any) -> None:
        if inspect.isawaitable(coro):
            self._archive_tasks.append(coro)

    async def aflush_archive(self) -> None:
        """Await archive writes scheduled while inside a running event loop."""
        pending, self._archive_tasks = self._archive_tasks, []
        for item in pending:
            if inspect.isawaitable(item):
                await item

    def _archive_write(
        self, source: str, documents: Sequence[Document], current: Mapping[str, str]
    ) -> None:
        if self.archive is None:
            return
        for document in documents:
            result = _archive_call_sync(
                self.archive, "put_sync", "put", source, document
            )
            self._archive_pending(result)
        result = _archive_call_sync(
            self.archive, "reconcile_sync", "reconcile", source, list(current)
        )
        self._archive_pending(result)

    def _normalize_documents(
        self,
        documents: Sequence[Document],
        unchanged: Mapping[str, str] | None,
    ) -> tuple[list[Document], dict[str, str]]:
        docs_by_uri: dict[str, Document] = {}
        for document in documents:
            if not document.uri.strip():
                raise ConfigError("document.uri must not be empty")
            docs_by_uri[document.uri] = document
        docs = list(docs_by_uri.values())
        preserved: dict[str, str] = {
            str(uri): str(fingerprint)
            for uri, fingerprint in (unchanged or {}).items()
            if uri not in docs_by_uri
        }
        return docs, preserved

    def _chunk_documents(
        self,
        docs: Sequence[Document],
        preserved: Mapping[str, str],
        existing: Mapping[str, str],
        *,
        replace: bool,
        incremental: bool,
    ) -> tuple[dict[str, str], list[tuple[Chunk, str]], int, int]:
        current: dict[str, str] = {} if replace else dict(existing)
        current.update(preserved)
        pending: list[tuple[Chunk, str]] = []
        skipped = len(preserved)
        changed = 0
        for document in docs:
            fingerprint = document.fingerprint()
            current[document.uri] = fingerprint
            if incremental and existing.get(document.uri) == fingerprint:
                skipped += 1
                continue
            chunks = self.chunker.chunk(document)
            changed += 1
            for chunk in chunks:
                pending.append((chunk, fingerprint))
        return current, pending, skipped, changed

    async def _aindex_call(
        self,
        async_name: str,
        sync_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        async_method = getattr(self.index, async_name, None)
        if callable(async_method):
            result = async_method(*args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return result
        sync_method = getattr(self.index, sync_name, None)
        if not callable(sync_method):
            raise ConfigError(f"index does not implement {sync_name}()")
        return await asyncio.to_thread(sync_method, *args, **kwargs)

    async def _aembed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        async_method = getattr(self._embedder, "aembed_documents", None)
        if callable(async_method):
            result: Any = async_method(list(texts))
            if inspect.isawaitable(result):
                result = await result
            return [[float(value) for value in vector] for vector in result]
        return await asyncio.to_thread(self._embedder.embed_documents, list(texts))

    async def _aarchive_write(
        self,
        source: str,
        documents: Sequence[Document],
        current: Mapping[str, str],
    ) -> None:
        if self.archive is None:
            return
        archive = self.archive
        put_async = getattr(archive, "put", None)
        if callable(put_async):
            for document in documents:
                result = put_async(source, document)
                if inspect.isawaitable(result):
                    await result
        else:
            put_sync = getattr(archive, "put_sync", None)
            if callable(put_sync):
                for document in documents:
                    await asyncio.to_thread(put_sync, source, document)
        reconcile_async = getattr(archive, "reconcile", None)
        if callable(reconcile_async):
            result = reconcile_async(source, list(current))
            if inspect.isawaitable(result):
                await result
        else:
            reconcile_sync = getattr(archive, "reconcile_sync", None)
            if callable(reconcile_sync):
                await asyncio.to_thread(reconcile_sync, source, list(current))

    async def _aingest_documents(
        self,
        documents: Sequence[Document],
        *,
        source_id: str | None = None,
        replace: bool = True,
        incremental: bool = False,
        unchanged: Mapping[str, str] | None = None,
    ) -> IngestReport:
        source = self._resolve_source(source_id)
        await asyncio.to_thread(self._ensure_chunker_signature)
        docs, preserved = self._normalize_documents(documents, unchanged)
        started = time.perf_counter()
        with (
            self._metrics_operation("ingest"),
            span(
                "knowledge.ingest",
                kind="index",
                input={
                    "source": source,
                    "documents": len(docs),
                    "replace": replace,
                    "incremental": incremental,
                },
                metadata={
                    "chunker": self.chunker.signature,
                    "embedder": _embedder_signature(self.embedder),
                },
            ) as active,
        ):
            existing = await self._aindex_call(
                "adocument_hashes", "document_hashes", source
            )
            current, pending, skipped, changed = await asyncio.to_thread(
                self._chunk_documents,
                docs,
                preserved,
                existing,
                replace=replace,
                incremental=incremental,
            )
            chunks_indexed = 0
            for start in range(0, len(pending), self.batch_size):
                batch = pending[start : start + self.batch_size]
                texts = [chunk.text for chunk, _hash in batch]
                vectors = await self._aembed_documents(texts)
                if len(vectors) != len(batch):
                    raise ConfigError(
                        f"embedder returned {len(vectors)} vectors for "
                        f"{len(batch)} texts"
                    )
                items = [
                    (chunk, vector, document_hash)
                    for (chunk, document_hash), vector in zip(
                        batch, vectors, strict=True
                    )
                ]
                with span(
                    "knowledge.index.upsert",
                    kind="index",
                    input={"source": source, "count": len(items)},
                    metadata={"index": type(self.index).__name__},
                ) as upsert_span:
                    await self._aindex_call(
                        "aupsert_batch",
                        "upsert_batch",
                        items,
                        source_id=source,
                    )
                    upsert_span.set_output({"upserted": len(items)})
                chunks_indexed += len(items)

            with span(
                "knowledge.index.reconcile",
                kind="index",
                input={"source": source, "documents": len(current)},
                metadata={"index": type(self.index).__name__},
            ) as reconcile_span:
                deleted = await self._aindex_call(
                    "areconcile", "reconcile", source, current
                )
                reconcile_span.set_output({"deleted": deleted})

            deleted_documents = len(set(existing) - set(current))
            report = IngestReport(
                source_id=source,
                documents=len(docs) + len(preserved),
                chunks=chunks_indexed,
                changed=changed,
                skipped=skipped,
                deleted=deleted,
                deleted_documents=deleted_documents,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
            await self._aarchive_write(source, docs, current)
            await asyncio.to_thread(self._record_source_meta, source, report)
            if self._ingest_chunks is not None:
                self._ingest_chunks.inc(amount=float(report.chunks))
            active.set_output(report.to_dict())
            return report

    # -------------------------------------------------------------- ingestion
    def _record_source_meta(
        self,
        source: str,
        report: IngestReport,
        *,
        connector: str | None = None,
    ) -> None:
        get_metadata = getattr(self.index, "metadata", None)
        set_metadata = getattr(self.index, "set_metadata", None)
        if not callable(get_metadata) or not callable(set_metadata):
            return
        key = f"source_meta:{source}"
        metadata_raw: Any = get_metadata()
        stored: dict[str, Any] = dict(metadata_raw)
        previous: dict[str, Any] = {}
        try:
            parsed = json.loads(str(stored.get(key, "")))
            if isinstance(parsed, dict):
                previous = parsed
        except (TypeError, ValueError):
            previous = {}
        previous.update(report.to_dict())
        previous["last_ingest_at"] = datetime.now(UTC).isoformat()
        if connector:
            previous["connector"] = connector
        set_metadata({key: json.dumps(previous, ensure_ascii=False)})

    def record_sync_job(
        self,
        source: str,
        connector: str,
        report: IngestReport | None,
        started_at: str,
        started_perf: float,
        *,
        error: BaseException | None = None,
    ) -> None:
        recorder = getattr(self.index, "record_job", None)
        if not callable(recorder):
            return
        job = SyncJob(
            job_id=uuid.uuid4().hex,
            source_id=source,
            connector=connector,
            status="error" if error is not None else "success",
            started_at=started_at,
            finished_at=datetime.now(UTC).isoformat(),
            duration_ms=round((time.perf_counter() - started_perf) * 1000.0, 3),
            documents=report.documents if report is not None else 0,
            chunks=report.chunks if report is not None else 0,
            changed=report.changed if report is not None else 0,
            skipped=report.skipped if report is not None else 0,
            deleted=report.deleted if report is not None else 0,
            deleted_documents=(report.deleted_documents if report is not None else 0),
            error=str(error) if error is not None else None,
        )
        recorder(job)

    def sync_jobs(
        self, source_id: str | None = None, *, limit: int = 50
    ) -> list[SyncJob]:
        """Recent connector sync jobs (newest first), with error records."""
        if limit < 1:
            raise ConfigError("limit must be >= 1")
        getter = getattr(self.index, "list_jobs", None)
        if not callable(getter):
            return []
        jobs_raw: Any = getter(source_id, limit=limit)
        return list(jobs_raw)

    def sources(self) -> list[dict[str, Any]]:
        """Summaries of indexed sources: documents, chunks and last ingest."""
        get_metadata = getattr(self.index, "metadata", None)
        metadata: dict[str, str] = {}
        if callable(get_metadata):
            metadata_raw: Any = get_metadata()
            metadata = {str(k): str(v) for k, v in dict(metadata_raw).items()}
        get_sources = getattr(self.index, "source_ids", None)
        source_set: set[str] = set()
        if callable(get_sources):
            sources_raw: Any = get_sources()
            source_set = {str(source) for source in sources_raw}
        for key in metadata:
            if key.startswith("source_meta:"):
                source_set.add(key.removeprefix("source_meta:"))
        get_counts = getattr(self.index, "source_counts", None)
        counts: dict[str, int] = {}
        if callable(get_counts):
            counts_raw: Any = get_counts()
            counts = {str(k): int(v) for k, v in dict(counts_raw).items()}
        result: list[dict[str, Any]] = []
        for source in sorted(source_set):
            hashes = self.index.document_hashes(source)
            meta: dict[str, Any] = {}
            try:
                parsed = json.loads(metadata.get(f"source_meta:{source}", ""))
                if isinstance(parsed, dict):
                    meta = parsed
            except (TypeError, ValueError):
                meta = {}
            get_listing = getattr(self.index, "listing_fingerprints", None)
            listing_count = 0
            if callable(get_listing):
                listing_raw: Any = get_listing(source)
                listing_count = len(dict(listing_raw))
            result.append(
                {
                    "source_id": source,
                    "documents": len(hashes),
                    "chunks": counts.get(source, 0),
                    "listing_fingerprints": listing_count,
                    "last_ingest_at": meta.get("last_ingest_at"),
                    "last_report": meta,
                }
            )
        return result

    def _ensure_chunker_signature(self) -> None:
        get_metadata = getattr(self.index, "metadata", None)
        set_metadata = getattr(self.index, "set_metadata", None)
        if not callable(get_metadata) or not callable(set_metadata):
            return
        metadata_raw: Any = get_metadata()
        stored = {str(key): str(value) for key, value in dict(metadata_raw).items()}
        current = self.chunker.signature
        previous = stored.get("chunker")
        if previous and previous != current:
            raise ConfigError(
                f"knowledge index was built with chunker {previous!r}, but this "
                f"KnowledgeBase uses {current!r}; pass reset=True to clear the "
                "index and reindex, or use a separate index"
            )
        if previous != current:
            set_metadata({"chunker": current})

    def _resolve_source(self, source_id: str | None) -> str:
        source = (source_id or self.source).strip()
        if not source:
            raise ConfigError("source_id must not be empty")
        return source

    def ingest(
        self,
        documents: Sequence[Document],
        *,
        source_id: str | None = None,
        replace: bool = True,
        incremental: bool = False,
        unchanged: Mapping[str, str] | None = None,
    ) -> IngestReport:
        """Chunk/embed/index documents; optionally skip unchanged or reconcile.

        ``unchanged`` maps document URIs to their already-indexed content
        fingerprints, so connector syncs can reconcile a full listing without
        refetching or re-embedding unchanged documents.
        """
        source = self._resolve_source(source_id)
        self._ensure_chunker_signature()
        docs_by_uri: dict[str, Document] = {}
        for document in documents:
            if not document.uri.strip():
                raise ConfigError("document.uri must not be empty")
            docs_by_uri[document.uri] = document
        docs = list(docs_by_uri.values())
        preserved: dict[str, str] = {
            str(uri): str(fingerprint)
            for uri, fingerprint in (unchanged or {}).items()
            if uri not in docs_by_uri
        }
        started = time.perf_counter()
        with (
            self._metrics_operation("ingest"),
            span(
                "knowledge.ingest",
                kind="index",
                input={
                    "source": source,
                    "documents": len(docs),
                    "replace": replace,
                    "incremental": incremental,
                },
                metadata={
                    "chunker": self.chunker.signature,
                    "embedder": _embedder_signature(self.embedder),
                },
            ) as active,
        ):
            existing = self.index.document_hashes(source)
            current: dict[str, str] = {} if replace else dict(existing)
            current.update(preserved)
            pending: list[tuple[Chunk, str]] = []
            skipped = len(preserved)
            changed = 0
            for document in docs:
                fingerprint = document.fingerprint()
                current[document.uri] = fingerprint
                if incremental and existing.get(document.uri) == fingerprint:
                    skipped += 1
                    continue
                chunks = self.chunker.chunk(document)
                changed += 1
                for chunk in chunks:
                    pending.append((chunk, fingerprint))

            chunks_indexed = 0
            for start in range(0, len(pending), self.batch_size):
                batch = pending[start : start + self.batch_size]
                texts = [chunk.text for chunk, _hash in batch]
                vectors = self._embedder.embed_documents(texts)
                if len(vectors) != len(batch):
                    raise ConfigError(
                        f"embedder returned {len(vectors)} vectors for "
                        f"{len(batch)} texts"
                    )
                items = [
                    (chunk, vector, document_hash)
                    for (chunk, document_hash), vector in zip(
                        batch, vectors, strict=True
                    )
                ]
                with span(
                    "knowledge.index.upsert",
                    kind="index",
                    input={"source": source, "count": len(items)},
                    metadata={"index": type(self.index).__name__},
                ) as upsert_span:
                    self.index.upsert_batch(items, source_id=source)
                    upsert_span.set_output({"upserted": len(items)})
                chunks_indexed += len(items)

            with span(
                "knowledge.index.reconcile",
                kind="index",
                input={"source": source, "documents": len(current)},
                metadata={"index": type(self.index).__name__},
            ) as reconcile_span:
                deleted = self.index.reconcile(source, current)
                reconcile_span.set_output({"deleted": deleted})

            deleted_documents = len(set(existing) - set(current))
            report = IngestReport(
                source_id=source,
                documents=len(docs) + len(preserved),
                chunks=chunks_indexed,
                changed=changed,
                skipped=skipped,
                deleted=deleted,
                deleted_documents=deleted_documents,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
            self._archive_write(source, docs, current)
            self._record_source_meta(source, report)
            if self._ingest_chunks is not None:
                self._ingest_chunks.inc(amount=float(report.chunks))
            active.set_output(report.to_dict())
            return report

    def add_documents(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> IngestReport:
        """Alias for :meth:`ingest`."""
        return self.ingest(documents, **kwargs)

    def add_text(
        self,
        text: str,
        *,
        uri: str,
        title: str = "",
        heading: str = "",
        metadata: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        incremental: bool = False,
    ) -> IngestReport:
        document = Document.from_text(
            uri=uri,
            text=text,
            title=title,
            heading=heading,
            metadata=dict(metadata or {}),
        )
        return self.ingest(
            [document],
            source_id=source_id,
            replace=False,
            incremental=incremental,
        )

    def add_markdown(
        self,
        text: str,
        *,
        uri: str,
        title: str = "",
        metadata: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        incremental: bool = False,
    ) -> IngestReport:
        document = Document.from_markdown(
            uri=uri,
            text=text,
            title=title,
            metadata=dict(metadata or {}),
        )
        return self.ingest(
            [document],
            source_id=source_id,
            replace=False,
            incremental=incremental,
        )

    @staticmethod
    def _document_from_path(
        path: Path, *, title: str | None, metadata: Mapping[str, Any] | None
    ) -> Document:
        text = path.read_text(encoding="utf-8")
        extra = dict(metadata or {})
        extra.setdefault("filename", path.name)
        extra.setdefault("path", str(path))
        if path.suffix.lower() in {".md", ".markdown"}:
            return Document.from_markdown(
                uri=str(path),
                text=text,
                title=title or path.stem,
                metadata=extra,
            )
        return Document.from_text(
            uri=str(path),
            text=text,
            title=title or path.stem,
            heading=path.stem,
            metadata=extra,
        )

    def add_file(
        self,
        path: str | Path,
        *,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        replace: bool = False,
        incremental: bool = False,
    ) -> IngestReport:
        file_path = Path(path)
        if not file_path.is_file():
            raise ConfigError(f"file does not exist: {file_path}")
        document = self._document_from_path(file_path, title=title, metadata=metadata)
        return self.ingest(
            [document],
            source_id=source_id,
            replace=replace,
            incremental=incremental,
        )

    def add_directory(
        self,
        directory: str | Path,
        *,
        pattern: str = "**/*",
        source_id: str | None = None,
        replace: bool = False,
        incremental: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> IngestReport:
        root = Path(directory)
        if not root.is_dir():
            raise ConfigError(f"directory does not exist: {root}")
        supported = {".md", ".markdown", ".txt"}
        documents = [
            self._document_from_path(
                path,
                title=None,
                metadata={
                    "relative_path": str(path.relative_to(root)),
                    **dict(metadata or {}),
                },
            )
            for path in sorted(root.glob(pattern))
            if path.is_file() and path.suffix.lower() in supported
        ]
        return self.ingest(
            documents,
            source_id=source_id,
            replace=replace,
            incremental=incremental,
        )

    # -------------------------------------------------------------- connectors
    def _listing_fingerprints(self, source: str) -> dict[str, str]:
        getter = getattr(self.index, "listing_fingerprints", None)
        if not callable(getter):
            return {}
        values: Any = getter(source)
        return {str(uri): str(fingerprint) for uri, fingerprint in dict(values).items()}

    def _set_listing_fingerprints(
        self, source: str, fingerprints: Mapping[str, str]
    ) -> None:
        setter = getattr(self.index, "set_listing_fingerprints", None)
        if callable(setter):
            setter(source, dict(fingerprints))

    async def aingest_connector(
        self,
        connector: Connector | ListingConnector,
        *,
        source_id: str | None = None,
        replace: bool = True,
        incremental: bool = True,
        extractor: Callable[[RawDocument], Document] | None = None,
        metadata: Mapping[str, Any] | None = None,
        on_error: Literal["raise", "skip"] = "raise",
        close: bool = False,
    ) -> IngestReport:
        """Fetch documents through a connector and ingest them into the index.

        Listing connectors (GitLab/S3/Confluence/filesystem/HTTP) are compared
        against stored listing fingerprints so unchanged bodies are not
        downloaded or re-embedded. ``replace=True`` reconciles deletions.
        """
        if on_error not in ("raise", "skip"):
            raise ConfigError("on_error must be 'raise' or 'skip'")
        candidate_source = getattr(connector, "source_id", None)
        default_source = candidate_source if isinstance(candidate_source, str) else None
        source = self._resolve_source(
            source_id if source_id is not None else default_source
        )
        extract = extractor or extract_document
        extra_metadata = dict(metadata or {})
        existing = await self._aindex_call(
            "adocument_hashes", "document_hashes", source
        )
        connector_name = type(connector).__name__
        started_at = datetime.now(UTC).isoformat()
        started_perf = time.perf_counter()
        try:
            try:
                with span(
                    "knowledge.connector",
                    kind="index",
                    input={
                        "source": source,
                        "connector": connector_name,
                        "replace": replace,
                        "incremental": incremental,
                    },
                ) as active:
                    listing_mode = incremental and has_listing(connector)
                    preserved: dict[str, str] = {}
                    previous_fps: dict[str, str] = {}
                    metas: dict[str, DocumentMeta] = {}
                    if listing_mode:
                        lister = cast(ListingConnector, connector)
                        with span(
                            "knowledge.connector.list",
                            kind="index",
                            input={"source": source},
                            metadata={"connector": type(connector).__name__},
                        ) as list_span:
                            listed = await lister.list_documents()
                            metas = {meta.uri: meta for meta in listed}
                            list_span.set_output(
                                {
                                    "documents": len(metas),
                                    "uris": sorted(metas)[:20],
                                }
                            )
                        previous_fps = await asyncio.to_thread(
                            self._listing_fingerprints, source
                        )
                        wanted: set[str] = set()
                        for uri, meta in metas.items():
                            if (
                                meta.fingerprint
                                and previous_fps.get(uri) == meta.fingerprint
                                and uri in existing
                            ):
                                preserved[uri] = existing[uri]
                            else:
                                wanted.add(uri)
                        with span(
                            "knowledge.connector.fetch",
                            kind="index",
                            input={"source": source, "requested": len(wanted)},
                            metadata={"connector": type(connector).__name__},
                        ) as fetch_span:
                            raws = (
                                list(await lister.fetch(uris=wanted)) if wanted else []
                            )
                            fetch_span.set_output(
                                {
                                    "fetched": len(raws),
                                    "uris": sorted(raw.uri for raw in raws)[:20],
                                }
                            )
                    else:
                        with span(
                            "knowledge.connector.fetch",
                            kind="index",
                            input={"source": source, "requested": "all"},
                            metadata={"connector": type(connector).__name__},
                        ) as fetch_span:
                            raws = list(await connector.fetch())
                            fetch_span.set_output(
                                {
                                    "fetched": len(raws),
                                    "uris": sorted(raw.uri for raw in raws)[:20],
                                }
                            )
                    documents: list[Document] = []
                    new_fps: dict[str, str] = {}
                    for raw in raws:
                        try:
                            document = extract(raw)
                            if extra_metadata:
                                document = document.model_copy(
                                    update={
                                        "metadata": {
                                            **document.metadata,
                                            **extra_metadata,
                                        }
                                    }
                                )
                        except ImportError:
                            raise
                        except Exception:  # noqa: BLE001 — optional per-doc isolation
                            if on_error == "raise":
                                raise
                            if raw.uri in existing:
                                preserved[raw.uri] = existing[raw.uri]
                                if raw.uri in previous_fps:
                                    new_fps[raw.uri] = previous_fps[raw.uri]
                            continue
                        documents.append(document)
                        if listing_mode and raw.uri in metas:
                            fingerprint = metas[raw.uri].fingerprint
                            if fingerprint:
                                new_fps[raw.uri] = fingerprint
                    if listing_mode:
                        for uri in preserved:
                            listed_meta = metas.get(uri)
                            if (
                                uri not in new_fps
                                and listed_meta is not None
                                and listed_meta.fingerprint
                            ):
                                new_fps[uri] = listed_meta.fingerprint
                    report = await self._aingest_documents(
                        documents,
                        source_id=source,
                        replace=replace,
                        incremental=incremental,
                        unchanged=preserved,
                    )
                    if listing_mode:
                        await asyncio.to_thread(
                            self._set_listing_fingerprints, source, new_fps
                        )
                    await asyncio.to_thread(
                        self._record_source_meta,
                        source,
                        report,
                        connector=connector_name,
                    )
                    await self.aflush_archive()
                    active.set_output(report.to_dict())
                    await asyncio.to_thread(
                        self.record_sync_job,
                        source,
                        connector_name,
                        report,
                        started_at,
                        started_perf,
                    )
                    self._record_connector_metrics(
                        connector_name, started_perf, ok=True
                    )
                    return report
            except ImportError:
                raise
            except Exception as exc:  # noqa: BLE001 — recorded for job history
                self._record_connector_metrics(connector_name, started_perf, ok=False)
                await asyncio.to_thread(
                    self.record_sync_job,
                    source,
                    connector_name,
                    None,
                    started_at,
                    started_perf,
                    error=exc,
                )
                raise
        finally:
            if close:
                closer = getattr(connector, "aclose", None)
                if callable(closer):
                    result: Any = closer()
                    if inspect.isawaitable(result):
                        await result

    def ingest_connector(
        self,
        connector: Connector | ListingConnector,
        *,
        source_id: str | None = None,
        replace: bool = True,
        incremental: bool = True,
        extractor: Callable[[RawDocument], Document] | None = None,
        metadata: Mapping[str, Any] | None = None,
        on_error: Literal["raise", "skip"] = "raise",
        close: bool = False,
    ) -> IngestReport:
        """Sync wrapper around :meth:`aingest_connector`."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.aingest_connector(
                    connector,
                    source_id=source_id,
                    replace=replace,
                    incremental=incremental,
                    extractor=extractor,
                    metadata=metadata,
                    on_error=on_error,
                    close=close,
                )
            )
        raise ConfigError(
            "ingest_connector() cannot run inside an active event loop; "
            "use `await kb.aingest_connector(...)`"
        )

    # --------------------------------------------------------------- retrieval
    def _effective_principals(
        self, principals: Sequence[str] | None
    ) -> tuple[str, ...] | None:
        resolved = (
            tuple(str(item) for item in principals)
            if principals is not None
            else self.acl_principals
        )
        if self.acl_required and not resolved:
            raise ConfigError(
                "knowledge search requires ACL principals: pass principals=... "
                "or configure acl_principals=..."
            )
        return resolved

    def _filter_acl_hits(
        self,
        hits: Sequence[SearchHit],
        principals: Sequence[str] | None,
    ) -> list[SearchHit]:
        if principals is None:
            return list(hits)
        return [
            hit
            for hit in hits
            if acl_allows(
                hit.metadata,
                principals,
                allow_public=self.acl_allow_public,
            )
        ]

    def search(
        self,
        text: str,
        *,
        top_k: int = 5,
        hybrid: bool = False,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        min_score: float | None = None,
        max_per_document: int | None = None,
        mmr: MMR | None = None,
        rerank: RerankFn | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        """Retrieve relevant chunks (dense, optional hybrid/MMR/rerank)."""
        query_text = text.strip()
        if not query_text:
            raise ConfigError("query text must not be empty")
        if top_k < 1:
            raise ConfigError("top_k must be >= 1")
        if hybrid and min_score is not None:
            raise ConfigError(
                "min_score cannot be combined with hybrid=True "
                "(RRF scores are not similarities)"
            )
        if max_per_document is not None and max_per_document < 1:
            raise ConfigError("max_per_document must be >= 1")
        resolved_source = source_id.strip() if isinstance(source_id, str) else source_id
        filter_map = dict(filters) if filters else None
        effective_principals = self._effective_principals(principals)
        with (
            self._metrics_operation("search", hybrid=hybrid),
            span(
                "knowledge.query",
                kind="retriever",
                input={
                    "query": query_text[:500],
                    "top_k": top_k,
                    "hybrid": hybrid,
                    "filters": filter_map,
                    "source": resolved_source,
                },
                metadata={
                    "embedder": _embedder_signature(self.embedder),
                    "mmr": mmr is not None,
                    "rerank": rerank is not None,
                    "min_score": min_score,
                    "max_per_document": max_per_document,
                },
            ) as active,
        ):
            vector = self._embedder.embed_query(query_text)
            overfetch = (
                hybrid
                or mmr is not None
                or rerank is not None
                or max_per_document is not None
                or min_score is not None
            )
            candidate_k = top_k * 4 if overfetch else top_k
            dense_supports_principals = _accepts_principal(self.index.search)
            dense_k = (
                candidate_k * self.acl_overfetch
                if effective_principals is not None and not dense_supports_principals
                else candidate_k
            )
            with span(
                "knowledge.index.search",
                kind="index",
                input={
                    "top_k": dense_k,
                    "filters": filter_map,
                    "source": resolved_source,
                },
                metadata={"index": type(self.index).__name__},
            ) as dense_span:
                search_kwargs: dict[str, Any] = {
                    "top_k": dense_k,
                    "filters": filter_map,
                    "source_id": resolved_source,
                }
                if effective_principals is not None and dense_supports_principals:
                    search_kwargs["principals"] = effective_principals
                dense = self._filter_acl_hits(
                    self.index.search(vector, **search_kwargs),
                    effective_principals,
                )
                dense_span.set_output(
                    {"count": len(dense), "hits": [_hit_preview(h) for h in dense[:10]]}
                )
            hits: list[SearchHit]
            if hybrid:
                keyword_supports_principals = _accepts_principal(
                    self.index.keyword_search
                )
                keyword_k = (
                    candidate_k * self.acl_overfetch
                    if effective_principals is not None
                    and not keyword_supports_principals
                    else candidate_k
                )
                with span(
                    "knowledge.index.keyword_search",
                    kind="index",
                    input={
                        "query": query_text[:200],
                        "top_k": keyword_k,
                        "filters": filter_map,
                        "source": resolved_source,
                    },
                    metadata={"index": type(self.index).__name__},
                ) as keyword_span:
                    keyword_kwargs: dict[str, Any] = {
                        "top_k": keyword_k,
                        "filters": filter_map,
                        "source_id": resolved_source,
                    }
                    if effective_principals is not None and keyword_supports_principals:
                        keyword_kwargs["principals"] = effective_principals
                    keyword_hits = self._filter_acl_hits(
                        self.index.keyword_search(query_text, **keyword_kwargs),
                        effective_principals,
                    )
                    keyword_span.set_output(
                        {
                            "count": len(keyword_hits),
                            "hits": [_hit_preview(h) for h in keyword_hits[:10]],
                        }
                    )
                hits = reciprocal_rank_fusion(dense, keyword_hits)
            else:
                hits = dense
                if min_score is not None:
                    hits = [hit for hit in hits if hit.score >= min_score]
            if max_per_document is not None:
                hits = apply_max_per_document(hits, max_per_document)
            if mmr is not None and hits:
                vectors = self._embedder.embed_documents([hit.text for hit in hits])
                hits = mmr_select(
                    vector,
                    hits,
                    vectors,
                    limit=top_k,
                    lambda_=mmr.lambda_,
                )
            if rerank is not None and hits:
                with span(
                    "knowledge.rerank",
                    kind="retriever",
                    input={"query": query_text[:200], "candidates": len(hits)},
                    metadata={"rerank": True},
                ) as rerank_span:
                    reranked = list(rerank(query_text, hits))
                    hits = [
                        hit.model_copy(
                            update={"rerank_rank": rank, "score_kind": "rerank"}
                        )
                        for rank, hit in enumerate(reranked[:top_k], start=1)
                    ]
                    rerank_span.set_output(
                        {"count": len(hits), "hits": [_hit_preview(h) for h in hits]}
                    )
            else:
                hits = hits[:top_k]
            if self._search_hits is not None:
                self._search_hits.inc(amount=float(len(hits)))
            active.set_output(
                {
                    "hits": len(hits),
                    "results": [_hit_preview(hit) for hit in hits],
                }
            )
            return hits

    query = search

    async def asearch(self, text: str, **kwargs: Any) -> list[SearchHit]:
        """Async wrapper around :meth:`search` (runs in a worker thread)."""
        return await asyncio.to_thread(self.search, text, **kwargs)

    async def aingest(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> IngestReport:
        """Async-native ingestion (awaits embeddings/index/archive without blocking)."""
        return await self._aingest_documents(documents, **kwargs)

    # ------------------------------------------------------------- integration
    def delete_source(self, source_id: str | None = None) -> int:
        source = self._resolve_source(source_id)
        deleted = self.index.delete_source(source)
        deleter = getattr(self.index, "delete_metadata", None)
        if callable(deleter):
            deleter([f"source_meta:{source}"])
        return deleted

    def count(self) -> int:
        return self.index.count()

    def as_tool(
        self,
        *,
        name: str = "search_knowledge",
        description: str | None = None,
        top_k: int = 5,
        hybrid: bool = True,
        filters: Mapping[str, Any] | None = None,
        max_chars: int = 4000,
        principals: Sequence[str] | None = None,
    ) -> TypedTool:
        """Return a ``@typed_tool`` LangChain tool over this knowledge base."""
        from ..tools import typed_tool

        kb = self
        description_text = description or (
            "Search the knowledge base and return relevant passages with sources."
        )

        def search_knowledge(query: str) -> str:
            """Search the knowledge base and return relevant passages with sources."""
            hits = kb.search(
                query,
                top_k=top_k,
                hybrid=hybrid,
                filters=filters,
                principals=principals,
            )
            return format_context(hits, max_chars=max_chars) or (
                "No relevant knowledge found."
            )

        return typed_tool(name=name, description=description_text)(search_knowledge)

    async def aclose(self) -> None:
        close = getattr(self.index, "close", None)
        if callable(close):
            await asyncio.to_thread(close)

    def close(self) -> None:
        close = getattr(self.index, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> KnowledgeBase:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def query(
    target: KnowledgeBase | Indexer,
    text: str,
    *,
    embedder: Embedder | Embeddings | None = None,
    **kwargs: Any,
) -> list[SearchHit]:
    """Query a :class:`KnowledgeBase` or a bare :class:`Indexer`."""
    if isinstance(target, KnowledgeBase):
        return target.search(text, **kwargs)
    if embedder is None:
        raise ConfigError("embedder= is required when querying a bare Indexer")
    return KnowledgeBase(target, embedder).search(text, **kwargs)


__all__ = ["KnowledgeBase", "RerankFn", "format_context", "query"]
