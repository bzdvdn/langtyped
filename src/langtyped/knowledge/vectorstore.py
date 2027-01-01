"""Adapter exposing any LangChain ``VectorStore`` as a langtyped index."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.documents import Document as LangChainDocument

from ._util import acl_allows, matches_filters
from .errors import ConfigError
from .index import Indexer, MemoryIndex, SqliteIndex
from .models import Chunk, SearchHit, SyncJob, chunk_point_id

_SOURCE_KEY = "_langtyped_source_id"
_URI_KEY = "_langtyped_uri"


class LangChainVectorStoreIndex:
    """Use a LangChain ``VectorStore`` (Qdrant/Chroma/PGVector/InMemory/...).

    Vector storage and similarity search are delegated to the provider's
    LangChain integration; a sidecar :class:`SqliteIndex` (or injected
    ``state_index``) keeps document hashes, listing fingerprints, metadata and
    a local BM25 keyword index for hybrid retrieval. Chunk metadata is stored
    in vector payloads, so filters work across providers without translating
    provider-specific filter syntax.

    Some vector stores return distances instead of similarities from
    ``similarity_search_with_score_by_vector``; pass ``score_transform=``
    (e.g. ``lambda distance: 1.0 - distance``) when needed. Stores without a
    score-by-vector method fall back to rank-based scores.
    """

    backend = "langchain"

    def __init__(
        self,
        vectorstore: Any,
        *,
        state_path: str | Path = ":memory:",
        state_index: Indexer | None = None,
        candidate_k: int | None = None,
        score_transform: Callable[[float], float] | None = None,
    ) -> None:
        if state_index is None:
            state_index = (
                MemoryIndex()
                if str(state_path) == ":memory:"
                else SqliteIndex(state_path)
            )
        if candidate_k is not None and candidate_k < 1:
            raise ConfigError("candidate_k must be >= 1")
        self.vectorstore = vectorstore
        self.state = state_index
        self.candidate_k = candidate_k
        self.score_transform = score_transform

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        closer = getattr(self.state, "close", None)
        if callable(closer):
            closer()

    def __enter__(self) -> LangChainVectorStoreIndex:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _document(chunk: Chunk, source_id: str) -> LangChainDocument:
        metadata = {
            **chunk.metadata,
            _SOURCE_KEY: source_id,
            _URI_KEY: chunk.source_uri,
        }
        return LangChainDocument(
            id=chunk_point_id(chunk),
            page_content=chunk.text,
            metadata=metadata,
        )

    def _delete_ids(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        delete = getattr(self.vectorstore, "delete", None)
        if not callable(delete):
            return
        try:
            delete(ids=list(ids))
        except NotImplementedError:
            return

    def _add_documents(
        self, documents: Sequence[LangChainDocument], ids: Sequence[str]
    ) -> None:
        if not documents:
            return
        try:
            self.vectorstore.add_documents(list(documents), ids=list(ids))
        except TypeError:
            self.vectorstore.add_documents(list(documents))

    def _similarity_search(
        self, vector: Sequence[float], k: int
    ) -> list[tuple[Any, float]]:
        values = [float(value) for value in vector]
        by_vector = getattr(
            self.vectorstore, "similarity_search_with_score_by_vector", None
        )
        if callable(by_vector):
            raw: Any = by_vector(values, k=k)
            return [(item[0], float(item[1])) for item in raw]
        search = getattr(self.vectorstore, "similarity_search_by_vector", None)
        if not callable(search):
            raise ConfigError(
                "vectorstore must implement similarity_search_with_score_by_vector "
                "or similarity_search_by_vector"
            )
        documents_raw: Any = search(values, k=k)
        documents = list(documents_raw)
        return [
            (document, 1.0 / float(rank))
            for rank, document in enumerate(documents, start=1)
        ]

    # ---------------------------------------------------------------- writes
    def upsert(
        self,
        chunk: Chunk,
        vector: Sequence[float],
        *,
        source_id: str,
        document_hash: str,
    ) -> None:
        self.upsert_batch([(chunk, vector, document_hash)], source_id=source_id)

    def upsert_batch(
        self,
        items: Sequence[tuple[Chunk, Sequence[float], str]],
        *,
        source_id: str,
    ) -> None:
        if not source_id:
            raise ConfigError("source_id must not be empty")
        ids = [chunk_point_id(chunk) for chunk, _vector, _hash in items]
        documents = [
            self._document(chunk, source_id) for chunk, _vector, _hash in items
        ]
        self._delete_ids(ids)
        self._add_documents(documents, ids)
        self.state.upsert_batch(items, source_id=source_id)

    def reconcile(self, source_id: str, current: Mapping[str, str]) -> int:
        records_fn = getattr(self.state, "point_records", None)
        if callable(records_fn):
            records_raw: Any = records_fn(source_id)
            records = list(records_raw)
            stale = [
                point_id
                for point_id, uri, document_hash in records
                if uri not in current or current[uri] != document_hash
            ]
            self._delete_ids(stale)
        return self.state.reconcile(source_id, current)

    def delete_source(self, source_id: str) -> int:
        ids_fn = getattr(self.state, "point_ids", None)
        if callable(ids_fn):
            ids_raw: Any = ids_fn(source_id)
            self._delete_ids(list(ids_raw))
        return self.state.delete_source(source_id)

    # --------------------------------------------------------------- queries
    def search(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        if top_k < 1:
            raise ConfigError("top_k must be >= 1")
        candidate_k = self.candidate_k or max(top_k * 4, top_k + 16)
        results = self._similarity_search(vector, k=candidate_k)
        hits: list[SearchHit] = []
        for document, raw_score in results:
            metadata = dict(getattr(document, "metadata", {}) or {})
            doc_source = str(metadata.pop(_SOURCE_KEY, "") or "")
            uri = str(
                metadata.pop(_URI_KEY, "")
                or metadata.get("source_uri")
                or getattr(document, "id", "")
                or ""
            )
            if source_id is not None and doc_source != source_id:
                continue
            if not matches_filters(metadata, filters):
                continue
            if not acl_allows(metadata, principals):
                continue
            score = (
                self.score_transform(raw_score)
                if self.score_transform is not None
                else raw_score
            )
            hits.append(
                SearchHit(
                    text=str(getattr(document, "page_content", "")),
                    source_uri=uri,
                    metadata=metadata,
                    score=float(score),
                    dense_rank=len(hits) + 1,
                    score_kind="dense",
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def keyword_search(
        self,
        text: str,
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        keyword = getattr(self.state, "keyword_search", None)
        if not callable(keyword):
            return []
        hits: Any = keyword(
            text,
            top_k=top_k,
            filters=filters,
            source_id=source_id,
            principals=principals,
        )
        return list(hits)

    # ------------------------------------------------------------- delegation
    def document_hashes(self, source_id: str) -> dict[str, str]:
        return self.state.document_hashes(source_id)

    def count(self) -> int:
        return self.state.count()

    def source_ids(self) -> list[str]:
        getter = getattr(self.state, "source_ids", None)
        if not callable(getter):
            return []
        raw: Any = getter()
        return list(raw)

    def source_counts(self) -> dict[str, int]:
        getter = getattr(self.state, "source_counts", None)
        if not callable(getter):
            return {}
        raw: Any = getter()
        return {str(key): int(value) for key, value in dict(raw).items()}

    def record_job(self, job: SyncJob) -> None:
        recorder = getattr(self.state, "record_job", None)
        if callable(recorder):
            recorder(job)

    def list_jobs(
        self, source_id: str | None = None, *, limit: int = 50
    ) -> list[SyncJob]:
        getter = getattr(self.state, "list_jobs", None)
        if not callable(getter):
            return []
        raw: Any = getter(source_id, limit=limit)
        return list(raw)

    def metadata(self) -> dict[str, str]:
        getter = getattr(self.state, "metadata", None)
        if not callable(getter):
            return {}
        raw: Any = getter()
        return {str(key): str(value) for key, value in dict(raw).items()}

    def set_metadata(self, values: Mapping[str, str]) -> None:
        setter = getattr(self.state, "set_metadata", None)
        if callable(setter):
            setter(values)

    def delete_metadata(self, keys: Sequence[str]) -> None:
        deleter = getattr(self.state, "delete_metadata", None)
        if callable(deleter):
            deleter(keys)

    def listing_fingerprints(self, source_id: str) -> dict[str, str]:
        getter = getattr(self.state, "listing_fingerprints", None)
        if not callable(getter):
            return {}
        raw: Any = getter(source_id)
        return {str(key): str(value) for key, value in dict(raw).items()}

    def set_listing_fingerprints(
        self, source_id: str, fingerprints: Mapping[str, str]
    ) -> None:
        setter = getattr(self.state, "set_listing_fingerprints", None)
        if callable(setter):
            setter(source_id, fingerprints)

    def reset(self) -> None:
        ids_fn = getattr(self.state, "point_ids", None)
        if callable(ids_fn):
            ids_raw: Any = ids_fn()
            self._delete_ids(list(ids_raw))
        reset = getattr(self.state, "reset", None)
        if callable(reset):
            reset()


__all__ = ["LangChainVectorStoreIndex"]
