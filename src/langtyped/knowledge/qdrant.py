"""Qdrant vector index speaking the Qdrant REST API (optional ``knowledge`` extra).

Implements the synchronous :class:`~langtyped.knowledge.index.Indexer` contract,
so it plugs directly into :class:`~langtyped.knowledge.KnowledgeBase`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ._util import matches_filters, tokenize
from .errors import ConfigError, KnowledgeIndexError
from .index import (
    MemoryIndex,
    PostgresKnowledgeState,
    SqliteIndex,
    _validate_vector,
    bm25_scores,
)
from .models import Chunk, SearchHit, SyncJob, chunk_point_id

_logger = logging.getLogger(__name__)

_SCROLL_LIMIT = 100
_UPSERT_BATCH_SIZE = 100
_KEYWORD_CANDIDATE_FACTOR = 20
_KEYWORD_CANDIDATE_CAP = 500

_PAYLOAD_TEXT = "__text"
_PAYLOAD_URI = "__uri"
_PAYLOAD_SOURCE = "__source"
_PAYLOAD_HASH = "__hash"
_PAYLOAD_DOCUMENT_ID = "__document_id"
_PAYLOAD_ACL = "__acl"
_PAYLOAD_SCHEMA = "__schema"
_PAYLOAD_SCHEMA_VERSION = 1
_SYSTEM_PREFIX = "__"


def _is_system_key(key: str) -> bool:
    return key.startswith(_SYSTEM_PREFIX)


def _vector_size(info: Mapping[str, Any]) -> int | None:
    config = info.get("config")
    if not isinstance(config, Mapping):
        return None
    params = config.get("params")
    if not isinstance(params, Mapping):
        return None
    vectors = params.get("vectors")
    if isinstance(vectors, Mapping):
        size = vectors.get("size")
        try:
            return int(size) if size is not None else None
        except (TypeError, ValueError):
            return None
    if isinstance(vectors, Sequence) and vectors and isinstance(vectors[0], Mapping):
        size = vectors[0].get("size")
        try:
            return int(size) if size is not None else None
        except (TypeError, ValueError):
            return None
    return None


class QdrantIndex:
    """Qdrant-backed index with dense and BM25-style keyword search."""

    backend = "qdrant"

    def __init__(
        self,
        url: str,
        collection: str,
        *,
        dimensions: int | None = None,
        api_token: str | None = None,
        api_token_env: str | None = None,
        retries: int = 3,
        retry_backoff: float = 1.0,
        verify: bool | str = True,
        timeout: float = 30.0,
        proxy: str | None = None,
        transport: Any | None = None,
        state_index: Any | None = None,
        state_path: str | Path = ":memory:",
    ) -> None:
        if not url.strip():
            raise ConfigError("QdrantIndex url must not be empty")
        if not collection.strip():
            raise ConfigError("QdrantIndex collection must not be empty")
        if dimensions is not None and dimensions < 1:
            raise ConfigError("dimensions must be >= 1")
        if retries < 1:
            raise ConfigError("retries must be >= 1")
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ConfigError(
                "QdrantIndex requires optional dependency 'httpx'; install "
                "with: pip install 'langtyped[knowledge]'"
            ) from exc
        import os

        self._httpx = httpx
        token = api_token or (os.getenv(api_token_env) if api_token_env else None)
        self.url = url.rstrip("/")
        self.collection = collection
        self._dimensions = dimensions
        self.retries = retries
        self.retry_backoff = retry_backoff
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if token:
            headers["api-key"] = token
        kwargs: dict[str, Any] = {
            "base_url": self.url,
            "headers": headers,
            "timeout": timeout,
            "verify": verify,
            "follow_redirects": True,
        }
        if proxy:
            kwargs["proxy"] = proxy
        if transport is not None:
            kwargs["transport"] = transport
        self.client = httpx.Client(**kwargs)
        self._collection_ready = False
        self._text_index_ready = False
        if state_index is None:
            target = str(state_path)
            if target.startswith(("postgresql://", "postgres://")):
                state_index = PostgresKnowledgeState(target)
            elif target == ":memory:":
                state_index = MemoryIndex()
            else:
                state_index = SqliteIndex(state_path)
        self.state = state_index

    @property
    def dimensions(self) -> int | None:
        return self._dimensions

    # ------------------------------------------------------------- transport
    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        allow_404: bool = False,
    ) -> dict[str, Any] | None:
        last_error: BaseException | None = None
        for attempt in range(1, self.retries + 1):
            try:
                response = self.client.request(
                    method, path, json=payload, params=params
                )
            except self._httpx.HTTPError as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise KnowledgeIndexError(f"Qdrant request failed: {exc}") from exc
            if allow_404 and response.status_code == 404:
                return None
            if response.status_code >= 400:
                if (
                    response.status_code in (408, 429) or response.status_code >= 500
                ) and attempt < self.retries:
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise KnowledgeIndexError(
                    f"Qdrant {method} {path} returned HTTP "
                    f"{response.status_code}: {response.text[:300]}"
                )
            try:
                data = response.json()
            except ValueError as exc:
                raise KnowledgeIndexError(
                    f"Qdrant {method} {path} returned invalid JSON"
                ) from exc
            return data if isinstance(data, dict) else {"result": data}
        raise KnowledgeIndexError(f"Qdrant request failed: {last_error}")

    def _collection_path(self, suffix: str = "") -> str:
        return f"/collections/{quote(self.collection, safe='')}{suffix}"

    def _ensure_collection(self, size: int) -> None:
        if size < 1:
            raise ConfigError("Qdrant vector must not be empty")
        if self._dimensions is not None and size != self._dimensions:
            raise ConfigError(
                f"qdrant index is {self._dimensions}-dimensional, but a "
                f"{size}-dimensional vector arrived"
            )
        if self._collection_ready:
            return
        info = self._request("GET", self._collection_path(), allow_404=True)
        if info is None:
            self._request(
                "PUT",
                self._collection_path(),
                payload={
                    "vectors": {"size": size, "distance": "Cosine"},
                },
            )
            self._dimensions = size
        else:
            result = info.get("result") if isinstance(info, Mapping) else None
            existing = _vector_size(result) if isinstance(result, Mapping) else None
            if existing is not None:
                if self._dimensions is not None and existing != self._dimensions:
                    raise ConfigError(
                        f"qdrant collection {self.collection!r} is "
                        f"{existing}-dimensional, configured {self._dimensions}"
                    )
                if self._dimensions is None:
                    self._dimensions = existing
            elif self._dimensions is None:
                self._dimensions = size
        self._collection_ready = True

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _validate_metadata(metadata: Mapping[str, Any]) -> None:
        reserved = sorted(key for key in metadata if _is_system_key(str(key)))
        if reserved:
            raise ConfigError(
                f"metadata keys starting with {_SYSTEM_PREFIX!r} are reserved "
                f"for the engine: {reserved}"
            )

    @staticmethod
    def _point(
        chunk: Chunk,
        vector: Sequence[float],
        source_id: str,
        document_hash: str,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            _PAYLOAD_TEXT: chunk.text,
            _PAYLOAD_URI: chunk.source_uri,
            _PAYLOAD_SOURCE: source_id,
            _PAYLOAD_HASH: document_hash,
            _PAYLOAD_DOCUMENT_ID: str(
                chunk.metadata.get("documentId")
                or chunk.metadata.get("document_id")
                or chunk.source_uri
            ),
            _PAYLOAD_SCHEMA: _PAYLOAD_SCHEMA_VERSION,
            **chunk.metadata,
        }
        acl = chunk.metadata.get("acl") or chunk.metadata.get("ACL")
        if acl:
            principals = [acl] if isinstance(acl, str) else list(acl)
            payload[_PAYLOAD_ACL] = [str(principal) for principal in principals]
        return {
            "id": str(chunk_point_id(chunk)),
            "vector": [float(value) for value in vector],
            "payload": payload,
        }

    @staticmethod
    def _acl_filter(principals: Sequence[str]) -> dict[str, Any]:
        return {
            "should": [
                {"is_empty": {"key": _PAYLOAD_ACL}},
                {
                    "key": _PAYLOAD_ACL,
                    "match": {"any": [str(item) for item in principals]},
                },
            ]
        }

    @staticmethod
    def _acl_allowed(
        payload: Mapping[str, Any], principals: Sequence[str] | None
    ) -> bool:
        if principals is None:
            return True
        acl_raw = payload.get(_PAYLOAD_ACL, payload.get("acl"))
        if not acl_raw:
            return True
        acl = [acl_raw] if isinstance(acl_raw, str) else list(acl_raw)
        allowed = {str(item) for item in principals}
        return bool({str(item) for item in acl} & allowed)

    def _must_filter(
        self,
        *,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        must: list[dict[str, Any]] = [
            {"key": str(key), "match": {"value": value}}
            for key, value in (filters or {}).items()
        ]
        if source_id is not None:
            must.append({"key": _PAYLOAD_SOURCE, "match": {"value": source_id}})
        if principals is not None:
            must.append(self._acl_filter(principals))
        return must

    def _scroll_all(self) -> list[dict[str, Any]]:
        points: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            scroll: dict[str, Any] = {"limit": 500, "with_payload": True}
            if offset is not None:
                scroll["offset"] = offset
            response = self._request(
                "POST",
                self._collection_path("/points/scroll"),
                payload=scroll,
                allow_404=True,
            )
            if response is None:
                return points
            result = response.get("result", {})
            if not isinstance(result, Mapping):
                break
            page_points = result.get("points", [])
            if isinstance(page_points, list):
                points.extend(item for item in page_points if isinstance(item, dict))
            offset = result.get("next_page_offset")
            if not offset or not page_points:
                break
        return points

    def _scroll_filtered(
        self,
        *,
        must: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        if not must:
            return self._scroll_all()
        points: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            scroll: dict[str, Any] = {
                "filter": {"must": list(must)},
                "limit": _SCROLL_LIMIT,
                "with_payload": True,
            }
            if offset is not None:
                scroll["offset"] = offset
            response = self._request(
                "POST",
                self._collection_path("/points/scroll"),
                payload=scroll,
                allow_404=True,
            )
            if response is None:
                return points
            result = response.get("result", {})
            if not isinstance(result, Mapping):
                break
            page_points = result.get("points", [])
            if isinstance(page_points, list):
                points.extend(item for item in page_points if isinstance(item, dict))
            offset = result.get("next_page_offset")
            if not offset or not page_points:
                break
        return points

    def _ensure_text_index(self) -> bool:
        if self._text_index_ready:
            return True
        try:
            response = self._request(
                "PUT",
                self._collection_path("/index"),
                payload={
                    "field_name": _PAYLOAD_TEXT,
                    "field_schema": {"type": "text", "tokenizer": "word"},
                },
                allow_404=True,
            )
        except KnowledgeIndexError:
            _logger.debug("Qdrant text index creation failed", exc_info=True)
            return False
        if response is None:
            return False
        self._text_index_ready = True
        return True

    def _keyword_candidates(
        self,
        query_tokens: Sequence[str],
        *,
        must: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]] | None:
        if not self._ensure_text_index():
            return None
        filter_payload: dict[str, Any] = {
            "should": [
                {"key": _PAYLOAD_TEXT, "match": {"text": token}}
                for token in dict.fromkeys(query_tokens)
            ]
        }
        if must:
            filter_payload["must"] = list(must)
        limit = min(
            max(len(query_tokens) * 100, 50),
            _KEYWORD_CANDIDATE_CAP,
        )
        try:
            response = self._request(
                "POST",
                self._collection_path("/points/scroll"),
                payload={
                    "filter": filter_payload,
                    "limit": limit,
                    "with_payload": True,
                },
                allow_404=True,
            )
        except KnowledgeIndexError:
            _logger.debug("Qdrant keyword candidate scroll failed", exc_info=True)
            return None
        if response is None:
            return None
        result = response.get("result")
        if not isinstance(result, Mapping):
            return None
        points = result.get("points", [])
        if not isinstance(points, list):
            return None
        return [item for item in points if isinstance(item, dict)]

    def _state_call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        method = getattr(self.state, name, None)
        if callable(method):
            return method(*args, **kwargs)
        return None

    # ------------------------------------------------------------- sidecar state
    def metadata(self) -> dict[str, str]:
        value = self._state_call("metadata")
        return dict(value) if isinstance(value, Mapping) else {}

    def set_metadata(self, values: Mapping[str, str]) -> None:
        self._state_call("set_metadata", values)

    def delete_metadata(self, keys: Sequence[str]) -> None:
        self._state_call("delete_metadata", keys)

    def listing_fingerprints(self, source_id: str) -> dict[str, str]:
        value = self._state_call("listing_fingerprints", source_id)
        return dict(value) if isinstance(value, Mapping) else {}

    def set_listing_fingerprints(
        self, source_id: str, fingerprints: Mapping[str, str]
    ) -> None:
        self._state_call("set_listing_fingerprints", source_id, fingerprints)

    def record_job(self, job: SyncJob) -> None:
        self._state_call("record_job", job)

    def list_jobs(
        self, source_id: str | None = None, *, limit: int = 50
    ) -> list[SyncJob]:
        value = self._state_call("list_jobs", source_id, limit=limit)
        return list(value) if value is not None else []

    def reset(self) -> None:
        self._request("DELETE", self._collection_path(), allow_404=True)
        self._collection_ready = False
        self._text_index_ready = False
        self._state_call("reset")

    def _scroll_source(self, source_id: str) -> list[dict[str, Any]]:
        points: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            scroll: dict[str, Any] = {
                "filter": {
                    "must": [{"key": _PAYLOAD_SOURCE, "match": {"value": source_id}}]
                },
                "limit": _SCROLL_LIMIT,
                "with_payload": True,
            }
            if offset is not None:
                scroll["offset"] = offset
            response = self._request(
                "POST",
                self._collection_path("/points/scroll"),
                payload=scroll,
                allow_404=True,
            )
            if response is None:
                return points
            result = response.get("result", {})
            if not isinstance(result, Mapping):
                break
            page_points = result.get("points", [])
            if isinstance(page_points, list):
                points.extend(item for item in page_points if isinstance(item, dict))
            offset = result.get("next_page_offset")
            if not offset or not page_points:
                break
        return points

    def _delete_ids(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        self._request(
            "POST",
            self._collection_path("/points/delete"),
            payload={"points": list(ids)},
        )

    def _point_to_hit(
        self,
        point: Mapping[str, Any],
        *,
        score: float,
        rank: int,
        score_kind: str,
    ) -> SearchHit:
        payload = point.get("payload")
        payload = payload if isinstance(payload, Mapping) else {}
        metadata = {
            str(key): value
            for key, value in payload.items()
            if not _is_system_key(str(key))
        }
        return SearchHit(
            text=str(payload.get(_PAYLOAD_TEXT, "")),
            source_uri=str(payload.get(_PAYLOAD_URI, "")),
            metadata=metadata,
            score=float(score),
            dense_rank=rank if score_kind == "dense" else None,
            keyword_rank=rank if score_kind == "keyword" else None,
            score_kind="dense" if score_kind == "dense" else "keyword",
        )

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
        if not items:
            return
        for chunk, _vector, _hash in items:
            self._validate_metadata(chunk.metadata)
        expected = self._dimensions or len(items[0][1])
        self._ensure_collection(expected)
        points: list[dict[str, Any]] = []
        for chunk, vector, document_hash in items:
            values = _validate_vector(
                vector, dimensions=self._dimensions, backend="qdrant"
            )
            points.append(self._point(chunk, values, source_id, document_hash))
        for start in range(0, len(points), _UPSERT_BATCH_SIZE):
            batch = points[start : start + _UPSERT_BATCH_SIZE]
            self._request(
                "PUT",
                self._collection_path("/points"),
                payload={"points": batch},
                params={"wait": "true"},
            )

    def reconcile(self, source_id: str, current: Mapping[str, str]) -> int:
        stale: list[str] = []
        for point in self._scroll_source(source_id):
            payload = point.get("payload")
            if not isinstance(payload, Mapping):
                continue
            uri = payload.get(_PAYLOAD_URI)
            document_hash = payload.get(_PAYLOAD_HASH)
            if (uri not in current or current[str(uri)] != document_hash) and point.get(
                "id"
            ) is not None:
                stale.append(str(point["id"]))
        self._delete_ids(stale)
        return len(stale)

    def delete_source(self, source_id: str) -> int:
        points = self._scroll_source(source_id)
        ids = [str(point["id"]) for point in points if point.get("id") is not None]
        self._delete_ids(ids)
        state_delete = getattr(self.state, "delete_source", None)
        if callable(state_delete):
            state_delete(source_id)
        else:
            self.set_listing_fingerprints(source_id, {})
        return len(ids)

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
        values = [float(value) for value in vector]
        if not values:
            raise ConfigError("qdrant vector must not be empty")
        if self._dimensions is None:
            info = self._request("GET", self._collection_path(), allow_404=True)
            if info is not None:
                result = info.get("result")
                if isinstance(result, Mapping):
                    size = _vector_size(result)
                    if size is not None:
                        self._dimensions = size
        if self._dimensions is not None and len(values) != self._dimensions:
            raise ConfigError(
                f"qdrant index is {self._dimensions}-dimensional, but a "
                f"{len(values)}-dimensional vector arrived"
            )
        must = self._must_filter(
            filters=filters, source_id=source_id, principals=principals
        )
        payload: dict[str, Any] = {
            "vector": values,
            "limit": top_k,
            "with_payload": True,
        }
        if must:
            payload["filter"] = {"must": must}
        response = self._request(
            "POST",
            self._collection_path("/points/search"),
            payload=payload,
            allow_404=True,
        )
        if response is None:
            return []
        raw_result = response.get("result", [])
        if not isinstance(raw_result, list):
            return []
        hits: list[SearchHit] = []
        for item in raw_result:
            if not isinstance(item, Mapping):
                continue
            point_payload = item.get("payload")
            point_payload = point_payload if isinstance(point_payload, Mapping) else {}
            metadata = {
                str(key): value
                for key, value in point_payload.items()
                if not _is_system_key(str(key))
            }
            if not matches_filters(metadata, filters):
                continue
            if (
                source_id is not None
                and point_payload.get(_PAYLOAD_SOURCE) != source_id
            ):
                continue
            if not self._acl_allowed(point_payload, principals):
                continue
            hits.append(
                self._point_to_hit(
                    item,
                    score=float(item.get("score", 0.0)),
                    rank=len(hits) + 1,
                    score_kind="dense",
                )
            )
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
        if top_k < 1:
            raise ConfigError("top_k must be >= 1")
        query_tokens = tokenize(text)
        if not query_tokens:
            return []
        must = self._must_filter(
            filters=filters, source_id=source_id, principals=principals
        )
        candidates = self._keyword_candidates(query_tokens, must=must)
        # Older servers/mocks without a text index use a bounded fallback scroll.
        points = self._scroll_filtered(must=must) if candidates is None else candidates
        filtered_points: list[dict[str, Any]] = []
        for point in points:
            payload = point.get("payload")
            payload = payload if isinstance(payload, Mapping) else {}
            metadata = {
                str(key): value
                for key, value in payload.items()
                if not _is_system_key(str(key))
            }
            if not matches_filters(metadata, filters):
                continue
            if source_id is not None and payload.get(_PAYLOAD_SOURCE) != source_id:
                continue
            if not self._acl_allowed(payload, principals):
                continue
            filtered_points.append(point)
        if not filtered_points:
            return []
        documents = [
            tokenize(
                str(
                    (point.get("payload") or {}).get(_PAYLOAD_TEXT, "")
                    if isinstance(point.get("payload"), Mapping)
                    else ""
                )
            )
            for point in filtered_points
        ]
        scores = bm25_scores(query_tokens, documents)
        ranked = sorted(
            zip(filtered_points, scores, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [
            self._point_to_hit(
                point,
                score=float(score),
                rank=rank,
                score_kind="keyword",
            )
            for rank, (point, score) in enumerate(ranked[:top_k], start=1)
        ]

    def document_hashes(self, source_id: str) -> dict[str, str]:
        result: dict[str, str] = {}
        for point in self._scroll_source(source_id):
            payload = point.get("payload")
            if not isinstance(payload, Mapping):
                continue
            uri = payload.get(_PAYLOAD_URI)
            if uri is not None:
                result[str(uri)] = str(payload.get(_PAYLOAD_HASH, ""))
        return result

    def count(self) -> int:
        info = self._request("GET", self._collection_path(), allow_404=True)
        if info is not None:
            result = info.get("result")
            if isinstance(result, Mapping):
                points = result.get("points_count")
                if isinstance(points, (int, float)):
                    return int(points)
                vectors = result.get("vectors_count")
                if isinstance(vectors, (int, float)):
                    return int(vectors)
        total = 0
        offset: Any = None
        while True:
            scroll: dict[str, Any] = {"limit": 500, "with_payload": False}
            if offset is not None:
                scroll["offset"] = offset
            response = self._request(
                "POST",
                self._collection_path("/points/scroll"),
                payload=scroll,
                allow_404=True,
            )
            if response is None:
                return total
            result = response.get("result", {})
            if not isinstance(result, Mapping):
                break
            points = result.get("points", [])
            total += len(points) if isinstance(points, list) else 0
            offset = result.get("next_page_offset")
            if not offset or not points:
                break
        return total

    def point_ids(self, source_id: str | None = None) -> list[str]:
        if source_id is None:
            return []
        return [
            str(point["id"])
            for point in self._scroll_source(source_id)
            if point.get("id") is not None
        ]

    def source_ids(self) -> list[str]:
        names = set(self.source_counts())
        state_sources = self._state_call("source_ids")
        if isinstance(state_sources, list):
            names.update(str(item) for item in state_sources)
        return sorted(names)

    def source_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for point in self._scroll_all():
            payload = point.get("payload")
            if not isinstance(payload, Mapping):
                continue
            source = payload.get(_PAYLOAD_SOURCE)
            if source:
                name = str(source)
                counts[name] = counts.get(name, 0) + 1
        return counts

    # Async compatibility wrappers (run the sync REST client in a thread).
    async def aupsert(
        self,
        chunk: Chunk,
        vector: Sequence[float],
        *,
        source_id: str,
        document_hash: str,
    ) -> None:
        await asyncio.to_thread(
            self.upsert,
            chunk,
            vector,
            source_id=source_id,
            document_hash=document_hash,
        )

    async def aupsert_batch(
        self,
        items: Sequence[tuple[Chunk, Sequence[float], str]],
        *,
        source_id: str,
    ) -> None:
        await asyncio.to_thread(self.upsert_batch, items, source_id=source_id)

    async def areconcile(self, source_id: str, current: Mapping[str, str]) -> int:
        return await asyncio.to_thread(self.reconcile, source_id, current)

    async def asearch(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        return await asyncio.to_thread(
            self.search,
            vector,
            top_k=top_k,
            filters=filters,
            source_id=source_id,
            principals=principals,
        )

    async def akeyword_search(
        self,
        text: str,
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        return await asyncio.to_thread(
            self.keyword_search,
            text,
            top_k=top_k,
            filters=filters,
            source_id=source_id,
            principals=principals,
        )

    async def adelete_source(self, source_id: str) -> int:
        return await asyncio.to_thread(self.delete_source, source_id)

    async def adocument_hashes(self, source_id: str) -> dict[str, str]:
        return await asyncio.to_thread(self.document_hashes, source_id)

    async def acount(self) -> int:
        return await asyncio.to_thread(self.count)

    def close(self) -> None:
        self.client.close()
        closer = getattr(self.state, "close", None)
        if callable(closer):
            closer()

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def __enter__(self) -> QdrantIndex:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = ["QdrantIndex"]
