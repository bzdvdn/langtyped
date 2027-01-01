"""Retrieval helpers: cosine similarity, RRF hybrid fusion, MMR diversity."""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document as LangChainDocument

from .errors import ConfigError
from .models import SearchHit


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity clamped to ``[-1, 1]``; mismatched sizes raise."""
    if len(left) != len(right):
        raise ConfigError("vectors must have the same dimensions")
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right, strict=True):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    value = dot / math.sqrt(left_norm * right_norm)
    return max(-1.0, min(1.0, value))


def reciprocal_rank_fusion(
    *rankings: Sequence[SearchHit],
    k: int = 60,
) -> list[SearchHit]:
    """Merge ranked hit lists with reciprocal rank fusion (dense + keyword)."""
    if k < 1:
        raise ConfigError("RRF k must be >= 1")
    scores: dict[str, float] = {}
    representatives: dict[str, SearchHit] = {}
    order: list[str] = []
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = hit.chunk_id
            if key not in representatives:
                representatives[key] = hit
                scores[key] = 0.0
                order.append(key)
            else:
                previous = representatives[key]
                dense_rank = (
                    previous.dense_rank
                    if previous.dense_rank is not None
                    else hit.dense_rank
                )
                keyword_rank = (
                    previous.keyword_rank
                    if previous.keyword_rank is not None
                    else hit.keyword_rank
                )
                representatives[key] = previous.model_copy(
                    update={
                        "dense_rank": dense_rank,
                        "keyword_rank": keyword_rank,
                    }
                )
            scores[key] += 1.0 / (k + rank)
    ordered = sorted(order, key=lambda key: scores[key], reverse=True)
    return [
        representatives[key].model_copy(
            update={"score": scores[key], "score_kind": "rrf"}
        )
        for key in ordered
    ]


@dataclass(frozen=True)
class MMR:
    """Maximal Marginal Relevance settings (1 = relevance, 0 = novelty)."""

    lambda_: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.lambda_ <= 1.0:
            raise ConfigError("MMR.lambda_ must be between 0 and 1")


def mmr_select(
    query_vector: Sequence[float],
    hits: Sequence[SearchHit],
    vectors: Sequence[Sequence[float]],
    *,
    limit: int,
    lambda_: float,
) -> list[SearchHit]:
    """Greedily select ``limit`` hits balancing relevance and novelty."""
    if limit < 1:
        raise ConfigError("MMR limit must be >= 1")
    if len(hits) != len(vectors):
        raise ConfigError("MMR needs one vector per candidate hit")
    if not 0.0 <= lambda_ <= 1.0:
        raise ConfigError("MMR.lambda_ must be between 0 and 1")
    if not hits:
        return []
    candidate_vectors = [list(vector) for vector in vectors]
    relevance = [
        cosine_similarity(query_vector, vector) for vector in candidate_vectors
    ]
    selected: list[int] = []
    remaining = list(range(len(hits)))
    while remaining and len(selected) < limit:
        if not selected:
            best = max(remaining, key=lambda index: relevance[index])
        else:
            best = max(
                remaining,
                key=lambda index: (
                    lambda_ * relevance[index]
                    - (1.0 - lambda_)
                    * max(
                        cosine_similarity(
                            candidate_vectors[index], candidate_vectors[chosen]
                        )
                        for chosen in selected
                    )
                ),
            )
        selected.append(best)
        remaining.remove(best)
    return [hits[index] for index in selected]


def document_key(hit: SearchHit) -> str:
    """Relevance unit used by MMR/max-per-document: document, not chunk."""
    for name in ("document_id", "documentId"):
        value = hit.metadata.get(name)
        if value:
            return str(value)
    return hit.source_uri


def max_per_document(
    hits: Sequence[SearchHit], max_per_document_limit: int
) -> list[SearchHit]:
    """Keep at most ``max_per_document_limit`` chunks per document."""
    if max_per_document_limit < 1:
        raise ConfigError("max_per_document must be >= 1")
    counts: dict[str, int] = {}
    kept: list[SearchHit] = []
    for hit in hits:
        key = document_key(hit)
        count = counts.get(key, 0)
        if count >= max_per_document_limit:
            continue
        counts[key] = count + 1
        kept.append(hit)
    return kept


class LangChainReranker:
    """Adapt a LangChain document compressor/reranker to ``rerank=``.

    Accepts any object implementing ``compress_documents(documents, query)``
    (for example a provider-backed reranker or ``CrossEncoderReranker``), or a
    plain ``callable(query, hits) -> hits``. Documents are converted to
    LangChain ``Document`` objects with stable ids and converted back to the
    original :class:`SearchHit` objects, preserving any ``relevance_score``
    metadata as the updated score.
    """

    def __init__(self, reranker: Any, *, top_k: int | None = None) -> None:
        if top_k is not None and top_k < 1:
            raise ConfigError("top_k must be >= 1")
        if not callable(reranker) and not callable(
            getattr(reranker, "compress_documents", None)
        ):
            raise ConfigError(
                "reranker must be callable or implement compress_documents()"
            )
        self.reranker = reranker
        self.top_k = top_k

    def _to_langchain(self, hit: SearchHit) -> LangChainDocument:
        metadata = {
            **hit.metadata,
            "source_uri": hit.source_uri,
            "chunk_id": hit.chunk_id,
        }
        return LangChainDocument(
            id=hit.chunk_id, page_content=hit.text, metadata=metadata
        )

    def _from_result(
        self,
        result: Any,
        *,
        by_id: dict[str, SearchHit],
        original: list[SearchHit],
    ) -> SearchHit:
        score: float | None = None
        document = result
        if isinstance(result, tuple):
            document = result[0]
            if len(result) > 1:
                try:
                    score = float(result[1])
                except (TypeError, ValueError):
                    score = None
        if isinstance(document, SearchHit):
            return document
        metadata = dict(getattr(document, "metadata", {}) or {})
        if score is None:
            raw_score = metadata.get("relevance_score", metadata.get("score"))
            if raw_score is not None:
                try:
                    score = float(raw_score)
                except (TypeError, ValueError):
                    score = None
        key = str(getattr(document, "id", "") or metadata.get("chunk_id") or "")
        hit = by_id.get(key)
        if hit is None:
            text = str(getattr(document, "page_content", ""))
            hit = next((item for item in original if item.text == text), None)
        if hit is None:
            return SearchHit(
                text=str(getattr(document, "page_content", "")),
                source_uri=str(metadata.get("source_uri") or ""),
                metadata={
                    key_name: value
                    for key_name, value in metadata.items()
                    if key_name not in {"source_uri", "chunk_id"}
                },
                score=score if score is not None else 0.0,
                score_kind="rerank",
            )
        return hit.model_copy(update={"score": score}) if score is not None else hit

    def __call__(self, query: str, hits: Sequence[SearchHit]) -> list[SearchHit]:
        items = list(hits)
        if not items:
            return []
        compress = getattr(self.reranker, "compress_documents", None)
        if callable(compress):
            documents = [self._to_langchain(hit) for hit in items]
            compressed: Any = compress(documents, query)
            if inspect.isawaitable(compressed):
                raise ConfigError(
                    "async rerankers are not supported by sync search(); "
                    "pass a sync callable or wrap it"
                )
            compressed_items: Any = compressed
            by_id = {hit.chunk_id: hit for hit in items}
            results = [
                self._from_result(item, by_id=by_id, original=items)
                for item in list(compressed_items)
            ]
        else:
            reranked: Any = self.reranker(query, items)
            if inspect.isawaitable(reranked):
                raise ConfigError(
                    "async rerankers are not supported by sync search(); "
                    "pass a sync callable or wrap it"
                )
            reranked_items: Any = reranked
            results = list(reranked_items)
        if self.top_k is not None:
            results = results[: self.top_k]
        return results


__all__ = [
    "LangChainReranker",
    "MMR",
    "cosine_similarity",
    "document_key",
    "max_per_document",
    "mmr_select",
    "reciprocal_rank_fusion",
]
