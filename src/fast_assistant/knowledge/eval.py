"""Deterministic retrieval evaluation: recall@k, precision@k, MRR, nDCG@k."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .base import KnowledgeBase
from .errors import ConfigError
from .models import SearchHit


@dataclass(frozen=True)
class RetrievalCase:
    """One query and the relevant document/chunk identifiers."""

    query: str
    relevant: Sequence[str]
    name: str = ""


@dataclass(frozen=True)
class RetrievalCaseResult:
    """Metrics for one retrieval case."""

    name: str
    query: str
    relevant: tuple[str, ...]
    retrieved: tuple[str, ...]
    recall: float
    precision: float
    mrr: float
    ndcg: float
    hit_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "query": self.query,
            "relevant": list(self.relevant),
            "retrieved": list(self.retrieved),
            "recall": self.recall,
            "precision": self.precision,
            "mrr": self.mrr,
            "ndcg": self.ndcg,
            "hit_rate": self.hit_rate,
        }


@dataclass(frozen=True)
class RetrievalReport:
    """Aggregate retrieval metrics and per-case detail."""

    k: int
    recall: float
    precision: float
    mrr: float
    ndcg: float
    hit_rate: float
    cases: tuple[RetrievalCaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "metrics": {
                "recall": self.recall,
                "precision": self.precision,
                "mrr": self.mrr,
                "ndcg": self.ndcg,
                "hit_rate": self.hit_rate,
            },
            "cases": [case.to_dict() for case in self.cases],
        }

    def render(self) -> str:
        lines = [
            f"retrieval · k={self.k}",
            f"hit_rate={self.hit_rate:.3f}  recall={self.recall:.3f}  "
            f"precision={self.precision:.3f}  mrr={self.mrr:.3f}  "
            f"ndcg={self.ndcg:.3f}",
        ]
        for case in self.cases:
            lines.append(
                f"- {case.name}: recall={case.recall:.2f} "
                f"mrr={case.mrr:.2f} ndcg={case.ndcg:.2f} "
                f"(got {list(case.retrieved)})"
            )
        return "\n".join(lines)


def document_key(hit: SearchHit) -> str:
    """Relevance unit: document id from metadata, falling back to source URI."""
    for name in ("document_id", "documentId"):
        value = hit.metadata.get(name)
        if value:
            return str(value)
    return hit.source_uri


def chunk_key(hit: SearchHit) -> str:
    """Relevance unit: stable chunk id."""
    return hit.chunk_id


def retrieval_metrics(
    relevant: Sequence[str], retrieved: Sequence[str], *, k: int
) -> dict[str, float]:
    """Validate inputs and compute ranking metrics."""
    if k < 1:
        raise ConfigError("k must be >= 1")
    relevant_ids = set(str(item) for item in relevant)
    ranked = list(dict.fromkeys(str(item) for item in retrieved))[:k]
    if not relevant_ids:
        return {
            "recall": 0.0,
            "precision": 0.0,
            "mrr": 0.0,
            "ndcg": 0.0,
            "hit_rate": 0.0,
        }
    matches = [item in relevant_ids for item in ranked]
    relevant_hits = sum(1 for match in matches if match)
    recall = relevant_hits / len(relevant_ids)
    precision = relevant_hits / k
    mrr = 0.0
    for rank, match in enumerate(matches, start=1):
        if match:
            mrr = 1.0 / rank
            break
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, match in enumerate(matches, start=1)
        if match
    )
    ideal_matches = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_matches + 1))
    ndcg = dcg / idcg if idcg else 0.0
    return {
        "recall": recall,
        "precision": precision,
        "mrr": mrr,
        "ndcg": ndcg,
        "hit_rate": 1.0 if relevant_hits else 0.0,
    }


def evaluate_retrieval(
    cases: Sequence[RetrievalCase],
    retrieve: Callable[[str, int], Sequence[SearchHit]],
    *,
    k: int = 5,
    key: Callable[[SearchHit], str] = document_key,
) -> RetrievalReport:
    """Run every case through ``retrieve(query, limit)`` and score it."""
    if k < 1:
        raise ConfigError("k must be >= 1")
    if not cases:
        raise ConfigError("at least one RetrievalCase is required")
    results: list[RetrievalCaseResult] = []
    for index, case in enumerate(cases, start=1):
        hits = list(retrieve(case.query, k))
        retrieved = tuple(key(hit) for hit in hits)
        metrics = retrieval_metrics(case.relevant, retrieved, k=k)
        results.append(
            RetrievalCaseResult(
                name=case.name or f"case-{index}",
                query=case.query,
                relevant=tuple(str(item) for item in case.relevant),
                retrieved=retrieved,
                recall=metrics["recall"],
                precision=metrics["precision"],
                mrr=metrics["mrr"],
                ndcg=metrics["ndcg"],
                hit_rate=metrics["hit_rate"],
            )
        )
    count = float(len(results))
    return RetrievalReport(
        k=k,
        recall=sum(item.recall for item in results) / count,
        precision=sum(item.precision for item in results) / count,
        mrr=sum(item.mrr for item in results) / count,
        ndcg=sum(item.ndcg for item in results) / count,
        hit_rate=sum(item.hit_rate for item in results) / count,
        cases=tuple(results),
    )


def evaluate_kb(
    knowledge: KnowledgeBase,
    cases: Sequence[RetrievalCase],
    *,
    k: int = 5,
    key: Callable[[SearchHit], str] = document_key,
    **search_kwargs: Any,
) -> RetrievalReport:
    """Evaluate :meth:`KnowledgeBase.search` on retrieval cases."""

    def retrieve(query: str, limit: int) -> Sequence[SearchHit]:
        return knowledge.search(query, top_k=limit, **search_kwargs)

    return evaluate_retrieval(cases, retrieve, k=k, key=key)


__all__ = [
    "RetrievalCase",
    "RetrievalCaseResult",
    "RetrievalReport",
    "chunk_key",
    "document_key",
    "evaluate_kb",
    "evaluate_retrieval",
    "retrieval_metrics",
]
