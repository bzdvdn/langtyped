"""Deterministic retrieval evaluation: recall@k, precision@k, MRR, nDCG@k."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ..evals.cases import EvalCase
from ..evals.judge import JudgeBudget, JudgeCache, llm_judge
from ..evals.metrics import MetricFn, MetricResult
from ..evals.report import EvalReport
from ..evals.runner import evaluate, evaluate_async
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


@dataclass(frozen=True)
class RagAnswer:
    """Answer plus the retrieved context used to generate it."""

    answer: str
    contexts: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    hits: tuple[SearchHit, ...] = ()


@dataclass(frozen=True)
class RagCase:
    """One end-to-end RAG evaluation example."""

    query: str
    expected: str = ""
    relevant: Sequence[str] = ()
    name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


_FAITHFULNESS_PROMPT = (
    "You are evaluating a RAG assistant. Judge whether the ANSWER is faithful "
    "to the CONTEXTS: every factual claim in the answer must be supported by "
    "the provided contexts, without invented facts. Return ONLY JSON: "
    '{"score": <0..1>, "passed": <true|false>, "reason": "<short>"}.\n\n'
)

_ANSWER_RELEVANCE_PROMPT = (
    "You are evaluating a RAG assistant. Judge whether the ANSWER directly "
    "and usefully answers the QUESTION. Return ONLY JSON: "
    '{"score": <0..1>, "passed": <true|false>, "reason": "<short>"}.\n\n'
)


def _coerce_rag_answer(value: Any, *, hits: Sequence[SearchHit] = ()) -> RagAnswer:
    hit_tuple = tuple(hits)
    fallback_contexts = tuple(hit.text for hit in hit_tuple)
    fallback_sources = tuple(hit.source_uri for hit in hit_tuple)
    if isinstance(value, RagAnswer):
        return replace(
            value,
            contexts=value.contexts or fallback_contexts,
            sources=value.sources or fallback_sources,
            hits=value.hits or hit_tuple,
        )
    if isinstance(value, str):
        return RagAnswer(
            answer=value,
            contexts=fallback_contexts,
            sources=fallback_sources,
            hits=hit_tuple,
        )
    if isinstance(value, Mapping):
        answer = value.get("answer", value.get("text", ""))
        contexts = value.get("contexts", value.get("context", fallback_contexts))
        contexts_tuple: tuple[str, ...]
        if isinstance(contexts, str):
            contexts_tuple = (contexts,)
        else:
            contexts_tuple = tuple(str(item) for item in contexts or ())
        sources = value.get("sources", fallback_sources)
        sources_tuple = tuple(str(item) for item in sources or ())
        raw_hits = value.get("hits")
        hits_tuple = tuple(raw_hits) if raw_hits is not None else hit_tuple
        return RagAnswer(
            answer=str(answer),
            contexts=contexts_tuple or fallback_contexts,
            sources=sources_tuple or fallback_sources,
            hits=hits_tuple,
        )
    answer_attr = getattr(value, "answer", None)
    if isinstance(answer_attr, str):
        return _coerce_rag_answer(
            {"answer": answer_attr, "contexts": getattr(value, "contexts", ())},
            hits=hit_tuple,
        )
    return RagAnswer(
        answer=str(value),
        contexts=fallback_contexts,
        sources=fallback_sources,
        hits=hit_tuple,
    )


def _case_query(case: EvalCase) -> str:
    payload = case.input
    if isinstance(payload, Mapping):
        query = payload.get("query") or payload.get("question") or payload.get("text")
        if query is not None:
            return str(query)
    return str(payload)


def _prompt_payload(case: EvalCase, actual: Any, *, include_contexts: bool) -> str:
    answer = _coerce_rag_answer(actual)
    payload: dict[str, Any] = {
        "question": _case_query(case),
        "answer": answer.answer,
    }
    if include_contexts:
        payload["contexts"] = list(answer.contexts)
    if case.expected:
        payload["expected"] = case.expected
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _faithfulness_prompt(case: EvalCase, actual: Any) -> str:
    return _FAITHFULNESS_PROMPT + _prompt_payload(case, actual, include_contexts=True)


def _answer_relevance_prompt(case: EvalCase, actual: Any) -> str:
    return _ANSWER_RELEVANCE_PROMPT + _prompt_payload(
        case, actual, include_contexts=False
    )


def _retrieval_metric(name: str, *, k: int, threshold: float) -> MetricFn:
    def metric(case: EvalCase, actual: Any) -> MetricResult:
        answer = _coerce_rag_answer(actual)
        relevant = list(case.metadata.get("relevant") or [])
        if not relevant:
            return MetricResult(name=name, score=1.0, passed=True, detail="")
        retrieved = [document_key(hit) for hit in answer.hits]
        values = retrieval_metrics(relevant, retrieved, k=k)
        score = float(values[name.removeprefix("retrieval_")])
        return MetricResult(
            name=name,
            score=score,
            passed=score >= threshold,
            detail=f"retrieved={retrieved[:k]}",
        )

    return metric


def _eval_cases(cases: Sequence[RagCase]) -> list[EvalCase]:
    if not cases:
        raise ConfigError("at least one RagCase is required")
    result: list[EvalCase] = []
    for index, case in enumerate(cases, start=1):
        if not case.query.strip():
            raise ConfigError("RagCase.query must not be empty")
        result.append(
            EvalCase(
                id=case.name or f"rag-{index}",
                input={"query": case.query},
                expected=case.expected or None,
                metadata={
                    "relevant": [str(item) for item in case.relevant],
                    **case.metadata,
                },
            )
        )
    return result


def _rag_metrics(
    cases: Sequence[RagCase],
    *,
    k: int,
    judge: Any | None,
    faithfulness_threshold: float,
    answer_relevance_threshold: float,
    retrieval_threshold: float,
    judge_cache: JudgeCache | None,
    judge_budget: JudgeBudget | None,
    extra_metrics: Mapping[str, MetricFn] | None,
) -> dict[str, MetricFn]:
    metrics: dict[str, MetricFn] = {}
    if any(case.relevant for case in cases):
        for name in (
            "retrieval_hit_rate",
            "retrieval_recall",
            "retrieval_precision",
            "retrieval_mrr",
            "retrieval_ndcg",
        ):
            metrics[name] = _retrieval_metric(name, k=k, threshold=retrieval_threshold)
    if judge is not None:
        metrics["faithfulness"] = llm_judge(
            judge,
            prompt_builder=_faithfulness_prompt,
            name="faithfulness",
            threshold=faithfulness_threshold,
            cache=judge_cache,
            budget=judge_budget,
        )
        metrics["answer_relevance"] = llm_judge(
            judge,
            prompt_builder=_answer_relevance_prompt,
            name="answer_relevance",
            threshold=answer_relevance_threshold,
            cache=judge_cache,
            budget=judge_budget,
        )
    if extra_metrics:
        metrics.update(extra_metrics)
    if not metrics:
        raise ConfigError(
            "evaluate_rag needs relevant documents, a judge model, or extra metrics"
        )
    return metrics


def evaluate_rag(
    knowledge: KnowledgeBase,
    cases: Sequence[RagCase],
    answer: Callable[[str, Sequence[SearchHit]], Any],
    *,
    k: int = 5,
    judge: Any | None = None,
    faithfulness_threshold: float = 0.5,
    answer_relevance_threshold: float = 0.5,
    retrieval_threshold: float = 0.5,
    judge_cache: JudgeCache | None = None,
    judge_budget: JudgeBudget | None = None,
    metrics: Mapping[str, MetricFn] | None = None,
    search_kwargs: Mapping[str, Any] | None = None,
    name: str = "rag",
) -> EvalReport:
    """Evaluate retrieval + generated answers end-to-end.

    Each case runs ``knowledge.search(query, top_k=k, **search_kwargs)`` then
    ``answer(query, hits)``. The callback may return a string, a mapping or a
    :class:`RagAnswer`; retrieved contexts are attached automatically for
    faithfulness judging. Returns a standard :class:`EvalReport` that can be
    gated/diffed/rendered like any other fast_assistant eval.
    """
    if k < 1:
        raise ConfigError("k must be >= 1")
    eval_cases = _eval_cases(cases)
    metric_fns = _rag_metrics(
        cases,
        k=k,
        judge=judge,
        faithfulness_threshold=faithfulness_threshold,
        answer_relevance_threshold=answer_relevance_threshold,
        retrieval_threshold=retrieval_threshold,
        judge_cache=judge_cache,
        judge_budget=judge_budget,
        extra_metrics=metrics,
    )
    search_options = dict(search_kwargs or {})

    def run(case: EvalCase) -> RagAnswer:
        query = _case_query(case)
        hits = knowledge.search(query, top_k=k, **search_options)
        return _coerce_rag_answer(answer(query, hits), hits=hits)

    return evaluate(
        eval_cases,
        run=run,
        metrics=metric_fns,
        name=name,
        metadata={
            "k": k,
            "judge": judge is not None,
            "search_kwargs": {key: str(value) for key, value in search_options.items()},
        },
    )


async def evaluate_rag_async(
    knowledge: KnowledgeBase,
    cases: Sequence[RagCase],
    answer: Callable[[str, Sequence[SearchHit]], Any],
    *,
    k: int = 5,
    judge: Any | None = None,
    faithfulness_threshold: float = 0.5,
    answer_relevance_threshold: float = 0.5,
    retrieval_threshold: float = 0.5,
    judge_cache: JudgeCache | None = None,
    judge_budget: JudgeBudget | None = None,
    metrics: Mapping[str, MetricFn] | None = None,
    search_kwargs: Mapping[str, Any] | None = None,
    name: str = "rag",
) -> EvalReport:
    """Async variant of :func:`evaluate_rag` (async judge/answer supported)."""
    if k < 1:
        raise ConfigError("k must be >= 1")
    eval_cases = _eval_cases(cases)
    metric_fns = _rag_metrics(
        cases,
        k=k,
        judge=judge,
        faithfulness_threshold=faithfulness_threshold,
        answer_relevance_threshold=answer_relevance_threshold,
        retrieval_threshold=retrieval_threshold,
        judge_cache=judge_cache,
        judge_budget=judge_budget,
        extra_metrics=metrics,
    )
    search_options = dict(search_kwargs or {})

    async def run(case: EvalCase) -> RagAnswer:
        query = _case_query(case)
        hits = await knowledge.asearch(query, top_k=k, **search_options)
        raw = answer(query, hits)
        if inspect.isawaitable(raw):
            raw = await raw
        return _coerce_rag_answer(raw, hits=hits)

    return await evaluate_async(
        eval_cases,
        run=run,
        metrics=metric_fns,
        name=name,
        metadata={
            "k": k,
            "judge": judge is not None,
            "search_kwargs": {key: str(value) for key, value in search_options.items()},
        },
    )


__all__ = [
    "RagAnswer",
    "RagCase",
    "RetrievalCase",
    "RetrievalCaseResult",
    "RetrievalReport",
    "chunk_key",
    "document_key",
    "evaluate_kb",
    "evaluate_rag",
    "evaluate_rag_async",
    "evaluate_retrieval",
    "retrieval_metrics",
]
