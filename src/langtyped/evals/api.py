"""Dataset/target/evaluator experiment layer (generic eval compatibility).

This complements the deterministic case/metrics runner with a lightweight
``Dataset``/``Example``/``Evaluator`` API suitable for gates and LLM-as-judge
suites. The existing :func:`~langtyped.evals.evaluate` keeps its case-based
contract; :func:`aevaluate` (and :func:`evaluate_dataset`) run a Dataset.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..tracing.serialize import to_jsonable
from .metrics import MetricResult


@dataclass(frozen=True)
class Example:
    """One dataset example with arbitrary inputs and reference outputs."""

    id: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    reference_outputs: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, index: int = 0) -> Example:
        return cls(
            id=str(data.get("id", f"example-{index}")),
            inputs=dict(data.get("inputs") or data.get("input") or {}),
            reference_outputs=dict(
                data.get("reference_outputs") or data.get("expected") or {}
            ),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "inputs": to_jsonable(dict(self.inputs)),
            "reference_outputs": to_jsonable(dict(self.reference_outputs)),
            "metadata": to_jsonable(dict(self.metadata)),
        }


class Dataset:
    """Ordered collection of :class:`Example` objects."""

    def __init__(
        self, examples: Iterable[Example] = (), *, name: str = "dataset"
    ) -> None:
        self.examples = list(examples)
        self.name = name

    @classmethod
    def from_list(
        cls,
        items: Iterable[Example | Mapping[str, Any]],
        *,
        name: str = "dataset",
    ) -> Dataset:
        examples: list[Example] = []
        for index, item in enumerate(items):
            if isinstance(item, Example):
                examples.append(item)
            elif isinstance(item, Mapping):
                examples.append(Example.from_dict(item, index=index))
            else:
                raise TypeError(
                    "Dataset.from_list expects Example or mapping items, "
                    f"got {type(item).__name__}"
                )
        return cls(examples, name=name)

    @classmethod
    def from_file(cls, path: str | Path, *, name: str | None = None) -> Dataset:
        source = Path(path)
        text = source.read_text(encoding="utf-8").strip()
        if not text:
            return cls([], name=name or source.stem)
        if source.suffix.lower() in (".jsonl", ".ndjson"):
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            loaded = json.loads(text)
            if isinstance(loaded, Mapping):
                rows = loaded.get("examples") or loaded.get("cases") or []
            else:
                rows = loaded
        if not isinstance(rows, list):
            raise ValueError(f"{source}: dataset must contain a list of examples")
        return cls.from_list(rows, name=name or source.stem)

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Any:
        return iter(self.examples)

    def __getitem__(self, index: int) -> Example:
        return self.examples[index]

    def to_list(self) -> list[dict[str, Any]]:
        return [example.to_dict() for example in self.examples]


@dataclass(frozen=True)
class Feedback:
    """Evaluation verdict for one example and one evaluator key."""

    key: str
    score: float
    comment: str = ""

    @property
    def passed(self) -> bool:
        return self.score >= 0.5


FeedbackLike = Feedback | MetricResult | float | int | bool
Evaluator = Callable[
    ["EvalInput"], "FeedbackLike | None | Awaitable[FeedbackLike | None]"
]


@dataclass(frozen=True)
class EvalInput:
    """Everything an evaluator sees for one target example."""

    example: Example
    outputs: Any
    context: Any = None


@dataclass
class DatasetEvalResult:
    """Result of one dataset example."""

    example: Example
    outputs: Any = None
    feedbacks: dict[str, Feedback] = field(default_factory=dict)
    error: str | None = None
    duration_ms: float = 0.0
    context: Any = None

    @property
    def case(self) -> Example:
        return self.example

    def overall(self) -> float:
        if not self.feedbacks:
            return 0.0
        return sum(fb.score for fb in self.feedbacks.values()) / len(self.feedbacks)

    @property
    def passed(self) -> bool:
        return self.error is None and all(
            feedback.score >= 0.5 for feedback in self.feedbacks.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "example": self.example.to_dict(),
            "outputs": to_jsonable(self.outputs),
            "feedbacks": {
                key: {
                    "key": fb.key,
                    "score": fb.score,
                    "comment": fb.comment,
                }
                for key, fb in self.feedbacks.items()
            },
            "error": self.error,
            "duration_ms": self.duration_ms,
        }


@dataclass(frozen=True)
class SummaryRule:
    name: str
    threshold: float
    fn: Callable[[Sequence[DatasetEvalResult]], float]
    kind: str = "min"


def summary_pass_rate(threshold: float = 1.0) -> SummaryRule:
    """Summary requirement: fraction of passing results >= threshold.

    By default pass means all evaluator scores >= 1.0 unless overridden by the
    caller's thresholds mapping (mirrors gate expectations).
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("summary threshold must be between 0 and 1")
    return SummaryRule(
        name="pass_rate",
        threshold=float(threshold),
        fn=lambda results: (
            sum(1 for item in results if item.passed) / len(results) if results else 0.0
        ),
        kind="pass_rate",
    )


def summary_mean(threshold: float = 0.5) -> SummaryRule:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("summary threshold must be between 0 and 1")
    return SummaryRule(
        name="mean_score",
        threshold=float(threshold),
        fn=lambda results: (
            sum(fb.score for item in results for fb in item.feedbacks.values())
            / max(1, sum(len(item.feedbacks) for item in results))
        ),
        kind="mean",
    )


@dataclass
class DatasetEvalReport:
    results: list[DatasetEvalResult]
    name: str = "dataset-eval"
    summaries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def scores(self) -> dict[str, float]:
        keys = sorted({key for result in self.results for key in result.feedbacks})
        return {
            key: (
                sum(
                    result.feedbacks[key].score
                    for result in self.results
                    if key in result.feedbacks
                )
                / max(1, sum(1 for result in self.results if key in result.feedbacks))
            )
            for key in keys
        }

    def passed(self, thresholds: Mapping[str, float] | None = None) -> bool:
        """Whether errors are absent, scores meet thresholds, summaries pass."""
        if any(result.error is not None for result in self.results):
            return False
        scores = self.scores
        for key, threshold in (thresholds or {}).items():
            if scores.get(key, 0.0) < float(threshold):
                return False
        return not (
            thresholds is None and not all(result.passed for result in self.results)
        )

    def assert_passed(self, thresholds: Mapping[str, float] | None = None) -> None:
        if not self.passed(thresholds):
            raise AssertionError(
                f"eval report {self.name!r} failed: scores={self.scores!r}, "
                f"summaries={self.summaries!r}"
            )

    def render(self) -> str:
        lines = [f"eval report: {self.name}", f"total: {len(self.results)}"]
        for key, score in self.scores.items():
            lines.append(f"  {key}: {score:.3f}")
        for summary in self.summaries:
            status = "PASS" if summary.get("passed") else "FAIL"
            lines.append(
                f"  summary {summary['name']}: {summary['score']:.3f} ({status})"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "scores": self.scores,
            "summaries": self.summaries,
            "results": [result.to_dict() for result in self.results],
        }


def default_outputs(result: Any) -> Any:
    """Best-effort extraction of outputs from common target return shapes."""
    if isinstance(result, Mapping):
        return dict(result)
    outputs = getattr(result, "outputs", None)
    if isinstance(outputs, Mapping):
        return dict(outputs)
    state = getattr(result, "state", None)
    if isinstance(state, Mapping):
        return dict(state)
    data = getattr(result, "data", None)
    if isinstance(data, Mapping):
        return dict(data)
    return result


def _normalize_feedback(key: str, raw: Any) -> Feedback | None:
    if raw is None:
        return None
    if isinstance(raw, Feedback):
        return Feedback(key=raw.key or key, score=float(raw.score), comment=raw.comment)
    if isinstance(raw, MetricResult):
        return Feedback(key=key, score=float(raw.score), comment=raw.detail)
    if isinstance(raw, bool):
        return Feedback(key=key, score=1.0 if raw else 0.0)
    if isinstance(raw, (int, float)):
        return Feedback(key=key, score=float(raw))
    if isinstance(raw, Mapping):
        score = raw.get("score")
        if score is None and "passed" in raw:
            score = 1.0 if raw.get("passed") else 0.0
        if score is not None:
            return Feedback(
                key=str(raw.get("key") or key),
                score=float(score),
                comment=str(raw.get("comment") or raw.get("reason") or ""),
            )
    raise TypeError(f"evaluator {key!r} returned unsupported value {raw!r}")


def _extract_outputs(extract: Callable[[Any], Any] | None, result: Any) -> Any:
    if extract is None:
        return default_outputs(result)
    return extract(result)


async def aevaluate(
    dataset: Dataset | Sequence[Example] | Sequence[Mapping[str, Any]],
    target: Callable[[Mapping[str, Any]], Any],
    evaluators: Mapping[str, Evaluator] | None = None,
    *,
    extract: Callable[[Any], Any] | None = None,
    summary: Sequence[SummaryRule] | None = None,
    max_concurrency: int = 1,
    on_result: Callable[[DatasetEvalResult, Mapping[str, Any]], None] | None = None,
    name: str = "dataset-eval",
) -> DatasetEvalReport:
    """Run a dataset through a target and evaluators asynchronously."""
    if isinstance(dataset, Dataset):
        ds = dataset
    else:
        ds = Dataset.from_list(dataset, name=name)
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1")
    evaluators = dict(evaluators or {})
    outputs_by_id: dict[str, Any] = {}
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run_example(example: Example) -> DatasetEvalResult:
        import time

        async with semaphore:
            started = time.perf_counter()
            outputs: Any = None
            feedbacks: dict[str, Feedback] = {}
            context = None
            error: str | None = None
            try:
                raw = target(example.inputs)
                if inspect.isawaitable(raw):
                    raw = await raw
                context = getattr(raw, "context", None)
                outputs = _extract_outputs(extract, raw)
                if inspect.isawaitable(outputs):
                    outputs = await outputs
                eval_input = EvalInput(
                    example=example, outputs=outputs, context=context
                )
                for key, evaluator in evaluators.items():
                    raw_feedback = evaluator(eval_input)
                    if inspect.isawaitable(raw_feedback):
                        raw_feedback = await raw_feedback
                    normalized = _normalize_feedback(key, raw_feedback)
                    if normalized is not None:
                        feedbacks[key] = normalized
            except Exception as exc:  # noqa: BLE001 - case failure is eval data
                error = f"{type(exc).__name__}: {exc}"
            result = DatasetEvalResult(
                example=example,
                outputs=outputs,
                feedbacks=feedbacks,
                error=error,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
                context=context,
            )
            outputs_by_id[example.id] = outputs
            if on_result is not None:
                with contextlib.suppress(Exception):
                    on_result(result, outputs_by_id)
            return result

    results = await asyncio.gather(*(run_example(example) for example in ds.examples))
    report = DatasetEvalReport(
        results=list(results),
        name=name if isinstance(dataset, Dataset) else name,
        summaries=[],
    )
    for rule in summary or ():
        score = float(rule.fn(results))
        report.summaries.append(
            {
                "name": rule.name,
                "score": score,
                "threshold": rule.threshold,
                "passed": score >= rule.threshold,
            }
        )
    return report


def evaluate_dataset(
    dataset: Dataset | Sequence[Example] | Sequence[Mapping[str, Any]],
    target: Callable[[Mapping[str, Any]], Any],
    evaluators: Mapping[str, Evaluator] | None = None,
    *,
    extract: Callable[[Any], Any] | None = None,
    summary: Sequence[SummaryRule] | None = None,
    max_concurrency: int = 1,
    on_result: Callable[[DatasetEvalResult, Mapping[str, Any]], None] | None = None,
    name: str = "dataset-eval",
) -> DatasetEvalReport:
    """Synchronous dataset evaluation using ``asyncio.run``."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            aevaluate(
                dataset,
                target,
                evaluators,
                extract=extract,
                summary=summary,
                max_concurrency=max_concurrency,
                on_result=on_result,
                name=name,
            )
        )
    raise RuntimeError(
        "evaluate_dataset() cannot run inside an active event loop; use aevaluate()"
    )


def assert_eval(
    report: DatasetEvalReport,
    thresholds: Mapping[str, float] | None = None,
) -> None:
    report.assert_passed(thresholds)


def from_metric(
    name: str,
    fn: Callable[[EvalInput], Any],
    *,
    threshold: float = 0.5,
) -> Evaluator:
    """Wrap a function returning a score/bool/Feedback as an Evaluator."""

    def evaluator(eval_input: EvalInput) -> Feedback | None:
        raw = fn(eval_input)
        if isinstance(raw, Feedback) or raw is None:
            return raw
        if isinstance(raw, MetricResult):
            return Feedback(
                key=name,
                score=float(raw.score),
                comment=raw.detail,
            )
        if isinstance(raw, bool):
            return Feedback(key=name, score=1.0 if raw else 0.0)
        if isinstance(raw, (int, float)):
            score = float(raw)
            return Feedback(key=name, score=score)
        return _normalize_feedback(name, raw)

    return evaluator


EvalResult = DatasetEvalResult

__all__ = [
    "Dataset",
    "DatasetEvalReport",
    "DatasetEvalResult",
    "EvalInput",
    "EvalResult",
    "Evaluator",
    "Example",
    "Feedback",
    "FeedbackLike",
    "SummaryRule",
    "aevaluate",
    "assert_eval",
    "default_outputs",
    "evaluate_dataset",
    "from_metric",
    "summary_mean",
    "summary_pass_rate",
]
