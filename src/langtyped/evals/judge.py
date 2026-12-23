"""LLM-as-a-judge metric with injected model and JSON verdict parsing."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..errors import JudgeBudgetExceeded
from ..tracing.serialize import to_jsonable
from .cases import EvalCase
from .metrics import MetricFn, MetricResult

DEFAULT_JUDGE_PROMPT = (
    "You are an impartial evaluator. Grade the ACTUAL output against the RUBRIC "
    "and EXPECTED value.\n"
    'Respond with ONLY a JSON object: {"score": <0..1>, "passed": <true|false>, '
    '"reason": "<short>"}.\n\n'
)


def _unwrap_output(raw: Any) -> Any:
    # LangChain messages: AIMessage(content=...), etc.
    if isinstance(raw, (str, Mapping, bool, int, float, type(None))):
        return raw
    content = getattr(raw, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "".join(parts)
    return raw


class JudgeCache:
    """Small thread-safe LRU cache of judge verdicts keyed by prompt/model."""

    def __init__(self, max_entries: int = 1024) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._entries: OrderedDict[str, MetricResult] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> MetricResult | None:
        with self._lock:
            result = self._entries.get(key)
            if result is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return result

    def set(self, key: str, result: MetricResult) -> None:
        with self._lock:
            self._entries[key] = result
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "size": len(self._entries),
                "max_entries": self.max_entries,
            }


@dataclass
class JudgeBudget:
    """Shared call/character budget for one or more ``llm_judge`` metrics."""

    max_calls: int | None = None
    max_chars: int | None = None
    used_calls: int = 0
    used_chars: int = 0
    _lock: threading.RLock = field(
        default_factory=threading.RLock, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.max_calls is not None and self.max_calls < 0:
            raise ValueError("max_calls must be >= 0")
        if self.max_chars is not None and self.max_chars < 0:
            raise ValueError("max_chars must be >= 0")

    def reserve(self, *, prompt_chars: int) -> None:
        with self._lock:
            next_calls = self.used_calls + 1
            next_chars = self.used_chars + max(0, prompt_chars)
            if self.max_calls is not None and next_calls > self.max_calls:
                raise JudgeBudgetExceeded(
                    f"judge call budget exceeded: {next_calls} > "
                    f"max_calls={self.max_calls}"
                )
            if self.max_chars is not None and next_chars > self.max_chars:
                raise JudgeBudgetExceeded(
                    f"judge char budget exceeded: {next_chars} > "
                    f"max_chars={self.max_chars}"
                )
            self.used_calls = next_calls
            self.used_chars = next_chars

    def charge_output(self, chars: int) -> None:
        with self._lock:
            self.used_chars += max(0, chars)

    def stats(self) -> dict[str, int | None]:
        with self._lock:
            return {
                "used_calls": self.used_calls,
                "used_chars": self.used_chars,
                "max_calls": self.max_calls,
                "max_chars": self.max_chars,
            }


def _model_label(model: Any) -> str:
    module = getattr(model, "__module__", type(model).__module__)
    name = getattr(model, "__qualname__", type(model).__qualname__)
    return f"{module}.{name}"


def _is_async_model(model: Any) -> bool:
    if inspect.iscoroutinefunction(model):
        return True
    if inspect.iscoroutinefunction(type(model).__call__):
        return True
    return not hasattr(model, "invoke") and hasattr(model, "ainvoke")


def _invoke_model(model: Any, prompt: str) -> Any:
    """Invoke a callable, a LangChain Runnable, or an async model."""
    if inspect.iscoroutinefunction(model):
        return model(prompt)
    if hasattr(model, "invoke") and not (
        inspect.isfunction(model) or inspect.ismethod(model)
    ):
        return model.invoke(prompt)
    if callable(model):
        return model(prompt)
    if hasattr(model, "ainvoke"):
        return model.ainvoke(prompt)
    raise TypeError(
        "llm_judge model must be callable or expose invoke()/ainvoke(); "
        f"got {type(model).__name__}"
    )


def _default_prompt(case: EvalCase, actual: Any, rubric: str, max_chars: int) -> str:
    payload = {
        "rubric": rubric,
        "input": to_jsonable(case.input),
        "expected": to_jsonable(case.expected),
        "actual": to_jsonable(actual),
    }
    try:
        rendered = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    except Exception:  # noqa: BLE001
        rendered = repr(payload)
    if max_chars > 0 and len(rendered) > max_chars:
        rendered = rendered[:max_chars] + "\n…(truncated)"
    return DEFAULT_JUDGE_PROMPT + rendered


def _extract_json_object(text: str) -> Mapping[str, Any] | None:
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
    if fence is not None:
        candidate = fence.group(1)
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, Mapping):
            return parsed
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", candidate):
        try:
            parsed, _end = decoder.raw_decode(candidate[match.start() :])
        except ValueError:
            continue
        if isinstance(parsed, Mapping):
            return parsed
    return None


def parse_judge_output(
    raw: Any,
    *,
    name: str = "llm_judge",
    threshold: float = 0.5,
    parser: Callable[[Any], Any] | None = None,
) -> MetricResult:
    """Parse a judge's raw output into a :class:`MetricResult`."""
    value = _unwrap_output(raw)
    if parser is not None:
        custom = parser(value)
        if isinstance(custom, MetricResult):
            return MetricResult(
                name=name,
                score=float(custom.score),
                passed=bool(custom.passed),
                detail=custom.detail,
            )
        value = _unwrap_output(custom)

    if isinstance(value, MetricResult):
        return MetricResult(
            name=name,
            score=float(value.score),
            passed=bool(value.passed),
            detail=value.detail,
        )
    if isinstance(value, bool):
        return MetricResult(name=name, score=1.0 if value else 0.0, passed=value)
    if isinstance(value, (int, float)):
        score = float(value)
        return MetricResult(
            name=name, score=score, passed=score >= threshold, detail=""
        )
    if isinstance(value, str):
        mapping = _extract_json_object(value)
        if mapping is not None:
            return parse_judge_output(mapping, name=name, threshold=threshold)
        score_match = re.search(r"(?i)\bscore\b\s*[:=]\s*([0-9]*\.?[0-9]+)", value)
        passed_match = re.search(r"(?i)\bpassed\b\s*[:=]\s*(true|false|yes|no)", value)
        if score_match is not None:
            parsed: dict[str, Any] = {"score": float(score_match.group(1))}
            if passed_match is not None:
                parsed["passed"] = passed_match.group(1).lower() in ("true", "yes")
            parsed["reason"] = value[:240]
            return parse_judge_output(parsed, name=name, threshold=threshold)
        raise ValueError(
            f"llm_judge could not parse judge output as JSON: {value[:200]!r}"
        )
    if isinstance(value, Mapping):
        score_raw = value.get("score")
        passed_raw = value.get("passed")
        if score_raw is None:
            if passed_raw is None:
                raise ValueError(
                    f"llm_judge judge output needs 'score' or 'passed': {dict(value)!r}"
                )
            score = 1.0 if bool(passed_raw) else 0.0
        else:
            try:
                score = float(score_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"llm_judge score is not numeric: {score_raw!r}"
                ) from exc
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"llm_judge score must be in [0, 1], got {score}")
        passed = bool(passed_raw) if passed_raw is not None else score >= threshold
        detail_raw = (
            value.get("reason") or value.get("detail") or value.get("rationale") or ""
        )
        return MetricResult(
            name=name,
            score=score,
            passed=passed,
            detail=str(detail_raw),
        )
    raise ValueError(f"llm_judge unsupported judge output type: {type(value).__name__}")


def llm_judge(
    model: Any,
    *,
    rubric: str = "",
    name: str = "llm_judge",
    threshold: float = 0.5,
    prompt_builder: Callable[[EvalCase, Any], str] | None = None,
    parser: Callable[[Any], Any] | None = None,
    max_chars: int = 8000,
    cache: JudgeCache | None = None,
    budget: JudgeBudget | None = None,
) -> MetricFn:
    """Build an LLM-as-a-judge metric with an injected model.

    ``model`` may be a callable, an object with ``.invoke()`` (e.g. a LangChain
    chat model) or an async callable/``ainvoke`` model. The default prompt asks
    for JSON ``{"score": 0..1, "passed": bool, "reason": ...}``; provide
    ``prompt_builder``/``parser`` for custom rubrics or output formats. Async
    models require ``evaluate_async``/``aevaluate``/``evaluate_graph_async``.

    ``cache`` (``JudgeCache``) reuses verdicts by prompt/model/threshold before
    touching the model or budget. ``budget`` (``JudgeBudget``) caps judge model
    calls and prompt characters; cache hits do not consume budget.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    model_label = _model_label(model)
    parser_label = _model_label(parser) if parser is not None else "default"

    def cache_key(prompt: str) -> str:
        payload = f"{name}\0{model_label}\0{threshold}\0{parser_label}\0{prompt}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def finalize(key: str, result: MetricResult) -> MetricResult:
        if cache is not None:
            cache.set(key, result)
        if budget is not None:
            budget.charge_output(len(result.detail))
        return result

    def metric(case: EvalCase, actual: Any) -> Any:
        prompt = (
            prompt_builder(case, actual)
            if prompt_builder is not None
            else _default_prompt(case, actual, rubric, max_chars)
        )
        key = cache_key(prompt)
        if cache is not None:
            cached = cache.get(key)
            if cached is not None:
                return cached
        if budget is not None:
            budget.reserve(prompt_chars=len(prompt))
        if _is_async_model(model):

            async def finish_async() -> MetricResult:
                raw = _invoke_model(model, prompt)
                if inspect.isawaitable(raw):
                    raw = await raw
                result = parse_judge_output(
                    raw, name=name, threshold=threshold, parser=parser
                )
                return finalize(key, result)

            return finish_async()
        raw = _invoke_model(model, prompt)
        if inspect.isawaitable(raw):

            async def finish() -> MetricResult:
                resolved = await raw
                result = parse_judge_output(
                    resolved, name=name, threshold=threshold, parser=parser
                )
                return finalize(key, result)

            return finish()
        return finalize(
            key,
            parse_judge_output(raw, name=name, threshold=threshold, parser=parser),
        )

    return metric


__all__ = [
    "DEFAULT_JUDGE_PROMPT",
    "JudgeBudget",
    "JudgeCache",
    "llm_judge",
    "parse_judge_output",
]
