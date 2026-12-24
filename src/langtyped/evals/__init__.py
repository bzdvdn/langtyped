"""Datasets, deterministic + LLM-judge metrics, async runners, diffs and gates."""

from __future__ import annotations

from ..errors import GateFailure, JudgeBudgetExceeded
from .baseline import BaselineGate, CaseDiff, ReportDiff, compare_reports
from .cases import EvalCase, load_cases, save_cases
from .config import (
    EvalRunResult,
    load_eval_config,
    run_eval_config,
    run_eval_config_dict,
)
from .judge import (
    DEFAULT_JUDGE_PROMPT,
    JudgeBudget,
    JudgeCache,
    llm_judge,
    parse_judge_output,
)
from .metrics import (
    MetricFn,
    MetricResult,
    contains,
    exact_match,
    normalize_metric_result,
    numeric_tolerance,
    regex,
)
from .runner import (
    CaseResult,
    EvalReport,
    Gate,
    GateResult,
    check_gate,
    evaluate,
    evaluate_async,
    evaluate_graph,
    evaluate_graph_async,
    extract_value,
    load_report,
)
from .trace_cases import load_trace_case, trace_to_case

__all__ = [
    "BaselineGate",
    "CaseDiff",
    "CaseResult",
    "DEFAULT_JUDGE_PROMPT",
    "EvalCase",
    "EvalReport",
    "EvalRunResult",
    "Gate",
    "GateFailure",
    "GateResult",
    "JudgeBudget",
    "JudgeBudgetExceeded",
    "JudgeCache",
    "MetricFn",
    "MetricResult",
    "ReportDiff",
    "check_gate",
    "compare_reports",
    "contains",
    "evaluate",
    "evaluate_async",
    "evaluate_graph",
    "evaluate_graph_async",
    "exact_match",
    "extract_value",
    "llm_judge",
    "load_cases",
    "load_eval_config",
    "load_report",
    "load_trace_case",
    "normalize_metric_result",
    "numeric_tolerance",
    "parse_judge_output",
    "regex",
    "run_eval_config",
    "run_eval_config_dict",
    "save_cases",
    "trace_to_case",
]
