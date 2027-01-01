from __future__ import annotations

import json
from pathlib import Path

import pytest

from langtyped.errors import JudgeBudgetExceeded
from langtyped.evals import (
    EvalCase,
    JudgeBudget,
    JudgeCache,
    MetricResult,
    evaluate,
    exact_match,
    llm_judge,
)
from langtyped.evals.cli import main as eval_cli


def test_judge_cache_reuses_verdicts_before_budget() -> None:
    calls = 0

    def judge(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return '{"score": 1.0, "passed": true, "reason": "ok"}'

    cache = JudgeCache(max_entries=16)
    budget = JudgeBudget(max_calls=2, max_chars=1_000_000)
    metric = llm_judge(judge, rubric="rubric", cache=cache, budget=budget)
    cases = [
        EvalCase("a", "input-a", "expected-a"),
        EvalCase("b", "input-b", "expected-b"),
    ]

    def run(case: EvalCase) -> str:
        return str(case.expected)

    first = evaluate(cases, run=run, metrics={"judge": metric})
    assert first.passed == 2
    assert calls == 2
    assert cache.stats()["hits"] == 0
    assert cache.stats()["misses"] == 2
    assert cache.stats()["size"] == 2
    assert budget.used_calls == 2
    assert budget.used_chars > 0

    second = evaluate(cases, run=run, metrics={"judge": metric})
    assert second.passed == 2
    assert calls == 2  # all verdicts served from cache
    assert cache.stats()["hits"] == 2
    assert budget.used_calls == 2  # cache hits did not consume budget

    # A cache miss would exceed max_calls=2 and never calls the model.
    different = evaluate(
        cases[:1], run=lambda case: "different", metrics={"judge": metric}
    )
    assert different.errors == 1
    assert different.cases[0].error is not None
    assert "JudgeBudgetExceeded" in different.cases[0].error
    assert "max_calls=2" in different.cases[0].error
    assert calls == 2

    fresh_budget = JudgeBudget(max_calls=1)
    cached_only = evaluate(
        cases,
        run=run,
        metrics={
            "judge": llm_judge(judge, rubric="rubric", cache=cache, budget=fresh_budget)
        },
    )
    assert cached_only.passed == 2
    assert fresh_budget.used_calls == 0


def test_judge_budget_and_cache_limits() -> None:
    with pytest.raises(ValueError, match="max_calls"):
        JudgeBudget(max_calls=-1)
    with pytest.raises(ValueError, match="max_chars"):
        JudgeBudget(max_chars=-1)
    with pytest.raises(ValueError, match="max_entries"):
        JudgeCache(max_entries=0)

    budget = JudgeBudget(max_calls=1, max_chars=10)
    budget.reserve(prompt_chars=4)
    with pytest.raises(JudgeBudgetExceeded, match="call budget"):
        budget.reserve(prompt_chars=1)
    small_chars = JudgeBudget(max_chars=3)
    with pytest.raises(JudgeBudgetExceeded, match="char budget"):
        small_chars.reserve(prompt_chars=4)
    assert small_chars.used_calls == 0
    budget.charge_output(100)
    assert budget.used_chars == 104
    assert budget.stats() == {
        "used_calls": 1,
        "used_chars": 104,
        "max_calls": 1,
        "max_chars": 10,
    }

    cache = JudgeCache(max_entries=2)
    a = MetricResult("judge", 1.0, True, "a")
    b = MetricResult("judge", 1.0, True, "b")
    c = MetricResult("judge", 1.0, True, "c")
    cache.set("a", a)
    cache.set("b", b)
    assert cache.get("a") == a  # refresh "a" recency
    cache.set("c", c)  # evicts least-recently used "b"
    assert cache.get("b") is None
    assert cache.get("a") == a
    assert cache.size == 2 if hasattr(cache, "size") else cache.stats()["size"] == 2
    cache.clear()
    assert cache.stats() == {
        "hits": 0,
        "misses": 0,
        "size": 0,
        "max_entries": 2,
    }
    with pytest.raises(JudgeBudgetExceeded):
        JudgeBudget(max_calls=0).reserve(prompt_chars=1)


def test_html_report_escapes_content_and_cli_show_html(tmp_path, capsys) -> None:
    cases = [
        EvalCase(id="<case-1>", input="x", expected="<script>alert(1)</script>"),
        EvalCase(id="failing", input="x", expected="ok"),
    ]

    def run(case: EvalCase) -> str:
        if case.id == "<case-1>":
            return "<script>alert(1)</script>"
        return "wrong"

    report = evaluate(
        cases,
        run=run,
        metrics={"exact_match": exact_match()},
        name="html <report>",
    )
    html = report.to_html()
    assert html.startswith("<!doctype html>")
    assert "langtyped eval" in html
    assert "&lt;case-1&gt;" in html
    assert "<case-1>" not in html
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "html &lt;report&gt;" in html
    assert "PASS" in html and "FAIL" in html
    assert "exact_match" in html
    assert "pass rate" in html
    assert "50.0%" in html

    html_path = tmp_path / "report.html"
    report.save_html(html_path)
    assert html_path.read_text(encoding="utf-8") == html

    json_path = tmp_path / "report.json"
    report.save(json_path)
    code = eval_cli(["show", str(json_path), "--html"])
    out = capsys.readouterr().out
    assert code == 0
    assert "<!doctype html>" in out
    assert "&lt;case-1&gt;" in out


def _write_config(
    directory: Path,
    filename: str,
    *,
    name: str,
    cases_path: Path,
    gate_pass_rate: float = 1.0,
    report: str | None = None,
) -> Path:
    config: dict[str, object] = {
        "name": name,
        "target": "examples.eval_gate:graph",
        "cases": str(cases_path),
        "extract": "answer",
        "metrics": {"exact_match": {"type": "exact_match"}},
        "gate": {
            "min_pass_rate": gate_pass_rate,
            "min_scores": {"exact_match": 0.5},
            "max_errors": 0,
        },
    }
    if report is not None:
        config["report"] = report
    path = directory / filename
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_cli_run_multiple_configs_in_parallel_and_errors(tmp_path, capsys) -> None:
    good_cases = Path("examples/eval_gate_cases.json").resolve()
    bad_cases = tmp_path / "bad_cases.json"
    bad_cases.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "wrong",
                        "input": {"question": {"text": "hello"}},
                        "expected": {"text": "NOT-THE-ANSWER"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    first = _write_config(
        tmp_path,
        "first.json",
        name="first-config",
        cases_path=good_cases,
        report="first_report.json",
    )
    second = _write_config(
        tmp_path,
        "second.json",
        name="second-config",
        cases_path=good_cases,
        report="second_report.json",
    )
    code = eval_cli(["run", str(first), str(second), "--jobs", "2"])
    out = capsys.readouterr().out
    assert code == 0
    assert f"== {first} ==" in out
    assert f"== {second} ==" in out
    assert out.count("overall: PASS") == 2
    assert (tmp_path / "first_report.json").exists()
    assert (tmp_path / "second_report.json").exists()

    code = eval_cli(["run", str(first), str(second), "--jobs", "2", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert isinstance(payload, list)
    assert [item["report"]["name"] for item in payload] == [
        "first-config",
        "second-config",
    ]
    assert all(item["passed"] for item in payload)

    failing = _write_config(
        tmp_path,
        "failing.json",
        name="failing-config",
        cases_path=bad_cases,
        gate_pass_rate=1.0,
    )
    code = eval_cli(["run", str(first), str(failing), "--jobs", "2"])
    out = capsys.readouterr().out
    assert code == 1
    assert out.count("overall: PASS") == 1
    assert out.count("overall: FAIL") == 1

    # Multiple configs + --report override is rejected; error config returns 2.
    code = eval_cli(["run", str(first), str(second), "--report", "x.json"])
    assert code == 2
    assert "--report override requires a single config" in capsys.readouterr().err
    code = eval_cli(["run", str(first), "--jobs", "0"])
    assert code == 2
    assert "--jobs" in capsys.readouterr().err

    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"target": "no.such.module:graph"}), encoding="utf-8")
    code = eval_cli(["run", str(broken), str(first), "--jobs", "2"])
    err = capsys.readouterr().err
    assert code == 2
    assert "broken.json" in err
    assert "cases" in err  # missing cases error from config validation
