from __future__ import annotations

import logging
from typing import Any

import pytest
from examples.tour.__main__ import STAGES, main, run_stages


@pytest.fixture(autouse=True)
def _quiet_checkpoint_warnings() -> Any:
    logger = logging.getLogger("langgraph.checkpoint.serde.jsonplus")
    old = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(old)


def test_all_tour_stages_run_offline(capsys: Any) -> None:
    results = run_stages()
    assert [name for _, name, _ in STAGES] == list(results)

    agent = results["stage_01_agent"]
    assert agent["answer"] == "Order ORD-1042 is delivered."
    assert agent["tool"] == "lookup_order"
    assert agent["trace_id"]

    hitl = results["stage_02_hitl"]
    assert "issue_refund" in hitl["approval"]
    assert hitl["reply"] == "Refund completed for ORD-7."

    typed = results["stage_03_typed_graph"]
    assert typed["answer"] == "A:hello typed graph"
    assert typed["contracts"]["fields"] == ["question", "answer"]
    assert {"artifact": "Question", "producers": [], "consumers": ["answer"]} in (
        typed["artifact_flow"]
    )

    catalog = results["stage_04_tool_catalog"]
    assert "issue_refund" not in catalog["visible_before"]
    assert catalog["loaded"] == ["issue_refund"]
    assert "issue_refund" in catalog["visible_after"]
    assert catalog["search"] == ["issue_refund"]
    assert catalog["invoked"] == "ORD-42: delivered"
    assert catalog["middleware"] == "CatalogMiddleware"

    di = results["stage_05_di_budgets"]
    assert di["answer"] == "A:hello DI"
    assert di["provenance_records"] >= 1
    assert di["state_hash"]

    evals = results["stage_06_traces_evals"]
    assert evals["trace_id"]
    assert evals["eval_case"] == "tour-trace-case"
    assert evals["scenarios_passed"] == evals["scenarios_total"] == 1

    fastapi = results["stage_07_existing_fastapi"]
    assert fastapi["host"] == {"host": True}
    assert fastapi["chat_health"] == {"ok": True}
    assert fastapi["contracts"] == "State"
    assert fastapi["reply_present"] is True

    mcp = results["stage_08_mcp"]
    assert mcp["server"] == "tour-mcp"
    assert mcp["status"] == "reply"
    assert mcp["reply"] == "A:hello MCP"
    assert mcp["session_id"] == "tour-8"
    assert mcp["thread_id"]
    assert mcp["contracts"] == "State"
    assert capsys.readouterr().out


def test_tour_cli_list_selected_invalid_and_web(
    capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert "stage_01_agent" in listed and "stage_08_mcp" in listed

    assert main(["01", "stage_04_tool_catalog"]) == 0
    selected = capsys.readouterr().out
    assert "stage 01" in selected and "stage 04" in selected
    assert "stage 03" not in selected

    assert main(["99"]) == 2
    assert "unknown stage" in capsys.readouterr().out

    import uvicorn

    runs: list[dict[str, Any]] = []

    def fake_run(*args: Any, **kwargs: Any) -> None:
        runs.append({"args": args, "kwargs": kwargs})

    monkeypatch.setattr(uvicorn, "run", fake_run)
    assert main(["--web", "--port", "9051"]) == 0
    assert runs and runs[0]["kwargs"]["port"] == 9051
    assert runs[0]["args"][0] is not None
