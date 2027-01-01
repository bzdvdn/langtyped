from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from langtyped.cli import main as cli_main
from langtyped.demo import build_demo_app


def _events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def test_demo_web_app_chat_contracts_traces_and_approval() -> None:
    with TestClient(build_demo_app()) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "langtyped" in root.text
        assert "refund ORD-1" in root.text
        assert "nav-traces" in root.text
        assert "nav-contracts" in root.text

        contracts = client.get("/api/contracts").json()
        assert contracts["available"] is True
        assert contracts["name"] == "DemoState"
        assert {"DemoMessage", "DemoReply"} <= set(contracts["types"])

        reply_response = client.post(
            "/api/chat",
            json={"message": "Where is ORD-1?", "session_id": "demo-simple"},
        )
        assert reply_response.status_code == 200
        reply = next(
            event for event in _events(reply_response.text) if event["kind"] == "reply"
        )
        assert "Offline demo reply" in reply["message"]

        approval_response = client.post(
            "/api/chat",
            json={"message": "refund ORD-1", "session_id": "demo-approval"},
        )
        approval = next(
            event
            for event in _events(approval_response.text)
            if event["kind"] == "approval"
        )
        thread_id = approval["data"]["thread_id"]
        assert "refund" in approval["message"].lower()
        answered = client.post(
            "/api/answer",
            json={
                "thread_id": thread_id,
                "approved": True,
                "note": "demo approved",
            },
        )
        answered_reply = next(
            event for event in _events(answered.text) if event["kind"] == "reply"
        )
        assert "Approved" in answered_reply["message"]
        assert "demo approved" in answered_reply["message"]

        traces = client.get("/api/traces").json()
        assert traces["total"] == 3
        traces_page = client.get("/traces")
        assert traces_page.status_code == 200
        assert "HITL inbox" not in traces_page.text
        contracts_page = client.get("/contracts/")
        assert contracts_page.status_code == 200
        assert "HITL inbox" not in contracts_page.text
        assert client.get("/hitl").status_code == 200

        openapi = client.get("/openapi.json").json()
        tags = {
            tag
            for path_item in openapi["paths"].values()
            for operation in path_item.values()
            if isinstance(operation, dict)
            for tag in operation.get("tags", [])
        }
        assert {"Chat", "Traces", "Review", "Sessions", "HITL", "Contracts"} <= tags


def test_demo_web_cli_serves_offline_app(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    runs: list[dict[str, Any]] = []

    def fake_run(*args: Any, **kwargs: Any) -> None:
        runs.append({"args": args, "kwargs": kwargs})

    monkeypatch.setattr(uvicorn, "run", fake_run)
    assert cli_main(["demo", "--web", "--port", "9042"]) == 0
    assert len(runs) == 1
    assert runs[0]["kwargs"]["port"] == 9042
    app = runs[0]["args"][0]
    with TestClient(app) as client:
        assert client.get("/").status_code == 200


def test_check_cli_runs_contracts_scenarios_evals_and_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    module = tmp_path / "check_app.py"
    module.write_text(
        """from typing import TypedDict

from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import TypedGraph
from langtyped.testing import Scenario


class Q(BaseModel):
    text: str


class A(BaseModel):
    text: str


class S(TypedDict, total=False):
    question: Q
    answer: A


tg = TypedGraph(S)


@tg.node
def answer(question: Q) -> A:
    return A(text="A:" + question.text)


tg.chain(START, "answer", END)
graph = tg.compile()


def echo(text: str) -> str:
    return "echo:" + str(text)


scenarios = [
    Scenario(
        "basic",
        input={"question": {"text": "hi"}},
        expect={"answer": A(text="A:hi")},
    )
]

bad_scenarios = [
    Scenario(
        "bad",
        input={"question": {"text": "hi"}},
        expect={"answer": A(text="wrong")},
    )
]
""",
        encoding="utf-8",
    )
    eval_config = tmp_path / "evals.json"
    eval_config.write_text(
        json.dumps(
            {
                "name": "check-evals",
                "target": "check_app:echo",
                "cases": [
                    {
                        "id": "echo",
                        "input": "hi",
                        "expected": "echo:hi",
                    }
                ],
                "metrics": {"exact_match": "exact_match"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("check_app", None)
    try:
        code = cli_main(
            [
                "check",
                "check_app:tg",
                "--scenarios",
                "check_app:scenarios",
                "--evals",
                str(eval_config),
                "--overall",
                "1.0",
                "--json",
            ]
        )
        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        assert payload["contracts"]["ran"] is True
        assert payload["contracts"]["ok"] is True
        assert payload["scenarios"]["passed"] == 1
        assert payload["evals"][0]["ok"] is True
        assert payload["overall"] == 1.0

        code = cli_main(
            [
                "check",
                "check_app:tg",
                "--scenarios",
                "check_app:bad_scenarios",
            ]
        )
        assert code == 1
        output = capsys.readouterr().out
        assert "scenarios: FAIL" in output
        assert "check: FAIL" in output

        assert cli_main(["check", "check_app:tg", "--overall", "1.5"]) == 2
        assert "check failed to start" in capsys.readouterr().err
        assert cli_main(["check", "missing_module:tg"]) == 2
        assert "check failed to start" in capsys.readouterr().err
    finally:
        sys.modules.pop("check_app", None)
