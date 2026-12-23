from __future__ import annotations

from typing import Any

import pytest
import uvicorn


def test_devops_and_web_examples_set_graceful_shutdown_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_run(app: Any, **kwargs: Any) -> None:
        calls.append({"app": app, **kwargs})

    monkeypatch.setattr(uvicorn, "run", fake_run)

    from examples.devops.web import main as devops_main

    devops_main(
        [
            "--port",
            "9123",
            "--traces-db",
            ":memory:",
            "--offline",
            "--timeout-graceful-shutdown",
            "1",
        ]
    )
    assert calls[-1]["port"] == 9123
    assert calls[-1]["timeout_graceful_shutdown"] == 1

    from examples.support_chat.web import main as support_main

    support_main(["--traces-db", ":memory:"])
    assert calls[-1]["timeout_graceful_shutdown"] == 3

    from examples.knowledge_rag.web import main as rag_main

    rag_main(["--traces-db", ":memory:"])
    assert calls[-1]["timeout_graceful_shutdown"] == 3


def test_trace_dashboard_cli_sets_graceful_shutdown_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_run(app: Any, **kwargs: Any) -> None:
        calls.append({"app": app, **kwargs})

    monkeypatch.setattr(uvicorn, "run", fake_run)

    from langtyped.tracing.dashboard import main as dashboard_main

    dashboard_main(
        ["--db", ":memory:", "--port", "9124", "--timeout-graceful-shutdown", "2"]
    )
    assert calls[-1]["port"] == 9124
    assert calls[-1]["timeout_graceful_shutdown"] == 2
