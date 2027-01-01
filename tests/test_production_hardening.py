from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, TypedDict

import pytest
from fastapi.testclient import TestClient
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from langtyped import ResourceRegistry, Tracer, TraceStore, resource_scope, typed_node
from langtyped.evals.config import run_eval_config_dict
from langtyped.hashing import CanonicalizationError, canonical_json
from langtyped.tracing import trace_graph
from langtyped.web import create_dashboard_app


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class HardeningState(TypedDict, total=False):
    question: Question
    answer: Answer


class Client:
    def __init__(self, label: str) -> None:
        self.label = label
        self.calls = 0

    def use(self) -> str:
        self.calls += 1
        return f"{self.label}:{self.calls}"


def _scoped_graph(registry: ResourceRegistry):
    def first(question: Question, client: Client) -> Answer:
        return Answer(text=client.use())

    def second(answer: Answer, client: Client) -> Answer:
        return Answer(text=f"{answer.text}|{client.use()}")

    builder = StateGraph(HardeningState)
    builder.add_node(
        "first", typed_node(first, state_schema=HardeningState, registry=registry)
    )
    builder.add_node(
        "second", typed_node(second, state_schema=HardeningState, registry=registry)
    )
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder.compile()


def test_traced_graph_opens_implicit_run_scope_and_preserves_explicit_scope() -> None:
    registry = ResourceRegistry()
    built: list[str] = []

    def make_client() -> Client:
        label = f"c{len(built) + 1}"
        built.append(label)
        return Client(label)

    registry.factory(Client, make_client, scope="run")
    graph = _scoped_graph(registry)
    store = TraceStore(":memory:")
    traced = trace_graph(graph, tracer=Tracer(store))

    first = traced.invoke({"question": {"text": "q"}})
    second = traced.invoke({"question": {"text": "q"}})
    assert first["answer"] == Answer(text="c1:1|c1:2")
    assert second["answer"] == Answer(text="c2:1|c2:2")
    assert built == ["c1", "c2"]

    async def run_async() -> Answer:
        state = await traced.ainvoke({"question": {"text": "q"}})
        return state["answer"]

    third = asyncio.run(run_async())
    assert third == Answer(text="c3:1|c3:2")
    assert built == ["c1", "c2", "c3"]

    fake = Client("fake")
    with resource_scope({Client: fake}):
        overridden = traced.invoke({"question": {"text": "q"}})
    assert overridden["answer"] == Answer(text="fake:1|fake:2")
    assert built == ["c1", "c2", "c3"]
    store.close()


def test_trace_store_busy_timeout_finite_prune_and_idempotent_close() -> None:
    store = TraceStore(":memory:")
    assert store._conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    with pytest.raises(ValueError, match="finite"):
        store.prune(max_age_days=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        store.prune(max_age_days=float("inf"))
    store.close()
    store.close()


def test_dashboard_security_headers_limit_cap_and_invalid_prune() -> None:
    store = TraceStore(":memory:")
    trace_id = store.create_trace("alpha")
    store.finish_trace(trace_id, status="success")
    with TestClient(create_dashboard_app(store)) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert "connect-src 'self'" in response.headers["Content-Security-Policy"]
        traces = client.get("/api/traces?limit=500").json()["items"]
        assert [item["id"] for item in traces] == [trace_id]
        assert client.get("/api/traces?limit=999999").status_code == 422
        assert client.get("/api/traces?limit=not-a-number").status_code == 422
        invalid = client.post("/api/prune?max_age_days=nan")
        assert invalid.status_code == 400
    store.close()


def test_canonicalize_rejects_key_collision_after_string_conversion() -> None:
    with pytest.raises(CanonicalizationError, match="collide"):
        canonical_json({1: "int-key", "1": "str-key"})


def test_eval_config_rejects_non_mapping_case_entries() -> None:
    with pytest.raises(ValueError, match="cases\\[1\\]"):
        run_eval_config_dict(
            {
                "target": "builtins:len",
                "cases": [{"id": "ok", "input": 1}, "not-a-case"],
            }
        )


def test_export_otlp_closes_internally_created_store(tmp_path, monkeypatch) -> None:
    import langtyped.tracing.otlp as otlp

    db_path = tmp_path / "traces.db"
    store = TraceStore(db_path)
    trace_id = store.create_trace("otlp")
    store.finish_trace(trace_id, status="success")
    store.close()

    closed: list[bool] = []

    class TrackingStore(otlp.TraceStore):  # type: ignore[misc, valid-type]
        def close(self) -> None:
            closed.append(True)
            super().close()

    class FakeResponse:
        def read(self) -> bytes:
            return b"{}"

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *exc_info: object) -> None:
            return None

    @contextmanager
    def fake_urlopen(request: Any, timeout: float = 0.0) -> Iterator[FakeResponse]:
        assert request.get_method() == "POST"
        yield FakeResponse()

    monkeypatch.setattr(otlp, "TraceStore", TrackingStore)
    monkeypatch.setattr(otlp, "urlopen", fake_urlopen)
    payload = otlp.export_otlp(str(db_path), "http://collector.test/v1/traces")
    assert payload["resourceSpans"]
    assert closed == [True]
