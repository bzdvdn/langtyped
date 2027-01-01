from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Iterator
from typing import Annotated, Any, Literal, TypedDict

import pytest
from fastapi.testclient import TestClient
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from langtyped import (
    Depends,
    TypedGraph,
    ask,
    assistant_state,
    resource_scope,
    typed_node,
)
from langtyped.cli import _dev_app_factory
from langtyped.cli import main as cli_main
from langtyped.injection import aresource_scope
from langtyped.testing import GraphTestClient
from langtyped.web import create_trace_router


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class Settings(BaseModel):
    prefix: str = "cfg"


class Client:
    def __init__(self, label: str) -> None:
        self.label = label


class Repo:
    def __init__(self, label: str) -> None:
        self.label = label + "-repo"


events: list[str] = []


def get_settings() -> Settings:
    return Settings(prefix="dep")


def get_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Iterator[Client]:
    events.append(f"open:{settings.prefix}")
    try:
        yield Client(settings.prefix)
    finally:
        events.append(f"close:{settings.prefix}")


def get_repo(client: Annotated[Client, Depends(get_client)]) -> Repo:
    return Repo(client.label)


class AsyncClient:
    def __init__(self, label: str) -> None:
        self.label = label


async def get_async_client() -> AsyncIterator[AsyncClient]:
    events.append("aopen")
    try:
        yield AsyncClient("async")
    finally:
        events.append("aclose")


class DxState(TypedDict, total=False):
    question: Question
    answer: Answer
    note: str


def test_depends_provider_run_scope_nested_and_cleanup() -> None:
    builder = StateGraph(DxState)

    def first(
        question: Question, client: Annotated[Client, Depends(get_client)]
    ) -> Answer:
        events.append(f"first:{client.label}")
        return Answer(text=f"1:{question.text}:{client.label}")

    def second(
        answer: Answer,
        repo: Annotated[Repo, Depends(get_repo)],
        client: Annotated[Client, Depends(get_client)],
    ) -> Answer:
        events.append(f"second:{repo.label}:{client.label}")
        return Answer(text=f"{answer.text}|2:{repo.label}")

    builder.add_node("first", typed_node(first, state_schema=DxState))
    builder.add_node("second", typed_node(second, state_schema=DxState))
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    graph = builder.compile()

    events.clear()
    with resource_scope():
        state = graph.invoke({"question": {"text": "q"}})
    assert state["answer"] == Answer(text="1:q:dep|2:dep-repo")
    assert events == [
        "open:dep",
        "first:dep",
        "second:dep-repo:dep",
        "close:dep",
    ]

    # Without an active run scope each provider invocation is call-scoped and cleaned up.
    events.clear()
    plain = graph.invoke({"question": {"text": "q"}})
    assert plain["answer"] == Answer(text="1:q:dep|2:dep-repo")
    assert events == [
        "open:dep",
        "first:dep",
        "close:dep",
        "open:dep",
        "open:dep",
        "second:dep-repo:dep",
        "close:dep",
        "close:dep",
    ]

    # Static/callable overrides by provider or dependency type.
    fake = Client("fake")
    events.clear()
    with resource_scope({get_client: fake}):
        overridden = graph.invoke({"question": {"text": "q"}})
    assert "fake" in overridden["answer"].text
    assert "open:" not in "|".join(events)
    events.clear()
    with resource_scope({Client: Client("typed")}):
        typed_override = graph.invoke({"question": {"text": "q"}})
    assert "typed" in typed_override["answer"].text

    # Call-scoped providers are not cached even inside a run scope.
    call_count = 0

    def per_call() -> Client:
        nonlocal call_count
        call_count += 1
        return Client(f"call{call_count}")

    class PerCallState(TypedDict, total=False):
        question: Question
        answer: Answer

    b2 = StateGraph(PerCallState)

    def n1(
        question: Question, c: Annotated[Client, Depends(per_call, scope="call")]
    ) -> Answer:
        return Answer(text=c.label)

    def n2(
        answer: Answer, c: Annotated[Client, Depends(per_call, scope="call")]
    ) -> Answer:
        return Answer(text=f"{answer.text}|{c.label}")

    b2.add_node("n1", typed_node(n1, state_schema=PerCallState))
    b2.add_node("n2", typed_node(n2, state_schema=PerCallState))
    b2.add_edge(START, "n1")
    b2.add_edge("n1", "n2")
    b2.add_edge("n2", END)
    with resource_scope():
        result = b2.compile().invoke({"question": {"text": "x"}})
    assert result["answer"] == Answer(text="call1|call2")
    assert call_count == 2


def test_depends_provider_errors_async_and_router() -> None:
    class ErrorState(TypedDict, total=False):
        question: Question
        answer: Answer

    def fail() -> Client:
        raise RuntimeError("provider boom")

    def node(question: Question, c: Annotated[Client, Depends(fail)]) -> Answer:
        return Answer(text=c.label)

    builder = StateGraph(ErrorState)
    builder.add_node("n", typed_node(node, state_schema=ErrorState))
    builder.add_edge(START, "n")
    builder.add_edge("n", END)
    with pytest.raises(RuntimeError, match="provider boom"):
        builder.compile().invoke({"question": {"text": "x"}})

    def async_provider() -> Any:
        async def _value() -> Client:
            return Client("async")

        return _value()

    def bad_sync(
        question: Question, c: Annotated[Client, Depends(async_provider)]
    ) -> Answer:
        return Answer(text=c.label)

    b_bad = StateGraph(ErrorState)
    b_bad.add_node("n", typed_node(bad_sync, state_schema=ErrorState))
    b_bad.add_edge(START, "n")
    b_bad.add_edge("n", END)
    with pytest.raises(TypeError, match="async"):
        b_bad.compile().invoke({"question": {"text": "x"}})

    # Async generator dependency with awaited cleanup in aresource_scope.
    async def run_async() -> dict[str, Any]:
        async def async_answer(
            question: Question,
            client: Annotated[AsyncClient, Depends(get_async_client)],
        ) -> Answer:
            return Answer(text=f"{question.text}:{client.label}")

        b = StateGraph(ErrorState)
        b.add_node("n", typed_node(async_answer, state_schema=ErrorState))
        b.add_edge(START, "n")
        b.add_edge("n", END)
        g = b.compile()
        events.clear()
        async with aresource_scope():
            result = await g.ainvoke({"question": {"text": "a"}})
            assert events == ["aopen"]
        return result

    events.clear()
    result = asyncio.run(run_async())
    assert result["answer"] == Answer(text="a:async")
    assert events == ["aopen", "aclose"]

    # Router can use Depends too.
    class RoutedState(TypedDict, total=False):
        question: Question
        answer: Answer

    def choose(
        question: Question,
        client: Annotated[Client, Depends(get_client)],
    ) -> Literal["ok", "other"]:
        return "ok" if client.label == "dep" else "other"

    def ok(question: Question) -> Answer:
        return Answer(text="ok:" + question.text)

    def other(question: Question) -> Answer:
        return Answer(text="other:" + question.text)

    tg = TypedGraph(RoutedState)
    tg.typed_node(ok)
    tg.typed_node(other)
    b = StateGraph(RoutedState)
    b.add_node("start", lambda state: {})
    b.add_node("ok", typed_node(ok, state_schema=RoutedState))
    b.add_node("other", typed_node(other, state_schema=RoutedState))
    wrapped = tg.router(choose)
    b.add_edge(START, "start")
    b.add_conditional_edges("start", wrapped, {"ok": "ok", "other": "other"})
    b.add_edge("ok", END)
    b.add_edge("other", END)
    state = b.compile().invoke({"question": {"text": "q"}})
    assert state["answer"] == Answer(text="ok:q")
    # Direct path callable also resolves Depends when wrapped once.
    assert wrapped({"question": {"text": "q"}}) == "ok"


def test_typed_graph_node_alias_chain_contracts_and_test_client() -> None:
    @assistant_state(provenance_limit=10, outbox=True)
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    tg = TypedGraph(State, resources={Settings: Settings(prefix="cfg")})
    order: list[str] = []

    @tg.node(metadata={"layer": "first"})
    def start_node(question: Question) -> Answer:
        order.append("start")
        return Answer(text="a:" + question.text)

    @tg.node
    def end_node(answer: Answer) -> Answer:
        order.append("end")
        return Answer(text="b:" + answer.text)

    tg.chain(START, "start_node", "end_node", END)
    payload = tg.contracts()
    assert payload["name"] == "State"
    assert payload["provenance"] == "inline"
    assert payload["outbox"] == "on"
    assert {field["name"] for field in payload["fields"]} >= {"question", "answer"}
    assert all(
        not field["internal"]
        for field in payload["fields"]
        if field["name"] in {"question", "answer"}
    )
    nodes = {node["name"]: node for node in payload["nodes"]}
    assert nodes["start_node"]["kind"] == "node"
    assert nodes["start_node"]["inputs"][0]["channel"] == "question"
    assert nodes["end_node"]["outputs"][0]["channel"] == "answer"
    assert {"source": START, "target": "start_node"} in payload["edges"]
    assert {"source": "end_node", "target": END} in payload["edges"]
    assert any(item["key"] == "Settings" for item in payload["resources"])
    assert "__langtyped_provenance__" not in json.dumps(payload["input_schema"])
    json.loads(tg.contracts_json())

    with tg.test_client() as client:
        assert isinstance(client, GraphTestClient)
        result = client.invoke({"question": {"text": "hi"}})
        assert result["answer"] == Answer(text="b:a:hi")
        assert order == ["start", "end"]
        client.assert_state(result, answer=Answer(text="b:a:hi"))
        with pytest.raises(AssertionError, match="answer"):
            client.assert_state(result, answer=Answer(text="wrong"))
        history = client.history()
        assert history

        chunks = list(
            client.stream({"question": {"text": "stream"}}, stream_mode="values")
        )
        assert chunks and chunks[-1]["answer"] == Answer(text="b:a:stream")

        async_result = asyncio.run(client.ainvoke({"question": {"text": "async"}}))
        assert async_result["answer"] == Answer(text="b:a:async")
        async_chunks = asyncio.run(
            _collect(
                client.astream({"question": {"text": "astream"}}, stream_mode="values")
            )
        )
        assert async_chunks[-1]["answer"] == Answer(text="b:a:astream")

    # Contracts route + page are exposed by the trace router/dashboard.
    from fastapi import FastAPI

    from langtyped.tracing import TraceStore

    store = TraceStore(":memory:")
    app = FastAPI()
    app.include_router(create_trace_router(store, contracts=tg))
    try:
        with TestClient(app) as http:
            data = http.get("/api/contracts").json()
            assert data["available"] is True and data["name"] == "State"
            page = http.get("/contracts/")
            assert page.status_code == 200 and "Contracts" in page.text
            assert http.get("/contracts").status_code == 200
            assert "Contracts" in http.get("/traces").text
    finally:
        store.close()


async def _collect(async_iter: AsyncIterator[Any]) -> list[Any]:
    return [chunk async for chunk in async_iter]


def test_test_client_hitl_resume_and_trace(tmp_path: Any) -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    @assistant_state(provenance=False, outbox=False)
    class HitlState(TypedDict, total=False):
        question: Question
        answer: Answer

    class Approval(BaseModel):
        title: str

    class Decision(BaseModel):
        approved: bool

    tg = TypedGraph(HitlState)

    @tg.node
    def approve(question: Question) -> Answer:
        decision = ask(Approval(title="ok?"), response_model=Decision, kind="approval")
        return Answer(text=f"{question.text}:{decision.approved}")

    tg.chain(START, "approve", END)
    trace_file = tmp_path / "test-traces.db"
    client = tg.test_client(trace_store=str(trace_file))
    first = client.invoke({"question": {"text": "ship"}})
    assert first.get("__interrupt__")
    snapshot = client.get_state()
    assert snapshot.interrupts
    resumed = client.resume({"approved": True})
    assert resumed["answer"] == Answer(text="ship:True")
    assert client.trace_store is not None
    assert client.trace_store.list_traces()
    state = asyncio.run(_async_get_state(client))
    assert state.values["answer"] == Answer(text="ship:True")
    client.close()


async def _async_get_state(client: GraphTestClient) -> Any:
    return await client.aget_state()


def test_typed_graph_fastapi_and_cli_contracts_and_dev(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    tg = TypedGraph(DxState)

    @tg.node
    def answer(question: Question) -> Answer:
        return Answer(text="api:" + question.text)

    tg.chain(START, "answer", END)
    app = tg.fastapi(
        input_model=Question,
        output_field="answer",
        title="Dx App",
        trace_store=":memory:",
    )
    with TestClient(app) as http:
        page = http.get("/api/contracts").json()
        assert page["available"] is True
        assert http.get("/contracts/").status_code == 200
        sse = http.post("/api/chat", json={"message": "hi", "session_id": "s"})
        assert sse.status_code == 200
        assert "api:hi" in sse.text

    module_path = tmp_path / "dx_cli_app.py"
    module_path.write_text(
        """from typing import TypedDict
from langgraph.graph import END, START
from pydantic import BaseModel
from langtyped import TypedGraph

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
    return A(text="cli:" + question.text)

tg.chain(START, "answer", END)
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("dx_cli_app", None)
    assert cli_main(["contracts", "dx_cli_app:tg", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "S" and payload["nodes"][0]["name"] == "answer"
    assert cli_main(["contracts", "dx_cli_app:tg"]) == 0
    out = capsys.readouterr().out
    assert "S: 2 fields, 1 nodes" in out and "answer [node]" in out
    assert cli_main(["contracts", "missing_module:tg"]) == 2
    assert "cannot load contracts" in capsys.readouterr().err

    import uvicorn

    runs: list[dict[str, Any]] = []

    def fake_run(*args: Any, **kwargs: Any) -> None:
        runs.append({"args": args, "kwargs": kwargs})

    monkeypatch.setattr(uvicorn, "run", fake_run)
    try:
        assert cli_main(["dev", "dx_cli_app:tg", "--port", "9123"]) == 0
        assert len(runs[-1]["args"]) == 1
        assert runs[-1]["kwargs"]["port"] == 9123
        dev_app = runs[-1]["args"][0]
        assert dev_app is not None
        with TestClient(dev_app) as http:
            assert http.get("/api/contracts").json()["name"] == "S"
            assert http.get("/contracts/").status_code == 200

        assert cli_main(["dev", "dx_cli_app:tg", "--reload", "--port", "9124"]) == 0
        assert runs[-1]["args"] == ("langtyped.cli:_dev_app_factory",)
        assert runs[-1]["kwargs"]["factory"] is True
        assert runs[-1]["kwargs"]["reload"] is True
        assert runs[-1]["kwargs"]["port"] == 9124
        factory_app = _dev_app_factory()
        assert factory_app is not None
        assert cli_main(["dev", "missing_module:tg"]) == 2
        assert "cannot load dev target" in capsys.readouterr().err
    finally:
        os.environ.pop("LANGTYPED_DEV_TARGET", None)
        os.environ.pop("LANGTYPED_DEV_TRACES_DB", None)
        sys.modules.pop("dx_cli_app", None)
