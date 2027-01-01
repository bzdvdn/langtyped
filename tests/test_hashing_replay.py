from __future__ import annotations

import asyncio
import json
import math
import warnings
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, TypedDict

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict

from langtyped import ResourceRegistry, typed_node
from langtyped.graph import (
    audit_hash,
    provenance_report,
    state_hash,
    verify_provenance,
    verify_state_hash,
)
from langtyped.hashing import (
    CanonicalizationError,
    canonical_json,
    content_hash,
    domain_hash,
    verify_domain_hash,
)
from langtyped.replay import (
    CheckpointView,
    RecordingChatModel,
    RecordingTool,
    ReplayChatModel,
    ReplayMiss,
    ReplayTool,
    averify_run,
    checkpoint_history,
    state_at_checkpoint,
    verify_run,
)
from langtyped.state import (
    PROVENANCE_CHANNEL,
    bounded_provenance_reducer,
    canonical_hash,
    provenance_reducer,
)


class Question(BaseModel):
    text: str


class Evidence(BaseModel):
    source: str
    text: str


class Answer(BaseModel):
    text: str


class TimedModel(BaseModel):
    transient_fields: ClassVar[frozenset[str]] = frozenset({"ts", "nonce"})
    x: int
    ts: str = ""
    nonce: str = ""


class ProvenanceState(TypedDict, total=False):
    question: Question
    evidence: Evidence
    answer: Answer
    __langtyped_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]


def _build_provenance_graph():
    def retrieve(question: Question) -> Evidence:
        return Evidence(source="doc.md", text=question.text)

    def answer(evidence: Evidence) -> Answer:
        return Answer(text="A:" + evidence.text)

    builder = StateGraph(ProvenanceState)
    builder.add_node("retrieve", typed_node(retrieve, state_schema=ProvenanceState))
    builder.add_node("answer", typed_node(answer, state_schema=ProvenanceState))
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", END)
    return builder.compile()


def test_canonical_hashing_domains_transient_fields_and_errors() -> None:
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})

    answer = Answer(text="same")
    assert canonical_hash(answer) == canonical_hash({"text": "same"})
    assert content_hash(answer) == content_hash({"text": "same"})
    assert content_hash(answer) != content_hash(answer, domain="artifact-v1")
    assert content_hash(answer, domain="a") != content_hash(answer, domain="b")

    digest = domain_hash("test-domain", {"x": 1})
    assert digest.startswith("sha256:")
    assert verify_domain_hash(digest, "test-domain", {"x": 1}) is True
    assert verify_domain_hash(digest, "other-domain", {"x": 1}) is False
    assert verify_domain_hash(digest, "test-domain", {"x": 2}) is False

    timed_a = TimedModel(x=1, ts="2026-01-01", nonce="a")
    timed_b = TimedModel(x=1, ts="2030-01-01", nonce="b")
    assert canonical_hash(timed_a) == canonical_hash(timed_b)
    assert canonical_hash(timed_a) == canonical_hash({"x": 1})
    assert canonical_hash(TimedModel(x=2, ts="x", nonce="y")) != canonical_hash(timed_a)

    class Wrapper(BaseModel):
        inner: TimedModel

    assert canonical_hash(Wrapper(inner=TimedModel(x=1, ts="a", nonce="1"))) == (
        canonical_hash(Wrapper(inner=TimedModel(x=1, ts="b", nonce="2")))
    )

    with pytest.raises(CanonicalizationError):
        canonical_json({"bad": math.nan})
    with pytest.raises(CanonicalizationError):
        canonical_json({"bad": object()})


def test_frozen_models_are_lru_cached_but_mutable_are_not() -> None:
    from langtyped.state.provenance import _cached_model_hash

    class FrozenAnswer(BaseModel):
        model_config = ConfigDict(frozen=True)
        text: str

    _cached_model_hash.cache_clear()
    frozen = FrozenAnswer(text="cached")
    first = canonical_hash(frozen)
    assert first == canonical_hash({"text": "cached"})
    assert canonical_hash(frozen) == first
    info = _cached_model_hash.cache_info()
    assert info.hits >= 1
    assert info.misses == 1

    mutable = Answer(text="mutable")
    before = canonical_hash(mutable)
    mutable.text = "changed"
    assert canonical_hash(mutable) != before
    assert _cached_model_hash.cache_info().currsize == 1


def test_provenance_records_are_deterministic_and_state_hash_is_stable() -> None:
    graph = _build_provenance_graph()
    first_state = graph.invoke({"question": {"text": "q"}})
    second_state = graph.invoke({"question": {"text": "q"}})

    first_records = first_state[PROVENANCE_CHANNEL]
    second_records = second_state[PROVENANCE_CHANNEL]
    assert [r["id"] for r in first_records] == [r["id"] for r in second_records]
    assert all("task_id" not in record for record in first_records)
    assert first_records[0]["id"].startswith("retrieve:")
    assert first_state["answer"] == Answer(text="A:q")

    h1 = state_hash(first_state, ProvenanceState)
    h2 = state_hash(second_state, ProvenanceState)
    assert h1 == h2
    assert len(h1) == 64
    assert verify_state_hash(first_state, ProvenanceState, h1) is True
    assert verify_state_hash(first_state, ProvenanceState, "bad") is False
    assert (
        verify_state_hash(
            first_state,
            ProvenanceState,
            audit_hash(first_state, ProvenanceState),
            include_provenance=True,
        )
        is True
    )

    # Volatile fields and record ordering don't affect the fingerprint.
    noisy = dict(first_state)
    noisy[PROVENANCE_CHANNEL] = [
        {**record, "task_id": f"task-{index}", "created_at": "2026-01-01"}
        for index, record in enumerate(reversed(first_records))
    ]
    assert state_hash(noisy, ProvenanceState) == h1
    assert audit_hash(noisy, ProvenanceState) == audit_hash(
        first_state, ProvenanceState
    )
    assert audit_hash(first_state, ProvenanceState) != h1

    changed = graph.invoke({"question": {"text": "different"}})
    assert state_hash(changed, ProvenanceState) != h1
    assert state_hash(first_state, ProvenanceState, include_provenance=True) != h1
    assert state_hash(first_state, ProvenanceState) == state_hash(
        second_state, ProvenanceState
    )


def test_bounded_provenance_reducer_keeps_latest_records() -> None:
    reducer = bounded_provenance_reducer(2)
    records = [
        {"id": f"r{i}", "node": "n", "inputs": [], "outputs": []} for i in range(4)
    ]
    merged = reducer(records[:2], records[2:])
    assert [record["id"] for record in merged] == ["r2", "r3"]
    # Duplicate ids are deduplicated before slicing.
    assert [record["id"] for record in reducer(merged, [records[2], records[3]])] == [
        "r2",
        "r3",
    ]
    with pytest.raises(ValueError, match="limit"):
        bounded_provenance_reducer(0)


def test_provenance_report_and_verification() -> None:
    state = _build_provenance_graph().invoke({"question": {"text": "x"}})
    report = provenance_report(state, ProvenanceState, Answer)
    assert report.schema_version == 1
    assert report.state_hash == state_hash(state, ProvenanceState)
    assert report.target.channel == "answer"
    assert report.target.data_type == "Answer"
    assert report.target.produced_by == "answer"
    assert {entry.produced_by for entry in report.provenance} == {
        "retrieve",
        "",
    }
    assert len(report.relations) == 2
    assert report.sources == ("doc.md",)

    assert report.audit_hash == audit_hash(state, ProvenanceState)
    assert report.audit_hash != report.state_hash

    data = json.loads(report.to_json())
    assert data["target"]["sha256"] == report.target.sha256
    assert data["state_hash"] == report.state_hash
    assert data["audit_hash"] == report.audit_hash
    assert len(data["relations"]) == len(report.relations)
    markdown = report.to_markdown()
    assert markdown.startswith("# Provenance report")
    assert "state sha256" in markdown
    assert "doc.md" in markdown
    assert "produced by" in markdown

    assert verify_provenance(state, ProvenanceState, Answer) is True
    assert (
        verify_provenance(
            state,
            ProvenanceState,
            Answer,
            expected_state_hash=report.state_hash,
        )
        is True
    )
    assert (
        verify_provenance(state, ProvenanceState, Answer, expected_state_hash="wrong")
        is False
    )

    tampered = dict(state)
    tampered_records = [dict(record) for record in state[PROVENANCE_CHANNEL]]
    tampered_records[0]["inputs"] = [
        {**tampered_records[0]["inputs"][0], "hash": "0" * 64}
    ]
    tampered[PROVENANCE_CHANNEL] = tampered_records
    assert verify_provenance(tampered, ProvenanceState, Answer) is False
    assert state_hash(tampered, ProvenanceState) == report.state_hash
    assert audit_hash(tampered, ProvenanceState) != report.audit_hash


def test_multi_input_provenance_report_is_verifiable() -> None:
    class MultiState(TypedDict, total=False):
        question: Question
        evidence: Evidence
        answer: Answer
        __langtyped_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]

    def retrieve(question: Question) -> Evidence:
        return Evidence(source="doc.md", text=question.text)

    def answer(question: Question, evidence: Evidence) -> Answer:
        return Answer(text=f"{question.text}:{evidence.text}")

    builder = StateGraph(MultiState)
    builder.add_node("retrieve", typed_node(retrieve, state_schema=MultiState))
    builder.add_node("answer", typed_node(answer, state_schema=MultiState))
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", END)
    state = builder.compile().invoke({"question": {"text": "q"}})
    report = provenance_report(state, MultiState, Answer)
    assert len(report.relations) == 3
    assert verify_provenance(state, MultiState, Answer) is True
    assert (
        verify_provenance(
            state, MultiState, Answer, expected_state_hash=report.state_hash
        )
        is True
    )


def test_verify_run_detects_nondeterminism_and_supports_async() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    graph = _build_provenance_graph()
    report = verify_run(
        lambda: graph.invoke({"question": {"text": "same"}}),
        state_schema=ProvenanceState,
    )
    assert report.ok is True
    assert report.repeat == 2
    assert len(set(report.hashes)) == 1
    report.assert_ok()

    counter = {"n": 0}

    def unstable() -> dict[str, Any]:
        counter["n"] += 1
        return {"answer": Answer(text=f"run-{counter['n']}")}

    bad = verify_run(unstable, state_schema=State, repeat=3)
    assert bad.ok is False
    assert len(set(bad.hashes)) == 3
    with pytest.raises(AssertionError, match="diverged"):
        bad.assert_ok()
    with pytest.raises(ValueError, match="repeat"):
        verify_run(unstable, state_schema=State, repeat=1)

    async def async_run() -> dict[str, Any]:
        await asyncio.sleep(0)
        return {"question": {"text": "same"}}

    async_report = asyncio.run(
        averify_run(
            async_run,
            state_schema=ProvenanceState,
            repeat=2,
        )
    )
    assert async_report.ok is True
    sync_with_async = verify_run(async_run, state_schema=ProvenanceState, repeat=2)
    assert sync_with_async.ok is True


def test_recording_and_replaying_chat_model_with_bind_tools(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up an order status."""
        return f"{order_id}:delivered"

    inner = FakeListChatModel(responses=["plain answer", "tool answer"])
    recorder = RecordingChatModel(inner, path)
    first = recorder.invoke("hello")
    assert first.content == "plain answer"
    bound = recorder.bind_tools([lookup_order])
    second = bound.invoke("where is my order")
    assert second.content == "tool answer"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2

    replay = ReplayChatModel(path)
    assert replay.invoke("hello").content == "plain answer"
    replay_bound = replay.bind_tools([lookup_order])
    assert replay_bound.invoke("where is my order").content == "tool answer"

    with pytest.raises(ReplayMiss, match="diverged"):
        replay.invoke("unseen prompt")
    with pytest.raises(ReplayMiss):
        replay.bind_tools([]).invoke("where is my order")

    labelled_path = tmp_path / "labelled.jsonl"
    recorded_label = RecordingChatModel(
        FakeListChatModel(responses=["labelled"]),
        labelled_path,
        model_label="model-a",
    )
    assert recorded_label.invoke("hi").content == "labelled"
    with pytest.raises(ReplayMiss):
        ReplayChatModel(labelled_path, model_label="model-b").invoke("hi")
    assert (
        ReplayChatModel(labelled_path, model_label="model-a").invoke("hi").content
        == "labelled"
    )


def test_replay_model_injected_via_resource_registry_and_stable_state_hash(
    tmp_path,
) -> None:
    path = tmp_path / "graph-calls.jsonl"

    class State(TypedDict, total=False):
        question: Question
        answer: Answer
        __langtyped_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]

    def answer(question: Question, llm: BaseChatModel) -> Answer:
        return Answer(text=str(llm.invoke(question.text).content))

    def build(llm: BaseChatModel):
        registry = ResourceRegistry()
        registry.register(BaseChatModel, llm)
        builder = StateGraph(State)
        builder.add_node(
            "answer",
            typed_node(answer, state_schema=State, registry=registry),
        )
        builder.add_edge(START, "answer")
        builder.add_edge("answer", END)
        return builder.compile()

    inner = FakeListChatModel(responses=["recorded answer"])
    recorded_graph = build(RecordingChatModel(inner, path))
    recorded = recorded_graph.invoke({"question": {"text": "q"}})
    assert recorded["answer"] == Answer(text="recorded answer")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1

    replay_graph = build(ReplayChatModel(path))
    replayed = replay_graph.invoke({"question": {"text": "q"}})
    assert replayed["answer"] == recorded["answer"]
    assert state_hash(replayed, State) == state_hash(recorded, State)
    assert verify_provenance(replayed, State, Answer) is True
    with pytest.raises(ReplayMiss):
        replay_graph.invoke({"question": {"text": "different"}})


def test_record_replay_tool_calls_usage_and_async_model(tmp_path) -> None:
    class ToolCallingModel(BaseChatModel):
        calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "tool-call-fake"

        def _generate(
            self,
            messages: Any,
            stop: Any = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.calls += 1
            message = AIMessage(
                content="calling tool",
                tool_calls=[
                    {
                        "name": "lookup_order",
                        "args": {"order_id": "ORD-1"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "total_tokens": 10,
                },
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

    path = tmp_path / "tool-calls.jsonl"
    inner = ToolCallingModel()
    recorder = RecordingChatModel(inner, path)
    recorded = recorder.invoke("find ORD-1")
    assert recorded.tool_calls[0]["name"] == "lookup_order"
    assert recorded.tool_calls[0]["args"] == {"order_id": "ORD-1"}
    assert inner.calls == 1

    replay = ReplayChatModel(path)
    replayed = replay.invoke("find ORD-1")
    assert replayed.tool_calls[0]["name"] == "lookup_order"
    assert replayed.tool_calls[0]["args"] == {"order_id": "ORD-1"}
    assert replayed.usage_metadata == {
        "input_tokens": 7,
        "output_tokens": 3,
        "total_tokens": 10,
    }
    assert inner.calls == 1  # replay never calls the real model

    async_path = tmp_path / "async-calls.jsonl"
    async_inner = FakeListChatModel(responses=["async response"])
    async_recorder = RecordingChatModel(async_inner, async_path)
    assert asyncio.run(async_recorder.ainvoke("async hi")).content == "async response"
    async_replay = ReplayChatModel(async_path)
    assert asyncio.run(async_replay.ainvoke("async hi")).content == "async response"


def test_record_replay_tools_fifo_exception_and_miss(tmp_path) -> None:
    calls = {"count": 0}

    @tool
    def counter_tool(label: str) -> str:
        """Incrementing tool for FIFO replay testing."""
        calls["count"] += 1
        return f"{label}:{calls['count']}"

    @tool
    def fragile_tool(value: str) -> str:
        """Failing tool."""
        raise ValueError(f"boom:{value}")

    path = tmp_path / "tools.jsonl"
    rec_counter = RecordingTool(counter_tool, path)
    assert rec_counter.invoke({"label": "x"}) == "x:1"
    assert rec_counter.invoke({"label": "x"}) == "x:2"
    rec_fragile = RecordingTool(fragile_tool, path)
    with pytest.raises(ValueError, match="boom:bad"):
        rec_fragile.invoke({"value": "bad"})
    assert rec_counter.name == "counter_tool"
    assert "Incrementing tool" in rec_counter.description

    calls_before = calls["count"]
    replay_counter = ReplayTool(counter_tool, path)
    assert replay_counter.invoke({"label": "x"}) == "x:1"
    assert replay_counter.invoke({"label": "x"}) == "x:2"
    assert calls["count"] == calls_before  # replay never runs the real tool
    with pytest.raises(ReplayMiss, match="was not recorded"):
        replay_counter.invoke({"label": "x"})
    with pytest.raises(ReplayMiss):
        replay_counter.invoke({"label": "other"})

    replay_fragile = ReplayTool(fragile_tool, path)
    with pytest.raises(RuntimeError, match="replayed tool error: ValueError: boom:bad"):
        replay_fragile.invoke({"value": "bad"})


def test_checkpoint_history_and_state_at_checkpoint_do_not_reexecute() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    calls: list[str] = []

    def answer(question: Question) -> Answer:
        calls.append(question.text)
        return Answer(text="A:" + question.text)

    builder = StateGraph(State)
    builder.add_node("answer", typed_node(answer, state_schema=State))
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "replay-thread"}}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph.invoke({"question": {"text": "one"}}, config)
        graph.invoke({"question": {"text": "two"}}, config)
        assert calls == ["one", "two"]
        history = checkpoint_history(graph, config, state_schema=State)
        assert history
        assert all(isinstance(view, CheckpointView) for view in history)
        assert all(
            view.state_hash == state_hash(view.values, State) for view in history
        )
        first_answer_view = next(
            view
            for view in history
            if view.values.get("answer") == Answer(text="A:one")
        )
        latest_view = next(
            view
            for view in history
            if view.values.get("answer") == Answer(text="A:two")
        )
        assert latest_view.values["answer"] == Answer(text="A:two")

        reconstructed = state_at_checkpoint(
            graph,
            config,
            first_answer_view.checkpoint_id,
            state_schema=State,
        )
        assert reconstructed is not None
        assert reconstructed.values["answer"] == Answer(text="A:one")
        assert reconstructed.state_hash == first_answer_view.state_hash
        assert calls == ["one", "two"]  # reading checkpoints never runs nodes
        assert len(checkpoint_history(graph, config, state_schema=State, limit=2)) == 2
        assert (
            state_at_checkpoint(graph, config, "missing-checkpoint", state_schema=State)
            is None
        )


def test_checkpoint_history_state_hash_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    import langtyped.replay.checkpoints as checkpoints_mod

    class LazyState(TypedDict, total=False):
        question: Question
        answer: Answer

    def answer(question: Question) -> Answer:
        return Answer(text="lazy:" + question.text)

    builder = StateGraph(LazyState)
    builder.add_node("answer", typed_node(answer, state_schema=LazyState))
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "lazy-hash"}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph.invoke({"question": {"text": "one"}}, config)
    calls: list[int] = []
    real = checkpoints_mod.state_hash

    def spy(values: Mapping[str, Any], schema: type[Any], **kwargs: Any) -> str:
        calls.append(1)
        return real(values, schema, **kwargs)

    monkeypatch.setattr(checkpoints_mod, "state_hash", spy)
    views = checkpoint_history(graph, config, state_schema=LazyState)
    assert views
    assert calls == []
    first_hash = views[0].state_hash
    assert len(calls) == 1
    assert views[0].state_hash == first_hash
    assert len(calls) == 1
