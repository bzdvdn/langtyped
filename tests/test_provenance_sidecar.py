from __future__ import annotations

import asyncio
import operator
from typing import Annotated, Any, Literal, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, TypeAdapter

from langtyped import TypedGraph, assistant_state, typed_node
from langtyped.graph import (
    provenance_report,
    state_hash,
    state_provenance,
    verify_provenance,
)
from langtyped.graph.provenance_query import provenance_record_count
from langtyped.state import (
    PROVENANCE_CHANNEL,
    SqliteProvenanceStore,
    open_provenance_store,
    sidecar_heads,
    sidecar_provenance_reducer,
)


class Question(BaseModel):
    text: str


class Evidence(BaseModel):
    source: str
    text: str


class Step(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


def test_sidecar_linear_chain_keeps_state_small_and_verifies(tmp_path: Any) -> None:
    store = SqliteProvenanceStore(tmp_path / "provenance.db")
    try:

        @assistant_state(provenance="sidecar", provenance_store=store, outbox=False)
        class State(TypedDict, total=False):
            question: Question
            step: Step
            answer: Answer

        tg = TypedGraph(State)

        @tg.typed_node
        def one(question: Question) -> Step:
            return Step(text=question.text + "-step")

        @tg.typed_node
        def two(step: Step) -> Answer:
            return Answer(text=step.text + "-answer")

        tg.add_edge(START, "one").add_edge("one", "two").add_edge("two", END)
        graph = tg.compile(checkpointer=InMemorySaver())

        schema_props = TypeAdapter(State).json_schema()["properties"]
        assert PROVENANCE_CHANNEL not in schema_props
        assert PROVENANCE_CHANNEL not in graph.get_input_jsonschema()["properties"]
        assert PROVENANCE_CHANNEL not in graph.get_output_jsonschema()["properties"]

        config = {"configurable": {"thread_id": "sidecar-linear"}}
        state = graph.invoke({"question": {"text": "hi"}}, config)
        assert state["answer"] == Answer(text="hi-step-answer")
        ledger = state[PROVENANCE_CHANNEL]
        assert isinstance(ledger, dict)
        assert ledger["mode"] == "sidecar"
        assert len(ledger["heads"]) == 1
        assert len(store.get_records(ledger["heads"])) == 1

        # The checkpoint stores only the tiny ledger, not full provenance records.
        snapshot = graph.get_state(config)
        assert snapshot.values[PROVENANCE_CHANNEL] == ledger

        records = provenance_record_count(state, State)
        assert records == 2

        view = state_provenance(state, State, Answer)
        assert view.target.channel == "answer"
        assert {edge.target.channel for edge in view.edges} == {"step", "question"}
        assert view.value(view.target) == Answer(text="hi-step-answer")

        report = provenance_report(state, State, Answer)
        assert report.state_hash == state_hash(state, State)
        assert len(report.relations) == 2
        assert verify_provenance(state, State, Answer) is True
        assert (
            verify_provenance(
                state, State, Answer, expected_state_hash=report.state_hash
            )
            is True
        )

        tampered = dict(state)
        tampered["answer"] = Answer(text="tampered")
        assert (
            verify_provenance(
                tampered, State, Answer, expected_state_hash=report.state_hash
            )
            is False
        )
    finally:
        store.close()


def test_sidecar_parallel_heads_and_fan_in(tmp_path: Any) -> None:
    store = SqliteProvenanceStore(tmp_path / "parallel.db")
    try:

        def retrieve_a(question: Question) -> Evidence:
            return Evidence(source="a", text="A:" + question.text)

        def retrieve_b(question: Question) -> Evidence:
            return Evidence(source="b", text="B:" + question.text)

        def join(evidence: list[Evidence]) -> Answer:
            return Answer(text="|".join(sorted(item.source for item in evidence)))

        @assistant_state(provenance="sidecar", provenance_store=store, outbox=False)
        class FanInState(TypedDict, total=False):
            question: Question
            evidence: Annotated[list[Evidence], operator.add]
            answer: Answer

        builder = StateGraph(FanInState)
        builder.add_node("retrieve_a", typed_node(retrieve_a, state_schema=FanInState))
        builder.add_node("retrieve_b", typed_node(retrieve_b, state_schema=FanInState))
        builder.add_node("join", typed_node(join, state_schema=FanInState))
        builder.add_edge(START, "retrieve_a")
        builder.add_edge(START, "retrieve_b")
        builder.add_edge("retrieve_a", "join")
        builder.add_edge("retrieve_b", "join")
        builder.add_edge("join", END)
        graph = builder.compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "sidecar-parallel"}}

        state = graph.invoke({"question": {"text": "x"}}, config)
        assert state["answer"] == Answer(text="a|b")
        ledger = state[PROVENANCE_CHANNEL]
        assert len(ledger["heads"]) == 1

        # After the parallel superstep both sibling records are frontier heads.
        history = list(graph.get_state_history(config))
        assert any(
            len(sidecar_heads(item.values.get(PROVENANCE_CHANNEL))) == 2
            for item in history
        )

        view = state_provenance(state, FanInState, Answer)
        by_source = {
            view.value(edge.target).source
            for edge in view.edges
            if edge.target.type == "Evidence"
        }
        assert by_source == {"a", "b"}
        assert verify_provenance(state, FanInState, Answer) is True
    finally:
        store.close()


def test_sidecar_reducer_is_idempotent_and_ordered() -> None:
    update_one = {"record_id": "r1", "parents": []}
    first = sidecar_provenance_reducer(None, update_one)
    assert sidecar_heads(first) == ["r1"]
    # Re-applying the same update is a no-op on the frontier.
    assert sidecar_provenance_reducer(first, update_one) == first

    left = sidecar_provenance_reducer(None, update_one)
    update_two = {"record_id": "r2", "parents": ["r1"]}
    merged = sidecar_provenance_reducer(left, update_two)
    assert sidecar_heads(merged) == ["r2"]
    assert sidecar_provenance_reducer(merged, update_two) == merged

    branch_a = {"record_id": "a", "parents": ["r2"]}
    branch_b = {"record_id": "b", "parents": ["r2"]}
    both = sidecar_provenance_reducer(merged, [branch_a, branch_b])
    assert sidecar_heads(both) == ["a", "b"]
    joined = sidecar_provenance_reducer(both, {"record_id": "c", "parents": ["a", "b"]})
    assert sidecar_heads(joined) == ["c"]


def test_sidecar_command_update_records_provenance(tmp_path: Any) -> None:
    store = SqliteProvenanceStore(tmp_path / "command.db")
    try:

        @assistant_state(provenance="sidecar", provenance_store=store, outbox=False)
        class State(TypedDict, total=False):
            question: Question
            answer: Answer

        def route(question: Question) -> Command[Literal["reply"]]:
            return Command(
                goto="reply",
                update={"answer": Answer(text="routed:" + question.text)},
            )

        def reply(answer: Answer) -> Answer:
            return Answer(text="reply:" + answer.text)

        builder = StateGraph(State)
        builder.add_node("route", typed_node(route, state_schema=State))
        builder.add_node("reply", typed_node(reply, state_schema=State))
        builder.add_edge(START, "route")
        builder.add_edge("reply", END)
        graph = builder.compile()
        state = graph.invoke({"question": {"text": "q"}})
        assert state["answer"] == Answer(text="reply:routed:q")
        assert provenance_record_count(state, State) == 2
        assert verify_provenance(state, State, Answer) is True
    finally:
        store.close()


def test_sidecar_async_node_and_validation(tmp_path: Any) -> None:
    store = SqliteProvenanceStore(tmp_path / "async.db")
    try:

        @assistant_state(provenance="sidecar", provenance_store=store, outbox=False)
        class State(TypedDict, total=False):
            question: Question
            answer: Answer

        async def answer(question: Question) -> Answer:
            await asyncio.sleep(0)
            return Answer(text="async:" + question.text)

        builder = StateGraph(State)
        builder.add_node("answer", typed_node(answer, state_schema=State))
        builder.add_edge(START, "answer")
        builder.add_edge("answer", END)
        graph = builder.compile()
        state = asyncio.run(graph.ainvoke({"question": {"text": "hi"}}))
        assert state["answer"] == Answer(text="async:hi")
        assert verify_provenance(state, State, Answer) is True

        with pytest.raises(ValueError, match="requires provenance_store"):
            assistant_state(provenance="sidecar", outbox=False)
        with pytest.raises(ValueError, match="provenance_limit"):
            assistant_state(
                provenance="sidecar",
                provenance_store=store,
                provenance_limit=10,
                outbox=False,
            )
        with pytest.raises(ValueError, match="provenance_reducer"):
            assistant_state(
                provenance="sidecar",
                provenance_store=store,
                provenance_reducer=lambda left, right: [],
                provenance_limit=100,
                outbox=False,
            )
        with pytest.raises(ValueError, match="requires provenance='sidecar'"):
            assistant_state(provenance_limit=5, provenance_store=store)
        with pytest.raises(ValueError, match="provenance must be"):
            assistant_state(provenance="bad")  # type: ignore[arg-type]
    finally:
        store.close()


def test_sqlite_provenance_store_contract(tmp_path: Any) -> None:
    path = tmp_path / "store.db"
    store = SqliteProvenanceStore(path)
    try:
        record = {"id": "n1:abc", "node": "n1", "inputs": [], "outputs": []}
        store.put_record(record, thread_id="t1")
        store.put_record(record)
        assert store.get_record("n1:abc") == record
        assert store.get_record("missing") is None
        store.put_record({"id": "n1:def", "node": "n1"})
        assert set(store.get_records(["n1:abc", "n1:def", "missing"])) == {
            "n1:abc",
            "n1:def",
        }
        with pytest.raises(ValueError, match="non-empty id"):
            store.put_record({"node": "bad"})
        with pytest.raises(ValueError, match="requires"):
            store.prune()
        with pytest.raises(ValueError, match="max_age_days"):
            store.prune(max_age_days=0)
        with pytest.raises(ValueError, match="keep_last"):
            store.prune(keep_last=-1)
        assert store.prune(keep_last=1) == 1
        assert store.get_record("n1:abc") is None
        assert store.get_record("n1:def") is not None
    finally:
        store.close()
    # Reopen persists records and close is idempotent.
    reopened = open_provenance_store(path)
    assert isinstance(reopened, SqliteProvenanceStore)
    try:
        assert reopened.get_record("n1:def") is not None
        assert reopened.prune(max_age_days=30) == 0
    finally:
        reopened.close()
        reopened.close()
    with pytest.raises(TypeError, match="ProvenanceStore"):
        open_provenance_store(123)  # type: ignore[arg-type]
