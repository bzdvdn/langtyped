from __future__ import annotations

import asyncio
import operator
import warnings
from typing import Annotated, Any, Literal, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

from langtyped import Channel, Relate, ask, typed_node
from langtyped.errors import ContractError, MissingInputError
from langtyped.graph import state_provenance
from langtyped.state import PROVENANCE_CHANNEL, provenance_reducer
from langtyped.streaming import emit, parse_event


class Question(BaseModel):
    text: str


class Evidence(BaseModel):
    source: str
    text: str


class Answer(BaseModel):
    text: str


class Progress(BaseModel):
    step: str
    pct: int


class ApprovalRequest(BaseModel):
    question: str


class ApprovalDecision(BaseModel):
    approved: bool
    note: str = ""


class ProvenanceState(TypedDict, total=False):
    question: Question
    evidence: Annotated[list[Evidence], operator.add]
    answer: Answer
    __langtyped_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]


def test_fan_in_provenance_and_state_provenance_query() -> None:
    def retrieve_a(question: Question) -> Evidence:
        return Evidence(source="a", text="A:" + question.text)

    def retrieve_b(question: Question) -> Evidence:
        return Evidence(source="b", text="B:" + question.text)

    def answer(
        question: Question,
        evidence: Annotated[list[Evidence], Relate("supported_by")],
    ) -> Answer:
        return Answer(text="|".join(sorted(e.source for e in evidence)))

    builder = StateGraph(ProvenanceState)
    builder.add_node(
        "retrieve_a",
        typed_node(retrieve_a, state_schema=ProvenanceState),
    )
    builder.add_node(
        "retrieve_b",
        typed_node(retrieve_b, state_schema=ProvenanceState),
    )
    builder.add_node(
        "answer",
        typed_node(answer, state_schema=ProvenanceState),
    )
    builder.add_edge(START, "retrieve_a")
    builder.add_edge(START, "retrieve_b")
    builder.add_edge("retrieve_a", "answer")
    builder.add_edge("retrieve_b", "answer")
    builder.add_edge("answer", END)
    graph = builder.compile()
    state = graph.invoke({"question": {"text": "x"}})
    assert [item.source for item in state["evidence"]] == ["a", "b"]
    assert state["answer"] == Answer(text="a|b")
    assert PROVENANCE_CHANNEL in state
    assert len(state[PROVENANCE_CHANNEL]) == 3

    graph_view = state_provenance(state, ProvenanceState, Answer)
    supported = [edge for edge in graph_view.edges if edge.relation == "supported_by"]
    assert len(supported) == 2
    assert {graph_view.value(edge.target).source for edge in supported} == {
        "a",
        "b",
    }
    derived = [edge for edge in graph_view.edges if edge.relation == "derived_from"]
    assert any(
        edge.source.type == "Answer" and edge.target.type == "Question"
        for edge in derived
    )
    assert graph_view.value(graph_view.target) == Answer(text="a|b")
    same_by_name = state_provenance(state, ProvenanceState, "answer")
    assert same_by_name.target == graph_view.target
    same_by_value = state_provenance(state, ProvenanceState, state["answer"])
    assert same_by_value.target == graph_view.target


def test_command_escape_hatch_records_provenance() -> None:
    def route(question: Question) -> Command[Literal["reply"]]:
        return Command(
            goto="reply",
            update={"answer": Answer(text="routed:" + question.text)},
        )

    def reply(answer: Answer) -> Answer:
        return Answer(text="reply:" + answer.text)

    builder = StateGraph(ProvenanceState)
    builder.add_node("route", typed_node(route, state_schema=ProvenanceState))
    builder.add_node("reply", typed_node(reply, state_schema=ProvenanceState))
    builder.add_edge(START, "route")
    builder.add_edge("reply", END)
    graph = builder.compile()
    state = graph.invoke({"question": {"text": "q"}})
    assert state["answer"] == Answer(text="reply:routed:q")
    records = state[PROVENANCE_CHANNEL]
    route_record = next(item for item in records if item["node"] == "route")
    assert route_record["outputs"][0]["channel"] == "answer"
    provenance = state_provenance(state, ProvenanceState, Answer)
    assert len(provenance.edges) == 2
    assert all(edge.relation == "derived_from" for edge in provenance.edges)


def test_raw_node_mixes_with_typed_nodes() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    def seed(question: Question) -> Answer:
        return Answer(text=question.text)

    def raw_upper(state: dict[str, Any]) -> dict[str, Any]:
        return {"answer": Answer(text=state["answer"].text.upper())}

    def final(answer: Answer) -> Answer:
        return Answer(text="final:" + answer.text)

    builder = StateGraph(State)
    builder.add_node("seed", typed_node(seed, state_schema=State))
    builder.add_node("raw_upper", raw_upper)
    builder.add_node("final", typed_node(final, state_schema=State))
    builder.add_edge(START, "seed")
    builder.add_edge("seed", "raw_upper")
    builder.add_edge("raw_upper", "final")
    builder.add_edge("final", END)
    graph = builder.compile()
    state = graph.invoke({"question": {"text": "hi"}})
    assert state["answer"] == Answer(text="final:HI")


def test_same_model_fields_require_channels_and_condition_works() -> None:
    class TwoState(TypedDict, total=False):
        question: Question
        draft: Answer
        final: Answer
        route: str

    def draft_answer(question: Question) -> Annotated[Answer, Channel("draft")]:
        return Answer(text="draft:" + question.text)

    def classify(
        draft: Annotated[Answer, Channel("draft")],
    ) -> Annotated[str, Channel("route")]:
        return "approve" if "good" in draft.text else "reject"

    def final_answer(
        draft: Annotated[Answer, Channel("draft")],
    ) -> Annotated[Answer, Channel("final")]:
        return Answer(text="final:" + draft.text)

    def reject_answer(question: Question) -> Annotated[Answer, Channel("final")]:
        return Answer(text="reject:" + question.text)

    def pick(state: dict[str, Any]) -> str:
        return str(state["route"])

    builder = StateGraph(TwoState)
    builder.add_node(
        "draft_answer",
        typed_node(draft_answer, state_schema=TwoState),
    )
    builder.add_node("classify", typed_node(classify, state_schema=TwoState))
    builder.add_node(
        "final_answer",
        typed_node(final_answer, state_schema=TwoState),
    )
    builder.add_node(
        "reject_answer",
        typed_node(reject_answer, state_schema=TwoState),
    )
    builder.add_edge(START, "draft_answer")
    builder.add_edge("draft_answer", "classify")
    builder.add_conditional_edges(
        "classify",
        pick,
        {"approve": "final_answer", "reject": "reject_answer"},
    )
    builder.add_edge("final_answer", END)
    builder.add_edge("reject_answer", END)
    graph = builder.compile()

    approved = graph.invoke({"question": {"text": "good news"}})
    assert approved["final"] == Answer(text="final:draft:good news")
    assert approved["draft"] == Answer(text="draft:good news")
    rejected = graph.invoke({"question": {"text": "bad news"}})
    assert rejected["final"] == Answer(text="reject:bad news")

    with pytest.raises(ValueError, match="Several state fields"):
        state_provenance(approved, TwoState, Answer)
    assert state_provenance(approved, TwoState, "final").target.channel == "final"

    def ambiguous(question: Question) -> Answer:
        return Answer(text=question.text)

    with pytest.raises(ContractError, match="several state fields match type"):
        typed_node(ambiguous, state_schema=TwoState)

    def by_param_name(draft: Answer) -> Answer:
        # Input binds by parameter name, but the return is still ambiguous.
        return Answer(text=draft.text)

    with pytest.raises(ContractError, match="several state fields match type"):
        typed_node(by_param_name, state_schema=TwoState)


def test_typed_ask_interrupt_and_resume_with_checkpointer() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    def approve(question: Question) -> Answer:
        decision = ask(
            ApprovalRequest(question="Approve " + question.text + "?"),
            response_model=ApprovalDecision,
            kind="approval",
        )
        return Answer(text=f"{question.text}:{decision.approved}:{decision.note}")

    builder = StateGraph(State)
    builder.add_node("approve", typed_node(approve, state_schema=State))
    builder.add_edge(START, "approve")
    builder.add_edge("approve", END)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = builder.compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "ask-1"}}
        first = graph.invoke({"question": {"text": "refund"}}, config)
        assert first["__interrupt__"][0].value == {
            "kind": "approval",
            "request": {"question": "Approve refund?"},
        }
        resumed = graph.invoke(Command(resume={"approved": True, "note": "ok"}), config)
        assert resumed["answer"] == Answer(text="refund:True:ok")

        bad_config = {"configurable": {"thread_id": "ask-2"}}
        graph.invoke({"question": {"text": "x"}}, bad_config)
        with pytest.raises(ValidationError):
            graph.invoke(Command(resume={"approved": "not-a-bool"}), bad_config)


def test_typed_ask_without_response_model_returns_raw() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    def approve(question: Question) -> Answer:
        raw = ask(ApprovalRequest(question="?"))
        return Answer(text=str(raw))

    builder = StateGraph(State)
    builder.add_node("approve", typed_node(approve, state_schema=State))
    builder.add_edge(START, "approve")
    builder.add_edge("approve", END)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = builder.compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "raw-1"}}
        first = graph.invoke({"question": {"text": "x"}}, config)
        assert first["__interrupt__"][0].value == {"question": "?"}
        resumed = graph.invoke(Command(resume="free text"), config)
        assert resumed["answer"] == Answer(text="free text")


def test_emit_custom_stream_and_parse_event_sync_and_async() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    def work(question: Question) -> Answer:
        emit(Progress(step="start", pct=0))
        emit(Progress(step="done", pct=100))
        return Answer(text=question.text)

    builder = StateGraph(State)
    builder.add_node("work", typed_node(work, state_schema=State))
    builder.add_edge(START, "work")
    builder.add_edge("work", END)
    graph = builder.compile()
    chunks = list(graph.stream({"question": {"text": "x"}}, stream_mode="custom"))
    assert chunks == [
        {"step": "start", "pct": 0},
        {"step": "done", "pct": 100},
    ]
    assert [parse_event(Progress, chunk) for chunk in chunks] == [
        Progress(step="start", pct=0),
        Progress(step="done", pct=100),
    ]
    updates = list(graph.stream({"question": {"text": "x"}}, stream_mode="updates"))
    assert any("work" in chunk for chunk in updates)

    async def async_work(question: Question) -> Answer:
        emit(Progress(step="async", pct=50))
        return Answer(text=question.text)

    async_builder = StateGraph(State)
    async_builder.add_node("async_work", typed_node(async_work, state_schema=State))
    async_builder.add_edge(START, "async_work")
    async_builder.add_edge("async_work", END)
    async_graph = async_builder.compile()

    async def collect() -> list[Progress]:
        events: list[Progress] = []
        async for chunk in async_graph.astream(
            {"question": {"text": "x"}}, stream_mode="custom"
        ):
            events.append(parse_event(Progress, chunk))
        return events

    assert asyncio.run(collect()) == [Progress(step="async", pct=50)]


def test_typed_node_validation_and_missing_input_errors() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer
        note: str

    def missing_return(question: Question):  # type: ignore[no-untyped-def]
        return Answer(text=question.text)

    with pytest.raises(ContractError, match="missing return annotation"):
        typed_node(missing_return, state_schema=State)

    def scalar_param(question: Question, text: str) -> Answer:
        return Answer(text=text)

    with pytest.raises(ContractError, match="scalar type str"):
        typed_node(scalar_param, state_schema=State)

    def non_model_collection(question: Question, words: list[str]) -> Answer:
        return Answer(text=" ".join(words))

    with pytest.raises(ContractError, match="collection of str"):
        typed_node(non_model_collection, state_schema=State)

    def missing_field(question: Question) -> Evidence:
        return Evidence(source="s", text=question.text)

    with pytest.raises(ContractError, match="no field of this type"):
        typed_node(missing_field, state_schema=State)

    class SingleState(TypedDict, total=False):
        question: Question
        answer: Answer

    def list_output(question: Question) -> list[Answer]:
        return [Answer(text=question.text)]

    with pytest.raises(ContractError, match="returns a list"):
        typed_node(list_output, state_schema=SingleState)

    def answer(question: Question) -> Answer:
        return Answer(text=question.text)

    builder = StateGraph(SingleState)
    builder.add_node("answer", typed_node(answer, state_schema=SingleState))
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    graph = builder.compile()
    with pytest.raises(MissingInputError, match="state field 'question'"):
        graph.invoke({})


def test_typed_node_without_provenance_skips_ref_hashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import langtyped.graph.wrapper as wrapper

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ref hashing should be skipped without provenance")

    monkeypatch.setattr(wrapper, "make_ref", boom)
    monkeypatch.setattr(wrapper, "build_provenance_record", boom)

    class PlainState(TypedDict, total=False):
        question: Question
        answer: Answer

    def answer(question: Question) -> Answer:
        return Answer(text=question.text)

    builder = StateGraph(PlainState)
    builder.add_node("answer", typed_node(answer, state_schema=PlainState))
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    state = builder.compile().invoke({"question": {"text": "no provenance"}})
    assert state["question"] == {"text": "no provenance"}
    assert state["answer"] == Answer(text="no provenance")
