from __future__ import annotations

import asyncio
import warnings
from typing import Annotated, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from langtyped import ResourceRegistry, TypedGraph, resource_scope
from langtyped.errors import ContractError, MissingDispatcherError
from langtyped.outbox import Outbox, OutboxAction, outbox_actions, outbox_reducer


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class LLM:
    def complete(self, prompt: str) -> str:
        return "LLM:" + prompt


class Client:
    def __init__(self, label: str) -> None:
        self.label = label
        self.calls = 0

    def use(self) -> str:
        self.calls += 1
        return f"{self.label}:{self.calls}"


class BasicState(TypedDict, total=False):
    question: Question
    answer: Answer


class RequestContext(BaseModel):
    request_id: str


class OutboxState(TypedDict, total=False):
    question: Question
    answer: Answer
    __langtyped_outbox__: Annotated[list[OutboxAction], outbox_reducer]


def test_typed_graph_reuses_schema_resources_and_node_decorator() -> None:
    registry = ResourceRegistry()
    llm = LLM()
    graph_def = TypedGraph(BasicState, registry=registry)
    assert graph_def.register(LLM, llm) is graph_def
    assert graph_def.registry is registry
    assert isinstance(graph_def.builder, StateGraph)

    @graph_def.typed_node
    def draft(question: Question, llm: LLM) -> Answer:
        """Draft an answer."""
        return Answer(text=llm.complete(question.text))

    @graph_def.typed_node(name="final")
    def finish(answer: Answer, llm: LLM) -> Answer:
        return Answer(text=llm.complete(answer.text))

    graph_def.add_edge(START, "draft").add_edge("draft", "final").add_edge("final", END)
    compiled = graph_def.compile()
    state = compiled.invoke({"question": {"text": "hi"}})
    assert state["answer"] == Answer(text="LLM:LLM:hi")
    assert "draft" in graph_def.builder.nodes
    assert "final" in graph_def.builder.nodes
    assert draft.__name__ == "draft"
    assert finish.__name__ == "final"
    assert finish.__doc__ is None


def test_typed_graph_direct_node_call_factories_and_context_schema() -> None:
    built: list[str] = []

    def make_client() -> Client:
        label = f"c{len(built) + 1}"
        built.append(label)
        return Client(label)

    graph_def = TypedGraph(BasicState)
    assert graph_def.factory(Client, make_client, scope="run") is graph_def

    def first(question: Question, client: Client) -> Answer:
        return Answer(text=f"{question.text}:{client.use()}")

    def second(answer: Answer, client: Client) -> Answer:
        return Answer(text=f"{answer.text}|{client.use()}")

    first_wrapper = graph_def.typed_node(first)
    graph_def.typed_node(second, name="second")
    assert first_wrapper.__name__ == "first"
    graph_def.add_edge(START, "first")
    graph_def.add_edge("first", "second")
    graph_def.add_edge("second", END)
    compiled = graph_def.compile()

    with resource_scope():
        first_state = compiled.invoke({"question": {"text": "q"}})
    with resource_scope():
        second_state = compiled.invoke({"question": {"text": "q"}})
    assert first_state["answer"] == Answer(text="q:c1:1|c1:2")
    assert second_state["answer"] == Answer(text="q:c2:1|c2:2")
    assert built == ["c1", "c2"]

    with resource_scope():
        assert compiled.invoke({"question": {"text": "q"}})["answer"] == Answer(
            text="q:c3:1|c3:2"
        )

    fake = Client("fake")
    assert graph_def.override(Client, fake) is graph_def
    assert compiled.invoke({"question": {"text": "q"}})["answer"] == Answer(
        text="q:fake:1|fake:2"
    )

    ctx_graph = TypedGraph(BasicState, context_schema=RequestContext)

    @ctx_graph.typed_node
    def with_context(question: Question, ctx: RequestContext) -> Answer:
        return Answer(text=f"{ctx.request_id}:{question.text}")

    ctx_graph.add_edge(START, "with_context").add_edge("with_context", END)
    ctx_state = ctx_graph.compile().invoke(
        {"question": {"text": "q"}},
        context=RequestContext(request_id="req-1"),
    )
    assert ctx_state["answer"] == Answer(text="req-1:q")


def test_typed_graph_raw_builder_conditional_edges_and_compile_kwargs() -> None:
    class RoutedState(TypedDict, total=False):
        question: Question
        route: str
        answer: Answer

    graph_def = TypedGraph(RoutedState)

    def classify_raw(state: RoutedState) -> dict[str, str]:
        return {"route": "yes" if "yes" in state["question"].text else "no"}

    graph_def.builder.add_node("classify", classify_raw)

    @graph_def.typed_node
    def accept(question: Question) -> Answer:
        return Answer(text="accepted:" + question.text)

    @graph_def.typed_node
    def reject(question: Question) -> Answer:
        return Answer(text="rejected:" + question.text)

    assert graph_def.add_edge(START, "classify") is graph_def
    assert (
        graph_def.add_conditional_edges(
            "classify",
            lambda state: state["route"],
            {"yes": "accept", "no": "reject"},
        )
        is graph_def
    )
    graph_def.add_edge("accept", END).add_edge("reject", END)
    compiled = graph_def.compile()
    assert type(compiled).__name__ == "CompiledStateGraph"
    assert compiled.invoke({"question": Question(text="yes please")})[
        "answer"
    ] == Answer(text="accepted:yes please")
    assert compiled.invoke({"question": Question(text="no thanks")})[
        "answer"
    ] == Answer(text="rejected:no thanks")


def test_typed_graph_dispatchers_route_by_kind_and_default() -> None:
    def process(question: Question, outbox: Outbox) -> Answer:
        outbox.act("notify", key=f"notify:{question.text}", payload={"to": "a@b.c"})
        outbox.act(
            "audit", key=f"audit:{question.text}", payload={"text": question.text}
        )
        return Answer(text=question.text)

    sent: list[tuple[str, str]] = []

    def notify(action: OutboxAction) -> None:
        sent.append(("notify", action.key))

    def fallback(action: OutboxAction) -> None:
        sent.append(("default", action.key))

    graph_def = TypedGraph(
        OutboxState,
        dispatchers={"notify": notify},
        default_dispatcher=fallback,
    )
    graph_def.typed_node(process)
    graph_def.add_edge(START, "process").add_edge("process", END)
    compiled = graph_def.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "typed-graph-outbox"}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = compiled.invoke({"question": {"text": "q"}}, config)
    assert [action.kind for action in outbox_actions(state)] == ["notify", "audit"]
    assert set(graph_def.dispatchers) == {"notify"}

    report = graph_def.drain_outbox_sync(compiled, config)
    assert report.ok is True
    assert len(report.dispatched) == 2
    assert sent == [
        ("notify", "notify:q"),
        ("default", "audit:q"),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final = compiled.get_state(config).values
    assert [action.status for action in outbox_actions(final)] == [
        "dispatched",
        "dispatched",
    ]


def test_typed_graph_missing_dispatcher_is_typed_and_retryable() -> None:
    def process(question: Question, outbox: Outbox) -> Answer:
        outbox.act("refund", key=f"refund:{question.text}")
        return Answer(text=question.text)

    graph_def = TypedGraph(OutboxState)
    graph_def.typed_node(process)
    graph_def.add_edge(START, "process").add_edge("process", END)
    compiled = graph_def.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "typed-graph-missing"}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled.invoke({"question": {"text": "q"}}, config)

    with pytest.raises(MissingDispatcherError, match="refund"):
        graph_def.drain_outbox_sync(compiled, config)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        failed_state = compiled.get_state(config).values
    failed = outbox_actions(failed_state)[0]
    assert failed.status == "failed"
    assert failed.error is not None and "MissingDispatcherError" in failed.error

    assert len(graph_def.retry_failed(compiled, config)) == 1
    sent: list[str] = []
    graph_def.register_dispatcher("refund", lambda action: sent.append(action.key))
    report = graph_def.drain_outbox_sync(compiled, config)
    assert len(report.dispatched) == 1
    assert sent == ["refund:q"]


def test_typed_graph_async_node_and_async_dispatcher() -> None:
    async def process(question: Question, outbox: Outbox) -> Answer:
        outbox.act("notify", key=f"async:{question.text}")
        return Answer(text="async:" + question.text)

    graph_def = TypedGraph(OutboxState)
    graph_def.typed_node(process)
    graph_def.add_edge(START, "process").add_edge("process", END)
    compiled = graph_def.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "typed-graph-async"}}
    sent: list[str] = []

    async def dispatcher(action: OutboxAction) -> None:
        await asyncio.sleep(0)
        sent.append(action.key)

    graph_def.register_dispatcher("notify", dispatcher)

    async def scenario() -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = await compiled.ainvoke({"question": {"text": "q"}}, config)
        assert state["answer"] == Answer(text="async:q")
        report = await graph_def.drain_outbox(compiled, config)
        assert len(report.dispatched) == 1
        assert sent == ["async:q"]
        retried = await graph_def.aretry_failed(compiled, config)
        assert retried == ()

    asyncio.run(scenario())


def test_typed_graph_validation_duplicate_names_and_bad_dispatchers() -> None:
    with pytest.raises(TypeError, match="state_schema"):
        TypedGraph(None)

    graph_def = TypedGraph(BasicState)

    def node(question: Question) -> Answer:
        return Answer(text=question.text)

    graph_def.typed_node(node, name="dup")
    with pytest.raises(ValueError, match="already present"):
        graph_def.typed_node(node, name="dup")

    with pytest.raises(ContractError):
        graph_def.typed_node(lambda question: Answer(text=question.text))

    with pytest.raises(ValueError, match="kind"):
        graph_def.register_dispatcher(" ", lambda action: None)
    with pytest.raises(TypeError, match="callable"):
        graph_def.register_dispatcher("notify", "not-callable")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="callable"):
        graph_def.default_dispatcher("not-callable")  # type: ignore[arg-type]
