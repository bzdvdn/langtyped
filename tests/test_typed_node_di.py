from __future__ import annotations

from typing import Annotated, Any, Protocol, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from langtyped import ResourceKey, ResourceRegistry, resource_scope, typed_node
from langtyped.annotations import Injected
from langtyped.errors import ContractError


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class Settings(BaseModel):
    prefix: str


class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...


class TemplateLLM:
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return f"{self.tag}:{prompt}"


class Store:
    def __init__(self, name: str) -> None:
        self.name = name


class Tenant(BaseModel):
    name: str


class RequestContext(BaseModel):
    tenant: Tenant
    request_id: str


class Client:
    def __init__(self, label: str) -> None:
        self.label = label
        self.calls = 0

    def use(self) -> str:
        self.calls += 1
        return f"{self.label}:{self.calls}"


class State(TypedDict, total=False):
    question: Question
    answer: Answer


def build_graph(
    handler: Any,
    registry: ResourceRegistry,
    *,
    context_schema: Any = None,
    extra_nodes: list[tuple[str, Any]] | None = None,
    extra_edges: list[tuple[Any, Any]] | None = None,
):
    builder = StateGraph(State, context_schema=context_schema)
    builder.add_node(
        "answer",
        typed_node(
            handler,
            state_schema=State,
            registry=registry,
            context_schema=context_schema,
        ),
    )
    for name, fn in extra_nodes or []:
        builder.add_node(
            name,
            typed_node(
                fn,
                state_schema=State,
                registry=registry,
                context_schema=context_schema,
            ),
        )
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    for source, target in extra_edges or []:
        builder.add_edge(source, target)
    return builder.compile()


def test_plain_class_and_pydantic_resources_are_injected() -> None:
    registry = ResourceRegistry()
    registry.register(LLM, TemplateLLM("v1"))
    registry.register(Settings, Settings(prefix="P"))

    def answer(question: Question, llm: LLM, settings: Settings) -> Answer:
        return Answer(text=llm.generate(settings.prefix + question.text))

    graph = build_graph(answer, registry)
    state = graph.invoke({"question": {"text": "hi"}})
    assert state["answer"] == Answer(text="v1:Phi")
    assert set(state) == {"question", "answer"}


def test_registry_override_switches_dependency_without_rewiring() -> None:
    registry = ResourceRegistry()
    registry.register(LLM, TemplateLLM("prod"))

    def answer(question: Question, llm: Injected[LLM]) -> Answer:
        return Answer(text=llm.generate(question.text))

    graph = build_graph(answer, registry)
    assert graph.invoke({"question": {"text": "q"}})["answer"] == Answer(text="prod:q")
    registry.override(LLM, TemplateLLM("fake"))
    assert graph.invoke({"question": {"text": "q"}})["answer"] == Answer(text="fake:q")


def test_keyed_resources_for_same_type() -> None:
    primary = ResourceKey[Store]("primary")
    replica = ResourceKey[Store]("replica")
    registry = ResourceRegistry()
    registry.register(primary, Store("main"))
    registry.register(replica, Store("backup"))

    def answer(
        question: Question,
        left: Annotated[Store, primary],
        right: Annotated[Store, replica],
    ) -> Answer:
        return Answer(text=f"{left.name}+{right.name}:{question.text}")

    graph = build_graph(answer, registry)
    state = graph.invoke({"question": {"text": "x"}})
    assert state["answer"] == Answer(text="main+backup:x")


def test_injected_collection_resource_is_whole_value() -> None:
    registry = ResourceRegistry()
    registry.register(list[LLM], [TemplateLLM("a"), TemplateLLM("b")])

    def answer(question: Question, llms: Injected[list[LLM]]) -> Answer:
        return Answer(text=",".join(llm.generate(question.text) for llm in llms))

    graph = build_graph(answer, registry)
    state = graph.invoke({"question": {"text": "q"}})
    assert state["answer"] == Answer(text="a:q,b:q")


def test_missing_required_resource_and_optional_fallback() -> None:
    registry = ResourceRegistry()

    def required(question: Question, llm: LLM) -> Answer:
        return Answer(text=llm.generate(question.text))

    with pytest.raises(ContractError, match="requires resource") as error:
        typed_node(required, state_schema=State, registry=registry)
    assert "LLM" in str(error.value)
    assert "optional" in str(error.value)

    def optional(question: Question, llm: LLM | None) -> Answer:
        return Answer(text="offline" if llm is None else llm.generate(question.text))

    graph = build_graph(optional, registry)
    assert graph.invoke({"question": {"text": "q"}})["answer"] == Answer(text="offline")
    assert graph.invoke({"question": {"text": "q"}})["answer"] == Answer(text="offline")

    def injected_missing(question: Question, settings: Injected[Settings]) -> Answer:
        return Answer(text=settings.prefix)

    with pytest.raises(ContractError, match="requires resource"):
        build_graph(injected_missing, registry)


def test_context_schema_supplies_resources_and_resource_key_by_field() -> None:
    tenant_key = ResourceKey[Tenant]("tenant")

    def answer(
        question: Question,
        ctx: RequestContext,
        tenant: Tenant,
        keyed_tenant: Annotated[Tenant, tenant_key],
    ) -> Answer:
        assert tenant == keyed_tenant
        return Answer(text=f"{ctx.request_id}:{tenant.name}:{question.text}")

    registry = ResourceRegistry()
    graph = build_graph(answer, registry, context_schema=RequestContext)
    request = RequestContext(tenant=Tenant(name="acme"), request_id="r9")
    state = graph.invoke({"question": {"text": "q"}}, context=request)
    assert state["answer"] == Answer(text="r9:acme:q")


def test_context_missing_at_runtime_raises_missing_resource() -> None:
    from langtyped.errors import MissingResourceError

    registry = ResourceRegistry()

    def answer(question: Question, ctx: RequestContext) -> Answer:
        return Answer(text=ctx.request_id)

    graph = build_graph(answer, registry, context_schema=RequestContext)
    with pytest.raises(MissingResourceError, match="RequestContext"):
        graph.invoke({"question": {"text": "q"}})


def test_run_and_call_scoped_factories_and_overrides() -> None:
    registry = ResourceRegistry()
    built: list[int] = []

    def make_client() -> Client:
        built.append(1)
        return Client(f"c{len(built)}")

    registry.factory(Client, make_client, scope="run")

    def first(question: Question, client: Client) -> Answer:
        return Answer(text=client.use())

    def second(answer: Answer, client: Client) -> Answer:
        return Answer(text=f"{answer.text}|{client.use()}")

    builder = StateGraph(State)
    builder.add_node("first", typed_node(first, state_schema=State, registry=registry))
    builder.add_node(
        "second", typed_node(second, state_schema=State, registry=registry)
    )
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    graph = builder.compile()
    with resource_scope():
        state = graph.invoke({"question": {"text": "x"}})
    assert state["answer"] == Answer(text="c1:1|c1:2")
    assert built == [1]
    with resource_scope():
        graph.invoke({"question": {"text": "x"}})
    assert built == [1, 1]

    def static_answer(question: Question, client: Client) -> Answer:
        return Answer(text=client.use())

    static_registry = ResourceRegistry()
    static_registry.register(Client, Client("static"))
    static_graph = build_graph(static_answer, static_registry)
    with resource_scope():
        assert static_graph.invoke({"question": {"text": "x"}})["answer"] == Answer(
            text="static:1"
        )
    fake = Client("fake")
    with resource_scope({Client: fake}):
        result = static_graph.invoke({"question": {"text": "x"}})
    assert result["answer"] == Answer(text="fake:1")
    assert fake.calls == 1
    plain = static_graph.invoke({"question": {"text": "x"}})
    assert plain["answer"] == Answer(text="static:2")

    call_built: list[int] = []

    def call_factory() -> Client:
        call_built.append(1)
        return Client(f"call{len(call_built)}")

    call_registry = ResourceRegistry()
    call_registry.factory(Client, call_factory, scope="call")

    def one(question: Question, client: Client) -> Answer:
        return Answer(text=client.use())

    def two(answer: Answer, client: Client) -> Answer:
        return Answer(text=f"{answer.text}|{client.use()}")

    builder = StateGraph(State)
    builder.add_node("one", typed_node(one, state_schema=State, registry=call_registry))
    builder.add_node("two", typed_node(two, state_schema=State, registry=call_registry))
    builder.add_edge(START, "one")
    builder.add_edge("one", "two")
    builder.add_edge("two", END)
    call_graph = builder.compile()
    call_state = call_graph.invoke({"question": {"text": "x"}})
    assert call_state["answer"] == Answer(text="call1:1|call2:1")
    assert call_built == [1, 1]


def test_async_factory_requires_async_node() -> None:
    import asyncio

    registry = ResourceRegistry()

    async def make_client() -> Client:
        await asyncio.sleep(0)
        return Client("async")

    registry.factory(Client, make_client, scope="run")

    def sync_answer(question: Question, client: Client) -> Answer:
        return Answer(text=client.use())

    sync_graph = build_graph(sync_answer, registry)
    with pytest.raises(TypeError, match="async"):
        sync_graph.invoke({"question": {"text": "x"}})

    async def async_answer(question: Question, client: Client) -> Answer:
        return Answer(text=client.use())

    async_graph = build_graph(async_answer, registry)
    state = asyncio.run(async_graph.ainvoke({"question": {"text": "x"}}))
    assert state["answer"] == Answer(text="async:1")


def test_langgraph_builtins_runtime_and_config_are_injected() -> None:
    from langchain_core.runnables import RunnableConfig
    from langgraph.runtime import Runtime

    registry = ResourceRegistry()

    def answer(
        question: Question,
        runtime: Runtime[Any],
        config: RunnableConfig,
    ) -> Answer:
        assert runtime.execution_info is not None
        configurable = config.get("configurable", {})
        return Answer(text=f"{configurable.get('tenant')}:{question.text}")

    graph = build_graph(answer, registry)
    state = graph.invoke(
        {"question": {"text": "q"}},
        config={"configurable": {"tenant": "acme"}},
    )
    assert state["answer"] == Answer(text="acme:q")
