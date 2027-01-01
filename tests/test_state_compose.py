from __future__ import annotations

import asyncio
from typing import (
    Annotated,
    Any,
    NotRequired,
    Required,
    TypedDict,
    get_args,
    get_origin,
    get_type_hints,
)

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, TodoListMiddleware
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START
from pydantic import BaseModel, TypeAdapter
from pydantic.json_schema import SkipJsonSchema
from typing_extensions import is_typeddict

from langtyped import (
    ChatAssistant,
    StateExtension,
    StateFieldSpec,
    TypedGraph,
    agent_state,
    compose_state,
)
from langtyped.errors import ContractError
from langtyped.graph import state_provenance
from langtyped.graph.schema import schema_fields
from langtyped.outbox import OUTBOX_CHANNEL, Outbox, outbox_actions
from langtyped.state import (
    PROVENANCE_CHANNEL,
    TypedDictExtension,
    append_reducer,
    outbox,
)
from langtyped.state.extensions import provenance
from langtyped.testing import scripted_agent_model


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class Reply(BaseModel):
    text: str


def _last_metadata(annotation: Any) -> Any:
    while get_origin(annotation) in (Required, NotRequired):
        annotation = get_args(annotation)[0]
    return get_args(annotation)[-1]


class MetricsExtension(StateExtension):
    name = "metrics"
    namespace = "metrics"

    def fields(self) -> dict[str, StateFieldSpec]:
        return {
            "seen": StateFieldSpec(int),
            "events": StateFieldSpec(list[str], metadata=(append_reducer,)),
            "hidden": StateFieldSpec(
                list[str],
                metadata=(SkipJsonSchema(),),
            ),
        }


class SameMetricsExtension(StateExtension):
    namespace = "metrics"

    def fields(self) -> dict[str, StateFieldSpec]:
        return {
            "seen": StateFieldSpec(int),
            "events": StateFieldSpec(list[str], metadata=(append_reducer,)),
            "hidden": StateFieldSpec(
                list[str],
                metadata=(SkipJsonSchema(),),
            ),
        }


class ConflictingExtension(StateExtension):
    name = "conflict"

    def fields(self) -> dict[str, StateFieldSpec]:
        return {"metrics__seen": StateFieldSpec(str)}


class StrictExtension(StateExtension):
    def fields(self) -> dict[str, StateFieldSpec]:
        return {
            "optional": StateFieldSpec(int, required=False),
            "required": StateFieldSpec(int, required=True),
            "inherited": StateFieldSpec(int, required=None),
        }


class LooseExtension(StateExtension):
    def fields(self) -> dict[str, StateFieldSpec]:
        return {
            "optional": StateFieldSpec(int, required=False),
            "required": StateFieldSpec(int, required=True),
            "inherited": StateFieldSpec(int, required=None),
        }


class RawFieldsExtension(StateExtension):
    namespace = "raw"

    def fields(self) -> dict[str, Any]:
        return {"tags": list[str], "count": StateFieldSpec(int)}


class DuckExtension:
    namespace = None

    def fields(self) -> dict[str, StateFieldSpec]:
        return {"flag": StateFieldSpec(bool)}

    # Duck-typed extensions do not need to inherit StateExtension.
    not_a_real_extension = True


class CounterExtension(StateExtension):
    namespace = "counter"

    def fields(self) -> dict[str, StateFieldSpec]:
        return {
            "seen": StateFieldSpec(int),
            "events": StateFieldSpec(list[str], metadata=(append_reducer,)),
        }


class RecorderMiddleware(AgentMiddleware):
    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"counter__events": ["started"]}

    def after_model(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"counter__events": ["done"]}


def test_compose_state_merges_extensions_preserves_base_and_hides_metadata() -> None:
    class Base(TypedDict, total=False):
        """Metrics state docstring."""

        question: Question

    State = compose_state(Base, MetricsExtension())
    assert is_typeddict(State)
    assert State.__name__ == "Base"
    assert State.__qualname__.endswith("Base")
    assert State.__doc__ == "Metrics state docstring."
    assert State.__total__ is False
    assert State.__required_keys__ == frozenset()
    assert State.__optional_keys__ == frozenset(
        {
            "question",
            "metrics__seen",
            "metrics__events",
            "metrics__hidden",
        }
    )
    hints = get_type_hints(State, include_extras=True)
    assert set(hints) == {
        "question",
        "metrics__seen",
        "metrics__events",
        "metrics__hidden",
    }
    assert _last_metadata(hints["metrics__events"]) is append_reducer
    assert _last_metadata(hints["metrics__hidden"]).__class__ is SkipJsonSchema
    fields = schema_fields(State)
    assert fields["question"].element_type is Question
    assert fields["metrics__seen"].element_type is int
    assert fields["metrics__events"].collection is True
    assert fields["metrics__events"].element_type is str
    props = TypeAdapter(State).json_schema()["properties"]
    assert {"question", "metrics__seen", "metrics__events"} <= set(props)
    assert "metrics__hidden" not in props


def test_compose_state_total_required_and_raw_annotations() -> None:
    class StrictBase(TypedDict):
        question: Question
        note: NotRequired[str]

    Strict = compose_state(StrictBase, StrictExtension(), RawFieldsExtension())
    assert Strict.__total__ is True
    assert Strict.__required_keys__ == frozenset({"question", "required", "inherited"})
    assert Strict.__optional_keys__ == frozenset(
        {"note", "optional", "raw__tags", "raw__count"}
    )

    class LooseBase(TypedDict, total=False):
        question: Question

    Loose = compose_state(LooseBase, LooseExtension())
    assert Loose.__total__ is False
    assert Loose.__required_keys__ == frozenset({"required"})
    assert Loose.__optional_keys__ == frozenset({"question", "optional", "inherited"})
    hints = get_type_hints(Loose, include_extras=True)
    assert get_origin(hints["required"]) is Required
    assert get_origin(hints["optional"]) is not NotRequired


def test_compose_state_duplicate_extensions_idempotent_and_conflicts() -> None:
    class Base(TypedDict, total=False):
        question: Question

    first = compose_state(Base, MetricsExtension(), MetricsExtension())
    assert "metrics__events" in get_type_hints(first, include_extras=True)
    second = compose_state(Base, MetricsExtension(), SameMetricsExtension())
    assert set(get_type_hints(second)) == set(get_type_hints(first))

    duplicate_builtins = compose_state(
        Base,
        provenance(limit=5),
        provenance(limit=5),
        outbox(limit=2),
        outbox(limit=2),
    )
    assert PROVENANCE_CHANNEL in get_type_hints(duplicate_builtins, include_extras=True)
    assert OUTBOX_CHANNEL in get_type_hints(duplicate_builtins, include_extras=True)

    with pytest.raises(ContractError, match="conflicts between.*metrics.*conflict"):
        compose_state(Base, MetricsExtension(), ConflictingExtension())

    class IntBase(TypedDict, total=False):
        metrics__seen: int

    with pytest.raises(ContractError, match="conflicts between.*IntBase.*conflict"):
        compose_state(IntBase, ConflictingExtension())

    class MatchingBaseExtension(StateExtension):
        def fields(self) -> dict[str, StateFieldSpec]:
            return {"question": StateFieldSpec(Question, required=False)}

    # Identical base/extension definition is idempotent.
    idempotent = compose_state(Base, MatchingBaseExtension())
    assert "question" in get_type_hints(idempotent, include_extras=True)

    duck = compose_state(Base, DuckExtension())
    assert "flag" in get_type_hints(duck, include_extras=True)

    class PluginSchema(TypedDict, total=False):
        scratch: Annotated[list[str], append_reducer]
        hidden: NotRequired[int]

    plugin_state = compose_state(Base, PluginSchema)
    plugin_hints = get_type_hints(plugin_state, include_extras=True)
    assert {"question", "scratch", "hidden"} <= set(plugin_hints)
    assert _last_metadata(plugin_hints["scratch"]) is append_reducer

    namespaced_plugin = compose_state(
        Base, TypedDictExtension(PluginSchema, namespace="plugin")
    )
    namespaced_hints = get_type_hints(namespaced_plugin, include_extras=True)
    assert {"plugin__scratch", "plugin__hidden"} <= set(namespaced_hints)


def test_compose_state_validation_errors() -> None:
    class Base(TypedDict, total=False):
        question: Question

    with pytest.raises(TypeError, match="TypedDict base"):
        compose_state(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must define fields"):
        compose_state(Base, object())
    with pytest.raises(TypeError, match="must not be None"):
        compose_state(Base, None)

    class NotMapping(StateExtension):
        def fields(self) -> Any:
            return []

    with pytest.raises(TypeError, match="must return a mapping"):
        compose_state(Base, NotMapping())

    class BadNamespace(StateExtension):
        namespace = "not-valid"

        def fields(self) -> dict[str, StateFieldSpec]:
            return {"x": StateFieldSpec(int)}

    with pytest.raises(ContractError, match="invalid namespace"):
        compose_state(Base, BadNamespace())

    class BadField(StateExtension):
        def fields(self) -> dict[str, StateFieldSpec]:
            return {"not-valid": StateFieldSpec(int)}

    with pytest.raises(ContractError, match="invalid state field name"):
        compose_state(Base, BadField())

    with pytest.raises(TypeError, match="required"):
        StateFieldSpec(int, required="yes")  # type: ignore[arg-type]

    class Unresolved(TypedDict, total=False):
        value: DoesNotExist  # type: ignore[name-defined]  # noqa: F821

    with pytest.raises(TypeError, match="cannot resolve annotations"):
        compose_state(Unresolved)


def test_builtin_extensions_work_with_typed_graph_contracts_and_hidden_channels(
    tmp_path: Any,
) -> None:
    class Base(TypedDict, total=False):
        question: Question
        answer: Answer

    State = compose_state(
        Base,
        provenance(limit=2),
        outbox(limit=1),
        CounterExtension(),
    )
    hints = get_type_hints(State, include_extras=True)
    assert PROVENANCE_CHANNEL in hints
    assert OUTBOX_CHANNEL in hints
    assert _last_metadata(hints[PROVENANCE_CHANNEL]) is not None
    assert _last_metadata(hints[OUTBOX_CHANNEL]) is not None

    tg = TypedGraph(State)

    @tg.typed_node
    def handle(question: Question, box: Outbox) -> Answer:
        box.act("notify", key="once", payload={"text": question.text})
        return Answer(text="A:" + question.text)

    tg.add_edge(START, "handle").add_edge("handle", END)
    contracts = tg.contracts()
    field_names = {field["name"] for field in contracts["fields"]}
    assert {"question", "answer", "counter__seen", "counter__events"} <= field_names
    internal = {
        field["name"]: field["internal"]
        for field in contracts["fields"]
        if field["name"] in (PROVENANCE_CHANNEL, OUTBOX_CHANNEL)
    }
    assert internal == {PROVENANCE_CHANNEL: True, OUTBOX_CHANNEL: True}

    compiled = tg.compile()
    assert PROVENANCE_CHANNEL not in compiled.get_input_jsonschema()["properties"]
    assert OUTBOX_CHANNEL not in compiled.get_output_jsonschema()["properties"]
    state = compiled.invoke({"question": {"text": "hello"}})
    assert state["answer"] == Answer(text="A:hello")
    assert len(state[PROVENANCE_CHANNEL]) == 1
    assert [action.kind for action in outbox_actions(state)] == ["notify"]
    assert state_provenance(state, State, Answer).target.channel == "answer"

    # Sidecar provenance built-in opens the store at composition time and keeps
    # only compact heads in state.
    sidecar_path = tmp_path / "sidecar.db"
    SidecarState = compose_state(
        Base,
        provenance("sidecar", store=sidecar_path),
        outbox(False),
    )
    sidecar_hints = get_type_hints(SidecarState, include_extras=True)
    assert PROVENANCE_CHANNEL in sidecar_hints
    assert OUTBOX_CHANNEL not in sidecar_hints
    tg_sidecar = TypedGraph(SidecarState)

    @tg_sidecar.typed_node
    def sidecar_handle(question: Question) -> Answer:
        return Answer(text="S:" + question.text)

    tg_sidecar.add_edge(START, "sidecar_handle").add_edge("sidecar_handle", END)
    sidecar_state = tg_sidecar.compile().invoke({"question": {"text": "hi"}})
    assert sidecar_state["answer"] == Answer(text="S:hi")
    assert sidecar_state[PROVENANCE_CHANNEL].get("mode") == "sidecar"


def test_provenance_and_outbox_factory_validation() -> None:
    with pytest.raises(ValueError, match="provenance must be"):
        provenance("bad")  # type: ignore[arg-type]
    with pytest.raises(
        ValueError, match="either provenance_limit or provenance_reducer"
    ):
        provenance(limit=10, reducer=lambda left, right: [])
    with pytest.raises(ValueError, match="positive integer"):
        provenance(limit=0)
    with pytest.raises(TypeError, match="callable"):
        provenance(reducer="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires provenance_store"):
        provenance("sidecar")
    with pytest.raises(ValueError, match="requires provenance='sidecar'"):
        provenance(limit=5, store=":memory:")
    with pytest.raises(ValueError, match="outbox_limit"):
        outbox(limit=-1)


def test_agent_state_composes_agent_state_extensions_and_middleware() -> None:
    class CustomState(TypedDict, total=False):
        tenant: str

    State = agent_state(
        provenance(limit=5),
        outbox(),
        CounterExtension(),
        response_format=Reply,
        name="SupportAgentState",
    )
    assert is_typeddict(State)
    assert State.__name__ == "SupportAgentState"
    assert State.__total__ is True
    hints = get_type_hints(State, include_extras=True)
    assert {
        "messages",
        "jump_to",
        "structured_response",
        PROVENANCE_CHANNEL,
        OUTBOX_CHANNEL,
        "counter__seen",
        "counter__events",
    } <= set(hints)
    structured = hints["structured_response"]
    while get_origin(structured) in (Required, NotRequired):
        structured = get_args(structured)[0]
    assert get_origin(structured) is Annotated
    assert get_args(structured)[0] is Reply

    graph = create_agent(
        scripted_agent_model(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "Reply",
                            "args": {"text": "agent answer"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "Reply",
                            "args": {"text": "second answer"},
                            "id": "call_2",
                            "type": "tool_call",
                        }
                    ],
                ),
            ]
        ),
        state_schema=State,
        middleware=[RecorderMiddleware(), TodoListMiddleware()],
        response_format=Reply,
        checkpointer=InMemorySaver(),
        name="state-agent",
    )
    input_props = graph.get_input_jsonschema()["properties"]
    output_props = graph.get_output_jsonschema()["properties"]
    assert "messages" in input_props
    assert "counter__events" in input_props
    assert "todos" in output_props
    assert PROVENANCE_CHANNEL not in input_props
    assert PROVENANCE_CHANNEL not in output_props
    assert OUTBOX_CHANNEL not in input_props
    assert OUTBOX_CHANNEL not in output_props

    config = {"configurable": {"thread_id": "agent-state-1"}}
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "hello"}]},
        config,
    )
    assert result["structured_response"] == Reply(text="agent answer")
    assert result["counter__events"] == ["started", "done"]

    assistant = ChatAssistant.from_agent(graph, trace_store=":memory:")
    try:
        event = asyncio.run(assistant.invoke("again", "agent-state-1"))
        assert event.kind == "reply"
        assert event.message == "second answer"
    finally:
        assistant.close()

    # Explicit base fields merge over AgentState; extensions= keyword works.
    BaseState = agent_state(
        extensions=[CounterExtension()],
        base=CustomState,
    )
    base_hints = get_type_hints(BaseState, include_extras=True)
    assert {"messages", "tenant", "counter__events"} <= set(base_hints)
    assert BaseState.__total__ is False

    # A LangChain middleware state_schema TypedDict composes directly too.
    middleware_state = agent_state(TodoListMiddleware.state_schema)
    assert {"messages", "todos"} <= set(
        get_type_hints(middleware_state, include_extras=True)
    )


def test_agent_state_validation_errors() -> None:
    with pytest.raises(TypeError, match="positionally or via extensions"):
        agent_state(CounterExtension(), extensions=[CounterExtension()])
    with pytest.raises(TypeError, match="base=... to be a TypedDict"):
        agent_state(base=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="response_format must be a class"):
        agent_state(response_format="Reply")  # type: ignore[arg-type]
