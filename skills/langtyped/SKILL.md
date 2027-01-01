---
name: langtyped
description: Build, extend and test LangGraph/LangChain Python apps with langtyped — typed_node/TypedGraph, ChatAssistant, HITL, ToolCatalog, scenarios/evals and langtyped check, existing FastAPI embedding, and the optional MCP adapter. Use when working in a repo that depends on langtyped or when adding langtyped features to an existing LangGraph app.
---

# langtyped

`langtyped` is a thin, typed production layer over LangGraph. Preserve native
state dicts, reducers, checkpointers, `Command`/`Send`, `interrupt`, streaming
and Studio/Server compatibility. Do not introduce replacement runtimes or
`Agent`/`App` facades.

Pick the entry point by what already exists:

| Existing code | Use |
| --- | --- |
| New agent | LangChain `create_agent` + `ChatAssistant.from_agent` |
| Existing LangGraph graph | `typed_node` (or thin `TypedGraph` facade) |
| Existing FastAPI app | `LangtypedIntegration` + `compose_lifespan` |
| Session/HITL/traces needed | `ChatAssistant` + HTTP routers or MCP |
| Many/deferred tools | `ToolCatalog` + `DeferredToolGroup` |

## Add a `typed_node`

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from langtyped import typed_node


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class State(TypedDict, total=False):
    question: Question
    answer: Answer


def answer(question: Question) -> Answer:
    return Answer(text="A:" + question.text)


builder = StateGraph(State)
builder.add_node("answer", typed_node(answer, state_schema=State))
builder.add_edge(START, "answer").add_edge("answer", END)
graph = builder.compile()
```

- Parameters bind by name or unique model type; use
  `Annotated[T, Channel("field")]` for explicit/scalar channels.
- Add latest features (async, DI via `Depends(provider)` or `ResourceRegistry`,
  typed conditional edges via `typed_router`, provenance/outbox via
  `@assistant_state(...)`) without replacing the graph.
- Inspect with `tg.contracts()` or `langtyped contracts module:tg --json`.

## Compose state schemas

Keep state a native `TypedDict` / `AgentState`; compose channels and plugin
state schemas with `compose_state` / `agent_state`:

```python
from langtyped import agent_state, compose_state, StateExtension, StateFieldSpec
from langtyped.state import append_reducer, outbox
from langtyped.state.extensions import provenance

class TodoExtension(StateExtension):
    namespace = "todo"
    def fields(self):
        return {"items": StateFieldSpec(list[str], metadata=(append_reducer,))}

State = compose_state(MyState, provenance(limit=20), outbox(), TodoExtension(), PluginSchema)
AgentState = agent_state(provenance(limit=20), outbox(), PluginSchema, response_format=Reply)
graph = create_agent(..., state_schema=AgentState, response_format=Reply)
```

- `StateFieldSpec(annotation, required=False, metadata=(...))`; `required=None`
  follows base `total=`. `namespace` prefixes fields as `namespace__field`.
- Pass plugin `TypedDict` schemas directly or via
  `TypedDictExtension(schema, namespace=...)`.
- Duplicate identical fields are idempotent; differing definitions raise
  `ContractError`. `@assistant_state` wraps built-in `provenance()`/`outbox()`.
- `agent_state` preserves LangChain `AgentState` fields and composes with
  middleware `state_schema`; requires the `langchain` extra.

## Embed in an existing FastAPI app

Keep the host app's routes, auth, middleware, static files, `/docs` and
lifespan. Mount only langtyped routers:

```python
from fastapi import Depends, FastAPI
from langtyped.web import LangtypedIntegration, compose_lifespan

integration = LangtypedIntegration(
    assistant,
    contracts=tg,
    chat_prefix="/api/support",
    admin_prefix="/ops/langtyped",
    chat_dependencies=[Depends(require_user)],
    admin_dependencies=[Depends(require_admin)],
)

app = FastAPI(lifespan=compose_lifespan(host_lifespan, integration))
app.include_router(integration.router)
```

For partial mounting use `create_chat_router`, `create_trace_router`,
`create_contracts_router`, `create_knowledge_router`.

## Configure HITL

- `create_agent` agents: `HumanInTheLoopMiddleware(interrupt_on={"tool": True})`;
  `assistant.invoke(...)` / `stream(...)` yields `ChatEvent(kind="approval")`
  with `thread_id`; resume with `assistant.answer(thread_id, approved=True,
  note=...)` or raw `value={"decisions": [...]}`.
- `TypedGraph` nodes: use `ask(request, response_model=..., kind="approval" |
  "clarify")`; resume with `Command(resume=...)` via langtyped.
- Clarifications: interrupt with `{"kind": "clarify", "request": {"question":
  ...}}`; answer with `assistant.answer(thread_id, text="...")` or raw `value`.
- HTTP: `/api/chat`, `/api/answer`, `/api/hitl`; attach auth/context per request
  with `request_factory` / `request_overrides`.

## Scenarios, evals and `langtyped check`

```python
from langtyped.testing import Scenario

scenarios = [
    Scenario(
        "basic",
        input={"question": {"text": "hi"}},
        expect={"answer": Answer(text="A:hi")},
    ),
]
```

```bash
langtyped check main:tg \
  --scenarios main:scenarios \
  --evals evals/qa.json \
  --overall 0.8
```

- `langtyped check` gates contracts + scenarios + eval configs and exits non-zero
  on failure (`--json` for CI machines).
- `Scenario` supports `expect=` mapping/predicate/value, `assertions=`,
  `expect_error=`, `overrides=`; use `run_scenarios` / `arun_scenarios` in tests.
- Eval config: see `examples/eval_config.json`; convert traces with
  `trace_to_case` or `langtyped-eval case-from-trace`.
- Deterministic agent tests: `scripted_agent_model([...])` from
  `langtyped.testing` (no API key).

## Use `ToolCatalog`

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langtyped import DeferredToolGroup, ToolCatalog, tool

catalog = ToolCatalog(
    tools=[lookup_order],
    groups=[DeferredToolGroup(
        group_id="billing",
        description="Refunds",
        tool_names=["issue_refund"],
        loader=lambda: [issue_refund],
        tags=("mutating",),
    )],
)
graph = create_agent(
    model,
    tools=list(catalog.visible_tools().values()),
    middleware=[catalog.middleware()],
    system_prompt="Use tools carefully.\n\n" + catalog.render_prompt(),
    checkpointer=InMemorySaver(),
)
```

- Base tools are visible; deferred group tools activate via `load_tools` /
  `search_tools` / `invoke_tool` (or `catalog.load` / `load_sync`).
- Metadata: `title`, `group`, `tags`, `keywords`, `when_to_use`, `mutating`,
  `requires_approval`, `visible_to_llm`.
- `catalog.middleware()` refreshes visible tools each model call and resolves
  dynamically loaded tools; `ToolFilter` or `selector(message)` narrows visibility.

## Expose over MCP (`mcp` extra)

```python
server = assistant.mcp()                 # tools: chat, answer
server = tg.mcp(input_model=Question, output_field="answer")
server.run(transport="streamable-http")  # or "stdio"
```

- `chat(message, session_id=...)` returns `{status, message, thread_id,
  trace_id, ...}`; resume HITL with `answer(thread_id, approved=...|text=...)`.
- `TypedGraph` assistants expose a read-only `langtyped://contracts` resource.
- The same assistant can be mounted over HTTP and MCP; keep `mcp` imports lazy.

## Quality gates

```bash
uv sync --all-extras
uv run ruff check src tests examples benchmarks
uv run ruff format --check src tests examples benchmarks
uv run mypy
uv run pytest -q --cov=langtyped --cov-report=term-missing --cov-fail-under=85
uv lock --check
```

Update EN/RU docs and `CHANGELOG.md` for user-visible changes. Python 3.11 is
supported: avoid raw `typing.TypedDict` where Pydantic 2.14 requires
`typing_extensions.TypedDict` (use it when emitting new state classes).
