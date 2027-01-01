# AGENTS.md

Instructions for coding agents working in this repository or building
applications with `langtyped`.

## What langtyped is

`langtyped` is a thin, typed production layer over LangGraph. It must stay a
small layer on top of native LangGraph/LangChain, not a new runtime or agent
framework.

Non-negotiables:

- **Preserve LangGraph semantics.** Keep the native state dict, reducers,
  checkpointer, `Command`/`Send`, `interrupt`, streaming and Studio/Server
  compatibility. Do not wrap or replace `StateGraph` execution.
- **No new agent facade.** For new agents use LangChain `create_agent` +
  `ChatAssistant.from_agent`; for existing graphs use `typed_node`/`TypedGraph`;
  for existing FastAPI apps use `LangtypedIntegration`.
- **Thin dependencies.** Core dependencies are only `langgraph>=1.0,<2` and
  `pydantic>=2.10`. Optional integrations (`web`, `langchain`, `knowledge*`,
  `postgres`, `mcp`) stay behind extras and lazy imports/`require_extra`.
- **Python 3.11–3.13.** Keep `typing.TypedDict` working on 3.11 (Pydantic 2.14
  rejects `typing.TypedDict` there; prefer `typing_extensions.TypedDict` when
  emitting a new state class and remain compatible with both).
- **Bilingual docs and changelog.** Update both `docs/en/*` and `docs/ru/*` for
  user-visible behavior and add an entry to `CHANGELOG.md` under `[0.1.0]` while
  unreleased.

## Repository workflow

```bash
uv sync --all-extras
uv run ruff check src tests examples benchmarks
uv run ruff format --check src tests examples benchmarks
uv run mypy
uv run pytest -q --cov=langtyped --cov-report=term-missing --cov-fail-under=85
uv lock --check
```

Tests that need PostgreSQL use `LANGTYPED_POSTGRES_DSN` (see
`.github/workflows/ci.yml`). Keep changes uncommitted unless the user asks to
commit/push. Do not edit generated `*.egg-info`, `dist/`, `.coverage` or local
SQLite DB files.

Useful references:

- `docs/en/tour.md` / `docs/ru/tour.md` — guided path and runnable tour
- `docs/en/guide.md` / `docs/ru/guide.md` — complete API reference
- `examples/tour/` — offline runnable examples for every feature
- `llms.txt` — compact documentation map for LLMs
- `skills/langtyped/SKILL.md` — portable skill with the same recipes

## Recipe: add a `typed_node`

Use `typed_node` inside an existing native `StateGraph` (or `TypedGraph` when
you want the thin composition facade). Keep your state dict and compile a normal
LangGraph graph.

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
builder.add_edge(START, "answer")
builder.add_edge("answer", END)
graph = builder.compile()
```

- Parameter names or unique model types bind inputs to state fields; use
  `Annotated[T, Channel("field")]` for explicit or scalar channels.
- Return a state update (`Answer`, dict, `Command` or `Send`); the graph keeps
  native LangGraph semantics.
- `@assistant_state(provenance_limit=20, outbox=True)` on the state `TypedDict`
  adds optional provenance/outbox channels and reducers.
- For async handlers, DI via `Depends(provider)`/`ResourceRegistry` and typed
  conditional edges via `typed_router`, see `docs/en/guide.md` sections 1–4.
- Run `langtyped contracts module:tg --json` or `tg.contracts()` to inspect
  state fields, node I/O, edges, resources and nested types.

## Recipe: compose state schemas (`compose_state` / `agent_state`)

Keep LangGraph state a native `TypedDict` (or LangChain `AgentState`). Compose
langtyped channels, plugin state schemas and reusable extensions instead of
editing state classes by hand or introducing a custom state runtime.

```python
from langtyped import (
    StateExtension,
    StateFieldSpec,
    agent_state,
    compose_state,
)
from langtyped.state import append_reducer, outbox
from langtyped.state.extensions import provenance

class TodoExtension(StateExtension):
    namespace = "todo"
    def fields(self):
        return {"items": StateFieldSpec(list[str], metadata=(append_reducer,))}

State = compose_state(
    MyState,
    provenance(limit=20),
    outbox(),
    TodoExtension(),
    PluginSchema,  # plugin TypedDict or TypedDictExtension(..., namespace="plugin")
)

AgentState = agent_state(
    provenance(limit=20),
    outbox(),
    PluginSchema,
    response_format=Reply,
    name="SupportAgentState",
)
graph = create_agent(..., state_schema=AgentState, response_format=Reply)
```

- `StateExtension.fields()` returns `{name: StateFieldSpec(annotation,
  required=..., metadata=(...))}`; `namespace` prefixes as `namespace__field`.
- `@assistant_state` is a convenience wrapper over built-in
  `provenance()`/`outbox()` extensions; `compose_state` keeps conflicts strict
  (`ContractError`), while identical duplicate definitions are idempotent.
- Plugin TypedDict schemas can be passed directly or via
  `TypedDictExtension(schema, namespace=...)`.
- `agent_state` starts from LangChain `AgentState`, preserves
  `messages`/`jump_to`/`structured_response`, accepts `base=` user TypedDict and
  `response_format=`, and still works with middleware `state_schema` fields.
- Hidden provenance/outbox channels stay hidden from JSON schemas; result state
  remains native LangGraph/TypedDict-compatible.
- See `docs/en/guide.md` §16 and `tests/test_state_compose.py`.

## Recipe: embed in an existing FastAPI app

Never replace the host app. Mount composable langtyped routers under your own
prefixes and keep existing routes, auth, middleware, static files, `/docs` and
lifespan.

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

- `LangtypedIntegration` defaults to `include_chat=True`; pass
  `include_trace=` / `include_contracts=` / `include_knowledge=` as needed.
- `compose_lifespan(host_lifespan, integration)` closes assistant/trace-store
  resources on shutdown.
- For finer control use `create_chat_router`, `create_trace_router` and
  `create_contracts_router` individually. See
  `examples/existing_fastapi` and `examples/tour/stage_07_existing_fastapi.py`.

## Recipe: configure HITL

For LangChain `create_agent`, use `HumanInTheLoopMiddleware`; langtyped maps
native interrupts to typed `approval` events and resumes with native
`Command`/`decisions` semantics.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from langtyped import ChatAssistant

graph = create_agent(
    model,
    tools=[lookup_order, issue_refund],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})],
    checkpointer=InMemorySaver(),  # durable saver in production
)
assistant = ChatAssistant.from_agent(graph, trace_store="traces.db")

first = await assistant.invoke("Refund ORD-7", "s1")
if first.kind == "approval":
    thread_id = first.data["thread_id"]
    events = [event async for event in assistant.answer(
        thread_id, approved=True, note="checked"
    )]
```

- Approval: `assistant.answer(thread_id, approved=True|False, note=...)` or raw
  `value={"decisions": [...]}` (including edit/respond decisions).
- Clarify/question: interrupt with `{"kind": "clarify", "request": {"question":
  ...}}` and resume with `answer(thread_id, text="...")` or raw `value=...`.
- In a `TypedGraph` node use `ask(request, response_model=..., kind="approval" |
  "clarify")` instead of calling `interrupt()` directly.
- In HTTP use `/api/chat` + `/api/answer` (or `POST /api/support/chat` with
  `LangtypedIntegration`); pending items are available in `/api/hitl` and the
  hidden `/hitl` debug page (not a top-level nav item).
- Context/auth can be attached with `request_factory`/`request_overrides` on the
  HTTP router.

## Recipe: scenarios, evals and `langtyped check`

`langtyped check` is the single CI gate for contracts, scenario suites and eval
configs.

```python
# main.py (or scenarios.py)
from langtyped.testing import Scenario

scenarios = [
    Scenario(
        "basic",
        input={"question": {"text": "hi"}},
        expect={"answer": Answer(text="A:hi")},
    ),
]
```

```json
{
  "name": "qa-gate",
  "target": "main:tg",
  "cases": "cases.json",
  "extract": "answer",
  "metrics": {"exact_match": {"type": "exact_match"}},
  "gate": {"min_pass_rate": 1.0, "min_scores": {"exact_match": 1.0}, "max_errors": 0}
}
```

```bash
langtyped check main:tg \
  --scenarios main:scenarios \
  --evals evals/qa.json \
  --overall 0.8
```

- `Scenario.expect` supports partial mapping equality, a callable predicate or a
  full value; `assertions=` runs extra checks, `expect_error=` verifies failures,
  `overrides=` supports DI overrides. Run suites with `run_scenarios(...)` /
  `arun_scenarios(...)` in tests.
- Convert a saved trace into an eval case with `trace_to_case(trace)` or
  `langtyped-eval case-from-trace`.
- For deterministic `create_agent` tests use `scripted_agent_model([...])` from
  `langtyped.testing`; no API key needed.
- `langtyped check ... --json` emits machine-readable output and exits non-zero
  when anything fails.

## Recipe: use `ToolCatalog`

`ToolCatalog` works with normal LangChain tools (including `@tool` /
`typed_tool`). Base tools stay visible; deferred groups stay out of the prompt
until loaded.

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from langtyped import DeferredToolGroup, ToolCatalog, tool

@tool(metadata={
    "title": "Issue refund",
    "group": "billing-mutating",
    "tags": ["billing", "mutating"],
    "keywords": ["refund", "money"],
    "mutating": True,
    "requires_approval": True,
})
def issue_refund(order_id: str) -> str:
    """Issue a refund (approval-gated)."""
    return f"refunded:{order_id}"

catalog = ToolCatalog(
    tools=[lookup_order],
    groups=[DeferredToolGroup(
        group_id="billing-mutating",
        display_name="Billing mutations",
        description="Refunds and billing changes",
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

- Built-ins: `search_tools`, `load_tools`, `invoke_tool`; Python helpers:
  `catalog.search`, `catalog.load/load_sync`, `catalog.ainvoke_tool`,
  `catalog.invoke_tool_sync`, `catalog.resolve`, `catalog.fork`,
  `catalog.render_prompt`.
- `catalog.middleware()` refreshes model-visible tools on each model call and
  resolves dynamically loaded tools during tool execution; optional
  `selector(message) -> ToolFilter` hides unrelated groups per question.
- Put sensitive/mutating tools in deferred groups and gate them with
  `HumanInTheLoopMiddleware` using tool metadata (`requires_approval=True`).
- See `docs/en/guide.md` §14 and `examples/tour/stage_04_tool_catalog.py`.

## Recipe: expose over MCP (optional `mcp` extra)

```bash
pip install 'langtyped[mcp]'
```

```python
# From a ChatAssistant (HTTP + MCP can share the same assistant)
server = assistant.mcp()                    # tools: `chat`, `answer`
server.run(transport="stdio")               # or "streamable-http"

# From a TypedGraph (builds an assistant via tg.chat)
server = tg.mcp(
    input_model=Question,
    output_field="answer",
    trace_name="support",
)

# Customize tool names or mount alongside HTTP routers
server = assistant.mcp(
    name="support-mcp",
    tool_name="support_chat",
    answer_tool_name="support_answer",
)
```

- `chat(message, session_id=...)` returns a JSON-safe dict with `status`
  (`reply`, `approval`, `question`), `message`, `thread_id`, `trace_id` and
  reply payload; HITL resumes via `answer(thread_id, approved=...|text=...)`.
- A `TypedGraph`-backed assistant also exposes read-only
  `langtyped://contracts` JSON resource.
- Do not import `mcp` at module import time in core code; keep it lazy behind
  `require_extra("mcp", "mcp.server.fastmcp", "mcp")`.
- See `docs/en/guide.md` §15 and `tests/test_mcp.py`.
