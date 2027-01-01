# Tour: from a simple agent to a production graph

This is the guided path. You do not need every stage: each one builds on the
previous one, keeps the LangGraph state dict and native graph semantics, and
stays optional.

Runnable version in this repository:

```bash
uv sync --all-extras
uv run python -m examples.tour          # run all stages offline
uv run python -m examples.tour --web    # built-in browser demo
```

See [`examples/README.md`](../../examples/README.md) and
[`examples/tour/README.md`](../../examples/tour/README.md).

## 0. Try it without an API key

```bash
pip install 'langtyped[langchain,web]'

langtyped demo             # offline CLI agent with a tool call + trace
langtyped demo --web       # offline chat UI + /traces + /contracts/ + HITL
```

`langtyped demo --web` starts a small offline typed graph with a simulated
refund approval. Open `http://127.0.0.1:8000`, send `refund ORD-1`, approve or
decline it, and inspect the trace and contracts from the top bar.

## 1. Smallest useful agent

Keep LangChain's `create_agent` for the agent loop. `ChatAssistant.from_agent`
is a thin bridge for sessions, SSE events, traces, budgets and HITL.

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from langtyped import ChatAssistant, tool
from langtyped.web import create_chat_app

@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id."""
    return f"{order_id}: delivered"

graph = create_agent(
    "openai:gpt-4.1-mini",
    tools=[lookup_order],
    system_prompt="You are a support agent. Use lookup_order for orders.",
    checkpointer=InMemorySaver(),
)
assistant = ChatAssistant.from_agent(graph, trace_store="traces.db")
app = create_chat_app(assistant)  # built-in chat UI + /traces + /contracts
```

Run it with `langtyped dev main:assistant --port 8000`, or create a project:

```bash
langtyped new agent my-agent
cd my-agent && uv sync && cp .env.example .env
uv run langtyped dev main:assistant --port 8000
```

## 2. Add HITL approvals and structured output

Use LangChain's `HumanInTheLoopMiddleware` for sensitive tools and
`response_format` for typed results.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

class Reply(BaseModel):
    text: str

graph = create_agent(
    "openai:gpt-4.1-mini",
    tools=[lookup_order, issue_refund],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})],
    response_format=Reply,
    checkpointer=InMemorySaver(),
)
assistant = ChatAssistant.from_agent(graph, trace_store="traces.db")
```

`assistant.stream/invoke` emits a typed `approval` event; resume with
`assistant.answer(thread_id, approved=True)` or pass raw LangChain
`value={"decisions": [...]}`. The graph keeps native `interrupt`/`Command`
semantics.

## 3. Move deterministic steps into a typed graph

When you need explicit typed contracts, reproducible steps and DI between
handlers, replace part of the flow with `TypedGraph` + `typed_node`. You still
build a normal LangGraph graph and keep your state dict.

```python
from typing import TypedDict

from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import ChatAssistant, TypedGraph, assistant_state

class Question(BaseModel):
    text: str

class Answer(BaseModel):
    text: str

@assistant_state(provenance_limit=20, outbox=True)
class State(TypedDict, total=False):
    question: Question
    answer: Answer

tg = TypedGraph(State)

@tg.node
def answer(question: Question) -> Answer:
    return Answer(text="A:" + question.text)

tg.chain(START, "answer", END)

assistant = ChatAssistant.from_typed_graph(
    tg,
    input_builder=lambda turn: {"question": Question(text=turn.message)},
    output_field="answer",
    trace_store="traces.db",
)
app = tg.fastapi(input_model=Question, output_field="answer", title="Typed app")
```

Open `/contracts/` to inspect state fields, node inputs/outputs, edges,
resources and clickable type structures (`Fields` / `JSON Schema` / `Used by`).

### Composing state with plugins and extensions

Keep the state a native `TypedDict`; merge reusable extensions or plugin state
schemas instead of hand-editing or replacing it:

```python
from langtyped import agent_state, compose_state
from langtyped.state import outbox
from langtyped.state.extensions import provenance

State = compose_state(
    State,
    provenance(limit=20),
    outbox(),
    PluginState,  # TypedDict plugin schema or StateExtension
)
# For create_agent(..., state_schema=...):
AgentState = agent_state(provenance(limit=20), outbox(), PluginState)
```

See [Guide](guide.md) §16.

## 4. Add DI, budgets and durable effects

Inject collaborators with FastAPI-style `Depends` instead of passing globals:

```python
from typing import Annotated
from langtyped import Depends

def service() -> Service:
    return Service()

@tg.node
def answer(
    question: Question,
    svc: Annotated[Service, Depends(service)],
) -> Answer:
    return Answer(text=svc.complete(question.text))
```

`Depends(provider)` supports nested dependencies, sync/async providers and
generator cleanup. Add `RunBudget` to `ChatAssistant` for cost/token/time/tool
limits, use `outbox.act(...)` inside nodes for post-commit side effects, and
use `@assistant_state(provenance_limit=...)` to record provenance.

## 5. Keep large tool sets in a ToolCatalog

When an agent has many tools, keep a small base set visible and put the rest in
deferred groups. `ToolCatalog` adds built-in `search_tools`, `load_tools` and
`invoke_tool`, compact metadata search and an `AgentMiddleware` for
`create_agent`:

```python
from langtyped import DeferredToolGroup, ToolCatalog

catalog = ToolCatalog(
    tools=[lookup_order],
    groups=[DeferredToolGroup(
        group_id="billing-mutating",
        display_name="Billing mutations",
        description="Refunds and billing changes",
        tool_names=["issue_refund"],
        loader=lambda: [issue_refund],
        tags=("mutating",),
        keywords=("refund",),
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

The model can search metadata, load a group and invoke it by name; direct
Python helpers are `catalog.search(...)`, `await catalog.load(...)` and
`await catalog.ainvoke_tool(...)`. See
[`examples/tour/stage_04_tool_catalog.py`](../../examples/tour/stage_04_tool_catalog.py)
and Guide §14.

## 6. Trace, test and gate

Every assistant turn records a trace. Use the dashboard or the same trace
store from code:

```bash
langtyped dev main:assistant --port 8000
langtyped contracts main:tg --json
```

Write scenarios with `langtyped.testing.Scenario` and gate everything in one
CI command:

```python
from langtyped.testing import Scenario

scenarios = [
    Scenario("basic", input={"question": {"text": "hi"}},
             expect={"answer": Answer(text="A:hi")}),
]
```

```bash
langtyped check main:tg \
  --scenarios main:scenarios \
  --evals evals/qa.json \
  --overall 0.8
```

`langtyped check` runs contracts, scenarios and eval configs and exits non-zero
when anything fails. Convert a saved trace into an eval case with
`langtyped-eval case-from-trace`.

## 7. Embed in an existing FastAPI app

Do not replace your host app. Mount the composable routers and keep your
auth, lifespan, static files and `/docs`:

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

For more control, mount `create_chat_router`, `create_trace_router` and
`create_contracts_router` individually. See
[`examples/existing_fastapi`](../../examples/existing_fastapi/README.md).

## 8. Serve the same assistant over MCP (optional)

Install the optional extra and expose the same `ChatAssistant` or `TypedGraph`
as an MCP server beside your HTTP app:

```bash
pip install 'langtyped[mcp]'
```

```python
# Same assistant can back create_chat_app(assistant) and MCP.
server = assistant.mcp()          # tools: chat, answer
server.run(transport="stdio")     # or "streamable-http"

# Or expose a TypedGraph directly:
server = tg.mcp(
    input_model=Question,
    output_field="answer",
    trace_name="support",
)
```

`chat` returns `{status, message, thread_id, ...}`; when `status` is
`approval`/`question`, call `answer(thread_id, approved=...)` or `answer(...,
text=...)` to resume. A `TypedGraph`-backed assistant also exposes
`langtyped://contracts` as a read-only resource.

## Which entry point should I use?

| What you have | Start with |
| --- | --- |
| A new agent | LangChain `create_agent` + `ChatAssistant.from_agent` |
| An existing LangGraph graph | `typed_node` / `TypedGraph` |
| An existing FastAPI app | `LangtypedIntegration` |
| Need sessions, HITL, traces, budgets | `ChatAssistant` + `create_chat_app` |
| Need provenance, outbox, replay, evals | `@assistant_state`, `RunBudget`, `langtyped check` |
| Many tools / deferred tool groups | `ToolCatalog` + `DeferredToolGroup` |
| Expose over MCP | `assistant.mcp()` / `tg.mcp()` (`mcp` extra) |

Stop at any stage. Nothing here requires rewriting your existing `StateGraph`,
state dict, checkpointer or LangGraph mental model.
