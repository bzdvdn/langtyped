# langtyped

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Typed node contracts, dependency injection, provenance, replay, durable outbox, tracing, evals and a code-first RAG block — as a thin layer over your existing LangGraph `StateGraph`.**

`langtyped` does not replace LangGraph. It wraps handlers into normal LangGraph nodes while keeping your state schema, reducers, checkpointer, `Command`/`Send`, `interrupt`, streaming and Studio/Server compatibility unchanged. It is an independent project, not affiliated with or endorsed by LangChain/LangGraph.

**Documentation:** [English](docs/en/README.md) · [Русский](docs/ru/README.md)  
**Status:** pre-release `0.1.0` · **Python:** 3.11–3.13 · **Core deps:** `langgraph>=1.0,<2`, `pydantic>=2.10`

## Install

```bash
pip install langtyped
# or with uv
uv add langtyped

# optional integrations
pip install 'langtyped[web,langchain,knowledge]'
pip install 'langtyped[mcp]'          # MCP server for an assistant/graph
# development checkout
uv sync --all-extras
```

### Optional extras

| Extra | Adds | Used for |
| --- | --- | --- |
| `web` | `fastapi`, `uvicorn` | `ChatAssistant` routers, trace dashboard, `/knowledge` UI |
| `langchain` | `langchain`, `langchain-openai` | `create_agent`, LangChain embeddings, DevOps `ChatOpenAI` |
| `knowledge` | `httpx` | HTTP/GitLab/Confluence connectors |
| `knowledge-pdf` | `pypdf` | PDF extraction |
| `knowledge-office` | `python-docx`, `openpyxl`, `python-pptx` | DOCX/XLSX/PPTX extraction |
| `knowledge-s3` | `boto3` | S3 connector |
| `knowledge-gcs` | `google-cloud-storage` | GCS connector |
| `knowledge-azure` | `azure-storage-blob` | Azure Blob connector |
| `postgres` | `psycopg[binary]`, `psycopg-pool`, `langgraph-checkpoint-postgres` | PostgreSQL trace store, chat session store, sidecar provenance store and LangGraph checkpointer |
| `mcp` | `mcp` | `assistant.mcp()` / `tg.mcp()` MCP server (`chat` + `answer` tools, contracts resource) |

LangChain vector-store providers (`langchain-qdrant`, `langchain-chroma`,
`langchain-postgres`, ...) are installed separately and plug into
`LangChainVectorStoreIndex`.

## Quickstart: a typed agent in 20 lines

```bash
pip install 'langtyped[langchain,web]'
uvx langtyped demo --web        # offline chat UI + /traces + /contracts/ + HITL
uvx langtyped demo              # CLI-only offline tool-using agent
uvx langtyped new agent my-agent
cd my-agent && uv sync && cp .env.example .env
uv run langtyped dev main:assistant --port 8000   # chat, /traces, /contracts/
```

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
    system_prompt="You are a support agent. Use lookup_order for order questions.",
    checkpointer=InMemorySaver(),
)
assistant = ChatAssistant.from_agent(graph, trace_store="traces.db")
app = create_chat_app(assistant)  # built-in chat UI + /traces + /contracts/
```

The agent loop stays standard LangChain `create_agent`; `ChatAssistant.from_agent`
only bridges it to langtyped sessions, SSE events, traces, budgets and HITL.
Sensitive tools use `HumanInTheLoopMiddleware(interrupt_on=...)`; interrupts
surface as typed `approval` events and resume through
`assistant.answer(thread_id, approved=True)`. Pass `response_format=Reply` to
`create_agent` for structured output. State dicts and native
LangGraph/`StateGraph` remain first-class; nothing requires rewriting existing
graphs.

### Same assistant over MCP (optional)

```bash
pip install 'langtyped[mcp]'
```

```python
server = assistant.mcp()      # tools: chat, answer (+ langtyped://contracts resource)
server.run(transport="stdio") # or "streamable-http"
```

`tg.mcp(input_model=Question, output_field="answer")` exposes a `TypedGraph` the
same way (building a `ChatAssistant` via `tg.chat(...)`). The same assistant can
serve HTTP routers and MCP at the same time; HITL events surface as
`status="approval"|"question"` and resume with the `answer` tool.
`langtyped new agent` also writes a project `AGENTS.md`; repository-level agent
docs live in [`AGENTS.md`](AGENTS.md), [`skills/langtyped/SKILL.md`](skills/langtyped/SKILL.md)
and [`llms.txt`](llms.txt).

### Composable state schemas

Keep LangGraph state a native `TypedDict` while merging langtyped channels,
plugin state schemas and reusable extensions:

```python
from langtyped import agent_state, compose_state
from langtyped.state import outbox
from langtyped.state.extensions import provenance

State = compose_state(ChatState, provenance(limit=20), outbox(), PluginState)
AgentState = agent_state(provenance(limit=20), outbox(), PluginState, response_format=Reply)
tg = TypedGraph(State)                    # typed graph
graph = create_agent(model, state_schema=AgentState, checkpointer=InMemorySaver())
```

Extensions implement `StateExtension.fields()` with `StateFieldSpec` (type,
optionality, reducer metadata) and optional `namespace=`. Plugin `TypedDict`
schemas can be passed directly or via `TypedDictExtension(..., namespace=...)`.
Conflicts raise `ContractError`; duplicate identical definitions are
idempotent; hidden provenance/outbox channels stay hidden from JSON schemas.
`@assistant_state` remains as a convenience wrapper over the built-in
`provenance()`/`outbox()` extensions.

## Quick example: `typed_node` in an existing graph

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from langtyped import ResourceRegistry, typed_node


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class State(TypedDict, total=False):
    question: Question
    answer: Answer


class LLM:
    def complete(self, prompt: str) -> str:
        return "A:" + prompt


registry = ResourceRegistry()
registry.register(LLM, LLM())


def answer(question: Question, llm: LLM) -> Answer:
    return Answer(text=llm.complete(question.text))


builder = StateGraph(State)
builder.add_node("answer", typed_node(answer, state_schema=State, registry=registry))
builder.add_edge(START, "answer")
builder.add_edge("answer", END)

graph = builder.compile()
state = graph.invoke({"question": {"text": "hi"}})
assert state["answer"] == Answer(text="A:hi")
```

## Shared graph configuration: `TypedGraph`

When several nodes share one schema, registry, context schema and outbox dispatchers, use the thin composition facade:

```python
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver

from langtyped import assistant_state, TypedGraph
from langgraph.graph import START
from langtyped.outbox import Outbox, OutboxAction


@assistant_state(provenance_limit=40, outbox=True)
class State(TypedDict, total=False):
    question: Question
    answer: Answer


tg = TypedGraph(State, registry=registry)


def send_notification(action: OutboxAction) -> None:
    print("notify", action.key)


tg.register_dispatcher("notify", send_notification)


@tg.typed_node
def draft(question: Question, llm: LLM, outbox: Outbox) -> Answer:
    outbox.act("notify", key=f"draft:{question.text}")
    return Answer(text=llm.complete(question.text))


tg.add_edge(START, "draft")
# add downstream nodes/edges (or conditional edges below)
compiled = tg.compile(checkpointer=InMemorySaver())   # normal CompiledStateGraph
report = tg.drain_outbox_sync(compiled, {"configurable": {"thread_id": "demo"}})
```

`@assistant_state` hides the reserved provenance/outbox fields (`provenance_limit=`,
`provenance_reducer=`, `outbox=`); plain `TypedDict` with manual fields still
works. `tg.builder` exposes the underlying native `StateGraph`.

## Typed routers and state

```python
from typing import Literal

from langtyped import typed_router


@typed_router(state_schema=State)
def choose_route(answer: Answer) -> Literal["review", "publish"]:
    return "review" if "draft" in answer.text else "publish"


# continuing the TypedGraph above: auto path_map from Literal/Enum
tg.add_conditional_edges("draft", choose_route)

# or without a decorator:
def pick_route(answer: Answer) -> Literal["review", "publish"]:
    return "review" if "draft" in answer.text else "publish"

tg.add_typed_conditional_edges("draft", pick_route)
```

Routers receive typed state fields/DI resources exactly like `typed_node`, never
write state/provenance/outbox, and can be async. Raw LangGraph path functions
and `builder.add_conditional_edges(...)` remain native escape hatches.

## Quick example: Knowledge / RAG

```python
from langtyped.knowledge import (
    format_context,
    init_embedder,
    KnowledgeBase,
    SqliteIndex,
)

# langtyped[langchain] installs langchain + langchain-openai
embedder = init_embedder("openai:text-embedding-3-small")
kb = KnowledgeBase(SqliteIndex("knowledge.db"), embedder)
kb.add_markdown(uri="docs/refund.md", text="# Refund Policy\n\nRefunds within 30 days.")
hits = kb.search("How long do refunds take?", top_k=4, hybrid=True)
context = format_context(hits)
```

GitLab/S3/Confluence/filesystem/HTTP connectors sync incrementally through
`kb.ingest_connector(...)`; retrieval can be exposed as a LangChain tool via
`kb.as_tool()` and evaluated with `evaluate_rag(...)`. See
[Knowledge / RAG](docs/en/knowledge.md).

## What is included

| Area | Highlights |
| --- | --- |
| **Agent quickstart** | Standard LangChain `create_agent` connected to `ChatAssistant.from_agent(...)` (SSE chat, sessions, traces, budgets, HITL approvals via `HumanInTheLoopMiddleware`), `@tool` alias for `typed_tool`, `ScriptedAgentModel`/`scripted_agent_model`, `langtyped new agent`, `langtyped demo`, `langtyped doctor` |
| **State composition** | `compose_state` / `agent_state` merge native `TypedDict`/`AgentState` schemas with `StateExtension`/`StateFieldSpec`, `TypedDictExtension` plugin schemas, built-in `provenance()`/`outbox()` extensions, namespace prefixes and strict conflict detection; works with `TypedGraph`, LangChain middleware and `create_agent(state_schema=...)` |
| **Tool catalog** | `ToolCatalog` over LangChain tools: base tools + `DeferredToolGroup` lazy groups, built-in `search_tools`/`load_tools`/`invoke_tool`, compact metadata search with tags/keywords, `ToolFilter` per-question visibility, `catalog.middleware()` for `create_agent`, direct `search/load/ainvoke_tool/fork/render_prompt` helpers |
| **Typed nodes** | Signature-based inputs/outputs, Pydantic boundary coercion, explicit `Channel`/`Relate`, `typed_router` for typed conditional edges with auto `path_map`/validation, `@assistant_state` decorator for provenance/outbox channels, raw-node escape hatches; `TypedGraph` aliases `@tg.node`/`@tg.router`, native node options (`metadata`, `retry_policy`, `timeout`, ...), `tg.chain(...)`, `tg.contracts()` with nested type schema registry; `/contracts/` type inspector (`Fields` / `JSON Schema` / `Used by`) |
| **Dependency injection** | `ResourceRegistry`, values/overrides, run/call-scoped factories, `Injected`, FastAPI-style `Depends(provider)` with nested dependencies, sync/async yield cleanup (`resource_scope`/`aresource_scope`), `ResourceKey`, `context_schema` |
| **Provenance & audit** | Content-addressed records, `state_provenance`, canonical `provenance_report` (JSON/Markdown), `verify_provenance`, stable `state_hash`; inline bounded journal or `provenance="sidecar"` (`SqliteProvenanceStore` / Postgres) with tiny checked-in head ledger; internal channels hidden from Studio JSON schemas via `SkipJsonSchema`; zero ref-hashing when provenance is off |
| **Reproducibility** | Canonical domain-separated hashing, LangChain model/tool record-replay, `@typed_tool` decorator, `ReplayMiss`, `verify_run`, lazy-hashed read-only checkpoint reconstruction |
| **Outbox** | Atomic side-effect intents in state, deterministic dedupe, kind-routed dispatchers, fail-loud drain, explicit retry, at-least-once contract, `outbox_limit` bounded reducer + `compact_outbox` payload/tombstone compaction |
| **Tracing** | SQLite `TraceStore` or `PostgresTraceStore` (DSN), FastAPI trace dashboard (pagination/stats/export/tags/sessions/live, configurable `TraceColumn` columns, optional Work `timeline` toggle), typed artifact flow (who produced/consumed each state artifact), FTS5/Postgres full-text search, keyset cursor pagination, facets/saved-views/compare APIs, LangChain callback spans, embeddings/vector-store wrappers, `@traced` selectors, `traced_resource`/`TraceCall` proxy, `collect_tool_runs()`/`ToolRun` aggregates, redaction, pricing, OTLP export |
| **Chat & FastAPI web** | `ChatAssistant` (SSE events, sessions, HITL resume, traces, pluggable `session_store`), `ChatAssistant.from_typed_graph`, `ChatAssistant.from_agent`, `tg.chat()`, `tg.fastapi()`, `assistant.mcp()` / `tg.mcp()` (optional `mcp` extra: `chat` + `answer` MCP tools, `langtyped://contracts` resource), `create_chat_app` helper with built-in dev chat UI + pluggable `create_chat_router`, `create_trace_router` (typed trace UI, `/contracts/` + `/api/contracts`, `/api/hitl`), `create_knowledge_router` (optional `web` extra); OpenAPI tags/schemas; `langtyped dev` / `demo --web` / `new` / `contracts` / `check` CLI; PostgreSQL tracing/sessions/checkpointer via `postgres` extra |
| **Knowledge & RAG** | `KnowledgeBase` ingestion/chunking/sync, connectors (GitLab, S3, Confluence, filesystem, HTTP, memory, GCS/Azure) with retry/backoff, PDF/Office extractors, LangChain embeddings + `SqliteEmbeddingCache`, SQLite/in-memory + `LangChainVectorStoreIndex`, hybrid RRF, MMR/`LangChainReranker`, `format_context`, `@typed_tool`, retrieval + LLM-judge RAG evals, persistent sync job ledger, `/knowledge` dashboard page/router |
| **Evals & gates** | Deterministic metrics, LLM judge with cache/budget, sync/async runners, JSON/HTML reports, baseline regression gates, config CLI, `langtyped-eval case-from-trace` trace→eval conversion |
| **Testing & budgets** | `langtyped.testing` scenarios with DI overrides + fault injection (`faulty_chat_model`, `faulty_tool`, `scripted_chat_model`), `tg.test_client()` (`GraphTestClient`); `RunBudget`/`BudgetGuard` cost/token/time/call limits via callbacks; `ChatAssistant` per-turn budgets |

## Documentation

| Document | English | Русский |
| --- | --- | --- |
| Documentation hub | [docs/en/README.md](docs/en/README.md) | [docs/ru/README.md](docs/ru/README.md) |
| Guided tour (simple → production) | [docs/en/tour.md](docs/en/tour.md) | [docs/ru/tour.md](docs/ru/tour.md) |
| Quickstart | [docs/en/quickstart.md](docs/en/quickstart.md) | [docs/ru/quickstart.md](docs/ru/quickstart.md) |
| Guide (`typed_node`, `TypedGraph`, routers, DI, state, provenance, replay, outbox) | [docs/en/guide.md](docs/en/guide.md) | [docs/ru/guide.md](docs/ru/guide.md) |
| Operations (tracing, dashboard, evals, security) | [docs/en/operations.md](docs/en/operations.md) | [docs/ru/operations.md](docs/ru/operations.md) |
| Knowledge / RAG | [docs/en/knowledge.md](docs/en/knowledge.md) | [docs/ru/knowledge.md](docs/ru/knowledge.md) |
| Migration from LangGraph | [docs/en/migration.md](docs/en/migration.md) | [docs/ru/migration.md](docs/ru/migration.md) |
| Design & architecture | [docs/en/design.md](docs/en/design.md) | [docs/ru/design.md](docs/ru/design.md) |
| LLM/agent context | [AGENTS.md](AGENTS.md), [llms.txt](llms.txt), [skills/langtyped/SKILL.md](skills/langtyped/SKILL.md) | [AGENTS.md](AGENTS.md), [llms.txt](llms.txt) |

## Development

```bash
uv sync --all-extras
uv run ruff check src tests examples benchmarks
uv run ruff format --check src tests examples benchmarks
uv run mypy
uv run pytest -q
uv run pytest -q --cov=langtyped --cov-report=term-missing
uv run python examples/refund.py
uv run python -m examples.tour
uv run python -m examples.migration_demo.run_demo
uv run python -m examples.knowledge_rag
uv build
```

## Examples

Start with [`examples/README.md`](examples/README.md) — clone-and-run commands
for every example and the 8-stage offline tour:

```bash
uv sync --all-extras
uv run python -m examples.tour
uv run python -m examples.tour --web
```

| Example | What it shows |
| --- | --- |
| [`examples/tour`](examples/tour/README.md) | 8 runnable stages: `create_agent`, HITL, `TypedGraph`/contracts/artifact flow, `ToolCatalog`, DI/budgets, traces/evals, existing FastAPI embedding, MCP |
| [`examples/agent_quickstart`](examples/agent_quickstart/README.md) | Offline LangChain `create_agent` + `@tool` + `HumanInTheLoopMiddleware` + `ChatAssistant.from_agent` quickstart using a scripted LangChain model |
| [`examples/existing_fastapi`](examples/existing_fastapi/README.md) | Embedding langtyped chat, contracts, traces and HITL into an existing FastAPI app with host auth, lifespan and per-request `Depends` overrides |
| [`examples/support`](examples/support/README.md) | **Flagship Northstar Support**: `compose_state` + `TypedGraph` fan-out with traced `KnowledgeBase` policy retrieval, deterministic refunds, decision-hash/TTL-bound manager approval (`stale`/`expired`), idempotent outbox refund ledger, audit receipts, guarded optional LLM polish, custom trace columns, scenarios gate and full FastAPI console |
| [`examples/support_chat`](examples/support_chat/README.md) | Minimal FastAPI web chat, typed refund workflow, HITL manager approval, `@assistant_state`, `typed_router`, provenance, trace dashboard |
| [`examples/devops`](examples/devops/README.md) | Product-shaped ops assistant: specialist routing, clarify/approval HITL, guardrails, roles, outbox memory, custom frontend, optional DeepSeek/OpenRouter via LangChain `ChatOpenAI` from `.env` |
| [`examples/knowledge_rag`](examples/knowledge_rag/README.md) | RAG block + assistant: markdown/connector sync → chunks → LangChain embeddings → hybrid index → context/tool → retrieval + RAG evals + traces; FastAPI SSE chat with citations and `/knowledge` UI |
| [`examples/langchain_agent`](examples/langchain_agent/README.md) | LangChain `create_agent` wrapped in `typed_node`/`TypedGraph` with nested traces + record/replay |
| [`examples/migration_demo`](examples/migration_demo/README.md) | State-dict LangGraph migration parity + tracing + eval gates |
| [`examples/refund.py`](examples/refund.py) | Fan-in typed nodes, DI and provenance Mermaid report |
| [`examples/typed_node_traced.py`](examples/typed_node_traced.py) | Minimal `typed_node` + `trace_graph` + FastAPI trace dashboard |

Web examples need the optional `web` extra:

```bash
uv sync --all-extras
uv run python -m examples.support        # http://127.0.0.1:8000 (flagship)
uv run python -m examples.support_chat   # http://127.0.0.1:8000 (minimal)
uv run python -m examples.devops         # http://127.0.0.1:8000
uv run python -m examples.knowledge_rag --web    # RAG chat console
uv run python -m examples.langchain_agent
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
