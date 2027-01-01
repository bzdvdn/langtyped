> New here? Start with the guided [Tour](tour.md) — one path from a 15-line
> agent to typed graphs, DI, tracing/evals and FastAPI embedding.

# Quickstart

## Requirements and installation

- Python 3.11–3.13
- Core runtime dependencies: `langgraph>=1.0,<2`, `pydantic>=2.10`
- Core tracing/evals/OTLP need no third-party packages (standard library)
- Optional extras: `web` (`fastapi`, `uvicorn`) for FastAPI chat/dashboard; `langchain` (`langchain` + `langchain-openai` providers) for `create_agent` and knowledge/RAG embeddings; `knowledge` (`httpx`) for GitLab/Confluence/HTTP connectors; `knowledge-pdf`/`knowledge-office` for PDF/DOCX/XLSX/PPTX extraction, `knowledge-s3`/`knowledge-gcs`/`knowledge-azure` for cloud storage connectors; `postgres` (`psycopg`, `langgraph-checkpoint-postgres`) for PostgreSQL tracing, chat sessions and checkpointers

```bash
pip install langtyped
# or
uv add langtyped
# local development checkout
uv sync --all-extras
```

## 1. `typed_node` inside an existing graph

Keep your `StateGraph`, schema, reducers, checkpointer and edges. Wrap one
handler at a time:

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

`typed_node` binds parameters to state fields by explicit `Channel("field")`,
then parameter name, then a unique model type. Ambiguous same-type fields fail
early with `ContractError`.

## 2. Shared configuration with `TypedGraph`

`TypedGraph` removes repeated `state_schema`/`registry` arguments and can own
the outbox dispatcher registry:

```python
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from langtyped import assistant_state, TypedGraph
from langgraph.graph import END, START
from langtyped.outbox import Outbox, OutboxAction


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


@assistant_state(provenance=False, outbox=True)
class State(TypedDict, total=False):
    question: Question
    answer: Answer


tg = TypedGraph(State)
tg.register(LLM, LLM())


def send_notification(action: OutboxAction) -> None:
    print("notify", action.key)


tg.register_dispatcher("notify", send_notification)


@tg.typed_node
def answer(question: Question, llm: LLM, outbox: Outbox) -> Answer:
    outbox.act("notify", key=f"answer:{question.text}")
    return Answer(text=llm.complete(question.text))


tg.add_edge(START, "answer").add_edge("answer", END)
graph = tg.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "demo"}}
state = graph.invoke({"question": {"text": "hi"}}, config)
report = tg.drain_outbox_sync(graph, config)
```

`tg.builder` is the native LangGraph `StateGraph` for raw nodes and advanced
topology. `tg.drain_outbox_sync(graph, config)` uses the registered dispatchers;
`await tg.drain_outbox(graph, config)` is the async form. Note that draining
requires a checkpointer on the compiled graph when you want `dispatched/failed`
bookkeeping persisted. `@assistant_state` injects the outbox/provenance channels
so you do not have to declare `__langtyped_*` fields manually; see
[Guide](guide.md#declarative-state-with-assistant_state).

## 3. Opt-in provenance and audit

Enable provenance with `@assistant_state(...)` (or add the hidden state field
manually) to record content-addressed inputs, outputs and relations:

```python
from typing import TypedDict

from langtyped import assistant_state
from langtyped.graph import provenance_report, state_provenance, verify_provenance


@assistant_state(provenance_limit=40, outbox=False)
class State(TypedDict, total=False):
    question: Question
    answer: Answer


# ...compile and invoke the graph...

view = state_provenance(state, State, Answer)
print(view.to_mermaid())

report = provenance_report(state, State, Answer)
print(report.to_markdown())
assert verify_provenance(state, State, Answer)
```

## 4. Record/replay and reproducibility

```python
from langtyped.replay import (
    checkpoint_history,
    RecordingChatModel,
    ReplayChatModel,
    state_at_checkpoint,
    verify_run,
)

# Wrap your real LangChain chat model in RecordingChatModel(..., path)
# and use ReplayChatModel(path) in replay runs.
report = verify_run(
    lambda: graph.invoke({"question": {"text": "hi"}}),
    state_schema=State,
    repeat=2,
)
report.assert_ok()
```

`ReplayMiss` is raised when the run diverges from the recording.
`checkpoint_history` and `state_at_checkpoint` reconstruct hashed state views
without executing nodes.

## 5. Tracing and evals

```python
from langtyped import Tracer
from langtyped.evals import evaluate_graph, exact_match
from langtyped.tracing import trace_graph

traced = trace_graph(graph, tracer=Tracer("traces.db"), name="quickstart")
report = evaluate_graph(
    traced,
    [{"id": "one", "input": {"question": {"text": "hi"}}, "expected": {"text": "A:hi"}}],
    extract="answer",
    metrics={"exact_match": exact_match()},
)
report.save("eval_report.json")
```

See [Operations](operations.md) for complete tracing, dashboard, OTLP, evals
and CI gate examples.

## 6. FastAPI web chat (`web` extra)

```bash
uv sync --all-extras   # or: pip install 'langtyped[web]'
uv run python -m examples.support        # flagship support console
uv run python -m examples.support_chat   # minimal support chat
uv run python -m examples.devops         # http://127.0.0.1:8000
```

The reusable pieces are `langtyped.chat.ChatAssistant` and pluggable
`langtyped.web` routers:

```python
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from langtyped.chat import ChatAssistant
from langtyped.web import create_chat_router, create_trace_router

assistant = ChatAssistant(graph, input_builder=lambda turn: {"question": Question(text=turn.message)})
app = FastAPI(title="Support")
app.include_router(create_chat_router(assistant))
app.include_router(create_trace_router(assistant.store))
app.mount("/", StaticFiles(directory="web", html=True), name="web")
```

`examples/devops` runs offline deterministically by default and can optionally
use a real DeepSeek or OpenRouter LLM: copy `examples/devops/.env.example` to
`.env`, set `DEEPSEEK_API_KEY` or `OPENROUTER_API_KEY`, and restart the app (see
its [README](../../examples/devops/README.md) for all variables).

The flagship [`examples/support`](../../examples/support/README.md) app adds
parallel knowledge retrieval, decision-hash/TTL-bound approvals, an idempotent
outbox refund ledger, audit receipts and guarded optional LLM polish on top of
the same `ChatAssistant`/FastAPI pieces. Run its offline CLI walkthrough with
`uv run python -m examples.support.demo`; run the contracts/scenarios gate with
`uv run python -m langtyped.cli check examples.support.scenarios:graph
--scenarios examples.support.scenarios:SCENARIOS`.

See [Guide](guide.md) §9, [Operations](operations.md), and the
[`examples/support`](../../examples/support/README.md) /
[`examples/support_chat`](../../examples/support_chat/README.md) /
[`examples/devops`](../../examples/devops/README.md) /
[`examples/langchain_agent`](../../examples/langchain_agent/README.md) apps.

## 7. Knowledge / RAG (`knowledge` + `langchain` extras)

```python
from langtyped.knowledge import (
    format_context,
    init_embedder,
    KnowledgeBase,
    SqliteIndex,
)

embedder = init_embedder("openai:text-embedding-3-small")  # reads OPENAI_API_KEY
kb = KnowledgeBase(SqliteIndex("knowledge.db"), embedder)
kb.add_markdown(uri="docs/refund.md", text="# Refund Policy\n\nRefunds within 30 days.")
hits = kb.search("How long do refunds take?", top_k=4, hybrid=True)
context = format_context(hits)
```

See [Knowledge / RAG](knowledge.md) for connectors (GitLab, S3, Confluence,
filesystem, HTTP), extractors, `LangChainVectorStoreIndex`, rerankers,
`evaluate_rag`, the `/knowledge` dashboard page and the
[`examples/knowledge_rag`](../../examples/knowledge_rag/README.md) assistant.

## 8. Composable state (`compose_state` / `agent_state`)

Merge langtyped channels, plugin state schemas and reusable extensions while
keeping a native LangGraph `TypedDict`:

```python
from langtyped import agent_state, compose_state
from langtyped.state import outbox
from langtyped.state.extensions import provenance

State = compose_state(ChatState, provenance(limit=20), outbox(), PluginState)
AgentState = agent_state(provenance(limit=20), outbox(), response_format=Reply)
```

`State` works with `TypedGraph`/`typed_node`; pass `AgentState` to
`create_agent(..., state_schema=AgentState)`. Custom plugins implement
`StateExtension.fields()` and `StateFieldSpec`; existing plugin TypedDicts can
be passed directly or via `TypedDictExtension(..., namespace=...)`. See
[Guide](guide.md) §16.

## 9. MCP server (`mcp` extra)

The same assistant or `TypedGraph` can be exposed over MCP without replacing
HTTP routers:

```bash
pip install 'langtyped[mcp]'
```

```python
server = assistant.mcp()       # tools: chat, answer; run with server.run()
# or: server = tg.mcp(input_model=Question, output_field="answer")
server.run(transport="stdio")  # or "streamable-http"
```

`chat` returns `status="reply"` or `"approval"`/`"question"` with `thread_id`;
resume HITL with the `answer` tool (`approved=`, `note=`, `text=` or `value=`).
See [Guide](guide.md) §15. `langtyped new agent` also creates a project
`AGENTS.md`; repo-level agent context lives in
[`AGENTS.md`](../../AGENTS.md), [`llms.txt`](../../llms.txt) and
[`skills/langtyped/SKILL.md`](../../skills/langtyped/SKILL.md).
