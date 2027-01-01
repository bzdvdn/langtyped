# langtyped documentation

[Documentation index](README.md) · [Tour](tour.md) · [Quickstart](quickstart.md) · [Guide](guide.md) · [Operations](operations.md) · [Migration](migration.md) · [Design](design.md)
[Русская документация](../ru/README.md)

`langtyped` is a thin, typed toolkit for existing LangGraph graphs: typed node
signatures, annotation-driven dependency injection, provenance and audit,
deterministic replay, durable outbox, local-first tracing and evals/gates.

The library does **not** replace LangGraph. A `typed_node` handler is compiled
into a normal LangGraph node; `TypedGraph` is an optional composition facade
that builds a normal `StateGraph`/`CompiledStateGraph`. Your state schema,
reducers, checkpointer, `Command`/`Send`, `interrupt`, streaming and
Studio/Server compatibility stay native.

## Documentation map

| Document | What is inside |
| --- | --- |
| [Tour](tour.md) | Guided path from a 15-line `create_agent` app to `TypedGraph`, ToolCatalog, DI, budgets, tracing/evals and FastAPI embedding |
| [Quickstart](quickstart.md) | Install, first `typed_node` graph, `TypedGraph`, `@assistant_state`, provenance, outbox, tracing, evals, FastAPI chat and Knowledge/RAG |
| [Guide](guide.md) | Complete reference for `typed_node`, `TypedGraph`, `typed_router`, `@assistant_state`, state composition (`compose_state`/`agent_state`), DI, channels, provenance, hashing, replay, outbox, `ChatAssistant`/web routers, ToolCatalog and MCP |
| [Operations](operations.md) | Tracing (SQLite/PostgreSQL), FastAPI trace/knowledge dashboards, OTLP, evals/gates, CLI, security and trust boundaries |
| [Knowledge / RAG](knowledge.md) | `KnowledgeBase`, documents/chunkers, GitLab/S3/Confluence/filesystem/HTTP connectors + retry/sync, PDF/Office extractors, LangChain embeddings + cache, SQLite/in-memory + LangChain vector store indexes, MMR/rerank, retrieval + RAG evals, sync job ledger, `/knowledge` UI, assistant example, tracing |
| [Migration](migration.md) | Incremental migration from plain `StateGraph` nodes to `typed_node` |
| [Design](design.md) | Architecture, module boundaries, guarantees and limits |

## At a glance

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
```

Requirements: Python 3.11+, `langgraph>=1.0,<2`, `pydantic>=2.10`. Tracing
core, evals and OTLP export depend only on the standard library plus core
dependencies. The optional `web` extra adds FastAPI/uvicorn for
`ChatAssistant` routers, the trace dashboard and the `/knowledge` page; `langchain` adds LangChain 1.x
providers (`langchain-openai` included) for the `create_agent` and knowledge/
RAG examples; `knowledge` adds `httpx` for the HTTP/GitLab/Confluence
connectors, `knowledge-pdf` adds `pypdf`, `knowledge-office` adds
python-docx/openpyxl/python-pptx, and `knowledge-s3`/`knowledge-gcs`/
`knowledge-azure` add their cloud SDKs; `postgres` adds `psycopg` +
`langgraph-checkpoint-postgres` for `PostgresTraceStore`,
`PostgresSessionStore`, `PostgresProvenanceStore` and PostgreSQL LangGraph
checkpointers; `mcp` adds `mcp` for `assistant.mcp()` / `tg.mcp()` FastMCP
servers. LangChain vector-store providers
(e.g. `langchain-qdrant`, `langchain-chroma`, `langchain-postgres`) are
installed separately and plug into `LangChainVectorStoreIndex`.

Agent/LLM context: [`AGENTS.md`](../../AGENTS.md), [`llms.txt`](../../llms.txt)
and [`skills/langtyped/SKILL.md`](../../skills/langtyped/SKILL.md).

See the root [README](../../README.md) for install commands and the project
checklist.
