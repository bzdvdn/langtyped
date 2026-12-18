# fast_assistant

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Typed node contracts, dependency injection, provenance, replay, outbox, tracing and evals — as a thin layer over your existing LangGraph `StateGraph`.**

`fast_assistant` does not replace LangGraph. It wraps handlers into normal LangGraph nodes while keeping your state schema, reducers, checkpointer, `Command`/`Send`, `interrupt`, streaming and Studio/Server compatibility unchanged.

**Documentation:** [English](docs/en/README.md) · [Русский](docs/ru/README.md)  
**Version:** `0.1.0` · **Python:** 3.11–3.13 · **Core deps:** `langgraph`, `pydantic` (tracing/evals core and OTLP are stdlib; optional extras: `web`, `langchain`, `knowledge`/`knowledge-pdf`/`knowledge-office`/`knowledge-s3`/`knowledge-gcs`/`knowledge-azure`)

## Install

```bash
pip install fast_assistant
# or with uv
uv add fast_assistant
# development checkout
uv sync --all-extras
```

## Quick example: `typed_node` in an existing graph

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from fast_assistant import ResourceRegistry, typed_node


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
from fast_assistant import END, START, OutboxAction, TypedGraph

tg = TypedGraph(State, registry=registry)


def send_notification(action: OutboxAction) -> None:
    print("notify", action.key)


tg.register_dispatcher("notify", send_notification)

@tg.typed_node
def draft(question: Question, llm: LLM) -> Answer:
    return Answer(text=llm.complete(question.text))

tg.add_edge(START, "draft").add_edge("draft", END)
compiled = tg.compile(checkpointer=my_checkpointer)   # normal CompiledStateGraph
```

`tg.builder` exposes the underlying native `StateGraph`; `typed_node(...)` remains available as a standalone function.

## What is included

| Area | Highlights |
| --- | --- |
| **Typed nodes** | Signature-based inputs/outputs, Pydantic boundary coercion, explicit `Channel`/`Relate`, `typed_router` for typed conditional edges with auto `path_map`/validation, `@assistant_state` TypedDict decorator for provenance/outbox channels, raw-node escape hatches |
| **Dependency injection** | `ResourceRegistry`, values/overrides, run/call-scoped factories, `Injected`, `ResourceKey`, `context_schema`, per-run `resource_scope` |
| **Provenance & audit** | Opt-in content-addressed records, `state_provenance`, canonical `provenance_report` (JSON/Markdown), `verify_provenance`, stable `state_hash` |
| **Reproducibility** | Canonical domain-separated hashing, LangChain model/tool record-replay, `@typed_tool` decorator, `ReplayMiss`, `verify_run`, read-only checkpoint reconstruction |
| **Outbox** | Atomic side-effect intents in state, deterministic dedupe, kind-routed dispatchers, fail-loud drain, explicit retry, at-least-once contract |
| **Tracing** | SQLite `TraceStore`, production FastAPI trace dashboard (pagination/stats/export/tags/sessions/live, reactifact-style UI, configurable `TraceColumn` fields), LangChain callback spans, embeddings/vector-store wrappers, redaction, pricing, OTLP export |
| **Chat & FastAPI web** | `ChatAssistant` (SSE events, sessions, HITL resume, traces) + pluggable `create_chat_router` / `create_trace_router` (optional `web` extra) |
| **Knowledge & RAG** | `KnowledgeBase` ingestion/chunking/sync, connectors (GitLab, S3, Confluence, filesystem, HTTP, memory, GCS/Azure) with retry/backoff, PDF/Office extractors, LangChain embedding providers + `SqliteEmbeddingCache`, SQLite/in-memory + `LangChainVectorStoreIndex` (Qdrant/Chroma/PGVector), hybrid RRF, MMR/`LangChainReranker`, `format_context`, `@typed_tool`, retrieval + LLM-judge RAG evals, persistent sync job ledger, `/knowledge` dashboard page/router, RAG chat assistant example, nested traces |
| **Evals & gates** | Deterministic metrics, LLM judge with cache/budget, sync/async runners, JSON/HTML reports, baseline regression gates, config CLI |

## Documentation

| Document | English | Русский |
| --- | --- | --- |
| Documentation hub | [docs/en/README.md](docs/en/README.md) | [docs/ru/README.md](docs/ru/README.md) |
| Quickstart | [docs/en/quickstart.md](docs/en/quickstart.md) | [docs/ru/quickstart.md](docs/ru/quickstart.md) |
| Guide (`typed_node`, DI, provenance, replay, outbox) | [docs/en/guide.md](docs/en/guide.md) | [docs/ru/guide.md](docs/ru/guide.md) |
| Operations (tracing, dashboard, evals, security) | [docs/en/operations.md](docs/en/operations.md) | [docs/ru/operations.md](docs/ru/operations.md) |
| Knowledge / RAG | [docs/en/knowledge.md](docs/en/knowledge.md) | [docs/ru/knowledge.md](docs/ru/knowledge.md) |
| Migration from LangGraph | [docs/en/migration.md](docs/en/migration.md) | [docs/ru/migration.md](docs/ru/migration.md) |
| Design & architecture | [docs/en/design.md](docs/en/design.md) | [docs/ru/design.md](docs/ru/design.md) |

## Development

```bash
uv sync --all-extras
uv run ruff check src tests examples benchmarks
uv run ruff format --check src tests examples benchmarks
uv run mypy
uv run pytest -q
uv run pytest -q --cov=fast_assistant --cov-report=term-missing
uv run python examples/refund.py
uv run python -m examples.migration_demo.run_demo
uv run python -m examples.knowledge_rag
```

## Examples

| Example | What it shows |
| --- | --- |
| [`examples/support_chat`](examples/support_chat/README.md) | FastAPI web chat, typed refund workflow, HITL manager approval, provenance, trace dashboard |
| [`examples/devops`](examples/devops/README.md) | Product-shaped ops assistant: specialist routing, clarify/approval HITL, guardrails, roles, outbox memory, custom frontend, optional DeepSeek/OpenRouter via LangChain `ChatOpenAI` from `.env` |
| [`examples/knowledge_rag`](examples/knowledge_rag/README.md) | RAG block + assistant: markdown/connector sync → chunks → LangChain embeddings → hybrid index → context/tool → retrieval + RAG evals + traces; FastAPI SSE chat with citations and `/knowledge` UI |
| [`examples/langchain_agent`](examples/langchain_agent/README.md) | LangChain `create_agent` wrapped in `typed_node`/`TypedGraph` with nested traces + record/replay |
| [`examples/migration_demo`](examples/migration_demo/README.md) | State-dict LangGraph migration parity + tracing + eval gates |
| [`examples/refund.py`](examples/refund.py) | Fan-in typed nodes, DI and provenance Mermaid report |
| [`examples/typed_node_traced.py`](examples/typed_node_traced.py) | Minimal `typed_node` + `trace_graph` + FastAPI trace dashboard |

Web examples need the optional web extra:

```bash
uv sync --all-extras
uv run python -m examples.support_chat   # http://127.0.0.1:8000
uv run python -m examples.devops         # http://127.0.0.1:8000
uv run python -m examples.langchain_agent
uv run python -m examples.knowledge_rag --web    # RAG chat console
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
