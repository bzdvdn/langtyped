# Документация langtyped

[Индекс документации](README.md) · [Tour](tour.md) · [Быстрый старт](quickstart.md) · [Руководство](guide.md) · [Эксплуатация](operations.md) · [Миграция](migration.md) · [Архитектура](design.md)
[English documentation](../en/README.md)

`langtyped` — тонкий типизированный слой для существующих LangGraph-графов:
типизированные сигнатуры узлов, DI по аннотациям, provenance и аудит,
детерминированный replay, durable outbox, локальный tracing и evals/gates.

Библиотека **не заменяет LangGraph**. Обработчик `typed_node` компилируется в
обычный узел LangGraph; `TypedGraph` — опциональный фасад композиции, который
собирает обычный `StateGraph`/`CompiledStateGraph`. Схема состояния, reducer'ы,
checkpointer, `Command`/`Send`, `interrupt`, стриминг и совместимость со
Studio/Server остаются нативными.

## Карта документации

| Документ | Что внутри |
| --- | --- |
| [Tour](tour.md) | Пошаговый путь от 15-строчного `create_agent`-приложения до `TypedGraph`, ToolCatalog, DI, бюджетов, трейсов/evals и встраивания в FastAPI |
| [Быстрый старт](quickstart.md) | Установка, первый граф с `typed_node`, `TypedGraph`, `@assistant_state`, provenance, outbox, tracing, evals, FastAPI-чат и Knowledge/RAG |
| [Руководство](guide.md) | Полный справочник по `typed_node`, `TypedGraph`, `typed_router`, `@assistant_state`, композиции state (`compose_state`/`agent_state`), DI, каналам, provenance, хэшированию, replay, outbox, `ChatAssistant`/web-роутерам, ToolCatalog и MCP |
| [Эксплуатация](operations.md) | Tracing (SQLite/PostgreSQL), FastAPI trace/knowledge dashboards, OTLP, evals/gates, CLI, безопасность и границы доверия |
| [Knowledge / RAG](knowledge.md) | `KnowledgeBase`, документы/чанкеры, коннекторы GitLab/S3/Confluence/filesystem/HTTP + retry/синхронизация, PDF/Office extractors, LangChain embeddings + кэш, SQLite/in-memory + LangChain vector store индексы, MMR/rerank, оценка retrieval + RAG, журнал sync-задач, `/knowledge` UI, пример ассистента, tracing |
| [Миграция](migration.md) | Пошаговая миграция с обычных узлов `StateGraph` на `typed_node` |
| [Архитектура](design.md) | Архитектура, границы модулей, гарантии и ограничения |

## Коротко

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

Требования: Python 3.11+, `langgraph>=1.0,<2`, `pydantic>=2.10`. Tracing
core, evals и OTLP используют только стандартную библиотеку и core-зависимости.
Опциональный extra `web` добавляет FastAPI/uvicorn для роутеров
`ChatAssistant`, trace dashboard и страницу `/knowledge`; `langchain` — LangChain 1.x провайдеры
(включая `langchain-openai`) для примеров `create_agent` и knowledge/RAG;
`knowledge` добавляет `httpx` для HTTP/GitLab/Confluence-коннекторов,
`knowledge-pdf` — `pypdf`, `knowledge-office` — python-docx/openpyxl/python-pptx,
а `knowledge-s3`/`knowledge-gcs`/`knowledge-azure` — соответствующие cloud SDK;
`postgres` — `psycopg` + `langgraph-checkpoint-postgres` для
`PostgresTraceStore`, `PostgresSessionStore`, `PostgresProvenanceStore` и
PostgreSQL-checkpointer'ов LangGraph; `mcp` добавляет `mcp` для FastMCP-серверов
`assistant.mcp()` / `tg.mcp()`. LangChain vector-store провайдеры (например `langchain-qdrant`,
`langchain-chroma`, `langchain-postgres`) ставятся отдельно и подключаются через
`LangChainVectorStoreIndex`.

Контекст для агентов/LLM: [`AGENTS.md`](../../AGENTS.md),
[`llms.txt`](../../llms.txt) и [`skills/langtyped/SKILL.md`](../../skills/langtyped/SKILL.md).

Команды установки и чек-лист разработки — в корневом [README](../../README.md).
