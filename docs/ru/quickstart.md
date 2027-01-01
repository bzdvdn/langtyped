> Впервые здесь? Начните с пошагового [Tour](tour.md) — один путь от
> 15-строчного агента до typed-графов, DI, трейсов/evals и FastAPI.

# Быстрый старт

## Требования и установка

- Python 3.11–3.13
- Основные зависимости: `langgraph>=1.0,<2`, `pydantic>=2.10`
- Для tracing/evals/OTLP в core третьи зависимости не нужны (стандартная библиотека)
- Опциональные extras: `web` (`fastapi`, `uvicorn`) для FastAPI-чата/dashboard; `langchain` (провайдеры `langchain` + `langchain-openai`) для `create_agent` и knowledge/RAG-эмбеддингов; `knowledge` (`httpx`) для GitLab/Confluence/HTTP-коннекторов; `knowledge-pdf`/`knowledge-office` для извлечения PDF/DOCX/XLSX/PPTX, `knowledge-s3`/`knowledge-gcs`/`knowledge-azure` для облачных хранилищ; `postgres` (`psycopg`, `langgraph-checkpoint-postgres`) для PostgreSQL tracing, чат-сессий и checkpointer'ов

```bash
pip install langtyped
# или
uv add langtyped
# локальная разработка
uv sync --all-extras
```

## 1. `typed_node` внутри существующего графа

Сохраните свой `StateGraph`, схему состояния, reducer'ы, checkpointer и рёбра.
Оборачивайте обработчики по одному:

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

`typed_node` привязывает параметры к полям состояния по явному
`Channel("field")`, затем по имени параметра, затем по уникальному типу модели.
Неоднозначность полей одного типа сразу даёт `ContractError`.

## 2. Общая конфигурация через `TypedGraph`

`TypedGraph` убирает дублирование `state_schema`/`registry` и хранит реестр
outbox-диспетчеров:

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

`tg.builder` — это нативный `StateGraph` для raw-узлов и сложной топологии.
`tg.drain_outbox_sync(graph, config)` использует зарегистрированные диспетчеры;
`await tg.drain_outbox(graph, config)` — асинхронная форма. Для сохранения
статусов `dispatched/failed` нужен checkpointer. `@assistant_state` сам
добавляет outbox/provenance-каналы, так что вручную объявлять
`__langtyped_*` поля не нужно; см.
[Руководство](guide.md#декларативный-state-через-assistant_state).

## 3. Опциональный provenance и аудит

Включите provenance через `@assistant_state(...)` (или добавьте скрытое поле
состояния вручную), чтобы записывать контент-адресуемые входы, выходы и связи:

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

## 4. Record/replay и воспроизводимость

```python
from langtyped.replay import (
    checkpoint_history,
    RecordingChatModel,
    ReplayChatModel,
    state_at_checkpoint,
    verify_run,
)

# Оберните реальную LangChain-модель: RecordingChatModel(model, "llm.jsonl", ...)
# В replay-запуске используйте ReplayChatModel("llm.jsonl", ...).
report = verify_run(
    lambda: graph.invoke({"question": {"text": "hi"}}),
    state_schema=State,
    repeat=2,
)
report.assert_ok()
```

При расхождении запроса/ключа поднимается `ReplayMiss`; живая модель не
вызывается. `checkpoint_history` и `state_at_checkpoint` читают чекпоинты и
строят `CheckpointView` с `state_hash` без выполнения узлов.

## 5. Tracing и evals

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

См. [Эксплуатация](operations.md) — там полные примеры tracing, dashboard,
OTLP, evals, `Gate`/`BaselineGate` и CLI.

## 6. FastAPI web-чат (extra `web`)

```bash
uv sync --all-extras   # или: pip install 'langtyped[web]'
uv run python -m examples.support        # flagship support console
uv run python -m examples.support_chat   # minimal support chat
uv run python -m examples.devops         # http://127.0.0.1:8000
```

Переиспользуемые части — `langtyped.chat.ChatAssistant` и подключаемые
роутеры `langtyped.web`:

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

`examples/devops` по умолчанию работает офлайн и детерминированно, а при
желании использует реальный LLM DeepSeek или OpenRouter: скопируйте
`examples/devops/.env.example` в `.env`, укажите `DEEPSEEK_API_KEY` или
`OPENROUTER_API_KEY` и перезапустите приложение (все переменные — в его
[README](../../examples/devops/README.md)).

Флагманский пример [`examples/support`](../../examples/support/README.md)
добавляет параллельный retrieval политики, approval с привязкой к hash/TTL,
идемпотентный outbox-ledger возвратов, audit receipts и опциональный LLM-полиш с
проверкой фактов поверх тех же `ChatAssistant`/FastAPI-частей. Офлайн CLI-прогон:
`uv run python -m examples.support.demo`; contracts/scenarios gate:
`uv run python -m langtyped.cli check examples.support.scenarios:graph
--scenarios examples.support.scenarios:SCENARIOS`.

Подробнее: [Руководство](guide.md) §9, [Эксплуатация](operations.md) и примеры
[`examples/support`](../../examples/support/README.md),
[`examples/support_chat`](../../examples/support_chat/README.md),
[`examples/devops`](../../examples/devops/README.md),
[`examples/langchain_agent`](../../examples/langchain_agent/README.md).

## 7. Knowledge / RAG (extras `knowledge` + `langchain`)

```python
from langtyped.knowledge import (
    format_context,
    init_embedder,
    KnowledgeBase,
    SqliteIndex,
)

embedder = init_embedder("openai:text-embedding-3-small")  # читает OPENAI_API_KEY
kb = KnowledgeBase(SqliteIndex("knowledge.db"), embedder)
kb.add_markdown(uri="docs/refund.md", text="# Refund Policy\n\nRefunds within 30 days.")
hits = kb.search("How long do refunds take?", top_k=4, hybrid=True)
context = format_context(hits)
```

Подробнее: [Knowledge / RAG](knowledge.md) — коннекторы (GitLab, S3,
Confluence, filesystem, HTTP), extractors, `LangChainVectorStoreIndex`,
реранкеры, `evaluate_rag`, страница `/knowledge` и
[`examples/knowledge_rag`](../../examples/knowledge_rag/README.md).

## 8. Композируемое состояние (`compose_state` / `agent_state`)

Объединяйте каналы langtyped, state-схемы плагинов и переиспользуемые
расширения, сохраняя нативный `TypedDict` LangGraph:

```python
from langtyped import agent_state, compose_state
from langtyped.state import outbox
from langtyped.state.extensions import provenance

State = compose_state(ChatState, provenance(limit=20), outbox(), PluginState)
AgentState = agent_state(provenance(limit=20), outbox(), response_format=Reply)
```

`State` работает с `TypedGraph`/`typed_node`; передавайте `AgentState` в
`create_agent(..., state_schema=AgentState)`. Плагины реализуют
`StateExtension.fields()` и `StateFieldSpec`; существующие TypedDict-схемы
плагинов можно передать напрямую или через
`TypedDictExtension(..., namespace=...)`. Смотрите [Руководство](guide.md) §16.

## 9. MCP-сервер (extra `mcp`)

Тот же ассистент или `TypedGraph` можно отдать по MCP, не заменяя HTTP-
роутеры:

```bash
pip install 'langtyped[mcp]'
```

```python
server = assistant.mcp()       # tools: chat, answer; запуск через server.run()
# или: server = tg.mcp(input_model=Question, output_field="answer")
server.run(transport="stdio")  # или "streamable-http"
```

`chat` возвращает `status="reply"` или `"approval"`/`"question"` с `thread_id`;
продолжайте HITL через tool `answer` (`approved=`, `note=`, `text=` или
`value=`). Смотрите [Руководство](guide.md) §15. `langtyped new agent` также
создаёт проектный `AGENTS.md`; контекст для агентов репозитория —
[`AGENTS.md`](../../AGENTS.md), [`llms.txt`](../../llms.txt) и
[`skills/langtyped/SKILL.md`](../../skills/langtyped/SKILL.md).
