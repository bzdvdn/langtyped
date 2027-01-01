# Tour: от простого агента к production-графу

Это пошаговый путь. Проходить все этапы необязательно: каждый следующий
строится на предыдущем, сохраняет `state dict` LangGraph и нативную семантику
графа, а главное — остаётся опциональным.

Запускаемая версия в репозитории:

```bash
uv sync --all-extras
uv run python -m examples.tour          # все этапы офлайн
uv run python -m examples.tour --web    # встроенная браузерная витрина
```

Смотрите [`examples/README.md`](../../examples/README.md) и
[`examples/tour/README.md`](../../examples/tour/README.md).

## 0. Попробовать без API-ключа

```bash
pip install 'langtyped[langchain,web]'

langtyped demo             # офлайн CLI-агент с tool-вызовом и трейсом
langtyped demo --web       # офлайн chat UI + /traces + /contracts/ + HITL
```

`langtyped demo --web` поднимает небольшой офлайн typed-граф с симуляцией
approval для возврата. Откройте `http://127.0.0.1:8000`, отправьте
`refund ORD-1`, одобрите или отклоните действие и посмотрите трейс и
контракты из верхней панели.

## 1. Минимальный полезный агент

Оставьте агентский цикл LangChain `create_agent`. `ChatAssistant.from_agent` —
тонкий мост для сессий, SSE-событий, трейсов, бюджетов и HITL.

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
app = create_chat_app(assistant)  # встроенный chat UI + /traces + /contracts
```

Запуск: `langtyped dev main:assistant --port 8000`. Или создайте проект:

```bash
langtyped new agent my-agent
cd my-agent && uv sync && cp .env.example .env
uv run langtyped dev main:assistant --port 8000
```

## 2. Добавить HITL-approval и structured output

Для чувствительных tools используйте `HumanInTheLoopMiddleware` LangChain, а
для типизированного ответа — `response_format`.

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

`assistant.stream/invoke` отдаёт типизированное событие `approval`; ответ —
`assistant.answer(thread_id, approved=True)` или сырые LangChain-решения
`value={"decisions": [...]}`. Граф сохраняет нативные `interrupt`/`Command`.

## 3. Детерминированные шаги в typed-графе

Когда нужны явные typed-контракты, воспроизводимые шаги и DI между
обработчиками, замените часть потока на `TypedGraph` + `typed_node`. Это всё
тот же LangGraph-граф с обычным state dict.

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

Откройте `/contracts/`: поля состояния, входы/выходы узлов, рёбра, ресурсы и
кликабельные структуры типов (`Fields` / `JSON Schema` / `Used by`).

### Композиция state с плагинами и расширениями

Оставляйте state нативным `TypedDict`; объединяйте переиспользуемые расширения
или state-схемы плагинов вместо ручного редактирования или замены:

```python
from langtyped import agent_state, compose_state
from langtyped.state import outbox
from langtyped.state.extensions import provenance

State = compose_state(
    State,
    provenance(limit=20),
    outbox(),
    PluginState,  # TypedDict-схема плагина или StateExtension
)
# Для create_agent(..., state_schema=...):
AgentState = agent_state(provenance(limit=20), outbox(), PluginState)
```

Смотрите [Руководство](guide.md) §16.

## 4. DI, бюджеты и durable-эффекты

Внедряйте зависимости через FastAPI-style `Depends` вместо глобальных
объектов:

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

`Depends(provider)` поддерживает вложенные зависимости, sync/async-провайдеры
и cleanup через генераторы. `RunBudget` в `ChatAssistant` ограничивает
стоимость, токены, время и число tool-вызовов; `outbox.act(...)` внутри узлов
планирует side effects после коммита; `@assistant_state(provenance_limit=...)`
записывает provenance.

## 5. Большие наборы tools в ToolCatalog

Когда tools много, оставьте маленький базовый набор видимым, а остальные
сложите в отложенные группы. `ToolCatalog` добавляет встроенные
`search_tools`, `load_tools` и `invoke_tool`, компактный поиск по метаданным и
`AgentMiddleware` для `create_agent`:

```python
from langtyped import DeferredToolGroup, ToolCatalog

catalog = ToolCatalog(
    tools=[lookup_order],
    groups=[DeferredToolGroup(
        group_id="billing-mutating",
        display_name="Billing mutations",
        description="Возвраты и изменения биллинга",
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

Модель может искать по метаданным, загрузить группу и вызвать её по имени;
Python-хелперы: `catalog.search(...)`, `await catalog.load(...)` и
`await catalog.ainvoke_tool(...)`. Смотрите
[`examples/tour/stage_04_tool_catalog.py`](../../examples/tour/stage_04_tool_catalog.py)
и Guide §14.

## 6. Трейсы, тесты и CI-gate

Каждый ход ассистента пишет трейс. Смотрите его в dashboard или из кода:

```bash
langtyped dev main:assistant --port 8000
langtyped contracts main:tg --json
```

Сценарии пишутся через `langtyped.testing.Scenario`, а всё проверяется одной
CI-командой:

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

`langtyped check` запускает контракты, сценарии и eval-конфиги и выходит с
ненулевым кодом при ошибке. Сохранённый трейс можно превратить в eval-case
через `langtyped-eval case-from-trace`.

## 7. Встроить в существующее FastAPI-приложение

Не заменяйте host-приложение: смонтируйте композируемые роутеры и сохраните
свою авторизацию, lifespan, статику и `/docs`:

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

Для точечного контроля монтируйте `create_chat_router`,
`create_trace_router` и `create_contracts_router` по отдельности. Смотрите
[`examples/existing_fastapi`](../../examples/existing_fastapi/README.md).

## 8. Отдать тот же ассистент по MCP (опционально)

Установите опциональный extra и откройте тот же `ChatAssistant` или
`TypedGraph` как MCP-сервер рядом с HTTP-приложением:

```bash
pip install 'langtyped[mcp]'
```

```python
# Один и тот же ассистент может обслуживать create_chat_app(assistant) и MCP.
server = assistant.mcp()          # tools: chat, answer
server.run(transport="stdio")     # или "streamable-http"

# Или откройте TypedGraph напрямую:
server = tg.mcp(
    input_model=Question,
    output_field="answer",
    trace_name="support",
)
```

`chat` возвращает `{status, message, thread_id, ...}`; если `status` —
`approval`/`question`, вызовите `answer(thread_id, approved=...)` или
`answer(..., text=...)` для продолжения. Ассистент на базе `TypedGraph` также
отдаёт `langtyped://contracts` как read-only ресурс.

## Какую точку входа выбрать?

| Что у вас есть | С чего начать |
| --- | --- |
| Новый агент | LangChain `create_agent` + `ChatAssistant.from_agent` |
| Существующий LangGraph-граф | `typed_node` / `TypedGraph` |
| Существующее FastAPI-приложение | `LangtypedIntegration` |
| Нужны сессии, HITL, трейсы, бюджеты | `ChatAssistant` + `create_chat_app` |
| Нужны provenance, outbox, replay, evals | `@assistant_state`, `RunBudget`, `langtyped check` |
| Много tools / отложенные группы | `ToolCatalog` + `DeferredToolGroup` |
| Отдать по MCP | `assistant.mcp()` / `tg.mcp()` (extra `mcp`) |

Остановиться можно на любом этапе. Ни один из них не требует переписывать
существующий `StateGraph`, state dict, checkpointer или менять
LangGraph-мышление.
