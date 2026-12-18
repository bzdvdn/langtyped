# Миграция с LangGraph

`fast_assistant` внедряется инкрементально: переписывать `StateGraph`, схему
состояния, рёбра, checkpointer и существующие raw-узлы не нужно. Основная
точка входа — обёртка отдельных обработчиков через `typed_node`.

## 1. До

```python
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class State(TypedDict, total=False):
    question: Question
    answer: Answer


def answer(state: State) -> dict:
    return {"answer": Answer(text="A:" + state["question"].text)}


builder = StateGraph(State)
builder.add_node("answer", answer)
builder.add_edge(START, "answer")
builder.add_edge("answer", END)
```

## 2. После

```python
from fast_assistant import ResourceRegistry, typed_node


class LLM:
    def complete(self, prompt: str) -> str:
        return "A:" + prompt


registry = ResourceRegistry()
registry.register(LLM, LLM())


def answer(question: Question, llm: LLM) -> Answer:
    return Answer(text=llm.complete(question.text))


builder = StateGraph(State)  # та же State, те же рёбра
builder.add_node(
    "answer", typed_node(answer, state_schema=State, registry=registry)
)
builder.add_edge(START, "answer")
builder.add_edge("answer", END)
```

Схема и топология не меняются. Узел получает только объявленные типизированные
артефакты/ресурсы и возвращает типизированную модель.

## 3. Опционально: общая конфигурация через `TypedGraph`

Если несколько узлов используют общую схему, ресурсы, context schema и
outbox-диспетчеры, `TypedGraph` убирает дублирование, но всё так же строит
обычный `StateGraph`:

```python
from fast_assistant import END, START, TypedGraph

tg = TypedGraph(State, registry=registry)
tg.factory(DB, make_db, scope="run")

@tg.typed_node
def retrieve(question: Question, db: DB) -> Evidence:
    ...

@tg.typed_node(name="answer")
def answer(evidence: list[Evidence], llm: LLM) -> Answer:
    ...

tg.add_edge(START, "retrieve").add_edge("retrieve", "answer").add_edge("answer", END)
graph = tg.compile(checkpointer=checkpointer)
```

Используйте `tg.builder`, если нужны raw-узлы или возможности LangGraph, не
проксируемые фасадом.

## 4. Сохранение существующей семантики

- **Поля сохраняют тип и коллекцию.** Одиночное поле остаётся одиночным; у
  list-поля остаётся ваш reducer. Если модель возвращается в list-поле,
  возвращайте список (или используйте явный `Channel`).
- **Одинаковые типы полей требуют явного канала.** Используйте
  `Annotated[Model, Channel("field")]` на параметрах/возврате, если два поля
  состояния имеют один тип модели; неоднозначность — `ContractError` при
  создании узла.
- **Опциональные входы:** аннотируйте `T | None`, чтобы при отсутствии поля
  получать `None` вместо `MissingInputError`.
- **Raw-узлы разрешены.** Смешивайте `builder.add_node(...)` с
  `typed_node`-обёртками в одном графе.
- **Escape hatches остаются нативными:** `Command`, `Send`, conditional edges/
  path maps, `interrupt()`, стриминг и `InMemorySaver`/другие checkpointers
  работают как раньше. Типизированный возврат `Command` может автоматически
  мержить provenance/outbox-обновления.

## 5. DI вместо глобальных переменных

```python
from typing import Annotated
from fast_assistant import Inject, Injected, ResourceKey

PRIMARY = ResourceKey[LLM]("primary")


def answer(
    question: Question,
    primary: Annotated[LLM, PRIMARY],
    fallback: LLM | None,          # опциональный ресурс -> None, если отсутствует
):
    ...
```

Используйте `ResourceRegistry.register/override/factory`, ресурсы из
`context_schema` для per-run контекста LangGraph и
`with resource_scope({...}):` для per-run overrides и кэша `scope="run"`.
`TracedGraph` сам открывает run-scope, если внешний не задан.

## 6. Опционально: provenance в существующей схеме

Добавьте одно поле состояния (или декорируйте новый `TypedDict` через
`@assistant_state(provenance_limit=40)`), чтобы включить детерминированные
provenance-записи:

```python
from typing import Annotated, Any
from fast_assistant import provenance_reducer

class SupportState(TypedDict, total=False):
    ...
    __fast_assistant_provenance__: Annotated[
        list[dict[str, Any]], provenance_reducer
    ]
```

Запрос/аудит результата без изменения исполнения графа:

```python
from fast_assistant import provenance_report, state_provenance, verify_provenance

view = state_provenance(state, SupportState, Answer)
print(view.to_mermaid())

report = provenance_report(state, SupportState, Answer)
assert verify_provenance(state, SupportState, Answer)
```

Для долгоживущих графов используйте `bounded_provenance_reducer(n)`, чтобы
ограничить журнал.

### Опционально: outbox вместо I/O внутри узла

Если узел отправляет письмо/webhook/платёж, объявите намерение вместо I/O в
обработчике. Добавьте канал вручную или используйте
`@assistant_state(provenance=False, outbox=True)`:

```python
class SupportState(TypedDict, total=False):
    ...
    __fast_assistant_outbox__: Annotated[list[OutboxAction], outbox_reducer]
```

Инжектируйте `outbox: Outbox` и вызывайте
`outbox.act(kind, key=..., payload=...)`. После запуска графа отправьте
закоммиченные действия через dispatcher:
`drain_outbox_sync(graph, config, dispatcher)` или
`await drain_outbox(graph, config, dispatcher)`; ошибки повторяйте через
`retry_failed(graph, config)`. Доставка at-least-once: ключ действия должен
быть детерминированным, а внешний получатель — идемпотентным.

## 7. Наблюдаемость и evals

```python
from fast_assistant import Tracer, trace_graph

graph = trace_graph(graph, tracer=Tracer("traces.db"), name="support")
```

Добавьте проверки `Gate`/`BaselineGate` по отчётам `evaluate_graph(...)` в CI;
подробности tracing, dashboard, OTLP и eval-конфигов — в
[Эксплуатации](operations.md).

## Чек-лист миграции

- [ ] Схема состояния и рёбра не менялись (кроме опциональных provenance/outbox полей).
- [ ] Каждый мигрированный узел принимает типизированные параметры и возвращает модель.
- [ ] Зависимости перенесены в `ResourceRegistry` / `context_schema`.
- [ ] Для неоднозначных типов используется явный `Channel("field")`.
- [ ] Подключён `trace_graph`/`Tracer`; FastAPI trace dashboard/роутер проверен, если используется.
- [ ] `evaluate_graph` + `Gate` + CLI gate встроены в CI.
- [ ] Raw-узлы LangGraph могут оставаться рядом с typed-узлами.
- [ ] `pytest`, `mypy --strict`, `ruff` и примеры проходят.
