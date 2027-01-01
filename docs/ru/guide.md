# Руководство

Руководство описывает контракты `langtyped`: `typed_node`, `TypedGraph`,
dependency injection, типизированные каналы, provenance, хэширование
состояния, record/replay и durable outbox.

## 1. `typed_node`

`typed_node` превращает Python-обработчик в обычный узел LangGraph, не меняя
runtime и схему состояния.

```python
builder = StateGraph(State)
builder.add_node("answer", typed_node(answer, state_schema=State, registry=registry))
```

Правила сигнатуры:

- Все параметры и возвращаемое значение должны иметь аннотации типов.
- Входы привязываются по порядку: явный `Annotated[T, Channel("field")]` →
  имя параметра, совпадающее с полем состояния → уникальный совместимый тип
  модели.
- Если несколько полей состояния имеют один тип, укажите `Channel("field")`.
  Неоднозначность — `ContractError` при создании узла, а не в рантайме.
- Скалярные значения состояния требуют явного канала и на входе, и на выходе.
- Обработчик возвращает Pydantic-модель, `list[Model]`, `None` либо
  LangGraph `Command`/`Send` (аннотируется как `Command[Literal[...]]` и т.п.).
- Возврат списка для одиночного поля состояния — `ContractError`.
- JSON-совместимые dict в состоянии coercion'ятся в Pydantic-модель на границе
  узла; отсутствие обязательного значения даёт `MissingInputError`.

Опциональные параметры (`T | None`) получают `None` при отсутствии значения.
Для `list[T]` при пустом поле состояния передаётся `[]` (если сам параметр не
опционален). Поддерживается и декораторная форма `@typed_node(...)`, включая
`name="..."`.

### `Command` и `Send`

Обработчик, аннотированный как возвращающий `Command[Literal["next"]]`, может
вернуть `Command(goto=..., update=..., resume=...)`. Записи provenance и outbox
автоматически мержатся в `Command.update`, если соответствующие каналы
объявлены в схеме. `Send` пробрасывается как есть; outbox-действия, собранные в
узле, который возвращает `Send`, дают ошибку, потому что у `Send` нет
обновления состояния.

## 2. `TypedGraph`

`TypedGraph` — опциональный тонкий фасад композиции для графов, где несколько
узлов используют общую схему, реестр ресурсов, context schema и диспетчеры:

```python
tg = TypedGraph(
    State,
    registry=registry,              # опционально; иначе создаст свой реестр
    resources={LLM: llm},           # опциональные регистрации ресурсов
    context_schema=RequestContext,  # опциональная context schema LangGraph
    dispatchers={"notify": notify}, # опционально: kind -> dispatcher
    default_dispatcher=fallback,    # опциональный fallback для outbox
)

tg.register(DB, db).factory(Client, make_client, scope="run")
tg.override(LLM, fake_llm)          # удобно в тестах

@tg.typed_node
def retrieve(question: Question, llm: LLM) -> Evidence:
    ...

@tg.typed_node(name="answer")
def reply(evidence: list[Evidence]) -> Answer:
    ...

tg.add_edge(START, "retrieve").add_edge("retrieve", "answer").add_edge("answer", END)
compiled = tg.compile(checkpointer=checkpointer)
```

- `@tg.typed_node`, `@tg.typed_node(name="...")` и `tg.typed_node(fn)`
  компилируют функцию с общей конфигурацией графа и добавляют узел в нативный
  `StateGraph`.
- `tg.builder` — сам нативный `StateGraph`: используйте его для raw-узлов,
  кастомных опций узлов, сложных условных переходов и всего остального из
  LangGraph.
- `tg.add_edge` — тонкий нативный делегат, возвращающий `self`;
  `tg.add_conditional_edges` делегирует LangGraph и сам строит/валидирует
  `path_map` для typed-роутеров (raw path-функции остаются нативными).
  `tg.compile(**kwargs)` напрямую вызывает `StateGraph.compile`.
- Ресурсы надо регистрировать до декорирования зависящего от них узла: контракт
  узла валидируется при декорировании.
- `TypedGraph` не владеет runtime, checkpointer, циклом стриминга или своей
  channel-моделью; результат `compile()` — обычный `CompiledStateGraph`.

### Типизированные условные роутеры (`typed_router`)

Нативные path-функции условных рёбер LangGraph получают весь state. Если нужен
такой же типизированный вход/DI, как у `typed_node`, используйте
`@tg.typed_router` (или `@typed_router(state_schema=State)`):

```python
@tg.typed_router
def choose_approval(decision: Decision) -> Literal["approval", "finalize"]:
    return "approval" if decision.requires_approval else "finalize"

tg.add_conditional_edges("decide", choose_approval)
```

- Параметры роутера резолвятся как входы `typed_node`: типизированные поля
  state, Pydantic-коэрция, optional/list, DI-ресурсы и `context_schema`.
  Отсутствие входа даёт `MissingInputError` с именем роутера.
- Return-аннотация должна быть `str`, `Literal[...]` или str `Enum`.
  Значения Literal/Enum объявляют допустимые маршруты; возврат другого
  значения даёт `ContractError`.
- Роутеры не пишут state, provenance или outbox. Доступны builtin
  `Runtime`/`RunnableConfig`; инъекция writer/store/outbox отклоняется при
  декорировании. Поддерживаются `async def` роутеры.
- `TypedGraph.add_conditional_edges` сам строит identity `path_map` из
  `Literal`/Enum аннотации. Явный `path_map` должен содержать ровно объявленные
  ключи маршрутов (можно маппить на другие имена узлов); raw path-функции и
  нативный builder работают как в LangGraph.
- Оригинальная функция остаётся в `router.fn` для юнит-тестов; обёртка
  принимает state-mapping (и опционально runtime/config).
  `typed_router(fn, state_schema=State)` работает и с обычным `StateGraph`.
- Без декоратора используйте
  `tg.add_typed_conditional_edges("decide", choose_approval, path_map=None,
  name=None)`: роутер компилируется с schema/resources/context графа и получает
  ту же авто-сборку/валидацию `path_map`. Уже обёрнутые typed-роутеры тоже
  принимаются.

### Outbox-диспетчеры в `TypedGraph`

`register_dispatcher(kind, fn)` назначает обработчик для `OutboxAction.kind`,
`default_dispatcher(fn)` задаёт fallback. `dispatch(action)` вызывает выбранный
обработчик (sync или async) и бросает `MissingDispatcherError`, если ничего не
найдено.

```python
tg.register_dispatcher("notify", send_email)
tg.default_dispatcher(fallback_handler)

report = tg.drain_outbox_sync(compiled, config)
# async:
report = await tg.drain_outbox(compiled, config)
tg.retry_failed(compiled, config)
```

`drain_outbox` / `drain_outbox_sync` / `retry_failed` делегируют модульным
функциям, подставляя `self.dispatch`.

### Удобства уровня графа (`TypedGraph`)

```python
tg = TypedGraph(State, registry=registry)

@tg.node(metadata={"layer": "retrieve"})
def retrieve(question: Question) -> Evidence: ...

@tg.router
def route(evidence: Evidence) -> Literal["answer", "fallback"]: ...

tg.chain(START, "retrieve", END)          # последовательные рёбра
contracts = tg.contracts()                # JSON-safe схема/узлы/рёбра/DI
tg.contracts_json()                       # JSON-строка для tooling
```

- `@tg.node` — короткий алиас `@tg.typed_node`, пробрасывает нативные опции
  `add_node` (`metadata`, `retry_policy`, `timeout`, `error_handler`,
  `cache_policy`, `input_schema`, `destinations`).
- `@tg.router` — алиас `@tg.typed_router`; `tg.chain(a, b, c)` добавляет рёбра
  между соседними узлами.
- `tg.contracts()` возвращает JSON-safe описание схемы состояния (публичная
  JSON-схема без служебных provenance/outbox каналов), typed-входов/выходов
  узлов (включая `Depends`-провайдеры), роутеров/маршрутов, рёбер, ветвей,
  зарегистрированных ресурсов и реестр `types` со структурами вложенных
  Pydantic-моделей, `TypedDict`, dataclass и enum + JSON Schema; дашборд
  рисует это на `/contracts/` с кликабельными type-chip'ами
  (`Fields` / `JSON Schema` / `Used by`).
- `tg.chat(**kwargs)` собирает `ChatAssistant`; `tg.fastapi(...)` — полное
  FastAPI-приложение (`input_model=...`, `output_field=...`, `static_dir=...`);
  `tg.test_client(...)` возвращает `GraphTestClient`.

## 3. Dependency injection

`ResourceRegistry` хранит ресурсы по типу, `ResourceKey` или другому ключу:

```python
registry = ResourceRegistry()
registry.register(LLM, real_llm)
registry.override(LLM, fake_llm)
registry.factory(DB, make_db, scope="run")   # "run" или "call"
```

Порядок разрешения ресурса: overrides активного `resource_scope` → статическое
значение → фабрика → `Runtime.context` LangGraph → `None`, если параметр
опционален; иначе `MissingResourceError`.

- `Injected[T]` / `Depends[T]` — аннотация, принудительно включающая инъекцию.
- `Annotated[T, Depends(provider)]` — FastAPI-style провайдер: `provider`
  может быть sync/async, принимать собственные `Depends(...)`/`Injected`
  параметры (или `runtime`/`config`/`context`) и быть sync/async-генератором:
  код до `yield` даёт значение, код после `yield` выполняется как cleanup.
  `scope="run"` (по умолчанию) кэширует на активный run/resource scope,
  `scope="call"` — на вызов узла. Вложенные зависимости очищаются в обратном
  порядке. Override: `resource_scope({provider: fake})` или
  `resource_scope({T: fake})`; асинхронные графы/scopes используют
  `async with aresource_scope():`, чтобы дождаться async cleanup.
- `ResourceKey[T]("primary")` различает несколько ресурсов одного типа.
- `scope="run"` кэширует результат фабрики на текущий run-scope;
  `scope="call"` создаёт ресурс на каждый вызов узла. Sync-узел не может
  разрешить async-фабрику (`TypeError`); используйте async-узел/граф.
- `context_schema=...` в `typed_node`/`TypedGraph` позволяет `Runtime.context`
  удовлетворять ресурсы целиком, по полям или по имени поля `ResourceKey`.
- `with resource_scope({Key: value}):` открывает run-scope вручную.
  `TracedGraph` открывает его автоматически, если внешний scope не задан:
  run-фабрики разделяются между узлами одного трассируемого запуска и не
  протекают между запусками. Явный внешний scope сохраняется.
- Встроенные внедряемые значения: `Runtime[Context]`, `RunnableConfig`,
  `StreamWriter`, `BaseStore` и коллектор `Outbox` на вызов узла.

## 4. Каналы, reducer'ы и состояние

`Channel("name")` явно привязывает параметр/возврат к полю состояния.
`Relate("relation")` задаёт provenance-связь для входного параметра (по
умолчанию `derived_from`).

Встроенные reducer'ы в `langtyped.state`:

- `append_reducer` — добавляет значения в list-канал;
- `provenance_reducer` — хранит provenance-записи с дедупликацией по
  детерминированному id;
- `bounded_provenance_reducer(n)` — оставляет только последние `n` записей;
- `outbox_reducer` — мержит outbox-действия по детерминированному id и следит
  за переходами статусов.

Библиотека не меняет семантику существующих single/list полей: списки работают
с вашими reducer'ами, пока вы явно не подключите provenance/outbox-поля.

### Декларативный state через `@assistant_state`

Чтобы не помнить зарезервированные поля provenance/outbox, декорируйте обычный
`TypedDict`:

```python
from typing import TypedDict
from langtyped import assistant_state

@assistant_state(provenance_limit=40, outbox=True)
class SupportState(TypedDict, total=False):
    question: Question
    order: Order
    reply: Reply
```

- Добавляет опциональные каналы `__langtyped_provenance__` (bounded
  reducer, лимит по умолчанию 100) и `__langtyped_outbox__`
  (`outbox_reducer`), сохраняя ваши поля, `total`, `Required`/`NotRequired`,
  имя класса, модуль и docstring.
- `provenance_limit=20`/`500` меняет лимит; `provenance_limit=None` использует
  безлимитный `provenance_reducer`; `provenance_reducer=callable(left, right)`
  задаёт свой reducer.
- `provenance=False` и/или `outbox=False` убирают канал. Outbox-reducer
  остаётся фиксированным `outbox_reducer` (дедупликация/статусы — часть
  контракта outbox).
- `provenance="sidecar"` с `provenance_store=store` (`ProvenanceStore`,
  путь к SQLite или DSN PostgreSQL) хранит полные контент-адресуемые записи в
  sidecar (`SqliteProvenanceStore` / `PostgresProvenanceStore`); в state и
  checkpoints остаётся только компактный ledger закоммиченных head-записей.
  Inline-лимиты/reducer'ы в sidecar-режиме не используются.
- Служебные каналы provenance/outbox помечены Pydantic `SkipJsonSchema`,
  поэтому сгенерированные JSON-схемы (LangGraph Studio, OpenAPI,
  `TypeAdapter(State).json_schema()`) показывают только бизнес-поля, а
  `invoke()`/checkpoints по-прежнему содержат служебные каналы для запросов.
- Результат — настоящий `TypedDict`, который понимают LangGraph, mypy,
  `TypedGraph`, `typed_node`, `state_provenance` и `state_hash`; пользователь не
  пишет зарезервированные имена. `@assistant_state` без скобок тоже работает.

## 5. Provenance и аудит

Включите через `@assistant_state(provenance_limit=40)` на `TypedDict` (см. §4)
или объявите скрытый канал вручную, если подключаете существующую схему:

```python
__langtyped_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]
```

После этого `typed_node` пишет контент-адресуемые хэши артефактов, входы,
выходы, рёбра `derived_from`/`Relate(...)` и обновления `Command`. Id записей
выводятся из канонического содержимого (без случайных task/checkpoint id),
поэтому повторные запуски дают стабильные записи и отпечатки состояния. Если
provenance не включён, `typed_node` вообще не хэширует ссылки.

### Sidecar provenance для долгоживущих графов

Inline provenance ограничен и едет вместе с state. Для длинных чатов, HITL и
истории checkpoints используйте sidecar-режим:

```python
from langtyped import SqliteProvenanceStore, assistant_state

store = SqliteProvenanceStore("provenance.db")

@assistant_state(provenance="sidecar", provenance_store=store, outbox=False)
class SupportState(TypedDict, total=False):
    question: Question
    reply: Reply
```

- `typed_node` пишет детерминированную запись `(id, node, inputs, outputs,
  parents)` в store до возврата state-обновления. В state остаётся только
  `{"mode": "sidecar", "heads": [...]}`; параллельные ветки держат несколько
  heads, пока join их не схлопнет, а повторы идемпотентны.
- `state_provenance`, `provenance_report` и `verify_provenance` прозрачно
  загружают записи, достижимые из закоммиченных heads. Осиротевшие записи от
  упавшего/прерванного superstep не упоминаются state и безопасно чистятся.
- `PostgresProvenanceStore(dsn, ...)` (в optional-extra `postgres`, также
  реэкспортируется из `langtyped.postgres`) реализует тот же протокол;
  `open_provenance_store(path_or_dsn)` выбирает SQLite или PostgreSQL.
- Store поддерживают `prune(max_age_days=..., keep_last=...)`. Удаление
  записей, на которые ещё ссылаются активные threads, ломает их lineage —
  применяйте retention только после жизненного цикла checkpoint/thread.

Запросы:

```python
from langtyped import (
    provenance_report,
    state_hash,
    state_provenance,
    verify_provenance,
    verify_state_hash,
)

view = state_provenance(state, State, Answer)   # или "answer" / значение
view.edges
view.value(view.target)
view.to_mermaid()

report = provenance_report(state, State, Answer)
report.to_dict()
report.to_json()        # canonical JSON
report.to_markdown()

assert verify_provenance(state, State, Answer)
assert verify_state_hash(state, State, state_hash(state, State))
```

`state_hash(state, State, include_provenance=False, include_outbox=False,
exclude_fields=())` по умолчанию хэширует только бизнес-поля, поэтому
replay-проверка и отпечатки чата стабильны при включении/усечении provenance и
после drain/компактизации outbox. Передайте `include_provenance=True`/
`include_outbox=True` или используйте `audit_hash(state, State)`, чтобы
включить нормализованные provenance/outbox-записи (sidecar даёт компактный
ledger закоммиченных heads). `verify_state_hash` принимает те же флаги и
сравнивает за постоянное время. `provenance_report(...).audit_hash` хранит
аудиторский отпечаток отдельно от бизнес-`state_hash`.

## 6. Каноническое хэширование

`langtyped.hashing` задаёт единый канонический JSON-профиль:

- сортировка ключей, компактные разделители, UTF-8, только конечные числа
  (`NaN`/`Infinity` → `CanonicalizationError`);
- детерминированный порядок множеств; поддержка Pydantic-моделей (включая
  вложенные), dataclass, enum, datetime/date/time и bytes;
- рекурсивное исключение transient-полей: `transient_fields` у Pydantic-моделей
  и dataclass или `field(metadata={"transient": True})` у dataclass;
- `content_hash(value, domain=...)` возвращает sha256 hex;
  `domain_hash(domain, value)` — `sha256:...`; `verify_domain_hash` использует
  `hmac.compare_digest`;
- коллизии ключей mapping после строкового преобразования дают
  `CanonicalizationError`.

## 7. Record/replay и чекпоинты

Обёртки моделей — обычные `BaseChatModel`, инжектируются через
`ResourceRegistry`:

```python
from langtyped import RecordingChatModel, ReplayChatModel

recorder = RecordingChatModel(real_model, "llm.jsonl", model_label="model-a")
replay = ReplayChatModel("llm.jsonl", model_label="model-a")
```

Ключ LLM-вызова включает model label, сообщения, stop и bound kwargs (включая
нормализованные схемы `bind_tools`); ответ сохраняет content, tool calls и
usage metadata. Расхождение промпта/ключа даёт `ReplayMiss`, живая модель не
вызывается.

Для своих инструментов используйте декоратор langtyped вместо `@tool` из
LangChain:

```python
from langtyped import typed_tool

@typed_tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id."""
    return f"order:{order_id}"

# LangChain-совместимый объект (StructuredTool), работает с create_agent/ToolNode.
agent_tools = [lookup_order]

# Встроенные record/replay-обёртки (ручное создание не нужно):
recorded_tool = lookup_order.recording("tools.jsonl")
replayed_tool = lookup_order.replaying("tools.jsonl")
```

`@typed_tool` выводит Pydantic-схему аргументов из типизированной сигнатуры,
берёт docstring (или `description=`) как описание, поддерживает sync/async
функции, опциональные `args_schema=`, `name=`, `return_direct=`,
`response_format=`, tags/metadata, и возвращает `TypedTool`, ведущий себя как
обычный LangChain `StructuredTool`.

Ручные обёртки по-прежнему доступны для готовых LangChain `@tool`:

```python
from langtyped import RecordingTool, ReplayTool

recorded_tool = RecordingTool(my_tool, "tools.jsonl")
replayed_tool = ReplayTool(my_tool, "tools.jsonl")
```

Ключ инструмента — `(имя инструмента, нормализованный вход)`, повторные
одинаковые вызовы воспроизводятся FIFO, сохранённые исключения при replay
поднимаются как `RuntimeError`, несовпадение — `ReplayMiss`.

Проверка воспроизводимости:

```python
report = verify_run(lambda: graph.invoke(...), state_schema=State, repeat=2)
report.ok / report.hashes / report.assert_ok()

views = checkpoint_history(graph, config, state_schema=State, limit=10)
view = state_at_checkpoint(graph, config, checkpoint_id, state_schema=State)
```

`checkpoint_history` и `state_at_checkpoint` только читают
`get_state_history`/`get_state` LangGraph: они не выполняют узлы и не
отправляют outbox-действия. Несуществующий чекпоинт возвращает `None`.

Ограничения: replay покрывает только вызовы LangChain-моделей/инструментов, но
не произвольные сетевые/БД side effects ваших обработчиков. Детерминированное
внешнее I/O, порядок reducer'ов и хранение чекпоинтов остаются ответственностью
приложения.

## 8. Durable outbox

Добавьте outbox-канал через `@assistant_state(outbox=True)` (см. §4) или
объявите скрытое поле вручную, затем инжектируйте `Outbox`:

```python
@assistant_state(provenance=False, outbox=True)
class State(TypedDict, total=False):
    question: Question
    answer: Answer

def answer(question: Question, outbox: Outbox) -> Answer:
    outbox.act(
        "notify",
        key=f"notify:{question.text}",       # стабильный idempotency key
        payload={"to": "user@example.com"},
    )
    return Answer(text=question.text)
```

- `outbox.act(kind, key, payload=...)` и `outbox.enqueue(action)` записывают
  намерения; сам узел не делает сетевой I/O.
- Id действия выводится из канонического `(kind, key)`, поэтому повторные
  запуски/retry/параллельные производители с одним ключом схлопываются в одно
  намерение.
- Действия коммитятся атомарно с обновлением состояния узла (включая
  `Command.update`). Собранные перед исключением или `interrupt()` действия
  отбрасываются.
- `dispatched` терминален и не сбрасывается повторным `pending`; `failed`
  сбрасывается только явным `retry_failed` / `aretry_failed`.
- Диспетчер получает один `OutboxAction`; поддерживаются sync и async
  обработчики. Исключение диспетчера помечает действие `failed`, увеличивает
  `attempts`, пишет `error`, вызывает `on_error`, оставляет остальные действия
  `pending` и пробрасывает ошибку (fail-loud).
- `drain_outbox_sync` / `await drain_outbox` обрабатывают pending-действия в
  порядке создания и сохраняют статус через `update_state`/`aupdate_state`;
  графу нужен checkpointer.
- Вспомогательные API: `outbox_actions(state)`, `pending_outbox(state)`,
  `OutboxDrainReport(dispatched, failed, remaining)`, алиасы
  `flush_pending_actions[_sync]`.

Доставка **at-least-once**: падение между внешней отправкой и записью
`dispatched` может повторить отправку, поэтому внешняя система должна быть
идемпотентной по `action.key`. `langtyped` не владеет фоновым scheduler'ом или
брокером; drain по таймеру/на старте и retry/backoff-политика остаются в
приложении.

## 9. Testing helpers

`langtyped.testing` даёт детерминированную инъекцию ошибок и небольшой runner
сценариев поверх любого скомпилированного графа или callable (без API-ключей):

```python
from langtyped.testing import (
    Scenario,
    faulty_chat_model,
    faulty_tool,
    run_scenarios,
)

faulty_model = faulty_chat_model(real_model, fail_times=1, error=TimeoutError("model down"))
faulty_tool = faulty_tool(my_tool, fail_times=1, error=ValueError("tool down"))

report = run_scenarios(
    graph,
    [
        Scenario(
            "refund path",
            input={"question": {"text": "refund"}},
            expect={"answer": Answer(text="approved")},
        ),
        Scenario(
            "override DI for one case",
            input={"question": {"text": "refund"}},
            overrides={LLM: faulty_model},     # override в resource_scope
            expect=lambda state: state["answer"].text.startswith("fallback:"),
        ),
        Scenario("model outage", input={...}, expect_error=TimeoutError),
    ],
)
report.assert_all_passed()
```

- `Scenario(name, input, expect=..., expect_error=..., overrides=..., config=...,
  assertions=..., metadata=...)`: `expect` — частичный mapping по top-level
  полям, predicate или значение; `assertions` возвращают `False` или бросают
  исключение; `expect_error` проверяет тип исключения.
- `run_scenario`/`run_scenarios` — sync; `arun_scenario`/`arun_scenarios`
  поддерживают async-графы/проверки. `ScenarioReport.assert_all_passed()`
  бросает `ScenarioFailure`; отчёт сериализуется через `to_dict()`.
- `faulty_chat_model(inner, fail_times=..., always_fail=..., error=...)`
  оборачивает любую chat-модель; `scripted_chat_model([...])` возвращает
  `GenericFakeChatModel` LangChain; `faulty_tool(tool, ...)` оборачивает любой
  инструмент LangChain с предсказуемыми sync/async ошибками.

## 10. Бюджеты запуска

`RunBudget` задаёт опциональные лимиты на один логический запуск/ход:

```python
from langtyped import BudgetExceeded, BudgetGuard, RunBudget

guard = BudgetGuard(
    RunBudget(
        max_cost_usd=0.05,
        max_tokens=20_000,
        max_seconds=30,
        max_llm_calls=8,
        max_tool_calls=4,
    ),
    pricing=Pricing.default(),
)
config = guard.with_callbacks({"configurable": {"thread_id": "t1"}})
graph.invoke({"question": Quarter(...)}, config)
guard.usage

with BudgetGuard(RunBudget(max_seconds=5)) as timed:
    ...
```

- Guard — это LangChain callback handler (`guard.handler`), подключаемый через
  `guard.with_callbacks(config)` (комбинируется с callback'ами `Tracer`).
- Callback'и LLM считают вызовы и токены (стоимость через `Pricing`), callback'и
  tool — вызовы инструментов; превышение лимита бросает `BudgetExceeded`
  (`limit`, `used`, `maximum`, `usage`, `budget`). `max_seconds` проверяется на
  callback'ах, `check()` и выходе из контекста (границы вызовов/шагов и конец
  хода).
- `BudgetGuard.reset()` начинает новое окно измерения; `usage` возвращает
  frozen `BudgetUsage(llm_calls, tool_calls, tokens, cost_usd, elapsed_seconds)`.
- `ChatAssistant(..., budget=RunBudget(...), pricing=...)` и
  `ChatAssistant.from_typed_graph(..., budget=...)` создают свежий guard на ход;
  превышение бюджета превращается в `ChatEvent(kind="error")` и помечает trace
  как error.

## 11. ChatAssistant и FastAPI-роутеры

`langtyped.chat.ChatAssistant` — полноценный транспортно-независимый ассистент
для любого скомпилированного графа с checkpointer. Для `TypedGraph` classmethod
`ChatAssistant.from_typed_graph(...)` убирает бойлерплейт компиляции и связывания:

```python
from langtyped.chat import ChatAssistant

assistant = ChatAssistant.from_typed_graph(
    tg,
    # checkpointer=InMemorySaver(),  # по умолчанию эфемерный InMemorySaver для демо
    input_builder=lambda turn: {"question": Question(text=turn.message)},
    # или: input_model=Question, input_field="question",
    # context_builder=lambda turn: RequestContext(user=(turn.request or {}).get("user")),
    trace_store="langtyped_traces.db",
    trace_name="support",
)
```

Он компилирует `tg`, сам связывает `typed_graph`/`state_schema` (drain outbox и
`state_hash` работают из коробки) и возвращает обычный `ChatAssistant`. Для
полного контроля над уже скомпилированным графом:

```python
assistant = ChatAssistant(
    graph.compile(checkpointer=InMemorySaver()),
    input_builder=lambda turn: {"question": Question(text=turn.message)},
    typed_graph=tg,               # опционально: drain outbox после хода
    state_schema=State,           # опционально: state_hash в reply-событии
    trace_store="langtyped_traces.db",
    trace_name="support",
)
```

Он ведёт историю сессий, turn/thread id, поток типизированных `ChatEvent`
(`stage`, `question`, `approval`, `reply`, `error`), обрабатывает
`ask(...)`-interrupt'ы и resume, считает provenance, дренирует outbox и пишет
LangGraph-трассы. Публичный API:

- `async for event in assistant.stream(message, session_id, request={...})`
- `terminal = await assistant.invoke(message, session_id, request={...})`
- `async for event in assistant.answer(thread_id, approved=..., text=..., note=..., request={...})`
- `assistant.history(session_id)`, `assistant.clear(session_id)`,
  `assistant.has_pending(thread_id)`, `assistant.pending_kind(thread_id)`,
  `assistant.close()`

`ChatTurn`, передаваемый в `input_builder`/`context_builder`, содержит
`message`, `session_id`, `turn_id`, `thread_id` и `request: Mapping`. Пользователи,
auth, дополнительный контекст и метрики живут в этих хуках и routes приложения.

`ChatAssistant` хранит сообщения и ожидающие HITL-вопросы через
`session_store=` (по умолчанию `InMemorySessionStore`; передайте
`PostgresSessionStore(dsn)` или `postgresql://` DSN через `open_session_store`).
`trace_store=` так же принимает SQLite-путь, `postgresql://` DSN
(`PostgresTraceStore`) или экземпляр store; `Tracer` и dashboard-роутеры
поддерживают DSN. Для LangGraph checkpointing используйте
`langtyped.postgres.postgres_checkpointer(dsn)` (sync) или
`apostgres_checkpointer(dsn)` (async) с `from_typed_graph(...,
checkpointer=...)`; `session_store` + `checkpointer` позволяют новому процессу
продолжить pending HITL и историю сессии из PostgreSQL.

Для FastAPI установите опциональный extra `web`
(`pip install 'langtyped[web]'` -> `fastapi`, `uvicorn`). FastAPI импортируется
лениво; core `langtyped` работает без него. Для стандартного приложения
используйте `create_chat_app` (chat + trace роутеры + опциональный `/knowledge` +
security headers + lifespan):

```python
from langtyped.web import create_chat_app

app = create_chat_app(
    assistant,
    title="Northstar Support",
    static_dir="web",             # опционально: ваш фронтенд
    trace_columns=[...],          # опционально: список TraceColumn
    knowledge=kb,                 # опционально: /knowledge + /api/knowledge/*
    username="admin",             # опционально: Basic auth для trace/knowledge
    password="secret",
)
```

Или соберите только нужные роутеры:

```python
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from langtyped.web import create_chat_router, create_trace_router

app = FastAPI(title="Northstar Support")
app.include_router(create_chat_router(assistant))
app.include_router(create_trace_router(assistant.store))
app.mount("/", StaticFiles(directory="web", html=True), name="web")
```

Эндпоинты чата по умолчанию (`prefix="/api"`):
`POST /api/chat` (SSE-кадры `ChatEvent`), `POST /api/answer` (SSE HITL
resume), `GET /api/history`, `DELETE /api/session`, `GET /api/health`.
Пути переопределяются через `ChatRoutes`/`prefix`; `request_factory` строит
per-request mapping (например, `X-User` или проверенную авторизацию).
`create_trace_router` даёт пагинированный `/api/traces` (фильтры, сортировка,
агрегированные stats), настраиваемые поля `TraceColumn` (`columns=[...]`),
`/api/traces/export`, review-теги, сессии, `/api/prune`, SSE `/api/events`,
`/api/hitl`, `/api/contracts` и UI `/traces` + `/sessions` + `/hitl` +
`/contracts/` (передайте `contracts=tg` или используйте
`create_chat_app`/`tg.fastapi`, которые подключают автоматически), с
опциональным HTTP Basic auth и ссылками, учитывающими mount-prefix/reverse
proxy. Передайте
`assistant=assistant` в `create_trace_router` (или используйте
`create_chat_app`, который подключает его автоматически), чтобы наполнить
HITL-инбокс: `ChatAssistant.pending_questions(session_id=None)` отдаёт
неотвеченные вопросы из `ChatSessionStore.list_pending` с thread/session/kind/
request/message/created_at.

Фронтенд находится в каждом примере (`StaticFiles(...)`); фреймворк не
навязывает UI. Полные FastAPI-приложения — в `examples/support` (флагман), `examples/support_chat` и
`examples/devops`.

### Превращение трейса в eval-кейс

`langtyped.evals.trace_to_case(trace, ...)` собирает `EvalCase` из сохранённого
трейса (по умолчанию input/output; опциональные `input_selector` /
`expected_selector` используют правила `extract_value`; теги ревью трейса
переносятся, id/имя/статус/сессия трейса попадают в metadata).
`load_trace_case(store_or_dsn, trace_id, ...)` загружает кейс напрямую. CLI
дописывает или обновляет JSON/JSONL-датасет:

```bash
langtyped-eval case-from-trace --db langtyped_traces.db --trace-id "$ID" \
  --out evals/cases.json --case-id refund-golden --tag regression \
  --input-selector question --expected-selector answer
```

Датасет затем передаётся в `evaluate_graph` / `evaluate_async` и закрывается
`BaselineGate` для регрессионных прогонов.

### Contracts UI и `langtyped dev`

```bash
langtyped contracts app:tg --json     # печать contracts JSON/сводки
langtyped dev app:tg --port 8000      # /contracts/, /traces, /hitl
langtyped dev app:tg --reload         # auto-reload через uvicorn factory
```

`langtyped dev` принимает `TypedGraph` (contracts + trace dashboard),
`ChatAssistant` (чат + traces + HITL + contracts) или готовое ASGI/FastAPI
приложение. Страница contracts показывает поля состояния, публичную JSON-схему,
typed-узлы с входами/выходами/зависимостями/маршрутами, рёбра, ветви, ресурсы и
режимы provenance/outbox; клик по type-chip открывает инспектор типа (вложенные
поля, JSON Schema, использования, значения enum и defaults).
`tg.test_client()` компилирует граф с эфемерным
`InMemorySaver`, применяет DI override'ы, опционально пишет трейсы и даёт
`invoke`, `stream`, `resume`, `history`, `get_state`, `ainvoke`, `astream` и
`assert_state`.

### Встраивание в существующее FastAPI-приложение

`LangtypedIntegration` нужен, когда host-приложение уже владеет `FastAPI()`,
auth, middleware, статикой, `/docs` и lifespan. Он только собирает роутеры с
префиксами и никогда не создаёт приложение и не монтирует статику:

```python
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Request
from langtyped.web import LangtypedIntegration, compose_lifespan

integration = LangtypedIntegration(
    assistant,
    chat_prefix="/api/support",
    admin_prefix="/ops/langtyped",
    chat_dependencies=[Depends(require_user), Depends(attach_request_db)],
    admin_dependencies=[Depends(require_admin)],
    request_factory=lambda request: {"user": request.state.user},
    request_overrides=lambda request: {RequestDB: request.state.db},
)

@asynccontextmanager
async def host_lifespan(app: FastAPI):
    async with existing_resources(app):
        yield

app = FastAPI(lifespan=compose_lifespan(host_lifespan, integration))
app.include_router(integration.router)
```

- `integration.router` содержит chat, trace, contracts и опциональный
  knowledge; `integration.routers` даёт отдельные роутеры (`chat`, `trace`,
  `contracts`, `knowledge`) для выборочного монтирования.
- `admin_prefix` задаёт пути trace/contracts/HITL UI+API; `chat_prefix` —
  `/chat`, `/answer`, `/history`, `/session`, `/health`.
- Авторизация — от host-приложения: передавайте его `Depends(...)` через
  `chat_dependencies` / `admin_dependencies` / `knowledge_dependencies` (или
  используйте `username`/`password` Basic auth для standalone-инструментов).
- `request_factory` строит JSON-safe `ChatTurn.request` (user/auth claims);
  `request_overrides` возвращает произвольные per-request объекты (DB-сессию,
  tenant-клиент, ...), которые попадают в `aresource_scope(overrides)` на ход,
  включая HITL `answer`, и не сохраняются в истории/pending.
- Прямые вызовы `ChatAssistant.stream/invoke/answer` тоже принимают
  `overrides=`; `create_chat_router(..., request_overrides=...)` пробрасывает их
  из FastAPI-запросов.
- `integration.lifespan()` закрывает принадлежащие ему ресурсы; 
  `compose_lifespan(existing_lifespan, integration, ...)` компонует с lifespan
  host-приложения. `close_assistant=` / `close_trace_store=` управляют
  ownership.
- `create_contracts_router(contracts, prefix=..., page_path=..., api_path=...,
  include_ui=True)` монтирует только contracts (без trace dashboard);
  ссылка Contracts в trace-страницах скрыта, если contracts не подключены
  (`show_contracts_link=True`, когда они смонтированы отдельно).
- Вызов typed-графа из собственного endpoint'а:
  `async with aresource_scope({DB: db}): await graph.ainvoke(...)` или
  `context=` для `context_schema`/`Runtime[Context]`; для streaming — `astream`
  + SSE, для HITL — `ChatAssistant`/checkpointer.

Готовый пример host-приложения с Bearer auth, admin token, request-scoped DB
override, HITL и своим lifespan — в `examples/existing_fastapi`.

## 12. Interaction и streaming

- `ask(request, response_model=..., kind=...)` оборачивает `interrupt()` в
  типизированный запрос и валидирует ответ через Pydantic; resume —
  `Command(resume=value)` на том же потоке/checkpointer.
- `emit(event)` и `parse_event(Event, chunk)` оборачивают кастомный стриминг
  LangGraph (`stream_mode="custom"`) типизированными Pydantic/dataclass
  событиями.

## 13. LangChain `create_agent`

`langtyped` не добавляет ещё один агентский фасад. Используйте LangChain 1.x
`create_agent` для агентского цикла и подключайте собранный граф к
`ChatAssistant.from_agent(...)` для сессий, SSE-событий, трейсов, бюджетов и
HITL:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from langtyped import ChatAssistant, tool
from langtyped.web import create_chat_app

@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id."""
    return f"{order_id}: delivered"

@tool
def issue_refund(order_id: str) -> str:
    """Issue a refund."""
    return f"refunded:{order_id}"

graph = create_agent(
    "openai:gpt-4.1-mini",
    tools=[lookup_order, issue_refund],
    system_prompt="Use lookup_order for orders; ask approval before refunds.",
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})],
    checkpointer=InMemorySaver(),  # в production используйте durable checkpointer
)
assistant = ChatAssistant.from_agent(graph, trace_store="traces.db")
app = create_chat_app(assistant)  # chat SSE + /traces + /hitl
```

- `ChatAssistant.from_agent(graph, ...)` требует граф, собранный с
  checkpointer'ом; он подставляет message-based `input_builder`, извлекает
  `structured_response` или последнее AI-сообщение и принимает кастомные
  `input_builder=`/`reply_extractor=`.
- HITL: interrupt'ы LangChain `HumanInTheLoopMiddleware` превращаются в typed
  `ChatEvent(kind="approval")`; ответ —
  `assistant.answer(thread_id, approved=True)` (или `approved=False, note=...`)
  либо сырые LangChain-решения через `value={"decisions": [...]}`. Под капотом
  граф сохраняет нативную семантику `Command(resume=...)`.
- Structured output: `create_agent(..., response_format=Reply)` даёт
  `structured_response`; в reply-payload ассистента попадает его JSON, а
  `message` использует поле `text`, если оно есть.
- `@tool` — удобный drop-in алиас `typed_tool`; инструменты остаются обычными
  LangChain `StructuredTool` для `create_agent`.
- `create_chat_app(assistant)` собирает chat + traces + HITL;
  `langtyped dev main:assistant` делает то же для `ChatAssistant` на уровне
  модуля.
- `scripted_agent_model([...])` в `langtyped.testing` позволяет тестировать
  tool-calling агентов и запускать офлайн `langtyped demo` без API-ключей.
- `langtyped new agent my-agent` создаёт `pyproject.toml`, `main.py`
  (`create_agent` + `ChatAssistant.from_agent`), `tools.py`, `tests/`,
  `.env.example`, `Dockerfile`, README, `AGENTS.md`; `langtyped doctor` проверяет экстрасы и
  env-переменные провайдеров; `langtyped demo` показывает офлайн tool-call и
  трейс.

## 14. ToolCatalog

Для агентов с большим числом инструментов `ToolCatalog` оставляет базовые
tools видимыми, а большие или чувствительные группы откладывает до запроса
модели. Работает с обычными LangChain `BaseTool` (включая `@tool` /
`typed_tool`):

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langtyped import DeferredToolGroup, ToolCatalog, tool

@tool(metadata={
    "title": "Issue refund",
    "group": "billing-mutating",
    "tags": ["billing", "mutating"],
    "keywords": ["refund", "money"],
    "when_to_use": "когда клиент просит возврат",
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

- Базовые tools видны сразу; tools отложенных групп скрыты до загрузки.
  `catalog.visible_tools()` возвращает базовые/активированные tools и built-ins:
  - `search_tools(query, group?, tags?, include_schema?, limit?)` — компактные
    записи метаданных, схемы опционально;
  - `load_tools(group_id, tool_names?)` — активирует группу или выбранные tools;
  - `invoke_tool(name, arguments)` — находит и вызывает base/loaded/lazy/
    resolver-provided tool по имени (работает и со статическим списком
    `create_agent(tools=...)`).
- `catalog.middleware()` возвращает LangChain `AgentMiddleware`, который
  обновляет видимые модели tools на каждом вызове и умеет исполнять только что
  загруженные tools; опциональный `selector(message) -> ToolFilter` скрывает
  лишние группы под конкретный вопрос.
- Python-хелперы: `catalog.search/search_result`, `await catalog.load(...)`,
  `catalog.load_sync(...)`, `await catalog.ainvoke_tool(...)`,
  `catalog.invoke_tool_sync(...)`, `catalog.resolve/peek`, `catalog.fork()`,
  `catalog.render_prompt()`.
- Метаданные берутся из `tool.metadata` (или атрибутов): `title`, `group`,
  `tags`, `keywords`, `when_to_use`, `mutating`, `requires_approval`,
  `visible_to_llm`. `ToolFilter(groups=..., include_tags=..., exclude_tags=...,
  include=..., exclude=...)` управляет видимостью; built-ins остаются видны.

## 15. MCP-адаптер (extra `mcp`)

Опциональный extra `mcp` открывает тот же ассистент или граф по Model Context
Protocol, не заменяя HTTP-роутеры: `assistant.mcp()` оборачивает существующий
`ChatAssistant`, а `tg.mcp(...)` собирает его из `TypedGraph` с теми же
опциями входа/сессий/трейсов, что и `tg.fastapi()`.

```bash
pip install 'langtyped[mcp]'
```

```python
from langtyped import ChatAssistant

assistant = ChatAssistant.from_agent(graph, trace_store="traces.db")

# Один и тот же ассистент может обслуживать HTTP-роутеры и MCP:
# app = create_chat_app(assistant)
server = assistant.mcp(
    name="support-mcp",
    tool_name="chat",
    answer_tool_name="answer",
    session_id="default",
)
server.run(transport="stdio")          # или "streamable-http"
```

Из `TypedGraph`:

```python
server = tg.mcp(
    input_model=Question,
    output_field="answer",
    trace_name="support",
    port=8765,
)
server.run(transport="streamable-http")
```

Возвращаемый FastMCP-сервер регистрирует:

- `chat(message, session_id="default")` — отправляет сообщение через
  `ChatAssistant.invoke(...)` и возвращает JSON-безопасный dict со `status`
  (`"reply"`, `"approval"` или `"question"`), `message`, `session_id`,
  `thread_id`, `trace_id` и payload ответа; ошибки превращаются в MCP tool
  errors.
- `answer(thread_id, approved=None, text="", note="", value=None)` — продолжает
  ожидающий HITL approval (`approved=True/False`, опционально `note`) или
  clarification (`text` либо сырой `value`) через нативный LangGraph
  `Command(resume=...)`.
- `langtyped://contracts` (read-only JSON-ресурс) — если ассистент построен на
  `TypedGraph` (или передан `contracts=provider`), возвращает
  `provider.contracts()` со схемами, узлами, рёбрами и type inspector.

Опции:

- `name=` по умолчанию берётся из `assistant.trace_name`; `instructions=` по
  умолчанию — короткая подсказка по использованию.
- `tool_name=` / `answer_tool_name=` переименовывают tools; `session_id=`
  меняет сессию по умолчанию.
- `contracts=` переопределяет провайдера контрактов; дополнительные keyword-
  аргументы (`host`, `port`, `streamable_http_path`, `stateless_http`, ...)
  передаются в FastMCP.
- `tg.mcp(...)` принимает те же параметры диалога, что и `tg.fastapi()`
  (`input_builder`/`input_model`/`input_field`, `output_field`, `checkpointer`,
  `trace_store`, `trace_name`, `session_store`, `budget`, `pricing`), плюс
  аргументы сервера.

HITL по MCP — это два вызова: `chat` возвращает `status="approval"` (или
`"question"`) с `thread_id` и `request`; передайте этот `thread_id` в `answer`,
чтобы продолжить и получить финальный `reply`. Граф сохраняет свой
checkpointer и нативную семантику `interrupt`. При встраивании в существующий
ASGI-хост монтируйте `server.streamable_http_app()` вместе с его lifespan;
core-импорты не тянут `mcp`, пока не вызван один из этих методов.

## 16. Композируемые state-схемы (`compose_state`, `agent_state`)

Состояние LangGraph остаётся нативным `TypedDict` с `Annotated`-reducer'ами.
`compose_state(...)` и `agent_state(...)` — хелперы композиции: они объединяют
базовую схему с переиспользуемыми `StateExtension` (включая state-схемы
плагинов) и возвращают обычный `TypedDict`, пригодный для `TypedGraph`,
`typed_node`, checkpointer'ов, Studio и middleware LangChain.

```python
from typing import TypedDict

from langtyped import (
    StateExtension,
    StateFieldSpec,
    append_reducer,
    compose_state,
    outbox,
    provenance,
)


class ChatState(TypedDict, total=False):
    question: Question
    answer: Answer


class TodoExtension(StateExtension):
    namespace = "todo"

    def fields(self):
        return {
            "items": StateFieldSpec(list[str], metadata=(append_reducer,)),
            "active": StateFieldSpec(bool),
        }


State = compose_state(
    ChatState,
    provenance(limit=20),
    outbox(),
    TodoExtension(),
)
tg = TypedGraph(State)
```

- `StateExtension.fields()` возвращает `{field_name: StateFieldSpec}` (простое
  значение-аннотация тоже допускается). `StateFieldSpec(annotation,
  required=..., metadata=(...))`; `required` по умолчанию `False` (опциональное
  поле расширения), `True` делает поле обязательным, `None` следует `total=`
  базового TypedDict.
- `namespace = "todo"` добавляет префикс полям: `todo__items` / `todo__active`.
- Поля базы, `total`, `Required`/`NotRequired`, module/name/docstring и
  метаданные reducer'ов сохраняются. Дубли одного поля с одинаковым
  определением идемпотентны; разные определения дают `ContractError`.
  Некорректные имена/namespace — `ContractError`; база не TypedDict — `TypeError`.
- TypedDict-схему плагина можно передать напрямую
  (`compose_state(ChatState, PluginState)`) или через
  `TypedDictExtension(PluginState, namespace="plugin")`; обязательность полей и
  reducer'ы сохраняются.
- Встроенные фабрики-расширения:
  - `provenance(mode=True | "inline" | "sidecar", *, limit=100, reducer=None, store=None)`
    — та же семантика, что у provenance в `@assistant_state`; sidecar-режим
    открывает store во время композиции;
  - `outbox(enabled=True, *, limit=None)` — скрытый outbox-канал, опционально с
    ограниченным числом dispatched-tombstone'ов через `limit=N`.
- `@assistant_state(...)` остаётся удобной обёрткой над
  `ProvenanceExtension`/`OutboxExtension`: он по-прежнему заменяет/удаляет
  зарезервированные внутренние каналы и сохраняет прежнее поведение.
  `compose_state` обрабатывает конфликты строго и не перезаписывает поля молча.
- Скрытые встроенные каналы несут `SkipJsonSchema` и не попадают в
  сгенерированные JSON input/output-схемы, но остаются в state/checkpoints для
  provenance/outbox-запросов.

### Интеграция с LangChain `create_agent`

`agent_state(...)` начинает с LangChain `AgentState` (сохраняет `messages`,
`jump_to`, `structured_response` и их reducer'ы), опционально объединяет явную
пользовательскую TypedDict-базу `base=` (поля базы выигрывают конфликты у
`AgentState`), применяет расширения и опционально типизирует
`structured_response` через `response_format=`:

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langtyped import agent_state, outbox, provenance

State = agent_state(
    provenance(limit=20),
    outbox(),
    TodoExtension(),
    response_format=Reply,
    name="SupportAgentState",
)
graph = create_agent(
    model,
    tools=[...],
    state_schema=State,
    response_format=Reply,
    checkpointer=InMemorySaver(),
    middleware=[...],
)
```

- Расширения передаются позиционно или через `extensions=[...]` (не одновременно).
- `create_agent` по-прежнему сам объединяет `state_schema` middleware (например,
  `TodoListMiddleware` добавляет `todos`); checkpointing LangGraph, нативные
  `Command`/`interrupt` и structured output не меняются.
- Скрытые каналы langtyped не видны во входной/выходной JSON-схеме
  скомпилированного графа; поля и reducer'ы расширений-плагинов работают в
  middleware-хуках.
- `agent_state` лениво импортирует LangChain и требует extra `langchain`.
