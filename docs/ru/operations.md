# Эксплуатация: tracing, dashboard, evals и безопасность

## 1. Локальный tracing

`TraceStore` — SQLite-хранилище (WAL, timeout 30с и `busy_timeout`). Для тестов
используйте `:memory:`, для долговременных локальных трасс — файл.

```python
from langtyped import Tracer, TraceStore
from langtyped.tracing import trace_graph

store = TraceStore("langtyped_traces.db")
tracer = Tracer(store)                  # redaction включён по умолчанию
traced = trace_graph(graph, tracer=tracer, name="qa")
result = traced.invoke(
    {"question": {"text": "hi"}},
    config={"configurable": {"thread_id": "t1"}},
)
```

`TracedGraph` проксирует `invoke`, `ainvoke`, `stream`, `astream` (и
делегирует остальные атрибуты компилированному графу). Он записывает статус
корневой трассы, thread/run id, превью payload'ов, длительности, ошибки и
открывает per-run scope ресурсов. Существующие callbacks из `config`
сохраняются.

### Спаны

- **`node`** спаны автоматически создаёт `typed_node`.
- **LangChain callbacks** автоматически записывают `llm` спаны (модель,
  превью сообщений, output, token usage, опциональная стоимость, ошибки),
  `tool` спаны (имя/вход/выход/ошибки) и `retriever` спаны (query, количество
  документов, ограниченные превью source/metadata).
- **Ручные спаны** для остального:

  ```python
  from langtyped import span

  with span("my-step", kind="tool", input={"query": "q"}) as handle:
      value = do_work()
      handle.set_output(value)
  ```

- **Интеграции**:
  - `TracedEmbeddings(embedder, model=..., token_counter=...)` оборачивает
    `embed_documents`/`embed_query` (и async-варианты) в `embedding` спаны,
    записывая только count, dimensions и ограниченные превью — без сырых
    векторов. Опциональный `token_counter` добавляет token usage для расчёта
    `cost_usd` через `Pricing`.
  - `TracedVectorStore(store, name=..., kind="index", collection=...)` (алиас
    `TracedIndex`) оборачивает `add_documents`, `delete`, `similarity_search`,
    `similarity_search_with_score` в `index` спаны; остальные атрибуты
    делегируются обёрнутому store.
  - `@traced(kind="index", name="rebuild")` оборачивает любую sync/async
    функцию в спан. Опциональные `input_selector`, `output_selector` и
    callable/статический `metadata` формируют спан, не меняя вызов:

    ```python
    from langtyped.tracing import traced

    @traced(
        name="orders.lookup",
        kind="tool",
        input_selector=lambda self, text: {"text": text},
        output_selector=lambda order: order.model_dump(mode="json"),
        metadata={"provider": "order_book"},
    )
    def lookup(self, text: str) -> Order: ...
    ```

    Селекторы получают исходные `*args, **kwargs`, вызываются только при
    активном trace (вне trace функция вызывается напрямую), а ошибки селекторов
    логируются с fallback на дефолты — телеметрия не ломает бизнес-вызов.
  - `traced_resource(target, label="orders", calls={"lookup": TraceCall(...)})`
    возвращает типизированный opt-in proxy, который трассирует только
    выбранные bound-методы и делегирует остальное без изменений. Используйте
    его на границе wiring сервисов вместо ручного `span(...)` в адаптерах; DI
    ресурсы автоматически он не оборачивает.
  - `collect_tool_runs()` открывает контекстный `ToolRunLog`, а
    `current_tool_runs()` возвращает его записи `ToolRun` (`name`/`tool`,
    `ok`, `status`, `duration_ms`, `input`/`output`/`error`, `trace_id`,
    `span_id`, `step`, `metadata`). Записи собираются из LangChain callback
    tool-спанов, `@traced(kind="tool")` и ручных `span(..., kind="tool")`;
    `ChatAssistant` кладёт `tool_runs` в `data` терминальных `ChatEvent`.

### Redaction, pricing, лимиты payload

- `Tracer(store, redactor=True)` редактирует ключи mapping с типичными именами
  секретов и текстовые значения, похожие на ключи OpenAI/Anthropic, AWS id,
  GitHub token, Bearer token и JWT. Можно передать `redactor=False` или
  кастомный `Redactor`. Redaction — best-effort и не гарантирует обнаружение
  произвольных непрозрачных секретов.
- `Tracer(store, pricing=Pricing({"gpt-4o-mini": ModelPrice(0.15, 0.60)}))`
  добавляет `metadata.cost_usd` в `llm`/`embedding` спаны по token usage.
  `Pricing.default()` содержит небольшую иллюстративную таблицу цен.
- `max_payload_chars` ограничивает сохраняемый JSON; слишком большие значения
  сохраняются как
  `{"__langtyped_truncated__": true, "original_chars": ..., "preview": ...}`.

## 2. Dashboard (FastAPI, опциональный extra `web`)

Dashboard — FastAPI-приложение/роутер; установите `pip install 'langtyped[web]'`
(`fastapi`, `uvicorn`). Подключайте trace router в свой app:

```python
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from langtyped.web import create_chat_router, create_trace_router

app = FastAPI(title="Support")
app.include_router(create_chat_router(assistant, request_factory=...))
app.include_router(create_trace_router(assistant.store))
app.mount("/", StaticFiles(directory="web", html=True), name="web")
```

Отдельный dashboard:

```python
from langtyped.web import create_dashboard_app, serve_dashboard

app = create_dashboard_app("langtyped_traces.db", prune_days=30, keep_last=1000)
serve_dashboard("langtyped_traces.db", host="127.0.0.1", port=8000)
```

CLI:

```bash
langtyped-dashboard --db langtyped_traces.db --port 8000 \
  --prune-days 30 --keep-last 1000 --username admin --password secret
```

CLI contracts/dev:

```bash
langtyped contracts app:tg --json
langtyped dev app:tg --port 8000 --reload
langtyped demo --web                 # офлайн chat UI + traces + contracts
langtyped check app:tg --scenarios app.scenarios --evals evals/qa.json
```

`langtyped check` запускает проверку контрактов, `Scenario`-наборы и
eval-конфиги (JSON/TOML) одной CI-командой (`--overall 0.8` задаёт минимальный
pass rate), печатает сводку или `--json` и выходит с ненулевым кодом при ошибке.

`langtyped dev` отдаёт `/contracts/` (схема состояния, typed-узлы/рёбра/DI),
`/traces`, `/sessions` и `/hitl`, а `/` редиректит на `/contracts/` для
`TypedGraph`; готовое ASGI/FastAPI приложение можно передать напрямую.

CLI trace→eval:

```bash
langtyped-eval case-from-trace --db langtyped_traces.db --trace-id "$ID" \
  --out evals/cases.json --case-id refund-golden --tag regression
```

Преобразует сохранённый трейс в `EvalCase` (или обновляет существующий датасет).

Маршруты:

- UI: `/traces` (список/фильтры/сортировка), `/traces/{id}` (shareable
  deep-link), `/sessions` (сессии по `session_id` из metadata/`thread_id`),
  `/contracts/` (схема/контракты графа из `contracts=` или
  `assistant.typed_graph`), `/hitl` (read-only debug/API-view, не вынесен в
  верхнюю навигацию). `create_chat_app` отдаёт встроенный минимальный chat UI
  на `/`, если не передан `static_dir`.
  Дерево `Work` на странице трейса рисует типизированные I/O-чипы
  (`on … → out …`) и бейджи `step`: `typed_node` пишет имена входных/выходных
  типов и `input_fields` из аннотаций в metadata спана, вложенные LLM/tool
  спаны наследуют `step`, а ручные `span()` подставляют runtime-имена
  Pydantic/enum типов. Старые трейсы без этой metadata по-прежнему
  показывают имена шагов и payload'ы. Typed-node спаны также пишут runtime
  `reads`/`writes` metadata; карточка `Artifact flow` на detail-странице
  показывает для каждого state-артефакта его producers/consumers с переходом
  к спану (`artifact_flow` возвращается и в `GET /api/traces/{id}`). Кнопка
  `timeline` в заголовке `Work` включает/скрывает опциональный waterfall
  длительностей (по умолчанию скрыт), не меняя простую полноширинную раскладку
  карточек.
- Read API: `GET /api/traces` возвращает `{items, total, limit, offset,
  next_cursor, stats}` с фильтрами `q`, `status`, `name`, `kind`, `tag`,
  `thread_id`, `session_id`, сортировкой `sort` (`started_at`, `finished_at`,
  `duration_ms`, `name`, `status`, `span_count`), `order`, `limit` (≤ 500),
  `offset` и keyset `cursor` (передайте `next_cursor` для следующей страницы).
  Поиск `q` использует индексы SQLite FTS5 или Postgres `tsvector`
  (fallback `LIKE`, если FTS недоступен). `stats` агрегирует подходящие
  трейсы/спаны: статусы, duration/avg, число спанов, LLM/tool спаны, токены и
  `cost_usd`. `GET /api/traces/{id}?span_limit=&span_offset=` пагинирует спаны
  (по умолчанию 500, максимум 5000) и отдаёт `span_total`; `GET
  /api/traces/export` скачивает отфильтрованные полные трейсы JSON (лимит
  `export_limit`, по умолчанию 500). `GET /api/traces/compare?ids=a,b`
  возвращает 2–4 полных трейса для сравнения; `GET /api/facets` — счётчики
  статусов/видов/тегов; `GET/POST /api/saved-views` и `DELETE
  /api/saved-views/{id}` сохраняют именованные фильтры.
- Review-аннотации: `GET/POST /api/traces/{id}/tags` и `DELETE
  /api/traces/{id}/tags/{tag}` сохраняют теги + заметки ревьюера в SQLite
  (каскадно удаляются с трейсом); `POST /api/traces/tags` и
  `POST /api/traces/tags/remove` массово ставят/снимают теги; `GET /api/tags` —
  словарь тегов.
- Сессии: `GET /api/sessions` (поиск + пагинация) и
  `DELETE /api/sessions/{session_id}` (удаляет все трейсы сессии).
- Contracts: `GET /api/contracts` возвращает `{available, name, fields,
  input_schema, output_schema, types, nodes, edges, branches, resources,
  provenance, outbox}` подключённого `TypedGraph`. `types` сопоставляет имена
  типов с `{name, kind, module, fields, schema, values?, error?}` для
  Pydantic-моделей, `TypedDict`, dataclass и enum (включая вложенные типы,
  required/default/description). Страница `/contracts/` по клику на type-chip
  открывает инспектор (`Fields` / `JSON Schema` / `Used by`).
- HITL: `GET /api/hitl?session_id=` возвращает неотвеченные вопросы
  (`{items, total, available}`) подключённого `ChatAssistant`. Approvals и
  clarify обрабатываются прямо в chat UI, событиях `ChatAssistant` и трейсах;
  отдельная read-only страница `/hitl` остаётся как debug/integration-view и
  намеренно не выносится в верхнюю навигацию. Передайте `assistant=assistant`
  в `create_trace_router` (или используйте `create_chat_app`, который
  подключает это автоматически).
- Мутации/live: `DELETE /api/traces/{id}`, `POST /api/prune` (возраст/keep-last),
  `GET /api/events` (SSE-поток изменений + периодические keepalive-комментарии),
  `/health` (отдельный app).

`serve_dashboard(..., timeout_graceful_shutdown=3)` и CLI `langtyped-dashboard`
(по умолчанию 3с, `--timeout-graceful-shutdown`) ограничивают graceful shutdown,
если браузер держит открытым SSE `/api/events` или streaming-чат: Ctrl+C завершает
процесс предсказуемо, а не ждёт соединение бесконечно.

`create_trace_router(..., username=..., password=...)` включает HTTP Basic auth
для всех эндпоинтов/UI-страниц/мутаций тегов. `prefix=` монтирует роутер под
своим путём; ссылки UI также учитывают внешний `include_router(prefix=...)` и
ASGI `root_path` для reverse proxy. Обращения к SQLite выполняются в
threadpool, не блокируя event loop. `install_security_headers(app)` из
`langtyped.web.common` добавляет `nosniff`, frame-deny, referrer и CSP.
UI использует dark/light дизайн-систему в стиле reactifact: sidebar
Traces/Sessions/Knowledge, toolbar с pills и filter chips, сортируемую таблицу трейсов
с выбором строк/массовыми тегами, отдельную страницу трейса с review-
аннотациями и фильтрами/поиском по спанам. Tool-спаны видны в UI: счётчики
в списке (`tools` колонка/статистика), `Work` summary, цветные `TOOL` pills и
quick filters; payload'ы и JSON-строки выводятся pretty-printed. На странице
трейса также есть карточка `Chain` (trace → узлы → вложенные tool/LLM вызовы,
клик прокручивает/раскрывает спан) и иерархическое дерево спанов по
`parent_id`: раскрывая node, видно полученные артефакты (`Received
artifacts`), результат (`Produced artifact`), metadata и вложенные tool/LLM
спаны; у tool — `Tool args` / `Tool result`; фильтры сохраняют цепочку
предков найденных спанов. В раскрытых карточках показываются компактные
превью артефактов (обрезанные, с градиентом) и ссылка `expand`; клик по
превью/`expand` открывает полный pretty-printed payload в модальном окне
(есть copy, закрытие по Esc/клику вне окна), чтобы большие input/output не
загромождали страницу.

### Настраиваемые колонки (`TraceColumn`)

Добавляйте проектные колонки в таблицу/детали трейса, как `TraceColumn` в
reactifact:

```python
from langtyped import TraceColumn
from langtyped.web import create_trace_router

app.include_router(
    create_trace_router(
        store,
        columns=[
            TraceColumn(
                label="Question",
                span="route",
                field="message.text",
                direction="input",
                index=0,
                scope="session",
            ),
            TraceColumn(label="Intent", span="route", field="domain", direction="output"),
            TraceColumn(label="Tool", kind="tool", field="order_id", direction="input"),
            TraceColumn(label="Reply", field="reply", direction="output"),
        ],
    )
)
```

- `field` — dotted-path в trace/span `input` / `output` / `metadata` (пусто =
  весь payload; числовые сегменты индексируют список, нечисловые берут первый
  элемент; JSON-строки парсятся).
- `span=` фильтрует по имени span/узла (аналог `agent=` в reactifact);
  `kind=` — по kind спана (`node`, `llm`, `tool`, `retriever`, `embedding`,
  `index`, аналог типа артефакта).
- `direction`: `input` / `output` / `metadata` / `any`; `index` выбирает среди
  подходящих спанов/трейсов (`-1` последний, `0` первый); `scope="session"`
  читает хронологически по всем трейсам сессии (`scope="run"` — алиас для
  `"trace"`).
- Нет значения — `default` (`—`). `GET /api/columns` отдаёт настроенные
  колонки; в списке они в `items[].fields`, в детали — `fields`, в export —
  `items[].fields`. В UI списка есть column chooser (хранится в localStorage),
  а в детали — карточка `Fields` с pretty-printing JSON.
Опциональный retention при старте (`prune_days`, `keep_last`) применяется в
`create_dashboard_app`/CLI.

### Knowledge dashboard (`/knowledge`)

При использовании knowledge-блока подключите knowledge-роутер рядом с trace
роутером (те же опциональные HTTP Basic auth и prefix):

```python
from langtyped.web import create_dashboard_app, create_knowledge_router

app.include_router(
    create_knowledge_router(
        kb,
        connectors={"handbook": gitlab_connector, "wiki": confluence_connector},
        sync={"local": sync_local_docs},   # sync или async обработчик
        username="admin",
        password="secret",
    )
)
# или оба роутера в standalone dashboard:
app = create_dashboard_app(
    "traces.db",
    knowledge=kb,
    knowledge_connectors={"handbook": gitlab_connector},
    knowledge_sync={"local": sync_local_docs},
)
```

- `GET /api/knowledge/status` — источники, счётчики документов/чанков/listing,
  последний отчёт/время ингестии, metadata embedder/chunker/индекса.
- `GET /api/knowledge/search?q=&top_k=&source_id=&hybrid=` — hits, score,
  metadata и отформатированный `format_context`.
- `POST /api/knowledge/sync` с `{"source_id": "handbook"}` (или `{}` для всех
  настроенных обработчиков) — запускает connector sync (`ingest_connector`) или
  sync-обработчик и пишет успех/ошибку в журнал задач.
- `GET /api/knowledge/jobs?source_id=&limit=` — последние `SyncJob` (connector/
  sync handler, статус, счётчики, длительность, ошибка).
- `DELETE /api/knowledge/sources/{source_id}` — удалить источник и его чанки.
- `GET /knowledge` — таблица источников с sync/delete, история sync-задач,
  плитки статистики и retrieval playground.

`create_dashboard_app(..., knowledge=None)` редиректит `/knowledge` на `/traces`.

**Граница безопасности:** без `username`/`password` у trace- и
knowledge-роутеров нет аутентификации. В standalone CLI они слушают
`127.0.0.1`; защитите их Basic auth или аутентифицированным reverse proxy,
прежде чем открывать trace payloads или sync/delete endpoints. Токены
коннекторов передаются в заголовках из конфигурации приложения и не попадают в
трассы/metadata; храните их в environment/secrets, а не в исходниках.

### PostgreSQL backend (extra `postgres`)

```bash
pip install 'langtyped[postgres]'
```

```python
from langtyped import ChatAssistant
from langtyped.chat import PostgresSessionStore
from langtyped.postgres import apostgres_checkpointer, PostgresTraceStore

trace_store = PostgresTraceStore(
    "postgresql://user:pass@host:5432/db",
    schema="langtyped", table_prefix="", setup=True,
)
session_store = PostgresSessionStore(
    "postgresql://user:pass@host:5432/db",
    schema="langtyped", table_prefix="", setup=True,
)

async with apostgres_checkpointer(dsn) as checkpointer:
    assistant = ChatAssistant.from_typed_graph(
        tg,
        checkpointer=checkpointer,
        session_store=session_store,
        trace_store=trace_store,
        input_builder=...,
    )
```

- `PostgresTraceStore` реализует тот же контракт, что `TraceStore` (JSONB
  payload'ы, сессии, теги, статистика, поля `TraceColumn`, prune), и работает
  с `Tracer`, `create_trace_router`, `create_dashboard_app`; `trace_store=`/
  `Tracer(store=)` также принимают `postgresql://` DSN напрямую.
- `PostgresSessionStore` хранит историю чата и pending HITL-вопросы; новый
  процесс может продолжить `answer(thread_id)` и `history(session_id)`.
- `postgres_checkpointer(dsn)` / `apostgres_checkpointer(dsn)` оборачивают
  официальные LangGraph `PostgresSaver`/`AsyncPostgresSaver` (по умолчанию
  выполняют `setup()`). Для async-стримов `ChatAssistant` используйте
  `AsyncPostgresSaver`.
- По умолчанию таблицы в public schema с префиксом `langtyped_`; для
  выделенной схемы передайте `schema="langtyped", table_prefix=""`. DSN
  храните в environment/secrets и ограничивайте права БД.

## 3. OTLP export

```python
from langtyped.tracing import build_otlp_payload, export_otlp

payload = build_otlp_payload(
    [store.get_trace(trace_id)],
    service_name="support-agent",
)
export_otlp(
    store,
    "http://collector:4318/v1/traces",
    trace_id=None,          # опционально: фильтр по одной трассе
    limit=1000,
    headers={"Authorization": "Bearer ..."},
    timeout=5.0,
    service_name="support-agent",
)
```

`build_otlp_payload` формирует `ExportTraceServiceRequest` JSON с resource-
атрибутами, корневым/дочерними спанами, parent links, GenAI model/token
атрибутами, статусом и стоимостью. `export_otlp` отправляет его POST-запросом;
если передан путь, сам создаёт и закрывает `TraceStore`. Используйте TLS и
доверенный endpoint.

## 4. Evals и CI gates

```python
from langtyped.evals import (
    check_gate,
    EvalCase,
    evaluate_graph,
    exact_match,
    Gate,
    llm_judge,
)

cases = [
    EvalCase(
        id="one",
        input={"question": {"text": "hello"}},
        expected={"text": "A:hello"},
    )
]
report = evaluate_graph(
    graph,
    cases,
    extract="answer",
    metrics={
        "exact_match": exact_match(),
        "judge": llm_judge(my_judge_model, rubric="accurate?", threshold=0.7),
    },
)
report.save("eval_report.json")
report.save_html("eval_report.html")

gate = Gate(min_pass_rate=1.0, min_scores={"exact_match": 1.0}, max_errors=0)
result = check_gate(report, gate)
result.assert_passed()
```

### Датасеты и метрики

- `EvalCase`: `id`, `input`, `expected`, `metadata`, `tags`; `load_cases` читает
  JSON-массив / `{"cases": [...]}` / JSONL; `save_cases` пишет JSON/JSONL.
- Детерминированные метрики: `exact_match`, `contains`, `regex`,
  `numeric_tolerance`; кастомные callable возвращают `MetricResult`, `bool` или
  число (и могут быть async в async-раннерах).
- `llm_judge(model, rubric=..., threshold=..., prompt_builder=..., parser=...,
  cache=JudgeCache(...), budget=JudgeBudget(max_calls=..., max_chars=...))`:
  - принимает callable, sync/async `invoke`/`ainvoke` LangChain-модели;
  - парсит JSON-вердикт `{"score": 0..1, "passed": bool, "reason": ...}` с
    терпимым fallback по code fence/тексту;
  - cache hits не тратят модель и бюджет; превышение бюджета —
    `JudgeBudgetExceeded`.
- Раннеры: `evaluate` (thread pool через `max_workers`), `evaluate_async`
  (семафор `max_concurrency`), `evaluate_graph`, `evaluate_graph_async`.
  Исключения кейсов сохраняются в `CaseResult.error`, остальные кейсы
  продолжают выполняться.
- Отчёты: `EvalReport` со summary/metric scores, JSON
  (`save`/`load_report`) и self-contained HTML (`to_html`/`save_html`);
  `CaseResult` содержит duration, trace id и error.
- Baseline gates: `compare_reports(baseline, current)` строит `ReportDiff`
  (regressions/improvements/new/removed/metric deltas);
  `BaselineGate(max_regressions, max_pass_rate_drop, max_metric_drops,
  fail_on_removed_cases).check(...)` возвращает `GateResult`.

### Config-driven CLI

```bash
langtyped-eval run config.json [more.json ...] --jobs 4 [--json]
langtyped-eval gate report.json --min-pass-rate 1 --min-score exact_match=1 \
  --max-errors 0 --json
langtyped-eval diff baseline.json current.json --max-regressions 0 \
  --max-metric-drop exact_match=0.05
langtyped-eval show report.json --html
# через модуль
python -m langtyped.evals run examples/eval_config.json
```

Ключи JSON/TOML конфига: `target` (`module:attr` граф/callable), `cases` (путь
или inline список), `extract`/`output`, `metrics`, `mode` (`sync`/`async`),
`max_concurrency`, `tracer`, `name`, `report`, `gate`, `baseline` (путь или
inline report), `baseline_gate`. Коды выхода: `0` успех, `1` провал gate/report,
`2` ошибка использования/конфига.

**Граница доверия:** конфиги импортируют ссылки `module:attribute` через
`importlib`. Считайте конфиги и импортируемые модули доверенным кодом; не
запускайте недоверенные eval-конфиги в привилегированном CI.

## 5. Production-заметки

- Поддерживаемые версии Python: 3.11, 3.12, 3.13; core-зависимости только
  `langgraph` и `pydantic`.
- `TraceStore` использует SQLite WAL и busy timeouts; всё равно ограничивайте
  права на файл и retention (`prune_days`/`keep_last`). `close()` идемпотентен.
- Не передавайте секреты в трассируемые payload'ы намеренно. Redaction —
  страховка, а не гарантия для непрозрачных данных.
- Replay-файлы и чекпоинты — доверенные локальные данные; валидируйте их при
  пересечении границ доверия.
- Доставка outbox — at-least-once, не exactly-once; idempotency keys обязательны
  для реальных внешних эффектов.
- SQLite-индексы/кэши эмбеддингов knowledge и токены коннекторов — локальное
  состояние/секреты: выставьте права на файлы, ротируйте токены и используйте
  `reset=True`/отдельный индекс при смене embedder/chunker.
- Replay моделей/инструментов покрывает только вызовы LangChain; произвольные
  side effects узлов и порядок параллельных reducer'ов — ответственность
  приложения.

См. также `../../SECURITY.md` в корне репозитория.

## 6. Production-логи, метрики и лимиты трассировки

- `configure_app_logging(level="INFO", json=True, service=..., environment=...,
  version=..., stream=...)` ставит один root-handler (JSON с уровнями в стиле
  Serilog или человекочитаемый формат), направляет в него `langtyped`/`uvicorn`
  и идемпотентен; `off`/`none`/пусто оставляет логирование нетронутым.
  `bind_request_fields(...)`/`bind(...)` или
  `langtyped.web.RequestContextMiddleware` добавляют в каждую запись
  `request_id`, `trace_id`, `uid`, user-agent/версию клиента.
- `Metrics` + `MetricsTracer` + `CompositeTracer` дают Prometheus counters/
  histograms (`langtyped_traces_total`, `langtyped_spans_total`,
  `langtyped_tool_calls_total`, `langtyped_llm_calls_total`,
  `langtyped_llm_tokens_total`, `langtyped_llm_cost_total`,
  `langtyped_llm_errors_total`, `langtyped_tool_errors_total`, длительности и
  кастомные метрики); `ChatAssistant` также отдаёт `langtyped_active_runs`,
  `chat_turns_total`, `budget_exceeded_total`, `chat_timeouts_total`,
  `chat_cancellations_total`, `outbox_drains_total` и `outbox_actions_total`.
  `create_metrics_router(metrics)` отдаёт `/metrics`.
  `create_chat_app(..., metrics=metrics)` монтирует его, readiness доступен на
  `/api/ready` (число активных ходов без пользовательских данных).
- `TraceLimits` ограничивает спаны/LLM-вызовы/размер payload, а также списки
  `reads`/`writes`, `operations` и `decisions` (ставит
  `metadata.trace_truncated`); `Tracer(background=True)` буферизует записи в
  воркер-потоке — обязательно вызывайте `tracer.flush()` / `await
  tracer.aclose()` при остановке (lifespan должен сбросить tracer до закрытия
  store). Статистика трасс включает `cancelled`/`timeout`, а в dashboard есть
  соответствующие фильтры и summary-строка показывает число cancelled/timeout;
  `KnowledgeBase(..., metrics=metrics)` добавляет счётчики и гистограммы
  ingest/search/retrieval, а также `knowledge_connector_total`/
  `knowledge_connector_duration_seconds` по коннектору и outcome.
- `Tracer(scope=...)` + `TraceStore(...)`/`query_traces(scope=...)` разделяют
  контуры развёртывания (например `inner`/`outer` или `mcp:*`) в общем хранилище.
  `TraceStore(max_runs=..., max_session_runs=..., column_scan_limit=...)` задаёт
  retention/лимиты сканирования.
- `ChatAssistant.turn_timeout` / `RunBudget.max_seconds` обеспечивают жёсткие
  дедлайны; терминальные error-события содержат `timeout=true`/`cancelled=true`
  (плюс `cancel_reason`/`timeout_seconds`), а трассы пишут статусы `timeout` /
  `cancelled`. `active_runs()`, `cancel_run(...)`, `shutdown(timeout)` и
  `drain_in_flight_turns(...)` поддерживают readiness, отмену и graceful
  shutdown. Отмена кооперативная (блокирующие синхронные узлы завершаются до
  возврата). Ошибки хода изолируются и возвращаются error-событием.
  `session_history_limit=` ограничивает историю чата,
  `pending_ttl_seconds=`/`prune_pending()` удаляют устаревшие HITL-вопросы, а
  `history_compactor=`/`compact_history()` дают смысловую компакцию.
