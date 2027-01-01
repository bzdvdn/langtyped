# Архитектура и дизайн

Версия `0.1.0` (unreleased). Core-зависимости: `langgraph>=1.0,<2` и `pydantic>=2.10`;
tracing core, evals и OTLP используют только стандартную библиотеку.
Опциональные extras: `web` (`fastapi`, `uvicorn`) для роутеров `ChatAssistant`
и FastAPI trace dashboard; `langchain` для примера `create_agent` и embedding-
провайдеров; `knowledge` (`httpx`), extractors `knowledge-pdf`/`knowledge-office` и
`knowledge-s3`/`knowledge-gcs`/`knowledge-azure` для удалённых коннекторов;
`postgres` (`psycopg`, `langgraph-checkpoint-postgres`) для PostgreSQL tracing,
чат-сессий и checkpointer'ов LangGraph; `mcp` (`mcp`) для опционального
FastMCP-адаптера (`ChatAssistant.mcp()` / `TypedGraph.mcp()`).

## 1. Продуктовая граница

**`langtyped` — тонкий типизированный/операционный слой для существующих
LangGraph-графов.** Основная единица авторского API — `typed_node`: он
компилирует Python-обработчик в обычный узел LangGraph, не меняя схему
состояния, рёбра, checkpointer, `Command`/`Send`, `interrupt`, стриминг и
совместимость со Studio/Server.

`TypedGraph` — опциональный тонкий фасад композиции над нативным `StateGraph`:
он хранит общие schema/resources/context/dispatchers и регистрирует узлы, но
**не владеет runtime**. Он не должен превращаться в runtime вроде `App` или
замену graph-движку.

## 2. `typed_node` и `TypedGraph`

- **Контракты сигнатур.** Входы привязываются по явному
  `Annotated[T, Channel("field")]`, имени параметра или уникальному типу
  модели. Неоднозначность падает при создании узла с `ContractError` и никогда
  не маршрутизируется молча в чужое поле. Pydantic coercion выполняется на
  границе узла; отсутствие входа — `MissingInputError`.
- **Семантика состояния.** Одиночные поля остаются одиночными, у списков ваши
  reducer'ы. Скалярам нужны явные каналы. `Command`/`Send`/условные рёбра/
  `interrupt`/raw-узлы остаются нативными escape hatches.
- **DI.** `ResourceRegistry` разрешает overrides → статические значения →
  фабрики (`scope="run"|"call"`) → `Runtime.context` через `context_schema` →
  опциональный `None`. `Injected`/`Depends`, `ResourceKey` и per-run
  `resource_scope`/`aresource_scope` покрывают явную инъекцию и lifecycle.
  FastAPI-style `Depends(provider)` разрешает вложенные sync/async-провайдеры,
  кэширует по run/call scope, поддерживает sync/async generator `yield`
  cleanup (обратный teardown) и override'ы по провайдеру/типу;
  `TracedGraph` и `ChatAssistant` открывают неявный scope при отсутствии
  активного.
- **`TypedGraph`.** Общая schema/registry/context + декораторы
  `@tg.typed_node`/`@tg.node` (сразу добавляет узел в `builder`; `@tg.node`
  пробрасывает нативные опции LangGraph `metadata`/`retry_policy`/`timeout`/
  `error_handler`/`cache_policy`/`input_schema`/`destinations`) и
  `@tg.typed_router`/`@tg.router` (типизированный path условного ребра с
  авто-`path_map`/валидацией маршрутов из `Literal`/str `Enum`) +
  `tg.chain(...)`, нативные делегаты `add_edge`, `add_conditional_edges`,
  `compile`, `contracts()`/`contracts_json()`, `chat()`, `fastapi()`, `mcp()`,
  `test_client()`.
  Outbox-диспетчеры регистрируются по
  `action.kind` с опциональным default; `dispatch`, `drain_outbox[_sync]`,
  `retry_failed` делегируют outbox-хелперам.
- **Композиция состояния.** `compose_state(base, *extensions)` и
  `agent_state(*extensions, base=, response_format=)` объединяют нативные
  TypedDict-схемы с `StateExtension.fields()/StateFieldSpec` (и
  `TypedDictExtension` для TypedDict-схем плагинов), сохраняя total/required,
  reducer'ы и скрытые `SkipJsonSchema`-каналы. Одинаковые дубли полей
  идемпотентны, разные определения дают `ContractError`. `@assistant_state` —
  обёртка над встроенными `ProvenanceExtension`/`OutboxExtension`;
  `agent_state` строится поверх LangChain `AgentState`, а `create_agent`
  объединяет его со state-схемами middleware.
- **Provenance opt-in.** `@assistant_state(provenance_limit=n)` на `TypedDict`
  (или ручное поле
  `__langtyped_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]`)
  включает детерминированные контент-адресуемые артефакты, рёбра
  (`derived_from` / `Relate("...")`) и обновления `Command`. `state_provenance`,
  `provenance_report` (JSON/Markdown) и `verify_provenance` дают запрос, аудит и
  проверку; `bounded_provenance_reducer(n)` ограничивает журнал. Без provenance
  `typed_node` вообще пропускает хэширование ссылок. Служебные каналы несут
  `SkipJsonSchema`, поэтому Studio/публичные JSON-схемы их не показывают, а
  state/checkpoints хранят для запросов.
- **Sidecar provenance.** `@assistant_state(provenance="sidecar",
  provenance_store=store)` пишет детерминированные записи `(id, node, inputs,
  outputs, parents)` в `ProvenanceStore` (`SqliteProvenanceStore` в core,
  `PostgresProvenanceStore` в extra `postgres`, выбор через
  `open_provenance_store`) до возврата обновления узла. В state/checkpoints
  остаётся только `{"mode": "sidecar", "heads": [...]}`; reducer заменяет
  parents в frontier, сохраняет heads параллельных ветвей и идемпотентен при
  повторе. Запросы/отчёты/проверка прозрачно загружают достижимые записи;
  осиротевшие до коммита записи не упоминаются state.

## 3. Хэширование, replay и outbox

- **Каноническое хэширование (`langtyped.hashing`).** Сортированный компактный
  UTF-8 JSON, только конечные числа (`CanonicalizationError` для NaN/Infinity),
  детерминированные множества, рекурсивная поддержка Pydantic/dataclass/enum/
  datetime/bytes, явное исключение `transient_fields`, отказ при коллизиях
  ключей mapping после строкового преобразования. `content_hash(value,
  domain=...)`, `domain_hash`, constant-time `verify_domain_hash`.
- **Отпечатки состояния.** `state_hash`/`verify_state_hash` по умолчанию
  хэшируют только бизнес-поля (`include_provenance=False`,
  `include_outbox=False`), сохраняя стабильность replay/чата при изменении
  аудита, drain и компактизации. `audit_hash` (или явные флаги) включает
  нормализованные provenance/outbox-записи (для sidecar — компактный ledger
  heads), игнорируя волатильные task/checkpoint/trace id и таймстемпы.
  `CheckpointView.state_hash` ленивый и кэшируется, поэтому листинг истории
  чекпоинтов не хэширует каждый снапшот сразу.
- **Record/replay.** `RecordingChatModel`/`ReplayChatModel` — обёртки
  `BaseChatModel`, инжектируемые через `ResourceRegistry`; ключ вызова включает
  model label, сообщения, stop и bound kwargs (`bind_tools`, temperature,
  structured output), ответ сохраняет content/tool_calls/usage_metadata;
  расхождение — `ReplayMiss`. `RecordingTool`/`ReplayTool` ключуются по
  `(tool, input)`, повторные вызовы воспроизводятся FIFO, исключения
  воспроизводятся, несовпадение — `ReplayMiss`. `verify_run`/`averify_run`
  сравнивают `state_hash` между повторами; `checkpoint_history`/
  `state_at_checkpoint` читают чекпоинты LangGraph без выполнения узлов.
- **Outbox.** `OutboxAction` (`id`, `kind`, `key`, канонический `payload`,
  `status`, `attempts`, `error`) живёт в опциональном
  `__langtyped_outbox__: Annotated[list[OutboxAction], outbox_reducer]`
  (канал добавляется автоматически через `@assistant_state(outbox=True)`).
  `id` выводится из `(kind, key)`. `Outbox.act/enqueue` собирают намерения
  внутри `typed_node`; действия коммитятся атомарно с результатом узла и
  отбрасываются при исключении/`interrupt()`. `dispatched` терминален; `failed`
  сбрасывается только явным retry. `drain_outbox[_sync]` отправляет
  закоммиченные pending-действия в порядке создания sync/async диспетчерами,
  пишет статус через `update_state`/`aupdate_state`, помечает ошибки и
  пробрасывает их (fail-loud). `MissingDispatcherError` — для
  незарегистрированного kind. Доставка at-least-once; внешняя идемпотентность
  по `action.key`, retry/backoff-политика и периодический drain остаются в
  приложении.

## 4. Модули

```
src/langtyped/
  annotations.py       Inject/Injected/Depends/Channel/Relate/ResourceKey
  errors.py            ContractError, Missing*Error, GateFailure,
                       JudgeBudgetExceeded, MissingDispatcherError
  hashing.py           канонический JSON, content/domain-хэши, transient-поля
  injection/           registry, фабрики, per-run scope, context lookup
  state/               channels/reducers, provenance graph/report,
                       provenance_store.py / provenance_postgres.py sidecar-
                       stores; compose.py: StateExtension/StateFieldSpec/
                       TypedDictExtension/compose_state; extensions.py:
                       ProvenanceExtension/OutboxExtension + фабрики provenance/
                       outbox; agent.py: agent_state поверх LangChain AgentState;
                       schema.py: декоратор @assistant_state для TypedDict
  graph/
    typed_graph.py     фасад композиции TypedGraph
    typed_node.py      тонкий публичный typed_node + re-exports запросов
    router.py          typed_router / build_typed_router для условных рёбер
    compiler.py        контракт обработчика -> валидированный NodePlan
    wrapper.py         sync/async runtime-обёртка узла LangGraph
    signature.py       анализ сигнатур параметров/возврата
    schema.py          поля schema состояния, binding и coercion
    provenance_records.py / provenance_query.py / provenance_normalize.py
    state_hash.py      детерминированные отпечатки состояния
    node.py            compatibility-фасад для внутренних импортов
  replay/              models.py, tools.py, verify.py, checkpoints.py, common.py
  outbox/              model.py, state.py, dispatch.py
  chat/                assistant.py: ChatAssistant (вкл. from_typed_graph/from_agent),
                       ChatEvent, ChatTurn, HITL/сессии
                       session.py: ChatSessionStore, InMemory/Postgres session stores
  web/                 lazy FastAPI-граница (опциональный ``web`` extra):
                       integration.py: LangtypedIntegration/compose_lifespan;
                       contracts.py: отдельный contracts-роутер; _render.py:
                       общий рендер шаблонов и base-path;
                       common.py (ChatRoutes/модели/security headers), chat.py
                       (create_chat_router), chat_app.py (create_chat_app), trace.py (create_trace_router,
                       create_dashboard_app), knowledge.py (create_knowledge_router),
                       templates/ (traces/contracts/sessions/hitl/knowledge, traces.css)
  budgets.py           RunBudget, BudgetGuard (cost/tokens/calls/time)
  cli.py               `langtyped dev` / `langtyped contracts` CLI
  testing/             Scenario runner, faulty model/tool helpers,
                       client.py: GraphTestClient
  postgres.py          postgres_checkpointer/apostgres_checkpointer + re-exports
  _extras.py           guard опциональных зависимостей с подсказкой установки
  interaction.py       ask(...) — типизированный interrupt
  streaming.py         emit / parse_event
  tools/               typed_tool.py: @typed_tool/@tool -> TypedTool (LangChain StructuredTool + record/replay)
                       catalog.py: ToolCatalog/DeferredToolGroup/ToolFilter, search/load/invoke
                       middleware.py: LangChain AgentMiddleware для видимых tools каталога
  mcp/                 lazy MCP-граница (опциональный ``mcp`` extra): server.py:
                       create_mcp_server -> FastMCP с tools chat/answer и ресурсом
                       langtyped://contracts; ChatAssistant.mcp()/TypedGraph.mcp()
  tracing/
    columns.py         TraceColumn: настраиваемые поля trace/span
    store.py           SQLite TraceStore + open_trace_store (путь/Postgres DSN)
    postgres.py        PostgresTraceStore (JSONB, поиск, теги, сессии, статистика)
    tracer.py          Tracer, ActiveTrace, SpanHandle, span()
    graph_proxy.py     TracedGraph, trace_graph, неявный run-scope
    callbacks.py       LangChain callbacks -> llm/tool/retriever спаны
    callback_payloads.py  извлечение payload'ов callback-событий
    integrations.py    TracedEmbeddings, TracedVectorStore/Index, @traced
    redact.py          Redactor секретов
    pricing.py         ModelPrice/Pricing, cost_usd
    otlp.py            OTLP/HTTP JSON export
    dashboard.py       CLI-точка входа, делегирующая в FastAPI dashboard
  knowledge/
    models.py          Document/DocumentMeta/RawDocument/Section/Chunk/SearchHit/IngestReport/SyncJob
    chunk.py           SectionsChunker/AutoChunker/SizeChunker
    extract.py         extract_document/html_to_document (markdown/text/html/json/pdf/docx/xlsx/pptx)
    connectors/        протоколы Connector/ListingConnector + коннекторы filesystem/http/
                       memory/gitlab/confluence/s3/gcs/azure
    embed.py           LangChain Embeddings + Hash/Caching/Sqlite cache адаптеры
    index.py           MemoryIndex/SqliteIndex (cosine + BM25, reconcile, metadata, listing fps)
    vectorstore.py     адаптер LangChainVectorStoreIndex (Qdrant/Chroma/PGVector/...)
    retrieval.py       cosine, RRF hybrid, MMR, max-per-document
    base.py            KnowledgeBase ingest/ingest_connector/search, sources, format_context, as_tool
    eval.py            метрики retrieval + evaluate_kb + evaluate_rag (LLM judge)
  evals/
    cases.py           EvalCase, JSON/JSONL
    metrics.py         exact_match/contains/regex/numeric_tolerance
    judge.py           llm_judge, JudgeCache, JudgeBudget
    report.py          CaseResult, EvalReport, JSON/HTML persistence
    report_html.py     HTML-рендеринг отчёта
    gate.py            Gate, GateResult, check_gate
    runner.py          evaluate/evaluate_async/evaluate_graph*
    baseline.py        compare_reports, ReportDiff, BaselineGate
    trace_cases.py     trace_to_case / load_trace_case trace->eval conversion
    config.py          JSON/TOML config runner (`module:attr` refs)
    cli.py             langtyped-eval run/gate/diff/show
```

Направление зависимостей: `typed_node`/`TypedGraph` → state/injection/outbox →
tracing-хелперы; `replay` использует `state_hash` и hashing; outbox-модель
независима от graph-обёрток; tracing/evals делят только сериализацию/ошибки.
Модули `state/`, `injection/` и `hashing.py` не импортируют graph-обёртки.

## 5. Tracing и evals

- `TraceStore` — SQLite WAL с timeout 30с и идемпотентным `close()`.
  `Tracer` пишет корневые трассы, длительности/статусы/ошибки и дочерние спаны
  `span()`; `TracedGraph` оборачивает `invoke/ainvoke/stream/astream` любого
  графа/Runnable и добавляет LangChain callbacks, сохраняя существующие.
- `TracerCallbackHandler` создаёт `llm`/`tool`/`retriever` спаны (модель,
  сообщения, output, token usage, стоимость, source metadata). Для embeddings/
  vector store/произвольных вызовов есть `TracedEmbeddings`,
  `TracedVectorStore`/`TracedIndex`, `@traced` или ручной `span()`.
- Redaction и обрезка payload (`Redactor`, `max_payload_chars`) выполняются до
  записи; pricing добавляет `cost_usd` для llm/embedding спанов.
- Web-слой: `ChatAssistant` транспортно-независим (сессии, структурный поток
  `ChatEvent`, HITL resume, трассы, provenance, outbox). `langtyped.web`
  лениво импортирует FastAPI и даёт подключаемые роутеры: `create_chat_router`
  (SSE `/api/chat`, `/api/answer`, history, health), `create_trace_router`
  (`/api/traces`, `/api/prune`, SSE `/api/events`, `/traces` UI, опциональный
  HTTP Basic auth) и `create_knowledge_router` (`/api/knowledge/status|search|
  sync|jobs`, `DELETE /api/knowledge/sources/{id}`, страница `/knowledge`).
  Примеры сами собирают FastAPI + `StaticFiles` со своим фронтендом; фреймворк
  UI не навязывает. `create_dashboard_app` — отдельная обёртка для CLI с
  опциональным `knowledge=kb`.
- MCP-адаптер: `langtyped.mcp` лениво импортирует `mcp` SDK внутри
  `create_mcp_server`. Он отдаёт `ChatAssistant` как FastMCP tools `chat`/`answer`
  (HITL через `thread_id` + `Command(resume=...)`) и, если ассистент построен на
  `TypedGraph`, ресурс `langtyped://contracts`. Это транспорт рядом с HTTP-
  роутерами, а не новый runtime.
- OTLP export строит JSON `ExportTraceServiceRequest` с resource/service
  атрибутами, parent links, GenAI model/token атрибутами, статусом и
  стоимостью; `export_otlp` отправляет POST с timeout/headers и закрывает
  созданный им `TraceStore`.
- Evals: `evaluate*`, детерминированные метрики, `llm_judge` с cache/budget,
  JSON/HTML-отчёты, `Gate`/`BaselineGate`, config-driven CLI. Конфиги
  резолвят `module:attr` — считайте их доверенным кодом.

## 6. Ограничения и non-goals

- Нет своего graph runtime/checkpointer/streaming/LLM/tool-слоя, hosted SaaS,
  фоновой очереди/scheduler'а или async-воркера knowledge-синка.
- Record/replay покрывает только вызовы LangChain-моделей/инструментов;
  произвольные сетевые/БД side effects и порядок параллельных reducer'ов —
  ответственность приложения.
- Outbox — at-least-once с внешними idempotency keys; runtime не может сделать
  внешний I/O exactly-once.
- Inline provenance растёт с числом узлов; используйте
  `bounded_provenance_reducer(n)` или `provenance="sidecar"` для долгоживущих
  графов и HITL-тредов. Retention sidecar (`prune`) должен переживать активные
  checkpoints/threads, ссылающиеся на его heads.
  или снапшоты приложения.
- Redaction — best-effort; не трассируйте секреты намеренно. Trace router по
  умолчанию без аутентификации (есть опциональный HTTP Basic auth); держите
  его локально или за аутентифицирующим proxy. Replay JSONL и чекпоинты —
  доверенные локальные данные.
- Changelog начинается с `0.1.0`; API стабилизируется после реального
  использования.
