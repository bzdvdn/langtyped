# Changelog

All notable changes to `langtyped` are documented here. The project follows
semantic versioning starting from `0.1.0`.

## [0.1.0] - Unreleased

Initial public release.

### Added

- **Typed LangGraph authoring**
  - FastAPI-style DX on `TypedGraph`: `@tg.node` alias forwarding native
    LangGraph node options (`metadata`, `retry_policy`, `timeout`,
    `error_handler`, `cache_policy`, `input_schema`, `destinations`),
    `@tg.router`, `tg.chain(...)`, `tg.contracts()`/`contracts_json()`
    (schema, typed node I/O, routes, edges, resources, provenance/outbox modes),
    `tg.chat()`, `tg.fastapi()` and `tg.test_client()`.
  - `Depends(provider)` provider dependencies: nested dependencies, sync/async
    callables and generator `yield` cleanup in reverse order, run/call scope
    caching, `resource_scope` provider/resource-key overrides,
    `aresource_scope` for async cleanup; wired through typed nodes and
    routers.
  - `typed_node`: typed handler signatures over native `StateGraph` nodes with
    explicit `Channel`/`Relate`, Pydantic boundary coercion, list/reducer and
    optional input semantics, raw-node escape hatches, and native
    `Command`/`Send` passthrough (provenance/outbox updates merged).
  - `TypedGraph`: thin composition facade sharing a state schema, resource
    registry, context schema and outbox dispatchers; builds a normal
    `CompiledStateGraph`.
  - `typed_router` / `TypedGraph.typed_router`: typed conditional-edge path
    functions with the same typed inputs, coercion, DI and context resolution
    as `typed_node`; returns `str`, `Literal[...]` or str `Enum`; async
    routers supported; `TypedGraph.add_conditional_edges` auto-builds and
    validates `path_map` from `Literal`/Enum annotations.
  - `TypedGraph.add_typed_conditional_edges`: use a typed router without a
    decorator (compiled with the graph's schema/resources/context).
  - `@assistant_state`: decorates a plain `TypedDict` and injects optional
    provenance/outbox channels with reducers while preserving fields, `total`,
    `Required`/`NotRequired`, class name/module/docstring; supports bounded or
    unbounded provenance, custom provenance reducers, and `outbox=True/False`.
  - Composable state schemas: `compose_state(base, *extensions)` and
    `agent_state(*extensions, base=, response_format=)` merge native
    `TypedDict`/LangChain `AgentState` schemas with `StateExtension` /
    `StateFieldSpec` fields, reducers, required/optional metadata and optional
    namespace prefixes; plugin `TypedDict` schemas compose directly or via
    `TypedDictExtension(..., namespace=...)`. Built-in `provenance()`/`outbox()`
    extensions back `@assistant_state`; duplicate identical definitions are
    idempotent, differing definitions raise `ContractError`, hidden channels
    remain `SkipJsonSchema`. `agent_state` works with
    `create_agent(state_schema=...)`, structured output and middleware
    `state_schema` fields.
  - Python 3.11 compatibility with Pydantic 2.14: `typing.TypedDict` state
    classes are recognized by both typing implementations, `@assistant_state`
    emits `typing_extensions.TypedDict` on 3.11, and state coercion/contract
    schema generation fall back to TypedDict-aware handling when Pydantic
    rejects `typing.TypedDict` on Python < 3.12.
  - Contracts type inspector: `tg.contracts()` includes a JSON-safe `types`
    registry (Pydantic models, `TypedDict`, dataclasses, enums, nested fields,
    required/default/description/enum metadata) plus JSON Schema per type;
    `/contracts/` type chips open `Fields` / `JSON Schema` / `Used by` views and
    unsupported service/resource classes degrade gracefully.
  - Dependency injection: `ResourceRegistry` values/overrides, run/call-scoped
    factories, `Injected`/`Depends`, `ResourceKey`, `context_schema`, per-run
    `resource_scope`, built-in `Runtime`/`RunnableConfig`/`StreamWriter`/
    `BaseStore`/`Outbox` injection and implicit traced-run scopes.

- **Provenance, hashing and replay**
  - `state_hash`/`verify_state_hash` now fingerprint user business fields only
    by default (`include_provenance=False`, `include_outbox=False`);
    `audit_hash` and explicit flags include provenance/outbox (sidecar ledger
    included). `ProvenanceReport.audit_hash` is reported separately from
    business `state_hash`. `state_hash` is unaffected by provenance settings,
    outbox drain or outbox compaction.
  - Sidecar provenance: `@assistant_state(provenance="sidecar",
    provenance_store=...)` with `ProvenanceStore` protocol,
    `SqliteProvenanceStore` (stdlib core) and `PostgresProvenanceStore`
    (`postgres` extra), `open_provenance_store(path_or_dsn)`, deterministic
    parent-chained records, compact `{"mode":"sidecar","heads":[...]}` state
    ledger (`sidecar_provenance_reducer`), write-ahead idempotent node writes,
    transparent `state_provenance`/`provenance_report`/`verify_provenance`,
    pruning and `provenance_record_count`.
  - State/checkpoint overhead fixes: `typed_node` skips all artifact-ref
    hashing when provenance is disabled; `CheckpointView.state_hash` is lazy
    and cached instead of hashing every snapshot during history listing;
    internal provenance/outbox channels use Pydantic `SkipJsonSchema` so
    Studio/generated input-output JSON schemas expose only business fields;
    `state_hash` canonicalizes the sidecar heads ledger.
  - Opt-in content-addressed provenance records (`__langtyped_provenance__`
    or `@assistant_state`), `state_provenance`, `provenance_report`
    (JSON/Markdown), `verify_provenance`, `bounded_provenance_reducer` and
    deterministic `state_hash`/`verify_state_hash`.
  - Canonical domain-separated hashing (`content_hash`, `domain_hash`,
    `verify_domain_hash`) with sorted compact UTF-8 JSON, finite-number
    validation, Pydantic/dataclass/enum/datetime/bytes support, recursive
    `transient_fields`, and mapping key-collision rejection.
  - `RecordingChatModel`/`ReplayChatModel` (tool binding, tool calls, usage
    metadata), `@typed_tool`/`TypedTool` (LangChain `StructuredTool` decorator
    with `.recording()`/`.replaying()` helpers), `RecordingTool`/`ReplayTool`,
    `ReplayMiss`, `verify_run`/`averify_run`, `checkpoint_history` and
    `state_at_checkpoint`.

- **Durable outbox**
  - Compaction: `@assistant_state(outbox=True, outbox_limit=N)` uses
    `bounded_outbox_reducer(N)` (keeps all pending/failed plus newest N
    dispatched tombstones with stripped payloads);
    `compact_outbox_actions` pure helper; `compact_outbox` /
    `acompact_outbox` rewrite committed state via LangGraph `Overwrite`
    (bypassing the reducer) with `OutboxCompactionReport`.
  - `OutboxAction`/`outbox_reducer`/`Outbox` collector, atomic commit with
    `typed_node`/`Command`, deterministic dedupe, sync/async
    `drain_outbox[_sync]`, explicit `retry_failed`/`aretry_failed`, fail-loud
    error handling, `OutboxDrainReport`, `MissingDispatcherError`, and typed
    `TypedGraph` dispatcher routing for at-least-once delivery.

- **Tracing, dashboard and web**
  - SQLite `TraceStore` (WAL, busy timeout), `Tracer`/`TracedGraph`, node/LLM/
    tool/retriever spans, manual `span()`, `TracedEmbeddings`/
    `TracedVectorStore`/`@traced`, redaction, pricing, bounded payloads and
    OTLP/HTTP JSON export.
  - `@traced` selectors (`input_selector`, `output_selector`, callable/static
    `metadata`), no-trace fast path, safe selector fallback, sync/async support
    and backwards-compatible defaults.
  - `TraceCall` + `TracedProxy` / `traced_resource(target, calls=...)` opt-in
    typed proxy for tracing selected bound methods at wiring boundaries.
  - `ToolRun` / `ToolRunLog` + `collect_tool_runs()` / `current_tool_runs()`
    aggregate tool runs from LangChain callbacks, `@traced(kind="tool")` and
    `span(kind="tool")`; `ChatAssistant` includes `tool_runs` in terminal
    `ChatEvent.data`.
  - Typed span metadata: node spans record `step`, `input_types`/`input_fields`
    and output type names from handler annotations; nested LangChain LLM/tool
    spans inherit `step`; manual spans derive runtime type names for the
    dashboard's `on … → out …` type chips, step badges and typed artifact labels.
  - FastAPI trace dashboard/router: keyset cursor pagination and offset
    compatibility, FTS5 (SQLite) / `tsvector` (Postgres) full-text search,
    configurable `TraceColumn` columns, sorting, full-trace JSON export, review
    tags/notes (single + bulk), sessions view/delete, `/traces/{id}` and
    `/sessions` pages, saved views (`/api/saved-views`), filter facets
    (`/api/facets`), trace compare API (`/api/traces/compare`), nested span
    tree with typed I/O chips/step badges, optional `timeline` toggle in the
    `Work` header, artifact flow card (which typed artifacts each node read and
    wrote), artifact previews/modal viewer, execution chain, SSE updates,
    optional HTTP Basic auth and security headers.
  - Trace detail Run stats render as one horizontally scrollable row on narrow
    screens; the `Payloads` card starts collapsed (`<details>`) by default and
    still expands full input/output/metadata on click.
  - Typed node spans record runtime `reads`/`writes` artifact metadata; trace
    detail exposes `artifact_flow` (producers/consumers per channel/type) with
    clickable jumps to spans and fallback to legacy `input_types`/`output_types`.
  - `ChatAssistant` (structured `ChatEvent` streaming, sessions/history, HITL
    resume, provenance/state hash, outbox draining, tracing, LangChain callback
    spans); pluggable `create_chat_router`, `create_trace_router`,
    `create_dashboard_app`, `ChatRoutes`, `request_factory`, `serve_dashboard`
    CLI. FastAPI/uvicorn are lazy optional dependencies. Uvicorn mains and the
  dashboard CLI bound graceful shutdown (`timeout_graceful_shutdown`, default
  3s / `--timeout-graceful-shutdown`) so Ctrl+C exits even with browser SSE
  (`/api/events`) connections open.

- **Knowledge / RAG block (`langtyped.knowledge`)**
  - Core models and pipeline: `Document`/`Section`/`DocumentMeta`/`RawDocument`/
    `Chunk`/`SearchHit`/`IngestReport`/`SyncJob`, `SectionsChunker`/
    `AutoChunker`/`SizeChunker`, markdown/text/file ingestion, deterministic
    fingerprints and point ids.
  - Embeddings: LangChain `Embeddings` providers directly or via
    `init_embedder`/`LangChainEmbedder` (no custom provider HTTP clients),
    offline `HashEmbedder`, `CachingEmbedder` and persistent
    `SqliteEmbeddingCache`.
  - Indexes and retrieval: `MemoryIndex`, persistent `SqliteIndex` and
    `LangChainVectorStoreIndex` adapter (Qdrant/Chroma/PGVector/InMemory via
    LangChain vector stores) with dense cosine + BM25, hybrid RRF, filters,
    source scoping, `min_score`, `max_per_document`, `MMR`, `LangChainReranker`,
    sync `rerank`, idempotent upsert/reconcile, embedder/chunker signature
    guards (`reset=True` to reindex), and `format_context`.
  - Connectors and sync: `Connector`/`ListingConnector` protocols;
    `InMemoryConnector`, `FilesystemConnector`, `HttpConnector`,
    `GitLabConnector`, `ConfluenceConnector`, `S3Connector`, `GcsConnector`,
    `AzureBlobConnector`; `RetryPolicy` exponential backoff/`Retry-After`;
    `extract_document`/`html_to_document` (Markdown/text/CSV/XML/HTML/JSON plus
    optional PDF/DOCX/XLSX/PPTX via `knowledge-pdf`/`knowledge-office`);
    `KnowledgeBase.ingest_connector`/`aingest_connector` with incremental
    listing fingerprints, deletion reconciliation, `deleted_documents`,
    per-document `on_error="skip"`, custom `extractor=`, metadata, source
    summaries and persistent sync job ledger (`sync_jobs`/`record_sync_job`).
  - Agent/RAG integration: `KnowledgeBase.as_tool()` → `@typed_tool`,
    `evaluate_retrieval`/`evaluate_kb`, `evaluate_rag`/`evaluate_rag_async`
    with LLM-judge `faithfulness`/`answer_relevance` metrics, nested
    `retriever`/`embedding`/`index` traces.
  - Knowledge web UI: `create_knowledge_router` (`/api/knowledge/status`,
    `/api/knowledge/search`, `/api/knowledge/sync`, `/api/knowledge/jobs`,
    `DELETE /api/knowledge/sources/{source_id}`, `/knowledge` page with
    sources, sync jobs and retrieval playground, optional Basic auth) and
    optional `knowledge=` integration in `create_dashboard_app`.

- **PostgreSQL backends (optional `postgres` extra)**
  - `PostgresTraceStore` implementing the `TraceStore` contract with JSONB
    payloads, search/filtering, sessions, tags, stats, `TraceColumn` fields and
    pruning; `open_trace_store` auto-detects `postgresql://` DSNs in `Tracer`,
    `ChatAssistant` and dashboard routers.
  - `ChatSessionStore` protocol, default `InMemorySessionStore`,
    `PostgresSessionStore` (message history + pending HITL records) and
    `open_session_store`; `ChatAssistant` persists sessions/pending answers and
    restores them after restart.
  - `postgres_checkpointer(dsn)` / `apostgres_checkpointer(dsn)` wrappers over
    LangGraph `PostgresSaver`/`AsyncPostgresSaver` with `setup()`, enabling
    restart-safe HITL resume when combined with `PostgresSessionStore`.
  - `PostgresProvenanceStore` sidecar backend (same protocol as
    `SqliteProvenanceStore`, JSONB records, pruning, schema/table prefixes)
    for `@assistant_state(provenance="sidecar", provenance_store=dsn)`.

- **Evals and gates**
  - `EvalCase` JSON/JSONL loaders, deterministic metrics (`exact_match`,
    `contains`, `regex`, `numeric_tolerance`), `llm_judge` with `JudgeCache`/
    `JudgeBudget`, sync/async/parallel runners, JSON/HTML reports,
    `Gate`/`BaselineGate`/`compare_reports`, config-driven JSON/TOML runner and
    `langtyped-eval` CLI.

- **Agent quickstart DX (no extra facade)**
  - `ChatAssistant.from_agent(graph, ...)` bridges a LangChain 1.x
    `create_agent` graph (compiled with a checkpointer) to langtyped sessions,
    SSE events, traces, budgets and HITL; supplies message-based
    `input_builder`, extracts `structured_response` or the final AI message,
    and accepts `input_builder=`/`reply_extractor=` overrides.
  - `ChatAssistant` understands LangChain `HumanInTheLoopMiddleware`
    interrupts (maps them to `approval` events and LangChain `decisions`
    resume payloads, including `approved=False, note=...` and raw
    `value={"decisions": [...]}`).
  - Optional MCP adapter (`mcp` extra): `ChatAssistant.mcp()` and `tg.mcp()`
    return a FastMCP server exposing `chat` (reply or `approval`/`question`
    status with `thread_id`) and `answer` (HITL resume via native
    `Command(resume=...)`) tools; `TypedGraph`-backed assistants also expose a
    read-only `langtyped://contracts` JSON resource. The same assistant can
    serve HTTP routers and MCP simultaneously; `create_mcp_server` is exported
    from `langtyped` and imports `mcp` lazily behind the extra.
  - Agent/LLM onboarding: root `AGENTS.md` (repo rules + recipes for
    `typed_node`, FastAPI embedding, HITL, scenarios/evals + `langtyped check`,
    `ToolCatalog`, MCP), `CLAUDE.md` pointer, `llms.txt` documentation map and
    `skills/langtyped/SKILL.md`; `langtyped new agent` writes a tailored
    project `AGENTS.md`.
  - `@tool` as a friendly drop-in alias for `typed_tool` (tools stay normal
    LangChain `StructuredTool` objects; no langtyped-specific approval flag).
  - `langtyped` CLI adds `new` (`new agent <dir>` / `new <dir>` scaffold with
    `pyproject.toml`, `main.py` using `create_agent` +
    `ChatAssistant.from_agent`, `tools.py`, tests, `.env.example`, Dockerfile,
    README and project `AGENTS.md`), offline `demo` (`ScriptedAgentModel`, no
    API key), and `doctor` (Python, extras and provider env checks); `dev`
    supports `ChatAssistant` targets (including `main:assistant`).
  - `langtyped.testing` adds `ScriptedAgentModel`/`scripted_agent_model` for
    deterministic tool-calling `create_agent` tests and demos.
  - `examples/agent_quickstart` and README quickstart show standard LangChain
    `create_agent` + `@tool` + `HumanInTheLoopMiddleware` +
    `ChatAssistant.from_agent`; migration guide documents progressive adoption
    levels 0-4 preserving the native state dict and LangGraph mental model.

- **FastAPI-style onboarding and developer experience**
  - Built-in minimal chat UI in `create_chat_app` (used at `/` when no
    `static_dir` is passed): SSE chat, HITL approve/decline and clarify cards,
    session history, links to `/traces` and `/contracts/`.
  - `langtyped demo --web` serves the offline demo graph with built-in chat UI,
    HITL approval, traces and contracts; no API key required.
  - `langtyped check TARGET [--scenarios ref] [--evals config] [--overall N]`
    runs contracts validation, scenario suites and eval configs in one CI gate
    with human/JSON output and proper exit codes.
  - Guided `docs/en|ru/tour.md` path from a 15-line `create_agent` app to
    `TypedGraph`, DI, budgets, tracing/evals and FastAPI embedding.
  - Runnable offline tour inside the repo: `examples/tour/` stages 01–08
    (`create_agent`, HITL, typed graph/contracts/artifact flow, ToolCatalog,
    DI/budgets, traces/evals, existing FastAPI embedding), runnable via
    `uv run python -m examples.tour` / `--web` and indexed by
    `examples/README.md`.
  - `ToolCatalog` over LangChain tools: base + `DeferredToolGroup` lazy groups,
    built-in `search_tools`/`load_tools`/`invoke_tool`, metadata search/tags,
    `ToolFilter`, resolver, `fork()`, `render_prompt()` and
    `catalog.middleware()` refreshing model-visible tools and resolving loaded
    tools during tool execution; organized as the `langtyped.tools` package
    (`typed_tool.py`, `catalog.py`, `middleware.py`).
  - OpenAPI metadata: Chat/Traces/Review/Sessions/Saved views/HITL/Contracts
    tags, summaries, typed history/health responses and SSE response docs.
  - HITL inbox page is no longer promoted in the top-level navigation; HITL
    stays available inline in chat/traces and via `/api/hitl`/`/hitl`.
  - DevOps example: branch-specific terminal response nodes
    (`respond_k8s`, `respond_restart`, `respond_gitlab`, `respond_ansible`,
    `respond_direct`) each ending in `END`, removing the shared optional-inputs
    `respond` aggregator; ReplyWriter exposes per-branch report methods.

- **Testing helpers (`langtyped.testing`)**
  - `GraphTestClient` / `tg.test_client()`: ephemeral checkpointer by default,
    DI overrides via `resource_scope`, optional trace store, `invoke`, `stream`,
    `resume`, `get_state`, `history`, `ainvoke`, `astream`, `aresume`,
    `aget_state`, `assert_state` and context-manager cleanup.
  - `Scenario`/`ScenarioResult`/`ScenarioReport`/`ScenarioFailure` with
    sync/async runners (`run_scenario[s]`, `arun_scenario[s]`), partial mapping
    / predicate / callable expectations, custom assertions, `expect_error`,
    `resource_scope` DI `overrides`, config, metadata and JSON-safe `to_dict()`.
  - Deterministic fault injection: `faulty_chat_model`/`FaultyChatModel`
    (scheduled/always errors, sync+async, `bind_tools` passthrough),
    `faulty_tool`/`FaultyTool` (sync+async LangChain tool wrapper), and
    `scripted_chat_model` over LangChain `GenericFakeChatModel`.

- **Run budgets**
  - `RunBudget` (cost/tokens/seconds/LLM calls/tool calls), `BudgetUsage`,
    `BudgetExceeded` and `BudgetGuard` callback tracker with `with_callbacks`,
    `check`, `usage`, `reset` and context-manager exit check; cost via
    `Pricing`, token usage from LangChain LLM results.
  - `ChatAssistant` / `ChatAssistant.from_typed_graph` accept `budget=` and
    `pricing=` (fresh guard per turn; breach becomes an error `ChatEvent`).

- **Existing FastAPI integration**
  - `LangtypedIntegration`: composable prefixed chat/trace/contracts/knowledge
    routers for an existing FastAPI app with group-level `dependencies=`,
    `request_factory`/`request_overrides`, per-integration `routers`, optional
    Basic auth, ownership flags (`close_assistant`, `close_trace_store`) and
    `lifespan()`; `compose_lifespan(existing, *integrations)` composes with a
    host app's lifespan. No new app/static/root redirect is created.
  - `create_contracts_router(contracts, prefix=..., page_path=..., api_path=...,
    include_ui=...)` decouples contracts API/page from the trace dashboard;
    trace pages hide the Contracts sidebar link when contracts are not mounted.
  - Per-turn graph DI overrides: `ChatAssistant.stream/invoke/answer(...,
    overrides=...)`; `create_chat_router(..., request_overrides=...)` maps
    FastAPI request-scoped objects into `aresource_scope` (including HITL
    answer turns) without persisting them in history/pending state.
  - `examples/existing_fastapi`: host FastAPI app with its own auth/lifespan and
    embedded chat/contracts/traces/HITL.

- **HITL inbox, contracts page and trace→eval**
  - Contracts dashboard: `GET /api/contracts` + `/contracts/` page (linked in
    sidebar, root redirect in `langtyped dev`), wired automatically from
    `assistant.typed_graph` in `create_chat_app`/`tg.fastapi` and via
    `contracts=` in `create_trace_router`/`create_dashboard_app`.
  - Unified `langtyped` CLI: `langtyped dev module:attr [--reload] [--port ...]`
    (TypedGraph/ChatAssistant/ASGI app; graceful shutdown) and
    `langtyped contracts module:attr [--json]`.
  - `ChatSessionStore.list_pending(session_id=None)` on in-memory and
    PostgreSQL stores; `ChatAssistant.pending_questions(session_id=None)`.
  - Trace router: `assistant=` connection, `GET /api/hitl`, `/hitl` dashboard
    page and sidebar link; `create_chat_app` wires the assistant automatically.
  - `trace_to_case` / `load_trace_case` and
    `langtyped-eval case-from-trace --db ... --trace-id ... --out ...` convert
    saved traces into `EvalCase` JSON/JSONL datasets (selectors, tags,
    metadata, update-or-append).

- **Interaction and streaming helpers**
  - `ask` typed `interrupt()` and `emit`/`parse_event` custom stream events.

- **Production parity (sessions, observability, tools, MCP, knowledge, evals)**
  - `ChatAssistant`: opt-in `thread_mode="session"` (stable thread id, per-session
    lock, pending-question guard, prior `turn.state`/`turn.history`, `clear`/
    `aclear`), request redaction/filtering (`request_filter=`,
    `exclude_request_keys=`, `persist_context=False`), `reply_metadata_builder`,
    custom `emit` event preservation, awaited async outbox dispatchers and
    `outbox_drainer=`, hard `turn_timeout`/`RunBudget.max_seconds` deadlines,
    `ActiveRun` registry (`active_runs()`, `cancel_run()`, `shutdown()`) and
    `drain_in_flight_turns()`.
  - Web transport hooks: JSON chat endpoint (`ChatRoutes.chat`), distinct
    `message_field`/`chat_message_field`/`stream_message_field`,
    `sse_encoder` (`SseFrame` named/multi frames), `json_builder`,
    `history_projector`, `RequestContextMiddleware`, optional readiness router
    and `metrics=` mounting in `create_chat_app`.
  - Tool DI: injected parameters (`Inject`/`Depends`/`ResourceKey`/plain classes
    with `inject_plain_classes=True`) stay hidden from model schemas; sync/async
    provider cleanup; tool metadata properties (`title`/`group`/`keywords`/
    `when_to_use`/`mutating`/`requires_approval`/`schema_version`/
    `max_observation_chars`/`keep_recent_observations`); `use_resources(...)`
    and `resources=` on `TypedTool`/`ToolCatalog`/`ChatAssistant`. Added
    `ToolLoopMiddleware` for observation caps/folding/forced final answer.
  - Observability: dependency-free Prometheus `Metrics` (`counter`/`gauge`/
    `histogram` + dynamic `increment`/`observe`/`render`),
    `MetricsTracer`/`create_metrics_router`; `langtyped.logging`
    (`configure_logging`, `configure_app_logging` with JSON/Serilog levels,
    `get_logger`, request/turn correlation context, `JSONFormatter`,
    `ContextFilter`).
  - Tracing parity: `TraceLimits` enforcement (`max_spans`,
    `max_llm_calls_per_span`, `max_data_chars`, `trace_truncated`), background
    `Tracer` writer with `flush()`/`aclose()`, `CompositeTracer` fan-out hooks
    and observer delivery, `scope` metadata/filtering on stores and web routes,
    store retention/scan args, and reactifact-compatible `TraceColumn`
    aliases (`agent=`, `type=`, `direction="read"|"write"`, `scope="run"`) with
    typed `reads`/`writes` artifact extraction.
  - Generic MCP: `create_mcp_server` accepts tool sequences and/or assistants,
    preserves schemas, supports tool DI and `ToolError` mapping;
    `McpAuthMiddleware`/`McpPrincipal`/`current_mcp_*`/`bind_mcp_principal`
    generic Bearer auth; `MCPTraceConfig`/`build_mcp_trace_config`/`McpToolCall`/
    `mcp_columns`/`build_mcp_http_app` standalone tracing with redaction,
    bounded payloads, `McpToolCall` writes artifacts and JSON error
    classification.
  - Knowledge: `DocumentArchive` (`Sqlite`/`Postgres`/`InMemory`) +
    `ArchiveDocumentStore`, `KnowledgeBase(archive=...)`, `EmbeddingSpec` +
    `ProviderEmbedder` + `FileEmbeddingCache`, `QdrantIndex` (dense + BM25 +
    reconcile), `KnowledgeRefresher`/`KnowledgeResources` single-flight shared
    state.
  - Testing/evals: `ScenarioLab` (record/replay chat-model wrapping, resource/
    tool faults and stubs, tracing/tool-call capture, isolated errors,
    checkpoint-sharing multi-turn sessions), `@scenario`/`collect` registry,
    `mode_from_env`; dataset-eval compatibility API (`Example`, `Dataset`,
    `EvalInput`, `Feedback`, `Evaluator`, `aevaluate`/`evaluate_dataset`,
    `summary_pass_rate`/`summary_mean`, `from_metric`, `assert_eval`).
  - Production hardening sprint: async-native `KnowledgeBase.aingest`/
    `aingest_connector` (connector/embedder/index/archive awaited without sync
    fallback), concurrent `ProviderEmbedder` batches (`max_concurrency` for sync
    thread pool and async semaphore), `QdrantIndex` memory/SQLite sidecar state
    (metadata, listing fingerprints, sync jobs), ACL `principals=` filtering
    and server-side text-index keyword candidates with bounded fallback;
    `ScenarioLab` real tool stubs/faults on compiled `create_agent` ToolNodes
    and closure chat-model record/replay without a `ResourceRegistry`;
    `ChatAssistant` history retention (`session_history_limit`), pending HITL
    TTL/prune (`pending_ttl_seconds`, `prune_pending()`), unified
    cancel/timeout terminal event fields and `cancelled`/`timeout` trace
    statuses; FastMCP context/request metadata propagation
    (`current_mcp_context`, `current_mcp_request_info`, `bind_mcp_context`)
    and non-mutating HTTP app construction; enforced `TraceLimits`
    `max_refs_per_span`/`max_operations_per_span`/`max_decisions`; extended
    metrics for LLM tokens/cost/errors, tool errors, chat outcomes,
    budget/timeouts/cancellations, active runs and outbox drains/actions.
  - Production follow-up: `ScenarioLab` serializes concurrent runs per
    target/graph so in-place tool/model patches cannot race; `ChatAssistant`
    adds `history_compactor=`/`history_compact_threshold=`/`compact_history()`
    with atomic `replace_history` on in-memory and PostgreSQL session stores;
    `KnowledgeBase` adds ACL policy (`acl_principals`, `acl_required`,
    `acl_allow_public`, `principals=`), index-level ACL filtering across memory/
    SQLite/Qdrant/vector stores, optional ingest/search metrics, and
    `PostgresKnowledgeState` as a shared Qdrant sidecar state backend;
    `MCPTraceConfig` also traces `chat`/`answer`; trace stats/dashboard include
    `cancelled`/`timeout` statuses; cancellation/stateless-MCP limitations are
    documented explicitly. Additional hardening: async history compactors,
    built-in `SummaryHistoryCompactor`/`TokenBudgetHistoryCompactor`/
    `ModelSummaryCompactor` and token-budget triggers; transactional
    `PostgresKnowledgeState` mutations; ACL overfetch for legacy indexes;
    connector/retrieval metrics and dashboard summary counts; stateful MCP
    client-info E2E coverage; architecture guard tests enforce minimal core
    dependencies; the package root export surface is slimmed to core
    graph/DI/chat/tracing/testing APIs (domain APIs import from subpackages,
    middleware from `langtyped.tools.middleware`).
  - Docs EN/RU updated for all new public APIs.

- **Examples**
  - `examples/support` (flagship Northstar Support): parallel `TypedGraph`
    fan-out for order + traced `KnowledgeBase` policy retrieval, deterministic
    refund decisions with content-hashed `decision_hash` and stable
    `refund:<order_id>` key, decision-bound/TTL manager approvals with
    `stale`/`expired`/`rejected` states, idempotent outbox `RefundLedger`,
    `SupportAssistant` audit receipts (`/api/support/receipt/...`), guarded
    optional LLM reply polish (fact-token validation/fallback), custom trace
    columns, web console, CLI demo and `Scenario` gate; tests cover approval
    binding, ledger idempotency, guarded polish and FastAPI endpoints.
  - `examples/support_chat`: FastAPI support chat, typed refund workflow, HITL
    manager approval, `@assistant_state`, `typed_router`, provenance, trace
    dashboard.
  - `examples/devops`: product-shaped ops assistant with specialist routing,
    clarify/approval HITL, guardrails, roles, outbox memory, custom frontend,
    optional DeepSeek/OpenRouter via LangChain `ChatOpenAI` and `.env` loading,
    deterministic fallback and traced `llm` spans.
  - `examples/knowledge_rag`: RAG block + assistant (markdown/connector sync →
    chunks → LangChain embeddings → hybrid index → context/tool → retrieval +
    RAG evals + traces; LangChain `create_agent` + `kb.as_tool()` +
    `ChatAssistant` FastAPI SSE chat with citations, `/knowledge` and
    `/traces`).
  - `examples/langchain_agent`: LangChain `create_agent` wrapped in
    `typed_node`/`TypedGraph` with nested traces and record/replay.
  - `examples/migration_demo`, `examples/refund.py`, `examples/typed_node_traced.py`,
    `examples/eval_gate.py`, benchmarks.

- **Packaging, extras, docs and CI**
  - Optional extras: `web` (`fastapi`, `uvicorn`), `langchain`
    (`langchain>=1.0,<2` + `langchain-openai>=0.3`), `knowledge` (`httpx`),
    `knowledge-pdf` (`pypdf`), `knowledge-office` (`python-docx`, `openpyxl`,
    `python-pptx`), `knowledge-s3` (`boto3`), `knowledge-gcs`
    (`google-cloud-storage`), `knowledge-azure` (`azure-storage-blob`); dev
    extras include `pytest`, `ruff`, `mypy`, `httpx`, `python-dotenv`,
    `pytest-cov`.
  - MIT license, `py.typed`, Python 3.11–3.13 CI matrix, lockfile check,
    coverage (85% floor), core/full-extras wheel smoke checks, example smoke
    checks, tag-triggered PyPI trusted-publishing workflow, English/Russian
    documentation.
