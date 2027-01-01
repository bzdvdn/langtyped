# Design and architecture

Version `0.1.0` (unreleased). Core dependencies: `langgraph>=1.0,<2` and `pydantic>=2.10`;
tracing core, evals and OTLP use only the standard library. Optional extras:
`web` (`fastapi`, `uvicorn`) for `ChatAssistant` routers and the FastAPI trace
dashboard; `langchain` for the `create_agent` example and embedding providers;
`knowledge` (`httpx`), `knowledge-pdf`/`knowledge-office` extractors plus
`knowledge-s3`/`knowledge-gcs`/`knowledge-azure` for remote source connectors;
`postgres` (`psycopg`, `langgraph-checkpoint-postgres`) for PostgreSQL tracing,
chat sessions and LangGraph checkpointers; `mcp` (`mcp`) for the optional
FastMCP adapter (`ChatAssistant.mcp()` / `TypedGraph.mcp()`).

## 1. Product boundary

**`langtyped` is a thin typed/operations layer for existing LangGraph graphs.**
The primary authoring unit is `typed_node`: it compiles a Python handler into a
normal LangGraph node without changing the state schema, edges, checkpointer,
`Command`/`Send`, `interrupt`, streaming or Studio/Server compatibility.

`TypedGraph` is an optional thin composition facade over a native `StateGraph`:
it owns shared schema/resources/context/dispatcher configuration and node
registration, but **no runtime**. It must not become an `App`-style runtime or
replacement graph engine.

## 2. `typed_node` and `TypedGraph`

- **Signature contracts.** Inputs are bound by explicit
  `Annotated[T, Channel("field")]`, parameter name, or unique model type.
  Ambiguity fails at node creation with `ContractError`, never silently routes
  to the wrong field. Pydantic coercion happens at the node boundary; missing
  inputs raise `MissingInputError`.
- **State semantics.** Single fields stay single, lists keep user reducers.
  Scalar fields require explicit channels. `Command`/`Send`/conditional edges/
  `interrupt`/raw nodes remain native escape hatches.
- **DI.** `ResourceRegistry` resolves overrides → static values → factories
  (`scope="run"|"call"`) → `Runtime.context` via `context_schema` → optional
  `None`. `Injected`/`Depends`, `ResourceKey`, and per-run `resource_scope`/
  `aresource_scope` cover explicit injection and lifecycle. FastAPI-style
  `Depends(provider)` resolves nested sync/async providers, caches per
  run/call scope, supports sync/async generator `yield` cleanup (reverse
  teardown) and provider/resource-key overrides; `TracedGraph` and
  `ChatAssistant` open implicit scopes when none is active.
- **`TypedGraph`.** Shared schema/registry/context + decorators
  `@tg.typed_node`/`@tg.node` (auto-adds the node to `builder`; `@tg.node`
  forwards native LangGraph options `metadata`/`retry_policy`/`timeout`/
  `error_handler`/`cache_policy`/`input_schema`/`destinations`) and
  `@tg.typed_router`/`@tg.router` (typed conditional-edge path with auto
  `path_map`/route validation from `Literal`/str `Enum`) + `tg.chain(...)`,
  native delegates `add_edge`, `add_conditional_edges`, `compile`,
  `contracts()`/`contracts_json()`, `chat()`, `fastapi()`, `mcp()`, `test_client()`.
  Outbox dispatchers are
  registered by `action.kind` with optional default; `dispatch`,
  `drain_outbox[_sync]`, `retry_failed` delegate to outbox helpers.
- **State composition.** `compose_state(base, *extensions)` and
  `agent_state(*extensions, base=, response_format=)` merge native TypedDict
  schemas with `StateExtension.fields()/StateFieldSpec` (plus pipeline
  `TypedDictExtension` for plugin TypedDicts) while preserving total/required
  metadata, reducers and `SkipJsonSchema` hidden channels. Duplicate identical
  fields are idempotent; differing definitions raise `ContractError`.
  `@assistant_state` is a wrapper over built-in `ProvenanceExtension`/
  `OutboxExtension`; `agent_state` composes on LangChain `AgentState` and is
  merged by `create_agent` with middleware state schemas.
- **Provenance opt-in.** `@assistant_state(provenance_limit=n)` on a
  `TypedDict` (or manually declaring
  `__langtyped_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]`)
  records deterministic content-addressed artifacts, edges (`derived_from` /
  `Relate("...")`), and `Command` updates. `state_provenance`,
  `provenance_report` (JSON/Markdown) and `verify_provenance` provide query,
  audit and verification; `bounded_provenance_reducer(n)` bounds the journal.
  Without provenance, `typed_node` skips all artifact-ref hashing. Internal
  channels carry `SkipJsonSchema` metadata so Studio/public JSON schemas hide
  them while state/checkpoints retain them for queries.
- **Sidecar provenance.** `@assistant_state(provenance="sidecar",
  provenance_store=store)` writes deterministic records `(id, node, inputs,
  outputs, parents)` to a `ProvenanceStore` (`SqliteProvenanceStore` in core,
  `PostgresProvenanceStore` in the `postgres` extra, selected by
  `open_provenance_store`) before returning the node update. State/checkpoints
  hold only `{"mode": "sidecar", "heads": [...]}`; the reducer replaces
  consumed parent heads, keeps parallel frontier heads and is retry-idempotent.
  Queries/reports/verification transparently load reachable records; orphan
  pre-commit records are never referenced by committed state.

## 3. Hashing, replay and outbox

- **Canonical hashing (`langtyped.hashing`).** Sorted compact UTF-8 JSON,
  finite numbers only (`CanonicalizationError` for NaN/Infinity), deterministic
  sets, recursive Pydantic/dataclass/enum/datetime/bytes handling, explicit
  `transient_fields` exclusion, mapping key collision rejection.
  `content_hash(value, domain=...)`, `domain_hash`, constant-time
  `verify_domain_hash`.
- **State fingerprints.** `state_hash`/`verify_state_hash` hash declared
  business fields only by default (`include_provenance=False`,
  `include_outbox=False`), keeping replay/chat fingerprints stable across audit
  settings, draining and compaction. `audit_hash` (or explicit flags) includes
  normalized, sorted provenance/outbox records (or the compact sidecar heads
  ledger) while ignoring volatile task/checkpoint/trace ids and timestamps.
  `CheckpointView.state_hash` is lazy and cached so listing checkpoint history
  does not hash every snapshot eagerly.
- **Record/replay.** `RecordingChatModel`/`ReplayChatModel` are
  `BaseChatModel` wrappers injected via `ResourceRegistry`; calls are keyed by
  model label, messages, stop and bound kwargs (`bind_tools`, temperature,
  structured output), responses preserve content/tool_calls/usage_metadata;
  divergence raises `ReplayMiss`. `RecordingTool`/`ReplayTool` key by
  `(tool, input)`, FIFO replay repeated calls, replay exceptions and raise
  `ReplayMiss` on mismatch. `verify_run`/`averify_run` compare `state_hash`
  across repeats; `checkpoint_history`/`state_at_checkpoint` read LangGraph
  checkpoints without executing nodes.
- **Outbox.** `OutboxAction` (`id`, `kind`, `key`, canonical `payload`,
  `status`, `attempts`, `error`) lives in an opt-in
  `__langtyped_outbox__: Annotated[list[OutboxAction], outbox_reducer]`
  channel (added automatically by `@assistant_state(outbox=True)`). `id` is
  content-derived from `(kind, key)`. `Outbox.act/enqueue` collect
  intents inside `typed_node`; actions commit atomically with the node result
  and are discarded on exception/`interrupt()`. `dispatched` is terminal;
  `failed` is reset only by explicit retry. `drain_outbox[_sync]` dispatches
  committed pending actions in creation order with sync/async dispatchers,
  persists status via `update_state`/`aupdate_state`, marks failures and
  re-raises fail-loud. `MissingDispatcherError` covers unregistered kinds.
  Delivery is at-least-once; external idempotency on `action.key`, retry/backoff
  policy and periodic drain belong to the application. `outbox_limit=N`
  (`bounded_outbox_reducer`) keeps pending/failed plus the newest `N` dispatched
  tombstones with stripped payloads; `compact_outbox`/`acompact_outbox` rewrite
  committed state via LangGraph `Overwrite` to trim old dispatched entries.

## 4. Modules

```
src/langtyped/
  annotations.py       Inject/Injected/Depends/Channel/Relate/ResourceKey
  errors.py            ContractError, Missing*Error, GateFailure,
                       JudgeBudgetExceeded, MissingDispatcherError
  hashing.py           canonical JSON, content/domain hashes, transient fields
  injection/           registry, factories, per-run scope, context lookup
  state/               channels/reducers, provenance graph/report,
                       provenance_store.py / provenance_postgres.py sidecar
                       stores; compose.py: StateExtension/StateFieldSpec/
                       TypedDictExtension/compose_state; extensions.py:
                       ProvenanceExtension/OutboxExtension + provenance/outbox
                       factories; agent.py: agent_state over LangChain AgentState;
                       schema.py: @assistant_state TypedDict decorator
  graph/
    typed_graph.py     TypedGraph composition facade
    typed_node.py      thin public typed_node facade + query re-exports
    router.py          typed_router / build_typed_router conditional-edge path
    compiler.py        handler contract -> validated NodePlan
    wrapper.py         sync/async LangGraph node runtime wrapper
    signature.py       parameter/return signature analysis
    schema.py          state schema fields, binding and coercion
    provenance_records.py / provenance_query.py / provenance_normalize.py
    state_hash.py      deterministic state fingerprints
    node.py            compatibility facade for internal imports
  replay/              models.py, tools.py, verify.py, checkpoints.py, common.py
  outbox/              model.py, state.py, dispatch.py
  chat/                assistant.py: ChatAssistant (incl. from_typed_graph/from_agent),
                       ChatEvent, ChatTurn, HITL/sessions
                       session.py: ChatSessionStore, InMemory/Postgres session stores
  web/                 lazy FastAPI boundary (optional ``web`` extra):
                       integration.py: LangtypedIntegration/compose_lifespan;
                       contracts.py: standalone contracts router; _render.py:
                       shared template rendering/base-path helpers;
                       common.py (ChatRoutes/models/security headers), chat.py
                       (create_chat_router), chat_app.py (create_chat_app), trace.py (create_trace_router,
                       create_dashboard_app), knowledge.py (create_knowledge_router),
                       templates/ (traces/contracts/sessions/hitl/knowledge pages, traces.css)
  budgets.py           RunBudget, BudgetGuard callback/cost/token/call limits
  cli.py               `langtyped dev` / `langtyped contracts` CLI
  testing/             Scenario runner, faulty model/tool helpers,
                       client.py: GraphTestClient (invoke/stream/resume/history)
  postgres.py          postgres_checkpointer/apostgres_checkpointer + re-exports
  _extras.py           optional dependency guard with install hint
  interaction.py       ask(...) typed interrupt
  streaming.py         emit / parse_event
  tools/               typed_tool.py: @typed_tool/@tool -> TypedTool (LangChain StructuredTool + record/replay)
                       catalog.py: ToolCatalog/DeferredToolGroup/ToolFilter lazy tools, search/load/invoke
                       middleware.py: LangChain AgentMiddleware refreshing visible catalog tools
  mcp/                 lazy MCP boundary (optional ``mcp`` extra): server.py:
                       create_mcp_server -> FastMCP with chat/answer tools and
                       langtyped://contracts resource; ChatAssistant.mcp()/TypedGraph.mcp()
  tracing/
    columns.py         TraceColumn: configurable trace/span field columns
    store.py           SQLite TraceStore + open_trace_store (path/Postgres DSN)
    postgres.py        PostgresTraceStore (JSONB, search, tags, sessions, stats)
    tracer.py          Tracer, ActiveTrace, SpanHandle, span()
    graph_proxy.py     TracedGraph, trace_graph, implicit run scope
    callbacks.py       LangChain callbacks -> llm/tool/retriever spans
    callback_payloads.py  callback payload extraction helpers
    integrations.py    TracedEmbeddings, TracedVectorStore/Index, @traced
    redact.py          secret redactor
    pricing.py         ModelPrice/Pricing, cost_usd
    otlp.py            OTLP/HTTP JSON export
    dashboard.py       CLI entry point delegating to the FastAPI dashboard
  knowledge/
    models.py          Document/DocumentMeta/RawDocument/Section/Chunk/SearchHit/IngestReport/SyncJob
    chunk.py           SectionsChunker/AutoChunker/SizeChunker
    extract.py         extract_document/html_to_document (markdown/text/html/json/pdf/docx/xlsx/pptx)
    connectors/        Connector/ListingConnector protocols + filesystem/http/memory/
                       gitlab/confluence/s3/gcs/azure connectors
    embed.py           LangChain Embeddings providers + Hash/Caching/Sqlite cache adapters
    index.py           MemoryIndex/SqliteIndex (cosine + BM25, reconcile, metadata, listing fps)
    vectorstore.py     LangChainVectorStoreIndex adapter (Qdrant/Chroma/PGVector/...)
    retrieval.py       cosine, RRF hybrid fusion, MMR, max-per-document
    base.py            KnowledgeBase ingest/ingest_connector/search, sources, format_context, as_tool
    eval.py            retrieval metrics + evaluate_kb + evaluate_rag (LLM judge)
  evals/
    cases.py           EvalCase, JSON/JSONL loaders
    metrics.py         exact_match/contains/regex/numeric_tolerance
    judge.py           llm_judge, JudgeCache, JudgeBudget
    report.py          CaseResult, EvalReport, JSON/HTML persistence
    report_html.py     HTML report rendering
    gate.py            Gate, GateResult, check_gate
    runner.py          evaluate/evaluate_async/evaluate_graph*
    baseline.py        compare_reports, ReportDiff, BaselineGate
    trace_cases.py     trace_to_case / load_trace_case trace->eval conversion
    config.py          JSON/TOML config runner (`module:attr` refs)
    cli.py             langtyped-eval run/gate/diff/show
```

Dependency direction: `typed_node`/`TypedGraph` → state/injection/outbox →
tracing helpers; `replay` uses graph state_hash and hashing; outbox model is
independent of graph wrappers; tracing/evals share only serialization/errors.
No module in `state/`, `injection/` or `hashing.py` imports the graph wrappers.

## 5. Tracing and evals

- `TraceStore` is SQLite WAL with 30s busy timeout and idempotent `close()`.
  `Tracer` records root traces, durations/status/error, and `span()` child
  spans; `TracedGraph` wraps any graph/Runnable `invoke/ainvoke/stream/astream`
  and attaches LangChain callbacks preserving existing ones.
- `TracerCallbackHandler` creates `llm`/`tool`/`retriever` spans (model,
  messages, output, token usage, cost, source metadata). Embeddings/vector
  stores/custom calls have `TracedEmbeddings`, `TracedVectorStore`/`TracedIndex`,
  `@traced`, or manual `span()`.
- Redaction and payload truncation (`Redactor`, `max_payload_chars`) are
  applied before persistence; pricing adds `cost_usd` for llm/embedding spans.
- Web layer: `ChatAssistant` is transport-independent (sessions, structured
  `ChatEvent` streaming, HITL resume, traces, provenance, outbox draining).
  `langtyped.web` imports FastAPI lazily and provides pluggable routers:
  `create_chat_router` (SSE `/api/chat`, `/api/answer`, history, health) and
  `create_trace_router` (`/api/traces` paginated query/stats, export, review
  tags, sessions, `/api/prune`, SSE `/api/events`, `/traces` + `/sessions` UI,
  optional HTTP Basic auth, mount-prefix/reverse-proxy aware links) and
  `create_knowledge_router` (`/api/knowledge/status|search|sync|jobs`,
  `DELETE /api/knowledge/sources/{id}`, `/knowledge` page). Examples compose
  FastAPI + `StaticFiles` with their own frontends; the framework owns no
  frontend. `create_dashboard_app` is the standalone/CLI wrapper and accepts an
  optional `knowledge=kb` router.
- MCP adapter: `langtyped.mcp` imports the `mcp` SDK lazily inside
  `create_mcp_server`. It exposes `ChatAssistant` as FastMCP `chat`/`answer`
  tools (HITL via `thread_id` + `Command(resume=...)`) and, when backed by a
  `TypedGraph`, `langtyped://contracts` as a read-only resource. It is a
  transport beside HTTP routers, not a new runtime.
- OTLP export builds `ExportTraceServiceRequest` JSON with resource/service
  attributes, parent span links, GenAI model/token attributes, status and cost;
  `export_otlp` POSTs with configurable timeout/headers and closes a store it
  created itself.
- Evals: `evaluate*`, deterministic metrics, `llm_judge` with cache/budget,
  JSON/HTML reports, `Gate` and `BaselineGate`, config-driven CLI. Eval configs
  resolve `module:attr` references: treat them as trusted code.

## 6. Limits and non-goals

- No own graph runtime/checkpointer/streaming/LLM/tool abstraction; no hosted
  SaaS, background queue/scheduler or asynchronous knowledge sync worker.
- Record/replay covers LangChain model/tool calls only; arbitrary network/DB
  side effects and parallel reducer ordering are application responsibilities.
- Outbox is at-least-once with external idempotency keys; runtime cannot make
  external I/O exactly-once.
- Inline provenance grows with node count; use
  `bounded_provenance_reducer(n)` or `provenance="sidecar"` for long-running
  graphs and HITL threads. Sidecar retention (`prune`) must outlive active
  checkpoints/threads that reference its record heads.
- Redaction is best-effort; never intentionally trace credentials. The trace
  router has no auth by default (optional HTTP Basic auth); keep it local or
  behind an authenticated proxy. Replay JSONL files and checkpoints are trusted
  local data.
- `Changelog` starts at `0.1.0`; API stabilizes only after real-world use.
