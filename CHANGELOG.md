# Changelog

All notable changes to `fast_assistant` are documented here. The project follows
semantic versioning starting from `0.1.0`.

## [0.1.0] - 2026-12-18

First public release.

### Added

- **`typed_node`:** typed node signatures over native LangGraph `StateGraph`
  with explicit `Channel`/`Relate`, Pydantic boundary coercion, lists/reducers,
  optional inputs, raw-node escape hatches, `Command`/`Send` support.
- **`TypedGraph`:** thin graph-level composition facade for a shared state
  schema, resource registry, context schema, typed-node decorators, native
  edges/compile and outbox dispatcher routing; builds a normal
  `CompiledStateGraph`.
- **Typed conditional routers (`typed_router`):** `@TypedGraph.typed_router` /
  standalone `typed_router(state_schema=...)` compile conditional-edge path
  functions with the same typed inputs, Pydantic coercion, DI resources and
  context resolution as `typed_node`; return `str`, `Literal[...]` or str
  `Enum`; auto-build/validate `path_map` in `TypedGraph.add_conditional_edges`
  (raw path callables stay native); `TypedGraph.add_typed_conditional_edges`
  compiles an undecorated router with the graph's schema/resources/context;
  async routers supported; original function exposed as `router.fn`.
- **Dependency injection:** `ResourceRegistry` values/overrides, run/call
  scoped factories, `Injected`/`Depends`, `ResourceKey`, `context_schema`,
  per-run `resource_scope`, built-in `Runtime`/`RunnableConfig`/`StreamWriter`/
  `BaseStore`/`Outbox` injection and implicit traced-run scopes.
- **`assistant_state` decorator:** `@assistant_state(provenance_limit=40,
  provenance_reducer=..., outbox=True)` decorates a plain `TypedDict` and
  injects optional provenance/outbox channels with reducers while preserving
  fields, `total`, `Required`/`NotRequired`, class metadata; custom provenance
  reducers/bounds supported, outbox reducer stays framework-managed; used by
  the support/devops examples.
- **Provenance and audit:** opt-in `__fast_assistant_provenance__` records with
  deterministic content-addressed ids, `state_provenance`,
  `provenance_report` (canonical JSON/Markdown), `verify_provenance`,
  `bounded_provenance_reducer` and deterministic `state_hash`/
  `verify_state_hash`.
- **Canonical hashing:** sorted compact UTF-8 JSON, finite-number validation,
  Pydantic/dataclass/enum/datetime/bytes support, recursive
  `transient_fields`, key-collision rejection, domain-separated
  `content_hash`/`domain_hash`/`verify_domain_hash`.
- **Record/replay and reproducibility:** `RecordingChatModel`/
  `ReplayChatModel` (including tool binding, tool calls and usage metadata),
  `@typed_tool`/`TypedTool` (LangChain-compatible `StructuredTool` decorator
  with schema inference and `.recording(path)`/`.replaying(path)` helpers),
  `RecordingTool`/`ReplayTool` (FIFO and exceptions), `ReplayMiss`,
  `verify_run`/`averify_run`, and read-only `checkpoint_history`/
  `state_at_checkpoint` views.
- **Durable outbox:** `OutboxAction`/`outbox_reducer`/`Outbox` collector,
  atomic commit with `typed_node`/`Command`, deterministic dedupe, sync/async
  `drain_outbox[_sync]`, explicit `retry_failed`/`aretry_failed`, fail-loud
  error handling, `OutboxDrainReport`, `MissingDispatcherError` and typed
  `TypedGraph` dispatcher routing for at-least-once delivery.
- **Tracing and dashboard:** SQLite `TraceStore` (WAL, busy timeout),
  `Tracer`/`TracedGraph`, node/LLM/tool/retriever spans, manual `span()`,
  `TracedEmbeddings`/`TracedVectorStore`/`@traced`, redaction, pricing,
  bounded payloads, production trace dashboard/router with paginated/filterable
  `/api/traces` + aggregate stats, configurable `TraceColumn` custom columns
  (`columns=[...]`, `/api/columns`, column chooser, detail Fields card),
  sort/pagination, full-trace JSON export, review tags/notes (single + bulk),
  sessions view/delete, shareable `/traces/{id}` and `/sessions` pages,
  reactifact-style dark/light sidebar UI with sortable table, filter chips,
  bulk actions, tool counts/colored tool spans, quick span filters, hierarchical
  span tree with nested tools/LLM calls inside nodes, artifact input/output
  blocks, compact artifact previews with expand-to-modal JSON viewer,
  clickable execution chain, search and pretty-printed JSON
  payloads/fields, mount-prefix/reverse-proxy aware assets,
  threadpool store I/O, SSE with keepalive, optional HTTP Basic auth and
  security headers, plus OTLP/HTTP JSON export.
- **Knowledge / RAG block (`fast_assistant.knowledge`):** `Document`/
  `Section`/`DocumentMeta`/`RawDocument`/`Chunk`/`SearchHit` models,
  markdown/text/file ingestion, `SectionsChunker`/`AutoChunker`/`SizeChunker`,
  LangChain `Embeddings` providers directly or via `init_embedder`/
  `LangChainEmbedder` (plus offline `HashEmbedder`, `CachingEmbedder`),
  `MemoryIndex` and persistent `SqliteIndex` with idempotent upsert/reconcile/
  dimension checks, dense cosine + BM25 search, reciprocal rank fusion hybrid
  retrieval, filters/source scoping, `MMR`, `max_per_document`, sync `rerank`,
  `format_context`, `@typed_tool` via `as_tool`, retrieval metrics
  (`recall@k`/`precision@k`/MRR/nDCG@k/hit_rate + `evaluate_kb`), nested
  `retriever`/`embedding`/`index` traces, and the `examples/knowledge_rag`
  example.
- **Knowledge connectors:** `Connector`/`ListingConnector` protocols,
  `InMemoryConnector`, `FilesystemConnector`, `HttpConnector` (URLs/sitemap,
  ETag/Last-Modified), `GitLabConnector` (project/group tree, globs, optional
  last-commit dates), `ConfluenceConnector` (spaces/page ids incl. URL
  normalization, card/full modes, child pages), `S3Connector`, `GcsConnector`
  and `AzureBlobConnector` (client injection); `RetryPolicy` exponential
  backoff/`Retry-After` for HTTP and provider calls; `extract_document`/
  `html_to_document` (Markdown/text/CSV/XML/HTML/JSON plus optional PDF/DOCX/
  XLSX/PPTX via `knowledge-pdf`/`knowledge-office` extras);
  `KnowledgeBase.ingest_connector`/`aingest_connector` with listing-fingerprint
  incremental sync, deletion reconciliation, `deleted_documents`, per-document
  `on_error="skip"`, custom `extractor=`, metadata, source summaries and
  connector spans.
- **Knowledge reliability, retrieval and evaluation:** index metadata with
  embedder/chunker signature guards (`reset=True` to reindex),
  `SqliteEmbeddingCache`, `LangChainVectorStoreIndex` adapter for LangChain
  `VectorStore` providers (Qdrant/Chroma/PGVector/InMemory) with sidecar state
  and local BM25, `LangChainReranker` adapter, `evaluate_rag`/
  `evaluate_rag_async` end-to-end retrieval + LLM-judge faithfulness/answer
  relevance metrics, `RagCase`/`RagAnswer`, and `KnowledgeBase.sources()`.
- **Knowledge web UI and RAG assistant:** `create_knowledge_router` (status/
  search/sync/delete JSON API + `/knowledge` page with sources table, sync/
  delete actions and retrieval playground, optional Basic auth), optional
  `knowledge=` integration in `create_dashboard_app`; `ChatAssistant` now
  attaches LangChain tracer callbacks to graph runs; `examples/knowledge_rag`
  gains a LangChain `create_agent` + `kb.as_tool()` + `ChatAssistant` FastAPI
  SSE chat with citations (`python -m examples.knowledge_rag --web`).
- **ChatAssistant and FastAPI web layer (optional `web` extra):**
  `ChatAssistant` with structured `ChatEvent` streaming, sessions/history,
  `ask()` HITL clarify/approval resume, provenance/state hash, outbox draining
  and tracing; `create_chat_router`, `create_trace_router`,
  `create_dashboard_app`, `ChatRoutes`, `request_factory` (login/context),
  `serve_dashboard` CLI. FastAPI/uvicorn are lazy optional dependencies; the
  framework imposes no frontend.
- **Example applications:** FastAPI support chat (HITL manager approval,
  provenance, trace dashboard), product-shaped DevOps assistant (specialist
  routing, clarify/approval, guardrails, roles, outbox memory, own frontend,
  optional DeepSeek/OpenRouter LLM via LangChain `ChatOpenAI` with `.env`
  loading, deterministic fallback and traced `llm` spans), LangChain
  `create_agent` integration with nested traces and record/replay, and the RAG
  assistant web console (`examples/support_chat`, `examples/devops`,
  `examples/langchain_agent`, `examples/knowledge_rag`), plus existing
  refund/migration/eval demos.
- **Optional extras:** `web` (`fastapi`, `uvicorn`), `langchain`
  (`langchain>=1.0,<2` + `langchain-openai>=0.3` provider for `create_agent`,
  DevOps `ChatOpenAI` and knowledge/RAG embeddings), `knowledge` (`httpx` for
  GitLab/Confluence/HTTP connectors), `knowledge-pdf` (`pypdf`),
  `knowledge-office` (`python-docx`, `openpyxl`, `python-pptx`),
  `knowledge-s3` (`boto3`), `knowledge-gcs` (`google-cloud-storage`) and
  `knowledge-azure` (`azure-storage-blob`), dev `httpx`, `python-dotenv` and
  `pytest-cov`. CI runs coverage (85% floor), core/full-extras wheel smoke
  checks and example smoke checks; a tag-triggered PyPI publish workflow uses
  trusted publishing.
- **Evals and CI gates:** `EvalCase` JSON/JSONL loaders, deterministic metrics,
  `llm_judge` with `JudgeCache`/`JudgeBudget`, sync/async/parallel runners,
  JSON/HTML reports, `Gate`/`BaselineGate`/`compare_reports`, config-driven
  JSON/TOML runner and `fast_assistant-eval` CLI.
- **Interaction and streaming helpers:** `ask` typed `interrupt()` and
  `emit`/`parse_event` custom stream events.
- **Packaging, documentation and CI:** MIT license, `py.typed`, Python
  3.11–3.13 CI matrix, lockfile/build/wheel smoke checks, English and Russian
  documentation, examples, migration demo, eval config and benchmark.
