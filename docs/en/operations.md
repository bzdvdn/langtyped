# Operations: tracing, dashboard, evals and security

## 1. Local-first tracing

`TraceStore` is a SQLite-backed store (WAL mode, 30s busy timeout). Use
`:memory:` for tests or a file for durable local traces.

```python
from langtyped import Tracer, TraceStore
from langtyped.tracing import trace_graph

store = TraceStore("langtyped_traces.db")
tracer = Tracer(store)                  # redaction on by default
traced = trace_graph(graph, tracer=tracer, name="qa")
result = traced.invoke(
    {"question": {"text": "hi"}},
    config={"configurable": {"thread_id": "t1"}},
)
```

`TracedGraph` proxies `invoke`, `ainvoke`, `stream`, `astream` (and delegates
all other attributes to the compiled graph). It records root trace status,
thread/run ids, payload previews, durations, errors and a per-run resource
scope. It preserves existing callbacks passed in `config`.

### Spans

- **`node`** spans are emitted automatically by `typed_node`.
- **LangChain callbacks** automatically record `llm` spans (model, messages
  preview, output, token usage, optional cost, errors), `tool` spans
  (name/input/output/errors) and `retriever` spans (query, document count,
  source/metadata bounded previews).
- **Manual spans** for anything else:

  ```python
  from langtyped import span

  with span("my-step", kind="tool", input={"query": "q"}) as handle:
      value = do_work()
      handle.set_output(value)
  ```

- **Integrations**:
  - `TracedEmbeddings(embedder, model=..., token_counter=...)` wraps
    `embed_documents`/`embed_query` (and async variants) with `embedding`
    spans recording only counts, dimensions and bounded previews — never raw
    vectors. Optional `token_counter` adds token usage so `Pricing` can compute
    `cost_usd`.
  - `TracedVectorStore(store, name=..., kind="index", collection=...)` (alias
    `TracedIndex`) wraps `add_documents`, `delete`, `similarity_search`,
    `similarity_search_with_score` with `index` spans; other attributes are
    delegated to the wrapped store.
  - `@traced(kind="index", name="rebuild")` wraps any sync/async function in a
    span. Optional `input_selector`, `output_selector` and callable/static
    `metadata` shape the span without changing the call:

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

    Selectors receive the original `*args, **kwargs`, run only while a trace is
    active (outside a trace the function is called directly), and selector
    errors are logged and fall back to defaults so telemetry never breaks the
    business call.
  - `traced_resource(target, label="orders", calls={"lookup": TraceCall(...)})`
    returns a typed opt-in proxy that traces only the configured bound methods
    and delegates everything else unchanged. Use it at service wiring instead
    of embedding `span(...)` in adapters; it does not auto-wrap DI resources.
  - `collect_tool_runs()` opens a context-scoped `ToolRunLog` and
    `current_tool_runs()` returns its `ToolRun` records (`name`/`tool`, `ok`,
    `status`, `duration_ms`, `input`/`output`/`error`, `trace_id`, `span_id`,
    `step`, `metadata`). Records are collected from LangChain callback tool
    spans, `@traced(kind="tool")` and manual `span(..., kind="tool")` calls;
    `ChatAssistant` includes `tool_runs` in terminal `ChatEvent.data`.

### Redaction, pricing, payload limits

- `Tracer(store, redactor=True)` redacts mapping keys matching common secret
  names and text values matching OpenAI/Anthropic-style keys, AWS ids, GitHub
  tokens, Bearer tokens and JWTs. Pass `redactor=False` or a custom `Redactor`.
  Redaction is best-effort and cannot detect arbitrary opaque secrets.
- `Tracer(store, pricing=Pricing({"gpt-4o-mini": ModelPrice(0.15, 0.60)}))`
  adds `metadata.cost_usd` to `llm` and `embedding` spans from token usage.
  `Pricing.default()` contains a small illustrative price table.
- `max_payload_chars` bounds stored JSON payloads; oversized values are stored
  as `{"__langtyped_truncated__": true, "original_chars": ..., "preview": ...}`.

## 2. Dashboard (FastAPI, optional `web` extra)

The dashboard is a FastAPI app/router; install `pip install 'langtyped[web]'`
(`fastapi`, `uvicorn`). Mount the trace router into your own app:

```python
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from langtyped.web import create_chat_router, create_trace_router

app = FastAPI(title="Support")
app.include_router(create_chat_router(assistant, request_factory=...))
app.include_router(create_trace_router(assistant.store))
app.mount("/", StaticFiles(directory="web", html=True), name="web")
```

Standalone dashboard:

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

Contracts & dev CLI:

```bash
langtyped contracts app:tg --json
langtyped dev app:tg --port 8000 --reload
langtyped demo --web                 # offline chat UI + traces + contracts
langtyped check app:tg --scenarios app.scenarios --evals evals/qa.json
```

`langtyped check` runs contracts validation, `Scenario` suites and eval configs
(JSON/TOML) as one CI gate (`--overall 0.8` sets the minimum pass rate), prints
a human summary or `--json`, and exits non-zero on failure.

`langtyped dev` serves `/contracts/` (state schema, typed nodes/edges/DI),
`/traces`, `/sessions` and `/hitl`, and redirects `/` to `/contracts/` for a
`TypedGraph`; pass an ASGI/FastAPI app to serve it directly.

Trace-to-eval CLI:

```bash
langtyped-eval case-from-trace --db langtyped_traces.db --trace-id "$ID" \
  --out evals/cases.json --case-id refund-golden --tag regression
```

It converts a saved trace into an `EvalCase` (or updates an existing dataset).

Routes:

- UI: `/traces` (list/filter/sort), `/traces/{id}` (shareable deep link),
  `/sessions` (sessions grouped from trace `session_id`/`thread_id`),
  `/contracts/` (graph schema/contracts from `contracts=` or
  `assistant.typed_graph`), `/hitl` (read-only debug/API view, not promoted in
  top-level navigation). `create_chat_app` serves a built-in minimal chat UI at
  `/` when no `static_dir` is provided.
  The trace detail `Work` tree renders typed I/O chips (`on … → out …`) and
  `step` badges: `typed_node` records input/output type names and
  `input_fields` from annotations in span metadata, nested LLM/tool spans
  inherit `step`, and manual `span()` calls fall back to runtime Pydantic/enum
  type names. Traces recorded before this metadata existed still render with
  step names and payloads. Typed node spans also record runtime `reads`/`writes`
  artifact metadata; the detail `Artifact flow` card lists each state artifact
  with its producers/consumers and clickable span jumps (and `artifact_flow` is
  included in `GET /api/traces/{id}`). A `timeline` button in the `Work` header
  toggles an optional duration waterfall (hidden by default) without changing
  the simple full-width card layout.
- Read API: `GET /api/traces` returns
  `{items, total, limit, offset, next_cursor, stats}` with `q`, `status`,
  `name`, `kind`, `tag`, `thread_id`, `session_id`, `sort` (`started_at`,
  `finished_at`, `duration_ms`, `name`, `status`, `span_count`), `order`,
  `limit` (≤ 500), `offset`, and keyset `cursor` (pass `next_cursor` to fetch
  the next page). Search `q` uses SQLite FTS5 or Postgres `tsvector` indexes
  (fallback `LIKE` when FTS is unavailable). `stats` aggregates matching
  traces/spans: status counts, duration/avg, spans, LLM/tool spans, tokens and
  `cost_usd`. `GET /api/traces/{id}?span_limit=&span_offset=` pages spans
  (default 500, max 5000) and returns `span_total`; `GET /api/traces/export`
  downloads filtered full traces (capped by `export_limit`, default 500) as
  JSON. `GET /api/traces/compare?ids=a,b` returns 2–4 full traces side by side.
  `GET /api/facets` returns status/kind/tag counts; `GET/POST
  /api/saved-views` and `DELETE /api/saved-views/{id}` persist named filter
  views (`{items, total}` / saved view body).
- Review annotations: `GET/POST /api/traces/{id}/tags` and
  `DELETE /api/traces/{id}/tags/{tag}` persist review tags + notes in SQLite
  (cascade with trace deletion); `POST /api/traces/tags` and
  `POST /api/traces/tags/remove` apply/remove tags in bulk; `GET /api/tags` is
  the vocabulary.
- Sessions: `GET /api/sessions` (search + pagination) and
  `DELETE /api/sessions/{session_id}` (deletes all session traces).
- Contracts: `GET /api/contracts` returns `{available, name, fields,
  input_schema, output_schema, types, nodes, edges, branches, resources,
  provenance, outbox}` from the connected `TypedGraph`. `types` maps type names
  to `{name, kind, module, fields, schema, values?, error?}` for Pydantic
  models, `TypedDict`, dataclasses and enums (including nested types and
  default/required/description metadata). The `/contracts/` page opens a type
  inspector (`Fields` / `JSON Schema` / `Used by`) when a type chip is clicked.
- HITL: `GET /api/hitl?session_id=` returns pending questions
  (`{items, total, available}`) from the connected `ChatAssistant`. Approvals
  and clarifications are handled inline in the chat UI, `ChatAssistant` events
  and traces; the standalone `/hitl` page remains available as a read-only
  debug/integration view, and is intentionally not promoted in the top-level
  navigation. Pass `assistant=assistant` to `create_trace_router` (or use
  `create_chat_app`, which wires it automatically).
- Mutations/live: `DELETE /api/traces/{id}`, `POST /api/prune` (age/keep-last),
  `GET /api/events` (SSE change feed with periodic keepalive comments),
  `/health` (standalone app).

`serve_dashboard(..., timeout_graceful_shutdown=3)` and the
`langtyped-dashboard` CLI (default 3s, `--timeout-graceful-shutdown`) bound
shutdown when a browser keeps an SSE `/api/events` or streaming chat connection
open, so Ctrl+C exits promptly instead of waiting forever.

`create_trace_router(..., username=..., password=...)` enables HTTP Basic auth
for every endpoint/UI page/annotation mutation. `prefix=` mounts the router
under your own path; UI links also follow an outer `include_router(prefix=...)`
or ASGI `root_path` for reverse proxies. Store calls run in the threadpool so
SQLite I/O does not block the async event loop. `install_security_headers(app)`
in `langtyped.web.common` adds `nosniff`, frame-deny, referrer and CSP headers.
The dashboard UI uses the reactifact-style dark/light design system: sidebar
shell with Traces/Sessions/Knowledge, toolbar pills and filter chips, sortable trace
table with row selection/bulk tagging, dedicated trace detail page with
review annotations and span search/kind/error/slow filters. Tool spans are
first-class in the UI: list counts (`tools` column / stats), detail `Work`
summary, colored `TOOL` span pills and quick filters; payloads and JSON-string
outputs are pretty-printed. Detail pages also show an `Execution chain` card
(trace → nodes → nested tools/LLM calls, clickable to jump to a span) and a
hierarchical span tree built from span `parent_id`: expanding a node reveals
the artifacts it received (`Received artifacts`), what it produced
(`Produced artifact`), its metadata, and nested tool/LLM child spans; tool
cards show `Tool args` / `Tool result`; filtering by kind/query keeps matching
spans and their ancestor chain visible. Expanded cards show compact artifact
previews (truncated with gradient) with an `expand` action; clicking previews
or `expand` opens the full pretty-printed payload in a modal (copy + Esc/click-
outside close), keeping large inputs/outputs out of the way.

### Configured trace columns (`TraceColumn`)

Add project-specific table/detail columns, similar to reactifact's
`TraceColumn`:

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

- `field` is a dotted path into trace/span `input` / `output` / `metadata`
  (empty = whole payload; numeric list segments index directly, non-numeric
  list steps take the first element; JSON-string payloads are parsed).
- `span=` filters by span/node name (reactifact `agent=` equivalent);
  `kind=` filters by span kind (`node`, `llm`, `tool`, `retriever`,
  `embedding`, `index`, reactifact artifact-type analogue).
- `direction` is `input` / `output` / `metadata` / `any` (output → input →
  metadata); `index` selects among matching spans/traces (`-1` latest, `0`
  first); `scope="session"` reads chronologically across all traces of the
  session (`scope="run"` is accepted as an alias for `"trace"`).
- Missing values yield `default` (`—`). `GET /api/columns` exposes configured
  labels, list `items[].fields` and `GET /api/traces/{id}` `fields` /
  export `items[].fields` carry resolved values. The list UI adds a column
  chooser (persisted in localStorage) and the detail page adds a `Fields` card
  that pretty-prints JSON values.
Optional startup retention (`prune_days`, `keep_last`) is applied by
`create_dashboard_app`/the CLI.

### Knowledge dashboard (`/knowledge`)

When using the `knowledge` block, mount the knowledge router next to the trace
router (same optional HTTP Basic auth and prefix support):

```python
from langtyped.web import create_dashboard_app, create_knowledge_router

app.include_router(
    create_knowledge_router(
        kb,
        connectors={"handbook": gitlab_connector, "wiki": confluence_connector},
        sync={"local": sync_local_docs},   # sync or async handler
        username="admin",
        password="secret",
    )
)
# or include both routers in the standalone dashboard:
app = create_dashboard_app(
    "traces.db",
    knowledge=kb,
    knowledge_connectors={"handbook": gitlab_connector},
    knowledge_sync={"local": sync_local_docs},
)
```

- `GET /api/knowledge/status` — sources, document/chunk/listing counts, last
  ingest report/time, embedder/chunker/index metadata.
- `GET /api/knowledge/search?q=&top_k=&source_id=&hybrid=` — hits, scores,
  metadata and formatted `format_context` output.
- `POST /api/knowledge/sync` with `{"source_id": "handbook"}` (or `{}` for all
  configured handlers) — runs connector sync (`ingest_connector`) or a sync
  handler and records success/error entries in the job ledger.
- `GET /api/knowledge/jobs?source_id=&limit=` — recent `SyncJob` history
  (connector/sync handler, status, counts, duration, error).
- `DELETE /api/knowledge/sources/{source_id}` — delete a source and its chunks.
- `GET /knowledge` — sources table with sync/delete actions, sync job history,
  stats tiles and a retrieval playground.

`create_dashboard_app(..., knowledge=None)` redirects `/knowledge` to `/traces`.

**Security boundary:** without `username`/`password` the trace and knowledge
routers have no authentication. They bind to `127.0.0.1` in the standalone CLI;
protect them with Basic auth or an authenticated reverse proxy before exposing
trace payloads or knowledge sync/delete endpoints. Connector tokens are passed
in request headers from application configuration and are never placed in
traces/metadata; still keep them in environment/secrets, not source files.

### PostgreSQL backend (`postgres` extra)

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

- `PostgresTraceStore` implements the same `TraceStore` contract (JSONB
  payloads, sessions, tags, stats, `TraceColumn` fields, prune) and works with
  `Tracer`, `create_trace_router` and `create_dashboard_app`; `trace_store=`/
  `Tracer(store=)` also accept a `postgresql://` DSN directly.
- `PostgresSessionStore` persists chat history and pending HITL questions; a
  new process can resume `answer(thread_id)` and `history(session_id)`.
- `postgres_checkpointer(dsn)` / `apostgres_checkpointer(dsn)` wrap the
  official LangGraph `PostgresSaver`/`AsyncPostgresSaver` (running `setup()` by
  default). Use `AsyncPostgresSaver` for `ChatAssistant` async streams.
- Tables default to public schema with `langtyped_` prefix; pass
  `schema="langtyped", table_prefix=""` for a dedicated schema. Keep DSN
  credentials in environment/secrets and restrict DB permissions.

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
    trace_id=None,          # optional single trace filter
    limit=1000,
    headers={"Authorization": "Bearer ..."},
    timeout=5.0,
    service_name="support-agent",
)
```

`build_otlp_payload` emits `ExportTraceServiceRequest` JSON with resource
attributes, root/child spans, parent links, GenAI model/token attributes,
status and cost. `export_otlp` POSTs it; if given a path it creates and closes
its own `TraceStore`. Use TLS and a trusted endpoint.

## 4. Evals and CI gates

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

### Datasets and metrics

- `EvalCase` has `id`, `input`, `expected`, `metadata`, `tags`;
  `load_cases` reads JSON array / `{"cases": [...]}` / JSONL; `save_cases`
  writes JSON/JSONL.
- Deterministic metrics: `exact_match`, `contains`, `regex`,
  `numeric_tolerance`; custom callables return `MetricResult`, `bool` or a
  number (and may be async in async runners).
- `llm_judge(model, rubric=..., threshold=..., prompt_builder=..., parser=...,
  cache=JudgeCache(...), budget=JudgeBudget(max_calls=..., max_chars=...))`:
  - accepts callable, sync/async `invoke`/`ainvoke` LangChain models;
  - parses JSON verdict `{"score": 0..1, "passed": bool, "reason": ...}` with
    tolerant code-fence/text fallback;
  - cache hits skip model calls and budget; budget raises
    `JudgeBudgetExceeded`.
- Runners: `evaluate` (thread pool via `max_workers`), `evaluate_async`
  (`max_concurrency` semaphore), `evaluate_graph`, `evaluate_graph_async`.
  Case exceptions are captured as `CaseResult.error` and reported; other cases
  continue.
- Reports: `EvalReport` with summary/metric scores, JSON (`save`/`load_report`)
  and self-contained HTML (`to_html`/`save_html`); `CaseResult` includes
  duration, trace id and error.
- Baseline gates: `compare_reports(baseline, current)` produces `ReportDiff`
  (regressions/improvements/new/removed/metric deltas);
  `BaselineGate(max_regressions, max_pass_rate_drop, max_metric_drops,
  fail_on_removed_cases).check(...)` returns `GateResult`.

### Config-driven CLI

```bash
langtyped-eval run config.json [more.json ...] --jobs 4 [--json]
langtyped-eval gate report.json --min-pass-rate 1 --min-score exact_match=1 \
  --max-errors 0 --json
langtyped-eval diff baseline.json current.json --max-regressions 0 \
  --max-metric-drop exact_match=0.05
langtyped-eval show report.json --html
# module form
python -m langtyped.evals run examples/eval_config.json
```

JSON/TOML config keys: `target` (`module:attr` graph/callable), `cases` (path or
inline list), `extract`/`output`, `metrics`, `mode` (`sync`/`async`),
`max_concurrency`, `tracer`, `name`, `report`, `gate`, `baseline`
(path or inline report), `baseline_gate`. Exit codes: `0` pass, `1` gate/report
failure, `2` usage/config error.

**Trust boundary:** configs import `module:attribute` references via
`importlib`. Treat config files and referenced modules as trusted code; do not
run untrusted eval configs in privileged CI.

## 5. Production notes

- Supported Python versions: 3.11, 3.12, 3.13; core deps only `langgraph` and
  `pydantic`.
- `TraceStore` uses SQLite WAL and busy timeouts; still apply filesystem
  permissions and retention (`prune_days`/`keep_last`). `close()` is idempotent.
- Never put credentials into traced payloads intentionally. Redaction is a
  safety net, not a guarantee for opaque data.
- Replay files and checkpoints are trusted local data; validate them if they
  cross trust boundaries.
- Outbox delivery is at-least-once, not exactly-once; idempotency keys are
  mandatory for real external effects.
- Knowledge SQLite indexes/embedding caches and connector credentials are local
  state/secrets: apply filesystem permissions, rotate tokens, and use
  `reset=True`/separate indexes when changing embedder/chunker configuration.
- Model/tool replay covers LangChain calls only; arbitrary node side effects and
  parallel reducer ordering remain the application's responsibility.

See also `../../SECURITY.md` in the repository root.

## 6. Production logging, metrics and tracing limits

- `configure_app_logging(level="INFO", json=True, service=..., environment=...,
  version=..., stream=...)` installs one root handler (JSON Serilog-style
  levels or human format), routes `langtyped`/`uvicorn` loggers to it and is
  idempotent; `off`/`none`/empty leaves logging untouched. Use
  `bind_request_fields(...)`/`bind(...)` or
  `langtyped.web.RequestContextMiddleware` to attach `request_id`, `trace_id`,
  `uid`, user-agent/client version to every record.
- `Metrics` + `MetricsTracer` + `CompositeTracer` produce Prometheus counters/
  histograms (`langtyped_traces_total`, `langtyped_spans_total`,
  `langtyped_tool_calls_total`, `langtyped_llm_calls_total`,
  `langtyped_llm_tokens_total`, `langtyped_llm_cost_total`,
  `langtyped_llm_errors_total`, `langtyped_tool_errors_total`, durations and
  custom metrics); `ChatAssistant` also exports `langtyped_active_runs`,
  `chat_turns_total`, `budget_exceeded_total`, `chat_timeouts_total`,
  `chat_cancellations_total`, `outbox_drains_total` and `outbox_actions_total`.
  `create_metrics_router(metrics)` serves `/metrics`. `create_chat_app(...,
  metrics=metrics)` mounts it, and readiness is available at `/api/ready`
  (active-run count, never user data).
- `TraceLimits` caps spans/LLM calls/payload characters plus per-span
  `reads`/`writes` refs, `operations` and `decisions` lists (setting
  `metadata.trace_truncated`); `Tracer(background=True)` buffers writes on a
  worker thread — always call `tracer.flush()` / `await tracer.aclose()` on
  shutdown (lifespans should flush tracers before closing the store). Trace
  query stats include `cancelled`/`timeout` counts and the dashboard has
  matching status filters and the summary line shows cancelled/timeout counts;
  `KnowledgeBase(..., metrics=metrics)` adds ingest/search/retrieval counters,
  `knowledge_connector_total`/`knowledge_connector_duration_seconds` by
  connector and outcome, and latency histograms.
- `Tracer(scope=...)` + `TraceStore(scope=...)`/`query_traces(scope=...)`
  separate deployment contours (for example `inner`/`outer` or `mcp:*`) in one
  shared store. `TraceStore(max_runs=..., max_session_runs=...,
  column_scan_limit=...)` applies retention/scan limits.
- `ChatAssistant.turn_timeout` / `RunBudget.max_seconds` enforce hard
  deadlines; terminal error events carry `timeout=true`/`cancelled=true`
  (plus `cancel_reason`/`timeout_seconds`) and traces record `timeout` /
  `cancelled` status. `active_runs()`, `cancel_run(...)`, `shutdown(timeout)`
  and `drain_in_flight_turns(...)` support readiness, cancellation and graceful
  shutdown. Cancellation is cooperative (blocking synchronous nodes finish
  before returning). In-flight errors are isolated and returned as error events.
  `session_history_limit=` bounds stored chat history and
  `pending_ttl_seconds=`/`prune_pending()` expire stale HITL questions;
  `history_compactor=`/`compact_history()` provide semantic compaction.
