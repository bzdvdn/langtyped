# Security policy

## Supported versions

Security fixes are provided for the current `0.1.x` release line.

## Reporting a vulnerability

Please do not open a public issue for a suspected vulnerability. Use the
repository's private security advisory channel and include:

- affected version and Python/runtime version;
- a minimal reproduction or proof of concept;
- expected impact and any known mitigations.

## Trust boundaries and deployment guidance

`fast_assistant` is a library, not a hardened multi-tenant service. Keep these
boundaries explicit in production:

- **Web routers and examples** (`fast_assistant.web`): FastAPI is an optional `web`
  extra and is imported lazily. `create_chat_router` accepts `request_factory`
  for authentication/context; examples using `X-User` are demo auth only.
  Frontends are app-owned static files mounted with `StaticFiles`; review CORS,
  auth and CSRF policy for your deployment.
- **Example API keys** (`examples/devops`): optional DeepSeek/OpenRouter keys
  are read from environment variables or a local `.env` file (git-ignored).
  Keys are never returned by `/api/config`, trace spans or logs; shell
  environment variables override `.env`. Use a secret manager and file
  permissions in production, and do not commit `.env`.
- **Trace dashboard / router** (`create_trace_router`, `fast_assistant-dashboard`):
  exposes trace payloads, filtered full-trace export, review tag mutations,
  session deletion and delete/prune endpoints. Without `username`/`password`
  it has no authentication; the standalone CLI binds to `127.0.0.1` by default.
  HTTP Basic auth (`create_trace_router(store, username=..., password=...)`)
  protects every API/page/mutation endpoint; alternatively put an authenticated
  reverse proxy in front. `install_security_headers` adds
  nosniff/frame/referrer/CSP headers. Review tag notes are user-controlled text
  rendered escaped in the UI; still validate/limit them at your proxy/ingress.
- **Knowledge router / dashboard** (`create_knowledge_router`, `/knowledge`):
  exposes source metadata, search results/contexts, sync triggers (connectors or
  sync handlers), sync job history and source deletion. Without
  `username`/`password` it has no authentication; protect it with Basic auth or
  an authenticated reverse proxy before exposing it. Connector tokens are read
  from application configuration/environment and sent in headers only; they are
  never written to trace spans or metadata. Treat SQLite knowledge indexes,
  embedding caches and synced documents as sensitive local files and apply
  filesystem permissions/retention.
- **Trace payloads**: `Tracer` redacts common secret keys/patterns by default,
  but redaction is best-effort and cannot detect arbitrary opaque secrets.
  Avoid putting credentials in inputs/outputs; configure a stricter
  `Redactor` or disable payload capture where needed.
- **Eval configs** (`fast_assistant-eval run`): configs resolve `module:attribute`
  references with `importlib`. Treat eval configs and target modules as trusted
  code and validate them before running in CI.
- **Replay recordings**: `RecordingChatModel`/`RecordingTool` JSONL files and
  checkpoint stores are trusted local data. Validate or isolate them if they
  come from untrusted sources.
- **OTLP export**: `export_otlp` sends data to the endpoint you configure and
  accepts custom headers; use TLS and a trusted collector endpoint in
  production.
- **SQLite trace store**: uses WAL and busy timeouts for local concurrency, but
  is not a multi-tenant database. Apply filesystem permissions and retention
  (`prune_days`/`keep_last`) to trace files.
- **PostgreSQL backends** (`PostgresTraceStore`, `PostgresSessionStore`,
  `postgres_checkpointer`): DSN credentials grant access to traces, chat
  history/pending HITL payloads and LangGraph checkpoints. Keep DSNs in
  environment/secrets, use a least-privilege DB role, restrict schema/table
  permissions, and apply retention to trace tables. PostgreSQL tests read
  `FAST_ASSISTANT_POSTGRES_DSN`; never point CI/local tests at production DBs.

See `README.md` for general operational limits of outbox, replay and
checkpoint reconstruction.
