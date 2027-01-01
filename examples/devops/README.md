# DevOps Assistant — product-shaped FastAPI ops chat

A FastAPI ops assistant inspired by the real-world support pattern: route a
free-form request to a Kubernetes, GitLab or Ansible specialist, ask a clarifying
question when a required value is missing, require CHG-ticket + human approval
for destructive production restarts, enforce role capabilities, and remember
completed reports through the durable outbox.

It works **offline and deterministically by default**, and can use a real LLM
(**DeepSeek** or **OpenRouter**) when an API key is configured in the
environment or `.env`.

```text
check_safety → route ─┬→ k8s_diagnose ──→ respond_k8s      ──→ END
                      ├→ k8s_restart ───→ respond_restart  ──→ END
                      ├→ gitlab_list ───→ respond_gitlab   ──→ END
                      ├→ ansible_run ───→ respond_ansible  ──→ END
                      └──────────────────→ respond_direct   ──→ END
```

No real Kubernetes/GitLab/Ansible system is touched: `clients.py` contains
simulated clients. Guardrails, RBAC, HITL, tracing, outbox and (when enabled)
real LLM calls are real code.

## Run offline (no keys needed)

```bash
uv sync --all-extras                      # installs the optional web extra
uv run python -m examples.devops          # http://127.0.0.1:8000
uv run python -m examples.devops.demo     # CLI walkthrough + seeds devops_traces.db
uv run pytest tests/test_devops_example.py tests/test_devops_llm.py -q

# demo writes its sample turns to devops_traces.db (the same DB the web app
# uses), so opening http://127.0.0.1:8000/traces afterwards shows example
# traces with Tool/LLM spans and the configured TraceColumn fields.
# Use --db :memory: for an ephemeral demo run.
```

## Enable the LLM (DeepSeek or OpenRouter)

The example reads keys from the environment and from a `.env` file using
`python-dotenv` (installed by the `dev` extra via `uv sync --all-extras`). Put
`.env` in the repository root or in `examples/devops/.env`; shell environment
variables always win over `.env`.

```bash
cp examples/devops/.env.example .env
# edit .env and set ONE of:
#   DEEPSEEK_API_KEY=sk-...
#   OPENROUTER_API_KEY=sk-or-...
uv run python -m examples.devops
# check your key from the CLI too:
uv run python -m examples.devops.demo --live
```

The LLM path uses LangChain `ChatOpenAI` (install `langtyped[langchain]` /
`uv sync --all-extras`; OpenAI-compatible `base_url` for DeepSeek/OpenRouter).
With `DEVOPS_LLM_PROVIDER=auto` (default), `DEEPSEEK_API_KEY` is preferred,
then `OPENROUTER_API_KEY`. If no key is set, the app stays in deterministic
offline mode. The header badge and `GET /api/config` show the active
provider/model (never the key). To force offline mode use
`DEVOPS_LLM_PROVIDER=none`, `--offline`, or `create_app(offline=True)`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DEVOPS_LLM_PROVIDER` | `auto` | `auto`, `deepseek`, `openrouter` or `none` |
| `DEEPSEEK_API_KEY` | — | DeepSeek API key (`https://api.deepseek.com/v1`) |
| `OPENROUTER_API_KEY` | — | OpenRouter API key (`https://openrouter.ai/api/v1`) |
| `DEVOPS_LLM_MODEL` | `deepseek-chat` (DeepSeek) / `deepseek/deepseek-chat` (OpenRouter) | Model ID; set any OpenRouter model you like |
| `DEVOPS_LLM_BASE_URL` | provider default | Override the OpenAI-compatible base URL |
| `DEVOPS_LLM_API_KEY` | — | Shared key override for the selected provider |
| `DEVOPS_LLM_TIMEOUT` | `30` | HTTP timeout in seconds |

What the LLM does and does not do:

- **Free-form routing:** requests not recognized by the deterministic rules are
  classified into a validated `Intent` (k8s / gitlab / ansible / general).
  Explicit commands like `show merge requests in platform/api` stay on the
  deterministic rule path without an extra call.
- **Report rewrite:** diagnostic k8s / GitLab / Ansible reports are rewritten
  by the LLM from the verified draft, preserving exact names, counts and IDs.
- **Safety stays deterministic:** guardrails (CHG ticket for production
  changes), RBAC permissions, HITL clarify/approval, restart outcome wording
  and outbox memory are enforced in code, independent of the model. An LLM
  intent still goes through the same post-routing guardrail and permission
  checks.
- **Falls back gracefully:** provider/network/parse errors are logged and the
  deterministic router/reply is used. Every LangChain model call is traced as an
  `llm` span with `provider`/`model` metadata (via `ChatAssistant` callbacks);
  API keys are never sent to traces, logs or API responses.

For a different OpenAI-compatible endpoint set `DEVOPS_LLM_PROVIDER` plus
`DEVOPS_LLM_BASE_URL`, `DEVOPS_LLM_MODEL` and `DEVOPS_LLM_API_KEY`.

## Quick prompts in the UI

- `pods are crashlooping` → asks for a namespace (HITL clarify), then reports pods
- FREE-FORM: `what is broken in prod?` → with an LLM key, routes to k8s diagnose
  in namespace `production` and rewrites the report
- `restart api in production CHG-2048` → asks for approval, then simulates restart
- `restart api in production` → guardrail refuses (missing `CHG-…` ticket)
- `show merge requests in platform/api` → GitLab specialist report
- `run playbook deploy.yml on web hosts` → allowed for `admin1`; analyst `admin2` gets an access-denied report

`X-User` selects the demo user (`admin1` admin / `admin2` analyst); the UI sends
it on each request. This is demo authentication, not identity proof; replace
`_request_user` in `web.py` with verified auth in production.

## Structure

```text
devops/
├── models.py       # typed artifacts only: UserMsg, Intent, K8sSnapshot, ...
├── state.py        # OpsState (+ provenance/outbox channels)
├── policy.py       # demo users, roles/capabilities, authorize_intent
├── prompts.py      # optional LLM router/rewrite prompts
├── routing.py      # guardrail, deterministic router + LLM fallback, pick_branch
├── specialists.py  # typed nodes: k8s/gitlab/ansible specialists + branch-specific respond_* terminals
├── clients.py      # simulated K8s/GitLab/Ansible clients (traced as tool spans)
├── memory.py       # MemoryStore + outbox dispatcher
├── replies.py      # ReplyWriter: verified drafts + optional LLM rewrite
├── graph.py        # TypedGraph wiring only (resources, nodes, edges)
├── assistant.py    # domain assembly: build_components (graph + context + ChatAssistant)
├── llm/
│   ├── config.py   # .env/provider resolution, LLMConfig
│   └── client.py   # LangChain ChatOpenAI wrapper, intent/reply methods
├── columns.py      # TraceColumn config (Question/Intent/Tool/LLM/Reply)
├── web.py          # FastAPI transport: chat/trace routers, app routes, CLI
├── web/index.html  # app-specific chat UI (stages, HITL cards, memory, traces)
├── demo.py         # transport-free ChatAssistant walkthrough (--live for LLM)
├── .env.example    # DeepSeek / OpenRouter key template
└── README.md
```

## What it demonstrates

- A multi-branch `TypedGraph` with `emit` stage events, `ask` clarification and
  approval interrupts, `context_schema` users/permissions and outbox actions.
- Optional LLM resource injected by type (`LLMClient`) into typed nodes; model
  calls are traced as child `llm` spans under the node span. Offline mode is the
  same graph with an inert `LLMClient(None)`.
- `ChatAssistant` handles pending interrupts generically; `request_factory` in
  `web.py` builds `{"user": ...}` for context and rejects unknown users with 401.
- `langtyped.web.create_chat_router` and `create_trace_router` are composable
  routers: this app adds its own `/api/users`, `/api/notes`, `/api/config`
  routes and static frontend with `StaticFiles`.
- Completed replies enqueue a `remember` outbox action; the `TypedGraph`
  dispatcher writes per-user memory after the state commit, and the UI reads it
  through the app-specific `/api/notes` endpoint.
- `/traces` is the FastAPI trace dashboard with configured `TraceColumn`
  fields from `columns.py`: `Question`, `Intent`, `Tool`, `LLM`, `Reply`
  (column chooser in the list, pretty-printed `Fields` card in trace detail,
  tool/LLM counts and colored tool/LLM spans in `Work`); every reply links to
  its trace.
- Branch-specific terminal nodes (`respond_k8s`, `respond_restart`,
  `respond_gitlab`, `respond_ansible`, `respond_direct`) keep each path typed
  and end in `END`; trace detail `Artifact flow` shows which node produced and
  consumed each artifact (`Intent`, `K8sSnapshot`, `MergeRequests`,
  `PlayRecap`, `RestartResult`, `ChatReply`).
- Every simulated client call is traced as a `tool` span (`kubectl get pods`,
  `kubectl rollout restart`, `gitlab list_merge_requests`, `ansible-playbook`)
  with args/output metadata, and live LLM calls are `llm` spans with model
  metadata — visible in `/traces` filters, `tools` column and detail `Work`.
  `python -m examples.devops.demo` seeds `devops_traces.db` (visible later at
  `/traces`) and prints sample custom-column rows at the end.

## Production notes

- Replace simulated clients with real adapters, keep the typed state/intent
  contracts and the same guardrail/HITL boundaries. The LLM client uses LangChain
  `ChatOpenAI` with an OpenAI-compatible `base_url`; swap in any other LangChain
  chat model via `LLMClient(config, model=...)` if needed.
- Keep `.env` out of git (already ignored); prefer secret managers in production.
  `/api/config` exposes only provider/model/base URL, never the API key.
- Replace in-memory sessions/memory with persistent stores and add real auth
  (verified sessions/JWT); protect trace routes with Basic auth or a proxy.
