# Contributing

## Development setup

Requires Python 3.11+ and [uv](https://github.com/astral-sh/uv).

```bash
uv sync --all-extras
uv run ruff check src tests examples benchmarks
uv run ruff format --check src tests examples benchmarks
uv run mypy
uv run pytest -q
uv run pytest -q --cov=fast_assistant --cov-report=term-missing
```

Run the end-to-end checks before opening a PR:

```bash
uv run python examples/refund.py
uv run python -m examples.migration_demo.run_demo --db /tmp/fast_assistant-demo.db --report /tmp/fast_assistant-report.json
uv run python -m examples.knowledge_rag
uv run python -m examples.knowledge_rag.assistant
uv run python -m examples.langchain_agent
uv run python -m examples.devops.demo --db :memory:
uv run python -m fast_assistant.evals run examples/eval_config.json --report /tmp/fast_assistant-eval.json
uv run python -m fast_assistant.evals gate /tmp/fast_assistant-eval.json --min-pass-rate 1 --min-score exact_match=1 --max-errors 0
uv lock --check
uv build
```

## Change rules

- Keep `typed_node`/`TypedGraph` as thin typed authoring facades over native
  `StateGraph`; do not reintroduce `App` or a replacement graph runtime.
- Preserve existing `StateGraph`/state-schema semantics, reducers, checkpointers,
  `Command`/`Send`, `interrupt`, and streaming compatibility.
- Add or update tests for every behavior change, including failure paths.
- Keep core runtime dependencies limited to `langgraph` and `pydantic`; optional
  integrations belong in extras (`web`, `langchain`, `knowledge`,
  `knowledge-pdf`, `knowledge-office`, `knowledge-s3`, `knowledge-gcs`,
  `knowledge-azure`, `postgres`).
- PostgreSQL backend tests run when `FAST_ASSISTANT_POSTGRES_DSN` is set
  (CI starts a `postgres:16` service); local runs without it skip those tests.
- Update `README.md`, `docs/en/`, `docs/ru/` and `CHANGELOG.md` when public behavior changes.
- Keep public docstrings accurate; do not reference removed APIs.

## Releases

1. Update version in `pyproject.toml` and `src/fast_assistant/__init__.py`.
2. Update `CHANGELOG.md` and docs/test counts.
3. Run `uv lock` and all checks above.
4. Build `dist/` with `uv build` and smoke-install the wheel in a clean venv.
5. Tag `v0.1.0` (or the next version); `.github/workflows/publish.yml` publishes
   the built distributions to PyPI via trusted publishing.
