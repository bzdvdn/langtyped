# Existing FastAPI app + langtyped

Shows how to embed langtyped into a host FastAPI application without creating a
new app, replacing `/docs`, auth, static files or lifespan.

```bash
uv run python -m examples.existing_fastapi.app --port 8000
```

- Host app: `GET /`, `GET /docs`, `GET /api/host/ping`
- Embedded chat (Bearer auth): `POST /api/support/chat`
- Admin contracts/traces/HITL (`X-Admin-Token: demo-admin`):
  `/ops/langtyped/contracts/`, `/ops/langtyped/traces`, `/ops/langtyped/hitl`

```bash
curl -N -X POST http://127.0.0.1:8000/api/support/chat \
  -H 'Authorization: Bearer demo-user' \
  -H 'Content-Type: application/json' \
  -d '{"message":"hello","session_id":"s1"}'
```

The graph node uses `Depends(get_db)`, while `request_overrides` injects a
fresh FastAPI request-scoped `RequestDB` into `resource_scope` for each turn
(including HITL answers), without storing it in chat history or pending state.
