# FarmRisk.AI — Deployment

The risk engine ships as a containerized FastAPI microservice exposing three
versioned endpoints behind API-key auth.

## Endpoints

| Method & path | Purpose | Auth |
|---|---|---|
| `GET /health` | Liveness/readiness probe | open |
| `POST /v1/risk-score` | GeoJSON polygon + crop + planting date → Resilience Score + Probabilistic Loss | `X-API-Key` |
| `POST /v1/quote` | Risk-score id + insurer margin + portfolio context → Gross Premium + Transparency log | `X-API-Key` |
| `GET /v1/audit-log/{id}` | Immutable, hash-chained decision record | `X-API-Key` |

Interactive docs at `GET /docs`; machine schema at `GET /openapi.json`.

## Configuration (environment)

| Variable | Meaning | Default |
|---|---|---|
| `FARMRISK_API_KEYS` | Comma-separated accepted API keys. **Required in production.** | — (fail closed) |
| `FARMRISK_ALLOW_INSECURE` | `1` accepts the built-in `dev-local-key` (dev only) | unset |
| `FARMRISK_DB` | SQLite database path | `/data/farmrisk.db` (image) |

If neither `FARMRISK_API_KEYS` nor insecure mode is set, every `/v1` request is
rejected — the service **fails closed**.

## Run with Docker Compose

```bash
export FARMRISK_API_KEYS="a-strong-secret-key"
docker compose -f deploy/docker-compose.yml up --build
```

The entrypoint builds and migrates the SQLite database on first boot into the
`farmrisk_data` volume, then launches gunicorn with uvicorn workers.

## Smoke test

```bash
KEY="a-strong-secret-key"

curl -s localhost:8000/health

curl -s -X POST localhost:8000/v1/risk-score \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"geometry":{"type":"Polygon","coordinates":[[[-81.60,43.68],[-81.58,43.68],[-81.58,43.70],[-81.60,43.70],[-81.60,43.68]]]},
       "crop_id":"winter_wheat","planting_date":"2025-10-05","coverage_year":2026}'
# -> { "risk_score_id": "...", "resilience_score": ..., "probabilistic_loss": {...} }

# Then quote with the returned risk_score_id, and fetch the audit-log by the
# returned audit_log_id.
```

## Run without Docker

```bash
pip install -r requirements.txt
export FARMRISK_API_KEYS="a-strong-secret-key"
python -m src.ingestion.database_initializer --db data/farmrisk.db --overwrite
python -m src.ingestion.schema_migration --db data/farmrisk.db
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## Tests

```bash
pip install -r requirements.txt
PYTHONPATH=. pytest tests/          # includes live TestClient endpoint tests
```

## Production notes

- **State:** the engine uses SQLite for the pilot. For multi-instance
  horizontal scaling, migrate `farmrisk.db` to Postgres/PostGIS and point the
  data-access layer at it (the schema and provenance conventions carry over).
- **Auth:** `X-API-Key` is a pragmatic first layer. Front the service with an
  API gateway (mTLS, JWT, rate limiting, WAF) for carrier-grade access control.
- **Workers:** set gunicorn `--workers` to roughly `2 × vCPU`; SQLite write
  concurrency is the ceiling until the Postgres migration.
