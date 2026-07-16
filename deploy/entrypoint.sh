#!/usr/bin/env bash
# FarmRisk.AI container entrypoint.
#
# Ensures the SQLite database exists (builds + migrates it on first boot at
# $FARMRISK_DB) before handing off to the CMD (gunicorn). Idempotent: an existing
# database is left untouched and only the migration (which is itself idempotent)
# is re-applied.
set -euo pipefail

DB_PATH="${FARMRISK_DB:-/data/farmrisk.db}"
export PYTHONPATH="${PYTHONPATH:-/app}"

if [[ ! -f "${DB_PATH}" ]]; then
    echo "[entrypoint] No database at ${DB_PATH}; building base panel..."
    python -m src.ingestion.database_initializer --db "${DB_PATH}" --overwrite
fi

echo "[entrypoint] Applying schema migration (idempotent)..."
python -m src.ingestion.schema_migration --db "${DB_PATH}" || true

if [[ -z "${FARMRISK_API_KEYS:-}" && "${FARMRISK_ALLOW_INSECURE:-}" != "1" ]]; then
    echo "[entrypoint] WARNING: FARMRISK_API_KEYS is unset and insecure mode is off." >&2
    echo "[entrypoint]          All /v1 requests will be rejected (fail closed)." >&2
fi

echo "[entrypoint] Starting: $*"
exec "$@"
