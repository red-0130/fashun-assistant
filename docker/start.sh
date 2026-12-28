#!/usr/bin/env bash
set -euo pipefail

mkdir -p "${STORAGE_DIR:-/data/blobs}" "${MODELS_DIR:-/data/models}"

cd /app/backend
alembic upgrade head

trap 'kill 0 2>/dev/null || true' INT TERM EXIT

uvicorn app.main:app --host "${BACKEND_HOST:-127.0.0.1}" --port 8000 --proxy-headers &
caddy run --config /app/Caddyfile --adapter caddyfile &

wait -n
