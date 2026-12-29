#!/usr/bin/env bash
set -euo pipefail

STORAGE_DIR="${STORAGE_DIR:-/data/blobs}"
MODELS_DIR="${MODELS_DIR:-/data/models}"

if [ "$(id -u)" -eq 0 ]; then
    mkdir -p /data "$STORAGE_DIR" "$MODELS_DIR"
    chown 10001:10001 /data "$STORAGE_DIR" "$MODELS_DIR" 2>/dev/null || true
    find /data "$STORAGE_DIR" "$MODELS_DIR" \( ! -uid 10001 -o ! -gid 10001 \) -exec chown 10001:10001 {} + 2>/dev/null || true
    export HOME=/home/app
    exec setpriv --reuid=10001 --regid=10001 --init-groups -- "$0" "$@"
fi

mkdir -p "$STORAGE_DIR" "$MODELS_DIR"

cd /app/backend
alembic upgrade head

trap 'kill 0 2>/dev/null || true' INT TERM EXIT

uvicorn app.main:app --host "${BACKEND_HOST:-127.0.0.1}" --port 8000 --proxy-headers &
caddy run --config /app/Caddyfile --adapter caddyfile &

wait -n
