FROM docker.io/oven/bun:1 AS web
WORKDIR /web
COPY frontend/package.json frontend/bun.lock ./
RUN bun install --frozen-lockfile
COPY frontend/ .
RUN bun --bun run build

FROM docker.io/library/python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY --from=docker.io/library/caddy:2 /usr/bin/caddy /usr/bin/caddy

WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev
COPY backend/ .

COPY --from=web /web/dist /app/web
COPY scripts/ /app/scripts
COPY Caddyfile /app/Caddyfile
COPY docker/start.sh /app/start.sh

RUN useradd -m -u 10001 app \
    && mkdir -p /data /data/blobs /data/models \
    && chown -R 10001:10001 /data \
    && chmod 775 /data /data/blobs /data/models \
    && chmod +x /app/start.sh

# Start as root so /app/start.sh can ensure mounted /data volumes are writable
# by UID/GID 10001 before dropping privileges to user `app`.
ENV PATH="/app/backend/.venv/bin:${PATH}" \
    DATABASE_URL="sqlite+aiosqlite:////data/fashun.db" \
    STORAGE_DIR="/data/blobs" \
    MODELS_DIR="/data/models" \
    BACKEND_HOST="127.0.0.1" \
    XDG_DATA_HOME="/tmp/caddy-data" \
    XDG_CONFIG_HOME="/tmp/caddy-config"

VOLUME ["/data"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/v1/health', timeout=2)"

CMD ["/app/start.sh"]
