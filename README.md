# Fashun Assistant

Milestone 2: foundation, auth, dual-profile persistence (SQLite default / PostgreSQL+pgvector), non-LLM vision & garment scanning pipeline, and single-container Podman/Docker deploy.

## Local Dev

Backend (`uv`):
```bash
cd backend
cp ../.env.example .env   # set SECRET_KEY (min 16 chars)
uv sync
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --port 8000
```

Optional local ONNX vision weights (~185 MB; falls back to deterministic fixture vision when absent):
```bash
cd backend
uv run python ../scripts/download_models.py
```

Frontend (`bun` only):
```bash
cd frontend
bun install
bun --bun run dev
```

## Tests

```bash
cd backend && uv run pytest -v
cd frontend && bunx --bun tsc --noEmit && bun test && bun --bun run build
```

Postgres parity tests (auto-skipped unless `TEST_POSTGRES_URL` is set):
```bash
podman run -d --name fashun-pg -p 5432:5432 -e POSTGRES_PASSWORD=pw docker.io/pgvector/pgvector:pg16
cd backend && TEST_POSTGRES_URL=postgresql+asyncpg://postgres:pw@localhost:5432/postgres uv run pytest -v
```

## Single-Container Deploy (Podman / Docker)

One image runs Caddy (`:8080`) serving the SPA and proxying `/api/*` to uvicorn on loopback `127.0.0.1:8000`. Only `:8080` is published by default.

```bash
podman build -t fashun .
podman run -d --name fashun \
  -p 8080:8080 \
  -e SECRET_KEY=$(openssl rand -hex 32) \
  -v fashun-data:/data \
  fashun
```

Optional backend port forward:
```bash
podman run -d --name fashun \
  -p 8080:8080 -p 127.0.0.1:8000:8000 \
  -e BACKEND_HOST=0.0.0.0 \
  -e SECRET_KEY=$(openssl rand -hex 32) \
  -v fashun-data:/data \
  fashun
```

Notes:
- `COOKIE_SECURE` defaults to `false` so plain-HTTP LAN works out of the box. Set `-e COOKIE_SECURE=true` behind HTTPS in production.
- Swap to external Postgres by passing `-e DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db`.
- Swap to S3 storage with `-e STORAGE_BACKEND=s3 -e S3_BUCKET=...` plus standard `AWS_*` env vars.
