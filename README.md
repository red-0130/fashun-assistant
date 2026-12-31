<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/digital/fashun-logo-horizontal-white.svg" />
    <source media="(prefers-color-scheme: light)" srcset="brand/digital/fashun-logo-horizontal.svg" />
    <img alt="Fashun" src="brand/digital/fashun-logo-horizontal.svg" width="280" />
  </picture>

  <p><strong>A self-hosted, mobile-first wardrobe assistant built for real closets.</strong></p>
  <p>
    Scan your clothes into clean studio cutouts, build weather-aware outfits from what is actually clean,
    and check whether a new piece is worth buying before you check out — all running locally with no LLM required.
  </p>
</div>

<p align="center">
  <img src="docs/screenshots/desktop-style-me.png" alt="Fashun desktop view showing the sidebar navigation, Style Me outfit generator, and live Closet grid" width="100%" />
</p>

## Highlights

<table>
  <tr>
    <td align="center" width="25%">
      <img src="docs/screenshots/mobile-closet.png" alt="Mobile Closet view with garment cutouts, slot filters, and Clean status toggles" /><br />
      <sub><strong>Closet</strong> — Filter by slot &amp; toggle laundry</sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/screenshots/mobile-scanner.png" alt="Mobile Scanner Draft Review Card showing transparent blazer cutout and attribute fields" /><br />
      <sub><strong>Scanner</strong> — Cutout, crop &amp; review tags</sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/screenshots/mobile-style-me.png" alt="Mobile Style Me outfit generator with weather and event controls and 83/100 score" /><br />
      <sub><strong>Style Me</strong> — Weather-aware outfits</sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/screenshots/mobile-buy-not.png" alt="Mobile Buy/Not verdict showing Strong Buy 82/100 and 16 unlocked outfits" /><br />
      <sub><strong>Buy / Not</strong> — Check fit before buying</sub>
    </td>
  </tr>
</table>

- **Virtual Closet & One-Tap Laundry** — Organize pieces by body slot, search and edit attributes anytime, archive retired items, and flip any garment between **Clean** and **In-Laundry** right from its card so unavailable pieces stay out of today's suggestions.
- **Instant Garment Scanner** — Add items from your phone camera, drag-and-drop, clipboard paste (`Ctrl`/`⌘`+`V`), or a product URL. Drag to crop tight around a garment, preview the transparent cutout vs. original photo, and tweak auto-detected OKLCH color swatches, formality, warmth, weather traits, and seasons before saving.
- **Style Me** — Pin anchor pieces you want to wear, set live [Open-Meteo](https://open-meteo.com/) weather or manual presets, choose an event, mood, and color harmony (or type a quick request like *"rainy smart casual dinner in Tokyo"*), lock or reroll individual slots, inspect the **Why this works** score breakdown, and save favorites to your **Lookbook**.
- **Buy / Not** — Scan an item in-store or paste an online link without cluttering your closet. Get a **Strong Buy**, **Conditional Buy**, or **Skip** verdict backed by how many complete outfits it unlocks, near-duplicate alerts against pieces you already own, closet-gap coverage bonuses, and a built-in **Wishlist**.
- **Mobile-First PWA** — Designed around a thumb-friendly bottom nav on phones and a split workspace with a persistent sidebar on desktop. Automatically adapts to light and dark system themes with Warm Stone styling, home-screen install support, and offline-aware UI feedback.

## Privacy & Local-First by Design

- **100% core functionality without an LLM** — Background removal (`SegFormer-B2-Clothes` + `BiRefNet-lite`), perceptual OKLCH color extraction, zero-shot `FashionCLIP` tagging, outfit generation, and Buy/Not verdicts all run locally on CPU.
- **Sanitized uploads & safe URL fetching** — Uploaded photos have EXIF, XMP, IPTC, and GPS metadata stripped immediately on ingest. Product URL fetching blocks private/loopback IP ranges and stops cleanly on retailer bot walls with a one-tap screenshot/paste fallback.
- **Optional AI with strict guardrails** — Adding a Gemini API key (or a per-user key in Settings) unlocks optional stylist notes, natural-language condition parsing, and low-confidence scan refinement. External vision calls send only a `512px` transparent cutout — never raw background photos or location metadata. Server-wide keys are protected by a persistent RPM/TPM/midnight-PT daily quota gate that silently falls back to local mode instead of failing.
- **Strict multi-user isolation** — Accounts, closets, staged scans, lookbooks, wishlists, and encrypted BYOK credentials (`AES-256-GCM`) are isolated per user.

## Quick Start (Docker / Podman)

Run everything in a single container backed by SQLite and a persistent `/data` volume — no external database or object store needed. `podman` works as a drop-in replacement for `docker`.

```bash
docker build -t fashun .
docker run -d --name fashun \
  -p 8080:8080 \
  -e SECRET_KEY=$(openssl rand -hex 32) \
  -v fashun-data:/data \
  fashun
```

Open [http://localhost:8080](http://localhost:8080) and create your first account. Inside the container, Caddy serves the PWA on `:8080` and proxies `/api/*` internally to the backend while persisting your SQLite database, cutouts, and optional vision weights in `/data`.

<details>
<summary><strong>Enable Local ONNX Vision Models (~360 MB)</strong></summary>

Without model weights, Fashun falls back to a lightweight deterministic vision mode so it starts instantly out of the box. For full clothes-aware segmentation (`SegFormer-B2-Clothes` + `BiRefNet-lite`) and zero-shot `FashionCLIP` tagging, download and checksum-verify the ONNX models into `/data/models`:

```bash
docker exec fashun python /app/scripts/download_models.py --dir /data/models
```

For local development (from `backend/`):

```bash
uv run python ../scripts/download_models.py
```

Set `VISION_BACKEND=auto` (default), `onnx`, or `fixture` to control model selection.

Hardware requirements (local ONNX mode): ~570 MB steady / ~1.4 GB transient peak RAM (recommend `>= 2 GB` RAM host), ~360 MB disk for ONNX weights, and a 4-core CPU (`VISION_THREADS=4` default, ~3.3s per scan).

</details>

<details>
<summary><strong>Optional AI Enhancements (Gemini Free Tier or BYOK)</strong></summary>

Pass an OpenAI-compatible `API_KEY` to enable optional stylist notes, natural-language condition parsing, and **Refine with AI** on scanned drafts. Defaults target Google AI Studio's Gemini endpoint with free-tier rate limits and automatic midnight-PT daily resets:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `API_KEY` | *(unset)* | Server-wide API key; leave blank for pure local mode |
| `LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | OpenAI-compatible endpoint URL |
| `LLM_MODEL` | `gemini-2.5-flash` | Multimodal model ID |
| `THROTTLE_MODE` | `free_tier` | `free_tier`, `custom`, or `off` |
| `THROTTLE_RPM_LIMIT` | `8` | Global 60s requests-per-minute cap |
| `THROTTLE_TPM_LIMIT` | `150000` | Global 60s tokens-per-minute cap |
| `THROTTLE_RPD_LIMIT` | `200` | Global daily cap (resets 00:00 `America/Los_Angeles`) |
| `THROTTLE_USER_RPD_LIMIT` | `20` | Per-user daily share on the shared server key |
| `THROTTLE_CIRCUIT_BASE_SEC` | `60` | Base cooldown after an upstream `429` |

Users can also configure their own encrypted API key directly in **Settings** (BYOK) or opt out of AI features entirely.

</details>

<details>
<summary><strong>Production Scale-Up (HTTPS, PostgreSQL + pgvector, S3)</strong></summary>

- **HTTPS & mobile camera/PWA install:** Browsers require HTTPS (outside `localhost`) for live camera access and PWA installation. Put Fashun behind a TLS reverse proxy and pass `-e COOKIE_SECURE=true`.
- **PostgreSQL + `pgvector`:** Swap SQLite for Postgres by setting `-e DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db`.
- **S3-compatible object storage:** Store cutouts and thumbnails in S3, R2, or MinIO with `-e STORAGE_BACKEND=s3 -e S3_BUCKET=...` (plus optional `S3_ENDPOINT_URL`, `S3_REGION`, and standard `AWS_*` credentials).
- **Optional direct backend port:** Pass `-p 127.0.0.1:8000:8000 -e BACKEND_HOST=0.0.0.0` if you want to reach uvicorn directly alongside Caddy.

</details>

<details>
<summary><strong>Local Development &amp; Tests</strong></summary>

Backend (`uv`, Python 3.12+):

```bash
cd backend
cp ../.env.example .env   # set SECRET_KEY (min 16 chars)
uv sync
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --port 8000
```

Frontend (`bun`):

```bash
cd frontend
bun install
bun --bun run dev
```

Tests &amp; checks:

```bash
cd backend && uv run pytest -v
cd frontend && bunx --bun tsc --noEmit && bun test && bun --bun run build
```

Optional PostgreSQL parity tests (auto-skipped unless `TEST_POSTGRES_URL` is set):

```bash
podman run -d --name fashun-pg -p 5432:5432 -e POSTGRES_PASSWORD=pw docker.io/pgvector/pgvector:pg16
cd backend && TEST_POSTGRES_URL=postgresql+asyncpg://postgres:pw@localhost:5432/postgres uv run pytest -v
```

</details>

---

Looking for deeper technical details? See [`.agents/SPEC.md`](.agents/SPEC.md) for the full specification and [`brand/BRAND_GUIDELINES.md`](brand/BRAND_GUIDELINES.md) for the Draped F brand kit.
