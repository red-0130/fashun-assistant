# Fashun Assistant — Technical Specification (`SPEC.md`)

> **Status:** Approved Blueprint (v1.0)  
> **Architecture:** Multi-User Modular Monolith (`FastAPI/uv` + `React/TypeScript on Bun` + `PostgreSQL/pgvector` with zero-setup `SQLite` dev profile)  
> **Core Philosophy:** Non-LLM Deterministic & Local-ONNX Core First · Pluggable Conditions & Features · Graceful Gemini Free-Tier Throttle Mode

---

## 1. Product Vision & Core Architectural Principles

**Fashun Assistant** is a multi-user, mobile-ready web application that lets users digitize their wardrobe by scanning clothing items, generate context-aware outfit combinations from anchor pieces and modular conditions (weather, event, mood, color harmony, availability), and make data-backed shopping decisions in-store or online via a **"Buy/Not"** compatibility check.

### Guiding Design Principles

1. **Non-LLM First (100% Core Functionality Without LLMs):**  
   Garment segmentation, perceptual color extraction (OKLCH), zero-shot attribute tagging (quantized local FashionCLIP ONNX), constraint filtering, multi-factor outfit scoring, and "Buy/Not" analysis operate **entirely locally without an LLM**. If `API_KEY` is unset, offline, or rate-limited, every core workflow remains fast and fully functional.
2. **Modular Monolith with Typed Plugin Registries:**  
   Conditions (weather, event, mood, laundry availability, future wear-recency), scoring rules, vision extractors, LLM providers, and feature modules conform to typed contracts registered at startup. Adding a new condition or feature module requires zero rewrites to core solver or frontend layout code.
3. **Zero-Failure Gemini Free-Tier Throttle Mode:**  
   When an OpenAI-compatible endpoint (defaulting to Google AI Studio's Gemini endpoint via `API_KEY`) is enabled for optional UX enhancements, a persistent multi-window quota gate (`RPM`, `TPM`, midnight-PT `RPD`, per-user daily share, and `429` circuit breaker) prevents exceeding free-tier caps and silently degrades to the deterministic engine rather than failing requests.
4. **Strict Multi-User Isolation & Privacy by Default:**  
   Every closet, staged scan, wishlist item, and lookbook outfit is isolated by `user_id`. Uploaded photos have EXIF/GPS metadata stripped immediately upon ingest, and opt-in external vision calls receive only a sanitized `512px` transparent garment cutout—never raw background photos or location metadata.
5. **Dual-Profile Persistence:**  
   Production runs on **PostgreSQL 16+ (`pgvector`)** and **S3-compatible object storage**. Local development and automated CI tests run out-of-the-box with zero external services using **SQLite + NumPy cosine adapter + local filesystem storage**.

---

## 2. System Architecture & Repository Layout

### 2.1 High-Level Architecture Diagram

```mermaid
flowchart TD
    Client["React + TypeScript Web App (Mobile Camera / Upload / URL)"]
    API["FastAPI Modular Monolith (/api/v1)"]

    subgraph Core["Core Domain & Plugin Registries"]
        Auth["Auth & Tenant Isolation (JWT / Cookie + OAuth Adapter)"]
        ScanPipe["Non-LLM Scan Pipeline (Crop + ONNX Seg + OKLCH + FashionCLIP)"]
        CondReg["Condition Plugin Registry (Weather, Event, Mood, Harmony, Availability)"]
        Scorer["Constraint Filter & Multi-Factor Outfit Solver"]
        BuyNot["Buy/Not Engine (Outfit Unlocks + Duplicate Check + Gap Bonus)"]
        Events["Internal Domain Event Bus (Future Analytics Hooks)"]
    end

    subgraph OptionalAI["Optional AI Enhancement Layer"]
        Throttle["Persistent Throttle Gate (RPM / TPM / Midnight-PT RPD / Circuit Breaker)"]
        LLMClient["OpenAI-Compatible Client (Server Gemini API_KEY or Encrypted User BYOK)"]
    end

    subgraph Infra["Persistence & External Integrations"]
        DB["PostgreSQL + pgvector (or SQLite Dev Profile)"]
        Blob["Blob Storage Adapter (S3-Compatible or Local Disk)"]
        WeatherAPI["Open-Meteo Keyless Forecast API (Cached)"]
        Gemini["Gemini OpenAI Endpoint / Custom OpenAI-Compatible API"]
    end

    Client <--> API
    API --> Auth
    API --> ScanPipe
    API --> CondReg
    API --> Scorer
    API --> BuyNot
    ScanPipe --> Events
    Scorer --> Events
    ScanPipe -. "Low-confidence or Manual Refine" .-> Throttle
    Scorer -. "Stylist Explanation / Prompt Parse" .-> Throttle
    BuyNot -. "Buy/Skip Narrative" .-> Throttle
    Throttle --> LLMClient
    LLMClient --> Gemini
    CondReg --> WeatherAPI
    ScanPipe --> Blob
    Core --> DB
    Throttle --> DB
```

### 2.2 Monorepo Directory Structure

```text
/workspaces/fashun-assistant
├── .agents/
│   └── SPEC.md                          # Source-of-truth technical specification
├── backend/
│   ├── pyproject.toml                   # Python 3.12+ dependencies managed via uv
│   ├── alembic/                         # Database migrations
│   ├── app/
│   │   ├── main.py                      # FastAPI bootstrap & plugin registration
│   │   ├── config.py                    # Pydantic Settings (env vars, throttle defaults)
│   │   ├── core/
│   │   │   ├── security.py              # Argon2id hashing, JWT/cookies, AES-GCM BYOK crypto, SSRF guard
│   │   │   ├── storage.py               # StorageBackend protocol (LocalDiskStorage, S3Storage)
│   │   │   ├── events.py                # DomainEventBus for decoupled feature hooks
│   │   │   └── vector.py                # pgvector <-> SQLite NumPy similarity abstraction
│   │   ├── db/
│   │   │   ├── session.py               # Async SQLAlchemy engine (Postgres / SQLite)
│   │   │   └── models.py                # ORM models
│   │   ├── plugins/
│   │   │   ├── protocols.py             # ConditionPlugin, ScoringRulePlugin, VisionProvider, FeatureModule
│   │   │   ├── registry.py              # Central typed plugin registry
│   │   │   ├── conditions/              # Built-in modular conditions
│   │   │   │   ├── availability.py      # Clean / In-Laundry filter
│   │   │   │   ├── weather.py           # Open-Meteo + manual presets -> thermal & material rules
│   │   │   │   ├── event_type.py        # Dress-code formality & category constraints
│   │   │   │   ├── mood.py              # OKLCH chroma/contrast + FashionCLIP vibe vector
│   │   │   │   └── color_harmony.py     # Monochrome, analogous, complementary, neutral-anchor
│   │   │   ├── scoring/                 # Pluggable scoring rules
│   │   │   │   ├── color_rule.py        # Perceptual OKLCH harmony & pattern clash scorer
│   │   │   │   ├── thermal_rule.py      # Layer warmth target scorer
│   │   │   │   ├── formality_rule.py    # Dress-code & intra-outfit coherence scorer
│   │   │   │   └── vibe_rule.py         # FashionCLIP pairwise & context vector affinity
│   │   │   └── future/                  # Extension stubs (e.g., wear_analytics contract)
│   │   ├── vision/
│   │   │   ├── ingest.py                # Upload validation, EXIF/GPS strip, SSRF-safe URL image extractor
│   │   │   ├── segmentation.py          # SegFormer clothes ONNX + U2-Net-P ONNX fallback
│   │   │   ├── color_oklch.py           # sRGB -> Oklab/OKLCH K-means palette & pattern contrast
│   │   │   ├── fashion_clip.py          # Quantized FashionCLIP ONNX encoder & zero-shot prompt banks
│   │   │   └── pipeline.py              # End-to-end scan orchestrator
│   │   ├── llm/
│   │   │   ├── throttle.py              # DB-backed RPM/TPM/Midnight-PT RPD limiter & 429 circuit breaker
│   │   │   ├── client.py                # OpenAI-compatible SDK wrapper (Gemini default + BYOK)
│   │   │   └── tasks.py                 # Scan refinement, stylist rationale, free-text condition parser
│   │   ├── modules/
│   │   │   ├── auth/                    # Registration, login, OAuth adapter, user settings/BYOK
│   │   │   ├── closet/                  # Garment CRUD, availability toggle, filters
│   │   │   ├── scanner/                 # Draft staging, crop/re-segment, confirmation
│   │   │   ├── outfits/                 # Combinatorial beam-search solver, per-slot reroll, Lookbook
│   │   │   └── buy_or_not/              # Ephemeral evaluation, duplicate/unlock/gap math, Wishlist
│   └── tests/                           # Unit, integration, SSRF, scoring, & throttle state-machine tests
├── frontend/
│   ├── package.json                     # React 19, TypeScript, Vite, Tailwind CSS (executed via Bun)
│   ├── bun.lock                         # Bun lockfile (no package-lock.json / yarn.lock / pnpm-lock.yaml)
│   ├── bunfig.toml                      # Bun runtime & test runner configuration
│   ├── src/
│   │   ├── api/                         # Typed REST client
│   │   ├── components/
│   │   │   ├── scanner/                 # CameraCapture, CropCanvas, UrlIngestInput, DraftReviewCard
│   │   │   ├── closet/                  # GarmentCard, SlotFilterTabs, LaundryToggle, OkLchSwatches
│   │   │   ├── conditions/              # Dynamic schema-driven ConditionBar & FreeTextPromptBox
│   │   │   ├── outfits/                 # OutfitSlotStack, SlotLockReroll, ScoreBreakdownDrawer, GapNotice
│   │   │   ├── buy-or-not/              # VerdictBadge, UnlockedOutfitsCarousel, DuplicateAlertCard
│   │   │   └── common/                  # ThrottleStatusBadge, AuthGuard, Layout
│   │   └── pages/                       # ClosetPage, ScanPage, OutfitGeneratorPage, BuyOrNotPage, LookbookPage, WishlistPage, SettingsPage
└── scripts/
    └── download_models.py               # Fetches & checksum-verifies quantized ONNX weights
```

### 2.3 Runtime & Toolchain Mandates

- **Frontend (`frontend/`):** MUST use **Bun** (`bun` / `bunx --bun`) exclusively instead of Node.js (`node`, `npm`, `npx`, `yarn`, or `pnpm`) as the JavaScript/TypeScript runtime, package manager, bundler runner, and test runner:
  - Dependency management: `bun install` / `bun add` (committing `bun.lock` only).
  - Dev server & production build: `bun --bun run dev` (`bunx --bun vite`) and `bun --bun run build`.
  - Frontend tests & typechecking: `bun test` and `bunx --bun tsc --noEmit`.
- **Backend (`backend/`):** Python 3.12+ managed via `uv` (`uv sync`, `uv run pytest`, `uv run uvicorn`).

---

## 3. Domain Taxonomy: Body Zones, Layering & Garment Attributes

### 3.1 Body-Zone & Layering Slots (`BodySlot`)

Outfits are assembled across a structured body-zone hierarchy where **torso layering depth adapts dynamically** to weather and condition rules:

| `BodySlot` | Cardinality in Outfit | Description & Canonical Categories | Layer Order |
| :--- | :--- | :--- | :--- |
| `headwear` | `0..1` (Optional / Weather-driven) | `cap`, `beanie`, `bucket_hat`, `sun_hat`, `beret`, `visor` | Head (`L1`) |
| `base_top` | `1` (unless `one_piece` active) | `t_shirt`, `tank_top`, `polo`, `dress_shirt`, `blouse`, `henley`, `long_sleeve_tee`, `bodysuit` | Torso Base (`T1`) |
| `mid_layer` | `0..1` (Cool/Cold or style layer) | `crewneck_sweater`, `cardigan`, `hoodie`, `sweatshirt`, `knit_vest`, `quarter_zip`, `fleece`, `overshirt` | Torso Mid (`T2`) |
| `outerwear` | `0..1` (Cold/Rain/Wind or blazer) | `blazer`, `denim_jacket`, `leather_jacket`, `bomber`, `trench_coat`, `rain_shell`, `wool_coat`, `puffer_parka` | Torso Outer (`T3`) |
| `bottom` | `1` (unless `one_piece` active) | `jeans`, `chinos`, `tailored_trousers`, `cargo_pants`, `sweatpants`, `shorts`, `mini_skirt`, `midi_maxi_skirt` | Lower Body (`B1`) |
| `one_piece` | `0..1` (Replaces `base_top` + `bottom`) | `casual_dress`, `cocktail_formal_dress`, `sweater_dress`, `jumpsuit`, `romper` | Full Torso+Lower (`OP1`) |
| `footwear` | `1` (Always required) | `low_top_sneakers`, `athletic_runners`, `chelsea_boots`, `combat_winter_boots`, `loafers`, `oxford_derby`, `heels`, `sandals` | Feet (`F1`) |
| `accessory` | `0..2` (Optional) | `scarf`, `belt`, `tote_crossbody_bag`, `backpack`, `sunglasses`, `necktie` | Accent (`A1`) |

**Structural Layering Invariants:**
1. Either `(base_top AND bottom)` OR `(one_piece)` MUST be scheduled for a complete outfit—never `one_piece` combined with `bottom` or `base_top` (unless an explicit layered styling rule permits cardigan/jacket over `one_piece`).
2. `mid_layer` and `outerwear` may layer over either `base_top` or `one_piece`, provided `outerwear.warmth_weight >= mid_layer.warmth_weight - 1` and `outerwear` is not tighter-fitting than `mid_layer` (e.g., tailored `blazer` cannot layer over bulky `hoodie` unless blazer is tagged `oversized`, or a classic hoodie-under-coat streetwear pairing is active).
3. `footwear` is always required for a complete outfit.

### 3.2 Standardized Garment Attribute Scales

- **`formality` (`int`, `1..5`):**
  - `1`: Lounge / Gym / Sleepwear (`sweatpants`, `athletic_runners`, `tank_top`)
  - `2`: Everyday Casual (`t_shirt`, `hoodie`, `jeans`, `low_top_sneakers`)
  - `3`: Elevated / Smart Casual (`chinos`, `cardigan`, `oxford_shirt`, `loafers`, `chelsea_boots`)
  - `4`: Business / Cocktail (`blazer`, `tailored_trousers`, `dress_shirt`, `cocktail_formal_dress`)
  - `5`: Black-Tie / Formal (`suit_jacket`, `formal_gown`, `oxford_derby`)
- **`warmth_weight` (`int`, `1..5`):**
  - `1`: Ultra-light / Breathable (`tank_top`, `shorts`, `linen_shirt`, `sandals`)
  - `2`: Light (`t_shirt`, `dress_shirt`, `jeans`, `chinos`, `low_top_sneakers`)
  - `3`: Medium (`sweatshirt`, `light_cardigan`, `denim_jacket`, `rain_shell`)
  - `4`: Warm (`wool_sweater`, `fleece`, `leather_jacket`, `chelsea_boots`)
  - `5`: Heavy Winter (`puffer_parka`, `heavy_wool_coat`, `combat_winter_boots`, `beanie`)
- **`pattern` (`enum`):** `solid`, `heathered_textured`, `striped`, `plaid_check`, `graphic_logo`, `floral_print`, `animal_abstract`
- **`weather_traits` (`list[enum]`):** `water_resistant`, `windproof`, `breathable`, `delicate_suede` (excluded in rain/snow), `open_toe` (excluded in cold/rain/snow), `uv_protective`
- **`colors` (`list[OKLCHColor]`, 1 to 3 dominant clusters ordered by area ratio):**
  ```json
  [
    {
      "l": 0.31,
      "c": 0.048,
      "h": 255.4,
      "hex": "#1f2e46",
      "family": "navy",
      "is_neutral": true,
      "ratio": 0.82
    }
  ]
  ```

---

## 4. Database & Vector Schema

All tables include `created_at` and `updated_at` UTC timestamps and enforce tenant isolation via `user_id` foreign keys on every query.

### 4.1 Core Relational & Vector Schema (PostgreSQL + `pgvector` / SQLite Compatible)

```sql
-- Enable pgvector in PostgreSQL environments
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE users (
    id UUID PRIMARY KEY,
    email VARCHAR(320) UNIQUE NOT NULL,
    password_hash VARCHAR(255),                 -- Argon2id; nullable if pure OAuth account
    display_name VARCHAR(120) NOT NULL,
    default_lat DOUBLE PRECISION,               -- Optional saved coords for Open-Meteo
    default_lon DOUBLE PRECISION,
    default_timezone VARCHAR(64) DEFAULT 'UTC',
    ai_features_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE oauth_accounts (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    provider VARCHAR(50) NOT NULL,              -- e.g. 'google', 'github'
    provider_subject VARCHAR(255) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (provider, provider_subject)
);

CREATE TABLE user_llm_configs (
    user_id UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    is_enabled BOOLEAN NOT NULL DEFAULT FALSE,
    base_url VARCHAR(512) NOT NULL,             -- Custom OpenAI-compatible base URL
    api_key_encrypted BYTEA NOT NULL,           -- AES-256-GCM encrypted using server SECRET_KEY
    model_name VARCHAR(128) NOT NULL,
    vision_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE garments (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name VARCHAR(160) NOT NULL,
    brand VARCHAR(120),
    slot VARCHAR(32) NOT NULL,                  -- BodySlot enum
    category VARCHAR(64) NOT NULL,
    colors_json JSONB NOT NULL,                 -- Array of 1..3 OKLCHColor objects
    primary_l REAL NOT NULL,
    primary_c REAL NOT NULL,
    primary_h REAL NOT NULL,
    primary_is_neutral BOOLEAN NOT NULL,
    pattern VARCHAR(32) NOT NULL DEFAULT 'solid',
    formality SMALLINT NOT NULL CHECK (formality BETWEEN 1 AND 5),
    warmth_weight SMALLINT NOT NULL CHECK (warmth_weight BETWEEN 1 AND 5),
    weather_traits_json JSONB NOT NULL DEFAULT '[]',
    seasons_json JSONB NOT NULL DEFAULT '["spring","summer","autumn","winter"]',
    is_available BOOLEAN NOT NULL DEFAULT TRUE, -- Clean vs In-Laundry day-1 toggle
    status VARCHAR(24) NOT NULL DEFAULT 'active', -- 'active' | 'archived'
    original_image_key VARCHAR(512) NOT NULL,   -- EXIF-stripped normalized image
    cutout_image_key VARCHAR(512) NOT NULL,     -- Transparent WebP max 1024px
    thumb_image_key VARCHAR(512) NOT NULL,      -- Transparent WebP max 256px
    source_url VARCHAR(1024),
    scan_confidence REAL NOT NULL DEFAULT 1.0,
    embedding VECTOR(512) NOT NULL,             -- BLOB (float32[512]) in SQLite dev profile

    -- Reserved Hooks for Future Wear Calendar & Cost-Per-Wear Module
    purchase_price_cents INTEGER,
    currency CHAR(3) DEFAULT 'USD',
    acquired_at DATE,
    wear_count INTEGER NOT NULL DEFAULT 0,
    last_worn_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_garments_user_slot_avail ON garments (user_id, slot, is_available, status);
-- HNSW index in PostgreSQL for fast Buy/Not similarity & vibe queries
CREATE INDEX idx_garments_embedding_hnsw ON garments USING hnsw (embedding vector_cosine_ops);

CREATE TABLE staged_scans (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    mode VARCHAR(24) NOT NULL,                  -- 'closet_draft' | 'buy_or_not'
    source_type VARCHAR(24) NOT NULL,           -- 'camera' | 'upload' | 'url'
    source_url VARCHAR(1024),
    crop_box_json JSONB,                        -- Optional {x, y, w, h} normalized [0..1]
    original_image_key VARCHAR(512) NOT NULL,
    cutout_image_key VARCHAR(512) NOT NULL,
    thumb_image_key VARCHAR(512) NOT NULL,
    extracted_attributes_json JSONB NOT NULL,   -- Draft slot, category, OKLCH palette, tags
    scan_confidence REAL NOT NULL,
    llm_refined BOOLEAN NOT NULL DEFAULT FALSE,
    embedding VECTOR(512) NOT NULL,
    buy_not_verdict_json JSONB,                 -- Populated when mode = 'buy_or_not'
    expires_at TIMESTAMPTZ NOT NULL,            -- Auto-cleaned after 24h if uncommitted
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE wishlist_items (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name VARCHAR(160) NOT NULL,
    slot VARCHAR(32) NOT NULL,
    category VARCHAR(64) NOT NULL,
    colors_json JSONB NOT NULL,
    attributes_json JSONB NOT NULL,
    cutout_image_key VARCHAR(512) NOT NULL,
    thumb_image_key VARCHAR(512) NOT NULL,
    source_url VARCHAR(1024),
    price_cents INTEGER,
    currency CHAR(3) DEFAULT 'USD',
    verdict_snapshot_json JSONB NOT NULL,       -- BuyScore, unlock count, duplicates, gap bonus
    notes TEXT,
    embedding VECTOR(512) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE saved_outfits (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name VARCHAR(160),
    conditions_snapshot_json JSONB NOT NULL,    -- Active weather, event, mood, harmony params
    total_score REAL NOT NULL,
    score_breakdown_json JSONB NOT NULL,
    stylist_note TEXT,
    is_favorite BOOLEAN NOT NULL DEFAULT TRUE,

    -- Reserved Hooks for Future Wear Calendar Module
    wear_count INTEGER NOT NULL DEFAULT 0,
    last_worn_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE saved_outfit_items (
    outfit_id UUID NOT NULL REFERENCES saved_outfits(id) ON DELETE CASCADE,
    garment_id UUID NOT NULL REFERENCES garments(id) ON DELETE RESTRICT,
    slot VARCHAR(32) NOT NULL,
    layer_order SMALLINT NOT NULL,
    PRIMARY KEY (outfit_id, garment_id)
);

-- Persistent Global & Per-User Gemini Free-Tier Throttle Ledger
CREATE TABLE llm_usage_events (
    id UUID PRIMARY KEY,
    scope_key VARCHAR(64) NOT NULL,             -- e.g. 'server:gemini-2.5-flash'
    user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    pt_date DATE NOT NULL,                      -- America/Los_Angeles calendar date
    tokens_reserved INTEGER NOT NULL,
    tokens_actual INTEGER,
    status VARCHAR(24) NOT NULL,                -- 'reserved' | 'completed' | 'failed_429' | 'failed_other'
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_llm_usage_scope_created ON llm_usage_events (scope_key, created_at);
CREATE INDEX idx_llm_usage_scope_ptdate ON llm_usage_events (scope_key, pt_date);
CREATE INDEX idx_llm_usage_user_ptdate ON llm_usage_events (scope_key, user_id, pt_date);

CREATE TABLE llm_circuit_state (
    scope_key VARCHAR(64) PRIMARY KEY,
    cooldown_until TIMESTAMPTZ,
    consecutive_429s INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

---

## 5. Non-LLM Garment Scanning & Computer Vision Pipeline

Every scan (whether targeting **Add to Closet** or **Buy/Not**) runs through the deterministic + local ONNX pipeline first and stages a `staged_scans` record.

```mermaid
sequenceDiagram
    participant U as User Browser
    participant A as FastAPI /scans
    participant S as SegFormer + U2Net ONNX
    participant C as OKLCH + Pattern Math
    participant F as FashionCLIP ONNX
    participant T as ThrottleGate + VLM (Optional)

    U->>A: Upload / Camera Photo OR Product URL (+ optional crop_box)
    A->>A: Validate magic bytes, auto-orient, strip all EXIF/GPS
    A->>S: Run SegFormer clothes parser (fallback U2-Net-P if mask < 8%)
    S-->>A: Transparent RGBA cutout + garment class prior
    A->>C: Eroded foreground K-means (k=3) in Oklab -> OKLCH palette & edge density
    A->>F: Compute 512-d image embedding + zero-shot cosine scores across taxonomy prompts
    F-->>A: Predicted slot, category, formality, warmth, traits, scan_confidence
    alt scan_confidence < 0.62 AND auto-refine allowed
        A->>T: Request VLM tie-break with 512px WebP cutout ONLY
        alt Quota available
            T-->>A: Refined JSON tags (llm_refined = true)
        else Throttled or API_KEY unset
            T-->>A: Skip silently (keep local CV tags, status = throttled/disabled)
        end
    end
    A-->>U: Return Interactive Draft Review Card (cutout, swatches, editable chips)
```

### 5.1 Image Ingest, Privacy Sanitization & SSRF-Safe URL Fetching

1. **Direct Upload / Camera Capture (`multipart/form-data`):**
   - Accept `image/jpeg`, `image/png`, `image/webp`, `image/avif` verified via magic-byte header inspection (max `15 MB`).
   - Apply `ImageOps.exif_transpose(img)` so mobile portrait photos keep proper orientation, convert to clean RGB/RGBA buffer, and **discard all EXIF, XMP, IPTC, and GPS metadata blocks** before saving `original_image_key` (`max 1600px` WebP, quality `86`).
2. **SSRF-Hardened Product / Image URL Ingestion:**
   - Validate scheme is strictly `http` or `https`; reject credentials in URL and non-standard ports (allow `80`, `443` only).
   - Resolve hostname DNS and verify **every** returned IPv4/IPv6 address is strictly globally routable (`ip.is_global == True` and not in loopback `127.0.0.0/8`, RFC1918 private ranges, link-local/cloud metadata `169.254.0.0/16`, CGNAT `100.64.0.0/10`, multicast, or IPv6 `::1`, `fc00::/7`, `fe80::/10`). Re-verify on every HTTP redirect (max `3` redirects, `5s` connect/read timeout, `10 MB` response stream cap).
   - If response `Content-Type` starts with `image/*`, ingest directly.
   - If response `Content-Type` is `text/html`, parse `<script type="application/ld+json">` (`@type == "Product"` -> `image`), `<meta property="og:image">`, and `<meta name="twitter:image">`. If multiple product images are discovered, return up to 6 thumbnails for user one-tap selection or automatically select the primary product image.
   - **Strict Anti-Bot Boundary:** Never execute headless browser anti-bot bypasses or CAPTCHA solvers. If a retailer returns `403`, `429`, Cloudflare/CAPTCHA interstitials, or empty image metadata, return HTTP `422` with error code `URL_FETCH_BLOCKED` so the frontend immediately switches to a one-step **"Paste clipboard image or upload screenshot"** prompt.

### 5.2 Interactive Crop & Clothes-Aware ONNX Segmentation

1. **User Crop Box:** If the user drags a bounding box around a target garment (e.g., isolating a jacket on a crowded store rack or mirror selfie), crop the normalized image first (keeping a `5%` context margin). If re-cropping from the Draft Review Card, re-run segmentation on `original_image_key`.
2. **Primary Clothes Parser (`SegFormer-B2-Clothes` INT8 ONNX):**
   - Outputs 18 semantic classes (`0: Background`, `1: Hat`, `4: Upper-clothes`, `5: Skirt`, `6: Pants`, `7: Dress`, `8: Belt`, `9: Left-shoe`, `10: Right-shoe`, `16: Bag`, `17: Scarf`, plus non-garment human classes `Face`, `Hair`, `Arms`, `Legs`).
   - Discard all non-garment human skin/hair/face classes automatically (critical for mirror try-ons!).
   - Group `Left-shoe + Right-shoe` into a unified `footwear` mask.
   - Select the garment class mask with the highest score `area_ratio * center_proximity_weight`.
3. **Fallback Saliency Segmenter (`U2-Net-P` ONNX):**
   - Triggered automatically when SegFormer garment classes cover `< 8%` of the cropped frame (e.g., folded sweaters, unusual flat-lay angles, hats/accessories unrecognized by human-centric parsing).
4. **Cutout Derivatives:**
   - Apply `3x3` morphological closing, `1.5px` alpha edge feathering, tight alpha bounding-box crop (`4%` transparent padding), and store:
     - `cutout_image_key`: transparent WebP (`max 1024px` longest side)
     - `thumb_image_key`: transparent WebP (`max 256px` longest side)
     - On-demand in-memory `512px` transparent WebP buffer when opt-in VLM refinement is invoked.

### 5.3 Perceptual OKLCH Color & Pattern Extraction

1. **Foreground Interior Sampling:**
   - Take pixels with `alpha >= 210` after eroding the binary mask by `3px` (eliminating store hanger edges and background halo bleed), downsampled to at most `12,000` pixels for `< 15ms` deterministic runtime.
2. **Oklab Clustering -> OKLCH Output:**
   - Convert sRGB pixels to linear RGB, then **Oklab `(L, a, b)`**. Run deterministic K-means (`k = 3`, fixed seed `42`) in Cartesian `(L, a, b)` space (avoiding cylindrical hue discontinuity around `0°/360°`).
   - Merge any two clusters whose perceptual distance $\Delta E_{\text{OK}} = \sqrt{(\Delta L)^2 + (\Delta a)^2 + (\Delta b)^2} < 0.045$, discard clusters with pixel share `< 8%`, and re-normalize ratios.
   - Convert cluster centroids to **OKLCH**:
     $$C = \sqrt{a^2 + b^2}, \qquad H = (\operatorname{atan2}(b, a) \cdot \tfrac{180}{\pi}) \bmod 360$$
3. **Neutral vs Chromatic Classification:**
   - A color cluster is marked `is_neutral = True` if:
     - `C < 0.035` (achromatic black, charcoal, gray, silver, white), OR
     - `L < 0.20` and `C < 0.055` (deep ink/obsidian/espresso neutrals), OR
     - `L > 0.90` and `C < 0.055` and `60° <= H <= 110°` (ivory/cream/ecru), OR
     - `0.20 <= L <= 0.42` and `C < 0.065` and `235° <= H <= 270°` (classic dark navy neutral), OR
     - `0.45 <= L <= 0.78` and `C < 0.055` and `55° <= H <= 95°` (beige/stone/khaki neutral).
   - Map `(L, C, H)` deterministically to human color family labels (`black`, `white`, `gray`, `cream`, `beige_khaki`, `brown`, `navy`, `blue`, `teal`, `green`, `olive`, `yellow`, `orange`, `red`, `burgundy`, `pink`, `purple`).
4. **Deterministic Texture/Pattern Signal:**
   - Compute interior grayscale Laplacian variance + color cluster entropy (`H_clusters = -Σ p_i log2(p_i)`). High cluster entropy with interleaved spatial transitions raises prior weight for non-solid patterns (`striped`, `plaid_check`, `floral_print`, `graphic_logo`).

### 5.4 Quantized FashionCLIP (ONNX) Zero-Shot Classification

1. **Startup Prompt Bank Precomputation:**
   - At server startup, encode ensembles of 3–5 prompt templates per taxonomy value (e.g., `"a studio product photo of {label}"`, `"a flat lay clothing photo of {label}"`) using the FashionCLIP text encoder (or ship precomputed `prompt_banks.npz` alongside the INT8 FashionCLIP vision ONNX model so runtime only needs the vision encoder + tiny text encoder for custom queries!).
2. **Single-Pass Vision Inference:**
   - Composite the transparent cutout onto a neutral mid-lightness canvas (`#F2F2F2`, matching e-commerce training distribution), resize to `224x224`, and compute the L2-normalized `512-d` `embedding`.
   - Compute temperature-scaled softmax probabilities (`τ = 0.01`) against each taxonomy bank (`category`, `pattern`, `formality`, `warmth_weight`, `weather_traits`, `season`).
   - Fuse SegFormer's semantic class prior (if SegFormer succeeded) with FashionCLIP's category distribution by restricting or boosting compatible categories (e.g., SegFormer `Footwear` restricts candidate categories to footwear).
   - Define `scan_confidence = 0.65 * P_top1(category) + 0.35 * seg_mask_quality`.

---

## 6. Modular Plugin Architecture & Contracts

All extensibility points live in `backend/app/plugins/protocols.py` and register into `PluginRegistry` during application startup.

### 6.1 Python Plugin Protocols

```python
from typing import Any, Protocol
from pydantic import BaseModel

class ConditionUISchema(BaseModel):
    condition_id: str
    title: str
    icon: str
    json_schema: dict[str, Any]      # JSON Schema rendered dynamically by React ConditionBar
    default_value: dict[str, Any]

class SlotSchedulePolicy(BaseModel):
    required_slots: set[str] = set()
    optional_slots: set[str] = set()
    forbidden_slots: set[str] = set()
    target_torso_warmth: float | None = None
    warmth_tolerance: float = 1.5

class ConditionPlugin(Protocol):
    condition_id: str
    priority: int

    def ui_schema(self) -> ConditionUISchema: ...

    async def resolve_context(
        self, raw_params: dict[str, Any], user_context: dict[str, Any]
    ) -> dict[str, Any]:
        """Enrich raw user inputs (e.g. fetch cached Open-Meteo weather for user coords)."""
        ...

    def adjust_slot_policy(
        self, resolved_ctx: dict[str, Any], policy: SlotSchedulePolicy
    ) -> SlotSchedulePolicy:
        """Activate/forbid layers (e.g. cold weather requires mid_layer or outerwear)."""
        ...

    def allows_garment(self, garment: Any, resolved_ctx: dict[str, Any]) -> tuple[bool, str | None]:
        """Hard filter predicate. Returns (True, None) or (False, exclusion_reason)."""
        ...

    def scoring_directives(self, resolved_ctx: dict[str, Any]) -> dict[str, Any]:
        """Emit target formality bands, OKLCH chroma/contrast targets, or CLIP vibe vector."""
        ...

class RuleScore(BaseModel):
    rule_id: str
    score: float                     # Normalized [0.0, 100.0]
    weight: float
    reasons: list[str]               # Human-readable deterministic bullet points

class ScoringRulePlugin(Protocol):
    rule_id: str
    default_weight: float

    def evaluate(self, items_by_slot: dict[str, Any], directives: dict[str, Any]) -> RuleScore: ...

class FeatureModule(Protocol):
    module_id: str
    def register_routes(self, api_router: Any) -> None: ...
    def subscribe_events(self, event_bus: Any) -> None: ...
```

### 6.2 Day-1 Built-In Condition Plugins

| Plugin ID | Inputs (`raw_params`) | External Call | Hard Constraints (`allows_garment` & `adjust_slot_policy`) | Scoring Directives Emitted |
| :--- | :--- | :--- | :--- | :--- |
| `availability` | `{ "only_clean": true }` (default `true`) | None | Excludes garments with `is_available == False` or `status != 'active'`. | None |
| `weather` | `{ "mode": "live" \| "preset", "lat"?, "lon"?, "temp_c"?, "precip": "none" \| "rain" \| "snow", "windy": bool }` | Open-Meteo `/v1/forecast` (cached 30m by `0.05°` grid; fallback to manual preset on timeout) | Maps `temp_c` to torso warmth target `T_target` (`>=27°C -> 1.5`, `20..26°C -> 2.2`, `14..19°C -> 4.2`, `7..13°C -> 6.5`, `<=6°C -> 8.5`). Activates `mid_layer`/`outerwear`/`headwear` as `temp_c` drops. If `rain`/`snow`: forbids `delicate_suede` & `open_toe`, requires `outerwear` if `<22°C`. | `target_torso_warmth`, `prefer_water_resistant`, `prefer_breathable` |
| `event_type` | `{ "event": "casual" \| "work_office" \| "smart_casual" \| "formal" \| "date_night" \| "athletic_outdoors" \| "lounge" }` | None | Enforces `[min_formality, max_formality]` per item (allowing `±1` tolerance on `outerwear`/`accessory`) and category denylists (e.g., no `sweatpants`/`shorts`/`sandals` for `work_office` or `formal`). | `target_formality`, `max_formality_spread`, `context_clip_vector` |
| `mood` | `{ "mood": "minimalist" \| "bold" \| "cozy" \| "streetwear" \| "classic" \| "dark_academia" \| "coastal_relaxed" }` | None | None (soft steering so user closets never empty unnecessarily). | `target_chroma_range`, `target_lightness_contrast`, `preferred_harmony`, `mood_clip_vector` |
| `color_harmony` | `{ "mode": "auto" \| "neutral_anchor" \| "monochrome" \| "analogous" \| "complementary" \| "high_contrast" }` | None | None | `harmony_mode` override for `color_rule` |

---

## 7. Non-LLM Outfit Combination & Multi-Factor Scoring Engine

### 7.1 Two-Stage Combinatorial Solver

Given a user's closet, optional **locked anchor garment IDs** $A = \{g_1, \dots, g_k\}$, and active condition inputs:

1. **Stage 1 — Slot Planning & Hard Filtering:**
   - Run all active `ConditionPlugin`s to produce a `SlotSchedulePolicy` and per-slot candidate pools.
   - Any locked anchor $g \in A$ bypasses optional condition filters for its own slot (`g.slot`) and pins that slot to `[g]`. If an anchor is a `one_piece`, `base_top` and `bottom` are suppressed; if an anchor is `base_top` or `bottom`, `one_piece` is suppressed.
   - Decide candidate **Structural Templates** (e.g., `Separates: base_top + bottom + footwear [+ mid_layer] [+ outerwear] [+ headwear]` vs `One-Piece: one_piece + footwear [+ outerwear]`).
   - **Closet Gap Handling:** If a *required* slot (e.g. `outerwear` in freezing rain, or `footwear`) has `0` valid candidates in the user's closet, record an `EmptySlotGap(slot, reason)` and solve over the remaining non-empty slots rather than returning zero outfits.

2. **Stage 2 — Pruned Beam Search & Diversity Ranking:**
   - Pre-score individual candidates against unary directives (weather trait fit, target formality proximity, mood CLIP cosine similarity) and retain top `K = 18` items per unlocked slot.
   - Run beam search (`beam_width = 40`) across active slots in order `[base_top/one_piece -> bottom -> footwear -> mid_layer -> outerwear -> headwear -> accessory]`, evaluating full `ScoringRulePlugin`s at each step.
   - Apply **Maximal Marginal Relevance (MMR)** diversity penalty when selecting the top `N` (default `10`) outfits: penalize candidate outfits sharing `> 60%` identical core pieces (`base_top`, `bottom`, `one_piece`, `outerwear`) with an already-selected higher-ranked outfit by `-12 * overlap_ratio`, ensuring visual variety.
   - **Single-Slot Reroll (`/api/v1/outfits/reroll-slot`):** Holds all currently displayed outfit items fixed except `target_slot` and returns the top-ranked replacements for `target_slot` with updated total scores.

### 7.2 Multi-Factor Scoring Formulas (`Total Score ∈ [0, 100]`)

The composite outfit score is the normalized weighted sum of active `ScoringRulePlugin`s:

$$S_{\text{total}} = \frac{\sum_{r} w_r \cdot S_r}{\sum_{r} w_r}$$

Default rule weights and deterministic equations:

1. **Perceptual OKLCH Color & Pattern Harmony (`S_color`, weight `0.30`):**
   - Separate outfit items into **neutrals** (`primary_is_neutral == True`) and **chromatics** (`primary_is_neutral == False`).
   - *Neutral Anchor Principle:* Outfits with `0` or `1` chromatic item (all neutrals, or neutrals + 1 statement color) start at base harmony `92` (`98` if `harmony_mode == "neutral_anchor"` or `mood == "minimalist"`).
   - *Multi-Chromatic Hue Geometry:* For pairs of chromatic items with primary hues $H_i, H_j$ and angular separation $\Delta H = \min(|H_i - H_j|, 360 - |H_i - H_j|)$:
     - **Monochrome / Tonal** ($\Delta H \le 18^\circ$): scores `90` (`+8` if lightness contrast $|\Delta L| \ge 0.18$ so items don't look mismatched-identical).
     - **Analogous** ($18^\circ < \Delta H \le 55^\circ$): scores `88`.
     - **Complementary / Split-Complementary** ($145^\circ \le \Delta H \le 180^\circ$ or $115^\circ \le \Delta H < 145^\circ$): scores `86` (`95` when `mood == "bold"` or `harmony_mode == "complementary"`), penalized by `-15` if *both* items have very high chroma ($C_i > 0.16$ and $C_j > 0.16$) unless `mood == "bold"`.
     - **Awkward Clash Zone** ($65^\circ < \Delta H < 110^\circ$ with both $C > 0.09$): scores `52`.
     - `> 3` distinct chromatic hue families in one outfit incurs a `-18` polychrome clutter penalty (waived by 50% for `mood == "bold"`).
   - *Pattern Clash Penalty:* Count items with high-salience patterns (`striped`, `plaid_check`, `graphic_logo`, `floral_print`, `animal_abstract`). `0` or `1` patterned item = `0` penalty; `2` patterned items = `-22` (`-10` if one is subtle `striped`); `>= 3` patterned items = `-45`.

2. **Thermal & Weather Fit (`S_thermal`, weight `0.25`):**
   - Let $W_{\text{torso}} = \sum_{s \in \{\text{base\_top}, \text{one\_piece}, \text{mid\_layer}, \text{outerwear}\}} \text{warmth\_weight}(g_s)$.
   - Against target torso warmth $T_{\text{target}}$ and tolerance $\sigma_T$ (default `1.5`):
     $$S_{\text{thermal\_base}} = 100 \cdot \exp\!\left(-\frac{(W_{\text{torso}} - T_{\text{target}})^2}{2 \sigma_T^2}\right)$$
   - Add `+8` bonus (capped at `100`) when precipitation is active and `outerwear`/`footwear` carry `water_resistant`, or when `temp_c >= 26°C` and items carry `breathable`.

3. **Formality & Dress-Code Coherence (`S_formality`, weight `0.20`):**
   - Compute mean formality $\bar{f}$ and spread $\Delta f = \max(f_i) - \min(f_i)$ across core slots.
   - Distance from target event formality $f_{\text{target}}$ (if specified): penalty $18 \cdot \max(0, |\bar{f} - f_{\text{target}}| - 0.5)$.
   - Intra-outfit clash penalty: $\max(0, (\Delta f - 1.0) \cdot 25)$ (prevents pairing a formal `oxford_derby` dress shoe with `sweatpants` even when no event filter is selected).

4. **Visual & Mood Embedding Affinity (`S_vibe`, weight `0.25`):**
   - Compute mean pairwise cosine similarity $\bar{c}_{\text{pair}}$ among L2-normalized `512-d` FashionCLIP item embeddings in the outfit, mapped linearly from typical CLIP visual range `[0.55, 0.85]` to `[50, 95]`.
   - When an active `Mood` or `Event` emits a normalized target CLIP text vector $v_{\text{ctx}}$, blend $0.5 \cdot S_{\text{pair}} + 0.5 \cdot \operatorname{scale}(\cos(\bar{e}_{\text{outfit}}, v_{\text{ctx}}))$.

---

## 8. "Buy/Not" Compatibility Feature Specification

The **"Buy/Not"** workflow answers: *"Should I buy this item based on what I already own?"* without polluting the user's active virtual closet.

### 8.1 Ephemeral Lifecycle
1. User scans an item in-store (camera) or online (paste URL / screenshot / upload) on the **Buy/Not** screen (`mode = "buy_or_not"`).
2. User reviews/tweaks the Draft Review Card and taps **"Check Buy / Not"** (or runs directly on confirmation).
3. The scan stays in `staged_scans` (`expires_at = NOW() + INTERVAL '24 hours'`). From the verdict screen, the user can:
   - **Save to Wishlist** (`POST /api/v1/buy-or-not/{scan_id}/wishlist`) -> persists into `wishlist_items` with verdict snapshot & optional price/URL.
   - **Bought It -> Add to Closet** (`POST /api/v1/buy-or-not/{scan_id}/promote`) -> moves into `garments`.
   - **Skip / Discard** -> deletes staged scan (or lets 24h TTL GC purge images & row).

### 8.2 Deterministic "Buy/Not" Verdict Math

Given candidate item $g^*$ and the user's active closet $\mathcal{C}$ (including clean + in-laundry active garments, since purchase value is long-term):

1. **Complete-Outfit Unlock Count ($U$) & Quality ($Q_{\text{top}}$):**
   - Run the Outfit Solver pinning $g^*$ as locked anchor across 3 baseline weather bands compatible with $g^*$'s `warmth_weight` (`mild`, `cool/cold`, `warm`) with `only_clean = False`.
   - Count distinct valid **complete** outfits achieving $S_{\text{total}} \ge 72.0$ (up to cap `20`), and compute the mean score $Q_{\text{top}}$ of the top 5 unlocked outfits.
   - Unlock sub-score:
     $$S_{\text{unlock}} = \min(100,\; 18 \cdot \sqrt{U} \cdot \tfrac{Q_{\text{top}}}{80})$$
   - Special bootstrapping case: if the user's closet has `< 3` items in complementary slots, report `"Closet too small for full outfit count"` and display pairwise compatibility scores against existing pieces instead of penalizing $U$.

2. **Duplicate / Redundancy Score ($R \in [0, 1]$):**
   - Compare $g^*$ against every existing closet item $g \in \mathcal{C}$ in the **same `slot`**:
     $$\operatorname{Sim}(g^*, g) = 0.50 \cdot \max(0, \cos(e_{g^*}, e_g)) + 0.35 \cdot \exp\!\left(-\frac{\Delta E_{\text{OK}}(g^*, g)}{0.075}\right) + 0.15 \cdot \mathbb{I}[\text{category}(g^*) = \text{category}(g)]$$
   - Let $R = \max_{g \in \mathcal{C}_{\text{slot}}} \operatorname{Sim}(g^*, g)$, and collect all near-duplicates with $\operatorname{Sim}(g^*, g) \ge 0.85$.

3. **Closet Gap Bonus ($B_{\text{gap}} \in [0, 20]$):**
   - Build the user's coverage counts across `(slot, formality_tier [casual 1..2 | smart 3 | formal 4..5], warmth_tier [light 1..2 | mid 3 | heavy 4..5])`.
   - If $g^*$'s cell currently has `0` items in $\mathcal{C}$ AND $U \ge 1$: $B_{\text{gap}} = +18$. If cell has `1` item: $B_{\text{gap}} = +8$. Otherwise `0`.

4. **Composite `BuyScore` & Verdict Classification:**
   - Redundancy penalty:
     $$P_{\text{dup}} = \begin{cases} 0 & \text{if } R < 0.80 \\ 220 \cdot (R - 0.80) & \text{if } 0.80 \le R \le 0.95 \\ 35 & \text{if } R > 0.95 \end{cases}$$
   - Final score:
     $$\text{BuyScore} = \operatorname{clamp}_{[0, 100]}\!\left(0.85 \cdot S_{\text{unlock}} + B_{\text{gap}} - P_{\text{dup}}\right)$$
   - Verdict tiers:
     - **`STRONG_BUY`**: $\text{BuyScore} \ge 70$ and $U \ge 3$ and $R < 0.86$
     - **`CONDITIONAL_BUY`**: $45 \le \text{BuyScore} < 70$ (or $U \ge 3$ despite high similarity $R \ge 0.86$, labeled *"Matches well, but overlaps with items you own"*)
     - **`SKIP`**: $\text{BuyScore} < 45$ (labeled either *"Low versatility with current closet"* if $U \le 1$ or *"Redundant duplicate"* if $R \ge 0.88$)

---

## 9. OpenAI-Compatible AI Layer & Gemini Free-Tier "Throttle Mode"

### 9.1 Provider & Environment Configuration

The backend uses the standard `openai` Python `AsyncOpenAI` client so it works seamlessly with Google AI Studio's Gemini OpenAI-compatible endpoint or any OpenAI/vLLM/Ollama/OpenRouter endpoint.

| Environment Variable | Default Value | Purpose |
| :--- | :--- | :--- |
| `API_KEY` | `""` (unset) | Server-wide API key (tested directly against Google AI Studio Gemini endpoints when set). |
| `LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | Default Gemini OpenAI-compatibility endpoint. |
| `LLM_MODEL` | `gemini-2.5-flash` | Default free-tier eligible multimodal model ID. |
| `THROTTLE_MODE` | `free_tier` | `free_tier` (enforced by default whenever `API_KEY` is used), `custom`, or `off`. |
| `THROTTLE_RPM_LIMIT` | `8` | Global sliding 60-second Requests-Per-Minute cap (~80% safety margin under typical AI Studio free-tier Flash limits). |
| `THROTTLE_TPM_LIMIT` | `150000` | Global sliding 60-second Tokens-Per-Minute cap. |
| `THROTTLE_RPD_LIMIT` | `200` | Global daily Requests-Per-Day cap, resetting strictly at **00:00:00 `America/Los_Angeles` (Midnight PT)**. |
| `THROTTLE_USER_RPD_LIMIT` | `20` | Per-user daily fair-share cap on the shared server `API_KEY` so one user cannot exhaust global daily quota. |
| `THROTTLE_CIRCUIT_BASE_SEC` | `60` | Initial cool-off duration if upstream returns HTTP `429 RESOURCE_EXHAUSTED`. |

> **AI Studio Free-Tier Privacy Guardrail:** Because Google AI Studio's unpaid tier may review prompts/media for model improvement, the UI Settings page displays a clear disclosure when using the server free-tier `API_KEY`, allows per-user opt-out (`ai_features_enabled = False`), and never transmits raw uncropped images or EXIF data.

### 9.2 Strictly Scoped Optional LLM Tasks

1. **Stylist Explanation (`text-only`, ~350–600 tokens):** Given structured outfit JSON + deterministic `RuleScore` breakdown (or `BuyScore` breakdown), generate a concise 2–3 sentence human stylist tip.
2. **Free-Text Prompt -> Modular Condition Parser (`text-only`, ~300–500 tokens):** Translates natural-language user requests (e.g., *"rainy gallery opening on Friday, moody minimalist vibe"*) into validated JSON parameters for the registered `ConditionPlugin`s (`weather`, `event_type`, `mood`, `color_harmony`). When throttled/disabled, falls back to a deterministic keyword/synonym lexer.
3. **Low-Confidence Scan Refinement (`multimodal`, ~600–900 tokens):** Sends **only the `512px` transparent WebP cutout** to resolve ambiguous garment category, pattern, formality, and warmth tags into strict JSON schema when `scan_confidence < 0.62` or user clicks **"Refine with AI"**.

### 9.3 Persistent Throttle Gate State Machine

```mermaid
stateDiagram-v2
    [*] --> ResolveKey: LLM Enhancement Requested
    ResolveKey --> UserBYOK: User has active encrypted BYOK
    ResolveKey --> DisabledFallback: No BYOK and server API_KEY unset
    ResolveKey --> CheckCircuit: Using server API_KEY (Throttle Mode ON)

    UserBYOK --> CallUpstream: Bypass server Gemini bucket

    CheckCircuit --> ThrottledFallback: cooldown_until > now_utc
    CheckCircuit --> AtomicQuotaCheck: Circuit closed

    AtomicQuotaCheck --> ThrottledFallback: RPM >= 8 OR TPM + est > 150k OR Global RPD >= 200 (PT day) OR User RPD >= 20
    AtomicQuotaCheck --> CallUpstream: Atomically insert 'reserved' usage row

    CallUpstream --> ReconcileSuccess: HTTP 200 OK (update tokens_actual)
    CallUpstream --> TripCircuitFallback: HTTP 429 RESOURCE_EXHAUSTED (set cooldown_until = now + exp_backoff_jitter)
    CallUpstream --> ErrorFallback: Timeout (>8s) or 5xx

    DisabledFallback --> ReturnDeterministic: ai_status = "disabled"
    ThrottledFallback --> ReturnDeterministic: ai_status = "throttled"
    TripCircuitFallback --> ReturnDeterministic: ai_status = "throttled"
    ErrorFallback --> ReturnDeterministic: ai_status = "degraded"
    ReconcileSuccess --> ReturnEnhanced: ai_status = "enhanced"
```

**Atomic Quota Reservation Rules:**
1. **Midnight Pacific Reset:** Daily `pt_date` MUST be computed using IANA timezone `America/Los_Angeles` (`datetime.now(ZoneInfo("America/Los_Angeles")).date()`), matching Google AI Studio's daily quota reset boundary across PST/PDT daylight-saving transitions.
2. **Pre-Flight Token Estimation:**  
   `tokens_reserved = ceil(len(prompt_json) / 3.5) + (260 if has_512px_cutout else 0) + max_completion_tokens`.
3. **Concurrency Safety:** Reservation executes inside a short database transaction (`SELECT COUNT(*), COALESCE(SUM(COALESCE(tokens_actual, tokens_reserved)), 0)` over `created_at >= NOW() - INTERVAL '60 seconds'` and over `pt_date = :today_pt`, serialized per `scope_key` via `pg_advisory_xact_lock(hashtext(scope_key))` in Postgres or `BEGIN IMMEDIATE` in SQLite) so multiple workers or rapid taps can never overshoot RPM/TPM/RPD caps.
4. **Zero Blocking Retries on `429`:** Interactive user requests never sleep/retry on `429`. Any upstream `429` increments `consecutive_429s`, sets `cooldown_until = NOW() + min(900, 60 * 2^(consecutive_429s - 1)) * uniform(0.85, 1.15)`, and immediately returns the deterministic non-LLM response with a subtle UI badge (`"Local Mode · AI quota cooling down"`).

---

## 10. REST API Contract (`/api/v1`)

All protected endpoints require `Authorization: Bearer <jwt>` or an `HttpOnly` `SameSite=Lax` session cookie (paired with `X-CSRF-Token` header on state-mutating cookie requests).

| Method & Path | Purpose | Key Request / Response Fields |
| :--- | :--- | :--- |
| `POST /api/v1/auth/register` | Create user account | `{ email, password, display_name }` -> `{ user, access_token }` |
| `POST /api/v1/auth/login` | Authenticate user | `{ email, password }` -> sets cookie / returns `{ user, access_token }` |
| `POST /api/v1/auth/logout` | Clear session | `204 No Content` |
| `GET /api/v1/auth/me` | Current user profile & preferences | `{ id, email, display_name, default_lat, default_lon, ai_features_enabled }` |
| `POST /api/v1/scans` | Upload/Camera or URL scan into staging | `multipart/form-data` (`file` or `source_url`, `mode`: `closet_draft` \| `buy_or_not`, optional `crop_box`) -> `StagedScanResponse` + `ai_status` |
| `PATCH /api/v1/scans/{scan_id}/crop` | Re-crop & re-run local segmentation/CV | `{ crop_box: {x, y, w, h} }` -> updated `StagedScanResponse` |
| `POST /api/v1/scans/{scan_id}/refine-ai` | Manual user tap to refine draft via VLM | Sends `512px` cutout through `ThrottleGate` -> updated `StagedScanResponse` + `ai_status` |
| `POST /api/v1/scans/{scan_id}/commit` | Save reviewed draft into virtual closet | `{ name, slot, category, colors, pattern, formality, warmth_weight, weather_traits, purchase_price_cents? }` -> `GarmentResponse` |
| `GET /api/v1/garments` | List user's closet items | Filters: `slot`, `category`, `is_available`, `season`, `status`, `q` |
| `PATCH /api/v1/garments/{id}` | Edit tags or toggle Clean/Laundry (`is_available`) | Partial garment update -> `GarmentResponse` |
| `DELETE /api/v1/garments/{id}` | Archive or permanently delete garment + blobs | `?hard=false` (default archives if referenced by saved outfits) |
| `GET /api/v1/conditions` | List registered modular `ConditionPlugin` UI schemas | `[ConditionUISchema, ...]` for dynamic frontend rendering |
| `POST /api/v1/conditions/parse-prompt` | Translate free-text vibe/query into condition JSON | `{ prompt }` -> `{ conditions: {...}, ai_status }` (LLM or deterministic lexer fallback) |
| `POST /api/v1/outfits/generate` | Generate ranked outfit combinations | `{ anchor_garment_ids: [], conditions: {...}, limit: 10, include_ai_note: false }` -> `{ outfits: [...], closet_gaps: [...], resolved_weather?, ai_status }` |
| `POST /api/v1/outfits/reroll-slot` | Swap a single unlocked slot in an outfit | `{ current_items_by_slot: {...}, target_slot: "footwear", conditions: {...} }` -> `{ alternatives: [...] }` |
| `POST /api/v1/outfits` | Save generated outfit to Lookbook | `{ name, garment_ids_by_slot, conditions_snapshot, total_score, score_breakdown }` |
| `GET /api/v1/outfits` | List saved Lookbook outfits | Paginated list with item thumbnails & score breakdown |
| `POST /api/v1/buy-or-not/{scan_id}/evaluate` | Run Buy/Not analysis on staged scan | Optional `{ attribute_overrides }` -> `{ verdict, buy_score, unlocked_count, sample_outfits, duplicates, gap_bonus_reason, stylist_note?, ai_status }` |
| `POST /api/v1/buy-or-not/{scan_id}/wishlist` | Save Buy/Not scan to Wishlist | `{ name?, price_cents?, source_url?, notes? }` -> `WishlistItemResponse` |
| `POST /api/v1/buy-or-not/{scan_id}/promote` | Bought item -> move directly to Closet | Garment override payload -> `GarmentResponse` |
| `GET /api/v1/wishlist` | List saved Wishlist items | Returns items + stored Buy/Not verdict snapshots |
| `GET /api/v1/settings/llm-status` | Live Throttle Mode telemetry & BYOK status | `{ mode, provider_active, rpm_remaining, rpd_user_remaining, rpd_global_remaining, pt_resets_at, circuit_open, byok_configured }` |
| `PUT /api/v1/settings/byok` | Save/update/clear user's encrypted BYOK | `{ is_enabled, base_url, api_key?, model_name, vision_enabled }` (never echoes raw `api_key` back!) |

---

## 11. Frontend UX Specification (Mobile-First Web App)

1. **Bottom / Sidebar Navigation (5 Primary Destinations):**
   - **Closet:** Filterable grid by `BodySlot` tabs + one-tap **Clean / In-Laundry** pill toggle on every garment card + color family & formality filters.
   - **Scan (`+` Primary Action):** Unified sheet with 3 tabs: **Camera** (`<input accept="image/*" capture="environment">` + live `getUserMedia` viewfinder), **Upload / Paste** (`Ctrl/Cmd+V` clipboard listener + drag-drop), and **Product URL**. Includes interactive drag-to-crop overlay and the **Draft Review Card** (toggle transparent cutout vs original, OKLCH color swatches with color picker override, slot/category dropdown, warmth/formality sliders, confidence badge, and `"Refine with AI"` button).
   - **Generator (Style Me):**
     - **Anchor Tray:** Tap `"Style with..."` from any closet card or pick `0..N` anchor items.
     - **Modular Condition Bar:** Auto-rendered from `GET /api/v1/conditions` (Live Weather pill showing °C + rain icon with manual override popover, Event chip selector, Mood chip selector, Color Harmony selector, Clean-only switch, plus optional free-text prompt bar).
     - **Outfit Card & Slot Stack:** Displays stacked visual garment cutouts per active slot. Each slot has a **Lock/Unlock pin** and a **Reroll (`↻`)** button. Includes an expandable **"Why this works (Score: 87/100)"** drawer showing Color, Thermal, Formality, and Vibe sub-scores + any **"Closet Gap"** callout banner.
   - **Buy / Not:** Dedicated in-store & online shopping scanner -> displays big color-coded verdict badge (`Strong Buy` green / `Conditional Buy` amber / `Skip` coral), `N Complete Outfits Unlocked` interactive carousel, **"Similar Items You Already Own"** side-by-side duplicate alert card, and sticky action bar (**Save to Wishlist** | **Bought -> Add to Closet**).
   - **Lookbook & Wishlist:** Tabs for saved favorite outfits and saved prospective purchases, plus **Settings** (location for weather, AI toggle, live Gemini Free-Tier Quota meter, and BYOK form).
2. **Non-Intrusive Throttle Status Indicator:**
   - Whenever an optional AI feature degrades to deterministic local mode due to Throttle Mode (`rpm_cap`, `rpd_cap`, `user_daily_cap`, `circuit_open`), display a subtle pill tooltip (`"Local Engine · Free-tier AI quota paused until reset"`)—never an error modal or broken spinner.

---

## 12. Reserved Hooks for Future Module: Wear Calendar, Outfit History & Cost-Per-Wear

To ensure the priority future module (**Wear Calendar, Outfit History & Cost-Per-Wear Analytics**) plugs in cleanly without schema migrations on existing core columns or rewrites to the solver:

1. **Pre-Provisioned v1 Columns:**
   - `garments`: `purchase_price_cents`, `currency`, `acquired_at`, `wear_count`, `last_worn_at`
   - `saved_outfits`: `wear_count`, `last_worn_at`
2. **Domain Events Emitted in v1 (`DomainEventBus`):**
   - `garment.created`, `garment.updated`, `garment.archived`
   - `outfit.generated`, `outfit.saved`
   - Future event reserved: `outfit.logged_worn(user_id, worn_date, garment_ids, outfit_id?)`
3. **Drop-In Extension Contract for v2 `wear_analytics` Plugin:**
   - Adds `wear_logs (id, user_id, worn_date, saved_outfit_id, notes)` + `wear_log_items (wear_log_id, garment_id)`.
   - Subscribes to `outfit.logged_worn` to atomically increment `wear_count` and update `last_worn_at`.
   - Registers a `RecencyCondition` (`ConditionPlugin`, id `"avoid_recently_worn"`) that reads `garment.last_worn_at` to penalize or exclude items worn within the past `X` days—requiring **zero changes** to `OutfitSolver` or React's dynamic `ConditionBar`!
   - Exposes `cost_per_wear = purchase_price_cents / max(1, wear_count)` analytics cards.

---

## 13. Non-Functional Requirements: Security, Performance & Reliability

- **Latency Budgets (CPU-Only Host, No GPU Required):**
  - ONNX models (`SegFormer-B2-Clothes` INT8 + `U2-Net-P` + `FashionCLIP` INT8) loaded as process-wide singletons with `intra_op_num_threads` bounded; total RSS footprint `< 900 MB`.
  - End-to-end local garment scan (`12MP` mobile photo -> EXIF strip -> segmentation -> OKLCH -> FashionCLIP draft): **p95 `< 2.5s`** on 4-core CPU.
  - Outfit generation across a `300`-garment closet with 5 active conditions: **p95 `< 80ms`**.
  - "Buy/Not" evaluation across a `300`-garment closet: **p95 `< 180ms`**.
- **Security Hardening Checklist:**
  - Passwords hashed with `Argon2id`; BYOK API keys encrypted at rest with `AES-256-GCM` derived via HKDF from `SECRET_KEY` and masked in logs/responses.
  - Strict tenant scoping (`WHERE user_id = :current_user_id`) enforced at the repository layer so cross-tenant UUID guessing always returns `404`.
  - Image upload magic-byte verification, pixel bomb protection (`Image.MAX_IMAGE_PIXELS = 36_000_000`), complete EXIF/GPS stripping, and DNS-pinning SSRF protection on URL fetches.

---

## 14. Phased Implementation Milestones & Acceptance Criteria

Coding agents implementing this specification SHOULD execute in the following verifiable milestones:

### Milestone 1 — Foundation, Auth & Dual-Profile Persistence
- Scaffold `backend/` (`uv`, FastAPI, SQLAlchemy 2.0, Alembic) and `frontend/` (**Bun** runtime & package manager with `bun.lock`, Vite executed via `bun --bun`, React, TypeScript, Tailwind — do not use Node/npm).
- Implement `users`, `oauth_accounts`, `user_llm_configs`, `garments`, `staged_scans`, `wishlist_items`, `saved_outfits`, and throttle tables with Postgres/`pgvector` + SQLite/NumPy dev parity.
- Implement Argon2id registration/login, JWT/HttpOnly cookie auth, AES-GCM BYOK storage, and `StorageBackend` (local disk + S3 adapter).
- **Acceptance Check:** Multi-user isolation tests pass (User A cannot read/modify User B's closet or settings); BYOK round-trip encryption verified; zero-external-service `pytest` suite runs cleanly on SQLite and `bun --bun run build` / `bun test` succeed in `frontend/`.

### Milestone 2 — Non-LLM Vision & Garment Scanning Pipeline
- Implement `scripts/download_models.py` + mock/lightweight test double fixture mode for fast CI runs.
- Build EXIF/GPS stripper, SSRF-hardened URL image fetcher (OpenGraph/JSON-LD + direct image + clean `URL_FETCH_BLOCKED` fallback), interactive crop handler, SegFormer + U2-Net-P segmentation, Oklab/OKLCH K-means color clustering, and FashionCLIP zero-shot attribute extraction.
- Build `/api/v1/scans/*` and `/api/v1/garments/*` endpoints.
- **Acceptance Check:** Automated tests verify GPS EXIF removal, private/loopback IP SSRF rejection (`127.0.0.1`, `169.254.169.254`, `10.x.x.x`, redirects), accurate OKLCH extraction on synthetic color swatches, and transparent WebP cutout generation.

### Milestone 3 — Plugin Registries, Day-1 Conditions & Outfit Combination Solver
- Implement `PluginRegistry`, the 5 built-in `ConditionPlugin`s (`availability`, `weather` with cached Open-Meteo + manual fallback, `event_type`, `mood`, `color_harmony`), and the 4 `ScoringRulePlugin`s (`color_rule`, `thermal_rule`, `formality_rule`, `vibe_rule`).
- Implement beam-search `OutfitSolver` with multi-anchor locking, MMR diversity, single-slot reroll, partial-outfit `"Closet Gap"` detection, and Lookbook CRUD.
- **Acceptance Check:** Unit & property tests prove: (1) laundry items excluded when `only_clean=true`, (2) cold/rain conditions schedule outerwear + exclude `delicate_suede`/`open_toe`, (3) locked anchors always appear in results, (4) missing required slots return partial outfits with explicit gap notices, and (5) solver completes `< 80ms` on a synthetic 300-item fixture closet.

### Milestone 4 — "Buy/Not" Engine & Wishlist Workflow
- Implement ephemeral `buy_or_not` evaluation calculating complete-outfit unlock count $U$, duplicate similarity $R$ (FashionCLIP cosine + OKLCH $\Delta E_{\text{OK}}$), closet gap bonus $B_{\text{gap}}$, and `STRONG_BUY` / `CONDITIONAL_BUY` / `SKIP` verdicts.
- Implement Wishlist promotion, Closet promotion, and 24-hour expired staging cleanup task.
- **Acceptance Check:** Tests verify an exact/near-duplicate navy sweater triggers duplicate warning & `SKIP`/`CONDITIONAL_BUY`, a high-versatility neutral blazer filling an empty formal outerwear gap triggers `STRONG_BUY` with sample unlocked outfits, and staged scans never appear in active closet queries prior to promotion.

### Milestone 5 — Gemini OpenAI-Compatible Client & Free-Tier Throttle Mode
- Implement `ThrottleGate` backed by `llm_usage_events` and `llm_circuit_state` using `America/Los_Angeles` midnight-PT daily resets, sliding 60s RPM/TPM checks, per-user daily sub-quotas, and `429` exponential backoff circuit breaker.
- Wire opt-in LLM tasks (stylist note, free-text condition parser with deterministic lexer fallback, and `512px`-cutout scan refinement) + `/api/v1/settings/llm-status`.
- **Acceptance Check:** Deterministic clock-mocked tests prove: (1) 9th request in 60s (at `8 RPM` default) does NOT call upstream and returns non-LLM fallback with `ai_status="throttled"`, (2) `200 RPD` cap resets accurately across `23:59:59 -> 00:00:01 America/Los_Angeles`, (3) simulated upstream HTTP `429` trips circuit breaker and degrades gracefully with zero HTTP 500/429 leaked to end-users, and (4) live smoke test works when `API_KEY` is provided.

### Milestone 6 — Mobile-First React Frontend (Bun) & End-to-End Integration
- Build responsive React/TypeScript UI on **Bun**: Auth views, Closet grid with Clean/Laundry toggle, Camera/Upload/URL Scanner with interactive drag-to-crop & Draft Review Card, schema-driven Condition Bar, Outfit Generator with lock/reroll & Score Breakdown drawer, Buy/Not Verdict & Duplicate comparison UI, Lookbook, Wishlist, and Settings/Quota dashboard.
- **Acceptance Check:** Frontend component/unit tests (`bun test`), typechecks (`bunx --bun tsc --noEmit`), production bundle (`bun --bun run build`), and end-to-end user journeys pass (register -> scan wardrobe -> toggle laundry -> generate weather/mood outfits -> reroll shoes -> run Buy/Not on candidate jacket -> save to wishlist -> verify throttled badge behavior).
