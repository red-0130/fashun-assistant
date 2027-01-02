const UNSAFE_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);

export class ApiError extends Error {
  status: number;
  code?: string;
  detail: string;

  constructor(status: number, detail: string, code?: string) {
    super(detail || `API ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

export function readCookie(cookieHeader: string, name: string): string | null {
  for (const part of cookieHeader.split(";")) {
    const [rawKey, ...rest] = part.trim().split("=");
    if (rawKey === name) {
      return decodeURIComponent(rest.join("="));
    }
  }
  return null;
}

export function buildHeaders(init: RequestInit = {}, cookieHeader = ""): Headers {
  const headers = new Headers(init.headers);
  const method = (init.method ?? "GET").toUpperCase();
  if (UNSAFE_METHODS.has(method) && !headers.has("X-CSRF-Token")) {
    const csrf = readCookie(cookieHeader, "csrf_token");
    if (csrf) {
      headers.set("X-CSRF-Token", csrf);
    }
  }
  if (typeof init.body === "string" && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  return headers;
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const cookieHeader = typeof document !== "undefined" ? document.cookie : "";
  const resp = await fetch(path, {
    ...init,
    credentials: "include",
    headers: buildHeaders(init, cookieHeader),
  });

  if (!resp.ok) {
    let detail = resp.statusText || `API ${resp.status}`;
    let code: string | undefined;
    try {
      const contentType = resp.headers.get("content-type") ?? "";
      if (contentType.includes("application/json")) {
        const data = (await resp.json()) as Record<string, unknown>;
        if (typeof data.detail === "string") {
          detail = data.detail;
        } else if (data.detail != null) {
          detail = JSON.stringify(data.detail);
        } else if (typeof data.message === "string") {
          detail = data.message;
        }
        if (typeof data.code === "string") {
          code = data.code;
        }
      } else {
        const text = await resp.text();
        if (text.trim()) {
          detail = text.trim();
        }
      }
    } catch {
      // Keep fallback statusText detail
    }
    throw new ApiError(resp.status, detail, code);
  }

  if (resp.status === 204) {
    return undefined as T;
  }

  return (await resp.json()) as T;
}

export function blobUrl(key: string, rev?: string | number): string {
  return `/api/v1/blobs/${encodeURI(key)}${rev ? `?v=${rev}` : ""}`;
}

/* ---------- Domain Constants (matching backend/app/vision/fashion_clip.py) ---------- */

export const BODY_SLOTS = [
  "headwear",
  "base_top",
  "mid_layer",
  "outerwear",
  "bottom",
  "one_piece",
  "footwear",
  "accessory",
] as const;

export type BodySlot = (typeof BODY_SLOTS)[number];

export const SLOT_CATEGORIES: Record<BodySlot, readonly string[]> = {
  headwear: ["cap", "beanie", "bucket_hat", "sun_hat", "beret", "visor"],
  base_top: [
    "t_shirt",
    "tank_top",
    "polo",
    "dress_shirt",
    "blouse",
    "henley",
    "long_sleeve_tee",
    "bodysuit",
  ],
  mid_layer: [
    "crewneck_sweater",
    "cardigan",
    "hoodie",
    "sweatshirt",
    "knit_vest",
    "quarter_zip",
    "fleece",
    "overshirt",
  ],
  outerwear: [
    "blazer",
    "denim_jacket",
    "leather_jacket",
    "bomber",
    "trench_coat",
    "rain_shell",
    "wool_coat",
    "puffer_parka",
  ],
  bottom: [
    "jeans",
    "chinos",
    "tailored_trousers",
    "cargo_pants",
    "sweatpants",
    "shorts",
    "mini_skirt",
    "midi_maxi_skirt",
  ],
  one_piece: [
    "casual_dress",
    "cocktail_formal_dress",
    "sweater_dress",
    "jumpsuit",
    "romper",
  ],
  footwear: [
    "low_top_sneakers",
    "athletic_runners",
    "chelsea_boots",
    "combat_winter_boots",
    "loafers",
    "oxford_derby",
    "heels",
    "sandals",
  ],
  accessory: [
    "scarf",
    "belt",
    "tote_crossbody_bag",
    "backpack",
    "sunglasses",
    "necktie",
  ],
};

export const PATTERNS = [
  "solid",
  "heathered_textured",
  "striped",
  "plaid_check",
  "graphic_logo",
  "floral_print",
  "animal_abstract",
] as const;

export type PatternLiteral = (typeof PATTERNS)[number];

export const WEATHER_TRAITS = [
  "water_resistant",
  "windproof",
  "breathable",
  "delicate_suede",
  "open_toe",
  "uv_protective",
] as const;

export type WeatherTraitLiteral = (typeof WEATHER_TRAITS)[number];

export const SEASONS = ["spring", "summer", "autumn", "winter"] as const;

export type SeasonLiteral = (typeof SEASONS)[number];

/* ---------- Auth & LLM Types ---------- */

export interface User {
  id: string;
  email: string;
  display_name: string;
  default_lat: number | null;
  default_lon: number | null;
  default_currency: string;
  ai_features_enabled: boolean;
}

export interface BYOKConfig {
  is_enabled: boolean;
  base_url: string;
  model_name: string;
  vision_enabled: boolean;
  has_api_key: boolean;
}

export interface ImageGenConfig {
  is_enabled: boolean;
  base_url: string;
  model_name: string;
  has_api_key: boolean;
}

export interface LLMStatus {
  mode: string;
  provider_active: boolean;
  rpm_remaining: number;
  rpd_user_remaining: number;
  rpd_global_remaining: number;
  pt_resets_at: string;
  circuit_open: boolean;
  byok_configured: boolean;
  ai_features_enabled: boolean;
  vision_configured: boolean;
  image_gen_configured?: boolean;
}

/* ---------- Closet & Scanner Types ---------- */

export interface ColorSwatch {
  hex: string;
  ratio: number;
  l?: number | null;
  c?: number | null;
  h?: number | null;
  family?: string | null;
  is_neutral?: boolean | null;
}

export interface Garment {
  id: string;
  user_id: string;
  name: string;
  brand: string | null;
  slot: string;
  category: string;
  colors_json: ColorSwatch[];
  primary_l: number;
  primary_c: number;
  primary_h: number;
  primary_is_neutral: boolean;
  pattern: string;
  formality: number;
  warmth_weight: number;
  weather_traits_json: string[];
  seasons_json: string[];
  purchase_price_cents: number | null;
  currency: string | null;
  is_available: boolean;
  status: string;
  original_image_key: string;
  cutout_image_key: string;
  thumb_image_key: string;
  image_flattened?: boolean;
  source_url: string | null;
  scan_confidence: number;
  created_at: string;
  updated_at: string;
}

export interface GarmentRefineResponse {
  ai_status: string;
  attributes: Record<string, unknown>;
}

export interface CropBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface StagedScan {
  id: string;
  user_id: string;
  mode: string;
  source_type: string;
  source_url: string | null;
  crop_box_json: CropBox | null;
  original_image_key: string;
  cutout_image_key: string;
  thumb_image_key: string;
  image_flattened?: boolean;
  extracted_attributes_json: Record<string, unknown>;
  scan_confidence: number;
  llm_refined: boolean;
  buy_not_verdict_json: BuyOrNotVerdict | null;
  expires_at: string;
  created_at: string;
  ai_status: string;
}

/* ---------- Outfits & Conditions Types ---------- */

export interface ConditionUISchema {
  condition_id: string;
  title: string;
  icon: string;
  json_schema: Record<string, unknown>;
  default_value: unknown;
}

export interface EmptySlotGap {
  slot: string;
  reason: string;
}

export interface GeneratedOutfit {
  items_by_slot: Record<string, Garment>;
  total_score: number;
  score_breakdown: Record<string, Record<string, unknown>>;
  is_complete: boolean;
  template: string;
}

export interface GenerateOutfitsResponse {
  outfits: GeneratedOutfit[];
  closet_gaps: EmptySlotGap[];
  resolved_weather: Record<string, unknown> | null;
  stylist_note: string | null;
  ai_status: string;
}

export interface RerollSlotResponse {
  target_slot: string;
  alternatives: GeneratedOutfit[];
}

export interface SavedOutfitItem {
  garment_id: string;
  slot: string;
  layer_order: number;
  garment: Garment;
}

export interface SavedOutfit {
  id: string;
  user_id: string;
  name: string | null;
  conditions_snapshot_json: Record<string, unknown>;
  total_score: number;
  score_breakdown_json: Record<string, unknown>;
  stylist_note: string | null;
  is_favorite: boolean;
  items: SavedOutfitItem[];
  created_at: string;
}

/* ---------- Buy-or-Not & Wishlist Types ---------- */

export type VerdictLabel = "STRONG_BUY" | "CONDITIONAL_BUY" | "SKIP";

export interface RuleScore {
  rule_id: string;
  score: number;
  weight: number;
  reasons: string[];
}

export interface SampleOutfitItem {
  id: string;
  name: string;
  slot: string;
  category: string;
  thumb_image_key: string;
  is_candidate: boolean;
}

export interface SampleOutfit {
  temp_c: number;
  event: string;
  total_score: number;
  template: string;
  items_by_slot: Record<string, SampleOutfitItem>;
  score_breakdown: Record<string, RuleScore>;
}

export interface BuyOrNotDuplicate {
  garment_id: string;
  name: string;
  slot: string;
  category: string;
  thumb_image_key: string;
  similarity: number;
  delta_e: number;
  cosine_similarity: number;
}

export interface PairwiseCompatibilityItem {
  garment_id: string;
  name: string;
  slot: string;
  category: string;
  thumb_image_key: string;
  score: number;
}

export interface BuyOrNotScoreBreakdown {
  unlock_score: number;
  top_quality: number;
  gap_bonus: number;
  duplicate_penalty: number;
  redundancy_score: number;
}

export interface BuyOrNotVerdict {
  verdict: VerdictLabel;
  verdict_reason: string;
  buy_score: number;
  unlocked_count: number;
  sample_outfits: SampleOutfit[];
  duplicates: BuyOrNotDuplicate[];
  redundancy_score: number;
  gap_bonus: number;
  gap_bonus_reason: string | null;
  is_bootstrapping: boolean;
  pairwise_compatibility: PairwiseCompatibilityItem[];
  score_breakdown: BuyOrNotScoreBreakdown;
  stylist_note: string | null;
  ai_status: string;
}

export interface WishlistItem {
  id: string;
  user_id: string;
  name: string;
  slot: string;
  category: string;
  colors_json: ColorSwatch[];
  attributes_json: Record<string, unknown>;
  cutout_image_key: string;
  thumb_image_key: string;
  source_url: string | null;
  price_cents: number | null;
  currency: string | null;
  verdict_snapshot_json: BuyOrNotVerdict;
  notes: string | null;
  created_at: string;
}
