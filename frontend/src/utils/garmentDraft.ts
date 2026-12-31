import {
  BODY_SLOTS,
  PATTERNS,
  SEASONS,
  SLOT_CATEGORIES,
  type BodySlot,
  type ColorSwatch,
  type Garment,
  type LLMStatus,
  type StagedScan,
} from "../api/client";
import { formatCategoryLabel } from "../components/Primitives";

export interface GarmentDraft {
  name: string;
  brand: string;
  slot: BodySlot;
  category: string;
  colors: ColorSwatch[];
  pattern: string;
  formality: number;
  warmthWeight: number;
  weatherTraits: string[];
  seasons: string[];
  priceInput: string;
}

export interface GarmentAttributePayload {
  name: string;
  brand: string | null;
  slot: BodySlot;
  category: string;
  colors: Array<{ hex: string; ratio: number }>;
  pattern: string;
  formality: number;
  warmth_weight: number;
  weather_traits: string[];
  seasons: string[];
  purchase_price_cents: number | null;
}

export interface RefineButtonState {
  visible: boolean;
  disabled: boolean;
  reason: string | null;
}

export interface RefineNotice {
  tone: "success" | "neutral";
  text: string;
}

export function resolveSlot(raw: unknown): BodySlot {
  return typeof raw === "string" && BODY_SLOTS.includes(raw as BodySlot)
    ? (raw as BodySlot)
    : "base_top";
}

export function resolveCategory(slot: BodySlot, raw: unknown): string {
  const validCats = SLOT_CATEGORIES[slot] ?? [];
  if (typeof raw === "string" && validCats.includes(raw)) {
    return raw;
  }
  return validCats[0] ?? (typeof raw === "string" ? raw : "");
}

export function resolvePattern(raw: unknown): string {
  return typeof raw === "string" && PATTERNS.includes(raw as (typeof PATTERNS)[number])
    ? raw
    : "solid";
}

export function clampScale(raw: unknown, fallback: number): number {
  if (typeof raw === "number" && Number.isFinite(raw)) {
    return Math.max(1, Math.min(5, Math.round(raw)));
  }
  return fallback;
}

export function resolveColors(raw: unknown): ColorSwatch[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    return [{ hex: "#808080", ratio: 1 }];
  }
  return raw.slice(0, 3).map((c) => {
    const swatch = (c ?? {}) as Partial<ColorSwatch>;
    return {
      ...swatch,
      hex: typeof swatch.hex === "string" ? swatch.hex : "#808080",
      ratio:
        typeof swatch.ratio === "number" && Number.isFinite(swatch.ratio) && swatch.ratio > 0
          ? swatch.ratio
          : 1 / raw.length,
    };
  });
}

export function filterStrings(raw: unknown, allowed?: readonly string[]): string[] {
  if (!Array.isArray(raw)) return [];
  const allowedSet = allowed ? new Set(allowed) : null;
  return raw.filter(
    (item): item is string =>
      typeof item === "string" && (allowedSet === null || allowedSet.has(item)),
  );
}

export function defaultSeasonsForWarmth(warmthWeight: number): string[] {
  if (warmthWeight <= 2) return ["spring", "summer"];
  if (warmthWeight === 3) return ["spring", "summer", "autumn", "winter"];
  return ["autumn", "winter"];
}

export function defaultNameFromAttrs(category: string, colors: ColorSwatch[]): string {
  const family = colors[0]?.family ? colors[0].family.replace(/_/g, " ") : "";
  const cat = formatCategoryLabel(category);
  const combined = `${family} ${cat}`.trim();
  return combined ? combined[0].toUpperCase() + combined.slice(1) : cat;
}

function formatPriceCentsInput(cents: unknown): string {
  if (typeof cents === "number" && Number.isFinite(cents) && cents >= 0) {
    return (cents / 100).toFixed(2);
  }
  return "";
}

export function createEmptyGarmentDraft(): GarmentDraft {
  return {
    name: "",
    brand: "",
    slot: "base_top",
    category: "t_shirt",
    colors: [{ hex: "#808080", ratio: 1 }],
    pattern: "solid",
    formality: 3,
    warmthWeight: 2,
    weatherTraits: [],
    seasons: defaultSeasonsForWarmth(2),
    priceInput: "",
  };
}

export function draftFromGarment(garment: Garment): GarmentDraft {
  const slot = resolveSlot(garment.slot);
  return {
    name: garment.name,
    brand: garment.brand ?? "",
    slot,
    category: resolveCategory(slot, garment.category),
    colors: resolveColors(garment.colors_json),
    pattern: resolvePattern(garment.pattern),
    formality: clampScale(garment.formality, 3),
    warmthWeight: clampScale(garment.warmth_weight, 2),
    weatherTraits: filterStrings(garment.weather_traits_json),
    seasons: filterStrings(garment.seasons_json, SEASONS),
    priceInput: formatPriceCentsInput(garment.purchase_price_cents),
  };
}

export function draftFromScan(scan: StagedScan): GarmentDraft {
  const attrs = (scan.extracted_attributes_json ?? {}) as Record<string, unknown>;
  const slot = resolveSlot(attrs.slot);
  const category = resolveCategory(slot, attrs.category);
  const colors = resolveColors(attrs.colors);
  const warmthWeight = clampScale(attrs.warmth_weight, 2);
  const rawName = typeof attrs.name === "string" ? attrs.name.trim() : "";
  // Preserve explicit empty array if user cleared all seasons; only default when missing.
  const seasons = Array.isArray(attrs.seasons)
    ? filterStrings(attrs.seasons, SEASONS)
    : defaultSeasonsForWarmth(warmthWeight);

  return {
    name: rawName || defaultNameFromAttrs(category, colors),
    brand: typeof attrs.brand === "string" ? attrs.brand : "",
    slot,
    category,
    colors,
    pattern: resolvePattern(attrs.pattern),
    formality: clampScale(attrs.formality, 3),
    warmthWeight,
    weatherTraits: filterStrings(attrs.weather_traits),
    seasons,
    priceInput: formatPriceCentsInput(attrs.purchase_price_cents),
  };
}

export function setDraftSlot(draft: GarmentDraft, nextSlot: string): GarmentDraft {
  const slot = resolveSlot(nextSlot);
  return {
    ...draft,
    slot,
    category: resolveCategory(slot, draft.category),
  };
}

export function setDraftSwatchColor(
  draft: GarmentDraft,
  idx: number,
  hex: string,
): GarmentDraft {
  return {
    ...draft,
    colors: draft.colors.map((sw, i) =>
      i === idx
        ? {
            ...sw,
            hex: hex.toUpperCase(),
            family: undefined,
            l: undefined,
            c: undefined,
            h: undefined,
            is_neutral: undefined,
          }
        : sw,
    ),
  };
}

export function toggleDraftValue(list: string[], value: string): string[] {
  return list.includes(value) ? list.filter((item) => item !== value) : [...list, value];
}

export function buildGarmentPayload(
  draft: GarmentDraft,
):
  | { payload: GarmentAttributePayload; error: null }
  | { payload: null; error: string } {
  const trimmedName = draft.name.trim();
  if (!trimmedName) {
    return { payload: null, error: "Name is required." };
  }

  let purchasePriceCents: number | null = null;
  const trimmedPrice = draft.priceInput.trim();
  if (trimmedPrice) {
    const val = Number(trimmedPrice);
    if (!Number.isFinite(val) || val < 0) {
      return { payload: null, error: "Price must be a non-negative number." };
    }
    purchasePriceCents = Math.round(val * 100);
  }

  const slot = resolveSlot(draft.slot);
  const category = resolveCategory(slot, draft.category);
  const baseColors: ColorSwatch[] =
    draft.colors.length > 0 ? draft.colors.slice(0, 3) : [{ hex: "#808080", ratio: 1 }];
  const ratioSum =
    baseColors.reduce(
      (acc, c) => acc + (Number.isFinite(c.ratio) && c.ratio > 0 ? c.ratio : 1),
      0,
    ) || 1;
  const normalizedColors = baseColors.map((c) => ({
    hex: /^#[0-9a-fA-F]{6}$/.test(c.hex) ? c.hex : "#808080",
    ratio: Number(
      ((Number.isFinite(c.ratio) && c.ratio > 0 ? c.ratio : 1) / ratioSum).toFixed(4),
    ),
  }));

  return {
    error: null,
    payload: {
      name: trimmedName,
      brand: draft.brand.trim() || null,
      slot,
      category,
      colors: normalizedColors,
      pattern: resolvePattern(draft.pattern),
      formality: clampScale(draft.formality, 3),
      warmth_weight: clampScale(draft.warmthWeight, 2),
      weather_traits: [...draft.weatherTraits],
      seasons: [...draft.seasons],
      purchase_price_cents: purchasePriceCents,
    },
  };
}

export function buildScanOverrides(scan: StagedScan): GarmentAttributePayload {
  const draft = draftFromScan(scan);
  const res = buildGarmentPayload(draft);
  if (res.payload) {
    return res.payload;
  }
  const fallback = buildGarmentPayload({
    ...draft,
    name: defaultNameFromAttrs(draft.category, draft.colors) || "Scanned Item",
  });
  return fallback.payload!;
}

export function getRefineButtonState(
  status: LLMStatus | null,
  isOnline: boolean,
): RefineButtonState {
  if (!status || !status.vision_configured) {
    return { visible: false, disabled: true, reason: null };
  }
  if (!isOnline) {
    return { visible: true, disabled: true, reason: "Offline" };
  }
  if (!status.byok_configured && status.mode !== "off") {
    if (status.circuit_open) {
      return { visible: true, disabled: true, reason: "AI paused (rate limit)" };
    }
    if (status.rpd_user_remaining <= 0 || status.rpd_global_remaining <= 0) {
      return { visible: true, disabled: true, reason: "Daily AI limit reached" };
    }
    if (status.rpm_remaining <= 0) {
      return { visible: true, disabled: true, reason: "AI busy — try shortly" };
    }
  }
  return { visible: true, disabled: false, reason: null };
}

function normalizedStringSet(val: unknown): string {
  if (!Array.isArray(val)) return "";
  return Array.from(
    new Set(val.filter((item): item is string => typeof item === "string")),
  )
    .sort()
    .join("|");
}

const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;

function normalizedColorSignature(raw: unknown): string {
  if (!Array.isArray(raw)) return "";
  return raw
    .slice(0, 3)
    .map((item) => {
      const sw = (item ?? {}) as Partial<ColorSwatch>;
      const hex = typeof sw.hex === "string" ? sw.hex.trim().toLowerCase() : "";
      const ratio =
        typeof sw.ratio === "number" && Number.isFinite(sw.ratio)
          ? sw.ratio.toFixed(2)
          : "";
      return `${hex}:${ratio}`;
    })
    .join("|");
}

export function diffRefinedAttributes(
  before: Record<string, unknown>,
  after: Record<string, unknown>,
): string[] {
  const changed: string[] = [];
  if (
    (typeof before.name === "string" || typeof after.name === "string") &&
    String(before.name ?? "").trim() !== String(after.name ?? "").trim()
  ) {
    changed.push("Name");
  }
  if (
    (Array.isArray(before.colors) || Array.isArray(after.colors)) &&
    normalizedColorSignature(before.colors) !== normalizedColorSignature(after.colors)
  ) {
    changed.push("Colors");
  }
  if ((before.slot ?? null) !== (after.slot ?? null)) changed.push("Slot");
  if ((before.category ?? null) !== (after.category ?? null)) changed.push("Category");
  if ((before.pattern ?? null) !== (after.pattern ?? null)) changed.push("Pattern");
  if (
    typeof after.formality === "number" &&
    Math.round(after.formality) !==
      (typeof before.formality === "number" ? Math.round(before.formality) : null)
  ) {
    changed.push("Formality");
  }
  if (
    typeof after.warmth_weight === "number" &&
    Math.round(after.warmth_weight) !==
      (typeof before.warmth_weight === "number" ? Math.round(before.warmth_weight) : null)
  ) {
    changed.push("Warmth");
  }
  if (
    normalizedStringSet(before.weather_traits) !==
    normalizedStringSet(after.weather_traits)
  ) {
    changed.push("Weather traits");
  }
  if (normalizedStringSet(before.seasons) !== normalizedStringSet(after.seasons)) {
    changed.push("Seasons");
  }
  return changed;
}

function draftToDiffSnapshot(draft: GarmentDraft): Record<string, unknown> {
  return {
    name: draft.name.trim(),
    colors: draft.colors,
    slot: draft.slot,
    category: draft.category,
    pattern: draft.pattern,
    formality: draft.formality,
    warmth_weight: draft.warmthWeight,
    weather_traits: draft.weatherTraits,
    seasons: draft.seasons,
  };
}

export function mergeRefinedAttributes(
  draft: GarmentDraft,
  attrs: Record<string, unknown>,
  opts?: { updateDefaultName?: boolean },
): { nextDraft: GarmentDraft; changed: string[] } {
  const nextSlot = resolveSlot(attrs.slot ?? draft.slot);
  const nextCategory = resolveCategory(nextSlot, attrs.category ?? draft.category);
  const validRefinedColors = Array.isArray(attrs.colors)
    ? attrs.colors.filter(
        (item): item is Partial<ColorSwatch> & { hex: string } =>
          typeof item === "object" &&
          item !== null &&
          typeof (item as { hex?: unknown }).hex === "string" &&
          HEX_COLOR_RE.test((item as { hex: string }).hex.trim()),
      )
    : [];
  const nextColors =
    validRefinedColors.length > 0 ? resolveColors(validRefinedColors) : draft.colors;
  const nextPattern =
    typeof attrs.pattern === "string" &&
    PATTERNS.includes(attrs.pattern as (typeof PATTERNS)[number])
      ? attrs.pattern
      : draft.pattern;
  const nextFormality = clampScale(attrs.formality, draft.formality);
  const nextWarmth = clampScale(attrs.warmth_weight, draft.warmthWeight);
  const nextTraits = Array.isArray(attrs.weather_traits)
    ? filterStrings(attrs.weather_traits)
    : draft.weatherTraits;
  const nextSeasons = Array.isArray(attrs.seasons)
    ? filterStrings(attrs.seasons, SEASONS)
    : draft.seasons;

  const refinedName = typeof attrs.name === "string" ? attrs.name.trim() : "";
  const prevDefaultName = defaultNameFromAttrs(draft.category, draft.colors);
  const shouldUpdateDefaultName =
    Boolean(opts?.updateDefaultName) &&
    (!draft.name.trim() || draft.name.trim() === prevDefaultName);
  const nextName =
    refinedName ||
    (shouldUpdateDefaultName ? defaultNameFromAttrs(nextCategory, nextColors) : draft.name);

  const nextDraft: GarmentDraft = {
    ...draft,
    name: nextName,
    colors: nextColors,
    slot: nextSlot,
    category: nextCategory,
    pattern: nextPattern,
    formality: nextFormality,
    warmthWeight: nextWarmth,
    weatherTraits: nextTraits,
    seasons: nextSeasons,
  };

  return {
    nextDraft,
    changed: diffRefinedAttributes(
      draftToDiffSnapshot(draft),
      draftToDiffSnapshot(nextDraft),
    ),
  };
}

export function getRefineErrorMessage(aiStatus: string): string {
  if (aiStatus === "throttled") {
    return "AI is temporarily rate-limited. Try again shortly.";
  }
  if (aiStatus === "degraded") {
    return "AI endpoint unavailable or returned an invalid response.";
  }
  return "AI refinement is disabled or not configured.";
}

export function buildRefineNotice(
  changed: string[],
  opts?: { saveHint?: boolean },
): RefineNotice {
  if (changed.length === 0) {
    return { tone: "neutral", text: "AI checked — no changes needed." };
  }
  return {
    tone: "success",
    text: `AI refined: ${changed.join(", ")}${opts?.saveHint ? " — save to keep." : ""}`,
  };
}
