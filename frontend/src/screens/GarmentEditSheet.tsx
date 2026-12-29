import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  BODY_SLOTS,
  PATTERNS,
  SEASONS,
  SLOT_CATEGORIES,
  WEATHER_TRAITS,
  apiFetch,
  blobUrl,
  type BodySlot,
  type ColorSwatch,
  type Garment,
  type GarmentRefineResponse,
  type LLMStatus,
} from "../api/client";
import { Icon } from "../components/Icon";
import {
  CutoutWell,
  SwatchPill,
  ThrottlePill,
  formatCategoryLabel,
  formatSlotLabel,
} from "../components/Primitives";
import { diffRefinedAttributes, getRefineButtonState } from "./ScannerSheet";

export interface GarmentEditSheetProps {
  garment: Garment;
  onClose: () => void;
  onSaved: (g: Garment) => void;
  onDeleted: (id: string) => void;
}

export interface GarmentEditDraft {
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

export function buildGarmentPatchPayload(
  draft: GarmentEditDraft,
): { payload: Record<string, unknown>; error: string | null } {
  const trimmedName = draft.name.trim();
  if (!trimmedName) {
    return { payload: {}, error: "Name is required." };
  }

  let purchasePriceCents: number | null = null;
  const trimmedPrice = draft.priceInput.trim();
  if (trimmedPrice) {
    const val = Number(trimmedPrice);
    if (!Number.isFinite(val) || val < 0) {
      return { payload: {}, error: "Price must be a non-negative number." };
    }
    purchasePriceCents = Math.round(val * 100);
  }

  const validCats = SLOT_CATEGORIES[draft.slot] ?? [];
  const resolvedCategory = validCats.includes(draft.category)
    ? draft.category
    : validCats[0] ?? draft.category;

  const baseColors: ColorSwatch[] =
    draft.colors.length > 0 ? draft.colors.slice(0, 3) : [{ hex: "#808080", ratio: 1 }];
  const ratioSum =
    baseColors.reduce((acc, c) => acc + (c.ratio > 0 ? c.ratio : 1), 0) || 1;
  const normalizedColors = baseColors.map((c) => ({
    hex: /^#[0-9a-fA-F]{6}$/.test(c.hex) ? c.hex : "#808080",
    ratio: Number(((c.ratio > 0 ? c.ratio : 1) / ratioSum).toFixed(4)),
  }));

  return {
    error: null,
    payload: {
      name: trimmedName,
      brand: draft.brand.trim() || null,
      slot: draft.slot,
      category: resolvedCategory,
      colors: normalizedColors,
      pattern: draft.pattern,
      formality: Math.max(1, Math.min(5, Math.round(draft.formality))),
      warmth_weight: Math.max(1, Math.min(5, Math.round(draft.warmthWeight))),
      weather_traits: draft.weatherTraits,
      seasons: draft.seasons,
      purchase_price_cents: purchasePriceCents,
    },
  };
}

function formatTraitLabel(trait: string): string {
  return trait
    .split("_")
    .map((part) => (part ? part[0].toUpperCase() + part.slice(1) : ""))
    .join(" ");
}

function resolveSlot(raw: unknown): BodySlot {
  return typeof raw === "string" && BODY_SLOTS.includes(raw as BodySlot)
    ? (raw as BodySlot)
    : "base_top";
}

function resolveInitialColors(colors: ColorSwatch[]): ColorSwatch[] {
  if (!Array.isArray(colors) || colors.length === 0) {
    return [{ hex: "#808080", ratio: 1 }];
  }
  return colors.slice(0, 3).map((c) => ({
    ...c,
    hex: typeof c.hex === "string" ? c.hex : "#808080",
    ratio: typeof c.ratio === "number" && c.ratio > 0 ? c.ratio : 1 / colors.length,
  }));
}

export function GarmentEditSheet({
  garment,
  onClose,
  onSaved,
  onDeleted,
}: GarmentEditSheetProps) {
  const initialSlot = resolveSlot(garment.slot);
  const initialCats = SLOT_CATEGORIES[initialSlot] ?? [];
  const initialCategory = initialCats.includes(garment.category)
    ? garment.category
    : initialCats[0] ?? garment.category;

  const [name, setName] = useState(garment.name);
  const [brand, setBrand] = useState(garment.brand ?? "");
  const [slot, setSlot] = useState<BodySlot>(initialSlot);
  const [category, setCategory] = useState(initialCategory);
  const [colors, setColors] = useState<ColorSwatch[]>(() =>
    resolveInitialColors(garment.colors_json),
  );
  const [pattern, setPattern] = useState(
    PATTERNS.includes(garment.pattern as (typeof PATTERNS)[number])
      ? garment.pattern
      : "solid",
  );
  const [formality, setFormality] = useState(
    Math.max(1, Math.min(5, Math.round(garment.formality))),
  );
  const [warmthWeight, setWarmthWeight] = useState(
    Math.max(1, Math.min(5, Math.round(garment.warmth_weight))),
  );
  const [weatherTraits, setWeatherTraits] = useState<string[]>(
    Array.isArray(garment.weather_traits_json) ? [...garment.weather_traits_json] : [],
  );
  const [seasons, setSeasons] = useState<string[]>(
    Array.isArray(garment.seasons_json) ? [...garment.seasons_json] : [],
  );
  const [priceInput, setPriceInput] = useState(
    typeof garment.purchase_price_cents === "number"
      ? (garment.purchase_price_cents / 100).toFixed(2)
      : "",
  );

  const [llmStatus, setLlmStatus] = useState<LLMStatus | null>(null);
  const [isOnline, setIsOnline] = useState<boolean>(() =>
    typeof navigator === "undefined" ? true : navigator.onLine,
  );
  const [refining, setRefining] = useState(false);
  const [saving, setSaving] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [lastAiStatus, setLastAiStatus] = useState<string | null>(null);
  const [refineNotice, setRefineNotice] = useState<{
    tone: "success" | "neutral";
    text: string;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const busy = refining || saving || deleting;

  const refreshLlmStatus = useCallback(async () => {
    try {
      const status = await apiFetch<LLMStatus>("/api/v1/settings/llm-status");
      setLlmStatus(status);
    } catch {
      // Keep previous status; initial null hides unconfirmed AI button.
    }
  }, []);

  useEffect(() => {
    let active = true;
    void apiFetch<LLMStatus>("/api/v1/settings/llm-status")
      .then((status) => {
        if (active) setLlmStatus(status);
      })
      .catch(() => {});

    const handleOnline = () => setIsOnline(true);
    const handleOffline = () => setIsOnline(false);
    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);
    return () => {
      active = false;
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [busy, onClose]);

  const handleSlotChange = (nextSlot: string) => {
    const typedSlot = resolveSlot(nextSlot);
    setSlot(typedSlot);
    const cats = SLOT_CATEGORIES[typedSlot] ?? [];
    if (cats.length > 0 && !cats.includes(category)) {
      setCategory(cats[0]);
    }
  };

  const handleSwatchColorChange = (idx: number, hex: string) => {
    setColors((prev) =>
      prev.map((sw, i) =>
        i === idx
          ? {
              ...sw,
              hex: hex.toUpperCase(),
              family: undefined,
              l: undefined,
              c: undefined,
              h: undefined,
            }
          : sw,
      ),
    );
  };

  const toggleTrait = (trait: string) => {
    setWeatherTraits((prev) =>
      prev.includes(trait) ? prev.filter((t) => t !== trait) : [...prev, trait],
    );
  };

  const toggleSeason = (season: string) => {
    setSeasons((prev) =>
      prev.includes(season) ? prev.filter((s) => s !== season) : [...prev, season],
    );
  };

  const handleRefineAi = async () => {
    setError(null);
    setRefineNotice(null);
    setRefining(true);
    const prevAttrs: Record<string, unknown> = {
      slot,
      category,
      pattern,
      formality,
      warmth_weight: warmthWeight,
      weather_traits: weatherTraits,
      seasons,
    };
    try {
      const res = await apiFetch<GarmentRefineResponse>(
        `/api/v1/garments/${garment.id}/refine-ai`,
        { method: "POST" },
      );
      setLastAiStatus(res.ai_status);
      if (res.ai_status === "enhanced") {
        const attrs = res.attributes ?? {};
        const nextSlot = resolveSlot(attrs.slot ?? slot);
        const validCats = SLOT_CATEGORIES[nextSlot] ?? [];
        const rawCat = typeof attrs.category === "string" ? attrs.category : category;
        const nextCat = validCats.includes(rawCat) ? rawCat : validCats[0] ?? rawCat;

        setSlot(nextSlot);
        setCategory(nextCat);
        if (
          typeof attrs.pattern === "string" &&
          PATTERNS.includes(attrs.pattern as (typeof PATTERNS)[number])
        ) {
          setPattern(attrs.pattern);
        }
        if (typeof attrs.formality === "number") {
          setFormality(Math.max(1, Math.min(5, Math.round(attrs.formality))));
        }
        if (typeof attrs.warmth_weight === "number") {
          setWarmthWeight(Math.max(1, Math.min(5, Math.round(attrs.warmth_weight))));
        }
        if (Array.isArray(attrs.weather_traits)) {
          setWeatherTraits(
            attrs.weather_traits.filter((t): t is string => typeof t === "string"),
          );
        }
        if (Array.isArray(attrs.seasons)) {
          setSeasons(attrs.seasons.filter((s): s is string => typeof s === "string"));
        }

        const changed = diffRefinedAttributes(prevAttrs, attrs);
        setRefineNotice(
          changed.length > 0
            ? {
                tone: "success",
                text: `AI refined: ${changed.join(", ")} — save to keep.`,
              }
            : { tone: "neutral", text: "AI checked — no changes needed." },
        );
      } else if (res.ai_status === "throttled") {
        setError("AI is temporarily rate-limited. Try again shortly.");
      } else if (res.ai_status === "degraded") {
        setError("AI endpoint unavailable or returned an invalid response.");
      } else {
        setError("AI refinement is disabled or not configured.");
      }
      void refreshLlmStatus();
    } catch (err) {
      setError(
        err instanceof ApiError ? err.detail : "Could not refine garment attributes.",
      );
    } finally {
      setRefining(false);
    }
  };

  const handleSave = async () => {
    setError(null);
    const { payload, error: validationError } = buildGarmentPatchPayload({
      name,
      brand,
      slot,
      category,
      colors,
      pattern,
      formality,
      warmthWeight,
      weatherTraits,
      seasons,
      priceInput,
    });
    if (validationError) {
      setError(validationError);
      return;
    }

    setSaving(true);
    try {
      const updated = await apiFetch<Garment>(`/api/v1/garments/${garment.id}`, {
        method: "PATCH",
        body: JSON.stringify(payload),
      });
      onSaved(updated);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to save garment changes.");
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    setError(null);
    setDeleting(true);
    try {
      await apiFetch<void>(`/api/v1/garments/${garment.id}`, { method: "DELETE" });
      onDeleted(garment.id);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to delete garment.");
      setDeleting(false);
    }
  };

  const isThrottled = lastAiStatus === "throttled" || lastAiStatus === "degraded";
  const refineBtn = getRefineButtonState(llmStatus, isOnline);
  const categoryOptions = SLOT_CATEGORIES[slot] ?? [];

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Edit ${garment.name}`}
      onClick={(e) => {
        if (e.target === e.currentTarget && !busy) {
          onClose();
        }
      }}
      className="fixed inset-0 z-50 flex items-end justify-center bg-black/50 backdrop-blur-xs lg:items-center lg:p-6"
    >
      <div className="flex max-h-[92dvh] w-full max-w-[520px] flex-col overflow-hidden rounded-t-3xl border border-light-outline bg-light-background text-light-on-background shadow-xl dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background lg:rounded-3xl">
        {/* Sticky header */}
        <header className="sticky top-0 z-20 flex items-center justify-between border-b border-light-outline bg-light-background/95 px-4 py-3 backdrop-blur dark:border-dark-outline dark:bg-dark-background/95">
          <div>
            <h2 className="font-headline text-base font-semibold leading-tight">
              Edit Garment
            </h2>
            <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Update details, retry AI refinement, or delete
            </p>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={onClose}
            aria-label="Close editor"
            className="flex h-11 w-11 items-center justify-center rounded-full border border-light-outline bg-light-surface text-light-on-surface disabled:opacity-50 dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
          >
            <Icon name="close" className="h-5 w-5" />
          </button>
        </header>

        {/* Scrollable body */}
        <div className="flex-1 space-y-4 overflow-y-auto px-4 py-4">
          {/* Preview + AI Refine */}
          <section className="space-y-3 rounded-3xl border border-light-outline bg-light-surface p-3 dark:border-dark-outline dark:bg-dark-surface">
            <CutoutWell
              src={blobUrl(garment.cutout_image_key, garment.updated_at)}
              alt={name || garment.name}
              className="mx-auto max-h-56 w-full rounded-2xl"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center rounded-full bg-light-success-container px-2.5 py-1 text-xs font-semibold tabular-nums text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container">
                  {Math.round(garment.scan_confidence * 100)}% match
                </span>
                {isThrottled ? <ThrottlePill /> : null}
              </div>
              {refineBtn.visible ? (
                <div className="flex flex-col items-end gap-1">
                  <button
                    type="button"
                    disabled={busy || refineBtn.disabled}
                    aria-busy={refining}
                    title={refineBtn.reason ?? undefined}
                    onClick={() => void handleRefineAi()}
                    className="flex min-h-[44px] items-center gap-1.5 rounded-xl border border-light-outline bg-light-background px-3 text-xs font-semibold text-light-on-surface disabled:opacity-50 dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                  >
                    <Icon
                      name={refining ? "refresh" : "auto_awesome"}
                      className={`h-4 w-4 ${refining ? "animate-spin" : ""}`}
                    />
                    {refining ? "Refining…" : "Refine with AI"}
                  </button>
                  {!refining && refineBtn.disabled && refineBtn.reason ? (
                    <span className="text-[11px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                      {refineBtn.reason}
                    </span>
                  ) : null}
                </div>
              ) : null}
            </div>

            {refining ? (
              <div
                role="status"
                aria-live="polite"
                className="flex items-center gap-2 rounded-xl border border-light-outline bg-light-background px-3 py-2 text-xs text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface-variant"
              >
                <Icon name="refresh" className="h-3.5 w-3.5 shrink-0 animate-spin" />
                <span>Refining attributes with AI…</span>
              </div>
            ) : null}

            {!refining && refineNotice ? (
              <div
                role="status"
                aria-live="polite"
                className={`rounded-xl px-3 py-2 text-xs ${
                  refineNotice.tone === "success"
                    ? "bg-light-success-container text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container"
                    : "border border-light-outline bg-light-background text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface-variant"
                }`}
              >
                {refineNotice.text}
              </div>
            ) : null}

            {error ? (
              <div
                role="alert"
                className="rounded-xl bg-light-error-container px-3 py-2 text-xs text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container"
              >
                {error}
              </div>
            ) : null}
          </section>

          {/* Editable attributes */}
          <section className="rounded-3xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
            <fieldset disabled={busy} className="space-y-4 disabled:opacity-60">
              {/* Name & Brand */}
              <div className="grid gap-3 sm:grid-cols-2">
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    Name
                  </span>
                  <input
                    type="text"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Garment name"
                    className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm dark:border-dark-outline dark:bg-dark-background"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    Brand (optional)
                  </span>
                  <input
                    type="text"
                    value={brand}
                    onChange={(e) => setBrand(e.target.value)}
                    placeholder="e.g. Uniqlo"
                    className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm dark:border-dark-outline dark:bg-dark-background"
                  />
                </label>
              </div>

              {/* OKLCH Swatches */}
              <div className="space-y-2">
                <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  Colors (tap to override)
                </span>
                <div className="flex flex-wrap gap-2">
                  {colors.map((swatch, idx) => (
                    <label
                      key={idx}
                      className="relative flex min-h-[44px] cursor-pointer items-center gap-2 rounded-full border border-light-outline bg-light-background px-3 dark:border-dark-outline dark:bg-dark-background"
                    >
                      <SwatchPill swatch={swatch} />
                      <input
                        type="color"
                        aria-label={`Override color ${idx + 1}`}
                        value={/^#[0-9a-fA-F]{6}$/.test(swatch.hex) ? swatch.hex : "#808080"}
                        onChange={(e) => handleSwatchColorChange(idx, e.target.value)}
                        className="sr-only"
                      />
                      <Icon
                        name="edit"
                        className="h-3.5 w-3.5 text-light-on-surface-variant dark:text-dark-on-surface-variant"
                      />
                    </label>
                  ))}
                </div>
              </div>

              {/* Slot, Category, Pattern */}
              <div className="grid gap-3 sm:grid-cols-3">
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    Slot
                  </span>
                  <select
                    value={slot}
                    onChange={(e) => handleSlotChange(e.target.value)}
                    className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-2.5 text-sm dark:border-dark-outline dark:bg-dark-background"
                  >
                    {BODY_SLOTS.map((s) => (
                      <option key={s} value={s}>
                        {formatSlotLabel(s)}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block space-y-1">
                  <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    Category
                  </span>
                  <select
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                    className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-2.5 text-sm dark:border-dark-outline dark:bg-dark-background"
                  >
                    {categoryOptions.map((c) => (
                      <option key={c} value={c}>
                        {formatCategoryLabel(c)}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block space-y-1">
                  <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    Pattern
                  </span>
                  <select
                    value={pattern}
                    onChange={(e) => setPattern(e.target.value)}
                    className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-2.5 text-sm dark:border-dark-outline dark:bg-dark-background"
                  >
                    {PATTERNS.map((p) => (
                      <option key={p} value={p}>
                        {formatCategoryLabel(p)}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              {/* Formality & Warmth sliders */}
              <div className="grid gap-4 sm:grid-cols-2">
                <label className="block space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                      Formality
                    </span>
                    <span className="font-mono font-semibold tabular-nums">
                      F{formality} / 5
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={5}
                    step={1}
                    value={formality}
                    onChange={(e) => setFormality(Number(e.target.value))}
                    className="h-11 w-full accent-stone-900 dark:accent-stone-100"
                  />
                </label>

                <label className="block space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                      Warmth
                    </span>
                    <span className="font-mono font-semibold tabular-nums">
                      W{warmthWeight} / 5
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={5}
                    step={1}
                    value={warmthWeight}
                    onChange={(e) => setWarmthWeight(Number(e.target.value))}
                    className="h-11 w-full accent-stone-900 dark:accent-stone-100"
                  />
                </label>
              </div>

              {/* Weather traits */}
              <div className="space-y-2">
                <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  Weather Traits
                </span>
                <div className="flex flex-wrap gap-2">
                  {WEATHER_TRAITS.map((trait) => {
                    const active = weatherTraits.includes(trait);
                    return (
                      <button
                        key={trait}
                        type="button"
                        onClick={() => toggleTrait(trait)}
                        aria-pressed={active}
                        className={`min-h-[40px] rounded-full border px-3 text-xs font-semibold transition ${
                          active
                            ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                            : "border-light-outline bg-light-background text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                        }`}
                      >
                        {formatTraitLabel(trait)}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Seasons */}
              <div className="space-y-2">
                <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  Seasons
                </span>
                <div className="flex flex-wrap gap-2">
                  {SEASONS.map((season) => {
                    const active = seasons.includes(season);
                    return (
                      <button
                        key={season}
                        type="button"
                        onClick={() => toggleSeason(season)}
                        aria-pressed={active}
                        className={`min-h-[40px] rounded-full border px-3 text-xs font-semibold capitalize transition ${
                          active
                            ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                            : "border-light-outline bg-light-background text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                        }`}
                      >
                        {season}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Optional price */}
              <label className="block max-w-xs space-y-1">
                <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  Price (optional, USD)
                </span>
                <input
                  type="number"
                  min={0}
                  step="0.01"
                  value={priceInput}
                  onChange={(e) => setPriceInput(e.target.value)}
                  placeholder="0.00"
                  className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm tabular-nums dark:border-dark-outline dark:bg-dark-background"
                />
              </label>
            </fieldset>
          </section>

          {/* Danger zone: soft-archive delete inside edit sheet */}
          <section className="rounded-3xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
            {confirmDelete ? (
              <div className="space-y-3">
                <p className="text-xs font-medium text-light-on-surface dark:text-dark-on-surface">
                  Remove &ldquo;{garment.name}&rdquo; from your closet?
                </p>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleDelete()}
                    className="flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded-xl bg-light-error-container px-4 text-xs font-semibold text-light-on-error-container disabled:opacity-50 dark:bg-dark-error-container dark:text-dark-on-error-container"
                  >
                    <Icon name="delete" className="h-4 w-4" />
                    {deleting ? "Deleting…" : "Confirm Delete"}
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => setConfirmDelete(false)}
                    className="flex min-h-[44px] items-center justify-center rounded-xl border border-light-outline px-4 text-xs font-semibold text-light-on-surface disabled:opacity-50 dark:border-dark-outline dark:text-dark-on-surface"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            ) : (
              <button
                type="button"
                disabled={busy}
                onClick={() => setConfirmDelete(true)}
                className="flex min-h-[44px] w-full items-center justify-center gap-2 rounded-xl border border-light-outline px-4 text-xs font-semibold text-light-on-surface-variant transition-colors hover:bg-light-error-container hover:text-light-on-error-container disabled:opacity-50 dark:border-dark-outline dark:text-dark-on-surface-variant dark:hover:bg-dark-error-container dark:hover:text-dark-on-error-container"
              >
                <Icon name="delete" className="h-4 w-4" />
                <span>Delete from Closet</span>
              </button>
            )}
          </section>
        </div>

        {/* Sticky safe-area footer CTA */}
        <footer className="sticky bottom-0 z-20 border-t border-light-outline bg-light-background/95 px-4 pb-[max(12px,env(safe-area-inset-bottom))] pt-3 backdrop-blur dark:border-dark-outline dark:bg-dark-background/95">
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleSave()}
            className="flex min-h-[50px] w-full items-center justify-center gap-2 rounded-2xl bg-light-primary px-5 text-sm font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
          >
            <Icon name="check" className="h-5 w-5" />
            {saving ? "Saving…" : "Save Changes"}
          </button>
        </footer>
      </div>
    </div>
  );
}
