import {
  BODY_SLOTS,
  PATTERNS,
  SEASONS,
  SLOT_CATEGORIES,
  WEATHER_TRAITS,
} from "../api/client";
import {
  setDraftSlot,
  setDraftSwatchColor,
  toggleDraftValue,
  type GarmentDraft,
  type RefineButtonState,
  type RefineNotice,
} from "../utils/garmentDraft";
import { Icon } from "./Icon";
import {
  DEFAULT_CURRENCY,
  SwatchPill,
  ThrottlePill,
  formatCategoryLabel,
  formatSlotLabel,
} from "./Primitives";

export interface GarmentRefineStatusBarProps {
  confidence: number;
  llmRefined?: boolean;
  isThrottled: boolean;
  refineBtn: RefineButtonState;
  refining: boolean;
  refineDisabled?: boolean;
  onRefine: () => void;
  refineNotice: RefineNotice | null;
  error: string | null;
}

export function GarmentRefineStatusBar({
  confidence,
  llmRefined,
  isThrottled,
  refineBtn,
  refining,
  refineDisabled = false,
  onRefine,
  refineNotice,
  error,
}: GarmentRefineStatusBarProps) {
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center rounded-full bg-light-success-container px-2.5 py-1 text-xs font-semibold tabular-nums text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container">
            {Math.round(confidence * 100)}% match
          </span>
          {llmRefined ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-light-outline bg-light-background px-2.5 py-1 text-xs font-semibold text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface">
              <Icon name="auto_awesome" className="h-3.5 w-3.5" />
              AI refined
            </span>
          ) : null}
          {isThrottled ? <ThrottlePill /> : null}
        </div>
        {refineBtn.visible ? (
          <div className="flex flex-col items-end gap-1">
            <button
              type="button"
              disabled={refining || refineDisabled || refineBtn.disabled}
              aria-busy={refining}
              title={refineBtn.reason ?? undefined}
              onClick={onRefine}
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
    </div>
  );
}

export interface GarmentAttributeFieldsProps {
  draft: GarmentDraft;
  onChange: (next: GarmentDraft) => void;
  disabled?: boolean;
  currency?: string;
}

export function GarmentAttributeFields({
  draft,
  onChange,
  disabled = false,
  currency = DEFAULT_CURRENCY,
}: GarmentAttributeFieldsProps) {
  const categoryOptions = SLOT_CATEGORIES[draft.slot] ?? [];

  return (
    <fieldset disabled={disabled} className="space-y-4 disabled:opacity-60">
      {/* Name & Brand */}
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block space-y-1">
          <span className="text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Name
          </span>
          <input
            type="text"
            value={draft.name}
            onChange={(e) => onChange({ ...draft, name: e.target.value })}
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
            value={draft.brand}
            onChange={(e) => onChange({ ...draft, brand: e.target.value })}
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
          {draft.colors.map((swatch, idx) => (
            <label
              key={idx}
              className="relative flex min-h-[44px] cursor-pointer items-center gap-2 rounded-full border border-light-outline bg-light-background px-3 dark:border-dark-outline dark:bg-dark-background"
            >
              <SwatchPill swatch={swatch} />
              <input
                type="color"
                aria-label={`Override color ${idx + 1}`}
                value={/^#[0-9a-fA-F]{6}$/.test(swatch.hex) ? swatch.hex : "#808080"}
                onChange={(e) => onChange(setDraftSwatchColor(draft, idx, e.target.value))}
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
            value={draft.slot}
            onChange={(e) => onChange(setDraftSlot(draft, e.target.value))}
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
            value={draft.category}
            onChange={(e) => onChange({ ...draft, category: e.target.value })}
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
            value={draft.pattern}
            onChange={(e) => onChange({ ...draft, pattern: e.target.value })}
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
              F{draft.formality} / 5
            </span>
          </div>
          <input
            type="range"
            min={1}
            max={5}
            step={1}
            value={draft.formality}
            onChange={(e) => onChange({ ...draft, formality: Number(e.target.value) })}
            className="h-11 w-full accent-stone-900 dark:accent-stone-100"
          />
        </label>

        <label className="block space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Warmth
            </span>
            <span className="font-mono font-semibold tabular-nums">
              W{draft.warmthWeight} / 5
            </span>
          </div>
          <input
            type="range"
            min={1}
            max={5}
            step={1}
            value={draft.warmthWeight}
            onChange={(e) => onChange({ ...draft, warmthWeight: Number(e.target.value) })}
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
            const active = draft.weatherTraits.includes(trait);
            return (
              <button
                key={trait}
                type="button"
                onClick={() =>
                  onChange({
                    ...draft,
                    weatherTraits: toggleDraftValue(draft.weatherTraits, trait),
                  })
                }
                aria-pressed={active}
                className={`min-h-[44px] rounded-full border px-3 text-xs font-semibold transition ${
                  active
                    ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                    : "border-light-outline bg-light-background text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                }`}
              >
                {formatCategoryLabel(trait)}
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
            const active = draft.seasons.includes(season);
            return (
              <button
                key={season}
                type="button"
                onClick={() =>
                  onChange({
                    ...draft,
                    seasons: toggleDraftValue(draft.seasons, season),
                  })
                }
                aria-pressed={active}
                className={`min-h-[44px] rounded-full border px-3 text-xs font-semibold capitalize transition ${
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
          Price (optional, {(currency || DEFAULT_CURRENCY).toUpperCase()})
        </span>
        <input
          type="number"
          min={0}
          step="0.01"
          value={draft.priceInput}
          onChange={(e) => onChange({ ...draft, priceInput: e.target.value })}
          placeholder="0.00"
          className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm tabular-nums dark:border-dark-outline dark:bg-dark-background"
        />
      </label>
    </fieldset>
  );
}
