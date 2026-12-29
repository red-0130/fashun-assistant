import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  apiFetch,
  blobUrl,
  type ConditionUISchema,
  type EmptySlotGap,
  type Garment,
  type GenerateOutfitsResponse,
  type GeneratedOutfit,
  type RerollSlotResponse,
  type SavedOutfit,
} from "../api/client";
import { Icon } from "../components/Icon";
import {
  CutoutWell,
  SwatchPill,
  ThrottlePill,
  formatCategoryLabel,
  formatSlotLabel,
} from "../components/Primitives";

export interface StyleMeScreenProps {
  garments: Garment[];
  anchors: Garment[];
  onRemoveAnchor: (id: string) => void;
  onClearAnchors: () => void;
  onOutfitSaved: (o: SavedOutfit) => void;
  onOpenSettings: () => void;
  onThrottleChange?: (throttled: boolean) => void;
}

const SLOT_ORDER = [
  "headwear",
  "outerwear",
  "mid_layer",
  "base_top",
  "one_piece",
  "bottom",
  "footwear",
  "accessory",
];

function formatEnumLabel(val: string): string {
  return val
    .split("_")
    .map((p) => (p ? p[0].toUpperCase() + p.slice(1) : ""))
    .join(" ");
}

function getObjectRecord(val: unknown): Record<string, unknown> {
  return val && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : {};
}

export function StyleMeScreen({
  garments,
  anchors,
  onRemoveAnchor,
  onClearAnchors,
  onOutfitSaved,
  onOpenSettings,
  onThrottleChange,
}: StyleMeScreenProps) {
  const [schemas, setSchemas] = useState<ConditionUISchema[]>([]);
  const [conditions, setConditions] = useState<Record<string, Record<string, unknown>>>({});
  const [weatherOpen, setWeatherOpen] = useState(false);

  const [prompt, setPrompt] = useState("");
  const [parsingPrompt, setParsingPrompt] = useState(false);
  const [throttled, setThrottled] = useState(false);

  const [outfits, setOutfits] = useState<GeneratedOutfit[]>([]);
  const [currentIdx, setCurrentIdx] = useState(0);
  const [gaps, setGaps] = useState<EmptySlotGap[]>([]);
  const [stylistNote, setStylistNote] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);
  const [rerollingSlot, setRerollingSlot] = useState<string | null>(null);
  const [lockedSlots, setLockedSlots] = useState<Record<string, boolean>>({});
  const [breakdownOpen, setBreakdownOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedFeedback, setSavedFeedback] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const initializedRef = useRef(false);

  const applyThrottle = useCallback(
    (aiStatus?: string) => {
      const next = aiStatus === "throttled" || aiStatus === "degraded";
      setThrottled(next);
      onThrottleChange?.(next);
    },
    [onThrottleChange],
  );

  // Fetch schema-driven conditions on mount
  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const list = await apiFetch<ConditionUISchema[]>("/api/v1/conditions");
        if (!active) return;
        setSchemas(list);
        const initial: Record<string, Record<string, unknown>> = {};
        for (const item of list) {
          initial[item.condition_id] = { ...getObjectRecord(item.default_value) };
        }
        setConditions(initial);
        initializedRef.current = true;
      } catch (err) {
        if (!active) return;
        setError(err instanceof ApiError ? err.detail : "Could not load condition plugins.");
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const updateConditionField = (conditionId: string, key: string, value: unknown) => {
    setConditions((prev) => ({
      ...prev,
      [conditionId]: {
        ...(prev[conditionId] ?? {}),
        [key]: value,
      },
    }));
  };

  const generate = useCallback(
    async (overrideConditions?: Record<string, Record<string, unknown>>) => {
      if (garments.length === 0) return;
      setError(null);
      setSavedFeedback(false);
      setGenerating(true);
      try {
        const payload = {
          anchor_garment_ids: anchors.map((a) => a.id),
          conditions: overrideConditions ?? conditions,
          limit: 10,
          include_ai_note: false,
        };
        const res = await apiFetch<GenerateOutfitsResponse>("/api/v1/outfits/generate", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        setOutfits(res.outfits);
        setCurrentIdx(0);
        setGaps(res.closet_gaps ?? []);
        setStylistNote(res.stylist_note ?? null);
        if (res.ai_status && res.ai_status !== "disabled") {
          applyThrottle(res.ai_status);
        }
      } catch (err) {
        setError(err instanceof ApiError ? err.detail : "Could not generate outfits.");
      } finally {
        setGenerating(false);
      }
    },
    [anchors, applyThrottle, conditions, garments.length],
  );

  // Auto-generate when conditions initialized or anchors/garments change
  const anchorKey = useMemo(() => anchors.map((a) => a.id).join(","), [anchors]);
  useEffect(() => {
    if (!initializedRef.current || garments.length === 0) return;
    const timer = window.setTimeout(() => {
      void generate();
    }, 250);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [anchorKey, garments.length, schemas.length]);

  const handleParsePrompt = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = prompt.trim();
    if (!trimmed) return;
    setError(null);
    setParsingPrompt(true);
    try {
      const res = await apiFetch<{
        conditions: Record<string, unknown>;
        ai_status: string;
      }>("/api/v1/conditions/parse-prompt", {
        method: "POST",
        body: JSON.stringify({ prompt: trimmed }),
      });
      applyThrottle(res.ai_status);
      const merged: Record<string, Record<string, unknown>> = { ...conditions };
      for (const [k, v] of Object.entries(res.conditions ?? {})) {
        merged[k] = {
          ...(merged[k] ?? {}),
          ...getObjectRecord(v),
        };
      }
      setConditions(merged);
      await generate(merged);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not parse prompt.");
    } finally {
      setParsingPrompt(false);
    }
  };

  const activeOutfit = outfits[currentIdx] ?? null;

  const sortedSlots = useMemo(() => {
    if (!activeOutfit) return [];
    const entries = Object.entries(activeOutfit.items_by_slot);
    entries.sort(([a], [b]) => {
      const ia = SLOT_ORDER.indexOf(a);
      const ib = SLOT_ORDER.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
    return entries;
  }, [activeOutfit]);

  const toggleLockSlot = (slot: string) => {
    setLockedSlots((prev) => ({ ...prev, [slot]: !prev[slot] }));
  };

  const handleRerollSlot = async (targetSlot: string) => {
    if (!activeOutfit || lockedSlots[targetSlot]) return;
    setError(null);
    setRerollingSlot(targetSlot);
    try {
      const currentMap: Record<string, string> = {};
      for (const [slot, garment] of Object.entries(activeOutfit.items_by_slot)) {
        currentMap[slot] = garment.id;
      }
      const res = await apiFetch<RerollSlotResponse>("/api/v1/outfits/reroll-slot", {
        method: "POST",
        body: JSON.stringify({
          current_items_by_slot: currentMap,
          target_slot: targetSlot,
          conditions,
          limit: 5,
        }),
      });
      if (res.alternatives.length > 0) {
        const nextOutfit = res.alternatives[0];
        setOutfits((prev) => prev.map((o, idx) => (idx === currentIdx ? nextOutfit : o)));
        setSavedFeedback(false);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "No alternate garment for that slot.");
    } finally {
      setRerollingSlot(null);
    }
  };

  const handleSaveOutfit = async () => {
    if (!activeOutfit) return;
    setError(null);
    setSaving(true);
    try {
      const garmentIdsBySlot: Record<string, string> = {};
      for (const [slot, g] of Object.entries(activeOutfit.items_by_slot)) {
        garmentIdsBySlot[slot] = g.id;
      }
      const saved = await apiFetch<SavedOutfit>("/api/v1/outfits", {
        method: "POST",
        body: JSON.stringify({
          name: activeOutfit.template
            ? `${formatEnumLabel(activeOutfit.template)} Look`
            : "Saved Look",
          garment_ids_by_slot: garmentIdsBySlot,
          conditions_snapshot: conditions,
          total_score: activeOutfit.total_score,
          score_breakdown: activeOutfit.score_breakdown,
          stylist_note: stylistNote,
          is_favorite: true,
        }),
      });
      setSavedFeedback(true);
      onOutfitSaved(saved);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not save outfit.");
    } finally {
      setSaving(false);
    }
  };

  const weatherCond = conditions.weather ?? {};
  const weatherTemp = typeof weatherCond.temp_c === "number" ? weatherCond.temp_c : 20;
  const weatherPrecip = typeof weatherCond.precip === "string" ? weatherCond.precip : "none";
  const weatherWindy = Boolean(weatherCond.windy);
  const weatherMode = typeof weatherCond.mode === "string" ? weatherCond.mode : "preset";

  const availabilityCond = conditions.availability ?? {};
  const onlyClean = availabilityCond.only_clean !== false;

  const renderConditionControl = (schema: ConditionUISchema) => {
    const cid = schema.condition_id;
    const props = getObjectRecord(getObjectRecord(schema.json_schema).properties);
    const values = conditions[cid] ?? {};

    if (cid === "weather") {
      return (
        <div key={cid} className="relative">
          <button
            type="button"
            onClick={() => setWeatherOpen((o) => !o)}
            className="flex min-h-[44px] items-center gap-1.5 rounded-full border border-light-outline bg-light-surface px-3.5 text-xs font-semibold text-light-on-surface dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
          >
            <Icon
              name={
                weatherPrecip === "snow"
                  ? "ac_unit"
                  : weatherPrecip === "rain"
                    ? "rainy"
                    : "sunny"
              }
              className="h-4 w-4"
            />
            <span className="tabular-nums">{Math.round(weatherTemp)}°C</span>
            {weatherPrecip !== "none" ? (
              <span className="capitalize">· {weatherPrecip}</span>
            ) : null}
            {weatherWindy ? <span>· Windy</span> : null}
            <Icon
              name={weatherOpen ? "expand_less" : "expand_more"}
              className="h-4 w-4"
            />
          </button>
        </div>
      );
    }

    if (cid === "availability") {
      return (
        <button
          key={cid}
          type="button"
          aria-pressed={onlyClean}
          onClick={() => updateConditionField(cid, "only_clean", !onlyClean)}
          className={`flex min-h-[44px] items-center gap-1.5 rounded-full border px-3.5 text-xs font-semibold transition ${
            onlyClean
              ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
              : "border-light-outline bg-light-surface text-light-on-surface dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
          }`}
        >
          <Icon name="check" className="h-4 w-4" />
          Clean-only
        </button>
      );
    }

    // Specialized compact select for single-enum plugins (event_type, mood, color_harmony) & generic fallback
    return (
      <div key={cid} className="flex flex-wrap items-center gap-1.5">
        {Object.entries(props).map(([propKey, rawProp]) => {
          const prop = getObjectRecord(rawProp);
          const enumVals = Array.isArray(prop.enum) ? prop.enum : null;
          const propType = typeof prop.type === "string" ? prop.type : "string";
          const currentVal = values[propKey];

          if (enumVals) {
            return (
              <label
                key={`${cid}.${propKey}`}
                className="flex min-h-[44px] items-center gap-1.5 rounded-full border border-light-outline bg-light-surface px-3 text-xs font-medium dark:border-dark-outline dark:bg-dark-surface"
              >
                <span className="text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  {schema.title}:
                </span>
                <select
                  aria-label={`${schema.title} ${propKey}`}
                  value={String(currentVal ?? prop.default ?? enumVals[0] ?? "")}
                  onChange={(e) => updateConditionField(cid, propKey, e.target.value)}
                  className="bg-transparent font-semibold text-light-on-surface focus:outline-none dark:text-dark-on-surface"
                >
                  {enumVals.map((ev) => (
                    <option key={String(ev)} value={String(ev)}>
                      {formatEnumLabel(String(ev))}
                    </option>
                  ))}
                </select>
              </label>
            );
          }

          if (propType === "boolean") {
            const checked = Boolean(currentVal);
            return (
              <button
                key={`${cid}.${propKey}`}
                type="button"
                aria-pressed={checked}
                onClick={() => updateConditionField(cid, propKey, !checked)}
                className={`flex min-h-[44px] items-center gap-1.5 rounded-full border px-3 text-xs font-semibold ${
                  checked
                    ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                    : "border-light-outline bg-light-surface text-light-on-surface dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
                }`}
              >
                {typeof prop.title === "string" ? prop.title : formatEnumLabel(propKey)}
              </button>
            );
          }

          if (propType === "number" || propType === "integer") {
            return (
              <label
                key={`${cid}.${propKey}`}
                className="flex min-h-[44px] items-center gap-1.5 rounded-full border border-light-outline bg-light-surface px-3 text-xs dark:border-dark-outline dark:bg-dark-surface"
              >
                <span className="text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  {formatEnumLabel(propKey)}:
                </span>
                <input
                  type="number"
                  value={currentVal === undefined ? "" : String(currentVal)}
                  onChange={(e) =>
                    updateConditionField(
                      cid,
                      propKey,
                      e.target.value === "" ? undefined : Number(e.target.value),
                    )
                  }
                  className="w-16 bg-transparent font-semibold tabular-nums focus:outline-none"
                />
              </label>
            );
          }

          return (
            <label
              key={`${cid}.${propKey}`}
              className="flex min-h-[44px] items-center gap-1.5 rounded-full border border-light-outline bg-light-surface px-3 text-xs dark:border-dark-outline dark:bg-dark-surface"
            >
              <span className="text-light-on-surface-variant dark:text-dark-on-surface-variant">
                {formatEnumLabel(propKey)}:
              </span>
              <input
                type="text"
                value={typeof currentVal === "string" ? currentVal : ""}
                onChange={(e) => updateConditionField(cid, propKey, e.target.value)}
                className="w-24 bg-transparent font-semibold focus:outline-none"
              />
            </label>
          );
        })}
      </div>
    );
  };

  return (
    <div className="mx-auto flex w-full max-w-2xl flex-col gap-4 px-4 pb-28 pt-4">
      {/* Header */}
      <header className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h1 className="font-headline text-2xl font-semibold tracking-tight">Style Me</h1>
            <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Weather-aware, deterministic outfits from your closet
            </p>
          </div>
          {throttled ? <ThrottlePill onClick={onOpenSettings} /> : null}
        </div>

        {/* Dismissible anchor pills */}
        {anchors.length > 0 ? (
          <div className="flex flex-wrap items-center gap-2">
            {anchors.map((a) => (
              <span
                key={a.id}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-light-outline bg-light-surface pl-3 pr-1 text-xs font-semibold dark:border-dark-outline dark:bg-dark-surface"
              >
                <Icon name="push_pin" className="h-3.5 w-3.5" filled />
                <span>Anchored: {a.name}</span>
                <button
                  type="button"
                  onClick={() => onRemoveAnchor(a.id)}
                  aria-label={`Remove anchor ${a.name}`}
                  className="flex h-9 w-9 items-center justify-center rounded-full hover:bg-light-cutout-well dark:hover:bg-dark-cutout-well"
                >
                  <Icon name="close" className="h-4 w-4" />
                </button>
              </span>
            ))}
            {anchors.length > 1 ? (
              <button
                type="button"
                onClick={onClearAnchors}
                className="min-h-[44px] px-2 text-xs font-semibold text-light-on-surface-variant underline dark:text-dark-on-surface-variant"
              >
                Clear all
              </button>
            ) : null}
          </div>
        ) : null}
      </header>

      {/* Prompt bar */}
      <form onSubmit={(e) => void handleParsePrompt(e)} className="flex gap-2">
        <div className="relative flex-1">
          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder='Try "rainy smart casual dinner in Tokyo"'
            className="min-h-[48px] w-full rounded-2xl border border-light-outline bg-light-surface pl-4 pr-3 text-sm text-light-on-surface placeholder:text-light-on-surface-variant focus:outline-none focus:ring-2 focus:ring-light-primary dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface dark:placeholder:text-dark-on-surface-variant dark:focus:ring-dark-primary"
          />
        </div>
        <button
          type="submit"
          disabled={parsingPrompt || !prompt.trim()}
          className="flex min-h-[48px] shrink-0 items-center justify-center gap-1.5 rounded-2xl bg-light-primary px-4 text-xs font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
        >
          <Icon name="auto_awesome" className="h-4 w-4" />
          {parsingPrompt ? "Parsing…" : "Apply"}
        </button>
      </form>

      {/* Schema-driven Condition Bar */}
      <section className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          {schemas.map(renderConditionControl)}
          <button
            type="button"
            disabled={generating || garments.length === 0}
            onClick={() => void generate()}
            className="flex min-h-[44px] items-center gap-1.5 rounded-full bg-light-primary px-4 text-xs font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
          >
            <Icon name="refresh" className={`h-4 w-4 ${generating ? "animate-spin" : ""}`} />
            {generating ? "Styling…" : "Generate"}
          </button>
        </div>

        {/* Weather popover */}
        {weatherOpen ? (
          <div className="space-y-3 rounded-2xl border border-light-outline bg-light-surface p-4 shadow-sm dark:border-dark-outline dark:bg-dark-surface">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wide text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Weather Controls
              </span>
              <div className="inline-flex rounded-xl border border-light-outline bg-light-cutout-well p-1 dark:border-dark-outline dark:bg-dark-background">
                {(["preset", "live"] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => updateConditionField("weather", "mode", m)}
                    className={`min-h-[36px] rounded-lg px-3 text-xs font-semibold capitalize ${
                      weatherMode === m
                        ? "bg-light-surface text-light-on-surface shadow-sm dark:bg-dark-surface dark:text-dark-on-surface"
                        : "text-light-on-surface-variant dark:text-dark-on-surface-variant"
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            </div>

            {weatherMode === "preset" ? (
              <>
                <label className="block space-y-1">
                  <div className="flex justify-between text-xs">
                    <span>Temperature</span>
                    <span className="font-mono font-semibold tabular-nums">
                      {Math.round(weatherTemp)}°C
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-10}
                    max={40}
                    step={1}
                    value={weatherTemp}
                    onChange={(e) =>
                      updateConditionField("weather", "temp_c", Number(e.target.value))
                    }
                    className="h-11 w-full accent-stone-900 dark:accent-stone-100"
                  />
                </label>

                <div className="flex flex-wrap items-center gap-2">
                  {(["none", "rain", "snow"] as const).map((p) => (
                    <button
                      key={p}
                      type="button"
                      aria-pressed={weatherPrecip === p}
                      onClick={() => updateConditionField("weather", "precip", p)}
                      className={`min-h-[44px] rounded-full border px-3.5 text-xs font-semibold capitalize ${
                        weatherPrecip === p
                          ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                          : "border-light-outline bg-light-background text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                      }`}
                    >
                      {p}
                    </button>
                  ))}
                  <button
                    type="button"
                    aria-pressed={weatherWindy}
                    onClick={() => updateConditionField("weather", "windy", !weatherWindy)}
                    className={`min-h-[44px] rounded-full border px-3.5 text-xs font-semibold ${
                      weatherWindy
                        ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                        : "border-light-outline bg-light-background text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                    }`}
                  >
                    Windy
                  </button>
                </div>
              </>
            ) : (
              <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Uses your saved home latitude/longitude from Settings (falls back to preset if unset).
              </p>
            )}
          </div>
        ) : null}
      </section>

      {error ? (
        <div className="rounded-2xl bg-light-error-container p-3 text-xs text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container">
          {error}
        </div>
      ) : null}

      {/* Amber closet gaps banner */}
      {gaps.length > 0 ? (
        <div className="rounded-2xl border border-amber-300/70 bg-light-warning-container p-3.5 text-xs text-light-on-warning-container dark:border-amber-700/60 dark:bg-dark-warning-container dark:text-dark-on-warning-container">
          <p className="font-semibold">Closet gaps detected</p>
          <ul className="mt-1 space-y-0.5">
            {gaps.map((g, i) => (
              <li key={`${g.slot}-${i}`}>
                <span className="font-semibold">{formatSlotLabel(g.slot)}:</span> {g.reason}
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {/* Empty closet state */}
      {garments.length === 0 ? (
        <div className="flex flex-col items-center gap-2 rounded-3xl border border-light-outline bg-light-surface p-8 text-center dark:border-dark-outline dark:bg-dark-surface">
          <Icon
            name="checkroom"
            className="h-10 w-10 text-light-on-surface-variant dark:text-dark-on-surface-variant"
          />
          <p className="font-headline text-base font-semibold">Your closet is empty</p>
          <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Scan a few tops, bottoms, and shoes to start building outfits.
          </p>
        </div>
      ) : activeOutfit ? (
        <div className="space-y-4">
          {/* Variant stepper */}
          <div className="flex items-center justify-between gap-2 rounded-2xl border border-light-outline bg-light-surface px-3 py-2 dark:border-dark-outline dark:bg-dark-surface">
            <button
              type="button"
              disabled={currentIdx <= 0}
              onClick={() => setCurrentIdx((i) => Math.max(0, i - 1))}
              aria-label="Previous outfit"
              className="flex h-11 w-11 items-center justify-center rounded-xl border border-light-outline disabled:opacity-40 dark:border-dark-outline"
            >
              <Icon name="arrow_back" className="h-4 w-4" />
            </button>
            <div className="text-center">
              <p className="font-headline text-sm font-semibold tabular-nums">
                Outfit {currentIdx + 1} of {outfits.length}
              </p>
              <p className="text-xs text-light-on-surface-variant tabular-nums dark:text-dark-on-surface-variant">
                Score {Math.round(activeOutfit.total_score)}/100
                {activeOutfit.is_complete ? "" : " · Partial"}
              </p>
            </div>
            <button
              type="button"
              disabled={currentIdx >= outfits.length - 1}
              onClick={() => setCurrentIdx((i) => Math.min(outfits.length - 1, i + 1))}
              aria-label="Next outfit"
              className="flex h-11 w-11 items-center justify-center rounded-xl border border-light-outline disabled:opacity-40 dark:border-dark-outline"
            >
              <Icon name="arrow_back" className="h-4 w-4 rotate-180" />
            </button>
          </div>

          {/* Stacked outfit layer rows */}
          <div className="space-y-2.5">
            {sortedSlots.map(([slot, garment]) => {
              const isLocked = Boolean(lockedSlots[slot]);
              const isRerolling = rerollingSlot === slot;
              const primaryColor = garment.colors_json?.[0];
              return (
                <article
                  key={`${slot}-${garment.id}`}
                  className="flex items-center gap-3 rounded-2xl border border-light-outline bg-light-surface p-2.5 dark:border-dark-outline dark:bg-dark-surface"
                >
                  <CutoutWell
                    src={blobUrl(garment.thumb_image_key)}
                    alt={garment.name}
                    className="h-20 w-20 shrink-0 rounded-xl"
                  />
                  <div className="min-w-0 flex-1 space-y-1">
                    <p className="text-[11px] font-semibold uppercase tracking-wide text-light-on-surface-variant dark:text-dark-on-surface-variant">
                      {formatSlotLabel(slot)}
                    </p>
                    <p className="truncate font-headline text-sm font-semibold">
                      {garment.name}
                    </p>
                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      {primaryColor ? <SwatchPill swatch={primaryColor} /> : null}
                      <span className="rounded-full bg-light-cutout-well px-2 py-0.5 font-mono text-[11px] font-semibold tabular-nums dark:bg-dark-cutout-well">
                        F{garment.formality}·W{garment.warmth_weight}
                      </span>
                      <span className="text-[11px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                        {formatCategoryLabel(garment.category)}
                      </span>
                    </div>
                  </div>
                  <div className="flex shrink-0 flex-col gap-1">
                    <button
                      type="button"
                      onClick={() => toggleLockSlot(slot)}
                      aria-label={isLocked ? `Unlock ${formatSlotLabel(slot)}` : `Lock ${formatSlotLabel(slot)}`}
                      aria-pressed={isLocked}
                      className={`flex h-11 w-11 items-center justify-center rounded-xl border transition ${
                        isLocked
                          ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                          : "border-light-outline bg-light-background text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface-variant"
                      }`}
                    >
                      <Icon name="push_pin" className="h-4 w-4" filled={isLocked} />
                    </button>
                    <button
                      type="button"
                      disabled={isLocked || isRerolling}
                      onClick={() => void handleRerollSlot(slot)}
                      aria-label={`Reroll ${formatSlotLabel(slot)}`}
                      className="flex h-11 w-11 items-center justify-center rounded-xl border border-light-outline bg-light-background text-light-on-surface disabled:opacity-40 dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                    >
                      <Icon
                        name="refresh"
                        className={`h-4 w-4 ${isRerolling ? "animate-spin" : ""}`}
                      />
                    </button>
                  </div>
                </article>
              );
            })}
          </div>

          {/* Collapsible score breakdown */}
          <section className="overflow-hidden rounded-2xl border border-light-outline bg-light-surface dark:border-dark-outline dark:bg-dark-surface">
            <button
              type="button"
              onClick={() => setBreakdownOpen((o) => !o)}
              className="flex min-h-[48px] w-full items-center justify-between px-4 text-sm font-semibold"
            >
              <span className="tabular-nums">
                Why this works · Score {Math.round(activeOutfit.total_score)}/100
              </span>
              <Icon
                name={breakdownOpen ? "expand_less" : "expand_more"}
                className="h-5 w-5"
              />
            </button>
            {breakdownOpen ? (
              <div className="space-y-3 border-t border-light-outline px-4 py-3 dark:border-dark-outline">
                {stylistNote ? (
                  <p className="rounded-xl bg-light-cutout-well p-3 text-xs leading-relaxed text-light-on-surface dark:bg-dark-cutout-well dark:text-dark-on-surface">
                    {stylistNote}
                  </p>
                ) : null}
                {Object.entries(activeOutfit.score_breakdown ?? {}).map(([ruleId, rawDetail]) => {
                  const detail = getObjectRecord(rawDetail);
                  const score = typeof detail.score === "number" ? detail.score : 0;
                  const reason = typeof detail.reason === "string" ? detail.reason : "";
                  return (
                    <div key={ruleId} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold capitalize">{formatEnumLabel(ruleId)}</span>
                        <span className="font-mono tabular-nums">{Math.round(score)}/100</span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-light-cutout-well dark:bg-dark-cutout-well">
                        <div
                          style={{ width: `${Math.max(0, Math.min(100, score))}%` }}
                          className="h-full rounded-full bg-light-primary dark:bg-dark-primary"
                        />
                      </div>
                      {reason ? (
                        <p className="text-[11px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                          {reason}
                        </p>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            ) : null}
          </section>

          {/* Save to Lookbook */}
          <button
            type="button"
            disabled={saving}
            onClick={() => void handleSaveOutfit()}
            className="flex min-h-[50px] w-full items-center justify-center gap-2 rounded-2xl bg-light-primary px-5 text-sm font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
          >
            <Icon name={savedFeedback ? "check" : "bookmark_add"} className="h-5 w-5" />
            {saving ? "Saving…" : savedFeedback ? "Saved to Lookbook" : "Save to Lookbook"}
          </button>
        </div>
      ) : !generating ? (
        <div className="rounded-3xl border border-light-outline bg-light-surface p-6 text-center text-sm text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface-variant">
          No outfits matched these conditions. Try loosening the event or weather filters.
        </div>
      ) : null}
    </div>
  );
}
