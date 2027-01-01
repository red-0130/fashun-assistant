import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  blobUrl,
  type ConditionUISchema,
  type EmptySlotGap,
  type GeneratedOutfit,
} from "../api/client";
import { getErrorMessage } from "../api/port";
import { Icon } from "../components/Icon";
import {
  CutoutWell,
  SwatchPill,
  ThrottlePill,
  formatCategoryLabel,
  formatSlotLabel,
} from "../components/Primitives";
import { shareOutfit } from "../utils/outfitShare";
import { useWorkspace } from "../workspace/WorkspaceContext";
import { buildDefaultStyleMeConditions } from "../workspace/wardrobeWorkspace";

export interface StyleMeScreenProps {
  onOpenSettings: () => void;
}

export interface OutfitSelectionBarProps {
  currentIndex: number;
  total: number;
  score: number;
  isComplete?: boolean;
  onSelectIndex: (index: number) => void;
}

function getScoreTierClasses(roundedScore: number): string {
  if (roundedScore >= 80) {
    return "bg-light-success-container text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container";
  }
  if (roundedScore >= 60) {
    return "bg-light-warning-container text-light-on-warning-container dark:bg-dark-warning-container dark:text-dark-on-warning-container";
  }
  return "bg-light-error-container text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container";
}

export function OutfitSelectionBar({
  currentIndex,
  total,
  score,
  isComplete = true,
  onSelectIndex,
}: OutfitSelectionBarProps) {
  const roundedScore = Math.round(score);
  return (
    <div className="flex items-center justify-between gap-2 rounded-2xl border border-light-outline bg-light-surface px-3 py-2.5 shadow-sm dark:border-dark-outline dark:bg-dark-surface">
      <div className="flex min-w-0 items-center gap-2.5">
        <button
          type="button"
          disabled={currentIndex <= 0}
          onClick={() => onSelectIndex(currentIndex - 1)}
          aria-label="Previous outfit"
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-light-outline text-light-on-surface disabled:opacity-40 dark:border-dark-outline dark:text-dark-on-surface"
        >
          <Icon name="chevron_left" className="h-4 w-4" />
        </button>
        <div className="flex min-w-0 flex-col items-center gap-1">
          <div className="flex items-center gap-1.5">
            <p className="whitespace-nowrap font-headline text-sm font-semibold tabular-nums">
              Outfit {currentIndex + 1} of {total}
            </p>
            {isComplete === false ? (
              <span className="rounded-full bg-light-warning-container px-1.5 py-0.5 text-[10px] font-semibold leading-none text-light-on-warning-container dark:bg-dark-warning-container dark:text-dark-on-warning-container">
                Partial
              </span>
            ) : null}
          </div>
          {total > 1 ? (
            <div role="group" aria-label="Select outfit" className="flex items-center">
              {Array.from({ length: total }, (_, idx) => {
                const isActive = idx === currentIndex;
                return (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => onSelectIndex(idx)}
                    aria-label={`Outfit ${idx + 1} of ${total}`}
                    aria-current={isActive ? "true" : undefined}
                    className="flex h-4 items-center justify-center rounded-full px-[3px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-light-primary dark:focus-visible:ring-dark-primary"
                  >
                    <span
                      className={`h-1.5 w-1.5 rounded-full transition-colors ${
                        isActive
                          ? "bg-light-primary dark:bg-dark-primary"
                          : "bg-stone-300 hover:bg-stone-400 dark:bg-stone-600 dark:hover:bg-stone-500"
                      }`}
                    />
                  </button>
                );
              })}
            </div>
          ) : null}
        </div>
        <button
          type="button"
          disabled={currentIndex >= total - 1}
          onClick={() => onSelectIndex(currentIndex + 1)}
          aria-label="Next outfit"
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-light-outline text-light-on-surface disabled:opacity-40 dark:border-dark-outline dark:text-dark-on-surface"
        >
          <Icon name="chevron_right" className="h-4 w-4" />
        </button>
      </div>
      <span
        className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold tabular-nums ${getScoreTierClasses(roundedScore)}`}
      >
        <Icon name="star" className="h-3.5 w-3.5 shrink-0" filled />
        <span>{roundedScore}/100</span>
      </span>
    </div>
  );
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

export function countModifiedConditions(
  schemas: ConditionUISchema[],
  conditions: Record<string, Record<string, unknown>>,
): number {
  const defaults = buildDefaultStyleMeConditions(schemas);
  let count = 0;
  for (const schema of schemas) {
    const cid = schema.condition_id;
    const props = getObjectRecord(getObjectRecord(schema.json_schema).properties);
    const defaultValues = defaults[cid] ?? {};
    const currentValues = conditions[cid] ?? {};
    const keys = new Set([...Object.keys(props), ...Object.keys(defaultValues)]);
    const modified = Array.from(keys).some((key) => {
      const prop = getObjectRecord(props[key]);
      const enumVals = Array.isArray(prop.enum) ? prop.enum : null;
      const fallback = prop.default !== undefined ? prop.default : enumVals?.[0];
      const base = defaultValues[key] !== undefined ? defaultValues[key] : fallback;
      const curr = currentValues[key];
      if (curr === undefined) return false;
      if (Object.is(curr, base)) return false;
      return JSON.stringify(curr) !== JSON.stringify(base);
    });
    if (modified) count += 1;
  }
  return count;
}

export interface OutfitActionBarProps {
  saving: boolean;
  savedFeedback: boolean;
  sharing: boolean;
  sharedFeedback: boolean;
  onSave: () => void;
  onShare: () => void;
}

export function OutfitActionBar({
  saving,
  savedFeedback,
  sharing,
  sharedFeedback,
  onSave,
  onShare,
}: OutfitActionBarProps) {
  return (
    <div className="flex items-center gap-2.5">
      <button
        type="button"
        disabled={saving}
        onClick={onSave}
        className="flex min-h-[50px] flex-1 items-center justify-center gap-2 rounded-2xl bg-light-primary px-5 text-sm font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
      >
        <Icon name={savedFeedback ? "check" : "bookmark_add"} className="h-5 w-5" />
        {saving ? "Saving…" : savedFeedback ? "Saved to Lookbook" : "Save to Lookbook"}
      </button>
      <button
        type="button"
        disabled={sharing}
        onClick={onShare}
        aria-label={
          sharing ? "Preparing outfit image" : sharedFeedback ? "Outfit shared" : "Share outfit"
        }
        title="Share outfit"
        className="flex h-[50px] w-[50px] shrink-0 items-center justify-center rounded-2xl border border-light-outline bg-light-surface text-light-on-surface transition disabled:opacity-50 dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
      >
        {sharing ? (
          <Icon name="refresh" className="h-5 w-5 animate-spin" />
        ) : (
          <Icon name={sharedFeedback ? "check" : "share"} className="h-5 w-5" />
        )}
      </button>
    </div>
  );
}

export function StyleMeScreen({ onOpenSettings }: StyleMeScreenProps) {
  const { workspace, state } = useWorkspace();
  const {
    user,
    garments,
    anchors,
    conditions: schemas,
    styleMeConditions,
    resolvedWeather,
    throttled,
  } = state;
  const conditions = useMemo(
    () =>
      Object.keys(styleMeConditions).length > 0
        ? styleMeConditions
        : buildDefaultStyleMeConditions(schemas),
    [schemas, styleMeConditions],
  );
  const [weatherOpen, setWeatherOpen] = useState(false);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [locating, setLocating] = useState(false);
  const [locationError, setLocationError] = useState<string | null>(null);

  const [prompt, setPrompt] = useState("");
  const [parsingPrompt, setParsingPrompt] = useState(false);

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
  const [sharing, setSharing] = useState(false);
  const [sharedFeedback, setSharedFeedback] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const initializedRef = useRef(schemas.length > 0);
  const generateSeqRef = useRef(0);
  const debounceTimerRef = useRef<number | null>(null);
  const shareFeedbackTimerRef = useRef<number | null>(null);

  const clearShareFeedback = useCallback(() => {
    if (shareFeedbackTimerRef.current !== null) {
      window.clearTimeout(shareFeedbackTimerRef.current);
      shareFeedbackTimerRef.current = null;
    }
    setSharedFeedback(false);
  }, []);

  const clearPendingGenerate = useCallback(() => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      clearPendingGenerate();
      if (shareFeedbackTimerRef.current !== null) {
        window.clearTimeout(shareFeedbackTimerRef.current);
        shareFeedbackTimerRef.current = null;
      }
    };
  }, [clearPendingGenerate]);

  // Load schema-driven conditions once (cached in workspace)
  useEffect(() => {
    if (schemas.length > 0) {
      if (!initializedRef.current) {
        if (Object.keys(styleMeConditions).length === 0) {
          workspace.setStyleMeConditions(buildDefaultStyleMeConditions(schemas));
        }
        initializedRef.current = true;
      }
      return;
    }
    let active = true;
    void workspace
      .ensureConditions()
      .then(() => {
        if (!active) return;
        initializedRef.current = true;
      })
      .catch((err) => {
        if (!active) return;
        setError(getErrorMessage(err, "Could not load condition plugins."));
      });
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [schemas, workspace]);

  const generate = useCallback(
    async (overrideConditions?: Record<string, Record<string, unknown>>) => {
      clearPendingGenerate();
      if (garments.length === 0) return;
      const seq = ++generateSeqRef.current;
      setError(null);
      setSavedFeedback(false);
      clearShareFeedback();
      setGenerating(true);
      try {
        const res = await workspace.generateOutfits({
          anchor_garment_ids: anchors.map((a) => a.id),
          conditions: overrideConditions ?? conditions,
          limit: 10,
          include_ai_note: false,
        });
        if (seq !== generateSeqRef.current) return;
        setOutfits(res.outfits);
        setCurrentIdx(0);
        setGaps(res.closet_gaps ?? []);
        setStylistNote(res.stylist_note ?? null);
      } catch (err) {
        if (seq !== generateSeqRef.current) return;
        setError(getErrorMessage(err, "Could not generate outfits."));
      } finally {
        if (seq === generateSeqRef.current) {
          setGenerating(false);
        }
      }
    },
    [anchors, clearPendingGenerate, conditions, garments.length, workspace],
  );

  const scheduleGenerate = useCallback(
    (nextConditions: Record<string, Record<string, unknown>>, immediate: boolean) => {
      clearPendingGenerate();
      if (immediate) {
        void generate(nextConditions);
        return;
      }
      debounceTimerRef.current = window.setTimeout(() => {
        debounceTimerRef.current = null;
        void generate(nextConditions);
      }, 250);
    },
    [clearPendingGenerate, generate],
  );

  const updateConditionField = (
    conditionId: string,
    key: string,
    value: unknown,
    options?: { debounce?: boolean },
  ) => {
    const next: Record<string, Record<string, unknown>> = {
      ...conditions,
      [conditionId]: {
        ...(conditions[conditionId] ?? {}),
        [key]: value,
      },
    };
    workspace.setStyleMeConditions(next);
    scheduleGenerate(next, !options?.debounce);
  };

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

  const handlePromptSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = prompt.trim();
    if (!trimmed) {
      void generate();
      return;
    }
    setError(null);
    setParsingPrompt(true);
    try {
      const res = await workspace.parsePrompt(trimmed);
      const merged: Record<string, Record<string, unknown>> = { ...conditions };
      for (const [k, v] of Object.entries(res.conditions ?? {})) {
        merged[k] = {
          ...(merged[k] ?? {}),
          ...getObjectRecord(v),
        };
      }
      workspace.setStyleMeConditions(merged);
      await generate(merged);
    } catch (err) {
      setError(getErrorMessage(err, "Could not parse prompt."));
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
      const res = await workspace.rerollSlot({
        current_items_by_slot: currentMap,
        target_slot: targetSlot,
        conditions,
        limit: 5,
      });
      if (res.alternatives.length > 0) {
        const nextOutfit = res.alternatives[0];
        setOutfits((prev) => prev.map((o, idx) => (idx === currentIdx ? nextOutfit : o)));
        setSavedFeedback(false);
        clearShareFeedback();
      }
    } catch (err) {
      setError(getErrorMessage(err, "No alternate garment for that slot."));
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
      await workspace.saveOutfit({
        name: activeOutfit.template
          ? `${formatEnumLabel(activeOutfit.template)} Look`
          : "Saved Look",
        garment_ids_by_slot: garmentIdsBySlot,
        conditions_snapshot: conditions,
        total_score: activeOutfit.total_score,
        score_breakdown: activeOutfit.score_breakdown,
        stylist_note: stylistNote,
        is_favorite: true,
      });
      setSavedFeedback(true);
    } catch (err) {
      setError(getErrorMessage(err, "Could not save outfit."));
    } finally {
      setSaving(false);
    }
  };

  const handleShareOutfit = async () => {
    if (!activeOutfit || sortedSlots.length === 0 || sharing) return;
    setError(null);
    clearShareFeedback();
    setSharing(true);
    try {
      const outcome = await shareOutfit(sortedSlots.map(([, garment]) => garment));
      if (outcome === "shared" || outcome === "downloaded") {
        setSharedFeedback(true);
        shareFeedbackTimerRef.current = window.setTimeout(() => {
          shareFeedbackTimerRef.current = null;
          setSharedFeedback(false);
        }, 2500);
      }
    } catch (err) {
      setError(getErrorMessage(err, "Could not create outfit image."));
    } finally {
      setSharing(false);
    }
  };

  const weatherCond = conditions.weather ?? {};
  const presetTemp = typeof weatherCond.temp_c === "number" ? weatherCond.temp_c : 20;
  const presetPrecip = typeof weatherCond.precip === "string" ? weatherCond.precip : "none";
  const presetWindy = Boolean(weatherCond.windy);
  const weatherMode = typeof weatherCond.mode === "string" ? weatherCond.mode : "preset";
  const hasSavedCoords = user?.default_lat != null && user?.default_lon != null;
  const hasLiveWeather =
    weatherMode === "live" &&
    hasSavedCoords &&
    resolvedWeather !== null &&
    resolvedWeather.mode === "live" &&
    typeof resolvedWeather.temp_c === "number";
  const isLiveFallback =
    weatherMode === "live" &&
    hasSavedCoords &&
    resolvedWeather?.source === "fallback_preset";
  const displayTemp = hasLiveWeather
    ? (resolvedWeather.temp_c as number)
    : presetTemp;
  const displayPrecip =
    hasLiveWeather && typeof resolvedWeather.precip === "string"
      ? resolvedWeather.precip
      : presetPrecip;
  const displayWindy = hasLiveWeather
    ? Boolean(resolvedWeather.windy)
    : presetWindy;

  const handleWeatherModeChange = (mode: "preset" | "live") => {
    if (mode === weatherMode) return;
    const next: Record<string, Record<string, unknown>> = {
      ...conditions,
      weather: {
        ...(conditions.weather ?? {}),
        mode,
      },
    };
    workspace.setStyleMeConditions(next);
    scheduleGenerate(next, true);
  };

  const handleUseCurrentLocation = () => {
    setLocationError(null);
    if (!navigator.geolocation) {
      setLocationError("Geolocation is not supported by this browser.");
      return;
    }
    if (!user) return;
    setLocating(true);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const default_lat = Number(pos.coords.latitude.toFixed(4));
        const default_lon = Number(pos.coords.longitude.toFixed(4));
        void workspace
          .updatePreferences({
            default_lat,
            default_lon,
            default_currency: user.default_currency,
            ai_features_enabled: user.ai_features_enabled,
          })
          .then(() => {
            void generate(conditions);
          })
          .catch((err) => {
            setLocationError(getErrorMessage(err, "Failed to save location."));
          })
          .finally(() => {
            setLocating(false);
          });
      },
      () => {
        setLocationError("Unable to read your location. Enter coordinates in Settings.");
        setLocating(false);
      },
      { timeout: 8000 },
    );
  };

  const weatherSchema = schemas.find((s) => s.condition_id === "weather");
  const availabilitySchema = schemas.find((s) => s.condition_id === "availability");
  const eventSchema = schemas.find((s) => s.condition_id === "event_type");
  const otherSchemas = useMemo(
    () =>
      schemas.filter(
        (s) =>
          s.condition_id !== "weather" &&
          s.condition_id !== "availability" &&
          s.condition_id !== "event_type",
      ),
    [schemas],
  );
  const activeOtherFilterCount = useMemo(
    () => countModifiedConditions(otherSchemas, conditions),
    [conditions, otherSchemas],
  );

  const toggleWeatherPanel = () => {
    setWeatherOpen((prev) => {
      const next = !prev;
      if (next) setFiltersOpen(false);
      return next;
    });
  };

  const toggleFiltersPanel = () => {
    setFiltersOpen((prev) => {
      const next = !prev;
      if (next) setWeatherOpen(false);
      return next;
    });
  };

  const availabilityCond = conditions.availability ?? {};
  const onlyClean = availabilityCond.only_clean !== false;

  const eventProps = eventSchema
    ? getObjectRecord(getObjectRecord(eventSchema.json_schema).properties)
    : {};
  const eventProp = getObjectRecord(eventProps.event);
  const eventEnumVals = Array.isArray(eventProp.enum) ? eventProp.enum : null;
  const eventValues = eventSchema ? (conditions[eventSchema.condition_id] ?? {}) : {};
  const currentEventVal = String(
    eventValues.event ?? eventProp.default ?? eventEnumVals?.[0] ?? "",
  );

  const renderConditionControl = (schema: ConditionUISchema) => {
    const cid = schema.condition_id;
    const props = getObjectRecord(getObjectRecord(schema.json_schema).properties);
    const values = conditions[cid] ?? {};

    // Specialized compact select for single-enum plugins (mood, color_harmony) & generic fallback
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
                      { debounce: true },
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
                onChange={(e) =>
                  updateConditionField(cid, propKey, e.target.value, { debounce: true })
                }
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
        <div className="space-y-1">
          <div className="flex items-center justify-between gap-2">
            <h1 className="font-headline text-2xl font-semibold tracking-tight">Style Me</h1>
            <div className="flex shrink-0 items-center gap-1.5">
              {throttled ? <ThrottlePill onClick={onOpenSettings} /> : null}
              {weatherSchema ? (
                <button
                  type="button"
                  aria-expanded={weatherOpen}
                  onClick={toggleWeatherPanel}
                  className={`flex min-h-[36px] items-center gap-1.5 rounded-full border px-3 text-xs font-semibold transition ${
                    weatherOpen
                      ? "border-light-primary bg-light-cutout-well text-light-on-surface dark:border-dark-primary dark:bg-dark-cutout-well dark:text-dark-on-surface"
                      : "border-light-outline bg-light-surface text-light-on-surface dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
                  }`}
                >
                  <Icon
                    name={
                      displayPrecip === "snow"
                        ? "ac_unit"
                        : displayPrecip === "rain"
                          ? "rainy"
                          : "sunny"
                    }
                    className="h-4 w-4"
                  />
                  <span className="tabular-nums">{Math.round(displayTemp)}°C</span>
                  {displayPrecip !== "none" ? (
                    <span className="capitalize">· {displayPrecip}</span>
                  ) : null}
                  {displayWindy ? <span>· Windy</span> : null}
                </button>
              ) : null}
            </div>
          </div>
          <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Weather-aware, deterministic outfits from your closet
          </p>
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
                  onClick={() => workspace.removeAnchor(a.id)}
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
                onClick={() => workspace.clearAnchors()}
                className="min-h-[44px] px-2 text-xs font-semibold text-light-on-surface-variant underline dark:text-dark-on-surface-variant"
              >
                Clear all
              </button>
            ) : null}
          </div>
        ) : null}
      </header>

      {/* Weather controls panel */}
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
                  onClick={() => handleWeatherModeChange(m)}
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
                    {Math.round(presetTemp)}°C
                  </span>
                </div>
                <input
                  type="range"
                  min={-10}
                  max={40}
                  step={1}
                  value={presetTemp}
                  onChange={(e) =>
                    updateConditionField("weather", "temp_c", Number(e.target.value), {
                      debounce: true,
                    })
                  }
                  className="h-11 w-full accent-stone-900 dark:accent-stone-100"
                />
              </label>

              <div className="flex flex-wrap items-center gap-2">
                {(["none", "rain", "snow"] as const).map((p) => (
                  <button
                    key={p}
                    type="button"
                    aria-pressed={presetPrecip === p}
                    onClick={() => updateConditionField("weather", "precip", p)}
                    className={`min-h-[44px] rounded-full border px-3.5 text-xs font-semibold capitalize ${
                      presetPrecip === p
                        ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                        : "border-light-outline bg-light-background text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                    }`}
                  >
                    {p}
                  </button>
                ))}
                <button
                  type="button"
                  aria-pressed={presetWindy}
                  onClick={() => updateConditionField("weather", "windy", !presetWindy)}
                  className={`min-h-[44px] rounded-full border px-3.5 text-xs font-semibold ${
                    presetWindy
                      ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                      : "border-light-outline bg-light-background text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                  }`}
                >
                  Windy
                </button>
              </div>
            </>
          ) : (
            <div className="space-y-2.5">
              {!hasSavedCoords ? (
                <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  Home coordinates aren&apos;t configured yet. Currently using preset fallback ({Math.round(presetTemp)}°C).
                </p>
              ) : isLiveFallback ? (
                <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  Live weather is temporarily unavailable. Currently using preset fallback ({Math.round(presetTemp)}°C).
                </p>
              ) : (
                <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  Live weather uses your saved home coordinates from Settings.
                </p>
              )}
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={locating}
                  onClick={() => void handleUseCurrentLocation()}
                  className="min-h-[40px] rounded-xl bg-light-primary px-3.5 text-xs font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
                >
                  {locating ? "Locating…" : "Use current location"}
                </button>
                <button
                  type="button"
                  onClick={onOpenSettings}
                  className="min-h-[40px] rounded-xl border border-light-outline bg-light-background px-3.5 text-xs font-semibold text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                >
                  Open Settings
                </button>
              </div>
              {locationError ? (
                <p className="text-xs text-light-on-error-container dark:text-dark-on-error-container">
                  {locationError}
                </p>
              ) : null}
            </div>
          )}
        </div>
      ) : null}

      {/* Unified prompt / generate bar */}
      <form
        onSubmit={(e) => void handlePromptSubmit(e)}
        className="flex items-center gap-2 rounded-2xl border border-light-outline bg-light-surface p-1.5 pl-3.5 shadow-sm focus-within:ring-2 focus-within:ring-light-primary dark:border-dark-outline dark:bg-dark-surface dark:focus-within:ring-dark-primary"
      >
        <Icon
          name="search"
          className="h-4 w-4 shrink-0 text-light-on-surface-variant dark:text-dark-on-surface-variant"
        />
        <input
          type="text"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder='Try "rainy smart casual dinner in Tokyo"'
          className="min-w-0 flex-1 bg-transparent text-sm text-light-on-surface placeholder:text-light-on-surface-variant focus:outline-none dark:text-dark-on-surface dark:placeholder:text-dark-on-surface-variant"
        />
        <button
          type="submit"
          disabled={parsingPrompt || generating || (!prompt.trim() && garments.length === 0)}
          className="flex min-h-[40px] shrink-0 items-center justify-center gap-1.5 rounded-xl bg-light-primary px-3.5 text-xs font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
        >
          <Icon name="auto_awesome" className="h-4 w-4" />
          {parsingPrompt ? "Parsing…" : generating ? "Styling…" : "Generate"}
        </button>
      </form>

      {/* Compact filter quick-bar & collapsible extra filters */}
      {availabilitySchema || eventSchema || otherSchemas.length > 0 ? (
        <section className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            {availabilitySchema ? (
              <button
                type="button"
                aria-pressed={onlyClean}
                onClick={() => updateConditionField("availability", "only_clean", !onlyClean)}
                className={`flex min-h-[44px] shrink-0 items-center gap-1.5 rounded-full border px-4 text-xs font-semibold transition ${
                  onlyClean
                    ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                    : "border-light-outline bg-light-surface text-light-on-surface dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
                }`}
              >
                <Icon name="check" className="h-4 w-4" />
                Clean-only
              </button>
            ) : null}

            {eventSchema && eventEnumVals ? (
              <div className="relative flex min-h-[44px] min-w-0 flex-1 items-center rounded-full border border-light-outline bg-light-surface dark:border-dark-outline dark:bg-dark-surface sm:flex-none">
                <select
                  aria-label="Event"
                  value={currentEventVal}
                  onChange={(e) =>
                    updateConditionField(eventSchema.condition_id, "event", e.target.value)
                  }
                  className="h-full min-h-[44px] w-full appearance-none rounded-full bg-transparent pl-4 pr-9 text-xs font-semibold text-light-on-surface focus:outline-none dark:text-dark-on-surface"
                >
                  {eventEnumVals.map((ev) => (
                    <option key={String(ev)} value={String(ev)}>
                      {formatEnumLabel(String(ev))}
                    </option>
                  ))}
                </select>
                <Icon
                  name="expand_more"
                  className="pointer-events-none absolute right-3 h-4 w-4 text-light-on-surface-variant dark:text-dark-on-surface-variant"
                />
              </div>
            ) : null}

            {otherSchemas.length > 0 ? (
              <button
                type="button"
                aria-expanded={filtersOpen}
                onClick={toggleFiltersPanel}
                className={`flex min-h-[44px] shrink-0 items-center gap-1.5 rounded-xl border px-3.5 text-xs font-semibold transition ${
                  filtersOpen
                    ? "border-light-primary bg-light-cutout-well text-light-on-surface dark:border-dark-primary dark:bg-dark-cutout-well dark:text-dark-on-surface"
                    : "border-light-outline bg-light-surface text-light-on-surface dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
                }`}
              >
                <Icon name="tune" className="h-4 w-4" />
                <span>Filters</span>
                {activeOtherFilterCount > 0 ? (
                  <span className="inline-flex h-5 min-w-[20px] items-center justify-center rounded-full bg-light-primary px-1.5 text-[11px] font-semibold tabular-nums text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary">
                    {activeOtherFilterCount}
                  </span>
                ) : null}
              </button>
            ) : null}
          </div>

          {filtersOpen && otherSchemas.length > 0 ? (
            <div className="space-y-3 rounded-2xl border border-light-outline bg-light-surface p-4 shadow-sm dark:border-dark-outline dark:bg-dark-surface">
              <span className="block text-xs font-semibold uppercase tracking-wide text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Filters
              </span>
              <div className="flex flex-wrap items-center gap-2">
                {otherSchemas.map(renderConditionControl)}
              </div>
            </div>
          ) : null}
        </section>
      ) : null}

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
          <OutfitSelectionBar
            currentIndex={currentIdx}
            total={outfits.length}
            score={activeOutfit.total_score}
            isComplete={activeOutfit.is_complete}
            onSelectIndex={(nextIdx) => {
              setCurrentIdx(Math.max(0, Math.min(outfits.length - 1, nextIdx)));
              setSavedFeedback(false);
              clearShareFeedback();
            }}
          />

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

          {/* Save to Lookbook & Share */}
          <OutfitActionBar
            saving={saving}
            savedFeedback={savedFeedback}
            sharing={sharing}
            sharedFeedback={sharedFeedback}
            onSave={() => void handleSaveOutfit()}
            onShare={() => void handleShareOutfit()}
          />
        </div>
      ) : !generating ? (
        <div className="rounded-3xl border border-light-outline bg-light-surface p-6 text-center text-sm text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface-variant">
          No outfits matched these conditions. Try loosening the event or weather filters.
        </div>
      ) : null}
    </div>
  );
}
