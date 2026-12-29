import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  BODY_SLOTS,
  PATTERNS,
  SLOT_CATEGORIES,
  WEATHER_TRAITS,
  apiFetch,
  blobUrl,
  type BodySlot,
  type ColorSwatch,
  type CropBox,
  type Garment,
  type LLMStatus,
  type StagedScan,
} from "../api/client";
import { Icon } from "../components/Icon";
import {
  CutoutWell,
  SwatchPill,
  ThrottlePill,
  formatCategoryLabel,
  formatSlotLabel,
} from "../components/Primitives";
import { clampCropBox, normalizeImageForUpload } from "../utils/image";

export interface ScannerSheetProps {
  mode: "closet_draft" | "buy_or_not";
  onClose?: () => void;
  onCommitted?: (g: Garment) => void;
  onScanReady?: (scan: StagedScan) => void;
}

type IngestTab = "camera" | "upload" | "url";
type DragCorner = "nw" | "ne" | "sw" | "se" | "move";

const DEFAULT_CROP: CropBox = { x: 0.08, y: 0.08, w: 0.84, h: 0.84 };

function formatTraitLabel(trait: string): string {
  return trait
    .split("_")
    .map((part) => (part ? part[0].toUpperCase() + part.slice(1) : ""))
    .join(" ");
}

function defaultNameFromAttrs(category: string, colors: ColorSwatch[]): string {
  const family = colors[0]?.family ? colors[0].family.replace(/_/g, " ") : "";
  const cat = formatCategoryLabel(category);
  const combined = `${family} ${cat}`.trim();
  return combined ? combined[0].toUpperCase() + combined.slice(1) : cat;
}

export interface RefineButtonState {
  visible: boolean;
  disabled: boolean;
  reason: string | null;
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

export function diffRefinedAttributes(
  before: Record<string, unknown>,
  after: Record<string, unknown>,
): string[] {
  const changed: string[] = [];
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
  if (normalizedStringSet(before.weather_traits) !== normalizedStringSet(after.weather_traits)) {
    changed.push("Weather traits");
  }
  if (normalizedStringSet(before.seasons) !== normalizedStringSet(after.seasons)) {
    changed.push("Seasons");
  }
  return changed;
}

export function ScannerSheet({
  mode,
  onClose,
  onCommitted,
  onScanReady,
}: ScannerSheetProps) {
  const [tab, setTab] = useState<IngestTab>("camera");
  const [scan, setScan] = useState<StagedScan | null>(null);
  const [rev, setRev] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [cropping, setCropping] = useState(false);
  const [refining, setRefining] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refineNotice, setRefineNotice] = useState<{
    tone: "success" | "neutral";
    text: string;
  } | null>(null);
  const [llmStatus, setLlmStatus] = useState<LLMStatus | null>(null);
  const [isOnline, setIsOnline] = useState<boolean>(() =>
    typeof navigator === "undefined" ? true : navigator.onLine,
  );
  const [urlBlocked, setUrlBlocked] = useState(false);

  // Ingest controls
  const [urlInput, setUrlInput] = useState("");
  const [dragActive, setDragActive] = useState(false);
  const [liveActive, setLiveActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const captureInputRef = useRef<HTMLInputElement | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Crop stage state
  const [previewMode, setPreviewMode] = useState<"cutout" | "original">("cutout");
  const [cropBox, setCropBox] = useState<CropBox>(DEFAULT_CROP);
  const cropContainerRef = useRef<HTMLDivElement | null>(null);
  const dragStateRef = useRef<{
    corner: DragCorner;
    startX: number;
    startY: number;
    startBox: CropBox;
  } | null>(null);

  // Draft attributes
  const [name, setName] = useState("");
  const [brand, setBrand] = useState("");
  const [slot, setSlot] = useState<BodySlot>("base_top");
  const [category, setCategory] = useState<string>("t_shirt");
  const [colors, setColors] = useState<ColorSwatch[]>([{ hex: "#808080", ratio: 1 }]);
  const [pattern, setPattern] = useState<string>("solid");
  const [formality, setFormality] = useState<number>(3);
  const [warmthWeight, setWarmthWeight] = useState<number>(2);
  const [weatherTraits, setWeatherTraits] = useState<string[]>([]);
  const [priceInput, setPriceInput] = useState<string>("");

  const stopLiveCamera = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setLiveActive(false);
  }, []);

  const refreshLlmStatus = useCallback(async () => {
    try {
      const status = await apiFetch<LLMStatus>("/api/v1/settings/llm-status");
      setLlmStatus(status);
    } catch {
      // Leave previous status untouched; initial null hides unconfirmed AI button.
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
    return () => {
      stopLiveCamera();
    };
  }, [stopLiveCamera]);

  const hydrateFromScan = useCallback(
    (s: StagedScan, opts?: { preserveName?: string; keepManualMeta?: boolean }) => {
      const attrs = (s.extracted_attributes_json ?? {}) as Record<string, unknown>;
      const rawSlot = typeof attrs.slot === "string" ? attrs.slot : "base_top";
      const resolvedSlot: BodySlot = BODY_SLOTS.includes(rawSlot as BodySlot)
        ? (rawSlot as BodySlot)
        : "base_top";
      const validCats = SLOT_CATEGORIES[resolvedSlot] ?? [];
      const rawCat = typeof attrs.category === "string" ? attrs.category : validCats[0] ?? "t_shirt";
      const resolvedCat = validCats.includes(rawCat) ? rawCat : validCats[0] ?? rawCat;

      const rawColors = Array.isArray(attrs.colors) ? (attrs.colors as ColorSwatch[]) : [];
      const resolvedColors: ColorSwatch[] =
        rawColors.length > 0
          ? rawColors.slice(0, 3).map((c) => ({
              ...c,
              hex: typeof c.hex === "string" ? c.hex : "#808080",
              ratio: typeof c.ratio === "number" && c.ratio > 0 ? c.ratio : 1 / rawColors.length,
            }))
          : [{ hex: "#808080", ratio: 1 }];

      setSlot(resolvedSlot);
      setCategory(resolvedCat);
      setColors(resolvedColors);
      setPattern(
        typeof attrs.pattern === "string" &&
          PATTERNS.includes(attrs.pattern as (typeof PATTERNS)[number])
          ? attrs.pattern
          : "solid",
      );
      setFormality(
        typeof attrs.formality === "number"
          ? Math.max(1, Math.min(5, Math.round(attrs.formality)))
          : 3,
      );
      setWarmthWeight(
        typeof attrs.warmth_weight === "number"
          ? Math.max(1, Math.min(5, Math.round(attrs.warmth_weight)))
          : 2,
      );
      setWeatherTraits(
        Array.isArray(attrs.weather_traits)
          ? attrs.weather_traits.filter((t): t is string => typeof t === "string")
          : [],
      );
      if (opts?.preserveName !== undefined) {
        setName(opts.preserveName);
      } else {
        setName(
          typeof attrs.name === "string" && attrs.name.trim()
            ? attrs.name.trim()
            : defaultNameFromAttrs(resolvedCat, resolvedColors),
        );
      }
      if (!opts?.keepManualMeta) {
        setBrand(typeof attrs.brand === "string" ? attrs.brand : "");
        setPriceInput(
          typeof attrs.purchase_price_cents === "number"
            ? (attrs.purchase_price_cents / 100).toFixed(2)
            : "",
        );
      }

      if (s.crop_box_json) {
        setCropBox(clampCropBox(s.crop_box_json));
      } else {
        setCropBox(DEFAULT_CROP);
      }
    },
    [],
  );

  const uploadFile = useCallback(
    async (file: Blob, sourceType: "camera" | "upload") => {
      stopLiveCamera();
      setError(null);
      setRefineNotice(null);
      setUrlBlocked(false);
      setUploading(true);
      try {
        const normalized = await normalizeImageForUpload(file);
        const ext = normalized.type === "image/png" ? "png" : normalized.type === "image/webp" ? "webp" : "jpg";
        const form = new FormData();
        form.append("file", normalized, `scan.${ext}`);
        form.append("mode", mode);
        form.append("source_type", sourceType);
        const created = await apiFetch<StagedScan>("/api/v1/scans", {
          method: "POST",
          body: form,
        });
        setScan(created);
        setRev((r) => r + 1);
        setPreviewMode("cutout");
        hydrateFromScan(created);
      } catch (err) {
        if (err instanceof ApiError) {
          setError(err.detail);
        } else {
          setError("Could not process image. Try a JPEG or PNG screenshot.");
        }
      } finally {
        setUploading(false);
      }
    },
    [hydrateFromScan, mode, stopLiveCamera],
  );

  const handleFetchUrl = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      const trimmed = urlInput.trim();
      if (!trimmed) return;
      stopLiveCamera();
      setError(null);
      setRefineNotice(null);
      setUrlBlocked(false);
      setUploading(true);
      try {
        const form = new FormData();
        form.append("source_url", trimmed);
        form.append("mode", mode);
        form.append("source_type", "url");
        const created = await apiFetch<StagedScan>("/api/v1/scans", {
          method: "POST",
          body: form,
        });
        setScan(created);
        setRev((r) => r + 1);
        setPreviewMode("cutout");
        hydrateFromScan(created);
      } catch (err) {
        if (err instanceof ApiError && (err.code === "URL_FETCH_BLOCKED" || err.status === 422)) {
          setUrlBlocked(true);
          setError(null);
        } else if (err instanceof ApiError) {
          setError(err.detail);
        } else {
          setError("Failed to fetch product URL.");
        }
      } finally {
        setUploading(false);
      }
    },
    [hydrateFromScan, mode, stopLiveCamera, urlInput],
  );

  // Global clipboard paste while ingest view is active
  useEffect(() => {
    if (scan) return;
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of Array.from(items)) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            e.preventDefault();
            void uploadFile(blob, "upload");
            break;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [scan, uploadFile]);

  const startLiveCamera = async () => {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError(
        "Live camera preview requires HTTPS or a supported browser. Use Capture Photo or Upload instead.",
      );
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" } },
      });
      streamRef.current = stream;
      setLiveActive(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play().catch(() => {});
        }
      });
    } catch {
      setCameraError(
        "Camera permission denied or unavailable. Use Capture Photo or upload a screenshot.",
      );
    }
  };

  const captureLiveFrame = async () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/jpeg", 0.92),
    );
    if (blob) {
      await uploadFile(blob, "camera");
    }
  };

  const handleSlotChange = (nextSlot: string) => {
    const typedSlot = BODY_SLOTS.includes(nextSlot as BodySlot)
      ? (nextSlot as BodySlot)
      : "base_top";
    setSlot(typedSlot);
    const cats = SLOT_CATEGORIES[typedSlot] ?? [];
    if (cats.length > 0 && !cats.includes(category)) {
      setCategory(cats[0]);
    }
  };

  const handleSwatchColorChange = (idx: number, hex: string) => {
    setColors((prev) =>
      prev.map((sw, i) =>
        i === idx ? { ...sw, hex: hex.toUpperCase(), family: undefined, l: undefined, c: undefined, h: undefined } : sw,
      ),
    );
  };

  const toggleTrait = (trait: string) => {
    setWeatherTraits((prev) =>
      prev.includes(trait) ? prev.filter((t) => t !== trait) : [...prev, trait],
    );
  };

  const handlePointerDown = (corner: DragCorner) => (e: React.PointerEvent) => {
    e.preventDefault();
    e.stopPropagation();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    dragStateRef.current = {
      corner,
      startX: e.clientX,
      startY: e.clientY,
      startBox: cropBox,
    };
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    const drag = dragStateRef.current;
    const el = cropContainerRef.current;
    if (!drag || !el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const dx = (e.clientX - drag.startX) / rect.width;
    const dy = (e.clientY - drag.startY) / rect.height;
    const s = drag.startBox;
    let next: CropBox = { ...s };

    if (drag.corner === "move") {
      next.x = Math.max(0, Math.min(1 - s.w, s.x + dx));
      next.y = Math.max(0, Math.min(1 - s.h, s.y + dy));
    } else if (drag.corner === "nw") {
      const nx = Math.max(0, Math.min(s.x + s.w - 0.05, s.x + dx));
      const ny = Math.max(0, Math.min(s.y + s.h - 0.05, s.y + dy));
      next = { x: nx, y: ny, w: s.x + s.w - nx, h: s.y + s.h - ny };
    } else if (drag.corner === "ne") {
      const ny = Math.max(0, Math.min(s.y + s.h - 0.05, s.y + dy));
      const nw = Math.max(0.05, Math.min(1 - s.x, s.w + dx));
      next = { x: s.x, y: ny, w: nw, h: s.y + s.h - ny };
    } else if (drag.corner === "sw") {
      const nx = Math.max(0, Math.min(s.x + s.w - 0.05, s.x + dx));
      const nh = Math.max(0.05, Math.min(1 - s.y, s.h + dy));
      next = { x: nx, y: s.y, w: s.x + s.w - nx, h: nh };
    } else if (drag.corner === "se") {
      const nw = Math.max(0.05, Math.min(1 - s.x, s.w + dx));
      const nh = Math.max(0.05, Math.min(1 - s.y, s.h + dy));
      next = { x: s.x, y: s.y, w: nw, h: nh };
    }

    setCropBox(clampCropBox(next));
  };

  const handlePointerUp = () => {
    dragStateRef.current = null;
  };

  const handleApplyCrop = async () => {
    if (!scan) return;
    setError(null);
    setRefineNotice(null);
    setCropping(true);
    try {
      const updated = await apiFetch<StagedScan>(`/api/v1/scans/${scan.id}/crop`, {
        method: "PATCH",
        body: JSON.stringify({ crop_box: clampCropBox(cropBox) }),
      });
      setScan(updated);
      setRev((r) => r + 1);
      setPreviewMode("cutout");
      hydrateFromScan(updated);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to apply crop.");
    } finally {
      setCropping(false);
    }
  };

  const handleRefineAi = async () => {
    if (!scan) return;
    setError(null);
    setRefineNotice(null);
    setRefining(true);
    const prevAttrs: Record<string, unknown> = {
      ...(scan.extracted_attributes_json ?? {}),
      slot,
      category,
      pattern,
      formality,
      warmth_weight: warmthWeight,
      weather_traits: weatherTraits,
    };
    const prevDefaultName = defaultNameFromAttrs(category, colors);
    const manualName = name.trim() && name.trim() !== prevDefaultName ? name : undefined;
    try {
      const updated = await apiFetch<StagedScan>(`/api/v1/scans/${scan.id}/refine-ai`, {
        method: "POST",
      });
      setScan(updated);
      if (updated.ai_status === "enhanced") {
        hydrateFromScan(updated, {
          preserveName: manualName,
          keepManualMeta: true,
        });
        const changed = diffRefinedAttributes(
          prevAttrs,
          (updated.extracted_attributes_json ?? {}) as Record<string, unknown>,
        );
        setRefineNotice(
          changed.length > 0
            ? { tone: "success", text: `AI refined: ${changed.join(", ")}` }
            : { tone: "neutral", text: "AI checked — no changes needed." },
        );
      } else if (updated.ai_status === "throttled") {
        setError("AI is temporarily rate-limited. Try again shortly.");
      } else if (updated.ai_status === "degraded") {
        setError("AI endpoint unavailable or returned an invalid response.");
      } else {
        setError("AI refinement is disabled or not configured.");
      }
      void refreshLlmStatus();
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not refine scan attributes.");
    } finally {
      setRefining(false);
    }
  };

  const parsedPriceCents = (() => {
    const trimmed = priceInput.trim();
    if (!trimmed) return null;
    const val = Number(trimmed);
    if (!Number.isFinite(val) || val < 0) return null;
    return Math.round(val * 100);
  })();

  const buildEditedAttrs = (): Record<string, unknown> => {
    const ratioSum = colors.reduce((acc, c) => acc + (c.ratio > 0 ? c.ratio : 1), 0) || 1;
    const normalizedColors = colors.map((c) => ({
      hex: c.hex,
      ratio: Number(((c.ratio > 0 ? c.ratio : 1) / ratioSum).toFixed(4)),
      ...(c.l !== undefined ? { l: c.l } : {}),
      ...(c.c !== undefined ? { c: c.c } : {}),
      ...(c.h !== undefined ? { h: c.h } : {}),
      ...(c.family ? { family: c.family } : {}),
      ...(c.is_neutral !== undefined ? { is_neutral: c.is_neutral } : {}),
    }));
    return {
      ...(scan?.extracted_attributes_json ?? {}),
      name: name.trim() || defaultNameFromAttrs(category, colors),
      brand: brand.trim() || null,
      slot,
      category,
      colors: normalizedColors,
      pattern,
      formality,
      warmth_weight: warmthWeight,
      weather_traits: weatherTraits,
      purchase_price_cents: parsedPriceCents,
    };
  };

  const handlePrimarySubmit = async () => {
    if (!scan) return;
    setError(null);
    const edited = buildEditedAttrs();

    if (mode === "buy_or_not") {
      onScanReady?.({
        ...scan,
        extracted_attributes_json: edited,
      });
      return;
    }

    setSubmitting(true);
    try {
      const committed = await apiFetch<Garment>(`/api/v1/scans/${scan.id}/commit`, {
        method: "POST",
        body: JSON.stringify({
          name: edited.name,
          brand: edited.brand,
          slot: edited.slot,
          category: edited.category,
          colors: edited.colors,
          pattern: edited.pattern,
          formality: edited.formality,
          warmth_weight: edited.warmth_weight,
          weather_traits: edited.weather_traits,
          purchase_price_cents: edited.purchase_price_cents,
        }),
      });
      onCommitted?.(committed);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not save garment to closet.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleReset = () => {
    stopLiveCamera();
    setScan(null);
    setError(null);
    setRefineNotice(null);
    setUrlBlocked(false);
    setCropBox(DEFAULT_CROP);
  };

  const isThrottled = scan?.ai_status === "throttled" || scan?.ai_status === "degraded";
  const refineBtn = getRefineButtonState(llmStatus, isOnline);
  const categoryOptions = SLOT_CATEGORIES[slot] ?? [];

  return (
    <div className="flex min-h-full flex-col bg-light-background text-light-on-background dark:bg-dark-background dark:text-dark-on-background">
      {/* Sticky header */}
      <header className="sticky top-0 z-20 flex items-center justify-between border-b border-light-outline bg-light-background/95 px-4 py-3 backdrop-blur dark:border-dark-outline dark:bg-dark-background/95">
        <div className="flex items-center gap-2">
          {scan ? (
            <button
              type="button"
              onClick={handleReset}
              aria-label="Scan another image"
              className="flex h-11 w-11 items-center justify-center rounded-full border border-light-outline bg-light-surface text-light-on-surface hover:bg-light-cutout-well dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
            >
              <Icon name="arrow_back" className="h-5 w-5" />
            </button>
          ) : null}
          <div>
            <h1 className="font-headline text-base font-semibold leading-tight">
              {mode === "closet_draft" ? "Scan Garment" : "Buy / Not Check"}
            </h1>
            <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
              {scan
                ? "Review crop & attributes"
                : mode === "closet_draft"
                  ? "Add a piece to your wardrobe"
                  : "Test compatibility before buying"}
            </p>
          </div>
        </div>
        {onClose ? (
          <button
            type="button"
            onClick={() => {
              stopLiveCamera();
              onClose();
            }}
            aria-label="Close scanner"
            className="flex h-11 w-11 items-center justify-center rounded-full border border-light-outline bg-light-surface text-light-on-surface dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
          >
            <Icon name="close" className="h-5 w-5" />
          </button>
        ) : null}
      </header>

      <div className="mx-auto w-full max-w-2xl flex-1 px-4 pb-28 pt-4">
        {!scan ? (
          <div className="space-y-4">
            {/* Ingest tabs */}
            <div
              role="tablist"
              aria-label="Ingest source"
              className="grid grid-cols-3 gap-1 rounded-2xl border border-light-outline bg-light-cutout-well p-1 dark:border-dark-outline dark:bg-dark-surface"
            >
              {(
                [
                  { id: "camera", label: "Camera", icon: "photo_camera" },
                  { id: "upload", label: "Upload", icon: "upload" },
                  { id: "url", label: "Product URL", icon: "link" },
                ] as const
              ).map((item) => {
                const active = tab === item.id;
                return (
                  <button
                    key={item.id}
                    role="tab"
                    type="button"
                    aria-selected={active}
                    onClick={() => {
                      if (item.id !== "camera") stopLiveCamera();
                      setTab(item.id);
                      setError(null);
                      setUrlBlocked(false);
                    }}
                    className={`flex min-h-[44px] items-center justify-center gap-1.5 rounded-xl px-2 text-xs font-semibold transition ${
                      active
                        ? "bg-light-surface text-light-on-surface shadow-sm dark:bg-dark-cutout-well dark:text-dark-on-surface"
                        : "text-light-on-surface-variant dark:text-dark-on-surface-variant"
                    }`}
                  >
                    <Icon name={item.icon} className="h-4 w-4" />
                    <span className="truncate">{item.label}</span>
                  </button>
                );
              })}
            </div>

            {urlBlocked ? (
              <div className="flex items-start gap-2.5 rounded-2xl border border-amber-300/70 bg-light-warning-container p-3 text-sm text-light-on-warning-container dark:border-amber-700/60 dark:bg-dark-warning-container dark:text-dark-on-warning-container">
                <Icon name="link_off" className="mt-0.5 h-5 w-5 shrink-0" />
                <div>
                  <p className="font-semibold">
                    Site blocked fetch — Paste clipboard image or upload screenshot
                  </p>
                  <button
                    type="button"
                    onClick={() => {
                      setTab("upload");
                      setUrlBlocked(false);
                    }}
                    className="mt-2 min-h-[44px] rounded-xl border border-current/25 px-3 text-xs font-semibold"
                  >
                    Switch to Upload / Paste
                  </button>
                </div>
              </div>
            ) : null}

            {error ? (
              <div className="rounded-2xl border border-rose-300/70 bg-light-error-container p-3 text-sm text-light-on-error-container dark:border-rose-800/60 dark:bg-dark-error-container dark:text-dark-on-error-container">
                {error}
              </div>
            ) : null}

            {tab === "camera" ? (
              <div className="space-y-3 rounded-3xl border border-light-outline bg-light-surface p-5 dark:border-dark-outline dark:bg-dark-surface">
                <input
                  ref={captureInputRef}
                  type="file"
                  accept="image/*"
                  capture="environment"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void uploadFile(f, "camera");
                    e.target.value = "";
                  }}
                />

                {liveActive ? (
                  <div className="space-y-3">
                    <div className="relative overflow-hidden rounded-2xl bg-black">
                      <video
                        ref={videoRef}
                        playsInline
                        muted
                        autoPlay
                        className="aspect-[3/4] w-full object-cover"
                      />
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => void captureLiveFrame()}
                        disabled={uploading}
                        className="flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-2xl bg-light-primary px-4 text-sm font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
                      >
                        <Icon name="photo_camera" className="h-5 w-5" />
                        Snap Frame
                      </button>
                      <button
                        type="button"
                        onClick={stopLiveCamera}
                        className="flex min-h-[44px] items-center justify-center rounded-2xl border border-light-outline px-4 text-sm font-semibold text-light-on-surface dark:border-dark-outline dark:text-dark-on-surface"
                      >
                        Stop
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-col items-center gap-3 py-6 text-center">
                    <div className="flex h-16 w-16 items-center justify-center rounded-full bg-light-cutout-well text-light-on-surface dark:bg-dark-cutout-well dark:text-dark-on-surface">
                      <Icon name="photo_camera" className="h-8 w-8" />
                    </div>
                    <div className="space-y-1">
                      <p className="font-headline text-base font-semibold">
                        Photograph your garment flat
                      </p>
                      <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                        Good indirect light helps automatic cutout & color matching.
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={uploading}
                      onClick={() => captureInputRef.current?.click()}
                      className="flex min-h-[48px] w-full max-w-xs items-center justify-center gap-2 rounded-2xl bg-light-primary px-5 text-sm font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
                    >
                      <Icon name="photo_camera" className="h-5 w-5" />
                      {uploading ? "Scanning…" : "Capture Photo"}
                    </button>
                    <button
                      type="button"
                      disabled={uploading}
                      onClick={() => void startLiveCamera()}
                      className="flex min-h-[44px] w-full max-w-xs items-center justify-center gap-2 rounded-2xl border border-light-outline bg-light-background px-5 text-sm font-medium text-light-on-surface dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                    >
                      <Icon name="videocam" className="h-5 w-5" />
                      Live Camera
                    </button>
                    {cameraError ? (
                      <p className="max-w-sm rounded-xl bg-light-warning-container px-3 py-2 text-xs text-light-on-warning-container dark:bg-dark-warning-container dark:text-dark-on-warning-container">
                        {cameraError}
                      </p>
                    ) : null}
                  </div>
                )}
              </div>
            ) : null}

            {tab === "upload" ? (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  const f = e.dataTransfer.files?.[0];
                  if (f) void uploadFile(f, "upload");
                }}
                className={`flex flex-col items-center gap-3 rounded-3xl border-2 border-dashed p-8 text-center transition ${
                  dragActive
                    ? "border-light-primary bg-light-cutout-well dark:border-dark-primary dark:bg-dark-cutout-well"
                    : "border-light-outline bg-light-surface dark:border-dark-outline dark:bg-dark-surface"
                }`}
              >
                <input
                  ref={uploadInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void uploadFile(f, "upload");
                    e.target.value = "";
                  }}
                />
                <div className="flex h-14 w-14 items-center justify-center rounded-full bg-light-cutout-well dark:bg-dark-cutout-well">
                  <Icon name="upload" className="h-7 w-7" />
                </div>
                <div className="space-y-1">
                  <p className="font-headline text-base font-semibold">
                    Drop image, browse, or paste
                  </p>
                  <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    Press Ctrl/⌘+V anywhere on this sheet to paste a copied image.
                  </p>
                </div>
                <button
                  type="button"
                  disabled={uploading}
                  onClick={() => uploadInputRef.current?.click()}
                  className="flex min-h-[48px] items-center justify-center gap-2 rounded-2xl bg-light-primary px-6 text-sm font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
                >
                  <Icon name="upload" className="h-5 w-5" />
                  {uploading ? "Scanning…" : "Choose Photo"}
                </button>
              </div>
            ) : null}

            {tab === "url" ? (
              <form
                onSubmit={(e) => void handleFetchUrl(e)}
                className="space-y-3 rounded-3xl border border-light-outline bg-light-surface p-5 dark:border-dark-outline dark:bg-dark-surface"
              >
                <label className="block space-y-1.5">
                  <span className="text-xs font-semibold uppercase tracking-wide text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    Product Page or Image URL
                  </span>
                  <input
                    type="url"
                    required
                    value={urlInput}
                    onChange={(e) => setUrlInput(e.target.value)}
                    placeholder="https://store.example.com/product/..."
                    className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-surface focus:outline-none focus:ring-2 focus:ring-light-primary dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface dark:focus:ring-dark-primary"
                  />
                </label>
                <button
                  type="submit"
                  disabled={uploading || !urlInput.trim()}
                  className="flex min-h-[48px] w-full items-center justify-center gap-2 rounded-2xl bg-light-primary px-4 text-sm font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
                >
                  <Icon name="link" className="h-5 w-5" />
                  {uploading ? "Fetching…" : "Fetch Image"}
                </button>
                <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  If a retailer blocks automated fetching, switch to Upload and paste a screenshot.
                </p>
              </form>
            ) : null}

            {uploading ? (
              <div className="flex items-center justify-center gap-2 py-4 text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
                <Icon name="refresh" className="h-4 w-4 animate-spin" />
                <span>Removing background & analyzing colors…</span>
              </div>
            ) : null}
          </div>
        ) : (
          <div className="space-y-4">
            {/* Interactive Crop & Cutout Stage */}
            <section className="space-y-3 rounded-3xl border border-light-outline bg-light-surface p-3 dark:border-dark-outline dark:bg-dark-surface">
              <div className="flex items-center justify-between gap-2">
                <div className="inline-flex rounded-xl border border-light-outline bg-light-cutout-well p-1 dark:border-dark-outline dark:bg-dark-background">
                  {(["cutout", "original"] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setPreviewMode(m)}
                      className={`min-h-[36px] rounded-lg px-3 text-xs font-semibold capitalize ${
                        previewMode === m
                          ? "bg-light-surface text-light-on-surface shadow-sm dark:bg-dark-surface dark:text-dark-on-surface"
                          : "text-light-on-surface-variant dark:text-dark-on-surface-variant"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  disabled={cropping || refining}
                  onClick={() => void handleApplyCrop()}
                  className="flex min-h-[44px] items-center gap-1.5 rounded-xl bg-light-primary px-3.5 text-xs font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
                >
                  <Icon name="check" className="h-4 w-4" />
                  {cropping ? "Applying…" : "Apply Crop"}
                </button>
              </div>

              {previewMode === "cutout" ? (
                <CutoutWell
                  src={blobUrl(scan.cutout_image_key, rev)}
                  alt={name || "Scanned garment cutout"}
                  className="mx-auto max-h-80 w-full rounded-2xl"
                />
              ) : (
                <div
                  ref={cropContainerRef}
                  onPointerMove={handlePointerMove}
                  onPointerUp={handlePointerUp}
                  onPointerCancel={handlePointerUp}
                  className="relative mx-auto aspect-square max-h-80 w-full touch-none select-none overflow-hidden rounded-2xl bg-light-cutout-well dark:bg-dark-cutout-well"
                >
                  <img
                    src={blobUrl(scan.original_image_key, rev)}
                    alt="Original uploaded garment"
                    draggable={false}
                    className="h-full w-full object-contain"
                  />
                  {/* Draggable bounding box */}
                  <div
                    role="region"
                    aria-label="Crop selection"
                    onPointerDown={handlePointerDown("move")}
                    style={{
                      left: `${cropBox.x * 100}%`,
                      top: `${cropBox.y * 100}%`,
                      width: `${cropBox.w * 100}%`,
                      height: `${cropBox.h * 100}%`,
                    }}
                    className="absolute cursor-move border-2 border-amber-400 bg-amber-400/10 shadow-[0_0_0_9999px_rgba(0,0,0,0.42)]"
                  >
                    {(["nw", "ne", "sw", "se"] as const).map((corner) => {
                      const pos =
                        corner === "nw"
                          ? "-left-3 -top-3 cursor-nwse-resize"
                          : corner === "ne"
                            ? "-right-3 -top-3 cursor-nesw-resize"
                            : corner === "sw"
                              ? "-bottom-3 -left-3 cursor-nesw-resize"
                              : "-bottom-3 -right-3 cursor-nwse-resize";
                      return (
                        <button
                          key={corner}
                          type="button"
                          aria-label={`Resize ${corner} corner`}
                          onPointerDown={handlePointerDown(corner)}
                          className={`absolute h-7 w-7 rounded-full border-2 border-white bg-light-primary shadow dark:bg-dark-primary ${pos}`}
                        />
                      );
                    })}
                  </div>
                </div>
              )}

              <p className="text-center text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Switch to <span className="font-semibold">Original</span> to drag-crop tightly around the garment.
              </p>
            </section>

            {/* Draft Review Card */}
            <section className="space-y-4 rounded-3xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center rounded-full bg-light-success-container px-2.5 py-1 text-xs font-semibold tabular-nums text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container">
                    {Math.round(scan.scan_confidence * 100)}% match
                  </span>
                  {scan.llm_refined ? (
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
                      disabled={refining || cropping || refineBtn.disabled}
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
                <div className="rounded-xl bg-light-error-container px-3 py-2 text-xs text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container">
                  {error}
                </div>
              ) : null}

              <fieldset disabled={refining} className="space-y-4 disabled:opacity-60">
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
                        <Icon name="edit" className="h-3.5 w-3.5 text-light-on-surface-variant dark:text-dark-on-surface-variant" />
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
                      <span className="font-mono font-semibold tabular-nums">F{formality} / 5</span>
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
                      <span className="font-mono font-semibold tabular-nums">W{warmthWeight} / 5</span>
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
                          className={`min-h-[44px] rounded-full border px-3 text-xs font-semibold transition ${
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
          </div>
        )}
      </div>

      {/* Sticky safe-area footer CTA */}
      {scan ? (
        <footer className="sticky bottom-0 z-20 border-t border-light-outline bg-light-background/95 px-4 pb-[calc(12px+env(safe-area-inset-bottom))] pt-3 backdrop-blur dark:border-dark-outline dark:bg-dark-background/95">
          <div className="mx-auto max-w-2xl">
            <button
              type="button"
              disabled={submitting || cropping || refining}
              onClick={() => void handlePrimarySubmit()}
              className="flex min-h-[50px] w-full items-center justify-center gap-2 rounded-2xl bg-light-primary px-5 text-sm font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
            >
              <Icon
                name={mode === "closet_draft" ? "check" : "shopping_bag"}
                className="h-5 w-5"
              />
              {submitting
                ? "Saving…"
                : mode === "closet_draft"
                  ? "Save to Closet"
                  : "Check Buy / Not"}
            </button>
          </div>
        </footer>
      ) : null}
    </div>
  );
}
