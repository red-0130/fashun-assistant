import { useCallback, useEffect, useRef, useState } from "react";
import { blobUrl, type CropBox, type Garment, type StagedScan } from "../api/client";
import {
  getErrorMessage,
  isAiStatusThrottled,
  isUrlFetchBlockedError,
} from "../api/port";
import {
  GarmentAttributeFields,
  GarmentRefineStatusBar,
} from "../components/GarmentAttributeEditor";
import { Icon } from "../components/Icon";
import { CutoutWell, DEFAULT_CURRENCY } from "../components/Primitives";
import {
  buildGarmentPayload,
  buildRefineNotice,
  createEmptyGarmentDraft,
  draftFromScan,
  getRefineButtonState,
  getRefineErrorMessage,
  mergeRefinedAttributes,
  type GarmentDraft,
  type RefineNotice,
} from "../utils/garmentDraft";
import { clampCropBox, normalizeImageForUpload } from "../utils/image";
import { useOnlineStatus } from "../utils/pwa";
import { useWorkspace } from "../workspace/WorkspaceContext";

export interface ScannerSheetProps {
  mode: "closet_draft" | "buy_or_not";
  onClose?: () => void;
  onCommitted?: (g: Garment) => void;
  onScanReady?: (scan: StagedScan) => void;
}

type IngestTab = "camera" | "upload" | "url";
type DragCorner = "nw" | "ne" | "sw" | "se" | "move";

const DEFAULT_CROP: CropBox = { x: 0.08, y: 0.08, w: 0.84, h: 0.84 };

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
  const [flattening, setFlattening] = useState(false);
  const [restoring, setRestoring] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refineNotice, setRefineNotice] = useState<RefineNotice | null>(null);
  const [urlBlocked, setUrlBlocked] = useState(false);
  const { workspace, state } = useWorkspace();
  const isOnline = useOnlineStatus();
  const refineBtn = getRefineButtonState(state.llmStatus, isOnline);
  const canFlatten = Boolean(state.llmStatus?.image_gen_configured);
  const imageBusy = cropping || refining || flattening || restoring || submitting;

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
  const [draft, setDraft] = useState<GarmentDraft>(createEmptyGarmentDraft);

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

  useEffect(() => {
    return () => {
      stopLiveCamera();
    };
  }, [stopLiveCamera]);

  const applyScanResult = useCallback((nextScan: StagedScan) => {
    setScan(nextScan);
    setRev((r) => r + 1);
    setPreviewMode("cutout");
    setDraft(draftFromScan(nextScan));
    setCropBox(nextScan.crop_box_json ? clampCropBox(nextScan.crop_box_json) : DEFAULT_CROP);
  }, []);

  const uploadFile = useCallback(
    async (file: Blob, sourceType: "camera" | "upload") => {
      stopLiveCamera();
      setError(null);
      setRefineNotice(null);
      setUrlBlocked(false);
      setUploading(true);
      try {
        const normalized = await normalizeImageForUpload(file);
        const created = await workspace.createScanFromFile({
          file: normalized,
          mode,
          sourceType,
        });
        applyScanResult(created);
      } catch (err) {
        setError(
          getErrorMessage(err, "Could not process image. Try a JPEG or PNG screenshot."),
        );
      } finally {
        setUploading(false);
      }
    },
    [applyScanResult, mode, stopLiveCamera, workspace],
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
        const created = await workspace.createScanFromUrl({
          sourceUrl: trimmed,
          mode,
        });
        applyScanResult(created);
      } catch (err) {
        if (isUrlFetchBlockedError(err)) {
          setUrlBlocked(true);
          setError(null);
        } else {
          setError(getErrorMessage(err, "Failed to fetch product URL."));
        }
      } finally {
        setUploading(false);
      }
    },
    [applyScanResult, mode, stopLiveCamera, urlInput, workspace],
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
      const updated = await workspace.cropScan(scan.id, clampCropBox(cropBox));
      applyScanResult(updated);
    } catch (err) {
      setError(getErrorMessage(err, "Failed to apply crop."));
    } finally {
      setCropping(false);
    }
  };

  const handleRefineAi = async () => {
    if (!scan) return;
    setError(null);
    setRefineNotice(null);
    setRefining(true);
    try {
      const updated = await workspace.refineScan(scan.id);
      setScan(updated);
      if (updated.ai_status === "enhanced") {
        const { nextDraft, changed } = mergeRefinedAttributes(
          draft,
          (updated.extracted_attributes_json ?? {}) as Record<string, unknown>,
          { updateDefaultName: true },
        );
        setDraft(nextDraft);
        setRefineNotice(buildRefineNotice(changed));
      } else {
        setError(getRefineErrorMessage(updated.ai_status));
      }
    } catch (err) {
      setError(getErrorMessage(err, "Could not refine scan attributes."));
    } finally {
      setRefining(false);
    }
  };

  const handleFlatten = async () => {
    if (!scan) return;
    setError(null);
    setRefineNotice(null);
    setFlattening(true);
    try {
      const updated = await workspace.flattenScan(scan.id);
      setScan(updated);
      setPreviewMode("cutout");
      setRev((r) => r + 1);
      setRefineNotice({ tone: "success", text: "Garment image flattened." });
    } catch (err) {
      setError(getErrorMessage(err, "Could not flatten garment image."));
    } finally {
      setFlattening(false);
    }
  };

  const handleRestoreOriginal = async () => {
    if (!scan) return;
    setError(null);
    setRefineNotice(null);
    setRestoring(true);
    try {
      const updated = await workspace.restoreScanOriginal(scan.id);
      setScan(updated);
      setPreviewMode("cutout");
      setRev((r) => r + 1);
      setRefineNotice({ tone: "neutral", text: "Restored original garment cutout." });
    } catch (err) {
      setError(getErrorMessage(err, "Could not restore original garment image."));
    } finally {
      setRestoring(false);
    }
  };

  const handlePrimarySubmit = async () => {
    if (!scan) return;
    setError(null);
    const { payload, error: validationError } = buildGarmentPayload(draft);
    if (validationError || !payload) {
      setError(validationError ?? "Invalid garment attributes.");
      return;
    }

    if (mode === "buy_or_not") {
      onScanReady?.({
        ...scan,
        extracted_attributes_json: {
          ...(scan.extracted_attributes_json ?? {}),
          ...payload,
        },
      });
      return;
    }

    setSubmitting(true);
    try {
      const committed = await workspace.commitScan(scan.id, payload);
      onCommitted?.(committed);
    } catch (err) {
      setError(getErrorMessage(err, "Could not save garment to closet."));
    } finally {
      setSubmitting(false);
    }
  };

  const handleReset = () => {
    stopLiveCamera();
    setScan(null);
    setDraft(createEmptyGarmentDraft());
    setError(null);
    setRefineNotice(null);
    setUrlBlocked(false);
    setCropBox(DEFAULT_CROP);
  };

  const isThrottled = isAiStatusThrottled(scan?.ai_status);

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
                  disabled={imageBusy}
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
                  alt={draft.name || "Scanned garment cutout"}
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

              {(canFlatten || scan.image_flattened) && (
                <div className="flex flex-wrap items-center justify-end gap-2">
                  {scan.image_flattened && (
                    <button
                      type="button"
                      disabled={!isOnline || imageBusy}
                      aria-busy={restoring}
                      onClick={() => void handleRestoreOriginal()}
                      className="flex min-h-[44px] items-center gap-1.5 rounded-xl border border-light-outline bg-light-background px-3 text-xs font-semibold text-light-on-surface disabled:opacity-50 dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                    >
                      <Icon
                        name="refresh"
                        className={`h-4 w-4 ${restoring ? "animate-spin" : ""}`}
                      />
                      {restoring ? "Restoring…" : "Restore Original"}
                    </button>
                  )}
                  {canFlatten && (
                    <button
                      type="button"
                      disabled={!isOnline || imageBusy}
                      aria-busy={flattening}
                      onClick={() => void handleFlatten()}
                      className="flex min-h-[44px] items-center gap-1.5 rounded-xl border border-light-outline bg-light-background px-3 text-xs font-semibold text-light-on-surface disabled:opacity-50 dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface"
                    >
                      <Icon
                        name={flattening ? "refresh" : "auto_awesome"}
                        className={`h-4 w-4 ${flattening ? "animate-spin" : ""}`}
                      />
                      {flattening ? "Flattening…" : "Flatten Garment"}
                    </button>
                  )}
                </div>
              )}

              {flattening && (
                <div
                  role="status"
                  aria-live="polite"
                  className="flex items-center gap-2 rounded-xl border border-light-outline bg-light-background px-3 py-2 text-xs text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-surface-variant"
                >
                  <Icon name="refresh" className="h-3.5 w-3.5 shrink-0 animate-spin" />
                  <span>Flattening garment image…</span>
                </div>
              )}

              <p className="text-center text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Switch to <span className="font-semibold">Original</span> to drag-crop tightly around the garment.
              </p>
            </section>

            {/* Draft Review Card */}
            <section className="space-y-4 rounded-3xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
              <GarmentRefineStatusBar
                confidence={scan.scan_confidence}
                llmRefined={scan.llm_refined}
                isThrottled={isThrottled}
                refineBtn={refineBtn}
                refining={refining}
                refineDisabled={cropping || flattening || restoring || submitting}
                onRefine={() => void handleRefineAi()}
                refineNotice={refineNotice}
                error={error}
              />
              <GarmentAttributeFields
                draft={draft}
                onChange={setDraft}
                disabled={refining}
                currency={state.user?.default_currency ?? DEFAULT_CURRENCY}
              />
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
              disabled={imageBusy}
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
