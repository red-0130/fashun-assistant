import { useCallback, useState } from "react";
import {
  ApiError,
  apiFetch,
  blobUrl,
  type BuyOrNotVerdict,
  type Garment,
  type StagedScan,
  type WishlistItem,
} from "../api/client";
import { Icon } from "../components/Icon";
import {
  CutoutWell,
  ThrottlePill,
  VerdictBadge,
  formatCategoryLabel,
  formatSlotLabel,
} from "../components/Primitives";
import { ScannerSheet } from "./ScannerSheet";

export interface BuyNotScreenProps {
  onPromoted: (g: Garment) => void;
  onWishlisted: (w: WishlistItem) => void;
  onOpenSettings: () => void;
}

interface SampleOutfitItem {
  id: string;
  name: string;
  slot: string;
  category: string;
  thumb_image_key: string;
  is_candidate?: boolean;
}

interface SampleOutfit {
  temp_c?: number;
  event?: string;
  total_score: number;
  template?: string;
  items_by_slot: Record<string, SampleOutfitItem>;
}

interface PairwiseItem {
  garment_id: string;
  name: string;
  slot: string;
  category: string;
  thumb_image_key: string;
  score: number;
}

function buildOverridesFromScan(scan: StagedScan): Record<string, unknown> {
  const attrs = (scan.extracted_attributes_json ?? {}) as Record<string, unknown>;
  const overrides: Record<string, unknown> = {};
  const keys = [
    "name",
    "brand",
    "slot",
    "category",
    "colors",
    "pattern",
    "formality",
    "warmth_weight",
    "weather_traits",
    "seasons",
    "purchase_price_cents",
  ];
  for (const key of keys) {
    if (attrs[key] !== undefined && attrs[key] !== null) {
      overrides[key] = attrs[key];
    }
  }
  return overrides;
}

export function BuyNotScreen({
  onPromoted,
  onWishlisted,
  onOpenSettings,
}: BuyNotScreenProps) {
  const [scan, setScan] = useState<StagedScan | null>(null);
  const [verdict, setVerdict] = useState<BuyOrNotVerdict | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [submitting, setSubmitting] = useState<"wishlist" | "promote" | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleScanReady = useCallback(async (readyScan: StagedScan) => {
    setScan(readyScan);
    setVerdict(null);
    setError(null);
    setEvaluating(true);
    try {
      const overrides = buildOverridesFromScan(readyScan);
      const res = await apiFetch<BuyOrNotVerdict>(
        `/api/v1/buy-or-not/${readyScan.id}/evaluate`,
        {
          method: "POST",
          body: JSON.stringify({
            attribute_overrides: overrides,
            include_ai_note: true,
          }),
        },
      );
      setVerdict(res);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not evaluate item.");
    } finally {
      setEvaluating(false);
    }
  }, []);

  const handleSaveWishlist = async () => {
    if (!scan) return;
    setError(null);
    setSubmitting("wishlist");
    try {
      const overrides = buildOverridesFromScan(scan);
      const item = await apiFetch<WishlistItem>(
        `/api/v1/buy-or-not/${scan.id}/wishlist`,
        {
          method: "POST",
          body: JSON.stringify({
            name: typeof overrides.name === "string" ? overrides.name : undefined,
            price_cents:
              typeof overrides.purchase_price_cents === "number"
                ? overrides.purchase_price_cents
                : undefined,
            attribute_overrides: overrides,
          }),
        },
      );
      onWishlisted(item);
      setScan(null);
      setVerdict(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not save to wishlist.");
    } finally {
      setSubmitting(null);
    }
  };

  const handlePromote = async () => {
    if (!scan) return;
    setError(null);
    setSubmitting("promote");
    try {
      const overrides = buildOverridesFromScan(scan);
      const garment = await apiFetch<Garment>(
        `/api/v1/buy-or-not/${scan.id}/promote`,
        {
          method: "POST",
          body: JSON.stringify(overrides),
        },
      );
      onPromoted(garment);
      setScan(null);
      setVerdict(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not promote item to closet.");
    } finally {
      setSubmitting(null);
    }
  };

  const handleReset = () => {
    setScan(null);
    setVerdict(null);
    setError(null);
  };

  if (!scan) {
    return (
      <ScannerSheet
        mode="buy_or_not"
        onScanReady={(s) => {
          void handleScanReady(s);
        }}
      />
    );
  }

  const attrs = (scan.extracted_attributes_json ?? {}) as Record<string, unknown>;
  const itemName =
    typeof attrs.name === "string" && attrs.name.trim()
      ? attrs.name.trim()
      : formatCategoryLabel(String(attrs.category ?? "item"));
  const isThrottled =
    verdict?.ai_status === "throttled" || verdict?.ai_status === "degraded";
  const sampleOutfits = (verdict?.sample_outfits ?? []) as unknown as SampleOutfit[];
  const pairwise = (verdict?.pairwise_compatibility ?? []) as unknown as PairwiseItem[];

  return (
    <div className="flex min-h-full flex-col bg-light-background text-light-on-background dark:bg-dark-background dark:text-dark-on-background">
      {/* Header */}
      <header className="sticky top-0 z-20 flex items-center justify-between border-b border-light-outline bg-light-background/95 px-4 py-3 backdrop-blur dark:border-dark-outline dark:bg-dark-background/95">
        <div>
          <h1 className="font-headline text-base font-semibold">Buy / Not Verdict</h1>
          <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Deterministic closet fit & duplicate check
          </p>
        </div>
        <button
          type="button"
          onClick={handleReset}
          className="flex min-h-[44px] items-center gap-1.5 rounded-full border border-light-outline bg-light-surface px-3.5 text-xs font-semibold text-light-on-surface dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
        >
          <Icon name="photo_camera" className="h-4 w-4" />
          Scan Another
        </button>
      </header>

      <div className="mx-auto w-full max-w-2xl flex-1 space-y-4 px-4 pb-28 pt-4">
        {error ? (
          <div className="rounded-2xl bg-light-error-container p-3 text-xs text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container">
            {error}
          </div>
        ) : null}

        {evaluating || !verdict ? (
          <div className="flex flex-col items-center gap-3 rounded-3xl border border-light-outline bg-light-surface p-10 text-center dark:border-dark-outline dark:bg-dark-surface">
            <Icon name="refresh" className="h-7 w-7 animate-spin" />
            <p className="font-headline text-base font-semibold">Evaluating against your closet…</p>
            <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Checking outfit unlocks, gap coverage, and near-duplicates.
            </p>
          </div>
        ) : (
          <>
            {/* Hero Verdict Card */}
            <section className="space-y-4 rounded-3xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
              <div className="flex items-start gap-3">
                <CutoutWell
                  src={blobUrl(scan.cutout_image_key)}
                  alt={itemName}
                  className="h-24 w-24 shrink-0 rounded-2xl"
                />
                <div className="min-w-0 flex-1 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <VerdictBadge verdict={verdict.verdict} />
                    {isThrottled ? <ThrottlePill onClick={onOpenSettings} /> : null}
                  </div>
                  <h2 className="truncate font-headline text-lg font-semibold">
                    {itemName}
                  </h2>
                  <p className="font-mono text-2xl font-semibold tabular-nums">
                    {Math.round(verdict.buy_score)}
                    <span className="text-sm font-normal text-light-on-surface-variant dark:text-dark-on-surface-variant">
                      {" "}
                      / 100
                    </span>
                  </p>
                </div>
              </div>

              <div className="space-y-2 text-xs leading-relaxed">
                <p className="font-medium text-light-on-surface dark:text-dark-on-surface">
                  {verdict.verdict_reason}
                </p>
                {verdict.gap_bonus_reason ? (
                  <p className="rounded-xl bg-light-success-container px-3 py-2 text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container">
                    {verdict.gap_bonus_reason}
                  </p>
                ) : null}
                {verdict.stylist_note ? (
                  <p className="rounded-xl bg-light-cutout-well px-3 py-2 text-light-on-surface dark:bg-dark-cutout-well dark:text-dark-on-surface">
                    {verdict.stylist_note}
                  </p>
                ) : null}
              </div>
            </section>

            {/* Unlocked Outfits Carousel OR Bootstrapping Pairwise */}
            {verdict.is_bootstrapping ? (
              <section className="space-y-2.5 rounded-3xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
                <div>
                  <h3 className="font-headline text-sm font-semibold">
                    Pairwise Compatibility
                  </h3>
                  <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    Your closet is still bootstrapping — here is how this item pairs with existing pieces.
                  </p>
                </div>
                {pairwise.length === 0 ? (
                  <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                    Add complementary pieces to unlock full outfit previews.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {pairwise.map((item) => (
                      <div
                        key={item.garment_id}
                        className="flex items-center gap-3 rounded-2xl border border-light-outline bg-light-background p-2 dark:border-dark-outline dark:bg-dark-background"
                      >
                        <CutoutWell
                          src={blobUrl(item.thumb_image_key)}
                          alt={item.name}
                          className="h-14 w-14 shrink-0 rounded-xl"
                        />
                        <div className="min-w-0 flex-1">
                          <p className="truncate text-xs font-semibold">{item.name}</p>
                          <p className="text-[11px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                            {formatSlotLabel(item.slot)} · {formatCategoryLabel(item.category)}
                          </p>
                        </div>
                        <span className="font-mono text-xs font-semibold tabular-nums">
                          {Math.round(item.score)}/100
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            ) : (
              <section className="space-y-2.5">
                <h3 className="font-headline text-sm font-semibold tabular-nums">
                  {verdict.unlocked_count} Complete Outfits Unlocked
                </h3>
                {sampleOutfits.length === 0 ? (
                  <p className="rounded-2xl border border-light-outline bg-light-surface p-4 text-xs text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface-variant">
                    No complete outfits above threshold yet.
                  </p>
                ) : (
                  <div className="no-scrollbar flex snap-x gap-3 overflow-x-auto pb-1">
                    {sampleOutfits.map((outfit, idx) => {
                      const stripItems = Object.values(outfit.items_by_slot).slice(0, 3);
                      return (
                        <div
                          key={idx}
                          className="w-64 shrink-0 snap-start space-y-2 rounded-2xl border border-light-outline bg-light-surface p-3 dark:border-dark-outline dark:bg-dark-surface"
                        >
                          <div className="grid grid-cols-3 gap-1.5">
                            {stripItems.map((it) => (
                              <CutoutWell
                                key={it.id}
                                src={blobUrl(it.thumb_image_key)}
                                alt={it.name}
                                className={`rounded-xl ${
                                  it.is_candidate ? "ring-2 ring-amber-500/70" : ""
                                }`}
                              />
                            ))}
                          </div>
                          <div className="flex items-center justify-between text-xs">
                            <span className="text-light-on-surface-variant dark:text-dark-on-surface-variant">
                              {outfit.temp_c !== undefined ? `${Math.round(outfit.temp_c)}°C` : "Look"}
                            </span>
                            <span className="font-mono font-semibold tabular-nums">
                              {Math.round(outfit.total_score)}/100
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
            )}

            {/* Duplicate Alert Cards */}
            {verdict.duplicates.length > 0 ? (
              <section className="space-y-2.5 rounded-3xl border border-amber-300/70 bg-light-warning-container p-4 text-light-on-warning-container dark:border-amber-700/60 dark:bg-dark-warning-container dark:text-dark-on-warning-container">
                <h3 className="font-headline text-sm font-semibold">
                  Similar Items You Already Own
                </h3>
                <div className="space-y-2.5">
                  {verdict.duplicates.map((d, idx) => (
                    <div
                      key={d.garment_id ?? d.id ?? String(idx)}
                      className="grid grid-cols-[1fr_auto_1fr] items-center gap-2 rounded-2xl bg-light-surface/85 p-2.5 text-light-on-surface dark:bg-dark-surface/85 dark:text-dark-on-surface"
                    >
                      <CutoutWell
                        src={blobUrl(scan.thumb_image_key)}
                        alt={itemName}
                        className="rounded-xl"
                      />
                      <div className="text-center">
                        <p className="font-mono text-xs font-semibold tabular-nums">
                          {Math.round((d.similarity ?? 0) * 100)}%
                        </p>
                        <p className="text-[10px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                          similar
                        </p>
                        <p className="mt-1 font-mono text-[10px] tabular-nums text-light-on-surface-variant dark:text-dark-on-surface-variant">
                          ΔE {(d.delta_e ?? 0).toFixed(2)}
                        </p>
                      </div>
                      <CutoutWell
                        src={d.thumb_image_key ? blobUrl(d.thumb_image_key) : null}
                        alt={d.name ?? "Similar owned item"}
                        className="rounded-xl"
                      />
                    </div>
                  ))}
                </div>
              </section>
            ) : null}
          </>
        )}
      </div>

      {/* Sticky safe-area footer */}
      {verdict ? (
        <footer className="sticky bottom-0 z-20 border-t border-light-outline bg-light-background/95 px-4 pb-[calc(12px+env(safe-area-inset-bottom))] pt-3 backdrop-blur dark:border-dark-outline dark:bg-dark-background/95">
          <div className="mx-auto grid max-w-2xl grid-cols-2 gap-2.5">
            <button
              type="button"
              disabled={submitting !== null}
              onClick={() => void handleSaveWishlist()}
              className="flex min-h-[48px] items-center justify-center gap-1.5 rounded-2xl border border-light-outline bg-light-surface px-3 text-xs font-semibold text-light-on-surface disabled:opacity-50 dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface"
            >
              <Icon name="bookmark_add" className="h-4 w-4" />
              {submitting === "wishlist" ? "Saving…" : "Save to Wishlist"}
            </button>
            <button
              type="button"
              disabled={submitting !== null}
              onClick={() => void handlePromote()}
              className="flex min-h-[48px] items-center justify-center gap-1.5 rounded-2xl bg-light-primary px-3 text-xs font-semibold text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
            >
              <Icon name="check" className="h-4 w-4" />
              {submitting === "promote" ? "Adding…" : "Bought → Add to Closet"}
            </button>
          </div>
        </footer>
      ) : null}
    </div>
  );
}
