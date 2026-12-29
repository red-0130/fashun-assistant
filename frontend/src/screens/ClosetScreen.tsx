import { useMemo, useState } from "react";
import {
  ApiError,
  apiFetch,
  blobUrl,
  BODY_SLOTS,
  type Garment,
  type SavedOutfit,
  type WishlistItem,
} from "../api/client";
import { Icon } from "../components/Icon";
import {
  CutoutWell,
  formatCategoryLabel,
  formatPrice,
  formatSlotLabel,
  SwatchPill,
  VerdictBadge,
} from "../components/Primitives";

type SubTab = "closet" | "lookbook" | "wishlist";

export interface ClosetScreenProps {
  garments: Garment[];
  outfits: SavedOutfit[];
  wishlist: WishlistItem[];
  onGarmentUpdated: (g: Garment) => void;
  onGarmentArchived: (id: string) => void;
  onOutfitDeleted: (id: string) => void;
  onWishlistDeleted: (id: string) => void;
  onStyleWith: (g: Garment) => void;
  onOpenScan: () => void;
  compact?: boolean;
}

export function ClosetScreen({
  garments,
  outfits,
  wishlist,
  onGarmentUpdated,
  onGarmentArchived,
  onOutfitDeleted,
  onWishlistDeleted,
  onStyleWith,
  onOpenScan,
  compact = false,
}: ClosetScreenProps) {
  const [subTab, setSubTab] = useState<SubTab>("closet");
  const [searchOpen, setSearchOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [slotFilter, setSlotFilter] = useState<string>("all");
  const [cleanOnly, setCleanOnly] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [confirmArchiveId, setConfirmArchiveId] = useState<string | null>(null);
  const [confirmOutfitDeleteId, setConfirmOutfitDeleteId] = useState<string | null>(null);
  const [confirmWishlistDeleteId, setConfirmWishlistDeleteId] = useState<string | null>(null);
  const [expandedOutfitId, setExpandedOutfitId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const filteredGarments = useMemo(() => {
    const q = query.trim().toLowerCase();
    return garments.filter((g) => {
      if (slotFilter !== "all" && g.slot !== slotFilter) return false;
      if (cleanOnly && !g.is_available) return false;
      if (q) {
        const hay = `${g.name} ${g.brand ?? ""} ${g.category} ${g.slot}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [garments, slotFilter, cleanOnly, query]);

  async function handleToggleAvailable(garment: Garment) {
    setError(null);
    setBusyId(garment.id);
    try {
      const updated = await apiFetch<Garment>(`/api/v1/garments/${garment.id}`, {
        method: "PATCH",
        body: JSON.stringify({ is_available: !garment.is_available }),
      });
      onGarmentUpdated(updated);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to update garment status.");
    } finally {
      setBusyId(null);
    }
  }

  async function handleArchive(id: string) {
    setError(null);
    setBusyId(id);
    try {
      await apiFetch<void>(`/api/v1/garments/${id}`, { method: "DELETE" });
      setConfirmArchiveId(null);
      onGarmentArchived(id);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to archive garment.");
    } finally {
      setBusyId(null);
    }
  }

  async function handleDeleteOutfit(id: string) {
    setError(null);
    setBusyId(id);
    try {
      await apiFetch<void>(`/api/v1/outfits/${id}`, { method: "DELETE" });
      setConfirmOutfitDeleteId(null);
      onOutfitDeleted(id);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to delete outfit.");
    } finally {
      setBusyId(null);
    }
  }

  async function handleDeleteWishlist(id: string) {
    setError(null);
    setBusyId(id);
    try {
      await apiFetch<void>(`/api/v1/wishlist/${id}`, { method: "DELETE" });
      setConfirmWishlistDeleteId(null);
      onWishlistDeleted(id);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to remove wishlist item.");
    } finally {
      setBusyId(null);
    }
  }

  const gridCols = compact
    ? "grid-cols-2 xl:grid-cols-3"
    : "grid-cols-2 lg:grid-cols-3";

  return (
    <section className="flex flex-col gap-4">
      <header className="flex items-center justify-between gap-3">
        <div>
          <h1 className="font-headline text-2xl font-semibold tracking-tight text-light-on-background dark:text-dark-on-background">
            {compact ? "Your Closet" : "Closet"}
          </h1>
          <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
            {garments.length} {garments.length === 1 ? "piece" : "pieces"}
            {cleanOnly ? ` · ${filteredGarments.length} clean` : ""}
          </p>
        </div>
        <button
          type="button"
          aria-label={searchOpen ? "Close search" : "Search closet"}
          onClick={() => {
            setSearchOpen((prev) => {
              if (prev) setQuery("");
              return !prev;
            });
          }}
          className="flex h-11 w-11 items-center justify-center rounded-full border border-light-outline bg-light-surface text-light-on-surface transition-colors hover:bg-light-cutout-well dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface dark:hover:bg-dark-cutout-well"
        >
          <Icon name={searchOpen ? "close" : "search"} className="h-5 w-5" />
        </button>
      </header>

      {searchOpen && (
        <div className="relative">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by name, brand, or category..."
            autoFocus
            className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-surface pl-10 pr-4 text-sm text-light-on-surface placeholder:text-light-on-surface-variant/60 focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface dark:placeholder:text-dark-on-surface-variant/60 dark:focus:border-dark-primary"
          />
          <Icon
            name="search"
            className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-light-on-surface-variant dark:text-dark-on-surface-variant"
          />
        </div>
      )}

      {/* 3-way segmented switcher */}
      <div
        role="tablist"
        aria-label="Closet sections"
        className="grid grid-cols-3 rounded-full border border-light-outline bg-light-cutout-well p-1 dark:border-dark-outline dark:bg-dark-cutout-well"
      >
        {(
          [
            { id: "closet", label: "Closet" },
            { id: "lookbook", label: `Lookbook (${outfits.length})` },
            { id: "wishlist", label: `Wishlist (${wishlist.length})` },
          ] as const
        ).map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={subTab === tab.id}
            onClick={() => setSubTab(tab.id)}
            className={`min-h-[38px] truncate rounded-full px-2 text-xs font-medium transition-colors sm:text-sm ${
              subTab === tab.id
                ? "bg-light-surface text-light-on-surface shadow-xs dark:bg-dark-surface dark:text-dark-on-surface"
                : "text-light-on-surface-variant hover:text-light-on-surface dark:text-dark-on-surface-variant dark:hover:text-dark-on-surface"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl bg-light-error-container px-3.5 py-2.5 text-sm text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container"
        >
          {error}
        </div>
      )}

      {subTab === "closet" && (
        <>
          {/* Slot filter chips + Clean only toggle */}
          <div className="no-scrollbar -mx-1 flex items-center gap-2 overflow-x-auto px-1 pb-1">
            <button
              type="button"
              onClick={() => setSlotFilter("all")}
              className={`min-h-[36px] shrink-0 rounded-full border px-3.5 text-xs font-medium transition-colors ${
                slotFilter === "all"
                  ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                  : "border-light-outline bg-light-surface text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface-variant"
              }`}
            >
              All
            </button>
            {BODY_SLOTS.map((slot) => (
              <button
                key={slot}
                type="button"
                onClick={() => setSlotFilter(slot)}
                className={`min-h-[36px] shrink-0 rounded-full border px-3.5 text-xs font-medium transition-colors ${
                  slotFilter === slot
                    ? "border-light-primary bg-light-primary text-light-on-primary dark:border-dark-primary dark:bg-dark-primary dark:text-dark-on-primary"
                    : "border-light-outline bg-light-surface text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface-variant"
                }`}
              >
                {formatSlotLabel(slot)}
              </button>
            ))}
            <button
              type="button"
              aria-pressed={cleanOnly}
              onClick={() => setCleanOnly((v) => !v)}
              className={`ml-auto min-h-[36px] shrink-0 rounded-full border px-3.5 text-xs font-medium transition-colors ${
                cleanOnly
                  ? "border-transparent bg-light-success-container text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container"
                  : "border-light-outline bg-light-surface text-light-on-surface-variant dark:border-dark-outline dark:bg-dark-surface dark:text-dark-on-surface-variant"
              }`}
            >
              Clean only
            </button>
          </div>

          {filteredGarments.length === 0 ? (
            <button
              type="button"
              onClick={onOpenScan}
              className="flex min-h-[200px] w-full flex-col items-center justify-center gap-3 rounded-2xl border-2 border-dashed border-light-outline bg-light-surface/60 px-6 py-10 text-center transition-colors hover:border-light-on-surface-variant dark:border-dark-outline dark:bg-dark-surface/60 dark:hover:border-dark-on-surface-variant"
            >
              <div className="flex h-12 w-12 items-center justify-center rounded-full bg-light-cutout-well text-light-on-cutout-well dark:bg-dark-cutout-well dark:text-dark-on-cutout-well">
                <Icon name="photo_camera" className="h-6 w-6" />
              </div>
              <div>
                <p className="text-sm font-medium text-light-on-surface dark:text-dark-on-surface">
                  {garments.length === 0
                    ? "No garments yet — Scan your first garment"
                    : "No matching garments"}
                </p>
                <p className="mt-1 text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                  {garments.length === 0
                    ? "Tap to add a piece using camera, video, or link"
                    : "Try clearing your search or slot filter"}
                </p>
              </div>
            </button>
          ) : (
            <div className={`grid ${gridCols} gap-3`}>
              {filteredGarments.map((g) => {
                const primaryColor = g.colors_json[0];
                const isBusy = busyId === g.id;
                const confirmingArchive = confirmArchiveId === g.id;
                return (
                  <article
                    key={g.id}
                    className="flex flex-col overflow-hidden rounded-2xl border border-light-outline bg-light-surface dark:border-dark-outline dark:bg-dark-surface"
                  >
                    <div className="relative">
                      <CutoutWell
                        src={blobUrl(g.thumb_image_key, g.updated_at)}
                        alt={g.name}
                        className="rounded-b-none"
                      />
                      <span className="absolute right-2 top-2 rounded-md bg-light-surface/90 px-1.5 py-0.5 font-mono text-[10px] font-medium text-light-on-surface backdrop-blur-xs dark:bg-dark-surface/90 dark:text-dark-on-surface">
                        F{g.formality}·W{g.warmth_weight}
                      </span>
                    </div>

                    <div className="flex flex-1 flex-col gap-2 p-3">
                      <div>
                        <h3 className="truncate text-sm font-medium text-light-on-surface dark:text-dark-on-surface">
                          {g.name}
                        </h3>
                        <p className="truncate text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                          {formatCategoryLabel(g.category)}
                          {g.brand ? ` · ${g.brand}` : ""}
                        </p>
                      </div>

                      {primaryColor && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          <SwatchPill swatch={primaryColor} />
                        </div>
                      )}

                      <div className="mt-auto flex flex-col gap-1.5 pt-1">
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => handleToggleAvailable(g)}
                          className={`flex min-h-[34px] w-full items-center justify-center rounded-lg text-xs font-medium transition-colors disabled:opacity-50 ${
                            g.is_available
                              ? "bg-light-success-container text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container"
                              : "bg-light-warning-container text-light-on-warning-container dark:bg-dark-warning-container dark:text-dark-on-warning-container"
                          }`}
                        >
                          {g.is_available ? "Clean" : "In Laundry"}
                        </button>

                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => onStyleWith(g)}
                            className="flex min-h-[36px] flex-1 items-center justify-center gap-1 rounded-lg border border-light-outline bg-light-background px-2 text-xs font-medium text-light-on-background transition-colors hover:bg-light-cutout-well dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:hover:bg-dark-cutout-well"
                          >
                            <Icon name="auto_awesome" className="h-3.5 w-3.5" />
                            <span>Style with...</span>
                          </button>

                          {confirmingArchive ? (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => handleArchive(g.id)}
                              className="flex min-h-[36px] items-center justify-center rounded-lg bg-light-error-container px-2.5 text-xs font-medium text-light-on-error-container disabled:opacity-50 dark:bg-dark-error-container dark:text-dark-on-error-container"
                            >
                              Archive
                            </button>
                          ) : (
                            <button
                              type="button"
                              aria-label={`Archive ${g.name}`}
                              onClick={() => setConfirmArchiveId(g.id)}
                              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-light-outline text-light-on-surface-variant transition-colors hover:bg-light-error-container hover:text-light-on-error-container dark:border-dark-outline dark:text-dark-on-surface-variant dark:hover:bg-dark-error-container dark:hover:text-dark-on-error-container"
                            >
                              <Icon name="delete" className="h-4 w-4" />
                            </button>
                          )}
                        </div>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </>
      )}

      {subTab === "lookbook" && (
        <div className="flex flex-col gap-3">
          {outfits.length === 0 ? (
            <div className="rounded-2xl border-2 border-dashed border-light-outline bg-light-surface/60 px-6 py-10 text-center dark:border-dark-outline dark:bg-dark-surface/60">
              <p className="text-sm font-medium text-light-on-surface dark:text-dark-on-surface">
                No saved outfits yet
              </p>
              <p className="mt-1 text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Generate and save looks from the Style Me tab
              </p>
            </div>
          ) : (
            outfits.map((outfit) => {
              const expanded = expandedOutfitId === outfit.id;
              const confirming = confirmOutfitDeleteId === outfit.id;
              const breakdownEntries = Object.entries(outfit.score_breakdown_json ?? {});
              return (
                <article
                  key={outfit.id}
                  className="rounded-2xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <h3 className="truncate text-sm font-semibold text-light-on-surface dark:text-dark-on-surface">
                        {outfit.name || "Saved Outfit"}
                      </h3>
                      <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                        {outfit.items.length} pieces
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="rounded-full bg-light-cutout-well px-2.5 py-1 font-mono text-xs font-semibold text-light-on-cutout-well dark:bg-dark-cutout-well dark:text-dark-on-cutout-well">
                        {Math.round(outfit.total_score)}
                      </span>
                      {confirming ? (
                        <button
                          type="button"
                          disabled={busyId === outfit.id}
                          onClick={() => handleDeleteOutfit(outfit.id)}
                          className="min-h-[34px] rounded-lg bg-light-error-container px-2.5 text-xs font-medium text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container"
                        >
                          Delete
                        </button>
                      ) : (
                        <button
                          type="button"
                          aria-label={`Delete ${outfit.name || "outfit"}`}
                          onClick={() => setConfirmOutfitDeleteId(outfit.id)}
                          className="flex h-9 w-9 items-center justify-center rounded-lg border border-light-outline text-light-on-surface-variant hover:bg-light-error-container hover:text-light-on-error-container dark:border-dark-outline dark:text-dark-on-surface-variant dark:hover:bg-dark-error-container dark:hover:text-dark-on-error-container"
                        >
                          <Icon name="delete" className="h-4 w-4" />
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="mt-3 grid grid-cols-4 gap-2 sm:grid-cols-5">
                    {outfit.items.map((item) => (
                      <div key={`${outfit.id}-${item.garment_id}`} className="min-w-0">
                        <CutoutWell
                          src={blobUrl(item.garment.thumb_image_key, item.garment.updated_at)}
                          alt={item.garment.name}
                        />
                        <p className="mt-1 truncate text-[10px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                          {formatSlotLabel(item.slot)}
                        </p>
                      </div>
                    ))}
                  </div>

                  {outfit.stylist_note && (
                    <p className="mt-3 text-xs leading-relaxed text-light-on-surface-variant dark:text-dark-on-surface-variant">
                      {outfit.stylist_note}
                    </p>
                  )}

                  {breakdownEntries.length > 0 && (
                    <div className="mt-3">
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedOutfitId(expanded ? null : outfit.id)
                        }
                        className="flex min-h-[34px] items-center gap-1 text-xs font-medium text-light-on-surface-variant hover:text-light-on-surface dark:text-dark-on-surface-variant dark:hover:text-dark-on-surface"
                      >
                        <Icon
                          name={expanded ? "expand_less" : "expand_more"}
                          className="h-4 w-4"
                        />
                        <span>Rule breakdown</span>
                      </button>
                      {expanded && (
                        <div className="mt-2 space-y-1.5 rounded-xl bg-light-cutout-well p-3 dark:bg-dark-cutout-well">
                          {breakdownEntries.map(([rule, detail]) => {
                            const score =
                              typeof detail === "object" &&
                              detail !== null &&
                              "score" in detail
                                ? Number((detail as { score?: unknown }).score)
                                : null;
                            const reason =
                              typeof detail === "object" &&
                              detail !== null &&
                              "reason" in detail
                                ? String((detail as { reason?: unknown }).reason ?? "")
                                : typeof detail === "string"
                                  ? detail
                                  : "";
                            return (
                              <div
                                key={rule}
                                className="flex items-start justify-between gap-3 text-xs"
                              >
                                <div className="min-w-0">
                                  <span className="font-medium text-light-on-surface dark:text-dark-on-surface">
                                    {formatSlotLabel(rule)}
                                  </span>
                                  {reason && (
                                    <p className="text-light-on-surface-variant dark:text-dark-on-surface-variant">
                                      {reason}
                                    </p>
                                  )}
                                </div>
                                {score !== null && Number.isFinite(score) && (
                                  <span className="shrink-0 font-mono text-light-on-surface dark:text-dark-on-surface">
                                    {Math.round(score)}
                                  </span>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  )}
                </article>
              );
            })
          )}
        </div>
      )}

      {subTab === "wishlist" && (
        <div className="flex flex-col gap-3">
          {wishlist.length === 0 ? (
            <div className="rounded-2xl border-2 border-dashed border-light-outline bg-light-surface/60 px-6 py-10 text-center dark:border-dark-outline dark:bg-dark-surface/60">
              <p className="text-sm font-medium text-light-on-surface dark:text-dark-on-surface">
                Wishlist is empty
              </p>
              <p className="mt-1 text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Evaluate prospective pieces in Buy / Not and save favorites here
              </p>
            </div>
          ) : (
            wishlist.map((item) => {
              const snap = (item.verdict_snapshot_json ?? {}) as {
                verdict?: string;
                buy_score?: number;
                unlocked_count?: number;
              };
              const confirming = confirmWishlistDeleteId === item.id;
              return (
                <article
                  key={item.id}
                  className="flex gap-3 rounded-2xl border border-light-outline bg-light-surface p-3 dark:border-dark-outline dark:bg-dark-surface"
                >
                  <div className="w-24 shrink-0">
                    <CutoutWell
                      src={blobUrl(item.thumb_image_key)}
                      alt={item.name}
                    />
                  </div>
                  <div className="flex min-w-0 flex-1 flex-col gap-1.5">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <h3 className="truncate text-sm font-semibold text-light-on-surface dark:text-dark-on-surface">
                          {item.name}
                        </h3>
                        <p className="truncate text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                          {formatSlotLabel(item.slot)} · {formatCategoryLabel(item.category)}
                          {item.price_cents != null
                            ? ` · ${formatPrice(item.price_cents, item.currency)}`
                            : ""}
                        </p>
                      </div>
                      {confirming ? (
                        <button
                          type="button"
                          disabled={busyId === item.id}
                          onClick={() => handleDeleteWishlist(item.id)}
                          className="min-h-[34px] shrink-0 rounded-lg bg-light-error-container px-2.5 text-xs font-medium text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container"
                        >
                          Remove
                        </button>
                      ) : (
                        <button
                          type="button"
                          aria-label={`Remove ${item.name}`}
                          onClick={() => setConfirmWishlistDeleteId(item.id)}
                          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-light-outline text-light-on-surface-variant hover:bg-light-error-container hover:text-light-on-error-container dark:border-dark-outline dark:text-dark-on-surface-variant dark:hover:bg-dark-error-container dark:hover:text-dark-on-error-container"
                        >
                          <Icon name="delete" className="h-4 w-4" />
                        </button>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      {snap.verdict && <VerdictBadge verdict={snap.verdict} />}
                      {typeof snap.buy_score === "number" && (
                        <span className="font-mono text-xs font-semibold text-light-on-surface dark:text-dark-on-surface">
                          Score {Math.round(snap.buy_score)}
                        </span>
                      )}
                      {typeof snap.unlocked_count === "number" && (
                        <span className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                          +{snap.unlocked_count} outfits
                        </span>
                      )}
                    </div>

                    {item.source_url && (
                      <a
                        href={item.source_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="mt-auto inline-flex min-h-[32px] w-fit items-center gap-1 text-xs font-medium text-light-on-surface underline-offset-2 hover:underline dark:text-dark-on-surface"
                      >
                        <Icon name="link" className="h-3.5 w-3.5" />
                        <span>View source</span>
                      </a>
                    )}
                  </div>
                </article>
              );
            })
          )}
        </div>
      )}
    </section>
  );
}
