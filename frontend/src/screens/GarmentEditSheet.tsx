import { useEffect, useState } from "react";
import {
  ApiError,
  apiFetch,
  blobUrl,
  type Garment,
  type GarmentRefineResponse,
} from "../api/client";
import {
  GarmentAttributeFields,
  GarmentRefineStatusBar,
} from "../components/GarmentAttributeEditor";
import { Icon } from "../components/Icon";
import { CutoutWell } from "../components/Primitives";
import {
  buildGarmentPayload,
  buildRefineNotice,
  draftFromGarment,
  getRefineErrorMessage,
  mergeRefinedAttributes,
  useLlmStatus,
  type GarmentDraft,
  type RefineNotice,
} from "../utils/garmentDraft";

export interface GarmentEditSheetProps {
  garment: Garment;
  onClose: () => void;
  onSaved: (g: Garment) => void;
  onDeleted: (id: string) => void;
}

export function GarmentEditSheet({
  garment,
  onClose,
  onSaved,
  onDeleted,
}: GarmentEditSheetProps) {
  const [draft, setDraft] = useState<GarmentDraft>(() => draftFromGarment(garment));
  const { refineBtn, refreshLlmStatus } = useLlmStatus();
  const [refining, setRefining] = useState(false);
  const [saving, setSaving] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [lastAiStatus, setLastAiStatus] = useState<string | null>(null);
  const [refineNotice, setRefineNotice] = useState<RefineNotice | null>(null);
  const [error, setError] = useState<string | null>(null);

  const busy = refining || saving || deleting;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [busy, onClose]);

  const handleRefineAi = async () => {
    setError(null);
    setRefineNotice(null);
    setRefining(true);
    try {
      const res = await apiFetch<GarmentRefineResponse>(
        `/api/v1/garments/${garment.id}/refine-ai`,
        { method: "POST" },
      );
      setLastAiStatus(res.ai_status);
      if (res.ai_status === "enhanced") {
        const { nextDraft, changed } = mergeRefinedAttributes(draft, res.attributes ?? {});
        setDraft(nextDraft);
        setRefineNotice(buildRefineNotice(changed, { saveHint: true }));
      } else {
        setError(getRefineErrorMessage(res.ai_status));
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
    const { payload, error: validationError } = buildGarmentPayload(draft);
    if (validationError || !payload) {
      setError(validationError ?? "Invalid garment attributes.");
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
              alt={draft.name || garment.name}
              className="mx-auto max-h-56 w-full rounded-2xl"
            />
            <GarmentRefineStatusBar
              confidence={garment.scan_confidence}
              isThrottled={isThrottled}
              refineBtn={refineBtn}
              refining={refining}
              refineDisabled={saving || deleting}
              onRefine={() => void handleRefineAi()}
              refineNotice={refineNotice}
              error={error}
            />
          </section>

          {/* Editable attributes */}
          <section className="rounded-3xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
            <GarmentAttributeFields
              draft={draft}
              onChange={setDraft}
              disabled={busy}
            />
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
