import { type FormEvent, useCallback, useEffect, useState } from "react";
import { version } from "../../package.json";
import { getErrorMessage } from "../api/port";
import { Icon } from "../components/Icon";
import { DEFAULT_CURRENCY, SUPPORTED_CURRENCIES } from "../components/Primitives";
import { usePwaInstall } from "../utils/pwa";
import { useWorkspace } from "../workspace/WorkspaceContext";

function formatResetPT(isoOrRaw: string): string {
  const parsed = new Date(isoOrRaw);
  if (Number.isNaN(parsed.getTime())) return isoOrRaw;
  try {
    const formatted = new Intl.DateTimeFormat("en-US", {
      timeZone: "America/Los_Angeles",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }).format(parsed);
    return `${formatted} PT`;
  } catch {
    return isoOrRaw;
  }
}

export function SettingsScreen() {
  const { workspace, state } = useWorkspace();
  const { user, llmStatus } = state;
  const { canPrompt, isIos, isStandalone, promptInstall } = usePwaInstall();
  const [showIosGuide, setShowIosGuide] = useState(false);

  // Weather & AI preferences
  const [lat, setLat] = useState(user?.default_lat != null ? String(user.default_lat) : "");
  const [lon, setLon] = useState(user?.default_lon != null ? String(user.default_lon) : "");
  const [currency, setCurrency] = useState(
    (user?.default_currency ?? DEFAULT_CURRENCY).toUpperCase(),
  );
  const [aiEnabled, setAiEnabled] = useState(user?.ai_features_enabled ?? true);
  const [savingPrefs, setSavingPrefs] = useState(false);
  const [prefsMessage, setPrefsMessage] = useState<string | null>(null);
  const [prefsError, setPrefsError] = useState<string | null>(null);

  // Quota telemetry
  const [loadingQuota, setLoadingQuota] = useState(false);

  // BYOK config
  const [byokEnabled, setByokEnabled] = useState(false);
  const [byokBaseUrl, setByokBaseUrl] = useState("");
  const [byokModel, setByokModel] = useState("");
  const [byokApiKey, setByokApiKey] = useState("");
  const [byokVision, setByokVision] = useState(true);
  const [byokHasKey, setByokHasKey] = useState(false);
  const [savingByok, setSavingByok] = useState(false);
  const [byokMessage, setByokMessage] = useState<string | null>(null);
  const [byokError, setByokError] = useState<string | null>(null);

  // Garment flattening (image generation) config
  const [imgGenEnabled, setImgGenEnabled] = useState(false);
  const [imgGenBaseUrl, setImgGenBaseUrl] = useState("");
  const [imgGenModel, setImgGenModel] = useState("gpt-image-1");
  const [imgGenApiKey, setImgGenApiKey] = useState("");
  const [imgGenHasKey, setImgGenHasKey] = useState(false);
  const [savingImgGen, setSavingImgGen] = useState(false);
  const [imgGenMessage, setImgGenMessage] = useState<string | null>(null);
  const [imgGenError, setImgGenError] = useState<string | null>(null);

  const [loggingOut, setLoggingOut] = useState(false);

  useEffect(() => {
    setLat(user?.default_lat != null ? String(user.default_lat) : "");
    setLon(user?.default_lon != null ? String(user.default_lon) : "");
    setCurrency((user?.default_currency ?? DEFAULT_CURRENCY).toUpperCase());
    setAiEnabled(user?.ai_features_enabled ?? true);
  }, [user?.default_lat, user?.default_lon, user?.default_currency, user?.ai_features_enabled]);

  const fetchQuota = useCallback(async () => {
    setLoadingQuota(true);
    try {
      await workspace.refreshLlmStatus();
    } finally {
      setLoadingQuota(false);
    }
  }, [workspace]);

  const fetchByok = useCallback(async () => {
    try {
      const cfg = await workspace.getByok();
      if (!cfg) {
        setByokHasKey(false);
        return;
      }
      setByokEnabled(cfg.is_enabled);
      setByokBaseUrl(cfg.base_url);
      setByokModel(cfg.model_name);
      setByokVision(cfg.vision_enabled);
      setByokHasKey(cfg.has_api_key);
    } catch {
      // Keep previous BYOK form state if fetch fails
    }
  }, [workspace]);

  const fetchImageGen = useCallback(async () => {
    try {
      const cfg = await workspace.getImageGen();
      if (!cfg) {
        setImgGenHasKey(false);
        return;
      }
      setImgGenEnabled(cfg.is_enabled);
      setImgGenBaseUrl(cfg.base_url);
      setImgGenModel(cfg.model_name);
      setImgGenHasKey(cfg.has_api_key);
    } catch {
      // Keep previous image-gen form state if fetch fails
    }
  }, [workspace]);

  useEffect(() => {
    if (llmStatus === null) {
      void fetchQuota();
    }
    void fetchByok();
    void fetchImageGen();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fetchByok, fetchImageGen, fetchQuota]);

  function handleUseLocation() {
    setPrefsError(null);
    if (!navigator.geolocation) {
      setPrefsError("Geolocation is not supported by this browser.");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setLat(pos.coords.latitude.toFixed(4));
        setLon(pos.coords.longitude.toFixed(4));
      },
      () => {
        setPrefsError("Unable to read your location. Enter coordinates manually.");
      },
      { timeout: 8000 },
    );
  }

  async function handleSavePrefs(e: FormEvent) {
    e.preventDefault();
    setPrefsError(null);
    setPrefsMessage(null);

    const parsedLat = lat.trim() === "" ? null : Number(lat);
    const parsedLon = lon.trim() === "" ? null : Number(lon);
    if (
      (parsedLat !== null && (Number.isNaN(parsedLat) || parsedLat < -90 || parsedLat > 90)) ||
      (parsedLon !== null && (Number.isNaN(parsedLon) || parsedLon < -180 || parsedLon > 180))
    ) {
      setPrefsError("Enter valid latitude (-90 to 90) and longitude (-180 to 180).");
      return;
    }

    setSavingPrefs(true);
    try {
      await workspace.updatePreferences({
        default_lat: parsedLat,
        default_lon: parsedLon,
        default_currency: currency,
        ai_features_enabled: aiEnabled,
      });
      setPrefsMessage("Preferences saved.");
    } catch (err) {
      setPrefsError(getErrorMessage(err, "Failed to save preferences."));
    } finally {
      setSavingPrefs(false);
    }
  }

  async function handleSaveByok(e: FormEvent) {
    e.preventDefault();
    setByokError(null);
    setByokMessage(null);
    setSavingByok(true);
    try {
      const cfg = await workspace.saveByok({
        is_enabled: byokEnabled,
        base_url: byokBaseUrl.trim(),
        model_name: byokModel.trim(),
        vision_enabled: byokVision,
        api_key: byokApiKey.trim() || undefined,
      });
      setByokEnabled(cfg.is_enabled);
      setByokBaseUrl(cfg.base_url);
      setByokModel(cfg.model_name);
      setByokVision(cfg.vision_enabled);
      setByokHasKey(cfg.has_api_key);
      setByokApiKey("");
      setByokMessage("BYOK configuration saved.");
    } catch (err) {
      setByokError(getErrorMessage(err, "Failed to save BYOK configuration."));
    } finally {
      setSavingByok(false);
    }
  }

  async function handleClearByok() {
    setByokError(null);
    setByokMessage(null);
    setSavingByok(true);
    try {
      await workspace.clearByok();
      setByokEnabled(false);
      setByokBaseUrl("");
      setByokModel("");
      setByokApiKey("");
      setByokHasKey(false);
      setByokMessage("BYOK key cleared.");
    } catch (err) {
      setByokError(getErrorMessage(err, "Failed to clear BYOK key."));
    } finally {
      setSavingByok(false);
    }
  }

  async function handleSaveImageGen(e: FormEvent) {
    e.preventDefault();
    setImgGenError(null);
    setImgGenMessage(null);
    setSavingImgGen(true);
    try {
      const cfg = await workspace.saveImageGen({
        is_enabled: imgGenEnabled,
        base_url: imgGenBaseUrl.trim(),
        model_name: imgGenModel.trim(),
        api_key: imgGenApiKey.trim() || undefined,
      });
      setImgGenEnabled(cfg.is_enabled);
      setImgGenBaseUrl(cfg.base_url);
      setImgGenModel(cfg.model_name);
      setImgGenHasKey(cfg.has_api_key);
      setImgGenApiKey("");
      setImgGenMessage("Garment flattening configuration saved.");
    } catch (err) {
      setImgGenError(getErrorMessage(err, "Failed to save garment flattening configuration."));
    } finally {
      setSavingImgGen(false);
    }
  }

  async function handleClearImageGen() {
    setImgGenError(null);
    setImgGenMessage(null);
    setSavingImgGen(true);
    try {
      await workspace.clearImageGen();
      setImgGenEnabled(false);
      setImgGenBaseUrl("");
      setImgGenModel("gpt-image-1");
      setImgGenApiKey("");
      setImgGenHasKey(false);
      setImgGenMessage("Garment flattening configuration cleared.");
    } catch (err) {
      setImgGenError(getErrorMessage(err, "Failed to clear garment flattening configuration."));
    } finally {
      setSavingImgGen(false);
    }
  }

  async function handleSignOut() {
    setLoggingOut(true);
    try {
      await workspace.logout();
    } finally {
      setLoggingOut(false);
    }
  }

  if (!user) return null;

  const quotaHealthy =
    llmStatus != null &&
    !llmStatus.circuit_open &&
    llmStatus.rpd_user_remaining > 0 &&
    llmStatus.rpd_global_remaining > 0;

  const currencyOptions = (SUPPORTED_CURRENCIES as readonly string[]).includes(currency)
    ? SUPPORTED_CURRENCIES
    : [currency, ...SUPPORTED_CURRENCIES];

  return (
    <section className="flex flex-col gap-4 pb-6">
      <header>
        <h1 className="font-headline text-2xl font-semibold tracking-tight text-light-on-background dark:text-dark-on-background">
          Settings
        </h1>
        <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
          Install, weather defaults, AI quota &amp; private keys
        </p>
      </header>

      {/* Install App on Phone */}
      <article className="rounded-2xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-light-cutout-well text-light-on-cutout-well dark:bg-dark-cutout-well dark:text-dark-on-cutout-well">
              <Icon name="install_mobile" className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-light-on-surface dark:text-dark-on-surface">
                Install App on Phone
              </h2>
              <p className="mt-0.5 text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
                Run Fashun Assistant full-screen with fast app-shell caching.
              </p>
            </div>
          </div>
          {isStandalone && (
            <span className="shrink-0 rounded-full bg-light-success-container px-2.5 py-1 text-[11px] font-medium text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container">
              Standalone App Active
            </span>
          )}
        </div>

        {!isStandalone && canPrompt && (
          <button
            type="button"
            onClick={() => void promptInstall()}
            className="mt-3 flex min-h-[44px] w-full items-center justify-center gap-2 rounded-xl bg-light-primary px-4 text-sm font-medium text-light-on-primary transition-opacity hover:opacity-90 dark:bg-dark-primary dark:text-dark-on-primary"
          >
            <Icon name="download" className="h-4 w-4" />
            <span>Install App</span>
          </button>
        )}

        {!isStandalone && !canPrompt && isIos && (
          <div className="mt-3">
            <button
              type="button"
              onClick={() => setShowIosGuide((v) => !v)}
              className="flex min-h-[44px] w-full items-center justify-center gap-2 rounded-xl border border-light-outline bg-light-background px-4 text-sm font-medium text-light-on-background dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background"
            >
              <Icon name="download" className="h-4 w-4" />
              <span>Install App</span>
            </button>
            {showIosGuide && (
              <ol className="mt-3 space-y-2 rounded-xl bg-light-cutout-well p-3 text-xs text-light-on-surface dark:bg-dark-cutout-well dark:text-dark-on-surface">
                <li>
                  <strong>1.</strong> Tap the <strong>Share</strong> button in Safari&apos;s toolbar.
                </li>
                <li>
                  <strong>2.</strong> Choose <strong>Add to Home Screen</strong>, then tap{" "}
                  <strong>Add</strong>.
                </li>
              </ol>
            )}
          </div>
        )}

        {!isStandalone && !canPrompt && !isIos && (
          <p className="mt-3 text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Use your browser menu (&ldquo;Install app&rdquo; or &ldquo;Add to Home Screen&rdquo;) to install.
          </p>
        )}
      </article>

      {/* Weather & AI Preferences */}
      <form
        onSubmit={handleSavePrefs}
        className="rounded-2xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface"
      >
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-light-on-surface dark:text-dark-on-surface">
            Weather &amp; AI Preferences
          </h2>
          <button
            type="button"
            onClick={handleUseLocation}
            className="min-h-[34px] rounded-full border border-light-outline px-3 text-xs font-medium text-light-on-surface hover:bg-light-cutout-well dark:border-dark-outline dark:text-dark-on-surface dark:hover:bg-dark-cutout-well"
          >
            Use my location
          </button>
        </div>

        <div className="mt-3 grid grid-cols-2 gap-3">
          <div>
            <label
              htmlFor="pref-lat"
              className="mb-1 block text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              Latitude
            </label>
            <input
              id="pref-lat"
              type="text"
              inputMode="decimal"
              value={lat}
              onChange={(e) => setLat(e.target.value)}
              placeholder="37.7749"
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-background focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:focus:border-dark-primary"
            />
          </div>
          <div>
            <label
              htmlFor="pref-lon"
              className="mb-1 block text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              Longitude
            </label>
            <input
              id="pref-lon"
              type="text"
              inputMode="decimal"
              value={lon}
              onChange={(e) => setLon(e.target.value)}
              placeholder="-122.4194"
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-background focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:focus:border-dark-primary"
            />
          </div>
        </div>

        <div className="mt-4 border-t border-light-outline pt-4 dark:border-dark-outline">
          <label
            htmlFor="pref-currency"
            className="mb-1 block text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant"
          >
            Default Currency
          </label>
          <select
            id="pref-currency"
            value={currency}
            onChange={(e) => setCurrency(e.target.value)}
            className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-background focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:focus:border-dark-primary"
          >
            {currencyOptions.map((code) => (
              <option key={code} value={code}>
                {code}
              </option>
            ))}
          </select>
        </div>

        <div className="mt-4 flex items-center justify-between gap-4 border-t border-light-outline pt-4 dark:border-dark-outline">
          <div>
            <p className="text-sm font-medium text-light-on-surface dark:text-dark-on-surface">
              AI Features
            </p>
            <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
              Enable stylist notes &amp; prompt parsing
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={aiEnabled}
            aria-label="Toggle AI Features"
            onClick={() => setAiEnabled((v) => !v)}
            className={`relative inline-flex h-7 w-12 shrink-0 items-center rounded-full transition-colors ${
              aiEnabled
                ? "bg-light-primary dark:bg-dark-primary"
                : "bg-light-outline dark:bg-dark-cutout-well"
            }`}
          >
            <span
              className={`inline-block h-5 w-5 rounded-full bg-light-surface shadow-xs transition-transform dark:bg-dark-background ${
                aiEnabled ? "translate-x-6" : "translate-x-1"
              }`}
            />
          </button>
        </div>

        <p className="mt-3 rounded-xl bg-light-cutout-well px-3 py-2 text-[11px] leading-relaxed text-light-on-surface-variant dark:bg-dark-cutout-well dark:text-dark-on-surface-variant">
          Privacy note: Free-tier AI requests only send structured attributes or background-removed garment cutouts — never raw personal photos.
        </p>

        {prefsError && (
          <p className="mt-3 text-xs text-light-on-error-container dark:text-dark-on-error-container">
            {prefsError}
          </p>
        )}
        {prefsMessage && (
          <p className="mt-3 text-xs text-light-on-success-container dark:text-dark-on-success-container">
            {prefsMessage}
          </p>
        )}

        <button
          type="submit"
          disabled={savingPrefs}
          className="mt-4 flex min-h-[44px] w-full items-center justify-center rounded-xl bg-light-primary px-4 text-sm font-medium text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
        >
          {savingPrefs ? "Saving..." : "Save Preferences"}
        </button>
      </form>

      {/* Free-Tier AI Quota */}
      <article className="rounded-2xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-light-on-surface dark:text-dark-on-surface">
            Free-Tier AI Quota
          </h2>
          <div className="flex items-center gap-2">
            {llmStatus && (
              <span
                className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                  quotaHealthy
                    ? "bg-light-success-container text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container"
                    : "bg-light-warning-container text-light-on-warning-container dark:bg-dark-warning-container dark:text-dark-on-warning-container"
                }`}
              >
                {quotaHealthy ? "Healthy" : "Cooling Down"}
              </span>
            )}
            <button
              type="button"
              aria-label="Refresh quota"
              onClick={() => void fetchQuota()}
              disabled={loadingQuota}
              className="flex h-8 w-8 items-center justify-center rounded-full border border-light-outline text-light-on-surface-variant hover:bg-light-cutout-well dark:border-dark-outline dark:text-dark-on-surface-variant dark:hover:bg-dark-cutout-well"
            >
              <Icon name="refresh" className={`h-4 w-4 ${loadingQuota ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>

        <div className="mt-3 grid grid-cols-2 gap-2.5">
          {[
            { label: "RPM Remaining", value: llmStatus ? String(llmStatus.rpm_remaining) : "—" },
            {
              label: "Your Daily Quota",
              value: llmStatus ? String(llmStatus.rpd_user_remaining) : "—",
            },
            {
              label: "Global Daily",
              value: llmStatus ? String(llmStatus.rpd_global_remaining) : "—",
            },
            {
              label: "Resets",
              value: llmStatus ? formatResetPT(llmStatus.pt_resets_at) : "—",
            },
          ].map((stat) => (
            <div
              key={stat.label}
              className="rounded-xl bg-light-cutout-well p-3 dark:bg-dark-cutout-well"
            >
              <p className="text-[11px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
                {stat.label}
              </p>
              <p className="mt-1 font-mono text-sm font-semibold text-light-on-surface dark:text-dark-on-surface">
                {stat.value}
              </p>
            </div>
          ))}
        </div>
      </article>

      {/* Bring Your Own Key (BYOK) */}
      <form
        onSubmit={handleSaveByok}
        className="rounded-2xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface"
      >
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-light-on-surface dark:text-dark-on-surface">
              Bring Your Own Key (BYOK)
            </h2>
            <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
              {byokHasKey ? "Encrypted key configured" : "Use any OpenAI-compatible endpoint"}
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={byokEnabled}
            aria-label="Enable BYOK"
            onClick={() => setByokEnabled((v) => !v)}
            className={`relative inline-flex h-7 w-12 shrink-0 items-center rounded-full transition-colors ${
              byokEnabled
                ? "bg-light-primary dark:bg-dark-primary"
                : "bg-light-outline dark:bg-dark-cutout-well"
            }`}
          >
            <span
              className={`inline-block h-5 w-5 rounded-full bg-light-surface shadow-xs transition-transform dark:bg-dark-background ${
                byokEnabled ? "translate-x-6" : "translate-x-1"
              }`}
            />
          </button>
        </div>

        <div className="mt-3 space-y-3">
          <div>
            <label
              htmlFor="byok-url"
              className="mb-1 block text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              Base URL
            </label>
            <input
              id="byok-url"
              type="url"
              required
              value={byokBaseUrl}
              onChange={(e) => setByokBaseUrl(e.target.value)}
              placeholder="https://api.openai.com/v1"
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-background focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:focus:border-dark-primary"
            />
          </div>

          <div>
            <label
              htmlFor="byok-model"
              className="mb-1 block text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              Model Name
            </label>
            <input
              id="byok-model"
              type="text"
              required
              value={byokModel}
              onChange={(e) => setByokModel(e.target.value)}
              placeholder="gpt-4o-mini"
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-background focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:focus:border-dark-primary"
            />
          </div>

          <div>
            <label
              htmlFor="byok-key"
              className="mb-1 block text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              API Key
            </label>
            <input
              id="byok-key"
              type="password"
              autoComplete="off"
              required={!byokHasKey}
              value={byokApiKey}
              onChange={(e) => setByokApiKey(e.target.value)}
              placeholder={byokHasKey ? "•••••••• (leave blank to keep)" : "sk-..."}
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-background focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:focus:border-dark-primary"
            />
          </div>

          <div className="flex items-center justify-between gap-4 pt-1">
            <span className="text-xs font-medium text-light-on-surface dark:text-dark-on-surface">
              Enable Vision Tagging
            </span>
            <button
              type="button"
              role="switch"
              aria-checked={byokVision}
              aria-label="Enable Vision Tagging"
              onClick={() => setByokVision((v) => !v)}
              className={`relative inline-flex h-7 w-12 shrink-0 items-center rounded-full transition-colors ${
                byokVision
                  ? "bg-light-primary dark:bg-dark-primary"
                  : "bg-light-outline dark:bg-dark-cutout-well"
              }`}
            >
              <span
                className={`inline-block h-5 w-5 rounded-full bg-light-surface shadow-xs transition-transform dark:bg-dark-background ${
                  byokVision ? "translate-x-6" : "translate-x-1"
                }`}
              />
            </button>
          </div>
        </div>

        {byokError && (
          <p className="mt-3 text-xs text-light-on-error-container dark:text-dark-on-error-container">
            {byokError}
          </p>
        )}
        {byokMessage && (
          <p className="mt-3 text-xs text-light-on-success-container dark:text-dark-on-success-container">
            {byokMessage}
          </p>
        )}

        <div className="mt-4 flex gap-2">
          <button
            type="submit"
            disabled={savingByok}
            className="flex min-h-[44px] flex-1 items-center justify-center rounded-xl bg-light-primary px-4 text-sm font-medium text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
          >
            Save Key
          </button>
          {byokHasKey && (
            <button
              type="button"
              disabled={savingByok}
              onClick={() => void handleClearByok()}
              className="flex min-h-[44px] items-center justify-center rounded-xl border border-light-outline px-4 text-sm font-medium text-light-on-error-container hover:bg-light-error-container disabled:opacity-50 dark:border-dark-outline dark:text-dark-on-error-container dark:hover:bg-dark-error-container"
            >
              Clear Key
            </button>
          )}
        </div>
      </form>

      {/* Garment Flattening (Image Generation) */}
      <form
        onSubmit={handleSaveImageGen}
        className="rounded-2xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface"
      >
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-light-on-surface dark:text-dark-on-surface">
              Garment Flattening
            </h2>
            <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
              {imgGenHasKey
                ? "Encrypted image API key configured"
                : "Optional OpenAI-compatible /images/edits endpoint"}
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={imgGenEnabled}
            aria-label="Enable Garment Flattening"
            onClick={() => setImgGenEnabled((v) => !v)}
            className={`relative inline-flex h-7 w-12 shrink-0 items-center rounded-full transition-colors ${
              imgGenEnabled
                ? "bg-light-primary dark:bg-dark-primary"
                : "bg-light-outline dark:bg-dark-cutout-well"
            }`}
          >
            <span
              className={`inline-block h-5 w-5 rounded-full bg-light-surface shadow-xs transition-transform dark:bg-dark-background ${
                imgGenEnabled ? "translate-x-6" : "translate-x-1"
              }`}
            />
          </button>
        </div>

        <div className="mt-3 space-y-3">
          <div>
            <label
              htmlFor="image-gen-url"
              className="mb-1 block text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              Endpoint Base URL
            </label>
            <input
              id="image-gen-url"
              type="url"
              required
              value={imgGenBaseUrl}
              onChange={(e) => setImgGenBaseUrl(e.target.value)}
              placeholder="https://api.openai.com/v1"
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-background focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:focus:border-dark-primary"
            />
          </div>

          <div>
            <label
              htmlFor="image-gen-model"
              className="mb-1 block text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              Model Name
            </label>
            <input
              id="image-gen-model"
              type="text"
              required
              value={imgGenModel}
              onChange={(e) => setImgGenModel(e.target.value)}
              placeholder="gpt-image-1"
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-background focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:focus:border-dark-primary"
            />
          </div>

          <div>
            <label
              htmlFor="image-gen-key"
              className="mb-1 block text-xs font-medium text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              API Key
            </label>
            <input
              id="image-gen-key"
              type="password"
              autoComplete="off"
              required={!imgGenHasKey}
              value={imgGenApiKey}
              onChange={(e) => setImgGenApiKey(e.target.value)}
              placeholder={imgGenHasKey ? "•••••••• (leave blank to keep)" : "sk-..."}
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3 text-sm text-light-on-background focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:focus:border-dark-primary"
            />
          </div>
        </div>

        {imgGenError && (
          <p className="mt-3 text-xs text-light-on-error-container dark:text-dark-on-error-container">
            {imgGenError}
          </p>
        )}
        {imgGenMessage && (
          <p className="mt-3 text-xs text-light-on-success-container dark:text-dark-on-success-container">
            {imgGenMessage}
          </p>
        )}

        <div className="mt-4 flex gap-2">
          <button
            type="submit"
            disabled={savingImgGen}
            className="flex min-h-[44px] flex-1 items-center justify-center rounded-xl bg-light-primary px-4 text-sm font-medium text-light-on-primary disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
          >
            Save Flattening Config
          </button>
          {imgGenHasKey && (
            <button
              type="button"
              disabled={savingImgGen}
              onClick={() => void handleClearImageGen()}
              className="flex min-h-[44px] items-center justify-center rounded-xl border border-light-outline px-4 text-sm font-medium text-light-on-error-container hover:bg-light-error-container disabled:opacity-50 dark:border-dark-outline dark:text-dark-on-error-container dark:hover:bg-dark-error-container"
            >
              Clear
            </button>
          )}
        </div>
      </form>

      {/* Account footer */}
      <article className="flex items-center justify-between gap-3 rounded-2xl border border-light-outline bg-light-surface p-4 dark:border-dark-outline dark:bg-dark-surface">
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold text-light-on-surface dark:text-dark-on-surface">
            {user.display_name}
          </p>
          <p className="truncate text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
            {user.email}
          </p>
        </div>
        <button
          type="button"
          disabled={loggingOut}
          onClick={() => void handleSignOut()}
          className="flex min-h-[44px] shrink-0 items-center gap-2 rounded-xl border border-light-outline px-4 text-sm font-medium text-light-on-surface hover:bg-light-cutout-well disabled:opacity-50 dark:border-dark-outline dark:text-dark-on-surface dark:hover:bg-dark-cutout-well"
        >
          <Icon name="logout" className="h-4 w-4" />
          <span>Sign Out</span>
        </button>
      </article>

      <p className="text-center text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
        Fashun Assistant v{version}
      </p>
    </section>
  );
}
