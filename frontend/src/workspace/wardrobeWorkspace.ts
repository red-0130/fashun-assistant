import type {
  BYOKConfig,
  BuyOrNotVerdict,
  ConditionUISchema,
  CropBox,
  Garment,
  GarmentRefineResponse,
  GenerateOutfitsResponse,
  ImageGenConfig,
  LLMStatus,
  RerollSlotResponse,
  SavedOutfit,
  StagedScan,
  User,
  WishlistItem,
} from "../api/client";
import {
  getErrorMessage,
  isAiStatusThrottled,
  isLlmStatusThrottled,
  type BackendPort,
  type CreateScanFromFileInput,
  type CreateScanFromUrlInput,
  type EvaluateBuyOrNotInput,
  type GenerateOutfitsInput,
  type LoginInput,
  type ParsePromptResponse,
  type RegisterInput,
  type RerollSlotInput,
  type SaveByokInput,
  type SaveImageGenInput,
  type SaveOutfitInput,
  type SaveWishlistInput,
  type UpdatePreferencesInput,
} from "../api/port";
import type { GarmentAttributePayload } from "../utils/garmentDraft";

export type WeatherMode = "preset" | "live";

const WEATHER_MODE_STORAGE_KEY = "fashun.weather_mode";

function readSavedWeatherMode(): WeatherMode | null {
  if (typeof window === "undefined") return null;
  try {
    const val = window.localStorage.getItem(WEATHER_MODE_STORAGE_KEY);
    return val === "preset" || val === "live" ? val : null;
  } catch {
    return null;
  }
}

function saveWeatherMode(mode: WeatherMode): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(WEATHER_MODE_STORAGE_KEY, mode);
  } catch {
    // Ignore storage quota or access errors.
  }
}

function clearSavedWeatherMode(): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.removeItem(WEATHER_MODE_STORAGE_KEY);
  } catch {
    // Ignore storage access errors.
  }
}

export function buildDefaultStyleMeConditions(
  list: ConditionUISchema[],
): Record<string, Record<string, unknown>> {
  const initial: Record<string, Record<string, unknown>> = {};
  for (const item of list) {
    const raw = item.default_value;
    const obj =
      raw && typeof raw === "object" && !Array.isArray(raw)
        ? (raw as Record<string, unknown>)
        : {};
    initial[item.condition_id] = { ...obj };
  }
  const savedMode = readSavedWeatherMode();
  if (initial.weather && (savedMode === "preset" || savedMode === "live")) {
    initial.weather.mode = savedMode;
  }
  return initial;
}

export interface WorkspaceState {
  user: User | null;
  booting: boolean;
  bootError: string | null;
  loadError: string | null;
  garments: Garment[];
  outfits: SavedOutfit[];
  wishlist: WishlistItem[];
  anchors: Garment[];
  conditions: ConditionUISchema[];
  styleMeConditions: Record<string, Record<string, unknown>>;
  resolvedWeather: Record<string, unknown> | null;
  llmStatus: LLMStatus | null;
  throttled: boolean;
}

export interface WardrobeWorkspace {
  getState(): WorkspaceState;
  subscribe(listener: () => void): () => void;
  bootstrap(): Promise<void>;
  loadWorkspaceData(): Promise<void>;
  dismissLoadError(): void;
  login(input: LoginInput): Promise<User>;
  register(input: RegisterInput): Promise<User>;
  logout(): Promise<void>;
  updatePreferences(input: UpdatePreferencesInput): Promise<User>;
  refreshLlmStatus(): Promise<LLMStatus | null>;
  getByok(): Promise<BYOKConfig | null>;
  saveByok(input: SaveByokInput): Promise<BYOKConfig>;
  clearByok(): Promise<void>;
  getImageGen(): Promise<ImageGenConfig | null>;
  saveImageGen(input: SaveImageGenInput): Promise<ImageGenConfig>;
  clearImageGen(): Promise<void>;
  toggleGarmentAvailable(garment: Garment): Promise<Garment>;
  updateGarment(id: string, payload: GarmentAttributePayload): Promise<Garment>;
  deleteGarment(id: string): Promise<void>;
  refineGarment(id: string): Promise<GarmentRefineResponse>;
  flattenGarment(id: string): Promise<Garment>;
  restoreGarmentOriginal(id: string): Promise<Garment>;
  createScanFromFile(input: CreateScanFromFileInput): Promise<StagedScan>;
  createScanFromUrl(input: CreateScanFromUrlInput): Promise<StagedScan>;
  cropScan(scanId: string, cropBox: CropBox): Promise<StagedScan>;
  refineScan(scanId: string): Promise<StagedScan>;
  flattenScan(scanId: string): Promise<StagedScan>;
  restoreScanOriginal(scanId: string): Promise<StagedScan>;
  commitScan(scanId: string, payload: GarmentAttributePayload): Promise<Garment>;
  addAnchor(garment: Garment): void;
  removeAnchor(id: string): void;
  clearAnchors(): void;
  ensureConditions(): Promise<ConditionUISchema[]>;
  setStyleMeConditions(next: Record<string, Record<string, unknown>>): void;
  parsePrompt(prompt: string): Promise<ParsePromptResponse>;
  generateOutfits(input: GenerateOutfitsInput): Promise<GenerateOutfitsResponse>;
  rerollSlot(input: RerollSlotInput): Promise<RerollSlotResponse>;
  saveOutfit(input: SaveOutfitInput): Promise<SavedOutfit>;
  deleteOutfit(id: string): Promise<void>;
  evaluateBuyOrNot(
    scanId: string,
    input: EvaluateBuyOrNotInput,
  ): Promise<BuyOrNotVerdict>;
  saveScanToWishlist(
    scanId: string,
    input: SaveWishlistInput,
  ): Promise<WishlistItem>;
  promoteScanToCloset(
    scanId: string,
    overrides: GarmentAttributePayload,
  ): Promise<Garment>;
  deleteWishlistItem(id: string): Promise<void>;
}

const INITIAL_STATE: WorkspaceState = {
  user: null,
  booting: true,
  bootError: null,
  loadError: null,
  garments: [],
  outfits: [],
  wishlist: [],
  anchors: [],
  conditions: [],
  styleMeConditions: {},
  resolvedWeather: null,
  llmStatus: null,
  throttled: false,
};

function prependUnique<T extends { id: string }>(list: T[], item: T): T[] {
  return [item, ...list.filter((entry) => entry.id !== item.id)];
}

export function createWardrobeWorkspace(
  port: BackendPort,
  initial: Partial<WorkspaceState> = {},
): WardrobeWorkspace {
  let state: WorkspaceState = { ...INITIAL_STATE, ...initial };
  const listeners = new Set<() => void>();
  let conditionsPromise: Promise<ConditionUISchema[]> | null = null;

  function setState(patch: Partial<WorkspaceState>) {
    state = { ...state, ...patch };
    for (const listener of listeners) {
      listener();
    }
  }

  function syncAiStatus(aiStatus?: string | null) {
    if (isAiStatusThrottled(aiStatus)) {
      if (!state.throttled) setState({ throttled: true });
    } else if (aiStatus === "enhanced") {
      const next = isLlmStatusThrottled(state.llmStatus);
      if (state.throttled !== next) setState({ throttled: next });
    }
  }

  function applyGarmentUpdated(updated: Garment) {
    setState({
      garments: state.garments.map((item) =>
        item.id === updated.id ? updated : item,
      ),
      anchors: state.anchors.map((item) =>
        item.id === updated.id ? updated : item,
      ),
      outfits: state.outfits.map((outfit) => ({
        ...outfit,
        items: outfit.items.map((it) =>
          it.garment_id === updated.id ? { ...it, garment: updated } : it,
        ),
      })),
    });
  }

  async function refreshLlmStatus(): Promise<LLMStatus | null> {
    try {
      const status = await port.settings.getLlmStatus();
      setState({ llmStatus: status, throttled: isLlmStatusThrottled(status) });
      return status;
    } catch {
      // Non-fatal: keep previous telemetry so transient failures do not hide UI.
      return null;
    }
  }

  async function loadWorkspaceData(): Promise<void> {
    const [gRes, oRes, wRes, llmRes] = await Promise.allSettled([
      port.garments.list(),
      port.outfits.listSaved(),
      port.buyOrNot.listWishlist(),
      port.settings.getLlmStatus(),
    ]);

    const patch: Partial<WorkspaceState> = {};
    const failed: string[] = [];

    if (gRes.status === "fulfilled") {
      patch.garments = gRes.value;
    } else {
      failed.push("garments");
    }

    if (oRes.status === "fulfilled") {
      patch.outfits = oRes.value;
    } else {
      failed.push("outfits");
    }

    if (wRes.status === "fulfilled") {
      patch.wishlist = wRes.value;
    } else {
      failed.push("wishlist");
    }

    patch.loadError =
      failed.length > 0
        ? `Could not load ${failed.join(", ")}. Some data may be missing.`
        : null;

    if (llmRes.status === "fulfilled") {
      patch.llmStatus = llmRes.value;
      patch.throttled = isLlmStatusThrottled(llmRes.value);
    }

    setState(patch);
  }

  async function bootstrap(): Promise<void> {
    setState({ booting: true, bootError: null });
    try {
      const user = await port.auth.getSession();
      if (user) {
        setState({ user });
        await loadWorkspaceData();
      } else {
        setState({ user: null });
      }
    } catch (err) {
      setState({
        bootError: getErrorMessage(err, "Unable to reach the server."),
      });
    } finally {
      setState({ booting: false });
    }
  }

  return {
    getState: () => state,
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    bootstrap,
    loadWorkspaceData,
    dismissLoadError() {
      setState({ loadError: null });
    },
    async login(input) {
      const user = await port.auth.login(input);
      setState({ user, bootError: null });
      void loadWorkspaceData();
      return user;
    },
    async register(input) {
      const user = await port.auth.register(input);
      setState({ user, bootError: null });
      void loadWorkspaceData();
      return user;
    },
    async logout() {
      try {
        await port.auth.logout();
      } catch {
        // Clear local session regardless of server failure.
      } finally {
        conditionsPromise = null;
        clearSavedWeatherMode();
        setState({
          user: null,
          loadError: null,
          garments: [],
          outfits: [],
          wishlist: [],
          anchors: [],
          conditions: [],
          styleMeConditions: {},
          resolvedWeather: null,
          llmStatus: null,
          throttled: false,
        });
      }
    },
    async updatePreferences(input) {
      const prevLat = state.user?.default_lat ?? null;
      const prevLon = state.user?.default_lon ?? null;
      const updated = await port.auth.updatePreferences(input);
      const nextLat = updated.default_lat ?? null;
      const nextLon = updated.default_lon ?? null;
      setState(
        prevLat !== nextLat || prevLon !== nextLon
          ? { user: updated, resolvedWeather: null }
          : { user: updated },
      );
      void refreshLlmStatus();
      return updated;
    },
    refreshLlmStatus,
    getByok() {
      return port.settings.getByok();
    },
    async saveByok(input) {
      const cfg = await port.settings.saveByok(input);
      void refreshLlmStatus();
      return cfg;
    },
    async clearByok() {
      await port.settings.clearByok();
      void refreshLlmStatus();
    },
    getImageGen() {
      return port.settings.getImageGen();
    },
    async saveImageGen(input) {
      const cfg = await port.settings.saveImageGen(input);
      void refreshLlmStatus();
      return cfg;
    },
    async clearImageGen() {
      await port.settings.clearImageGen();
      void refreshLlmStatus();
    },
    async toggleGarmentAvailable(garment) {
      const updated = await port.garments.update(garment.id, {
        is_available: !garment.is_available,
      });
      applyGarmentUpdated(updated);
      return updated;
    },
    async updateGarment(id, payload) {
      const updated = await port.garments.update(id, payload);
      applyGarmentUpdated(updated);
      return updated;
    },
    async deleteGarment(id) {
      await port.garments.remove(id);
      setState({
        garments: state.garments.filter((item) => item.id !== id),
        anchors: state.anchors.filter((item) => item.id !== id),
      });
    },
    async refineGarment(id) {
      const res = await port.garments.refineAi(id);
      syncAiStatus(res.ai_status);
      void refreshLlmStatus();
      return res;
    },
    async flattenGarment(id) {
      const updated = await port.garments.flatten(id);
      applyGarmentUpdated(updated);
      return updated;
    },
    async restoreGarmentOriginal(id) {
      const updated = await port.garments.restoreOriginal(id);
      applyGarmentUpdated(updated);
      return updated;
    },
    async createScanFromFile(input) {
      const scan = await port.scans.createFromFile(input);
      syncAiStatus(scan.ai_status);
      return scan;
    },
    async createScanFromUrl(input) {
      const scan = await port.scans.createFromUrl(input);
      syncAiStatus(scan.ai_status);
      return scan;
    },
    async cropScan(scanId, cropBox) {
      const scan = await port.scans.crop(scanId, cropBox);
      syncAiStatus(scan.ai_status);
      return scan;
    },
    flattenScan(scanId) {
      return port.scans.flatten(scanId);
    },
    restoreScanOriginal(scanId) {
      return port.scans.restoreOriginal(scanId);
    },
    async refineScan(scanId) {
      const scan = await port.scans.refineAi(scanId);
      syncAiStatus(scan.ai_status);
      void refreshLlmStatus();
      return scan;
    },
    async commitScan(scanId, payload) {
      const committed = await port.scans.commit(scanId, payload);
      setState({ garments: prependUnique(state.garments, committed) });
      return committed;
    },
    addAnchor(garment) {
      if (state.anchors.some((item) => item.id === garment.id)) return;
      setState({ anchors: [...state.anchors, garment] });
    },
    removeAnchor(id) {
      setState({ anchors: state.anchors.filter((item) => item.id !== id) });
    },
    clearAnchors() {
      setState({ anchors: [] });
    },
    ensureConditions() {
      if (state.conditions.length > 0) {
        return Promise.resolve(state.conditions);
      }
      if (conditionsPromise) {
        return conditionsPromise;
      }
      conditionsPromise = port.outfits
        .listConditions()
        .then((list) => {
          setState(
            Object.keys(state.styleMeConditions).length === 0
              ? {
                  conditions: list,
                  styleMeConditions: buildDefaultStyleMeConditions(list),
                }
              : { conditions: list },
          );
          return list;
        })
        .finally(() => {
          conditionsPromise = null;
        });
      return conditionsPromise;
    },
    setStyleMeConditions(next) {
      const mode = next.weather?.mode;
      if (mode === "preset" || mode === "live") {
        saveWeatherMode(mode);
      }
      setState({ styleMeConditions: next });
    },
    async parsePrompt(prompt) {
      const res = await port.outfits.parsePrompt(prompt);
      syncAiStatus(res.ai_status);
      return res;
    },
    async generateOutfits(input) {
      const res = await port.outfits.generate(input);
      syncAiStatus(res.ai_status);
      if (input.conditions.weather?.mode === "live" && res.resolved_weather !== null) {
        setState({ resolvedWeather: res.resolved_weather });
      }
      return res;
    },
    rerollSlot(input) {
      return port.outfits.rerollSlot(input);
    },
    async saveOutfit(input) {
      const saved = await port.outfits.save(input);
      setState({ outfits: prependUnique(state.outfits, saved) });
      return saved;
    },
    async deleteOutfit(id) {
      await port.outfits.removeSaved(id);
      setState({ outfits: state.outfits.filter((item) => item.id !== id) });
    },
    async evaluateBuyOrNot(scanId, input) {
      const res = await port.buyOrNot.evaluate(scanId, input);
      syncAiStatus(res.ai_status);
      return res;
    },
    async saveScanToWishlist(scanId, input) {
      const item = await port.buyOrNot.saveToWishlist(scanId, input);
      setState({ wishlist: prependUnique(state.wishlist, item) });
      return item;
    },
    async promoteScanToCloset(scanId, overrides) {
      const garment = await port.buyOrNot.promoteToCloset(scanId, overrides);
      setState({ garments: prependUnique(state.garments, garment) });
      return garment;
    },
    async deleteWishlistItem(id) {
      await port.buyOrNot.removeWishlist(id);
      setState({ wishlist: state.wishlist.filter((item) => item.id !== id) });
    },
  };
}
