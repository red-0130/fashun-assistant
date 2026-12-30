import type {
  BYOKConfig,
  BuyOrNotVerdict,
  ConditionUISchema,
  CropBox,
  Garment,
  GarmentRefineResponse,
  GenerateOutfitsResponse,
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
  type SaveOutfitInput,
  type SaveWishlistInput,
  type UpdatePreferencesInput,
} from "../api/port";
import type { GarmentAttributePayload } from "../utils/garmentDraft";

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
  toggleGarmentAvailable(garment: Garment): Promise<Garment>;
  updateGarment(id: string, payload: GarmentAttributePayload): Promise<Garment>;
  deleteGarment(id: string): Promise<void>;
  refineGarment(id: string): Promise<GarmentRefineResponse>;
  createScanFromFile(input: CreateScanFromFileInput): Promise<StagedScan>;
  createScanFromUrl(input: CreateScanFromUrlInput): Promise<StagedScan>;
  cropScan(scanId: string, cropBox: CropBox): Promise<StagedScan>;
  refineScan(scanId: string): Promise<StagedScan>;
  commitScan(scanId: string, payload: GarmentAttributePayload): Promise<Garment>;
  addAnchor(garment: Garment): void;
  removeAnchor(id: string): void;
  clearAnchors(): void;
  ensureConditions(): Promise<ConditionUISchema[]>;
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
        setState({
          user: null,
          loadError: null,
          garments: [],
          outfits: [],
          wishlist: [],
          anchors: [],
          conditions: [],
          llmStatus: null,
          throttled: false,
        });
      }
    },
    async updatePreferences(input) {
      const updated = await port.auth.updatePreferences(input);
      setState({ user: updated });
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
          setState({ conditions: list });
          return list;
        })
        .finally(() => {
          conditionsPromise = null;
        });
      return conditionsPromise;
    },
    async parsePrompt(prompt) {
      const res = await port.outfits.parsePrompt(prompt);
      syncAiStatus(res.ai_status);
      return res;
    },
    async generateOutfits(input) {
      const res = await port.outfits.generate(input);
      syncAiStatus(res.ai_status);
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
