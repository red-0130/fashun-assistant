import type {
  BYOKConfig,
  BuyOrNotVerdict,
  ConditionUISchema,
  Garment,
  GenerateOutfitsResponse,
  ImageGenConfig,
  LLMStatus,
  RerollSlotResponse,
  SavedOutfit,
  StagedScan,
  User,
  WishlistItem,
} from "./client";
import type { BackendPort } from "./port";
import type { GarmentAttributePayload } from "../utils/garmentDraft";

export interface InMemoryPortSeed {
  user?: User | null;
  garments?: Garment[];
  outfits?: SavedOutfit[];
  wishlist?: WishlistItem[];
  scans?: StagedScan[];
  conditions?: ConditionUISchema[];
  byok?: BYOKConfig | null;
  imageGen?: ImageGenConfig | null;
  llmStatus?: LLMStatus;
  aiStatus?: {
    refineGarment?: string;
    refineScan?: string;
    createScan?: string;
    parsePrompt?: string;
    generateOutfits?: string;
    evaluateBuyOrNot?: string;
  };
  generateResponse?: GenerateOutfitsResponse;
  rerollResponse?: RerollSlotResponse;
  verdictResponse?: BuyOrNotVerdict;
  parsedConditions?: Record<string, unknown>;
}

export interface InMemoryBackendPort extends BackendPort {
  calls: Record<string, number>;
  failNext(key: string, err: unknown): void;
  setLlmStatus(status: LLMStatus): void;
  setAiStatus(
    key: keyof NonNullable<InMemoryPortSeed["aiStatus"]>,
    aiStatus: string,
  ): void;
}

const DEFAULT_LLM_STATUS: LLMStatus = {
  mode: "free_tier",
  provider_active: true,
  rpm_remaining: 10,
  rpd_user_remaining: 20,
  rpd_global_remaining: 100,
  pt_resets_at: "2026-12-30T08:00:00+00:00",
  circuit_open: false,
  byok_configured: false,
  ai_features_enabled: true,
  vision_configured: true,
};

const DEFAULT_VERDICT: BuyOrNotVerdict = {
  verdict: "STRONG_BUY",
  verdict_reason: "Unlocks new outfits with low redundancy.",
  buy_score: 84,
  unlocked_count: 4,
  sample_outfits: [],
  duplicates: [],
  redundancy_score: 0.1,
  gap_bonus: 15,
  gap_bonus_reason: null,
  is_bootstrapping: false,
  pairwise_compatibility: [],
  score_breakdown: {
    unlock_score: 81.18,
    top_quality: 84,
    gap_bonus: 15,
    duplicate_penalty: 0,
    redundancy_score: 0.1,
  },
  stylist_note: null,
  ai_status: "disabled",
};

function makeGarmentFromPayload(
  id: string,
  userId: string,
  payload: GarmentAttributePayload,
  scan?: StagedScan,
  currency = "CAD",
): Garment {
  const now = "2026-12-30T00:00:00Z";
  return {
    id,
    user_id: userId,
    name: payload.name,
    brand: payload.brand,
    slot: payload.slot,
    category: payload.category,
    colors_json: payload.colors,
    primary_l: 0.5,
    primary_c: 0.05,
    primary_h: 200,
    primary_is_neutral: true,
    pattern: payload.pattern,
    formality: payload.formality,
    warmth_weight: payload.warmth_weight,
    weather_traits_json: payload.weather_traits,
    seasons_json: payload.seasons,
    purchase_price_cents: payload.purchase_price_cents,
    currency,
    is_available: true,
    status: "active",
    original_image_key: scan?.original_image_key ?? `${userId}/${id}/orig.webp`,
    cutout_image_key: scan?.cutout_image_key ?? `${userId}/${id}/cutout.webp`,
    thumb_image_key: scan?.thumb_image_key ?? `${userId}/${id}/thumb.webp`,
    source_url: scan?.source_url ?? null,
    scan_confidence: scan?.scan_confidence ?? 0.9,
    created_at: now,
    updated_at: now,
  };
}

export function createInMemoryBackendPort(
  seed: InMemoryPortSeed = {},
): InMemoryBackendPort {
  let currentUser: User | null = seed.user ? { ...seed.user } : null;
  let garments: Garment[] = [...(seed.garments ?? [])];
  let outfits: SavedOutfit[] = [...(seed.outfits ?? [])];
  let wishlist: WishlistItem[] = [...(seed.wishlist ?? [])];
  let scans: StagedScan[] = [...(seed.scans ?? [])];
  const conditions: ConditionUISchema[] = [...(seed.conditions ?? [])];
  let byok: BYOKConfig | null = seed.byok ? { ...seed.byok } : null;
  let imageGen: ImageGenConfig | null = seed.imageGen ? { ...seed.imageGen } : null;
  let llmStatus: LLMStatus = { ...(seed.llmStatus ?? DEFAULT_LLM_STATUS) };
  const aiStatuses: NonNullable<InMemoryPortSeed["aiStatus"]> = {
    ...seed.aiStatus,
  };

  let seq = 1;
  const nextId = (prefix: string) => `${prefix}-${seq++}`;
  const calls: Record<string, number> = {};
  const failures = new Map<string, unknown>();

  function record(key: string) {
    calls[key] = (calls[key] ?? 0) + 1;
    if (failures.has(key)) {
      const err = failures.get(key);
      failures.delete(key);
      throw err;
    }
  }

  function makeScan(
    mode: "closet_draft" | "buy_or_not",
    sourceType: string,
    sourceUrl: string | null,
  ): StagedScan {
    const id = nextId("scan");
    const userId = currentUser?.id ?? "u-1";
    const created: StagedScan = {
      id,
      user_id: userId,
      mode,
      source_type: sourceType,
      source_url: sourceUrl,
      crop_box_json: null,
      original_image_key: `${userId}/${id}/orig.webp`,
      cutout_image_key: `${userId}/${id}/cutout.webp`,
      thumb_image_key: `${userId}/${id}/thumb.webp`,
      extracted_attributes_json: {},
      scan_confidence: 0.85,
      llm_refined: false,
      buy_not_verdict_json: null,
      expires_at: "2026-12-31T00:00:00Z",
      created_at: "2026-12-30T00:00:00Z",
      ai_status: aiStatuses.createScan ?? "disabled",
    };
    scans = [created, ...scans];
    return created;
  }

  return {
    calls,
    failNext(key, err) {
      failures.set(key, err);
    },
    setLlmStatus(status) {
      llmStatus = { ...status };
    },
    setAiStatus(key, aiStatus) {
      aiStatuses[key] = aiStatus;
    },
    auth: {
      async getSession() {
        record("auth.getSession");
        return currentUser ? { ...currentUser } : null;
      },
      async login(input) {
        record("auth.login");
        currentUser = currentUser
          ? { ...currentUser, email: input.email }
          : {
              id: "u-1",
              email: input.email,
              display_name: input.email.split("@")[0] || "User",
              default_lat: null,
              default_lon: null,
              default_currency: "CAD",
              ai_features_enabled: true,
            };
        return { ...currentUser };
      },
      async register(input) {
        record("auth.register");
        currentUser = {
          id: "u-1",
          email: input.email,
          display_name: input.display_name,
          default_lat: null,
          default_lon: null,
          default_currency: "CAD",
          ai_features_enabled: true,
        };
        return { ...currentUser };
      },
      async updatePreferences(input) {
        record("auth.updatePreferences");
        if (!currentUser) throw new Error("Not authenticated");
        currentUser = { ...currentUser, ...input };
        return { ...currentUser };
      },
      async logout() {
        record("auth.logout");
        currentUser = null;
      },
    },
    garments: {
      async list() {
        record("garments.list");
        return [...garments];
      },
      async update(id, patch) {
        record("garments.update");
        const existing = garments.find((g) => g.id === id);
        if (!existing) throw new Error(`Garment not found: ${id}`);
        const updated: Garment = {
          ...existing,
          ...patch,
          colors_json: patch.colors ?? existing.colors_json,
          weather_traits_json: patch.weather_traits ?? existing.weather_traits_json,
          seasons_json: patch.seasons ?? existing.seasons_json,
          updated_at: "2026-12-30T00:01:00Z",
        };
        garments = garments.map((g) => (g.id === id ? updated : g));
        return updated;
      },
      async remove(id) {
        record("garments.remove");
        garments = garments.filter((g) => g.id !== id);
      },
      async refineAi(id) {
        record("garments.refineAi");
        void id;
        return {
          ai_status: aiStatuses.refineGarment ?? "enhanced",
          attributes: {},
        };
      },
      async flatten(id) {
        record("garments.flatten");
        const existing = garments.find((g) => g.id === id);
        if (!existing) throw new Error(`Garment not found: ${id}`);
        const updated: Garment = {
          ...existing,
          image_flattened: true,
          updated_at: new Date().toISOString(),
        };
        garments = garments.map((g) => (g.id === id ? updated : g));
        return updated;
      },
      async restoreOriginal(id) {
        record("garments.restoreOriginal");
        const existing = garments.find((g) => g.id === id);
        if (!existing) throw new Error(`Garment not found: ${id}`);
        const updated: Garment = {
          ...existing,
          image_flattened: false,
          updated_at: new Date().toISOString(),
        };
        garments = garments.map((g) => (g.id === id ? updated : g));
        return updated;
      },
    },
    scans: {
      async createFromFile(input) {
        record("scans.createFromFile");
        return makeScan(input.mode, input.sourceType, null);
      },
      async createFromUrl(input) {
        record("scans.createFromUrl");
        return makeScan(input.mode, "url", input.sourceUrl);
      },
      async crop(scanId, cropBox) {
        record("scans.crop");
        const existing = scans.find((s) => s.id === scanId);
        if (!existing) throw new Error(`Scan not found: ${scanId}`);
        const updated: StagedScan = {
          ...existing,
          crop_box_json: cropBox,
          image_flattened: false,
        };
        scans = scans.map((s) => (s.id === scanId ? updated : s));
        return updated;
      },
      async refineAi(scanId) {
        record("scans.refineAi");
        const existing = scans.find((s) => s.id === scanId);
        if (!existing) throw new Error(`Scan not found: ${scanId}`);
        const aiStatus = aiStatuses.refineScan ?? "enhanced";
        const updated: StagedScan = {
          ...existing,
          llm_refined: aiStatus === "enhanced",
          ai_status: aiStatus,
        };
        scans = scans.map((s) => (s.id === scanId ? updated : s));
        return updated;
      },
      async flatten(scanId) {
        record("scans.flatten");
        const existing = scans.find((s) => s.id === scanId);
        if (!existing) throw new Error(`Scan not found: ${scanId}`);
        const updated: StagedScan = { ...existing, image_flattened: true };
        scans = scans.map((s) => (s.id === scanId ? updated : s));
        return updated;
      },
      async restoreOriginal(scanId) {
        record("scans.restoreOriginal");
        const existing = scans.find((s) => s.id === scanId);
        if (!existing) throw new Error(`Scan not found: ${scanId}`);
        const updated: StagedScan = { ...existing, image_flattened: false };
        scans = scans.map((s) => (s.id === scanId ? updated : s));
        return updated;
      },
      async commit(scanId, payload) {
        record("scans.commit");
        const scan = scans.find((s) => s.id === scanId);
        const committed = makeGarmentFromPayload(
          nextId("g"),
          currentUser?.id ?? "u-1",
          payload,
          scan,
          currentUser?.default_currency ?? "CAD",
        );
        garments = [committed, ...garments];
        scans = scans.filter((s) => s.id !== scanId);
        return committed;
      },
    },
    outfits: {
      async listConditions() {
        record("outfits.listConditions");
        return [...conditions];
      },
      async parsePrompt(prompt) {
        record("outfits.parsePrompt");
        void prompt;
        return {
          conditions: seed.parsedConditions ?? {},
          ai_status: aiStatuses.parsePrompt ?? "enhanced",
        };
      },
      async generate(input) {
        record("outfits.generate");
        void input;
        const base = seed.generateResponse ?? {
          outfits: [],
          closet_gaps: [],
          resolved_weather: null,
          stylist_note: null,
          ai_status: "disabled",
        };
        return {
          ...base,
          ai_status: aiStatuses.generateOutfits ?? base.ai_status,
        };
      },
      async rerollSlot(input) {
        record("outfits.rerollSlot");
        return (
          seed.rerollResponse ?? {
            target_slot: input.target_slot,
            alternatives: [],
          }
        );
      },
      async listSaved() {
        record("outfits.listSaved");
        return [...outfits];
      },
      async save(input) {
        record("outfits.save");
        const items = Object.entries(input.garment_ids_by_slot)
          .map(([slot, garmentId], idx) => {
            const garment = garments.find((g) => g.id === garmentId);
            if (!garment) return null;
            return { garment_id: garmentId, slot, layer_order: idx, garment };
          })
          .filter((x): x is NonNullable<typeof x> => x !== null);
        const saved: SavedOutfit = {
          id: nextId("o"),
          user_id: currentUser?.id ?? "u-1",
          name: input.name,
          conditions_snapshot_json: input.conditions_snapshot,
          total_score: input.total_score,
          score_breakdown_json: input.score_breakdown,
          stylist_note: input.stylist_note,
          is_favorite: input.is_favorite,
          items,
          created_at: "2026-12-30T00:00:00Z",
        };
        outfits = [saved, ...outfits];
        return saved;
      },
      async removeSaved(id) {
        record("outfits.removeSaved");
        outfits = outfits.filter((o) => o.id !== id);
      },
    },
    buyOrNot: {
      async evaluate(scanId, input) {
        record("buyOrNot.evaluate");
        void scanId;
        void input;
        const base = seed.verdictResponse ?? DEFAULT_VERDICT;
        return {
          ...base,
          ai_status: aiStatuses.evaluateBuyOrNot ?? base.ai_status,
        };
      },
      async listWishlist() {
        record("buyOrNot.listWishlist");
        return [...wishlist];
      },
      async saveToWishlist(scanId, input) {
        record("buyOrNot.saveToWishlist");
        const scan = scans.find((s) => s.id === scanId);
        const item: WishlistItem = {
          id: nextId("w"),
          user_id: currentUser?.id ?? "u-1",
          name: input.name,
          slot: input.attribute_overrides.slot,
          category: input.attribute_overrides.category,
          colors_json: input.attribute_overrides.colors,
          attributes_json: { ...input.attribute_overrides },
          cutout_image_key: scan?.cutout_image_key ?? `u-1/${scanId}/cutout.webp`,
          thumb_image_key: scan?.thumb_image_key ?? `u-1/${scanId}/thumb.webp`,
          source_url: scan?.source_url ?? null,
          price_cents: input.price_cents ?? null,
          currency: currentUser?.default_currency ?? "CAD",
          verdict_snapshot_json: seed.verdictResponse ?? DEFAULT_VERDICT,
          notes: null,
          created_at: "2026-12-30T00:00:00Z",
        };
        wishlist = [item, ...wishlist];
        return item;
      },
      async promoteToCloset(scanId, overrides) {
        record("buyOrNot.promoteToCloset");
        const scan = scans.find((s) => s.id === scanId);
        const promoted = makeGarmentFromPayload(
          nextId("g"),
          currentUser?.id ?? "u-1",
          overrides,
          scan,
          currentUser?.default_currency ?? "CAD",
        );
        garments = [promoted, ...garments];
        scans = scans.filter((s) => s.id !== scanId);
        return promoted;
      },
      async removeWishlist(id) {
        record("buyOrNot.removeWishlist");
        wishlist = wishlist.filter((w) => w.id !== id);
      },
    },
    settings: {
      async getLlmStatus() {
        record("settings.getLlmStatus");
        return { ...llmStatus };
      },
      async getByok() {
        record("settings.getByok");
        return byok ? { ...byok } : null;
      },
      async saveByok(input) {
        record("settings.saveByok");
        const hasKey = Boolean(input.api_key?.trim()) || Boolean(byok?.has_api_key);
        byok = {
          is_enabled: input.is_enabled,
          base_url: input.base_url,
          model_name: input.model_name,
          vision_enabled: input.vision_enabled,
          has_api_key: hasKey,
        };
        llmStatus = {
          ...llmStatus,
          byok_configured: byok.is_enabled && byok.has_api_key,
          vision_configured: byok.is_enabled ? byok.vision_enabled : llmStatus.vision_configured,
        };
        return { ...byok };
      },
      async clearByok() {
        record("settings.clearByok");
        byok = null;
        llmStatus = { ...llmStatus, byok_configured: false };
      },
      async getImageGen() {
        record("settings.getImageGen");
        return imageGen ? { ...imageGen } : null;
      },
      async saveImageGen(input) {
        record("settings.saveImageGen");
        const hasKey = Boolean(input.api_key?.trim()) || Boolean(imageGen?.has_api_key);
        imageGen = {
          is_enabled: input.is_enabled,
          base_url: input.base_url,
          model_name: input.model_name,
          has_api_key: hasKey,
        };
        llmStatus = {
          ...llmStatus,
          image_gen_configured: imageGen.is_enabled && imageGen.has_api_key,
        };
        return { ...imageGen };
      },
      async clearImageGen() {
        record("settings.clearImageGen");
        imageGen = null;
        llmStatus = { ...llmStatus, image_gen_configured: false };
      },
    },
  };
}
