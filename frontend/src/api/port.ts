import {
  ApiError,
  apiFetch,
  type BYOKConfig,
  type BuyOrNotVerdict,
  type ConditionUISchema,
  type CropBox,
  type Garment,
  type GarmentRefineResponse,
  type GenerateOutfitsResponse,
  type ImageGenConfig,
  type LLMStatus,
  type RerollSlotResponse,
  type SavedOutfit,
  type StagedScan,
  type User,
  type WishlistItem,
} from "./client";
import type { GarmentAttributePayload } from "../utils/garmentDraft";

export type ScanMode = "closet_draft" | "buy_or_not";

export interface LoginInput {
  email: string;
  password: string;
}

export interface RegisterInput {
  email: string;
  password: string;
  display_name: string;
}

export interface UpdatePreferencesInput {
  default_lat: number | null;
  default_lon: number | null;
  default_currency: string;
  ai_features_enabled: boolean;
}

export type GarmentUpdateInput = Partial<GarmentAttributePayload> & {
  is_available?: boolean;
};

export interface CreateScanFromFileInput {
  file: Blob;
  mode: ScanMode;
  sourceType: "camera" | "upload";
}

export interface CreateScanFromUrlInput {
  sourceUrl: string;
  mode: ScanMode;
}

export interface ParsePromptResponse {
  conditions: Record<string, unknown>;
  ai_status: string;
}

export interface GenerateOutfitsInput {
  anchor_garment_ids: string[];
  conditions: Record<string, Record<string, unknown>>;
  limit: number;
  include_ai_note: boolean;
}

export interface RerollSlotInput {
  current_items_by_slot: Record<string, string>;
  target_slot: string;
  conditions: Record<string, Record<string, unknown>>;
  limit: number;
}

export interface SaveOutfitInput {
  name: string;
  garment_ids_by_slot: Record<string, string>;
  conditions_snapshot: Record<string, Record<string, unknown>>;
  total_score: number;
  score_breakdown: Record<string, Record<string, unknown>>;
  stylist_note: string | null;
  is_favorite: boolean;
}

export interface EvaluateBuyOrNotInput {
  attribute_overrides: GarmentAttributePayload;
  include_ai_note: boolean;
}

export interface SaveWishlistInput {
  name: string;
  price_cents?: number;
  attribute_overrides: GarmentAttributePayload;
}

export interface SaveByokInput {
  is_enabled: boolean;
  base_url: string;
  model_name: string;
  vision_enabled: boolean;
  api_key?: string;
}

export interface SaveImageGenInput {
  is_enabled: boolean;
  base_url: string;
  model_name: string;
  api_key?: string;
}

interface AuthResponse {
  user: User;
  access_token: string;
}

interface PaginatedOutfits {
  items: SavedOutfit[];
  total: number;
  limit: number;
  offset: number;
}

export interface BackendPort {
  auth: {
    getSession(): Promise<User | null>;
    login(input: LoginInput): Promise<User>;
    register(input: RegisterInput): Promise<User>;
    updatePreferences(input: UpdatePreferencesInput): Promise<User>;
    logout(): Promise<void>;
  };
  garments: {
    list(): Promise<Garment[]>;
    update(id: string, patch: GarmentUpdateInput): Promise<Garment>;
    remove(id: string): Promise<void>;
    refineAi(id: string): Promise<GarmentRefineResponse>;
    flatten(id: string): Promise<Garment>;
    restoreOriginal(id: string): Promise<Garment>;
  };
  scans: {
    createFromFile(input: CreateScanFromFileInput): Promise<StagedScan>;
    createFromUrl(input: CreateScanFromUrlInput): Promise<StagedScan>;
    crop(scanId: string, cropBox: CropBox): Promise<StagedScan>;
    refineAi(scanId: string): Promise<StagedScan>;
    flatten(scanId: string): Promise<StagedScan>;
    restoreOriginal(scanId: string): Promise<StagedScan>;
    commit(scanId: string, payload: GarmentAttributePayload): Promise<Garment>;
  };
  outfits: {
    listConditions(): Promise<ConditionUISchema[]>;
    parsePrompt(prompt: string): Promise<ParsePromptResponse>;
    generate(input: GenerateOutfitsInput): Promise<GenerateOutfitsResponse>;
    rerollSlot(input: RerollSlotInput): Promise<RerollSlotResponse>;
    listSaved(): Promise<SavedOutfit[]>;
    save(input: SaveOutfitInput): Promise<SavedOutfit>;
    removeSaved(id: string): Promise<void>;
  };
  buyOrNot: {
    evaluate(scanId: string, input: EvaluateBuyOrNotInput): Promise<BuyOrNotVerdict>;
    listWishlist(): Promise<WishlistItem[]>;
    saveToWishlist(scanId: string, input: SaveWishlistInput): Promise<WishlistItem>;
    promoteToCloset(scanId: string, overrides: GarmentAttributePayload): Promise<Garment>;
    removeWishlist(id: string): Promise<void>;
  };
  settings: {
    getLlmStatus(): Promise<LLMStatus>;
    getByok(): Promise<BYOKConfig | null>;
    saveByok(input: SaveByokInput): Promise<BYOKConfig>;
    clearByok(): Promise<void>;
    getImageGen(): Promise<ImageGenConfig | null>;
    saveImageGen(input: SaveImageGenInput): Promise<ImageGenConfig>;
    clearImageGen(): Promise<void>;
  };
}

export function getErrorMessage(err: unknown, fallback: string): string {
  return err instanceof ApiError ? err.detail : fallback;
}

export function isUrlFetchBlockedError(err: unknown): boolean {
  return (
    err instanceof ApiError &&
    (err.code === "URL_FETCH_BLOCKED" || err.status === 422)
  );
}

export function isAiStatusThrottled(aiStatus?: string | null): boolean {
  return aiStatus === "throttled" || aiStatus === "degraded";
}

export function isLlmStatusThrottled(status: LLMStatus | null): boolean {
  return (
    status != null &&
    !status.byok_configured &&
    status.mode !== "off" &&
    (status.circuit_open ||
      status.rpd_user_remaining <= 0 ||
      status.rpd_global_remaining <= 0)
  );
}

function fileExtensionForMime(mime: string): string {
  if (mime === "image/png") return "png";
  if (mime === "image/webp") return "webp";
  return "jpg";
}

export function createHttpBackendPort(): BackendPort {
  return {
    auth: {
      async getSession() {
        try {
          return await apiFetch<User>("/api/v1/auth/me");
        } catch (err) {
          if (err instanceof ApiError && err.status === 401) {
            return null;
          }
          throw err;
        }
      },
      async login(input) {
        const res = await apiFetch<AuthResponse>("/api/v1/auth/login", {
          method: "POST",
          body: JSON.stringify(input),
        });
        return res.user;
      },
      async register(input) {
        const res = await apiFetch<AuthResponse>("/api/v1/auth/register", {
          method: "POST",
          body: JSON.stringify(input),
        });
        return res.user;
      },
      updatePreferences(input) {
        return apiFetch<User>("/api/v1/auth/me", {
          method: "PATCH",
          body: JSON.stringify(input),
        });
      },
      logout() {
        return apiFetch<void>("/api/v1/auth/logout", { method: "POST" });
      },
    },
    garments: {
      list() {
        return apiFetch<Garment[]>("/api/v1/garments");
      },
      update(id, patch) {
        return apiFetch<Garment>(`/api/v1/garments/${id}`, {
          method: "PATCH",
          body: JSON.stringify(patch),
        });
      },
      remove(id) {
        return apiFetch<void>(`/api/v1/garments/${id}`, { method: "DELETE" });
      },
      refineAi(id) {
        return apiFetch<GarmentRefineResponse>(`/api/v1/garments/${id}/refine-ai`, {
          method: "POST",
        });
      },
      flatten(id) {
        return apiFetch<Garment>(`/api/v1/garments/${id}/flatten`, {
          method: "POST",
        });
      },
      restoreOriginal(id) {
        return apiFetch<Garment>(`/api/v1/garments/${id}/restore-original`, {
          method: "POST",
        });
      },
    },
    scans: {
      createFromFile({ file, mode, sourceType }) {
        const form = new FormData();
        form.append("file", file, `scan.${fileExtensionForMime(file.type)}`);
        form.append("mode", mode);
        form.append("source_type", sourceType);
        return apiFetch<StagedScan>("/api/v1/scans", {
          method: "POST",
          body: form,
        });
      },
      createFromUrl({ sourceUrl, mode }) {
        const form = new FormData();
        form.append("source_url", sourceUrl);
        form.append("mode", mode);
        form.append("source_type", "url");
        return apiFetch<StagedScan>("/api/v1/scans", {
          method: "POST",
          body: form,
        });
      },
      crop(scanId, cropBox) {
        return apiFetch<StagedScan>(`/api/v1/scans/${scanId}/crop`, {
          method: "PATCH",
          body: JSON.stringify({ crop_box: cropBox }),
        });
      },
      refineAi(scanId) {
        return apiFetch<StagedScan>(`/api/v1/scans/${scanId}/refine-ai`, {
          method: "POST",
        });
      },
      flatten(scanId) {
        return apiFetch<StagedScan>(`/api/v1/scans/${scanId}/flatten`, {
          method: "POST",
        });
      },
      restoreOriginal(scanId) {
        return apiFetch<StagedScan>(`/api/v1/scans/${scanId}/restore-original`, {
          method: "POST",
        });
      },
      commit(scanId, payload) {
        return apiFetch<Garment>(`/api/v1/scans/${scanId}/commit`, {
          method: "POST",
          body: JSON.stringify(payload),
        });
      },
    },
    outfits: {
      listConditions() {
        return apiFetch<ConditionUISchema[]>("/api/v1/conditions");
      },
      parsePrompt(prompt) {
        return apiFetch<ParsePromptResponse>("/api/v1/conditions/parse-prompt", {
          method: "POST",
          body: JSON.stringify({ prompt }),
        });
      },
      generate(input) {
        return apiFetch<GenerateOutfitsResponse>("/api/v1/outfits/generate", {
          method: "POST",
          body: JSON.stringify(input),
        });
      },
      rerollSlot(input) {
        return apiFetch<RerollSlotResponse>("/api/v1/outfits/reroll-slot", {
          method: "POST",
          body: JSON.stringify(input),
        });
      },
      async listSaved() {
        const res = await apiFetch<PaginatedOutfits>("/api/v1/outfits");
        return res.items;
      },
      save(input) {
        return apiFetch<SavedOutfit>("/api/v1/outfits", {
          method: "POST",
          body: JSON.stringify(input),
        });
      },
      removeSaved(id) {
        return apiFetch<void>(`/api/v1/outfits/${id}`, { method: "DELETE" });
      },
    },
    buyOrNot: {
      evaluate(scanId, input) {
        return apiFetch<BuyOrNotVerdict>(`/api/v1/buy-or-not/${scanId}/evaluate`, {
          method: "POST",
          body: JSON.stringify(input),
        });
      },
      listWishlist() {
        return apiFetch<WishlistItem[]>("/api/v1/wishlist");
      },
      saveToWishlist(scanId, input) {
        return apiFetch<WishlistItem>(`/api/v1/buy-or-not/${scanId}/wishlist`, {
          method: "POST",
          body: JSON.stringify(input),
        });
      },
      promoteToCloset(scanId, overrides) {
        return apiFetch<Garment>(`/api/v1/buy-or-not/${scanId}/promote`, {
          method: "POST",
          body: JSON.stringify(overrides),
        });
      },
      removeWishlist(id) {
        return apiFetch<void>(`/api/v1/wishlist/${id}`, { method: "DELETE" });
      },
    },
    settings: {
      getLlmStatus() {
        return apiFetch<LLMStatus>("/api/v1/settings/llm-status");
      },
      async getByok() {
        try {
          return await apiFetch<BYOKConfig>("/api/v1/settings/byok");
        } catch (err) {
          if (err instanceof ApiError && err.status === 404) {
            return null;
          }
          throw err;
        }
      },
      saveByok(input) {
        const payload: Record<string, unknown> = {
          is_enabled: input.is_enabled,
          base_url: input.base_url,
          model_name: input.model_name,
          vision_enabled: input.vision_enabled,
        };
        if (input.api_key && input.api_key.trim()) {
          payload.api_key = input.api_key.trim();
        }
        return apiFetch<BYOKConfig>("/api/v1/settings/byok", {
          method: "PUT",
          body: JSON.stringify(payload),
        });
      },
      clearByok() {
        return apiFetch<void>("/api/v1/settings/byok", { method: "DELETE" });
      },
      async getImageGen() {
        try {
          return await apiFetch<ImageGenConfig>("/api/v1/settings/image-gen");
        } catch (err) {
          if (err instanceof ApiError && err.status === 404) {
            return null;
          }
          throw err;
        }
      },
      saveImageGen(input) {
        const payload: Record<string, unknown> = {
          is_enabled: input.is_enabled,
          base_url: input.base_url,
          model_name: input.model_name,
        };
        if (input.api_key && input.api_key.trim()) {
          payload.api_key = input.api_key.trim();
        }
        return apiFetch<ImageGenConfig>("/api/v1/settings/image-gen", {
          method: "PUT",
          body: JSON.stringify(payload),
        });
      },
      clearImageGen() {
        return apiFetch<void>("/api/v1/settings/image-gen", { method: "DELETE" });
      },
    },
  };
}
