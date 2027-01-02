import { describe, expect, test } from "bun:test";
import type {
  ConditionUISchema,
  Garment,
  LLMStatus,
  SavedOutfit,
  User,
} from "../api/client";
import { createInMemoryBackendPort } from "../api/memoryPort";
import type { GarmentAttributePayload } from "../utils/garmentDraft";
import { createWardrobeWorkspace } from "./wardrobeWorkspace";

const SAMPLE_USER: User = {
  id: "u-1",
  email: "alex@example.com",
  display_name: "Alex Morgan",
  default_lat: 37.7749,
  default_lon: -122.4194,
  default_currency: "CAD",
  ai_features_enabled: true,
};

const SAMPLE_GARMENT: Garment = {
  id: "g-1",
  user_id: "u-1",
  name: "Navy Knit",
  brand: "Northloom",
  slot: "mid_layer",
  category: "crewneck_sweater",
  colors_json: [{ hex: "#1f2e46", ratio: 1, family: "navy", is_neutral: true }],
  primary_l: 0.3,
  primary_c: 0.05,
  primary_h: 255,
  primary_is_neutral: true,
  pattern: "solid",
  formality: 3,
  warmth_weight: 4,
  weather_traits_json: ["breathable"],
  seasons_json: ["autumn", "winter"],
  purchase_price_cents: 12000,
  currency: "CAD",
  is_available: true,
  status: "active",
  original_image_key: "u-1/g-1/orig.webp",
  cutout_image_key: "u-1/g-1/cutout.webp",
  thumb_image_key: "u-1/g-1/thumb.webp",
  source_url: null,
  scan_confidence: 0.91,
  created_at: "2026-12-01T00:00:00Z",
  updated_at: "2026-12-01T00:00:00Z",
};

const SAMPLE_OUTFIT: SavedOutfit = {
  id: "o-1",
  user_id: "u-1",
  name: "Autumn Look",
  conditions_snapshot_json: {},
  total_score: 88,
  score_breakdown_json: {},
  stylist_note: null,
  is_favorite: true,
  items: [
    {
      garment_id: SAMPLE_GARMENT.id,
      slot: SAMPLE_GARMENT.slot,
      layer_order: 1,
      garment: SAMPLE_GARMENT,
    },
  ],
  created_at: "2026-12-02T00:00:00Z",
};

const SAMPLE_PAYLOAD: GarmentAttributePayload = {
  name: "Olive Field Jacket",
  brand: "Fieldcraft",
  slot: "outerwear",
  category: "rain_shell",
  colors: [{ hex: "#4a5340", ratio: 1 }],
  pattern: "solid",
  formality: 2,
  warmth_weight: 3,
  weather_traits: ["water_resistant"],
  seasons: ["spring", "autumn"],
  purchase_price_cents: 18500,
};

const SAMPLE_CONDITION: ConditionUISchema = {
  condition_id: "weather",
  title: "Weather",
  icon: "sunny",
  json_schema: { type: "object", properties: {} },
  default_value: { mode: "preset", temp_c: 18, precip: "none", windy: false },
};

const HEALTHY_LLM: LLMStatus = {
  mode: "free_tier",
  provider_active: true,
  rpm_remaining: 5,
  rpd_user_remaining: 15,
  rpd_global_remaining: 100,
  pt_resets_at: "2026-12-30T08:00:00+00:00",
  circuit_open: false,
  byok_configured: false,
  ai_features_enabled: true,
  vision_configured: true,
};

describe("WardrobeWorkspace auth and load errors", () => {
  test("bootstrap handles unauthenticated session and network error", async () => {
    const anonPort = createInMemoryBackendPort();
    const anonWs = createWardrobeWorkspace(anonPort);
    await anonWs.bootstrap();
    expect(anonWs.getState().user).toBeNull();
    expect(anonWs.getState().bootError).toBeNull();
    expect(anonWs.getState().booting).toBe(false);

    const failPort = createInMemoryBackendPort();
    failPort.failNext("auth.getSession", new Error("network down"));
    const failWs = createWardrobeWorkspace(failPort);
    await failWs.bootstrap();
    expect(failWs.getState().bootError).toBe("Unable to reach the server.");
    expect(failWs.getState().booting).toBe(false);
  });

  test("login loads data and logout clears workspace state", async () => {
    const port = createInMemoryBackendPort({
      garments: [SAMPLE_GARMENT],
      outfits: [SAMPLE_OUTFIT],
      conditions: [SAMPLE_CONDITION],
      llmStatus: HEALTHY_LLM,
    });
    const ws = createWardrobeWorkspace(port);

    await ws.login({ email: "alex@example.com", password: "secret" });
    await ws.ensureConditions();
    await ws.loadWorkspaceData();

    expect(ws.getState().user?.email).toBe("alex@example.com");
    expect(ws.getState().garments).toHaveLength(1);
    expect(ws.getState().outfits).toHaveLength(1);
    expect(ws.getState().conditions).toHaveLength(1);
    expect(ws.getState().llmStatus).not.toBeNull();

    port.failNext("auth.logout", new Error("server blip"));
    await ws.logout();
    expect(ws.getState().user).toBeNull();
    expect(ws.getState().garments).toEqual([]);
    expect(ws.getState().outfits).toEqual([]);
    expect(ws.getState().conditions).toEqual([]);
    expect(ws.getState().llmStatus).toBeNull();
    expect(ws.getState().throttled).toBe(false);
  });

  test("partial load failure preserves healthy collections and surfaces loadError", async () => {
    const port = createInMemoryBackendPort({
      user: SAMPLE_USER,
      garments: [SAMPLE_GARMENT],
      outfits: [SAMPLE_OUTFIT],
    });
    port.failNext("outfits.listSaved", new Error("500"));
    port.failNext("buyOrNot.listWishlist", new Error("500"));

    const ws = createWardrobeWorkspace(port);
    await ws.bootstrap();

    expect(ws.getState().garments).toHaveLength(1);
    expect(ws.getState().loadError).toContain("outfits");
    expect(ws.getState().loadError).toContain("wishlist");

    await ws.loadWorkspaceData();
    expect(ws.getState().loadError).toBeNull();
    expect(ws.getState().outfits).toHaveLength(1);
  });

  test("llmStatus load failure is non-fatal", async () => {
    const port = createInMemoryBackendPort({
      user: SAMPLE_USER,
      garments: [SAMPLE_GARMENT],
    });
    port.failNext("settings.getLlmStatus", new Error("offline"));

    const ws = createWardrobeWorkspace(port);
    await ws.bootstrap();

    expect(ws.getState().garments).toHaveLength(1);
    expect(ws.getState().loadError).toBeNull();
    expect(ws.getState().llmStatus).toBeNull();
  });
});

describe("WardrobeWorkspace mutations and workflows", () => {
  test("updateGarment and toggleGarmentAvailable sync garments, anchors, and outfits", async () => {
    const port = createInMemoryBackendPort({
      user: SAMPLE_USER,
      garments: [SAMPLE_GARMENT],
      outfits: [SAMPLE_OUTFIT],
    });
    const ws = createWardrobeWorkspace(port);
    await ws.bootstrap();
    ws.addAnchor(SAMPLE_GARMENT);

    const toggled = await ws.toggleGarmentAvailable(SAMPLE_GARMENT);
    expect(toggled.is_available).toBe(false);
    expect(ws.getState().garments[0].is_available).toBe(false);
    expect(ws.getState().anchors[0].is_available).toBe(false);
    expect(ws.getState().outfits[0].items[0].garment.is_available).toBe(false);

    await ws.updateGarment(SAMPLE_GARMENT.id, {
      ...SAMPLE_PAYLOAD,
      name: "Renamed Knit",
    });
    expect(ws.getState().garments[0].name).toBe("Renamed Knit");
    expect(ws.getState().anchors[0].name).toBe("Renamed Knit");
    expect(ws.getState().outfits[0].items[0].garment.name).toBe("Renamed Knit");

    await ws.deleteGarment(SAMPLE_GARMENT.id);
    expect(ws.getState().garments).toHaveLength(0);
    expect(ws.getState().anchors).toHaveLength(0);
  });

  test("scan -> crop -> commit adds garment; buy-or-not wishlist & promote update collections", async () => {
    const port = createInMemoryBackendPort({ user: SAMPLE_USER });
    const ws = createWardrobeWorkspace(port);
    await ws.bootstrap();

    const scan = await ws.createScanFromFile({
      file: new Blob(["x"], { type: "image/jpeg" }),
      mode: "closet_draft",
      sourceType: "upload",
    });
    const cropped = await ws.cropScan(scan.id, { x: 0.1, y: 0.1, w: 0.8, h: 0.8 });
    expect(cropped.crop_box_json).toEqual({ x: 0.1, y: 0.1, w: 0.8, h: 0.8 });
    const committed = await ws.commitScan(scan.id, SAMPLE_PAYLOAD);
    expect(ws.getState().garments.map((g) => g.id)).toContain(committed.id);

    const bnScan = await ws.createScanFromUrl({
      sourceUrl: "https://example.com/jacket",
      mode: "buy_or_not",
    });
    await ws.evaluateBuyOrNot(bnScan.id, {
      attribute_overrides: SAMPLE_PAYLOAD,
      include_ai_note: true,
    });
    const wish = await ws.saveScanToWishlist(bnScan.id, {
      name: SAMPLE_PAYLOAD.name,
      price_cents: SAMPLE_PAYLOAD.purchase_price_cents ?? undefined,
      attribute_overrides: SAMPLE_PAYLOAD,
    });
    expect(ws.getState().wishlist.map((w) => w.id)).toContain(wish.id);

    const promoted = await ws.promoteScanToCloset(bnScan.id, SAMPLE_PAYLOAD);
    expect(ws.getState().garments.map((g) => g.id)).toContain(promoted.id);
  });

  test("ensureConditions caches schemas across concurrent and repeat calls", async () => {
    const port = createInMemoryBackendPort({
      user: SAMPLE_USER,
      conditions: [SAMPLE_CONDITION],
    });
    const ws = createWardrobeWorkspace(port);

    const [a, b] = await Promise.all([ws.ensureConditions(), ws.ensureConditions()]);
    const c = await ws.ensureConditions();
    expect(a).toHaveLength(1);
    expect(b).toHaveLength(1);
    expect(c).toHaveLength(1);
    expect(port.calls["outfits.listConditions"]).toBe(1);
  });

  test("ensureConditions seeds styleMeConditions once and preserves user weather mode", async () => {
    const port = createInMemoryBackendPort({
      user: SAMPLE_USER,
      conditions: [SAMPLE_CONDITION],
    });
    const ws = createWardrobeWorkspace(port);

    await ws.ensureConditions();
    expect(ws.getState().styleMeConditions.weather).toEqual({
      mode: "preset",
      temp_c: 18,
      precip: "none",
      windy: false,
    });

    ws.setStyleMeConditions({
      weather: { mode: "live", temp_c: 18, precip: "none", windy: false },
    });
    await ws.ensureConditions();
    expect(ws.getState().styleMeConditions.weather?.mode).toBe("live");
    expect(port.calls["outfits.listConditions"]).toBe(1);
  });

  test("resolvedWeather caches only for live mode and resets on coordinate change or logout", async () => {
    const liveWeather = {
      mode: "live",
      temp_c: 11,
      precip: "rain",
      windy: true,
      source: "open_meteo",
    };
    const port = createInMemoryBackendPort({
      user: SAMPLE_USER,
      conditions: [SAMPLE_CONDITION],
      generateResponse: {
        outfits: [],
        closet_gaps: [],
        resolved_weather: liveWeather,
        stylist_note: null,
        ai_status: "disabled",
      },
    });
    const ws = createWardrobeWorkspace(port);
    await ws.bootstrap();
    await ws.ensureConditions();

    // Preset mode leaves resolvedWeather untouched
    await ws.generateOutfits({
      anchor_garment_ids: [],
      conditions: { weather: { mode: "preset", temp_c: 20, precip: "none", windy: false } },
      limit: 5,
      include_ai_note: false,
    });
    expect(ws.getState().resolvedWeather).toBeNull();

    // Live mode caches res.resolved_weather
    ws.setStyleMeConditions({
      weather: { mode: "live", temp_c: 20, precip: "none", windy: false },
    });
    await ws.generateOutfits({
      anchor_garment_ids: [],
      conditions: { weather: { mode: "live", temp_c: 20, precip: "none", windy: false } },
      limit: 5,
      include_ai_note: false,
    });
    expect(ws.getState().resolvedWeather).toEqual(liveWeather);

    // Preset mode leaves previously cached resolvedWeather untouched
    await ws.generateOutfits({
      anchor_garment_ids: [],
      conditions: { weather: { mode: "preset", temp_c: 20, precip: "none", windy: false } },
      limit: 5,
      include_ai_note: false,
    });
    expect(ws.getState().resolvedWeather).toEqual(liveWeather);

    // Changing default_lat/default_lon resets resolvedWeather
    await ws.updatePreferences({
      default_lat: 40.7128,
      default_lon: -74.006,
      default_currency: "CAD",
      ai_features_enabled: true,
    });
    expect(ws.getState().resolvedWeather).toBeNull();

    // Re-cache, then clearing coords resets resolvedWeather
    await ws.generateOutfits({
      anchor_garment_ids: [],
      conditions: { weather: { mode: "live", temp_c: 20, precip: "none", windy: false } },
      limit: 5,
      include_ai_note: false,
    });
    expect(ws.getState().resolvedWeather).toEqual(liveWeather);
    await ws.updatePreferences({
      default_lat: null,
      default_lon: null,
      default_currency: "CAD",
      ai_features_enabled: true,
    });
    expect(ws.getState().resolvedWeather).toBeNull();

    // Re-cache, then logout clears both styleMeConditions and resolvedWeather
    await ws.generateOutfits({
      anchor_garment_ids: [],
      conditions: { weather: { mode: "live", temp_c: 20, precip: "none", windy: false } },
      limit: 5,
      include_ai_note: false,
    });
    expect(ws.getState().resolvedWeather).toEqual(liveWeather);
    expect(ws.getState().styleMeConditions.weather?.mode).toBe("live");
    await ws.logout();
    expect(ws.getState().styleMeConditions).toEqual({});
    expect(ws.getState().resolvedWeather).toBeNull();
  });

  test("global throttled tracks AI responses across all AI workflows and clears on BYOK", async () => {
    const port = createInMemoryBackendPort({
      user: SAMPLE_USER,
      garments: [SAMPLE_GARMENT],
      llmStatus: HEALTHY_LLM,
    });
    const ws = createWardrobeWorkspace(port);
    await ws.bootstrap();
    expect(ws.getState().throttled).toBe(false);

    // StyleMe generateOutfits throttled
    port.setAiStatus("generateOutfits", "throttled");
    await ws.generateOutfits({
      anchor_garment_ids: [],
      conditions: {},
      limit: 5,
      include_ai_note: false,
    });
    expect(ws.getState().throttled).toBe(true);

    // GarmentEdit refineGarment enhanced clears throttle when llmStatus healthy
    port.setAiStatus("refineGarment", "enhanced");
    await ws.refineGarment(SAMPLE_GARMENT.id);
    await Promise.resolve();
    expect(ws.getState().throttled).toBe(false);

    // BuyNot evaluate degraded sets global throttle
    const scan = await ws.createScanFromUrl({
      sourceUrl: "https://example.com/item",
      mode: "buy_or_not",
    });
    port.setAiStatus("evaluateBuyOrNot", "degraded");
    await ws.evaluateBuyOrNot(scan.id, {
      attribute_overrides: SAMPLE_PAYLOAD,
      include_ai_note: true,
    });
    expect(ws.getState().throttled).toBe(true);

    // Scanner refineScan enhanced clears throttle
    port.setAiStatus("refineScan", "enhanced");
    await ws.refineScan(scan.id);
    await Promise.resolve();
    expect(ws.getState().throttled).toBe(false);

    // parsePrompt throttled sets global throttle
    port.setAiStatus("parsePrompt", "throttled");
    await ws.parsePrompt("rainy dinner");
    expect(ws.getState().throttled).toBe(true);

    // Circuit open + BYOK save clears throttle
    port.setLlmStatus({ ...HEALTHY_LLM, circuit_open: true });
    await ws.refreshLlmStatus();
    expect(ws.getState().throttled).toBe(true);

    await ws.saveByok({
      is_enabled: true,
      base_url: "https://api.example.com/v1",
      model_name: "gpt-4o-mini",
      vision_enabled: true,
      api_key: "sk-test",
    });
    await new Promise((r) => setTimeout(r, 0));
    expect(ws.getState().llmStatus?.byok_configured).toBe(true);
    expect(ws.getState().throttled).toBe(false);
  });

  test("image-gen settings and garment/scan flatten & restore sync workspace state", async () => {
    const port = createInMemoryBackendPort({
      user: SAMPLE_USER,
      garments: [SAMPLE_GARMENT],
    });
    const ws = createWardrobeWorkspace(port);
    await ws.bootstrap();

    expect(await ws.getImageGen()).toBeNull();
    await ws.saveImageGen({
      is_enabled: true,
      base_url: "https://images.example.com/v1",
      model_name: "gpt-image-1",
      api_key: "sk-img",
    });
    await new Promise((r) => setTimeout(r, 0));
    expect(ws.getState().llmStatus?.image_gen_configured).toBe(true);

    const flatGarment = await ws.flattenGarment(SAMPLE_GARMENT.id);
    expect(flatGarment.image_flattened).toBe(true);
    expect(ws.getState().garments[0].image_flattened).toBe(true);

    const restoredGarment = await ws.restoreGarmentOriginal(SAMPLE_GARMENT.id);
    expect(restoredGarment.image_flattened).toBe(false);
    expect(ws.getState().garments[0].image_flattened).toBe(false);

    const scan = await ws.createScanFromFile({
      file: new Blob(["x"], { type: "image/jpeg" }),
      mode: "closet_draft",
      sourceType: "upload",
    });
    expect((await ws.flattenScan(scan.id)).image_flattened).toBe(true);
    expect((await ws.restoreScanOriginal(scan.id)).image_flattened).toBe(false);

    await ws.clearImageGen();
    await new Promise((r) => setTimeout(r, 0));
    expect(ws.getState().llmStatus?.image_gen_configured).toBe(false);
  });
});
