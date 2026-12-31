import { describe, expect, test } from "bun:test";
import type { Garment, StagedScan } from "../api/client";
import {
  buildGarmentPayload,
  buildRefineNotice,
  buildScanOverrides,
  draftFromGarment,
  draftFromScan,
  getRefineErrorMessage,
  mergeRefinedAttributes,
  setDraftSlot,
  setDraftSwatchColor,
  toggleDraftValue,
} from "./garmentDraft";

function makeGarment(overrides: Partial<Garment> = {}): Garment {
  return {
    id: "g-1",
    user_id: "u-1",
    name: "Navy Knit",
    brand: "Northloom",
    slot: "mid_layer",
    category: "crewneck_sweater",
    colors_json: [
      { hex: "#1f2e46", ratio: 0.75, l: 0.3, c: 0.05, h: 255, family: "navy", is_neutral: true },
    ],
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
    ...overrides,
  };
}

function makeScan(attrs: Record<string, unknown> = {}): StagedScan {
  return {
    id: "s-1",
    user_id: "u-1",
    mode: "closet_draft",
    source_type: "upload",
    source_url: null,
    crop_box_json: null,
    original_image_key: "u-1/s-1/orig.webp",
    cutout_image_key: "u-1/s-1/cutout.webp",
    thumb_image_key: "u-1/s-1/thumb.webp",
    extracted_attributes_json: attrs,
    scan_confidence: 0.85,
    llm_refined: false,
    buy_not_verdict_json: null,
    expires_at: "2026-12-30T00:00:00Z",
    created_at: "2026-12-29T00:00:00Z",
    ai_status: "disabled",
  };
}

describe("garmentDraft hydration", () => {
  test("draftFromGarment clamps invalid slot/category/pattern/scales and falls back empty colors", () => {
    const draft = draftFromGarment(
      makeGarment({
        slot: "unknown_slot",
        category: "wool_coat",
        pattern: "polka_dot",
        formality: 9,
        warmth_weight: 0,
        colors_json: [],
        purchase_price_cents: -10,
      }),
    );

    expect(draft.slot).toBe("base_top");
    expect(draft.category).toBe("t_shirt");
    expect(draft.pattern).toBe("solid");
    expect(draft.formality).toBe(5);
    expect(draft.warmthWeight).toBe(1);
    expect(draft.colors).toEqual([{ hex: "#808080", ratio: 1 }]);
    expect(draft.priceInput).toBe("");
  });

  test("draftFromScan generates default name and defaults seasons from warmth when missing", () => {
    const draft = draftFromScan(
      makeScan({
        slot: "outerwear",
        category: "wool_coat",
        colors: [{ hex: "#2b2b2b", ratio: 1, family: "charcoal" }],
        warmth_weight: 5,
        purchase_price_cents: "not-a-number",
      }),
    );

    expect(draft.name).toBe("Charcoal Wool Coat");
    expect(draft.seasons).toEqual(["autumn", "winter"]);
    expect(draft.priceInput).toBe("");
  });

  test("draftFromScan preserves explicit empty seasons array", () => {
    const draft = draftFromScan(
      makeScan({
        slot: "base_top",
        category: "t_shirt",
        warmth_weight: 2,
        seasons: [],
      }),
    );

    expect(draft.seasons).toEqual([]);
  });
});

describe("garmentDraft updaters", () => {
  test("setDraftSlot clamps category when incompatible with next slot", () => {
    const draft = draftFromGarment(makeGarment());
    const next = setDraftSlot(draft, "footwear");
    expect(next.slot).toBe("footwear");
    expect(next.category).toBe("low_top_sneakers");
  });

  test("setDraftSwatchColor uppercases hex and clears OKLCH metadata", () => {
    const draft = draftFromGarment(makeGarment());
    const next = setDraftSwatchColor(draft, 0, "#aabbcc");
    expect(next.colors[0]).toEqual({
      hex: "#AABBCC",
      ratio: 0.75,
      family: undefined,
      l: undefined,
      c: undefined,
      h: undefined,
      is_neutral: undefined,
    });
  });

  test("toggleDraftValue adds missing value and removes existing value", () => {
    expect(toggleDraftValue(["spring"], "summer")).toEqual(["spring", "summer"]);
    expect(toggleDraftValue(["spring", "summer"], "spring")).toEqual(["summer"]);
  });
});

describe("garmentDraft payload serialization", () => {
  test("buildGarmentPayload validates price, falls back invalid hex, normalizes ratios, and preserves seasons", () => {
    const base = draftFromGarment(makeGarment());
    expect(buildGarmentPayload({ ...base, name: "  " }).error).toBe("Name is required.");
    expect(buildGarmentPayload({ ...base, priceInput: "abc" }).error).toBe(
      "Price must be a non-negative number.",
    );
    expect(buildGarmentPayload({ ...base, priceInput: "-1" }).error).toBe(
      "Price must be a non-negative number.",
    );

    const res = buildGarmentPayload({
      ...base,
      name: "  Wool Crew  ",
      brand: "  ",
      colors: [
        { hex: "invalid", ratio: 2 },
        { hex: "#112233", ratio: 2 },
      ],
      formality: 10,
      warmthWeight: 0,
      seasons: ["winter"],
      priceInput: "49.95",
    });

    expect(res.error).toBeNull();
    expect(res.payload).toEqual({
      name: "Wool Crew",
      brand: null,
      slot: "mid_layer",
      category: "crewneck_sweater",
      colors: [
        { hex: "#808080", ratio: 0.5 },
        { hex: "#112233", ratio: 0.5 },
      ],
      pattern: "solid",
      formality: 5,
      warmth_weight: 1,
      weather_traits: ["breathable"],
      seasons: ["winter"],
      purchase_price_cents: 4995,
    });
  });

  test("buildScanOverrides emits normalized 11 attribute keys and strips scan metadata", () => {
    const overrides = buildScanOverrides(
      makeScan({
        name: "Field Jacket",
        brand: "Fjallraven",
        slot: "outerwear",
        category: "rain_shell",
        colors: [{ hex: "#224433", ratio: 1, family: "forest" }],
        pattern: "solid",
        formality: 2,
        warmth_weight: 3,
        weather_traits: ["water_resistant"],
        seasons: ["spring", "autumn"],
        purchase_price_cents: 19900,
        seg_source: "onnx",
        candidate_image_urls: ["https://example.com/a.jpg"],
      }),
    );

    expect(Object.keys(overrides).sort()).toEqual([
      "brand",
      "category",
      "colors",
      "formality",
      "name",
      "pattern",
      "purchase_price_cents",
      "seasons",
      "slot",
      "warmth_weight",
      "weather_traits",
    ]);
    expect(overrides.colors).toEqual([{ hex: "#224433", ratio: 1 }]);
    expect(overrides.seasons).toEqual(["spring", "autumn"]);
  });
});

describe("AI refine helpers", () => {
  test("mergeRefinedAttributes updates default scan name, preserves manual metadata, and diffs only changed fields", () => {
    const autoDraft = draftFromScan(
      makeScan({
        slot: "base_top",
        category: "t_shirt",
        colors: [{ hex: "#1f2e46", ratio: 1, family: "navy" }],
        formality: 2,
        warmth_weight: 2,
        brand: "Uniqlo",
        purchase_price_cents: 2900,
      }),
    );
    expect(autoDraft.name).toBe("Navy T Shirt");

    const mergedAuto = mergeRefinedAttributes(
      autoDraft,
      {
        slot: "mid_layer",
        category: "blazer", // clamped to first valid mid_layer category
        warmth_weight: 4,
      },
      { updateDefaultName: true },
    );

    expect(mergedAuto.nextDraft.slot).toBe("mid_layer");
    expect(mergedAuto.nextDraft.category).toBe("crewneck_sweater");
    expect(mergedAuto.nextDraft.name).toBe("Navy Crewneck Sweater");
    expect(mergedAuto.nextDraft.brand).toBe("Uniqlo");
    expect(mergedAuto.nextDraft.priceInput).toBe("29.00");
    expect(mergedAuto.changed).toEqual(["Slot", "Category", "Warmth"]);

    const customDraft = { ...autoDraft, name: "My Favorite Tee" };
    const mergedCustom = mergeRefinedAttributes(
      customDraft,
      { category: "polo" },
      { updateDefaultName: true },
    );
    expect(mergedCustom.nextDraft.name).toBe("My Favorite Tee");
    expect(mergedCustom.changed).toEqual(["Category"]);

    const editMerged = mergeRefinedAttributes(autoDraft, { category: "polo" });
    expect(editMerged.nextDraft.name).toBe("Navy T Shirt");
    expect(editMerged.changed).toEqual(["Category"]);
  });

  test("getRefineErrorMessage and buildRefineNotice map statuses cleanly", () => {
    expect(getRefineErrorMessage("throttled")).toContain("rate-limited");
    expect(getRefineErrorMessage("degraded")).toContain("unavailable");
    expect(getRefineErrorMessage("disabled")).toContain("disabled");

    expect(buildRefineNotice([])).toEqual({
      tone: "neutral",
      text: "AI checked — no changes needed.",
    });
    expect(buildRefineNotice(["Slot", "Warmth"], { saveHint: true })).toEqual({
      tone: "success",
      text: "AI refined: Slot, Warmth — save to keep.",
    });
  });
});
