import { describe, expect, test } from "bun:test";
import { version } from "../package.json";
import { renderToStaticMarkup } from "react-dom/server";
import { App } from "./App";
import { createInMemoryBackendPort } from "./api/memoryPort";
import { BrandBadge } from "./components/BrandMark";
import {
  formatCategoryLabel,
  formatPrice,
  formatSlotLabel,
  VerdictBadge,
} from "./components/Primitives";
import type { ConditionUISchema, Garment, LLMStatus, User } from "./api/client";
import { AuthScreen } from "./screens/AuthScreen";
import { ClosetScreen } from "./screens/ClosetScreen";
import { GarmentEditSheet } from "./screens/GarmentEditSheet";
import { SettingsScreen } from "./screens/SettingsScreen";
import {
  countModifiedConditions,
  OutfitSelectionBar,
  OutfitActionBar,
  StyleMeScreen,
} from "./screens/StyleMeScreen";
import {
  buildGarmentPayload,
  diffRefinedAttributes,
  getRefineButtonState,
} from "./utils/garmentDraft";
import { clampCropBox } from "./utils/image";
import { isIosBrowser, isStandaloneDisplay } from "./utils/pwa";
import { createWardrobeWorkspace } from "./workspace/wardrobeWorkspace";
import { WorkspaceProvider } from "./workspace/WorkspaceContext";

describe("clampCropBox", () => {
  test("clamps out-of-range coordinates and enforces minimum size", () => {
    const box = clampCropBox({ x: -0.2, y: 0.99, w: 0.01, h: 0.5 });
    expect(box.x).toBe(0);
    expect(box.y).toBeCloseTo(0.95);
    expect(box.w).toBeCloseTo(0.05);
    expect(box.h).toBeCloseTo(0.05);
  });

  test("caps width and height so box stays inside unit square", () => {
    const box = clampCropBox({ x: 0.6, y: 0.4, w: 0.8, h: 0.9 });
    expect(box.x).toBeCloseTo(0.6);
    expect(box.y).toBeCloseTo(0.4);
    expect(box.w).toBeCloseTo(0.4);
    expect(box.h).toBeCloseTo(0.6);
  });

  test("handles non-finite values safely", () => {
    expect(clampCropBox({ x: Number.NaN, y: Number.POSITIVE_INFINITY, w: Number.NaN, h: 0.5 })).toEqual({
      x: 0,
      y: 0,
      w: 1,
      h: 0.5,
    });
  });
});

describe("isIosBrowser", () => {
  test("detects iPhone, iPad, iPod, and iPadOS desktop-mode UA", () => {
    expect(
      isIosBrowser("Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15"),
    ).toBe(true);
    expect(
      isIosBrowser("Mozilla/5.0 (iPad; CPU OS 17_4 like Mac OS X) AppleWebKit/605.1.15"),
    ).toBe(true);
    expect(
      isIosBrowser("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15", 5),
    ).toBe(true);
  });

  test("returns false for macOS desktop and Android Chrome", () => {
    expect(
      isIosBrowser("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15", 0),
    ).toBe(false);
    expect(
      isIosBrowser("Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Chrome/124.0"),
    ).toBe(false);
  });
});

describe("isStandaloneDisplay", () => {
  test("detects iOS navigator.standalone and display-mode media query", () => {
    expect(isStandaloneDisplay({ navigator: { standalone: true } })).toBe(true);
    expect(
      isStandaloneDisplay({
        navigator: { standalone: false },
        matchMedia: (q) => ({ matches: q === "(display-mode: standalone)" }),
      }),
    ).toBe(true);
    expect(
      isStandaloneDisplay({
        navigator: { standalone: false },
        matchMedia: () => ({ matches: false }),
      }),
    ).toBe(false);
  });
});

describe("Primitives formatters and VerdictBadge", () => {
  test("formats slots, categories, and prices", () => {
    expect(formatSlotLabel("base_top")).toBe("Base Top");
    expect(formatSlotLabel("mid_layer")).toBe("Mid Layer");
    expect(formatSlotLabel("custom_slot")).toBe("Custom Slot");
    expect(formatCategoryLabel("chunky_knit")).toBe("Chunky Knit");
    expect(formatPrice(null)).toBe("");
    expect(formatPrice(12000)).toContain("120");
    expect(formatPrice(12000)).toMatch(/CA\$|CAD/);
    expect(formatPrice(12000, "USD")).toContain("120");
    expect(formatPrice(4995, "USD")).toContain("49.95");
  });

  test("renders VerdictBadge static markup for each verdict", () => {
    const strong = renderToStaticMarkup(<VerdictBadge verdict="STRONG_BUY" />);
    expect(strong).toContain("Strong Buy");
    expect(strong).toContain("success-container");

    const cond = renderToStaticMarkup(<VerdictBadge verdict="CONDITIONAL_BUY" />);
    expect(cond).toContain("Conditional Buy");
    expect(cond).toContain("warning-container");

    const skip = renderToStaticMarkup(<VerdictBadge verdict="SKIP" />);
    expect(skip).toContain("Skip");
    expect(skip).toContain("error-container");
  });
});

describe("Refine with AI helpers", () => {
  const baseStatus: LLMStatus = {
    mode: "free_tier",
    provider_active: true,
    rpm_remaining: 5,
    rpd_user_remaining: 10,
    rpd_global_remaining: 100,
    pt_resets_at: "2026-12-30T08:00:00+00:00",
    circuit_open: false,
    byok_configured: false,
    ai_features_enabled: true,
    vision_configured: true,
  };

  test("hides button when status unknown or vision unconfigured", () => {
    expect(getRefineButtonState(null, true)).toEqual({
      visible: false,
      disabled: true,
      reason: null,
    });
    expect(
      getRefineButtonState({ ...baseStatus, vision_configured: false }, true),
    ).toEqual({
      visible: false,
      disabled: true,
      reason: null,
    });
  });

  test("disables button with reason when offline, circuit open, or quota exhausted", () => {
    expect(getRefineButtonState(baseStatus, false)).toEqual({
      visible: true,
      disabled: true,
      reason: "Offline",
    });
    expect(getRefineButtonState({ ...baseStatus, circuit_open: true }, true)).toEqual({
      visible: true,
      disabled: true,
      reason: "AI paused (rate limit)",
    });
    expect(getRefineButtonState({ ...baseStatus, rpd_user_remaining: 0 }, true)).toEqual({
      visible: true,
      disabled: true,
      reason: "Daily AI limit reached",
    });
    expect(getRefineButtonState({ ...baseStatus, rpm_remaining: 0 }, true)).toEqual({
      visible: true,
      disabled: true,
      reason: "AI busy — try shortly",
    });
  });

  test("enables button when healthy or when BYOK bypasses server quota", () => {
    expect(getRefineButtonState(baseStatus, true)).toEqual({
      visible: true,
      disabled: false,
      reason: null,
    });
    expect(
      getRefineButtonState(
        {
          ...baseStatus,
          byok_configured: true,
          circuit_open: true,
          rpd_user_remaining: 0,
        },
        true,
      ),
    ).toEqual({
      visible: true,
      disabled: false,
      reason: null,
    });
  });

  test("diffs refined attributes accurately and order-insensitively", () => {
    const before = {
      slot: "base_top",
      category: "t_shirt",
      pattern: "solid",
      formality: 2,
      warmth_weight: 2,
      weather_traits: ["breathable", "uv_protective"],
      seasons: ["spring", "summer"],
    };
    expect(
      diffRefinedAttributes(before, {
        ...before,
        weather_traits: ["uv_protective", "breathable"],
        seasons: ["summer", "spring"],
      }),
    ).toEqual([]);

    expect(
      diffRefinedAttributes(before, {
        ...before,
        category: "crewneck_sweater",
        warmth_weight: 4,
        weather_traits: ["windproof"],
      }),
    ).toEqual(["Category", "Warmth", "Weather traits"]);
  });
});

describe("Garment edit and delete-move", () => {
  const sampleGarment: Garment = {
    id: "g-1",
    user_id: "u-1",
    name: "Navy Knit",
    brand: "Northloom",
    slot: "mid_layer",
    category: "crewneck_sweater",
    colors_json: [
      { hex: "#1f2e46", ratio: 0.75, family: "navy", is_neutral: true },
      { hex: "#ffffff", ratio: 0.25, family: "white", is_neutral: true },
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
  };

  test("buildGarmentPayload validates, trims, clears blanks, and normalizes colors", () => {
    const empty = buildGarmentPayload({
      name: "   ",
      brand: "",
      slot: "base_top",
      category: "t_shirt",
      colors: [{ hex: "#000000", ratio: 1 }],
      pattern: "solid",
      formality: 2,
      warmthWeight: 2,
      weatherTraits: [],
      seasons: [],
      priceInput: "",
    });
    expect(empty.error).toBe("Name is required.");

    const negPrice = buildGarmentPayload({
      name: "Tee",
      brand: "",
      slot: "base_top",
      category: "t_shirt",
      colors: [{ hex: "#000000", ratio: 1 }],
      pattern: "solid",
      formality: 2,
      warmthWeight: 2,
      weatherTraits: [],
      seasons: [],
      priceInput: "-5",
    });
    expect(negPrice.error).toBe("Price must be a non-negative number.");

    const ok = buildGarmentPayload({
      name: "  Heavyweight Tee  ",
      brand: "   ",
      slot: "base_top",
      category: "blazer", // invalid for base_top -> falls back to first valid category
      colors: [
        { hex: "#112233", ratio: 3 },
        { hex: "#445566", ratio: 1 },
      ],
      pattern: "striped",
      formality: 2,
      warmthWeight: 3,
      weatherTraits: ["breathable"],
      seasons: ["spring", "summer"],
      priceInput: "  ",
    });
    expect(ok.error).toBeNull();
    expect(ok.payload?.name).toBe("Heavyweight Tee");
    expect(ok.payload?.brand).toBeNull();
    expect(ok.payload?.purchase_price_cents).toBeNull();
    expect(ok.payload?.category).toBe("t_shirt");
    expect(ok.payload?.colors).toEqual([
      { hex: "#112233", ratio: 0.75 },
      { hex: "#445566", ratio: 0.25 },
    ]);
  });

  test("ClosetScreen renders Edit button and hides Archive/delete on browse cards", () => {
    const workspace = createWardrobeWorkspace(createInMemoryBackendPort(), {
      garments: [sampleGarment],
    });
    const html = renderToStaticMarkup(
      <WorkspaceProvider workspace={workspace}>
        <ClosetScreen onOpenScan={() => {}} onOpenStyleMe={() => {}} />
      </WorkspaceProvider>,
    );
    expect(html).toContain('aria-label="Edit Navy Knit"');
    expect(html).not.toContain('aria-label="Archive Navy Knit"');
    expect(html).not.toContain("Delete from Closet");
  });

  test("GarmentEditSheet renders editable fields, Save Changes, and Delete from Closet", () => {
    const workspace = createWardrobeWorkspace(createInMemoryBackendPort(), {
      garments: [sampleGarment],
    });
    const html = renderToStaticMarkup(
      <WorkspaceProvider workspace={workspace}>
        <GarmentEditSheet garment={sampleGarment} onClose={() => {}} />
      </WorkspaceProvider>,
    );
    expect(html).toContain('aria-label="Edit Navy Knit"');
    expect(html).toContain("Save Changes");
    expect(html).toContain("Delete from Closet");
    expect(html).toContain("Seasons");
    expect(html).toContain("Weather Traits");
    expect(html).toContain("Navy Knit");
    expect(html).toContain("Northloom");
  });

  test("App mounts StyleMeScreen only once on style-me tab", () => {
    const user: User = {
      id: "u-1",
      email: "alex@example.com",
      display_name: "Alex Morgan",
      default_lat: null,
      default_lon: null,
      default_currency: "CAD",
      ai_features_enabled: true,
    };
    const workspace = createWardrobeWorkspace(
      createInMemoryBackendPort({ user, garments: [sampleGarment] }),
      { user, booting: false, garments: [sampleGarment] },
    );
    const html = renderToStaticMarkup(<App workspace={workspace} initialTab="style-me" />);
    const styleMeHeadings = html.match(/>Style Me<\/h1>/g) ?? [];
    expect(styleMeHeadings).toHaveLength(1);
  });

  test("BrandBadge renders Draped F SVG in AuthScreen and desktop App sidebar", () => {
    const badgeMd = renderToStaticMarkup(<BrandBadge size="md" />);
    expect(badgeMd).toContain("<svg");
    expect(badgeMd).toContain('viewBox="0 0 256 256"');
    expect(badgeMd).toContain("M 36 18 H 220");

    const badgeLg = renderToStaticMarkup(<BrandBadge size="lg" />);
    expect(badgeLg).toContain("<svg");
    expect(badgeLg).toContain("M 49 27 H 207");

    const authWorkspace = createWardrobeWorkspace(createInMemoryBackendPort(), {
      booting: false,
    });
    const authHtml = renderToStaticMarkup(
      <WorkspaceProvider workspace={authWorkspace}>
        <AuthScreen />
      </WorkspaceProvider>,
    );
    expect(authHtml).toContain('viewBox="0 0 256 256"');
    expect(authHtml).toContain("M 49 27 H 207");
    expect(authHtml).not.toContain(">FA<");

    const user: User = {
      id: "u-1",
      email: "alex@example.com",
      display_name: "Alex Morgan",
      default_lat: null,
      default_lon: null,
      default_currency: "CAD",
      ai_features_enabled: true,
    };
    const appWorkspace = createWardrobeWorkspace(
      createInMemoryBackendPort({ user, garments: [sampleGarment] }),
      { user, booting: false, garments: [sampleGarment] },
    );
    const appHtml = renderToStaticMarkup(<App workspace={appWorkspace} initialTab="closet" />);
    expect(appHtml).toContain("M 36 18 H 220");
    expect(appHtml).not.toContain(">FA<");
  });

  test("SettingsScreen renders default currency selector and GarmentEditSheet uses garment currency", () => {
    const user: User = {
      id: "u-1",
      email: "alex@example.com",
      display_name: "Alex Morgan",
      default_lat: null,
      default_lon: null,
      default_currency: "GBP",
      ai_features_enabled: true,
    };
    const eurGarment: Garment = { ...sampleGarment, currency: "EUR" };
    const ws = createWardrobeWorkspace(
      createInMemoryBackendPort({ user, garments: [eurGarment] }),
      { user, booting: false, garments: [eurGarment] },
    );

    const settingsHtml = renderToStaticMarkup(
      <WorkspaceProvider workspace={ws}>
        <SettingsScreen />
      </WorkspaceProvider>,
    );
    expect(settingsHtml).toContain("Default Currency");
    expect(settingsHtml).toContain('id="pref-currency"');
    expect(settingsHtml).toContain('value="CAD"');
    expect(settingsHtml).toContain('value="GBP" selected=""');

    const editHtml = renderToStaticMarkup(
      <WorkspaceProvider workspace={ws}>
        <GarmentEditSheet garment={eurGarment} onClose={() => {}} />
      </WorkspaceProvider>,
    );
    expect(editHtml).toContain("Price (optional, EUR)");
    expect(settingsHtml).toContain("Garment Flattening");
    expect(settingsHtml).toContain('id="image-gen-url"');
    expect(editHtml).not.toContain("Flatten Garment");
    expect(editHtml).not.toContain("Restore Original");

    const flatGarment: Garment = { ...eurGarment, image_flattened: true };
    const wsFlat = createWardrobeWorkspace(
      createInMemoryBackendPort({ user, garments: [flatGarment] }),
      {
        user,
        booting: false,
        garments: [flatGarment],
        llmStatus: {
          mode: "free_tier",
          provider_active: true,
          rpm_remaining: 8,
          rpd_user_remaining: 20,
          rpd_global_remaining: 200,
          pt_resets_at: "2026-12-30T08:00:00+00:00",
          circuit_open: false,
          byok_configured: false,
          ai_features_enabled: true,
          vision_configured: true,
          image_gen_configured: true,
        },
      },
    );
    const editFlatHtml = renderToStaticMarkup(
      <WorkspaceProvider workspace={wsFlat}>
        <GarmentEditSheet garment={flatGarment} onClose={() => {}} />
      </WorkspaceProvider>,
    );
    expect(editFlatHtml).toContain("Flatten Garment");
    expect(editFlatHtml).toContain("Restore Original");
  });

  test("renders app version v1.4.0 in desktop App sidebar and SettingsScreen footer", () => {
    expect(version).toBe("1.4.0");
    const user: User = {
      id: "u-1",
      email: "alex@example.com",
      display_name: "Alex Morgan",
      default_lat: null,
      default_lon: null,
      default_currency: "CAD",
      ai_features_enabled: true,
    };
    const ws = createWardrobeWorkspace(
      createInMemoryBackendPort({ user, garments: [sampleGarment] }),
      { user, booting: false, garments: [sampleGarment] },
    );

    const appHtml = renderToStaticMarkup(<App workspace={ws} initialTab="closet" />);
    expect(appHtml).toContain(`v${version}`);

    const settingsHtml = renderToStaticMarkup(
      <WorkspaceProvider workspace={ws}>
        <SettingsScreen />
      </WorkspaceProvider>,
    );
    expect(settingsHtml).toContain(`Fashun Assistant v${version}`);
  });
});

describe("StyleMeScreen weather pill display", () => {
  const weatherCondition: ConditionUISchema = {
    condition_id: "weather",
    title: "Weather",
    icon: "sunny",
    json_schema: { type: "object", properties: {} },
    default_value: { mode: "preset", temp_c: 20, precip: "none", windy: false },
  };

  const liveWeather = {
    mode: "live",
    temp_c: 11,
    precip: "rain",
    windy: true,
    source: "open_meteo",
  };

  const userWithCoords: User = {
    id: "u-1",
    email: "alex@example.com",
    display_name: "Alex Morgan",
    default_lat: 37.7749,
    default_lon: -122.4194,
    default_currency: "CAD",
    ai_features_enabled: true,
  };

  test("renders live weather in live mode with saved coordinates", () => {
    const ws = createWardrobeWorkspace(
      createInMemoryBackendPort({ user: userWithCoords, conditions: [weatherCondition] }),
      {
        user: userWithCoords,
        booting: false,
        conditions: [weatherCondition],
        styleMeConditions: {
          weather: { mode: "live", temp_c: 20, precip: "none", windy: false },
        },
        resolvedWeather: liveWeather,
      },
    );

    const html = renderToStaticMarkup(
      <WorkspaceProvider workspace={ws}>
        <StyleMeScreen onOpenSettings={() => {}} />
      </WorkspaceProvider>,
    );
    expect(html).toContain("11°C");
    expect(html).toContain("rain");
    expect(html).toContain("Windy");
    expect(html).not.toContain("20°C");
  });

  test("renders preset temperature in preset mode even when live resolvedWeather is cached", () => {
    const ws = createWardrobeWorkspace(
      createInMemoryBackendPort({ user: userWithCoords, conditions: [weatherCondition] }),
      {
        user: userWithCoords,
        booting: false,
        conditions: [weatherCondition],
        styleMeConditions: {
          weather: { mode: "preset", temp_c: 20, precip: "none", windy: false },
        },
        resolvedWeather: liveWeather,
      },
    );

    const html = renderToStaticMarkup(
      <WorkspaceProvider workspace={ws}>
        <StyleMeScreen onOpenSettings={() => {}} />
      </WorkspaceProvider>,
    );
    expect(html).toContain("20°C");
    expect(html).not.toContain("11°C");
  });

  test("renders preset fallback in live mode when coordinates are unconfigured", () => {
    const userWithoutCoords: User = {
      ...userWithCoords,
      default_lat: null,
      default_lon: null,
    };
    const ws = createWardrobeWorkspace(
      createInMemoryBackendPort({ user: userWithoutCoords, conditions: [weatherCondition] }),
      {
        user: userWithoutCoords,
        booting: false,
        conditions: [weatherCondition],
        styleMeConditions: {
          weather: { mode: "live", temp_c: 20, precip: "none", windy: false },
        },
        resolvedWeather: liveWeather,
      },
    );

    const html = renderToStaticMarkup(
      <WorkspaceProvider workspace={ws}>
        <StyleMeScreen onOpenSettings={() => {}} />
      </WorkspaceProvider>,
    );
    expect(html).toContain("20°C");
    expect(html).not.toContain("11°C");
  });
});

describe("StyleMeScreen header and compact filters", () => {
  const schemas: ConditionUISchema[] = [
    {
      condition_id: "weather",
      title: "Weather",
      icon: "sunny",
      json_schema: { type: "object", properties: {} },
      default_value: { mode: "preset", temp_c: 10, precip: "none", windy: false },
    },
    {
      condition_id: "availability",
      title: "Availability",
      icon: "check",
      json_schema: {
        type: "object",
        properties: { only_clean: { type: "boolean", default: true } },
      },
      default_value: { only_clean: true },
    },
    {
      condition_id: "event_type",
      title: "Event",
      icon: "calendar",
      json_schema: {
        type: "object",
        properties: {
          event: {
            type: "string",
            enum: ["casual", "smart_casual", "formal"],
            default: "casual",
          },
        },
      },
      default_value: { event: "casual" },
    },
    {
      condition_id: "mood",
      title: "Mood",
      icon: "sparkles",
      json_schema: {
        type: "object",
        properties: {
          mood: {
            type: "string",
            enum: ["minimalist", "bold", "cozy"],
            default: "minimalist",
          },
        },
      },
      default_value: { mood: "minimalist" },
    },
    {
      condition_id: "color_harmony",
      title: "Color Harmony",
      icon: "palette",
      json_schema: {
        type: "object",
        properties: {
          mode: {
            type: "string",
            enum: ["auto", "monochrome", "analogous"],
            default: "auto",
          },
        },
      },
      default_value: { mode: "auto" },
    },
  ];

  test("renders header weather pill, unified Generate button, compact quick-bar, and hides extra filters by default", () => {
    const ws = createWardrobeWorkspace(createInMemoryBackendPort({ conditions: schemas }), {
      booting: false,
      conditions: schemas,
      styleMeConditions: {
        weather: { mode: "preset", temp_c: 10, precip: "none", windy: false },
        availability: { only_clean: true },
        event_type: { event: "smart_casual" },
        mood: { mood: "minimalist" },
        color_harmony: { mode: "auto" },
      },
    });

    const html = renderToStaticMarkup(
      <WorkspaceProvider workspace={ws}>
        <StyleMeScreen onOpenSettings={() => {}} />
      </WorkspaceProvider>,
    );

    expect(html).toContain(">Style Me</h1>");
    expect(html).toContain("Weather-aware, deterministic outfits from your closet");
    expect(html).toContain("10°C");
    expect(html).toContain("Generate");
    expect(html).not.toContain(">Apply</button>");
    expect(html).toContain("Clean-only");
    expect(html).toContain('aria-label="Event"');
    expect(html).toContain("Smart Casual");
    expect(html).not.toContain("Event:");
    expect(html).toContain("Filters");
    expect(html).not.toContain('aria-label="Mood mood"');
    expect(html).not.toContain('aria-label="Color Harmony mode"');
    expect(html).toContain('aria-expanded="false"');
  });

  test("countModifiedConditions tracks non-default hidden filters and renders badge count on Filters button", () => {
    const hiddenSchemas = schemas.filter(
      (s) =>
        s.condition_id !== "weather" &&
        s.condition_id !== "availability" &&
        s.condition_id !== "event_type",
    );

    expect(
      countModifiedConditions(hiddenSchemas, {
        mood: { mood: "minimalist" },
        color_harmony: { mode: "auto" },
      }),
    ).toBe(0);

    expect(
      countModifiedConditions(hiddenSchemas, {
        mood: { mood: "cozy" },
        color_harmony: { mode: "auto" },
      }),
    ).toBe(1);

    expect(
      countModifiedConditions(hiddenSchemas, {
        mood: { mood: "cozy" },
        color_harmony: { mode: "monochrome" },
      }),
    ).toBe(2);

    const ws = createWardrobeWorkspace(createInMemoryBackendPort({ conditions: schemas }), {
      booting: false,
      conditions: schemas,
      styleMeConditions: {
        weather: { mode: "preset", temp_c: 10, precip: "none", windy: false },
        availability: { only_clean: true },
        event_type: { event: "smart_casual" },
        mood: { mood: "cozy" },
        color_harmony: { mode: "monochrome" },
      },
    });

    const html = renderToStaticMarkup(
      <WorkspaceProvider workspace={ws}>
        <StyleMeScreen onOpenSettings={() => {}} />
      </WorkspaceProvider>,
    );

    expect(html).toContain("<span>Filters</span><span");
    expect(html).toContain(">2</span>");
  });
});

describe("OutfitSelectionBar", () => {
  test("renders multi-outfit stepper with clickable dots and high-tier score pill", () => {
    const html = renderToStaticMarkup(
      <OutfitSelectionBar
        currentIndex={0}
        total={8}
        score={83}
        isComplete={true}
        onSelectIndex={() => {}}
      />,
    );

    expect(html).toContain("Outfit 1 of 8");
    expect(html).toMatch(/disabled=""[^>]*aria-label="Previous outfit"|aria-label="Previous outfit"[^>]*disabled=""/);
    expect(html).toContain('aria-label="Next outfit"');
    expect(html).not.toMatch(/disabled=""[^>]*aria-label="Next outfit"|aria-label="Next outfit"[^>]*disabled=""/);
    expect(html).toContain('role="group"');
    const dotMatches = html.match(/aria-label="Outfit \d+ of 8"/g) ?? [];
    expect(dotMatches).toHaveLength(8);
    expect(html).toContain('aria-current="true"');
    expect(html).toContain("83/100");
    expect(html).toContain("success-container");
    expect(html).not.toContain("Partial");
    expect(html).toMatch(/<span[^>]*success-container[^>]*>[\s\S]*?83\/100<\/span><\/span>/);
  });

  test("maps score tiers across rounding boundaries", () => {
    const highRounded = renderToStaticMarkup(
      <OutfitSelectionBar currentIndex={0} total={3} score={79.6} onSelectIndex={() => {}} />,
    );
    expect(highRounded).toContain("80/100");
    expect(highRounded).toContain("success-container");

    const midHigh = renderToStaticMarkup(
      <OutfitSelectionBar currentIndex={0} total={3} score={79} onSelectIndex={() => {}} />,
    );
    expect(midHigh).toContain("79/100");
    expect(midHigh).toContain("warning-container");

    const midLow = renderToStaticMarkup(
      <OutfitSelectionBar currentIndex={0} total={3} score={60} onSelectIndex={() => {}} />,
    );
    expect(midLow).toContain("60/100");
    expect(midLow).toContain("warning-container");

    const low = renderToStaticMarkup(
      <OutfitSelectionBar currentIndex={0} total={3} score={59} onSelectIndex={() => {}} />,
    );
    expect(low).toContain("59/100");
    expect(low).toContain("error-container");
  });

  test("hides dots and disables navigation for single outfit, shows Partial badge when incomplete", () => {
    const html = renderToStaticMarkup(
      <OutfitSelectionBar
        currentIndex={0}
        total={1}
        score={72}
        isComplete={false}
        onSelectIndex={() => {}}
      />,
    );

    expect(html).toContain("Outfit 1 of 1");
    expect(html).not.toContain('role="group"');
    expect(html).toContain("Partial");
    const disabledBtns = html.match(/disabled=""/g) ?? [];
    expect(disabledBtns).toHaveLength(2);
  });
});

describe("OutfitActionBar", () => {
  test("renders Save to Lookbook with Share icon button beside it", () => {
    const html = renderToStaticMarkup(
      <OutfitActionBar
        saving={false}
        savedFeedback={false}
        sharing={false}
        sharedFeedback={false}
        onSave={() => {}}
        onShare={() => {}}
      />,
    );

    expect(html).toContain("Save to Lookbook");
    expect(html).toContain('aria-label="Share outfit"');
    expect(html).not.toContain('disabled=""');
  });

  test("disables share button with spinner while sharing and shows check feedback when shared", () => {
    const sharingHtml = renderToStaticMarkup(
      <OutfitActionBar
        saving={false}
        savedFeedback={false}
        sharing={true}
        sharedFeedback={false}
        onSave={() => {}}
        onShare={() => {}}
      />,
    );
    expect(sharingHtml).toContain('aria-label="Preparing outfit image"');
    expect(sharingHtml).toContain("animate-spin");
    expect(sharingHtml).toContain('disabled=""');

    const sharedHtml = renderToStaticMarkup(
      <OutfitActionBar
        saving={false}
        savedFeedback={false}
        sharing={false}
        sharedFeedback={true}
        onSave={() => {}}
        onShare={() => {}}
      />,
    );
    expect(sharedHtml).toContain('aria-label="Outfit shared"');
  });
});
