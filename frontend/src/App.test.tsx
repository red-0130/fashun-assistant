import { describe, expect, test } from "bun:test";
import { renderToStaticMarkup } from "react-dom/server";
import {
  formatCategoryLabel,
  formatPrice,
  formatSlotLabel,
  VerdictBadge,
} from "./components/Primitives";
import type { LLMStatus } from "./api/client";
import { diffRefinedAttributes, getRefineButtonState } from "./screens/ScannerSheet";
import { clampCropBox } from "./utils/image";
import { isIosBrowser, isStandaloneDisplay } from "./utils/pwa";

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
