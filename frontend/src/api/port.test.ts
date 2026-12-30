import { afterEach, describe, expect, test } from "bun:test";
import { ApiError } from "./client";
import {
  createHttpBackendPort,
  isAiStatusThrottled,
  isLlmStatusThrottled,
  isUrlFetchBlockedError,
} from "./port";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe("createHttpBackendPort", () => {
  test("auth.getSession maps 401 to null and rethrows 500", async () => {
    const port = createHttpBackendPort();

    globalThis.fetch = (async () =>
      new Response(JSON.stringify({ detail: "Unauthorized" }), {
        status: 401,
        headers: { "content-type": "application/json" },
      })) as unknown as typeof fetch;
    expect(await port.auth.getSession()).toBeNull();

    globalThis.fetch = (async () =>
      new Response(JSON.stringify({ detail: "Boom" }), {
        status: 500,
        headers: { "content-type": "application/json" },
      })) as unknown as typeof fetch;
    await expect(port.auth.getSession()).rejects.toBeInstanceOf(ApiError);
  });

  test("scans.createFromFile sends FormData with file, mode, and source_type", async () => {
    let seenUrl = "";
    let seenForm: FormData | null = null;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      seenUrl = String(input);
      seenForm = init?.body as FormData;
      return new Response(JSON.stringify({ id: "s-1" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }) as unknown as typeof fetch;

    const port = createHttpBackendPort();
    const file = new Blob(["png"], { type: "image/png" });
    await port.scans.createFromFile({
      file,
      mode: "closet_draft",
      sourceType: "upload",
    });

    expect(seenUrl).toBe("/api/v1/scans");
    expect(seenForm).toBeInstanceOf(FormData);
    expect(seenForm!.get("mode")).toBe("closet_draft");
    expect(seenForm!.get("source_type")).toBe("upload");
    const uploaded = seenForm!.get("file") as File;
    expect(uploaded.name).toBe("scan.png");
  });

  test("scans.createFromUrl sends FormData with source_url, mode, and source_type=url", async () => {
    let seenForm: FormData | null = null;
    globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
      seenForm = init?.body as FormData;
      return new Response(JSON.stringify({ id: "s-2" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }) as unknown as typeof fetch;

    const port = createHttpBackendPort();
    await port.scans.createFromUrl({
      sourceUrl: "https://example.com/item",
      mode: "buy_or_not",
    });

    expect(seenForm!.get("source_url")).toBe("https://example.com/item");
    expect(seenForm!.get("mode")).toBe("buy_or_not");
    expect(seenForm!.get("source_type")).toBe("url");
  });

  test("outfits.listSaved unwraps paginated items", async () => {
    globalThis.fetch = (async () =>
      new Response(
        JSON.stringify({
          items: [{ id: "o-1", name: "Look 1" }],
          total: 1,
          limit: 20,
          offset: 0,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      )) as unknown as typeof fetch;

    const port = createHttpBackendPort();
    const outfits = await port.outfits.listSaved();
    expect(outfits).toHaveLength(1);
    expect(outfits[0].id).toBe("o-1");
  });

  test("settings.getByok maps 404 to null", async () => {
    globalThis.fetch = (async () =>
      new Response(JSON.stringify({ detail: "Not found" }), {
        status: 404,
        headers: { "content-type": "application/json" },
      })) as unknown as typeof fetch;

    const port = createHttpBackendPort();
    expect(await port.settings.getByok()).toBeNull();
  });

  test("settings.saveByok omits blank api_key", async () => {
    let seenBody: Record<string, unknown> = {};
    globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
      seenBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(
        JSON.stringify({
          is_enabled: true,
          base_url: "https://api.example.com/v1",
          model_name: "gpt-4o-mini",
          vision_enabled: true,
          has_api_key: true,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }) as unknown as typeof fetch;

    const port = createHttpBackendPort();
    await port.settings.saveByok({
      is_enabled: true,
      base_url: "https://api.example.com/v1",
      model_name: "gpt-4o-mini",
      vision_enabled: true,
      api_key: "   ",
    });

    expect("api_key" in seenBody).toBe(false);
  });
});

describe("port normalization helpers", () => {
  test("isUrlFetchBlockedError matches URL_FETCH_BLOCKED code and 422", () => {
    expect(
      isUrlFetchBlockedError(new ApiError(400, "blocked", "URL_FETCH_BLOCKED")),
    ).toBe(true);
    expect(isUrlFetchBlockedError(new ApiError(422, "unprocessable"))).toBe(true);
    expect(isUrlFetchBlockedError(new ApiError(500, "server error"))).toBe(false);
    expect(isUrlFetchBlockedError(new Error("generic"))).toBe(false);
  });

  test("AI and LLM throttle helpers detect throttled/degraded and honor BYOK/off", () => {
    expect(isAiStatusThrottled("throttled")).toBe(true);
    expect(isAiStatusThrottled("degraded")).toBe(true);
    expect(isAiStatusThrottled("enhanced")).toBe(false);
    expect(isAiStatusThrottled("disabled")).toBe(false);

    const healthy = {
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
    expect(isLlmStatusThrottled(healthy)).toBe(false);
    expect(isLlmStatusThrottled({ ...healthy, circuit_open: true })).toBe(true);
    expect(isLlmStatusThrottled({ ...healthy, rpd_user_remaining: 0 })).toBe(true);
    expect(
      isLlmStatusThrottled({ ...healthy, circuit_open: true, byok_configured: true }),
    ).toBe(false);
    expect(
      isLlmStatusThrottled({ ...healthy, circuit_open: true, mode: "off" }),
    ).toBe(false);
  });
});
