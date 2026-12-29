import { afterEach, describe, expect, test } from "bun:test";
import { ApiError, apiFetch, blobUrl, buildHeaders, readCookie } from "./client";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe("api client CSRF helpers", () => {
  test("reads named cookie", () => {
    expect(readCookie("a=1; csrf_token=tok123; b=2", "csrf_token")).toBe("tok123");
    expect(readCookie("a=1", "csrf_token")).toBeNull();
  });

  test("attaches X-CSRF-Token on mutating methods", () => {
    const cookie = "csrf_token=abc";
    expect(buildHeaders({ method: "POST" }, cookie).get("X-CSRF-Token")).toBe("abc");
    expect(buildHeaders({ method: "PATCH" }, cookie).get("X-CSRF-Token")).toBe("abc");
    expect(buildHeaders({ method: "DELETE" }, cookie).get("X-CSRF-Token")).toBe("abc");
  });

  test("skips CSRF header on GET and preserves explicit header", () => {
    const cookie = "csrf_token=abc";
    expect(buildHeaders({ method: "GET" }, cookie).get("X-CSRF-Token")).toBeNull();
    expect(
      buildHeaders({ method: "POST", headers: { "X-CSRF-Token": "custom" } }, cookie).get(
        "X-CSRF-Token",
      ),
    ).toBe("custom");
  });
});

describe("apiFetch behavior", () => {
  test("sets Content-Type application/json only for string bodies", () => {
    expect(buildHeaders({ method: "POST", body: JSON.stringify({ a: 1 }) }).get("Content-Type")).toBe(
      "application/json",
    );
    const fd = new FormData();
    fd.append("file", new Blob(["x"]), "x.jpg");
    expect(buildHeaders({ method: "POST", body: fd }).get("Content-Type")).toBeNull();
  });

  test("returns undefined for 204 No Content", async () => {
    globalThis.fetch = (async () => new Response(null, { status: 204 })) as unknown as typeof fetch;
    const result = await apiFetch<void>("/api/v1/garments/123", { method: "DELETE" });
    expect(result).toBeUndefined();
  });

  test("parses JSON error payload into ApiError with detail and code", async () => {
    globalThis.fetch = (async () =>
      new Response(
        JSON.stringify({
          detail: "That URL could not be fetched safely.",
          code: "URL_FETCH_BLOCKED",
        }),
        {
          status: 400,
          headers: { "content-type": "application/json" },
        },
      )) as unknown as typeof fetch;

    try {
      await apiFetch("/api/v1/scans", { method: "POST" });
      expect.unreachable("Expected ApiError");
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.status).toBe(400);
      expect(apiErr.code).toBe("URL_FETCH_BLOCKED");
      expect(apiErr.detail).toBe("That URL could not be fetched safely.");
    }
  });

  test("builds blob URL with optional revision query", () => {
    expect(blobUrl("u1/g1/cutout.webp")).toBe("/api/v1/blobs/u1/g1/cutout.webp");
    expect(blobUrl("u1/g1/cutout.webp", 2)).toBe("/api/v1/blobs/u1/g1/cutout.webp?v=2");
  });
});
