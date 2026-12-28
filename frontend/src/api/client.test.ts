import { describe, expect, test } from "bun:test";
import { buildHeaders, readCookie } from "./client";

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
