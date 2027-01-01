import { describe, expect, test } from "bun:test";
import {
  computeOutfitGridLayout,
  exportOutfitImage,
  fetchGarmentImageBlob,
  fitRect,
  type ShareGarment,
  type TileRect,
} from "./outfitShare";

function rectsOverlap(a: TileRect, b: TileRect): boolean {
  return (
    a.x < b.x + b.width - 0.01 &&
    a.x + a.width > b.x + 0.01 &&
    a.y < b.y + b.height - 0.01 &&
    a.y + a.height > b.y + 0.01
  );
}

describe("computeOutfitGridLayout", () => {
  const area: TileRect = { x: 56, y: 56, width: 968, height: 1158 };

  test("returns empty list for 0 items", () => {
    expect(computeOutfitGridLayout(0, area)).toEqual([]);
  });

  test("stays inside bounds with no overlaps for 1..8 items and centers incomplete last row", () => {
    for (const count of [1, 2, 3, 4, 5, 6, 7, 8]) {
      const tiles = computeOutfitGridLayout(count, area);
      expect(tiles).toHaveLength(count);
      for (const t of tiles) {
        expect(t.x).toBeGreaterThanOrEqual(area.x - 0.01);
        expect(t.y).toBeGreaterThanOrEqual(area.y - 0.01);
        expect(t.x + t.width).toBeLessThanOrEqual(area.x + area.width + 0.01);
        expect(t.y + t.height).toBeLessThanOrEqual(area.y + area.height + 0.01);
        expect(t.width).toBeGreaterThan(0);
        expect(t.height).toBeGreaterThan(0);
      }
      for (let i = 0; i < tiles.length; i++) {
        for (let j = i + 1; j < tiles.length; j++) {
          expect(rectsOverlap(tiles[i], tiles[j])).toBe(false);
        }
      }
    }

    // 3 items: 2 on row 1, 1 centered on row 2
    const three = computeOutfitGridLayout(3, area);
    expect(three[0].y).toBe(three[1].y);
    expect(three[2].y).toBeGreaterThan(three[0].y);
    const centerOfArea = area.x + area.width / 2;
    expect(three[2].x + three[2].width / 2).toBeCloseTo(centerOfArea, 2);

    // 7 items: 3 cols -> 3, 3, 1 centered
    const seven = computeOutfitGridLayout(7, area);
    expect(seven[0].y).toBe(seven[2].y);
    expect(seven[6].x + seven[6].width / 2).toBeCloseTo(centerOfArea, 2);

    // 8 items: 3 cols -> 3, 3, 2 centered
    const eight = computeOutfitGridLayout(8, area);
    const lastRowLeft = eight[6].x;
    const lastRowRight = eight[7].x + eight[7].width;
    expect((lastRowLeft + lastRowRight) / 2).toBeCloseTo(centerOfArea, 2);
  });
});

describe("fitRect", () => {
  const box: TileRect = { x: 10, y: 20, width: 200, height: 300 };

  test("preserves aspect ratio for wide, tall, and square sources", () => {
    const wide = fitRect(400, 100, box, 20);
    expect(wide.width).toBeCloseTo(160, 2);
    expect(wide.height).toBeCloseTo(40, 2);
    expect(wide.x + wide.width / 2).toBeCloseTo(box.x + box.width / 2, 2);
    expect(wide.y + wide.height / 2).toBeCloseTo(box.y + box.height / 2, 2);

    const tall = fitRect(100, 500, box, 20);
    expect(tall.height).toBeCloseTo(260, 2);
    expect(tall.width).toBeCloseTo(52, 2);

    const zero = fitRect(0, 100, box, 20);
    expect(zero.width).toBe(0);
    expect(zero.height).toBe(0);
  });
});

describe("fetchGarmentImageBlob", () => {
  const garment: ShareGarment = {
    name: "Navy Blazer",
    cutout_image_key: "u1/g1/cutout.webp",
    thumb_image_key: "u1/g1/thumb.webp",
  };

  test("fetches cutout_image_key with credentials include", async () => {
    const calls: { url: string; credentials?: RequestCredentials }[] = [];
    const mockFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({ url: String(input), credentials: init?.credentials });
      return new Response(new Blob(["cutout"], { type: "image/webp" }), { status: 200 });
    }) as unknown as typeof fetch;

    const blob = await fetchGarmentImageBlob(garment, mockFetch);
    expect(await blob.text()).toBe("cutout");
    expect(calls).toEqual([
      { url: "/api/v1/blobs/u1/g1/cutout.webp", credentials: "include" },
    ]);
  });

  test("falls back to thumb_image_key when cutout fails", async () => {
    const urls: string[] = [];
    const mockFetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      urls.push(url);
      if (url.includes("cutout.webp")) {
        return new Response(null, { status: 404 });
      }
      return new Response(new Blob(["thumb"], { type: "image/webp" }), { status: 200 });
    }) as unknown as typeof fetch;

    const blob = await fetchGarmentImageBlob(garment, mockFetch);
    expect(await blob.text()).toBe("thumb");
    expect(urls).toEqual([
      "/api/v1/blobs/u1/g1/cutout.webp",
      "/api/v1/blobs/u1/g1/thumb.webp",
    ]);
  });

  test("throws clear error when both cutout and thumb fail", async () => {
    const mockFetch = (async () => {
      throw new Error("offline");
    }) as unknown as typeof fetch;

    await expect(fetchGarmentImageBlob(garment, mockFetch)).rejects.toThrow(
      "Could not load image for Navy Blazer.",
    );
  });
});

describe("exportOutfitImage", () => {
  const sampleBlob = new Blob(["png-bytes"], { type: "image/png" });

  function createMockDoc() {
    let clicked = false;
    let removed = false;
    const link = {
      href: "",
      download: "",
      click: () => {
        clicked = true;
      },
      remove: () => {
        removed = true;
      },
    };
    const doc = {
      createElement: () => link,
      body: { appendChild: () => {} },
    } as unknown as Document;
    return { doc, link, getClicked: () => clicked, getRemoved: () => removed };
  }

  test("uses Web Share API with PNG file-only payload when supported", async () => {
    let sharedData: ShareData | undefined;
    const outcome = await exportOutfitImage(sampleBlob, {
      nav: {
        canShare: (data) => Boolean(data?.files?.length),
        share: async (data) => {
          sharedData = data;
        },
      },
    });

    expect(outcome).toBe("shared");
    expect(Object.keys(sharedData ?? {})).toEqual(["files"]);
    expect(sharedData?.files?.[0]?.name).toBe("fashun-outfit.png");
    expect(sharedData?.files?.[0]?.type).toBe("image/png");
  });

  test("returns cancelled on AbortError without triggering download", async () => {
    const { doc, getClicked } = createMockDoc();
    const outcome = await exportOutfitImage(sampleBlob, {
      nav: {
        canShare: () => true,
        share: async () => {
          const err = new Error("User cancelled");
          err.name = "AbortError";
          throw err;
        },
      },
      doc,
      createObjectURL: () => "blob:mock",
      revokeObjectURL: () => {},
    });

    expect(outcome).toBe("cancelled");
    expect(getClicked()).toBe(false);
  });

  test("downloads fashun-outfit.png when Web Share is unavailable", async () => {
    const { doc, link, getClicked, getRemoved } = createMockDoc();
    const outcome = await exportOutfitImage(sampleBlob, {
      nav: {},
      doc,
      createObjectURL: () => "blob:outfit-1",
      revokeObjectURL: () => {},
    });

    expect(outcome).toBe("downloaded");
    expect(link.href).toBe("blob:outfit-1");
    expect(link.download).toBe("fashun-outfit.png");
    expect(getClicked()).toBe(true);
    expect(getRemoved()).toBe(true);
  });

  test("falls back to download when navigator.share rejects with NotAllowedError", async () => {
    const { doc, getClicked } = createMockDoc();
    const outcome = await exportOutfitImage(sampleBlob, {
      nav: {
        canShare: () => true,
        share: async () => {
          const err = new Error("Gesture expired");
          err.name = "NotAllowedError";
          throw err;
        },
      },
      doc,
      createObjectURL: () => "blob:outfit-2",
      revokeObjectURL: () => {},
    });

    expect(outcome).toBe("downloaded");
    expect(getClicked()).toBe(true);
  });
});
