import { blobUrl, type Garment } from "../api/client";
import { DRAPED_F_THIN } from "../components/BrandMark";
import { decodeBlob, type DecodedImage } from "./image";

export const SHARE_WIDTH = 1080;
export const SHARE_HEIGHT = 1350;
export const CARD_PADDING = 56;
export const GRID_GAP = 28;
export const FOOTER_HEIGHT = 136;
export const TILE_RADIUS = 28;
export const TILE_INNER_PAD = 24;

export type ShareGarment = Pick<Garment, "name" | "cutout_image_key" | "thumb_image_key">;

export interface TileRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type ShareOutcome = "shared" | "downloaded" | "cancelled";

export interface ShareNavigator {
  canShare?: (data?: ShareData) => boolean;
  share?: (data?: ShareData) => Promise<void>;
}

interface SharePalette {
  bg: string;
  tile: string;
  tileOutline: string;
  primary: string;
  onPrimary: string;
  isDark: boolean;
}

const LIGHT_PALETTE: SharePalette = {
  bg: "#fafaf9",
  tile: "#f5f5f4",
  tileOutline: "#e7e5e4",
  primary: "#1c1917",
  onPrimary: "#fafaf9",
  isDark: false,
};

const DARK_PALETTE: SharePalette = {
  bg: "#0c0a09",
  tile: "#292524",
  tileOutline: "#44403c",
  primary: "#f5f5f4",
  onPrimary: "#0c0a09",
  isDark: true,
};

export function computeOutfitGridLayout(
  count: number,
  area: TileRect,
  gap = GRID_GAP,
): TileRect[] {
  if (count <= 0) return [];
  const cols = count <= 2 ? 1 : count <= 6 ? 2 : 3;
  const rows = Math.ceil(count / cols);
  const tileW = (area.width - gap * (cols - 1)) / cols;
  const tileH = (area.height - gap * (rows - 1)) / rows;

  const rects: TileRect[] = [];
  for (let i = 0; i < count; i++) {
    const row = Math.floor(i / cols);
    const col = i % cols;
    const isLastRow = row === rows - 1;
    const itemsInRow = isLastRow ? count - row * cols : cols;
    const rowWidth = itemsInRow * tileW + (itemsInRow - 1) * gap;
    const startX = area.x + (area.width - rowWidth) / 2;
    rects.push({
      x: startX + col * (tileW + gap),
      y: area.y + row * (tileH + gap),
      width: tileW,
      height: tileH,
    });
  }
  return rects;
}

export function fitRect(
  srcW: number,
  srcH: number,
  box: TileRect,
  pad = TILE_INNER_PAD,
): TileRect {
  const innerW = Math.max(0, box.width - pad * 2);
  const innerH = Math.max(0, box.height - pad * 2);
  if (srcW <= 0 || srcH <= 0 || innerW <= 0 || innerH <= 0) {
    return { x: box.x + pad, y: box.y + pad, width: 0, height: 0 };
  }
  const scale = Math.min(innerW / srcW, innerH / srcH);
  const width = srcW * scale;
  const height = srcH * scale;
  return {
    x: box.x + pad + (innerW - width) / 2,
    y: box.y + pad + (innerH - height) / 2,
    width,
    height,
  };
}

async function tryFetchBlob(key: string, fetchImpl: typeof fetch): Promise<Blob | null> {
  if (!key) return null;
  try {
    const resp = await fetchImpl(blobUrl(key), { credentials: "include" });
    if (!resp.ok) return null;
    const blob = await resp.blob();
    return blob.size > 0 ? blob : null;
  } catch {
    return null;
  }
}

export async function fetchGarmentImageBlob(
  garment: ShareGarment,
  fetchImpl: typeof fetch = fetch,
): Promise<Blob> {
  const cutout = await tryFetchBlob(garment.cutout_image_key, fetchImpl);
  if (cutout) return cutout;

  if (garment.thumb_image_key && garment.thumb_image_key !== garment.cutout_image_key) {
    const thumb = await tryFetchBlob(garment.thumb_image_key, fetchImpl);
    if (thumb) return thumb;
  }

  throw new Error(`Could not load image for ${garment.name}.`);
}

function traceRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

export async function renderOutfitShareImage(
  garments: ShareGarment[],
  options: {
    dark?: boolean;
    fetchImpl?: typeof fetch;
    decodeImpl?: (blob: Blob) => Promise<DecodedImage>;
  } = {},
): Promise<Blob> {
  if (garments.length === 0) {
    throw new Error("No garments to share.");
  }
  if (typeof document === "undefined") {
    throw new Error("Canvas is unavailable in this environment.");
  }

  const isDark =
    options.dark ??
    Boolean(
      typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-color-scheme: dark)").matches,
    );
  const palette = isDark ? DARK_PALETTE : LIGHT_PALETTE;
  const fetchImpl = options.fetchImpl ?? fetch;
  const decodeImpl = options.decodeImpl ?? decodeBlob;

  const blobs = await Promise.all(garments.map((g) => fetchGarmentImageBlob(g, fetchImpl)));
  const decoded: (DecodedImage | null)[] = [];
  try {
    const results = await Promise.allSettled(blobs.map((b) => decodeImpl(b)));
    for (const res of results) {
      if (res.status === "fulfilled") {
        decoded.push(res.value);
      } else {
        decoded.push(null);
      }
    }
    const failedIdx = decoded.findIndex((d) => d === null);
    if (failedIdx !== -1) {
      throw new Error(`Could not decode image for ${garments[failedIdx].name}.`);
    }

    const canvas = document.createElement("canvas");
    canvas.width = SHARE_WIDTH;
    canvas.height = SHARE_HEIGHT;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Could not initialize canvas context.");
    }

    // Card background
    ctx.fillStyle = palette.bg;
    ctx.fillRect(0, 0, SHARE_WIDTH, SHARE_HEIGHT);

    // Garment cutout-well grid
    const gridArea: TileRect = {
      x: CARD_PADDING,
      y: CARD_PADDING,
      width: SHARE_WIDTH - CARD_PADDING * 2,
      height: SHARE_HEIGHT - CARD_PADDING - FOOTER_HEIGHT,
    };
    const tiles = computeOutfitGridLayout(garments.length, gridArea);

    for (let i = 0; i < tiles.length; i++) {
      const tile = tiles[i];
      const img = decoded[i]!;

      traceRoundedRect(ctx, tile.x, tile.y, tile.width, tile.height, TILE_RADIUS);
      ctx.fillStyle = palette.tile;
      ctx.fill();

      ctx.save();
      ctx.clip();

      if (palette.isDark) {
        const cx = tile.x + tile.width * 0.5;
        const cy = tile.y + tile.height * 0.45;
        const rad = Math.max(tile.width, tile.height) * 0.78;
        const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, rad);
        grad.addColorStop(0, "rgba(255, 255, 255, 0.08)");
        grad.addColorStop(0.48, "rgba(255, 255, 255, 0.02)");
        grad.addColorStop(1, "rgba(41, 37, 36, 0)");
        ctx.fillStyle = grad;
        ctx.fillRect(tile.x, tile.y, tile.width, tile.height);
      }

      const dest = fitRect(img.width, img.height, tile);
      if (dest.width > 0 && dest.height > 0) {
        ctx.drawImage(img.source, dest.x, dest.y, dest.width, dest.height);
      }
      ctx.restore();

      traceRoundedRect(ctx, tile.x, tile.y, tile.width, tile.height, TILE_RADIUS);
      ctx.strokeStyle = palette.tileOutline;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // Bottom branding footer: Draped-F badge + "Fashun" wordmark
    const footerCenterY = SHARE_HEIGHT - FOOTER_HEIGHT / 2;
    const badgeSize = 52;
    const lockupGap = 16;
    const wordmark = "Fashun";
    ctx.font =
      '600 36px ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    const textWidth = ctx.measureText(wordmark).width;
    const totalW = badgeSize + lockupGap + textWidth;
    const badgeX = (SHARE_WIDTH - totalW) / 2;
    const badgeY = footerCenterY - badgeSize / 2;

    traceRoundedRect(ctx, badgeX, badgeY, badgeSize, badgeSize, 12);
    ctx.fillStyle = palette.primary;
    ctx.fill();

    if (typeof Path2D !== "undefined") {
      const glyphSize = 30;
      const glyphOffset = (badgeSize - glyphSize) / 2;
      const scale = glyphSize / 256;
      ctx.save();
      ctx.translate(badgeX + glyphOffset, badgeY + glyphOffset);
      ctx.scale(scale, scale);
      ctx.fillStyle = palette.onPrimary;
      ctx.fill(new Path2D(DRAPED_F_THIN));
      ctx.restore();
    }

    ctx.fillStyle = palette.primary;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillText(wordmark, badgeX + badgeSize + lockupGap, footerCenterY + 1);

    const pngBlob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob((b) => resolve(b), "image/png");
    });
    if (!pngBlob) {
      throw new Error("Could not export outfit image.");
    }
    return pngBlob;
  } finally {
    for (const item of decoded) {
      item?.cleanup();
    }
  }
}

export async function exportOutfitImage(
  blob: Blob,
  deps: {
    nav?: ShareNavigator;
    doc?: Document;
    createObjectURL?: (b: Blob) => string;
    revokeObjectURL?: (u: string) => void;
  } = {},
): Promise<ShareOutcome> {
  const filename = "fashun-outfit.png";
  const nav = deps.nav ?? (typeof navigator !== "undefined" ? navigator : undefined);
  const file = new File([blob], filename, { type: "image/png" });

  if (nav?.share && typeof nav.canShare === "function" && nav.canShare({ files: [file] })) {
    try {
      await nav.share({ files: [file] });
      return "shared";
    } catch (err) {
      if ((err as { name?: string })?.name === "AbortError") {
        return "cancelled";
      }
      // Fall through to PNG download if OS share fails (e.g. NotAllowedError after slow fetch)
    }
  }

  const doc = deps.doc ?? (typeof document !== "undefined" ? document : undefined);
  if (!doc) {
    throw new Error("Sharing is unavailable in this environment.");
  }
  const createUrl = deps.createObjectURL ?? URL.createObjectURL;
  const revokeUrl = deps.revokeObjectURL ?? URL.revokeObjectURL;

  const url = createUrl(blob);
  const link = doc.createElement("a");
  link.href = url;
  link.download = filename;
  doc.body?.appendChild(link);
  link.click();
  link.remove?.();
  setTimeout(() => revokeUrl(url), 1000);
  return "downloaded";
}

export async function shareOutfit(
  garments: ShareGarment[],
  options?: Parameters<typeof renderOutfitShareImage>[1],
): Promise<ShareOutcome> {
  const blob = await renderOutfitShareImage(garments, options);
  return exportOutfitImage(blob);
}
