import type { CropBox } from "../api/client";

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(Math.max(value, min), max);
}

/**
 * Clamp a normalized crop box so x,y are in [0, 0.95], w,h are in [0.05, 1],
 * and x + w <= 1, y + h <= 1.
 */
export function clampCropBox(box: CropBox): CropBox {
  const x = clamp(box.x, 0, 0.95);
  const y = clamp(box.y, 0, 0.95);
  const maxW = 1 - x;
  const maxH = 1 - y;
  const w = clamp(Number.isFinite(box.w) ? box.w : 1, 0.05, maxW);
  const h = clamp(Number.isFinite(box.h) ? box.h : 1, 0.05, maxH);
  return { x, y, w, h };
}

export interface DecodedImage {
  source: CanvasImageSource;
  width: number;
  height: number;
  cleanup: () => void;
}

export async function decodeBlob(file: Blob): Promise<DecodedImage> {
  if (typeof createImageBitmap === "function") {
    try {
      const bitmap = await createImageBitmap(file);
      return {
        source: bitmap,
        width: bitmap.width,
        height: bitmap.height,
        cleanup: () => bitmap.close(),
      };
    } catch {
      // Fallback to <img> element (e.g. Safari edge cases)
    }
  }

  return new Promise<DecodedImage>((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      resolve({
        source: img,
        width: img.naturalWidth || img.width,
        height: img.naturalHeight || img.height,
        cleanup: () => URL.revokeObjectURL(url),
      });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Failed to decode image"));
    };
    img.src = url;
  });
}

const SMALL_KEEP_BYTES = 1.5 * 1024 * 1024;

/**
 * Downscales large or HEIC/HEIF camera images into a JPEG capped at `maxEdge` px
 * so uploads pass backend MIME sniffing (JPEG/PNG/WebP/AVIF). Preserves small
 * PNG/WebP blobs as-is to keep transparency, and falls back to the original
 * blob if decoding fails cleanly.
 */
export async function normalizeImageForUpload(file: Blob, maxEdge = 1600): Promise<Blob> {
  if (typeof document === "undefined") {
    return file;
  }

  const mime = (file.type || "").toLowerCase();
  const isAlphaFriendly = mime === "image/webp" || mime === "image/png";

  let decoded: DecodedImage | null = null;
  try {
    decoded = await decodeBlob(file);
    const { width, height } = decoded;
    if (width <= 0 || height <= 0) {
      return file;
    }

    const longest = Math.max(width, height);
    if (isAlphaFriendly && longest <= maxEdge && file.size <= SMALL_KEEP_BYTES) {
      return file;
    }

    const scale = longest > maxEdge ? maxEdge / longest : 1;
    const targetW = Math.max(1, Math.round(width * scale));
    const targetH = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return file;
    }

    ctx.drawImage(decoded.source, 0, 0, targetW, targetH);

    const blob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob((b) => resolve(b), "image/jpeg", 0.9);
    });
    return blob ?? file;
  } catch {
    return file;
  } finally {
    decoded?.cleanup();
  }
}
