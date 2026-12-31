import type { ColorSwatch } from "../api/client";
import { Icon } from "./Icon";

export function formatSlotLabel(slot: string): string {
  const labels: Record<string, string> = {
    headwear: "Headwear",
    base_top: "Base Top",
    mid_layer: "Mid Layer",
    outerwear: "Outerwear",
    bottom: "Bottom",
    one_piece: "One Piece",
    footwear: "Footwear",
    accessory: "Accessory",
  };
  if (labels[slot]) return labels[slot];
  return slot
    .split("_")
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

export function formatCategoryLabel(cat: string): string {
  return cat
    .split("_")
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

export const DEFAULT_CURRENCY = "CAD";

export const SUPPORTED_CURRENCIES = [
  "CAD",
  "USD",
  "EUR",
  "GBP",
  "AUD",
  "NZD",
  "CHF",
  "JPY",
  "CNY",
  "INR",
  "MXN",
  "BRL",
  "KRW",
  "SGD",
  "HKD",
  "SEK",
  "NOK",
  "DKK",
] as const;

export function formatPrice(cents?: number | null, currency?: string | null): string {
  if (cents == null || !Number.isFinite(cents)) {
    return "";
  }
  const code = (currency || DEFAULT_CURRENCY).toUpperCase();
  try {
    return new Intl.NumberFormat(undefined, {
      style: "currency",
      currency: code,
      maximumFractionDigits: cents % 100 === 0 ? 0 : 2,
    }).format(cents / 100);
  } catch {
    return `${code} ${(cents / 100).toFixed(2)}`;
  }
}

interface CutoutWellProps {
  src?: string | null;
  alt: string;
  className?: string;
  imgClassName?: string;
}

export function CutoutWell({ src, alt, className = "", imgClassName = "" }: CutoutWellProps) {
  return (
    <div
      className={`aspect-square relative flex items-center justify-center overflow-hidden rounded-lg bg-light-cutout-well dark:bg-dark-cutout-well cutout-lift-dark ${className}`}
    >
      {src ? (
        <img
          src={src}
          alt={alt}
          loading="lazy"
          decoding="async"
          className={`w-full h-full object-contain p-3 select-none ${imgClassName}`}
        />
      ) : (
        <Icon
          name="checkroom"
          className="w-8 h-8 text-light-on-surface-variant/60 dark:text-dark-on-surface-variant/60"
        />
      )}
    </div>
  );
}

interface SwatchPillProps {
  swatch: ColorSwatch;
  className?: string;
}

export function SwatchPill({ swatch, className = "" }: SwatchPillProps) {
  const hasOklch =
    swatch.l != null &&
    swatch.c != null &&
    swatch.h != null &&
    Number.isFinite(swatch.l) &&
    Number.isFinite(swatch.c) &&
    Number.isFinite(swatch.h);

  const label = swatch.family
    ? swatch.family.charAt(0).toUpperCase() + swatch.family.slice(1)
    : swatch.hex.toUpperCase();

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border border-light-outline dark:border-dark-outline bg-light-surface dark:bg-dark-surface px-2 py-0.5 text-[11px] font-medium text-light-on-surface dark:text-dark-on-surface ${className}`}
    >
      <span
        className="w-2.5 h-2.5 rounded-full border border-black/15 dark:border-white/20 shrink-0"
        style={{
          backgroundColor: hasOklch
            ? `oklch(${swatch.l!.toFixed(3)} ${swatch.c!.toFixed(3)} ${swatch.h!.toFixed(1)})`
            : swatch.hex,
        }}
        title={swatch.hex}
      />
      <span className="truncate">{label}</span>
    </span>
  );
}

interface ThrottlePillProps {
  onClick?: () => void;
  className?: string;
}

export function ThrottlePill({ onClick, className = "" }: ThrottlePillProps) {
  const baseClass =
    "inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium bg-light-warning-container text-light-on-warning-container dark:bg-dark-warning-container dark:text-dark-on-warning-container transition-opacity hover:opacity-90";

  if (onClick) {
    return (
      <button type="button" onClick={onClick} className={`${baseClass} cursor-pointer ${className}`}>
        <Icon name="bolt" className="w-3.5 h-3.5 shrink-0" />
        <span>Local Engine · Free-tier AI quota paused until reset</span>
      </button>
    );
  }

  return (
    <span className={`${baseClass} ${className}`}>
      <Icon name="bolt" className="w-3.5 h-3.5 shrink-0" />
      <span>Local Engine · Free-tier AI quota paused until reset</span>
    </span>
  );
}

interface VerdictBadgeProps {
  verdict: string;
  className?: string;
}

export function VerdictBadge({ verdict, className = "" }: VerdictBadgeProps) {
  const upper = verdict.toUpperCase();
  let tone =
    "bg-light-cutout-well text-light-on-surface-variant dark:bg-dark-cutout-well dark:text-dark-on-surface-variant";
  let label = upper.replace(/_/g, " ");

  if (upper === "STRONG_BUY") {
    tone =
      "bg-light-success-container text-light-on-success-container dark:bg-dark-success-container dark:text-dark-on-success-container";
    label = "Strong Buy";
  } else if (upper === "CONDITIONAL_BUY") {
    tone =
      "bg-light-warning-container text-light-on-warning-container dark:bg-dark-warning-container dark:text-dark-on-warning-container";
    label = "Conditional Buy";
  } else if (upper === "SKIP") {
    tone =
      "bg-light-error-container text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container";
    label = "Skip";
  }

  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold tracking-wide uppercase ${tone} ${className}`}
    >
      {label}
    </span>
  );
}
