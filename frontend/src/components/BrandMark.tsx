export interface BrandSymbolProps {
  className?: string;
  opticalSize?: "default" | "small";
  reversed?: boolean;
  decorative?: boolean;
}

export const DRAPED_F_STANDARD =
  "M 48 26 H 208 V 70 H 96 V 226 H 48 Z M 114 102 H 194 A 80 80 0 0 1 114 182 Z";

export const DRAPED_F_THIN =
  "M 49 27 H 207 V 69 H 95 V 225 H 49 Z M 115 103 H 193 A 78 78 0 0 1 115 181 Z";

const DRAPED_F_SMALL =
  "M 36 18 H 220 V 66 H 88 V 234 H 36 Z M 112 102 H 200 A 88 88 0 0 1 112 190 Z";

export function BrandSymbol({
  className = "h-6 w-6",
  opticalSize = "default",
  reversed = false,
  decorative = false,
}: BrandSymbolProps) {
  const pathData =
    opticalSize === "small"
      ? DRAPED_F_SMALL
      : reversed
        ? DRAPED_F_THIN
        : DRAPED_F_STANDARD;

  return (
    <svg
      viewBox="0 0 256 256"
      fill="currentColor"
      className={className}
      aria-hidden={decorative ? true : undefined}
      role={decorative ? undefined : "img"}
      aria-label={decorative ? undefined : "Fashun logo"}
    >
      <path d={pathData} />
    </svg>
  );
}

export interface BrandBadgeProps {
  size?: "md" | "lg";
  className?: string;
  decorative?: boolean;
}

export function BrandBadge({
  size = "lg",
  className = "",
  decorative = true,
}: BrandBadgeProps) {
  const isMd = size === "md";
  return (
    <div
      className={`flex shrink-0 items-center justify-center bg-light-primary text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary ${
        isMd ? "h-9 w-9 rounded-lg" : "h-12 w-12 rounded-xl"
      } ${className}`.trim()}
      aria-hidden={decorative ? true : undefined}
    >
      <BrandSymbol
        className={isMd ? "h-5 w-5" : "h-7 w-7"}
        opticalSize={isMd ? "small" : "default"}
        reversed
        decorative
      />
    </div>
  );
}
