# Fashun — Logo Guidelines

A compact usage guide for the **Fashun** (**Fashun Assistant**) brand identity.

## 1. The logo
- **Concept — The Draped F**: An architectural viewfinder frame (`Γ`) paired with a sweeping quarter-circle silk drape forms a quiet couture **F** — uniting garment-scanning precision with tactile fashion.
- **Versions**:
  - **Primary (horizontal lockup)**: Symbol left of the custom outlined `"Fashun"` wordmark. Use for headers, docs, and web banners.
  - **Stacked lockup**: Symbol optically centered above the wordmark. Use for square cards, splash screens, social covers, and packaging.
  - **Symbol only**: Standalone Draped F. Use for app icons, badges, avatars, and favicons.
  - **Wordmark only**: Custom outlined `"Fashun"` lettering (zero live `<text>` dependencies). Use when space is short and the symbol is already present.
- **Which file to use**:
  - `brand/digital/*.svg` for web, apps, slides, and vector tools (RGB).
  - `brand/digital/*.png` for quick transparent raster placement (512 / 1024 / 1200 px).
  - `brand/web-icons/*` for favicons, Apple touch icons, and PWA manifests (already installed in `frontend/public/`).
  - For print production, supply the master SVG converted to CMYK or spot Pantone in a vector editor and proof against physical swatches.

## 2. Clear space
Keep a minimum clear zone of **1 × stem width** (`w`) around every edge of the logo, where `w` equals the vertical stem thickness of the Draped F symbol (**48 / 256 ≈ 18.75%** of the symbol canvas height, or roughly the stroke width of the `F` in the wordmark). The clear zone scales proportionally with the logo — never use a fixed pixel or millimeter gap.

## 3. Minimum size
| Version | Screen | Print | Notes |
|---|---|---|---|
| Horizontal lockup | `96 px` wide | `25 mm` wide | Below this, switch to the symbol alone |
| Stacked lockup | `80 px` wide | `22 mm` wide | Keep generous breathing room |
| Wordmark only | `72 px` wide | `20 mm` wide | Outlined custom paths |
| Symbol (standard) | `24 px` | `6 mm` | Use `fashun-symbol.svg` |
| Symbol (small-size cut) | `16 px` | `4 mm` | Use `fashun-symbol-small.svg` / `favicon.svg` (wider 24-unit stem-to-drape gap) |

## 4. Colour — Warm Stone Monochrome
The identity stays intentionally monochrome so colorful scanned garment cutouts always remain the sole chromatic focal point inside the app.

| Name | HEX | RGB | CMYK (approx.) | Pantone (approx.) | Contrast vs `#FAFAF9` | Use |
|---|---|---|---|---|---|---|
| Espresso Ink (Primary) | `#1C1917` | `28 25 23` | `0 11 18 89` | Black 7 C / 419 C | `16.9:1` | Primary logo, light-mode badge tile, app icon background |
| Warm Alabaster | `#FAFAF9` | `250 250 249` | `0 0 0 2` | — | — | Light canvas, reversed symbol inside `#1C1917` tiles |
| Warm Chalk | `#F5F5F4` | `245 245 244` | `0 0 0 4` | — | — | Dark-mode reversed symbol & primary tile |
| Deep Obsidian | `#0C0A09` | `12 10 9` | `0 17 25 95` | — | — | Dark-mode background canvas |
| Pure Black / White | `#000000` / `#FFFFFF` | `0 0 0` / `255 255 255` | `0 0 0 100` / `0 0 0 0` | — | `21.0:1` | Single-color print, laser etch, legal docs, overlays |

*(Pantone and CMYK equivalents are approximations — verify against physical swatch books before offset or woven-label production.)*

**Approved logo / background pairs**:
- Espresso Ink (`#1C1917`) on Warm Alabaster (`#FAFAF9`), pure white, or light neutral stone (`#F5F5F4`).
- Reversed White (`#FFFFFF`) or Warm Chalk (`#F5F5F4`) on Espresso Ink (`#1C1917`), Deep Obsidian (`#0C0A09`), or calm dark photography.
- **Irradiation note**: Always use the optically thinned reversed files (`*-white.svg`, `*-chalk.svg`, `BrandSymbol reversed`) on dark grounds — strokes are reduced by ~4% so the white shape reads at the exact same optical weight as the dark mark.

## 5. Typography
- **Wordmark**: Custom geometric-humanist sans constructed as pure outlined vector `<path>` shapes (zero installed font dependency). Cap height `116`, x-height `86`, stem `17.5–18.5`, optically thinned horizontals, and optical overshoot on round bowls (`a`, `s`, `u`).
- **UI & Headlines**: System geometric-humanist sans stack (`--font-headline`: `ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`) paired with editorial serif (`--font-display`: `ui-serif, Georgia, Cambria, "Times New Roman", Times, serif`) for display accents.

## 6. Don'ts
- Don't stretch, squash, shear, or rotate the symbol or wordmark.
- Don't recolor outside the Warm Stone monochrome palette or apply gradients, drop shadows, glows, or outlines.
- Don't rearrange, rescale, or tighten the gap between the symbol and wordmark inside lockups.
- Don't place the standard (unthinned) mark on dark backgrounds or busy photography without an approved container tile.
- Don't re-type `"Fashun"` in a stock font to recreate the wordmark — always use the outlined master SVGs.

## 7. File Inventory
```text
brand/
├── BRAND_GUIDELINES.md
├── presentation-spec.json
├── presentation-board.html
├── digital/
│   ├── fashun-symbol.svg                    # Primary #1C1917 (256x256, 11 anchors)
│   ├── fashun-symbol-black.svg              # Pure #000000
│   ├── fashun-symbol-white.svg              # Thinned reversed #FFFFFF
│   ├── fashun-symbol-chalk.svg              # Thinned reversed #F5F5F4 (dark UI)
│   ├── fashun-symbol-currentcolor.svg       # CSS currentColor
│   ├── fashun-symbol-small.svg              # Small-size cut (wider gap for 16–24 px)
│   ├── fashun-symbol-app-icon.svg           # Rounded #1C1917 tile + #FAFAF9 mark
│   ├── fashun-logo-horizontal.svg           # Primary horizontal lockup (#1C1917)
│   ├── fashun-logo-horizontal-white.svg     # Reversed horizontal lockup (#FFFFFF)
│   ├── fashun-logo-horizontal-black.svg     # Pure black horizontal lockup (#000000)
│   ├── fashun-logo-stacked.svg              # Stacked lockup (#1C1917)
│   ├── fashun-logo-stacked-white.svg        # Reversed stacked lockup (#FFFFFF)
│   ├── fashun-wordmark.svg                  # Outlined wordmark (#1C1917)
│   ├── fashun-wordmark-white.svg            # Reversed outlined wordmark (#FFFFFF)
│   ├── fashun-symbol-{512,1024}.png
│   ├── fashun-symbol-app-icon-{512,1024}.png
│   ├── fashun-logo-horizontal-1200.png
│   └── fashun-logo-stacked-1024.png
└── web-icons/
    ├── favicon.svg                          # Adaptive light/dark small-size favicon
    ├── favicon.ico                          # Multi-size 16/32/48 px ICO
    ├── favicon-{16,32,48}.png
    ├── apple-touch-icon.png                 # 180x180 full-bleed #1C1917 tile
    ├── icon-192.png                         # 192x192 PWA icon
    ├── icon-512.png                         # 512x512 PWA icon
    └── icon-maskable-512.png                # 512x512 maskable (50% safe zone)
```

## 8. Handover Notes
- **Verification**: All SVGs in `brand/digital/` are pure vector paths with zero `<text>`, `<image>`, filters, or gradients. See audit results from `svg_audit.py` and rendered PNG checks.
- **Optical refinements applied**:
  - Stem-to-drape negative-space gap widened from `18` to `24` units on `fashun-symbol-small.svg` and `favicon.svg` so the counter stays crisp at `16 px`.
  - Strokes thinned by ~`4%` on reversed white/chalk files and inside `#1C1917` tiles to offset irradiation bloom.
  - Slight optical right shift (`+1.8%`) and upward shift (`-1.0%`) inside square/app-icon tiles to counter left-heavy vertical stem mass.
- **Legal disclaimer**: This design delivery does not include trademark clearance. Before public commercial launch or trademark registration, run a formal trademark database search and reverse-image search in your target jurisdictions.
