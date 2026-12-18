# DESIGN.md — Isyarat (BISINDO Vision AI Studio)

## 1. Aesthetic Direction
**Style Archetype:** Clean Architectural Grid × Minimalist Warm Editorial (Mistral-inspired).  
Calm, airy, and uncluttered — letting the live vision stage, sign classification, and model telemetry breathe without visual noise, nested boxes, or heavy chrome.

## 2. Core Design Principles
- **Whitespace First:** Generous breathing room, crisp hierarchy, and progressive disclosure (tabbed detail views instead of stacking every metric simultaneously).
- **Architectural Hairline Grid:** Structural separation via exact `1px` hairlines (`#E6E4DC`) and continuous vertical page rails with delicate `3px` square registration dots at key intersections — zero heavy drop shadows, zero glowing gradients, zero bubbly radii.
- **Sharp Precision Geometry:** `0px` structural corners on headers, grids, primary buttons, and panels; subtle `2px–4px` micro-radius only on small inline chips and inputs.
- **Restrained Accent Palette:** 95% warm ivory paper (`#FAF9F5`), pure white surfaces (`#FFFFFF`), and crisp ink (`#141413`). Solid deep ink for primary actions; warm sunburst amber (`#FFAF00`) and signal vermilion (`#FA500F`) reserved sparingly for active states and subtle brand accents.

## 3. System Tokens
### Typography
- **Primary & Display Sans:** `Geist`, fallback `-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif` (clean neo-grotesque geometry, tight `-0.03em` display tracking, calm `400–500` heading weights).
- **Technical / Tabular Mono:** `Geist Mono`, fallback `ui-monospace, SFMono-Regular, Consolas, monospace` (`font-variant-numeric: tabular-nums`).

### Color System
- **Light Theme (Warm Ivory — Default):**
  - Canvas: `#FAF9F5` | Pure Surface: `#FFFFFF` | Soft Inset: `#F4F2EC` | Hover: `#EFECE4`
  - Hairline Border: `#E6E4DC` | Strong Rule: `#D3CFC4`
  - Ink Primary: `#141413` | Secondary: `#5C5A54` | Muted: `#8A877F`
  - Primary Action: `#141413` (solid ink with `#FFFFFF` text)
  - Brand Accents: Signal Orange `#FA500F`, Sunburst Amber `#FFAF00`
  - Semantics: Valid `#157347`, Caution `#A16207`, Error `#C83226`
- **Dark Theme (Clean Charcoal):**
  - Canvas: `#111110` | Surface: `#171614` | Inset: `#1E1D1A`
  - Hairline Border: `#2A2926` | Strong Rule: `#3D3B36`
  - Ink Primary: `#F5F4F0` | Secondary: `#A8A59E` | Muted: `#75726B`
  - Accent: `#FF682C` | Amber: `#FFB81C`

### Accessibility & Craft
- Minimum `4.5:1` text contrast across both themes.
- Crisp `1.5px` stroke inline SVG icons with `aria-hidden="true"`.
- Full keyboard navigation and visible `:focus-visible` outlines.
