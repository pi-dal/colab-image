---
name: Colab Studio
description: Token-driven light/dark media workbench built on the @antfu/design devtools vocabulary
colors:
  botanical-primary: "#3f7535"
  botanical-primary-hover: "#35642c"
  botanical-active-dark: "#8ad07e"
  botanical-active-light: "#2e5d26"
  obsidian-canvas: "#141414"
  obsidian-rail: "#101010"
  obsidian-sunken: "rgba(0, 0, 0, 0.45)"
  obsidian-pill-active: "rgba(255, 255, 255, 0.10)"
  cinema-well: "#0a0a0a"
  daylight-canvas: "#ffffff"
  daylight-rail: "#f6f6f6"
  ink-dark: "#e5e5e5"
  ink-muted-dark: "#a3a3a3"
  ink-faint-dark: "#9a9a9a"
  ink-light: "#262626"
  ink-muted-light: "#525252"
  ink-faint-light: "#5f5f5f"
  hairline-border: "rgba(153, 153, 153, 0.16)"
  severity-low: "#a6d878"
  severity-medium: "#f3c366"
  severity-critical: "#fca5a5"
typography:
  headline:
    fontFamily: "DM Sans, ui-sans-serif, system-ui, -apple-system, PingFang SC, Noto Sans SC, sans-serif"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: 1.35
    letterSpacing: "-0.01em"
  title:
    fontFamily: "DM Sans, ui-sans-serif, system-ui, -apple-system, PingFang SC, Noto Sans SC, sans-serif"
    fontSize: "14px"
    fontWeight: 600
    lineHeight: 1.4
  body:
    fontFamily: "DM Sans, ui-sans-serif, system-ui, -apple-system, PingFang SC, Noto Sans SC, sans-serif"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.55
  label:
    fontFamily: "DM Sans, ui-sans-serif, system-ui, -apple-system, PingFang SC, Noto Sans SC, sans-serif"
    fontSize: "12px"
    fontWeight: 500
    lineHeight: 1.4
  mono:
    fontFamily: "DM Mono, ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
    fontSize: "12px"
    fontWeight: 500
    lineHeight: 1.45
rounded:
  sm: "5px"
  md: "6px"
  lg: "10px"
  card: "12px"
  pill: "9999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
components:
  button-primary:
    backgroundColor: "{colors.botanical-primary}"
    textColor: "{colors.daylight-canvas}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "0 14px"
    height: "36px"
  button-primary-hover:
    backgroundColor: "{colors.botanical-primary-hover}"
  button-action:
    backgroundColor: "transparent"
    textColor: "{colors.ink-dark}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "0 10px"
    height: "30px"
  button-text:
    backgroundColor: "transparent"
    textColor: "{colors.ink-muted-dark}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "0 8px"
    height: "30px"
  badge:
    backgroundColor: "rgba(255, 255, 255, 0.055)"
    textColor: "{colors.ink-muted-dark}"
    typography: "{typography.mono}"
    rounded: "{rounded.sm}"
    padding: "3px 8px"
  card:
    backgroundColor: "rgba(255, 255, 255, 0.035)"
    textColor: "{colors.ink-dark}"
    rounded: "{rounded.card}"
    padding: "14px"
  input:
    backgroundColor: "rgba(255, 255, 255, 0.035)"
    textColor: "{colors.ink-dark}"
    typography: "{typography.body}"
    rounded: "{rounded.md}"
    padding: "7px 10px"
---

# Design System: Colab Studio

## Overview

**Creative North Star: "The Devtools Screening Room"**

Colab Studio pairs the dense, low-noise operational rigor of `@antfu/design` developer tools with a color-neutral media screening room. Instead of tinted espresso dark themes, decorative gradients, or nested card-in-card chrome, the surface relies on neutral alpha compositing, 1px hairline dividers, and strict light/dark token parity so portrait skin tones, lighting, and 24fps video frames render without color cast.

Controls stay quiet until needed. Every workspace exposes one unmistakable primary action while folding ComfyUI and MiniMax-H3 engine parameters into compact progressive accordions. Numbers, durations, resolutions, seeds, and cloud GPU states align in monospaced tabular figures so operational cost and progress scan at a glance.

**Key Characteristics:**
- Full light and dark mode parity driven exclusively by semantic CSS custom properties with zero hard-coded component hexes.
- Alpha-layered surfaces (`bg-raised` and dark-recessed `bg-sunken`) over neutral `#141414` / `#ffffff` grounds with subtle 16px dot-grid media stages.
- Peer-aligned action primitives (`btn-action`, `btn-primary`, `btn-text`) sharing identical box geometry and uniform 1.65px stroke SVG icons.
- Progressive disclosure via bordered accordions that keep low-level diffusion parameters accessible without crowding primary task inputs.

## Colors

The palette pairs neutral darkroom/daylight grays with a single botanical green accent and a semantic severity scale.

### Primary
- **Botanical Primary** (`#3f7535`): Reserved exclusively for the single primary submit CTA in a composer pane and active progress fills, maintaining ≥ 5.3:1 contrast against white labels in both themes.
- **Botanical Active** (`#8ad07e` dark / `#2e5d26` light): Highlights active workspace tabs, locked reference chips, and active toggle states over a translucent `rgba(138, 208, 126, 0.13)` tint.

### Neutral
- **Obsidian & Daylight Canvas** (`#141414` dark / `#ffffff` light): Primary screening stage ground, overlaid with a subtle 16px radial dot pattern (`--c-dots`).
- **Composer Rail & Recessed Wells** (`#101010` dark / `#f6f6f6` light rail, with `rgba(0, 0, 0, 0.45)` dark / `rgba(0, 0, 0, 0.05)` light `--c-bg-sunken` tracks): Ensures true physical depth polarity (`sunken < secondary < base < raised < pill-active`) in both themes.
- **Cinema Well** (`#0a0a0a` dark / `#161616` light): Dedicated neutral matte behind HTML5 video viewports so portrait clips never display washed-out letterbox bars.
- **Three-Tier Ink Ramp** (`--c-text-base`, `--c-text-muted`, `--c-text-faint`): Most labels and metadata sit in muted ink, reserving base ink for primary content and faint ink (≥ 4.5:1 contrast) for placeholders and hints.
- **Hairline Border** (`rgba(153, 153, 153, 0.16)` dark / `rgba(120, 120, 120, 0.20)` light): Whisper-thin structural separation across panes, cards, and inputs.

### Named Rules
**The Token Parity Rule.** Never write a literal hex or RGB color inside a component rule or template string; every color resolves through a root semantic token with verified light and dark counterparts.

**The Single Primary Rule.** At most one `btn-primary` filled green button may appear in any active composer context; adjacent peer actions use `btn-action` or `btn-text`.

## Typography

**Display Font:** Self-hosted DM Sans (`/static/fonts/dm-sans-latin.woff2`, with system-ui, PingFang SC, Noto Sans SC fallbacks)
**Body Font:** Self-hosted DM Sans (`/static/fonts/dm-sans-latin.woff2`, with system-ui, PingFang SC, Noto Sans SC fallbacks)
**Label/Mono Font:** Self-hosted DM Mono (`/static/fonts/dm-mono-400-latin.woff2` & `500`, with ui-monospace, SFMono-Regular, Menlo fallbacks)

**Character:** Tight, unpretentious UI sans-serif hierarchy (1.12x step ratio) paired with tabular monospaced technical readouts so Chinese prose, English prompts, and numeric telemetry coexist cleanly.

### Hierarchy
- **Headline** (600, 15px, 1.35): Workspace composer titles (`有声视频生成`, `小说选章生图`), tracked at `-0.01em`.
- **Title** (600, 14px, 1.4): Stage section headers and brand wordmark.
- **Body** (400, 13px, 1.55): Prompt textareas, generated prompt readouts, and empty-state guidance (capped at 52–72ch).
- **Label** (500, 12px, 1.4): Field labels, buttons, segmented tabs, and accordion summaries.
- **Mono** (500, 12px, 1.45): Resolutions (`640×832`), frame counts (`124f`), seeds, percentages, character counts, and GPU telemetry with `font-variant-numeric: tabular-nums`.

### Named Rules
**The Tabular Telemetry Rule.** Every numeric measurement, resolution, duration, seed, byte size, and progress counter must apply `font-mono` and `tabular-nums` so digits never jitter during live polling.

**The Dash Ban Rule.** Never use em-dashes (`—` or `——`) in UI labels, tooltips, or status microcopy; write short declarative clauses separated by middle dots (`·`) or colons.

## Layout

The application uses a full-viewport structural chrome shell rather than floating centered cards:
- **Sticky Glass Toolbar** (min-height `48px`, `16px` horizontal padding) pinned at top (`--z-nav: 30`) with `backdrop-filter: blur(12px)`, followed by a flush **Telemetry Strip** (`6px 16px` padding) carrying live cloud job status and inline progress.
- **Two-Pane Split Workbench**: A `400px` fixed left composer rail (`bg-secondary`, `18px 16px` padding, `14px` vertical stack gap) separated by a `1px` hairline from a fluid right screening stage (`bg-base` + `bg-dots`, `20px 24px` padding).
- **Responsive Collapse**: Below `1024px`, the two-pane workbench stacks vertically into a single fluid column (`1fr`). Below `640px`, the sticky topbar compacts into a 2-row grid (single-line wordmark + compact `34px` icon actions on row 1, equal 4-column `34px` workspace tabs on row 2), interactive controls expand to `32px–36px` touch heights, and character cards collapse to single-column width with zero horizontal overflow at `390px`.

## Elevation & Depth

Surfaces are flat at rest. Hierarchy comes from alpha surface compositing (`bg-raised` cards and inputs over `bg-base`/`bg-secondary`, and `bg-sunken` recessed tracks for segmented controls and dropzones) bounded by `1px` hairline borders. Box shadows are prohibited on in-flow cards and reserved strictly for floating modal and lightbox overlays.

### Shadow Vocabulary
- **Overlay Elevation** (`box-shadow: 0 16px 40px rgba(0, 0, 0, 0.16)` light / `0 20px 48px rgba(0, 0, 0, 0.56)` dark): Applied exclusively to `.picker-modal` dialogs and `.lightbox` full-resolution previews over blurred backdrops.

### Named Rules
**The Alpha Nesting Rule.** Nested in-flow containers (cards, inputs, accordions) must use translucent `bg-raised` or `bg-sunken` tokens rather than opaque `bg-base`, and may never nest a bordered card inside another bordered card.

## Shapes

- **Compact Control Radii** (`5px` sm, `6px` md): Buttons, inputs, selects, badges, and segmented control pills use tight `5px–6px` corners for crisp devtools alignment.
- **Media & Card Radii** (`10px` lg, `12px` card): Video viewports, dropzones, and single-level asset cards use `10px–12px` corners.
- **Pill Geometry** (`9999px`): Restricted to the live GPU status pill, style preset chips, and circular `32px × 32px` icon buttons.
- **Borders**: Uniform `1px solid` hairlines (`1px dashed` on empty dropzones and empty states); thick side stripes (`border-left` > 1px) are forbidden.

## Components

### Buttons
- **Shape:** Tight `6px` radius with a `1px` border box across all variants so mixed button rows align seamlessly.
- **Primary (`btn-primary`):** Botanical green fill (`#3f7535`) with white bold text; full-width `36px` height (`btn-submit`) for primary form submission, `30px` inline.
- **Hover / Focus:** Darkens to `#35642c` on hover; `:focus-visible` renders a `2px solid var(--c-ring)` outline with `1px` offset.
- **Action & Text (`btn-action`, `btn-text`):** `30px` height (`26px` for `btn-sm`); `btn-action` carries `--c-border-base` at `0.86` resting opacity lifting to `1.0` + `--c-bg-hover` on hover, while `btn-text` omits the border until hovered.

### Chips
- **Style:** Pill-shaped (`9999px`, `4px 10px` padding, `12px` label font) on `--c-bg-raised` with `--c-border-base`, shifting to `--c-active-tint` and `--c-text-active` when `.active`.
- **Badges (`badge`):** Compact `5px` radius (`3px 8px` padding, `12px` font) using semantic tints (`badge-active`, `locked-ref`, `badge-color-amber`) to encode shot scale, lock status, and technical specs.

### Cards / Containers
- **Corner Style:** `12px` (`--radius-card`) on `.video-card`, `.media-card`, `.scene-row`, `.sb-card`, and `.cast-item`.
- **Background:** `--c-bg-raised` over the stage canvas, with `--c-bg-video` inside video player boxes.
- **Shadow Strategy:** None (`box-shadow: none`); bounded by `1px solid var(--c-border-base)`.
- **Internal Padding:** `12px–14px` uniform inset.

### Inputs / Fields
- **Style:** `1px solid var(--c-border-base)` over `--c-bg-raised`, `6px` radius, `7px 10px` padding, `13px` text (`12.5px` on selects with custom inline SVG chevron).
- **Focus:** Border shifts cleanly to `--c-primary` (`#3f7535`) with `caret-color: var(--c-primary)`.

### Navigation
- **Workspace Tabs (`mode-nav`):** Recessed `--c-bg-sunken` track holding 4 peer `28px` tabs with `15px` stroke SVG icons; `aria-selected="true"` lifts onto `--c-bg-base` with `--c-text-active` text and `--c-border-base` outline.
- **Sub-mode Segmented Control (`segmented`):** Equal-width `bg-sunken` radio track inside the composer rail (`文本 + 参考图` / `长文拍片` / `分镜批量`).

### Progressive Accordion
- **Native `<details class="accordion">`:** `6px` radius, `--c-bg-raised`, `8px 11px` summary header with rotating SVG chevron (`160ms` ease-out), housing low-level engine, sampling, seed, LoRA, and batch chunk controls.

## Do's and Don'ts

### Do:
- **Do** test every new UI state in both `html` (light) and `html.dark` (dark) modes, verifying ≥ 4.5:1 text contrast on all labels, badges, and `:hover` states.
- **Do** wrap every technical figure (resolution, frame count, seed, duration, byte size, chapter char count) in `.num` (`font-mono` + `tabular-nums`).
- **Do** use authored `15px` uniform `1.65px`-stroke inline `<svg class="ico">` icons for actions and close/arrow controls.
- **Do** place advanced diffusion flags (engine variant, step count, negative prompt, seed, custom LoRA) inside `<details class="accordion">` drawers so primary workflows stay concise.

### Don't:
- **Don't** introduce kickers/eyebrows above headings, circled step glyphs (`①`, `②`), Unicode symbol icons (`×`, `←`, `→`), or em-dashes (`—`).
- **Don't** nest bordered cards inside bordered outer panels or combine `1px` borders with drop shadows on in-flow cards.
- **Don't** place two green `btn-primary` buttons in the same composer rail or toolbar region.
- **Don't** use warm brown/terracotta surfaces, decorative gradients, or >1px colored side borders (`border-left`).
