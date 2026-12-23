---
version: 1
slug: "qwen-colab-static-index-html"
primary_target: "qwen_colab/static/index.html"
related_targets: []
---

# Web Studio Workbench (`qwen_colab/static/index.html`)

- **Scope:** Whole web application shell and four creative workspaces (Video Studio, Text-to-Image, Image-to-Image, Novel Storyboard)
- **Mode:** Operate
- **Audience & Job:** Independent creators running Colab cloud GPUs over an SSH tunnel to turn text + reference photos into voiced videos, stills, and illustrated chapters without local GPU compute.
- **Constraints:** Zero Node build step on Colab, 100% existing `/api/*` compatibility, full light/dark parity, progressive disclosure for low-level ComfyUI/H3 engine flags.

## Direction contract

THESIS: An `@antfu/design` devtools-grade media workbench where direct "Text + Reference Image to Video" leads the workspace, replacing muddy warm-brown nested cards and walls of verbose checkboxes with alpha-layered neutral surfaces, hairline borders, peer-aligned action primitives, and full light/dark parity.

OWN-WORLD: Canonical `@antfu/design` token system (`#ffffff` / `#111111` `bg-base`, `#f6f6f6` / `#101010` `bg-secondary`, alpha `bg-raised` and `bg-sunken` layers, `#9992` `border-base`, botanical green `#3f7535` / `#49833E` primary accent, `bg-dots` empty canvases, five-stop `color-scale-*` severity ramp, crisp 1.6px uniform stroke icons, and `font-mono tabular-nums` on every technical readout).

STORY: The creator sees live Colab GPU readiness in a translucent sticky toolbar, drops reference photos and enters prose in one clean left composer with a single primary action, and reviews color-accurate videos, character anchors, and keyframes on a wide dot-grid screening stage while engine internals stay tucked in collapsible drawers.

FIRST VIEWPORT: Sticky 48px `bg-glass` toolbar (studio identity + live GPU badge on the left, four peer workspace tabs centered, Drive sync / ZIP export / sun-moon theme toggle on the right), compact inline job status strip when active, then a two-pane workbench (380px composer rail + fluid screening stage) opening directly on Text + Reference Video creation.

FORM: User-pinned `@antfu/design` devtools token & primitive system overriding roll (`seed:dc6b5295c235e999`).

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
