# Colab Uncensored Qwen-Image-2.1 + Novel Storyboard Pipeline

A 100% Google Colab cloud-execution pipeline for the filter-free `Qwen-Image-2.1-Uncensored-Omni` model (native `FP8` + `8-step Turbo`) combined with the uncensored `Qwen3.8-27B-Abliterated` LLM for automatic novel-to-storyboard-to-illustration generation with character face-locking. **Zero local compute, zero local model cache** — the pipeline automatically calls `colab stop` when finished to release the GPU and stop billing.

## Quick Start

### 0. Launch the Cloud Interactive Web Workbench (recommended: upload EPUB / PDF / TXT with chapter selection, txt2img, img2img, preview and bundle download)

```bash
python3 ./serve_colab.py
```

On startup it automatically provisions a GPU in Colab and tunnels it to your local `http://127.0.0.1:7860` over an encrypted SSH tunnel (zero public exposure, zero local compute):

- **Novel upload & per-chapter generation**: drag-and-drop `.epub` / `.pdf` / `.txt` files (auto-detects UTF-8 and Chinese GB18030 encodings), preview each chapter and freely select which ones to illustrate. By default the **uncensored 27B director LLM allocates storyboard pages per chapter based on length and pacing** (choose standard pacing / dense panel-by-panel webtoon / curated illustrations, or enter any page count manually with no 4-page cap). You can review and edit storyboards or swap reference faces before face-locked generation, or one-click generate and download the `.html` reading page plus a `.zip` bundle.
- **Text-to-Image**: filter-free prompt-to-image with `8-step Turbo` and `28-step refined` modes, multiple aspect ratios, 1–4 image batches, and one-click handoff to image-to-image.
- **Image-to-Image**: dual-reference `<image1>/<image2>` semantic face/outfit/scene locking, plus classic denoise strength (`Denoise 0.10–1.00`) for iterative comparison.
- When done, run `python3 ./serve_colab.py --stop` (or press `Ctrl+C` in the terminal) at any time to immediately destroy the remote Colab instance and stop billing.

### 1. CLI single image generation / reference-guided editing (fully cloud-side)

```bash
python3 ./run_colab.py prompt "A cinematic portrait in rainy neon night, 35mm film grain" --out-dir ./outputs/single
```

Face-lock / edit with up to 2 reference images (reference them in the prompt with `<image1>` and `<image2>`):

```bash
python3 ./run_colab.py prompt "Keep the exact person in <image1>, standing on a snowy rooftop at dusk" --ref ./person.png --out-dir ./outputs/edit
```

### 2. Feed a full `.txt` novel → uncensored cloud LLM extracts characters & storyboards → face-locked batch illustration → local HTML illustrated reader

```bash
python3 ./run_colab.py novel ./sample_novel.txt --scenes-per-chapter 1 --out-dir ./outputs/sample_novel
```

Artifacts are automatically downloaded to `--out-dir`:

- `bible.json`: immutable character bone structure and costume definitions extracted by the uncensored director model
- `anchors/*.png`: identity anchor portraits for each main character
- `images/*.png`: per-chapter illustrations generated with `<image1>/<image2>` face-locked anchors
- `storyboard.json`: full de-pronominalized storyboard script with timing records
- `illustrated_novel.html`: an immersive illustrated-novel reading page that opens offline in any browser

### 3. Local unit tests

```bash
uv run pytest
```

## License

This project's code is open-sourced under the [Apache License 2.0](LICENSE). The third-party models downloaded by this project (e.g. Qwen-Image / Huihui ablated LLM) are copyrighted by their respective authors and governed by their own licenses — please comply with the applicable model usage terms and local laws and regulations.
