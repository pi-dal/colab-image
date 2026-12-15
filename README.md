# colab-image

A 100% Google Colab cloud pipeline for the filter-free `Qwen-Image-2.1-Uncensored-Omni` model (native `FP8` + `8-step Turbo`) combined with the uncensored `Qwen3.8-27B-Abliterated` LLM, turning novels into face-locked illustrations. **Zero local compute, zero local model cache** — the pipeline automatically runs `colab stop` when a job finishes to release the GPU and stop billing.

Two ways to drive it: an interactive web studio tunneled to your laptop, or a batch CLI. A third, manual path (Colab notebook) is included for full transparency of what runs on the VM.

## Install

**Prerequisites**

- Python ≥ 3.11 with [uv](https://docs.astral.sh/uv/) (or plain `pip` — the project has no runtime dependencies beyond the stdlib; tests need `pytest`)
- The [`google-colab` CLI](https://pypi.org/project/google-colab/) (`colab`), authenticated with your Google account, plus **paid Colab GPU quota** (Compute Units) — free-tier Colab has no GPU API access
- For the web studio: an Ed25519 or ECDSA SSH key in `~/.ssh` (Colab SSH rejects RSA):

  ```bash
  ssh-keygen -t ed25519   # if you don't have one yet
  ```

**Setup**

```bash
git clone https://github.com/pi-dal/colab-image.git
cd colab-image
uv sync   # or: uv pip install pytest --system (only needed for tests)
```

## Usage

### Interactive web studio (recommended)

Upload EPUB / PDF / TXT novels with per-chapter selection, txt2img, img2img, preview and bundle download — all in the browser, all computed in Colab:

```bash
python3 ./serve_colab.py
```

On startup it provisions a GPU in Colab and tunnels it to your local `http://127.0.0.1:7860` over encrypted SSH (zero public exposure, zero local compute):

- **Novel upload & per-chapter generation**: drag-and-drop `.epub` / `.pdf` / `.txt` files (auto-detects UTF-8, UTF-16, GB18030, Big5 encodings), preview each chapter and freely select which ones to illustrate. By default the **uncensored 27B director LLM allocates storyboard pages per chapter based on length and pacing** (standard pacing / dense panel-by-panel webtoon / curated illustrations, or any manual page count with no cap). Review and edit storyboards or swap reference faces before face-locked generation, or one-click generate and download the `.html` reading page plus a `.zip` bundle.
- **Text-to-image**: filter-free prompting with `8-step Turbo` and `28-step refined` modes, multiple aspect ratios, 1–4 image batches, one-click handoff to img2img.
- **Image-to-image**: dual-reference `<image1>/<image2>` semantic face/outfit/scene locking, plus classic denoise strength (`Denoise 0.10–1.00`) iteration.

When done:

```bash
python3 ./serve_colab.py --stop   # or just Ctrl+C the server process
```

This immediately destroys the remote Colab instance and stops billing.

### CLI: single image / reference-guided editing

```bash
python3 ./run_colab.py prompt "A cinematic portrait in rainy neon night, 35mm film grain" --out-dir ./outputs/single
```

Face-lock / edit with up to 8 reference images (reference them in the prompt as `<image1>`, `<image2>`, …):

```bash
python3 ./run_colab.py prompt "Keep the exact person in <image1>, standing on a snowy rooftop at dusk" \
  --ref ./person.png --out-dir ./outputs/edit
```

### CLI: full novel → illustrated HTML reader

Feed a `.txt` novel: the uncensored cloud LLM extracts characters and storyboards, then the pipeline batch-generates face-locked illustrations and assembles an offline reading page:

```bash
python3 ./run_colab.py novel ./sample_novel.txt --scenes-per-chapter 1 --out-dir ./outputs/sample_novel
```

Artifacts downloaded to `--out-dir`:

| File | Contents |
|---|---|
| `bible.json` | Immutable character anatomy/costume definitions extracted by the director LLM |
| `anchors/*.png` | Identity anchor portraits per main character |
| `images/*.png` | Per-chapter illustrations, face-locked via `<image1>/<image2>` anchors |
| `storyboard.json` | Full de-pronominalized storyboard script with timing records |
| `illustrated_novel.html` | Self-contained immersive reading page, opens offline in any browser |

Useful global flags: `--gpu` (default `L4` for lowest compute-units-per-job, auto-falls back `L4 → A100 → T4`), `--reuse-session` / `--session` to skip re-provisioning, `--keep-session` to *not* auto-stop the VM (warning: burns quota while idle).

### Colab notebook (manual path)

`qwen_image_uncensored_colab.ipynb` contains the same pipeline as a step-by-step notebook — useful when you want to inspect exactly what executes on the VM (GPU check, model downloads, ComfyUI + llama.cpp worker boot) or customize the workflow in place.

## Caveats

- **This is not a library.** It's an orchestration pipeline: a thin local CLI/web frontend plus worker scripts uploaded to a disposable Colab VM. There is no stable programmatic API.
- **Costs real Compute Units.** Provisioning pays per-minute on your Colab quota; the L4-first GPU fallback exists to minimize that. The pipeline auto-stops the VM after each job unless you pass `--keep-session`.
- **Uncensored models.** The pipeline deliberately uses ablated/uncensored model variants without safety filters. You are responsible for what you generate; comply with the models' licenses, Colab's Terms of Service, and your local laws. Do not use it to produce illegal content.
- **GPU availability fluctuates.** Regional provisioning sometimes returns dead endpoints; the runner detects this and walks the fallback tier automatically.

## Contributing

Issues and pull requests are welcome. Run the local test suite before submitting — no GPU or Colab account needed (all cloud interaction is mocked/pure):

```bash
uv run pytest
```

## License

This project's code is open-sourced under the [Apache License 2.0](LICENSE). The third-party models downloaded at runtime (e.g. `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized`, `Huihui-Qwen3.8-27B-abliterated-GGUF`) are copyrighted by their respective authors and governed by their own licenses.
