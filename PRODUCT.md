# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Independent Chinese and bilingual creators, fiction adapters, and AI short-drama / video makers running cloud GPU workloads from a local laptop without local GPU hardware. Their primary daily job is turning text prompts or full novel/article passages plus character reference photos into face-consistent voiced videos (MP4) and high-resolution illustrations.

## Product Purpose

Provide a zero-local-compute creative production studio hosted on disposable Google Colab GPUs and securely tunneled to the user's local browser (`127.0.0.1:7860`). Success means a user can drop reference images and enter text to produce face-locked videos or images directly—or step through full novel/article storyboarding and batch rendering—without fighting cluttered model flags, losing intermediate artifacts, or burning idle Colab Compute Units.

## Positioning

A 100% Colab-resident, filter-free multimodal pipeline pairing `Qwen-Image-2.1-Uncensored-Omni` (multi-reference face/scene locking), `MiniMax-H3` (`FL2VA` & `Ref2VA` stereo audio-video generation with latent Motion Context chaining), and uncensored `Qwen-27B/9B` director LLMs behind a zero-dependency Python/static-web workbench that automatically manages two-phase VRAM staging (24GB L4 to 80GB A100) and releases cloud billing on stop.

## Operating Context

- **Runtime environment**: Python stdlib HTTP server (`qwen_colab/web_app.py`) running on a remote Colab VM (`L4`, `A100`, `G4`, `H100`, or `T4` for images), accessed locally via `serve_colab.py` over an encrypted `colab ssh` tunnel, alongside optional local batch download/watchdog scripts (`batch_video_colab.py`, `watch_article_movie.py`).
- **Primary workflow**: Direct Text + Reference Image(s) → Voiced Video (single clip or full article/chapter short film), supported by Text-to-Image, Multi-Reference Image-to-Image, and Novel Chapter-to-Illustrated-Book pipelines.
- **Session rhythm**: Ephemeral cloud GPU sessions where users monitor live stage progress, ETA, and GPU status, preview/audit character anchors and keyframes before heavy video passes, incrementally sync or download ZIP/MP4/SRT/FCPXML deliverables, and resume from exported ZIP backups across VM restarts.

## Capabilities and Constraints

- **Zero frontend build toolchain**: Must remain pure static HTML/CSS/JS (single file or clean modular static assets served directly by `qwen_colab/web_app.py`) with zero Node.js/bundler build step required on Colab VMs.
- **100% backend API compatibility**: Must preserve compatibility with all existing `/api/*` endpoints, `/files/*` HTTP Range media streaming, project ZIP import/export, Google Drive sync, job cancellation, and test suite contracts (`tests/test_web_app.py`, `tests/test_cinema_p0.py`, `tests/test_cinema_p1.py`), while making direct "Text + Reference Image → Video" seamless.
- **Four core functional domains preserved**:
  1. Video Studio (`MiniMax-H3` single clip with direct text + reference photos, full article/script cinema pipeline with Storyboard Gate, and batch scene rendering/merging).
  2. Text-to-Image (`Qwen-Image-2.1-Omni` 8-step Turbo & 28-step refined).
  3. Multi-Reference Image-to-Image (`<image1>..<image8>` semantic fusion & classic denoise).
  4. Novel Storyboard & Illustrated Reader (EPUB/PDF/TXT chapter parser, Character Bible face anchors, paginated scene cards, offline HTML & ZIP export).
- **Progressive disclosure of engine internals**: Low-level engine flags (`FL2VA` vs `Ref2VA`, `H3 Motion Context` parameters, custom LoRA URLs, step counts, seeds, chunk sizes) must remain accessible for power control but tucked cleanly behind progressive disclosure rather than cluttering primary task views.

## Brand Commitments

- **Language & voice**: Concise, professional, restrained Chinese UI copy (with accurate technical terms where needed), stripping verbose parenthetical explanations and repetitive marketing slogans.
- **Naming**: Not bound to the legacy placeholder name "雾港画室"; a clean, neutral studio/workbench identity aligned with `colab-image` is preferred.

## Evidence on Hand

- Real working Python orchestration & ComfyUI workflow builders in `qwen_colab/` (`web_app.py`, `workflows.py`, `novel.py`, `postprod.py`, `remote_worker.py`, `book_parser.py`).
- Existing 5,474-line frontend implementation in `qwen_colab/static/index.html`.
- Sample literary input `sample_novel.txt` and 79 passing unit/integration tests under `tests/`.
- No commercial pricing tiers, customer logos, external testimonials, or SaaS marketing claims exist and none may be fabricated.

## Product Principles

1. **Direct creation first**: Put "Text + Reference Image → Video / Image" front and center with minimal friction; let advanced multi-stage cinema gates and engine tuning unfold progressively only when needed.
2. **Media leads, chrome recedes**: Generated keyframes, character anchors, and 24fps stereo video players are the primary payload; UI surfaces must give media generous, color-neutral breathing room without competing tint or visual noise.
3. **Calm operational clarity**: Cloud GPU status, live job progress, stage ETA, and cancel/resume actions must always be legible in one predictable place because every active minute costs real Colab Compute Units.
4. **Zero-build portability**: Every UI improvement must boot instantaneously from Python stdlib on a fresh Colab VM without external build pipelines or fragile runtime dependencies.
