#!/usr/bin/env python3
"""Unattended batch MiniMax-H3 audio-video runner, real-time local downloader, and local ffmpeg merger.

Connects to a running Colab Web Studio (`serve_colab.py`, default http://127.0.0.1:7860),
optionally launches `POST /api/batch_video` for only scenes not yet downloaded locally,
continuously downloads each finished MP4 to local disk as it completes (so zero work is
lost if Colab disconnects), stitches all clips in storyboard order via local `ffmpeg`,
and can stop Colab billing automatically (`--stop-when-done`).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def match_scope_scenes(
    scenes: list[dict[str, Any]],
    *,
    chapter_indices: list[int] | None = None,
    chapter_prefix: str = "",
    scene_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    ch_set = {int(x) for x in chapter_indices} if chapter_indices else None
    sid_set = {str(x).strip() for x in scene_ids if str(x).strip()} if scene_ids else None
    prefix = (chapter_prefix or "").strip()
    out: list[dict[str, Any]] = []
    for sc in scenes:
        sid = str(sc.get("scene_id") or "")
        if sid_set is not None and sid not in sid_set:
            continue
        if ch_set is not None and int(sc.get("chapter_index") or -1) not in ch_set:
            continue
        if prefix:
            title = str(sc.get("chapter_title") or "").strip()
            if not (
                title == prefix
                or title.startswith(prefix + " ")
                or title.startswith(prefix + "(")
                or title.startswith(prefix + "（")
            ):
                continue
        out.append(sc)
    return out


def fetch_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file_atomic(url: str, dest: Path, *, timeout: float = 120.0) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    total = 0
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, tmp.open("wb") as fh:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                total += len(chunk)
        if total <= 0:
            raise RuntimeError(f"Empty download from {url}")
        tmp.replace(dest)
        return total
    finally:
        tmp.unlink(missing_ok=True)


def sync_available_scene_videos(
    base_url: str,
    scoped_scenes: list[dict[str, Any]],
    scenes_dir: Path,
) -> list[tuple[str, Path, int]]:
    """Download any finished remote scene MP4s not yet present on local disk."""
    downloaded: list[tuple[str, Path, int]] = []
    scenes_dir.mkdir(parents=True, exist_ok=True)
    base = base_url.rstrip("/")
    for sc in scoped_scenes:
        sid = str(sc.get("scene_id") or "")
        vurl = str(sc.get("video_url") or "")
        if not sid or not vurl:
            continue
        dst = scenes_dir / f"{sid}.mp4"
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        sep = "&" if "?" in vurl else "?"
        full_url = f"{base}{vurl}{sep}download=1"
        nbytes = download_file_atomic(full_url, dst)
        downloaded.append((sid, dst, nbytes))
    return downloaded


def compute_pending_scene_ids(
    scoped_scenes: list[dict[str, Any]],
    scenes_dir: Path,
    *,
    overwrite: bool = False,
    video_engine: str = "fl2va",
) -> tuple[list[str], int, int]:
    """Return (pending_scene_ids, already_local_count, missing_image_count)."""
    pending: list[str] = []
    already_local = 0
    missing_img = 0
    require_scene_png = (video_engine or "fl2va").strip().lower() != "ref2va"
    for sc in scoped_scenes:
        sid = str(sc.get("scene_id") or "")
        if not sid:
            continue
        local_mp4 = scenes_dir / f"{sid}.mp4"
        if not overwrite and local_mp4.is_file() and local_mp4.stat().st_size > 0:
            already_local += 1
            continue
        if require_scene_png and not sc.get("image_rel_path"):
            missing_img += 1
            continue
        pending.append(sid)
    return pending, already_local, missing_img


def merge_local_videos(
    ordered_scene_ids: list[str],
    scenes_dir: Path,
    dest_mp4: Path,
) -> tuple[Path, int, float]:
    """Concatenate locally downloaded scene MP4s in exact storyboard order via local ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Local ffmpeg not found in PATH")
    clips: list[Path] = []
    for sid in ordered_scene_ids:
        fp = scenes_dir / f"{sid}.mp4"
        if fp.is_file() and fp.stat().st_size > 0:
            clips.append(fp.resolve())
    if not clips:
        raise RuntimeError(f"No downloaded MP4 clips found in {scenes_dir}")

    dest_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dest_mp4.with_suffix(".tmp.mp4")
    list_file = dest_mp4.parent / f".concat_{int(time.time())}.txt"
    try:
        lines = []
        for fp in clips:
            esc_path = str(fp).replace("'", "'\\''")
            lines.append(f"file '{esc_path}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        r = subprocess.run(
            [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", "-movflags", "+faststart", str(tmp_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            r2 = subprocess.run(
                [
                    ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "32000", "-ac", "2", "-b:a", "192k",
                    "-movflags", "+faststart", str(tmp_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if r2.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
                raise RuntimeError(f"ffmpeg concat failed: {(r2.stderr or r.stderr)[-400:]}")
        tmp_out.replace(dest_mp4)
    finally:
        list_file.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)

    dur_s = 0.0
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        pr = subprocess.run(
            [ffprobe_bin, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(dest_mp4)],
            capture_output=True,
            text=True,
            check=False,
        )
        if pr.returncode == 0:
            try:
                dur_s = round(float(pr.stdout.strip()), 2)
            except ValueError:
                dur_s = 0.0
    return dest_mp4, len(clips), dur_s


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run/monitor Colab H3 batch video generation with real-time local MP4 downloads")
    p.add_argument("--url", default="http://127.0.0.1:7860", help="Running Web Studio URL")
    p.add_argument("--chapter-prefix", default="", help="Chapter title prefix (e.g. '第十九回')")
    p.add_argument("--chapters", default="", help="Comma-separated chapter indices (e.g. '34,35,36')")
    p.add_argument("--scene-ids", default="", help="Optional explicit comma-separated scene IDs")
    p.add_argument("--out-dir", default="", help="Local output folder (default: outputs/batch_videos/<label>)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=832)
    p.add_argument("--duration", type=float, default=5.0, help="Seconds per clip (3 / 5 / 8)")
    p.add_argument("--quality", default="turbo4", choices=("turbo4", "turbo8", "cinema20"))
    p.add_argument("--engine", default="fl2va", choices=("fl2va", "ref2va"), help="fl2va (storyboard PNGs) or ref2va (character ref photos directly, no scene PNGs needed)")
    p.add_argument("--continuity", default="motion_chain", choices=("independent", "motion_chain", "force_chain"), help="H3 Motion Context latent-to-latent AV chaining mode")
    p.add_argument("--chain-max-len", type=int, default=5, help="Max consecutive clips per continuous latent take before clean keyframe reset")
    p.add_argument("--chunk-size", type=int, default=16, help="Clips per two-phase cache chunk")
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--prompt-suffix", default="")
    p.add_argument("--bridge-next", action="store_true", help="Use next scene image as last frame (FL2VA)")
    p.add_argument("--lora-url", default="")
    p.add_argument("--lora-strength", type=float, default=0.8)
    p.add_argument("--overwrite", action="store_true", help="Re-render clips even if already downloaded locally")
    p.add_argument("--watch-only", action="store_true", help="Do not launch a new job; only monitor, download, and merge")
    p.add_argument("--poll-sec", type=float, default=12.0)
    p.add_argument("--no-merge", action="store_true", help="Skip local ffmpeg concat at the end")
    p.add_argument("--stop-when-done", action="store_true", help="Stop Colab L4 billing when all clips finish & merge")
    args = p.parse_args(argv)

    base = args.url.rstrip("/")
    ch_indices = [int(x.strip()) for x in args.chapters.split(",") if x.strip()] if args.chapters else None
    explicit_sids = [x.strip() for x in args.scene_ids.split(",") if x.strip()] if args.scene_ids else None

    st = fetch_json(f"{base}/api/state", timeout=25.0)
    scoped = match_scope_scenes(
        st.get("scenes") or [],
        chapter_indices=ch_indices,
        chapter_prefix=args.chapter_prefix,
        scene_ids=explicit_sids,
    )
    if not scoped:
        print("ERROR: No scenes matched the requested scope.", file=sys.stderr)
        return 1

    label = args.chapter_prefix or (f"ch_{args.chapters.replace(',', '_')}" if args.chapters else f"scenes_{len(scoped)}")
    safe_label = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", label).strip("_")[:48] or "batch_videos"
    out_dir = Path(args.out_dir) if args.out_dir else (Path(__file__).resolve().parent / "outputs" / "batch_videos" / safe_label)
    scenes_dir = out_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    ordered_sids = [str(s.get("scene_id") or "") for s in scoped if s.get("scene_id")]

    # 1. Sync any already-rendered remote clips to local disk first
    init_dl = sync_available_scene_videos(base, scoped, scenes_dir)
    if init_dl:
        print(f"[sync] Downloaded {len(init_dl)} existing remote clips to {scenes_dir}", flush=True)

    pending_sids, already_local, missing_img = compute_pending_scene_ids(
        scoped, scenes_dir, overwrite=args.overwrite, video_engine=args.engine
    )
    print(
        f"[plan] Scope '{label}' (engine={args.engine}, continuity={args.continuity}): {len(scoped)} scenes | already on Mac: {already_local} | "
        f"missing source PNG: {missing_img} | pending on Colab: {len(pending_sids)}",
        flush=True,
    )
    print(f"[plan] Local save directory: {out_dir}", flush=True)

    launched = False
    if not args.watch_only and pending_sids:
        payload: dict[str, Any] = {
            "scene_ids": pending_sids,
            "width": args.width,
            "height": args.height,
            "duration_sec": args.duration,
            "quality_mode": args.quality,
            "video_engine": args.engine,
            "continuity_mode": args.continuity,
            "chain_max_len": args.chain_max_len,
            "seed": args.seed,
            "chunk_size": args.chunk_size,
            "overwrite": args.overwrite,
            "auto_merge": False,  # We merge locally after incremental downloads to avoid re-downloading one huge MP4!
            "prompt_suffix": args.prompt_suffix,
            "use_next_as_last_frame": args.bridge_next,
            "extra_lora_url": args.lora_url,
            "extra_lora_strength": args.lora_strength,
        }
        res = fetch_json(f"{base}/api/batch_video", method="POST", payload=payload, timeout=30.0)
        if not res.get("ok"):
            print(f"ERROR launching batch video: {res}", file=sys.stderr)
            return 2
        launched = True
        print(
            f"[start] Launched remote batch on {st.get('gpu_name')} ({len(pending_sids)} clips, "
            f"{args.duration}s, {args.quality}, chunk={args.chunk_size}). Monitoring & downloading incrementally...",
            flush=True,
        )

    # 2. Monitor loop + real-time incremental download
    if launched or args.watch_only:
        last_line = ""
        consec_err = 0
        seen_busy = launched
        try:
            while True:
                time.sleep(max(3.0, args.poll_sec))
                try:
                    cur = fetch_json(f"{base}/api/state", timeout=25.0)
                    consec_err = 0
                except Exception as exc:
                    consec_err += 1
                    print(f"[warn] Poll error #{consec_err}: {exc}", flush=True)
                    if consec_err >= 20:
                        print("[error] Lost connection to Web Studio after 20 retries. Already downloaded clips are safe on disk.", file=sys.stderr)
                        break
                    continue

                cur_scoped = match_scope_scenes(
                    cur.get("scenes") or [],
                    chapter_indices=ch_indices,
                    chapter_prefix=args.chapter_prefix,
                    scene_ids=explicit_sids,
                )
                newly_dl = sync_available_scene_videos(base, cur_scoped, scenes_dir)
                local_done = sum(1 for sid in ordered_sids if (scenes_dir / f"{sid}.mp4").is_file() and (scenes_dir / f"{sid}.mp4").stat().st_size > 0)
                for sid, fp, nbytes in newly_dl:
                    print(f"[DL {local_done}/{len(ordered_sids)}] Saved {fp.name} ({nbytes / (1024 * 1024):.2f} MB)", flush=True)

                busy = bool(cur.get("busy"))
                if busy:
                    seen_busy = True
                prog = cur.get("progress") or {}
                eta_txt = prog.get("eta_text") or ""
                status_line = (
                    f"[status] {cur.get('stage_label')} | {cur.get('status_message')} | "
                    f"local={local_done}/{len(ordered_sids)}" + (f" | ETA {eta_txt}" if eta_txt else "")
                )
                if status_line != last_line:
                    print(status_line, flush=True)
                    last_line = status_line

                if seen_busy and not busy:
                    # Final sweep for the very last clip
                    final_dl = sync_available_scene_videos(base, cur_scoped, scenes_dir)
                    for sid, fp, nbytes in final_dl:
                        local_done += 1
                        print(f"[DL {local_done}/{len(ordered_sids)}] Saved {fp.name} ({nbytes / (1024 * 1024):.2f} MB)", flush=True)
                    if cur.get("last_error"):
                        print(f"[remote error] {cur.get('last_error')}", file=sys.stderr)
                    break
        except KeyboardInterrupt:
            print("\n[interrupt] Stopped local monitor (already-downloaded clips are preserved on Mac).", flush=True)

    # 3. Local ffmpeg merge in exact storyboard order
    local_done_final = sum(1 for sid in ordered_sids if (scenes_dir / f"{sid}.mp4").is_file() and (scenes_dir / f"{sid}.mp4").stat().st_size > 0)
    print(f"[summary] Locally saved {local_done_final}/{len(ordered_sids)} clips in {scenes_dir}", flush=True)

    merged_ok = False
    if not args.no_merge and local_done_final > 0:
        merged_path = out_dir / f"{safe_label}_{local_done_final}clips_merged.mp4"
        out_mp4, n_clips, dur_s = merge_local_videos(ordered_sids, scenes_dir, merged_path)
        mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"[merged] {out_mp4} ({n_clips} clips, {dur_s:.1f}s, {mb:.1f} MB)", flush=True)
        merged_ok = True

    if args.stop_when_done and local_done_final >= len(ordered_sids) - missing_img and (args.no_merge or merged_ok):
        print("[stop] All clips completed & saved locally; stopping Colab billing...", flush=True)
        serve_py = Path(__file__).resolve().parent / "serve_colab.py"
        subprocess.run([sys.executable, str(serve_py), "--stop"], check=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
