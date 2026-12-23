#!/usr/bin/env python3
"""General-purpose local Mac watchdog for Colab Web Studio video jobs.

Monitors a running Web Studio instance (local SSH tunnel or token-protected
HTTPS tunnel), keeps the Colab runtime alive via lightweight heartbeats,
incrementally downloads every finished MP4 clip and merged movie to Mac as soon
as it completes, and optionally terminates Colab billing (`colab stop`) once
the job finishes and all files are safely on disk.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def sanitize_name(name: str, default: str = "movie") -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", (name or "").strip()).strip("._")
    return cleaned[:64] or default


def encode_request_url(url: str) -> str:
    """Percent-encode non-ASCII path/query characters so urllib never hits ascii codec errors."""
    parts = urllib.parse.urlsplit(url)
    safe_path = urllib.parse.quote(parts.path, safe="/:@!$&'()*+,;=-._~%")
    safe_query = urllib.parse.quote(parts.query, safe="=&/:@!$'()*+,;-._~%")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, safe_path, safe_query, ""))


def api_get_json(base_url: str, path: str, *, token: str = "", timeout: float = 20.0) -> dict[str, Any]:
    url = encode_request_url(base_url.rstrip("/") + path)
    headers = {"Accept": "application/json"}
    if token:
        headers["X-Studio-Token"] = token
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file_atomic(
    base_url: str,
    rel_url: str,
    dest: Path,
    *,
    token: str = "",
    timeout: float = 180.0,
) -> bool:
    """Download `base_url + rel_url` to `dest` atomically via `.part` temp file."""
    if dest.is_file() and dest.stat().st_size > 0:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    raw_url = rel_url if rel_url.startswith("http") else (base_url.rstrip("/") + rel_url)
    full_url = encode_request_url(raw_url)
    headers = {}
    if token:
        headers["X-Studio-Token"] = token
    req = urllib.request.Request(full_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
        if not tmp.is_file() or tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(dest)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def sync_video_outputs(
    base_url: str,
    state_snap: dict[str, Any],
    out_dir: Path,
    *,
    token: str = "",
) -> tuple[list[Path], list[Path]]:
    """Incrementally download newly finished clips and merged MP4s from `state_snap`."""
    new_clips: list[Path] = []
    new_merged: list[Path] = []

    clips_dir = out_dir / "clips"
    merged_dir = out_dir / "merged"

    # Download individual clips from video_history (ordered oldest -> newest)
    history = list(reversed(state_snap.get("video_history") or []))
    for item in history:
        url = str(item.get("url") or "").strip()
        fname = str(item.get("filename") or "").strip()
        if not url or not fname:
            continue
        rel_path = str(item.get("rel_path") or "").strip().strip("/")
        # Preserve per-job directory (e.g. videos/articles/<job_slug>/art_0001.mp4) so
        # restarting a job with the same title never collides with an earlier run's art_0001.mp4.
        rel_parts = [sanitize_name(p, default="x") for p in rel_path.split("/") if p] if rel_path else []
        if len(rel_parts) >= 2 and rel_parts[0] == "videos":
            dest = clips_dir.joinpath(*rel_parts[1:])
        else:
            title_part = sanitize_name(str(item.get("article_title") or ""), default="")
            sub_dir = (clips_dir / title_part) if title_part else clips_dir
            dest = sub_dir / sanitize_name(fname, default="clip.mp4")
        if not dest.is_file() or dest.stat().st_size == 0:
            if download_file_atomic(base_url, url, dest, token=token):
                new_clips.append(dest)

    # Also download scene-level batch videos if present
    for sc in (state_snap.get("scenes") or []):
        vurl = str(sc.get("video_url") or "").strip()
        sid = str(sc.get("scene_id") or "").strip()
        if not vurl or not sid:
            continue
        dest = clips_dir / "scenes" / f"{sanitize_name(sid)}.mp4"
        if not dest.is_file() or dest.stat().st_size == 0:
            if download_file_atomic(base_url, vurl, dest, token=token):
                new_clips.append(dest)

    # Download final merged MP4s + companion .srt subtitles & .fcpxml timelines!
    for m in (state_snap.get("merged_videos") or []):
        url = str(m.get("url") or "").strip()
        fname = str(m.get("filename") or "").strip()
        if not url or not fname:
            continue
        dest = merged_dir / sanitize_name(fname, default="merged.mp4")
        if not dest.is_file() or dest.stat().st_size == 0:
            if download_file_atomic(base_url, url, dest, token=token):
                new_merged.append(dest)
        srt_url = str(m.get("srt_url") or "").strip()
        if srt_url:
            srt_dest = dest.with_suffix(".srt")
            if not srt_dest.is_file() or srt_dest.stat().st_size == 0:
                try:
                    download_file_atomic(base_url, srt_url, srt_dest, token=token)
                except Exception:
                    pass
        fcpxml_url = str(m.get("fcpxml_url") or "").strip()
        if fcpxml_url:
            xml_dest = dest.with_suffix(".fcpxml")
            if not xml_dest.is_file() or xml_dest.stat().st_size == 0:
                try:
                    download_file_atomic(base_url, fcpxml_url, xml_dest, token=token)
                except Exception:
                    pass

    # Incrementally mirror Route A storyboard assets (cast turnarounds, location plates, 1MP keyframes)
    sb_dir = out_dir / "storyboard"
    for bucket, items in (
        ("cast", state_snap.get("article_styled_anchors") or []),
        ("locations", state_snap.get("article_location_plates") or []),
        ("keyframes", state_snap.get("article_keyframes") or []),
    ):
        for it in items:
            u = str(it.get("url") or "").strip()
            rp = str(it.get("rel_path") or "").strip().strip("/")
            if not u or not rp:
                continue
            parts = [sanitize_name(p, default="x") for p in rp.split("/") if p]
            dest_img = sb_dir.joinpath(bucket, *parts[-2:]) if len(parts) >= 2 else (sb_dir / bucket / parts[-1])
            if not dest_img.is_file() or dest_img.stat().st_size == 0:
                try:
                    download_file_atomic(base_url, u, dest_img, token=token)
                except Exception:
                    pass

    return new_clips, new_merged


def sync_cinema_project_backup(
    base_url: str,
    state_snap: dict[str, Any],
    out_dir: Path,
    *,
    token: str = "",
    last_sig: str = "",
) -> tuple[Path | None, str]:
    """Atomically back up `/api/article_project_export` ZIP locally whenever storyboard or rendered clips advance."""
    if not state_snap.get("article_storyboard_ready"):
        return None, last_sig
    resume = state_snap.get("article_cinema_resume_info") or {}
    summary = state_snap.get("article_storyboard_summary") or {}
    sig = f"{resume.get('job_slug', '')}|{summary.get('keyframe_count', 0)}|{resume.get('rendered_clips', 0)}"
    if sig == last_sig:
        return None, last_sig
    dest = out_dir / "storyboard" / "cinema_project_backup.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".zip.part")
    full_url = encode_request_url(base_url.rstrip("/") + "/api/article_project_export")
    headers = {"X-Studio-Token": token} if token else {}
    req = urllib.request.Request(full_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=180.0) as resp, tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
        if tmp.is_file() and tmp.stat().st_size > 0:
            tmp.replace(dest)
            return dest, sig
        tmp.unlink(missing_ok=True)
    except Exception:
        tmp.unlink(missing_ok=True)
    return None, last_sig


def send_colab_keepalive(endpoint: str = "") -> str:
    """Execute a real lightweight Jupyter-kernel heartbeat on the Colab VM so Colab's
    inactivity watchdog resets its idle timer (unlike `colab sessions`, which only polls
    Google's frontend control plane and does not count as runtime activity).
    """
    try:
        r = subprocess.run(["colab", "sessions"], capture_output=True, text=True, timeout=25, check=False)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        if endpoint and endpoint not in out and "No active sessions" in out:
            return "gone"
    except Exception:
        return "warn"

    # Best-effort real kernel execution ping via colab_cli's Python runtime
    try:
        colab_bin = subprocess.run(["which", "colab"], capture_output=True, text=True, check=False).stdout.strip()
        if colab_bin and Path(colab_bin).is_file():
            first_line = Path(colab_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            colab_py = first_line[2:].strip() if first_line.startswith("#!") else ""
            if colab_py and Path(colab_py).is_file():
                ping_code = (
                    "import requests\n"
                    "from colab_cli.common import state\n"
                    "from colab_cli.runtime import ColabRuntime\n"
                    f"target_ep = {endpoint!r}\n"
                    "assigns = state.client.list_assignments()\n"
                    "a = next((x for x in assigns if not target_ep or x.endpoint == target_ep), None)\n"
                    "if a:\n"
                    "  url = a.runtime_proxy_info.url.rstrip('/')\n"
                    "  tok = a.runtime_proxy_info.token\n"
                    "  hdrs = {'X-Colab-Runtime-Proxy-Token': tok, 'X-Colab-Client-Agent': 'colab-cli'}\n"
                    "  ks = requests.get(f'{url}/api/kernels', headers=hdrs, timeout=15).json()\n"
                    "  if any(x.get('execution_state') == 'busy' for x in ks):\n"
                    "    raise SystemExit(0)\n"
                    "  ss = requests.get(f'{url}/api/sessions', headers=hdrs, timeout=15).json()\n"
                    "  k = next((x for x in ks if x.get('execution_state') == 'idle'), None)\n"
                    "  if k:\n"
                    "    sid = next((x['id'] for x in ss if x.get('kernel', {}).get('id') == k['id']), None)\n"
                    "    rt = ColabRuntime(url, tok, kernel_id=k['id'], session_id=sid)\n"
                    "    try:\n"
                    "      rt.execute_code('import time; _ka = int(time.time())', timeout=15)\n"
                    "    finally:\n"
                    "      rt.stop()\n"
                )
                subprocess.run([colab_py, "-c", ping_code], capture_output=True, text=True, timeout=30, check=False)
    except Exception:
        pass
    return "ok"


def stop_colab_endpoint(endpoint: str) -> bool:
    """Stop the specified Colab runtime (or all active sessions if empty) and verify."""
    targets = [endpoint] if endpoint else []
    if not targets:
        r = subprocess.run(["colab", "sessions"], capture_output=True, text=True, timeout=25, check=False)
        out = (r.stdout or "") + "\n" + (r.stderr or "")
        for m in re.finditer(r"\[[^\]]+\]\s+([^\s|]+)\s+\|", out):
            tok = m.group(1).strip()
            if tok and tok not in targets:
                targets.append(tok)

    if not targets:
        return True

    ok_all = True
    for tok in targets:
        stopped = False
        for attempt in range(1, 5):
            r = subprocess.run(["colab", "stop", "-s", tok], capture_output=True, text=True, timeout=30, check=False)
            msg = ((r.stdout or "") + "\n" + (r.stderr or "")).lower()
            if r.returncode == 0 or "not found" in msg or "no session" in msg:
                stopped = True
                break
            time.sleep(2.0 * attempt)
        ok_all = ok_all and stopped
    return ok_all


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Monitor Colab Web Studio video job, keep alive, download MP4s incrementally, and optionally auto-stop GPU."
    )
    p.add_argument("--url", default="", help="Web Studio base URL (e.g. https://xxx.trycloudflare.com or http://127.0.0.1:7860)")
    p.add_argument("--token", default="", help="Optional X-Studio-Token for authenticated HTTPS tunnel")
    p.add_argument("--config-json", default="", help="Optional JSON file containing tunnel_url, auth_token, endpoint")
    p.add_argument("--endpoint", default="", help="Colab endpoint ID to stop when --stop-when-done is enabled")
    p.add_argument("--out-dir", default="outputs/article_movies", help="Local Mac folder to save clips & merged MP4s")
    p.add_argument("--poll-sec", type=float, default=12.0, help="Status polling interval in seconds")
    p.add_argument("--keepalive-sec", type=float, default=240.0, help="Colab keepalive check interval in seconds")
    p.add_argument("--wait-for-start", action="store_true", help="Wait if server is currently idle until a job starts")
    p.add_argument("--stop-when-done", action="store_true", help="Automatically stop Colab GPU once job finishes & downloads complete")
    args = p.parse_args(argv)

    base_url = args.url.strip()
    token = args.token.strip()
    endpoint = args.endpoint.strip()

    if args.config_json:
        cfg = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
        base_url = base_url or str(cfg.get("tunnel_url") or "").strip()
        token = token or str(cfg.get("auth_token") or "").strip()
        endpoint = endpoint or str(cfg.get("endpoint") or "").strip()

    if not base_url:
        raise SystemExit("Error: pass --url or --config-json")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[watch] Target:   {base_url}", flush=True)
    print(f"[watch] Save dir: {out_dir}", flush=True)
    if endpoint:
        print(f"[watch] Endpoint: {endpoint} (auto-stop={'ON' if args.stop_when_done else 'OFF'})", flush=True)

    # Always observe at least one active render cycle before auto-stopping (prevents stopping an
    # idle GPU before the user clicks Start, or immediately after a director preview).
    saw_busy = False
    initial_clip_count: int | None = None
    last_status_line = ""
    # Defer first keepalive by 30s so initial poll/status output appears immediately (<1s)
    last_keepalive = time.time() - max(0.0, args.keepalive_sec - 30.0)
    consecutive_errors = 0
    total_clips_dl = 0
    total_merged_dl = 0
    last_backup_sig = ""

    while True:
        try:
            st = api_get_json(base_url, "/api/state", token=token, timeout=20.0)
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            print(f"[watch] Poll warning ({consecutive_errors}): {exc}", flush=True)
            if consecutive_errors >= 3:
                ka_chk = send_colab_keepalive(endpoint)
                last_keepalive = time.time()
                if ka_chk == "gone":
                    print("[watch] Web Studio unreachable and Colab runtime no longer active. Exiting.", flush=True)
                    break
            if consecutive_errors >= 20:
                print("[watch] Lost connection to Web Studio for 20 consecutive polls. Exiting.", flush=True)
                break
            time.sleep(min(30.0, args.poll_sec))
            continue

        now = time.time()
        if now - last_keepalive >= args.keepalive_sec:
            ka = send_colab_keepalive(endpoint)
            last_keepalive = now
            if ka == "gone":
                # Web Studio just responded 200 OK above, so never exit on a transient/stale `colab sessions` output!
                print("[watch] Note: `colab sessions` did not list endpoint (transient or different CLI profile), but Web Studio is alive; continuing...", flush=True)

        cur_clip_count = len(st.get("video_history") or []) + sum(1 for s in (st.get("scenes") or []) if s.get("video_url"))
        if initial_clip_count is None:
            initial_clip_count = cur_clip_count

        busy = bool(st.get("busy"))
        stage_now = str(st.get("stage_label") or "")
        if busy:
            saw_busy = True

        # Incrementally download any newly finished MP4s while running!
        try:
            new_c, new_m = sync_video_outputs(base_url, st, out_dir, token=token)
            for fp in new_c:
                total_clips_dl += 1
                mb = fp.stat().st_size / (1024 * 1024)
                print(f"[download] Clip #{total_clips_dl}: {fp} ({mb:.2f} MB)", flush=True)
            for fp in new_m:
                total_merged_dl += 1
                mb = fp.stat().st_size / (1024 * 1024)
                print(f"[download] MERGED MP4 #{total_merged_dl}: {fp} ({mb:.2f} MB)", flush=True)
            bak_fp, last_backup_sig = sync_cinema_project_backup(
                base_url, st, out_dir, token=token, last_sig=last_backup_sig
            )
            if bak_fp:
                mb_b = bak_fp.stat().st_size / (1024 * 1024)
                print(f"[backup] Resumable cinema project ZIP updated: {bak_fp} ({mb_b:.2f} MB)", flush=True)
        except Exception as dl_exc:
            print(f"[watch] Download retry next poll: {dl_exc}", flush=True)

        prog = st.get("progress") or {}
        cur = int(prog.get("current") or 0)
        tot = int(prog.get("total") or 0)
        eta = str(prog.get("eta_text") or "")
        stage = str(st.get("stage_label") or "")
        msg = str(st.get("status_message") or "")
        line = f"[status] {stage} | {cur}/{tot} {('ETA ' + eta) if eta else ''} | {msg} | dl_clips={total_clips_dl} dl_merged={total_merged_dl}"
        if line != last_status_line:
            print(line, flush=True)
            last_status_line = line

        if saw_busy and not busy:
            # Do not stop the GPU if the user only ran a director preview (0 new clips generated)
            rendered_any_video = cur_clip_count > (initial_clip_count or 0) or total_clips_dl > 0 or total_merged_dl > 0
            if args.stop_when_done and not rendered_any_video and not st.get("last_error"):
                print("[watch] Pre-render stage finished (no video clips produced yet); continuing to watch...", flush=True)
                saw_busy = False
                time.sleep(args.poll_sec)
                continue
            # Final sync pass to guarantee the last clip + merged MP4 are completely downloaded
            time.sleep(2.0)
            try:
                st_final = api_get_json(base_url, "/api/state", token=token, timeout=20.0)
                new_c, new_m = sync_video_outputs(base_url, st_final, out_dir, token=token)
                for fp in new_c:
                    total_clips_dl += 1
                    print(f"[download] Final clip: {fp}", flush=True)
                for fp in new_m:
                    total_merged_dl += 1
                    print(f"[download] Final MERGED MP4: {fp}", flush=True)
                if st_final.get("last_error"):
                    print(f"[remote error] {st_final['last_error']}", flush=True)
            except Exception as exc:
                print(f"[watch] Final sync warning: {exc}", flush=True)

            print(f"[done] Job finished! Saved {total_clips_dl} clip(s) and {total_merged_dl} merged MP4(s) under {out_dir}", flush=True)
            if args.stop_when_done:
                print(f"[stop] Stopping Colab GPU ({endpoint or 'active sessions'})...", flush=True)
                ok = stop_colab_endpoint(endpoint)
                print(f"[stop] Stopped={ok}", flush=True)
                usage = subprocess.run(["colab", "usage"], capture_output=True, text=True, check=False)
                if usage.stdout:
                    print(usage.stdout.strip(), flush=True)
            break

        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
