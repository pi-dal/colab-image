"""Short-drama cinema post-production and NLE timeline export (stdlib + ffmpeg/ffprobe)."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import xml.etree.ElementTree as ET

DEFAULT_CLIP_DURATION = 5.0
MIN_PRO_CLIP_DURATION = 1.2
MIN_XFADE_DURATION = 0.04
SAME_SCENE_AUDIO_FADE_SEC = 0.015
AUDIO_SAMPLE_RATE = 44100
LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"


def _probe_duration_exact(mp4_path: Path, *, select_video: bool = False) -> float | None:
    """Return probed duration in seconds, or None if ffprobe is unavailable or fails."""
    path = Path(mp4_path)
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin or not path.is_file():
        return None
    if select_video:
        cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    else:
        cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        raw = line.strip()
        if not raw or raw.upper() == "N/A":
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        if math.isfinite(val) and val > 0.0:
            return val
    return None


def probe_clip_duration(mp4_path: Path) -> float:
    """Probe exact MP4 duration via ffprobe (fallback 5.0s if probe fails)."""
    dur = _probe_duration_exact(Path(mp4_path), select_video=False)
    return dur if dur is not None else DEFAULT_CLIP_DURATION


def _probe_has_audio(mp4_path: Path) -> bool:
    """Return True iff ffprobe detects at least one audio stream in mp4_path."""
    path = Path(mp4_path)
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin or not path.is_file():
        return False
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return False
    return proc.returncode == 0 and any(line.strip() for line in proc.stdout.splitlines())


def _probe_audio_is_audible(ffmpeg_bin: str, mp4_path: Path, *, threshold_db: float = -65.0) -> bool:
    """Return True iff the clip's audio stream has energy above threshold_db.

    Guards FFmpeg's EBU R128 `loudnorm` filter against emitting NaN samples on
    short clips whose audio track is pure digital silence (e.g., -91 dB / -inf).
    """
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(mp4_path),
        "-vn",
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return True
    matches = re.findall(r"max_volume:\s*([-\d.]+)\s*dB", proc.stderr or "")
    if not matches:
        return False
    try:
        peak_db = max(float(m) for m in matches)
    except ValueError:
        return False
    return math.isfinite(peak_db) and peak_db > threshold_db


@lru_cache(maxsize=8)
def _available_ffmpeg_filters(ffmpeg_bin: str) -> frozenset[str]:
    """Query and cache the set of filter names compiled into ffmpeg_bin."""
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return frozenset()
    if proc.returncode != 0:
        return frozenset()
    names: set[str] = set()
    for line in proc.stdout.splitlines():
        m = re.match(r"^\s*[A-Za-z.]{2,4}\s+([A-Za-z0-9_]+)\s+[AVN|]+->[AVN|]+\s+", line)
        if m:
            names.add(m.group(1))
    return frozenset(names)


def _ffmpeg_supports_filter(ffmpeg_bin: str, filter_name: str) -> bool:
    return filter_name in _available_ffmpeg_filters(ffmpeg_bin)


def format_srt_timestamp(seconds: float) -> str:
    """Format non-negative seconds as SRT timestamp HH:MM:SS,mmm."""
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        val = 0.0
    if not math.isfinite(val) or val < 0.0:
        val = 0.0
    total_ms = int(round(val * 1000.0))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _is_same_scene(prev_clip: dict[str, Any], curr_clip: dict[str, Any]) -> bool:
    """Determine whether curr_clip stays in the same physical scene as prev_clip."""
    if not bool(curr_clip.get("same_scene_as_prev", False)):
        return False
    prev_loc = str(prev_clip.get("location_id") or "").strip()
    curr_loc = str(curr_clip.get("location_id") or "").strip()
    if prev_loc and curr_loc and prev_loc != curr_loc:
        return False
    return True


def _resolve_clip_duration(clip: dict[str, Any], *, prefer_probe: bool = False) -> float:
    """Resolve positive duration for a clip from metadata and/or ffprobe."""
    raw_dur = clip.get("duration")
    meta_dur: float | None = None
    try:
        if raw_dur is not None:
            parsed = float(raw_dur)
            if math.isfinite(parsed) and parsed > 0.0:
                meta_dur = parsed
    except (TypeError, ValueError):
        meta_dur = None

    raw_path = clip.get("path")
    path = Path(raw_path) if raw_path else None

    if prefer_probe and path is not None and path.is_file():
        fmt_dur = _probe_duration_exact(path, select_video=False)
        vid_dur = _probe_duration_exact(path, select_video=True)
        if fmt_dur is not None and vid_dur is not None:
            return min(fmt_dur, vid_dur)
        if vid_dur is not None:
            return vid_dur
        if fmt_dur is not None:
            return fmt_dur
        return meta_dur if meta_dur is not None else DEFAULT_CLIP_DURATION

    if meta_dur is not None:
        return meta_dur
    if path is not None and path.is_file():
        return probe_clip_duration(path)
    return DEFAULT_CLIP_DURATION


def _compute_timeline(
    clips_meta: list[dict[str, Any]],
    *,
    transition_sec: float = 0.35,
) -> list[dict[str, Any]]:
    """Compute per-clip timeline start, end, duration, and incoming overlap."""
    t_req = max(0.0, float(transition_sec)) if math.isfinite(float(transition_sec)) else 0.0
    entries: list[dict[str, Any]] = []
    timeline_len = 0.0

    for idx, clip in enumerate(clips_meta):
        dur = _resolve_clip_duration(clip, prefer_probe=False)
        if idx == 0:
            same_scene = False
            overlap = 0.0
            start = 0.0
        else:
            prev_entry = entries[-1]
            same_scene = _is_same_scene(prev_entry["clip"], clip)
            if same_scene or t_req <= 0.0:
                overlap = 0.0
            else:
                max_allowed = min(prev_entry["duration"], dur) * 0.25
                overlap = max(0.0, min(t_req, max_allowed))
            start = max(0.0, timeline_len - overlap)
        end = start + dur
        timeline_len = end
        entries.append(
            {
                "clip": clip,
                "duration": dur,
                "same_scene": same_scene,
                "overlap": overlap,
                "start": start,
                "end": end,
            }
        )
    return entries


def _format_caption_text(clip: dict[str, Any]) -> str:
    """Build clean subtitle text from dialogue (+ speaker) or excerpt fallback."""
    dialogue = str(clip.get("dialogue") or "").strip()
    speaker = str(clip.get("speaker") or "").strip()
    excerpt = str(clip.get("excerpt") or "").strip()

    if dialogue:
        if speaker:
            already_prefixed = (
                dialogue.startswith(f"{speaker}:")
                or dialogue.startswith(f"{speaker}：")
            )
            text = dialogue if already_prefixed else f"{speaker}: {dialogue}"
        else:
            text = dialogue
    elif excerpt:
        text = excerpt
    else:
        return ""

    # Prevent blank lines inside a cue, which would split an SRT block prematurely.
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln)


def build_srt_subtitles(
    clips_meta: list[dict[str, Any]],
    *,
    transition_sec: float = 0.35,
) -> str:
    """Build SubRip (.srt) subtitle text synced to the merged short-drama timeline."""
    if not clips_meta:
        return ""

    timeline = _compute_timeline(clips_meta, transition_sec=transition_sec)
    blocks: list[str] = []
    cue_idx = 1

    for idx, entry in enumerate(timeline):
        text = _format_caption_text(entry["clip"])
        if not text:
            continue
        start = entry["start"]
        end = entry["end"]
        # Trim cue end cleanly at the start of an incoming cross-scene fade so cues never overlap.
        if idx + 1 < len(timeline):
            next_start = timeline[idx + 1]["start"]
            if next_start < end and next_start > start:
                end = next_start
        blocks.append(
            f"{cue_idx}\n"
            f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n"
            f"{text}"
        )
        cue_idx += 1

    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def _fps_to_frame_fraction(fps: float) -> tuple[int, int]:
    """Return (numerator, denominator) of a single frame's duration in seconds."""
    try:
        fps_val = float(fps)
    except (TypeError, ValueError):
        fps_val = 24.0
    if not math.isfinite(fps_val) or fps_val <= 0.0:
        fps_val = 24.0

    for rate, frac in ((23.976, (1001, 24000)), (29.97, (1001, 30000)), (59.94, (1001, 60000))):
        if abs(fps_val - rate) < 0.01:
            return frac

    rounded = round(fps_val)
    if abs(fps_val - rounded) < 1e-3 and rounded >= 1:
        return (1, int(rounded))

    exact = Fraction(1.0 / fps_val).limit_denominator(100_000)
    return (exact.numerator, exact.denominator)


def _frames_to_fcpxml_time(frames: int, frame_num: int, frame_den: int) -> str:
    if frames <= 0:
        return "0s"
    return f"{frames * frame_num}/{frame_den}s"


def _path_to_file_uri(raw_path: Any) -> str:
    path = Path(str(raw_path or "clip.mp4")).resolve()
    return path.as_uri()


def build_fcpxml_timeline(
    title: str,
    clips_meta: list[dict[str, Any]],
    *,
    width: int = 640,
    height: int = 832,
    fps: float = 24.0,
) -> str:
    """Generate well-formed FCPXML v1.9 timeline XML for Final Cut Pro / DaVinci Resolve."""
    clean_title = str(title or "movie").strip() or "movie"
    w = max(2, int(width))
    h = max(2, int(height))
    frame_num, frame_den = _fps_to_frame_fraction(fps)
    fps_label = f"{fps:g}" if math.isfinite(float(fps)) and float(fps) > 0 else "24"
    frame_dur_str = f"{frame_num}/{frame_den}s"

    root = ET.Element("fcpxml", {"version": "1.9"})
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat{w}x{h}p{fps_label}",
            "frameDuration": frame_dur_str,
            "width": str(w),
            "height": str(h),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    clip_records: list[dict[str, Any]] = []
    total_frames = 0

    for idx, clip in enumerate(clips_meta):
        dur = _resolve_clip_duration(clip, prefer_probe=False)
        n_frames = max(1, int(round(dur * frame_den / frame_num)))
        asset_id = f"r{idx + 2}"
        shot_id = str(clip.get("shot_id") or f"clip_{idx + 1:04d}").strip() or f"clip_{idx + 1:04d}"
        file_uri = _path_to_file_uri(clip.get("path") or f"{shot_id}.mp4")
        has_audio = "0" if clip.get("has_audio") is False else "1"
        dur_str = _frames_to_fcpxml_time(n_frames, frame_num, frame_den)

        asset_attrs = {
            "id": asset_id,
            "name": shot_id,
            "src": file_uri,
            "start": "0s",
            "duration": dur_str,
            "hasVideo": "1",
            "hasAudio": has_audio,
            "format": "r1",
        }
        if has_audio == "1":
            asset_attrs.update(
                {
                    "audioSources": "1",
                    "audioChannels": "2",
                    "audioRate": str(AUDIO_SAMPLE_RATE),
                }
            )
        asset_el = ET.SubElement(resources, "asset", asset_attrs)
        ET.SubElement(asset_el, "media-rep", {"kind": "original-media", "src": file_uri})

        clip_records.append(
            {
                "clip": clip,
                "asset_id": asset_id,
                "shot_id": shot_id,
                "offset_frames": total_frames,
                "frames": n_frames,
                "dur_str": dur_str,
            }
        )
        total_frames += n_frames

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", {"name": clean_title})
    project = ET.SubElement(event, "project", {"name": clean_title})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": _frames_to_fcpxml_time(total_frames, frame_num, frame_den),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "44.1k",
        },
    )
    spine = ET.SubElement(sequence, "spine")

    for idx, rec in enumerate(clip_records):
        clip = rec["clip"]
        clip_el = ET.SubElement(
            spine,
            "asset-clip",
            {
                "ref": rec["asset_id"],
                "offset": _frames_to_fcpxml_time(rec["offset_frames"], frame_num, frame_den),
                "name": rec["shot_id"],
                "start": "0s",
                "duration": rec["dur_str"],
                "format": "r1",
            },
        )

        location_id = str(clip.get("location_id") or "").strip()
        speaker = str(clip.get("speaker") or "").strip()
        dialogue = str(clip.get("dialogue") or "").strip()
        excerpt = str(clip.get("excerpt") or "").strip()
        if idx == 0:
            cut_label = "open"
        elif _is_same_scene(clip_records[idx - 1]["clip"], clip):
            cut_label = "same_scene"
        else:
            cut_label = "scene_change"

        marker_value = f"{rec['shot_id']} [{location_id}]" if location_id else rec["shot_id"]
        note_parts: list[str] = [f"cut={cut_label}"]
        if location_id:
            note_parts.append(f"scene={location_id}")
        if dialogue:
            if speaker and not (dialogue.startswith(f"{speaker}:") or dialogue.startswith(f"{speaker}：")):
                note_parts.append(f"dialogue={speaker}: {dialogue}")
            else:
                note_parts.append(f"dialogue={dialogue}")
        if excerpt:
            note_parts.append(f"excerpt={excerpt}")

        ET.SubElement(
            clip_el,
            "marker",
            {
                "start": "0s",
                "duration": frame_dur_str,
                "value": marker_value,
                "note": " | ".join(note_parts),
            },
        )

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"


def _escape_subtitles_filter_path(srt_path: Path) -> str:
    """Escape a filesystem path for FFmpeg's libass subtitles filter argument."""
    raw = str(srt_path.resolve())
    for ch in ("\\", ":", "'", "[", "]", ",", ";"):
        raw = raw.replace(ch, f"\\{ch}")
    return raw


def _subtitles_filter_expr(srt_path: Path) -> str:
    escaped = _escape_subtitles_filter_path(srt_path)
    return (
        f"subtitles=filename='{escaped}':"
        "force_style='FontSize=18,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,BorderStyle=1,Outline=2,MarginV=28'"
    )


def _video_norm_chain(width: int, height: int, fps_str: str, duration: float) -> str:
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        f"fps={fps_str},format=yuv420p,setsar=1,settb=AVTB,"
        f"tpad=stop_mode=clone:stop_duration=0.25,"
        f"trim=0:{duration:.6f},setpts=PTS-STARTPTS"
    )


def _audio_norm_chain(
    input_idx: int,
    *,
    has_audio: bool,
    duration: float,
    normalize_audio: bool,
    fade_in_sec: float = 0.0,
    fade_out_sec: float = 0.0,
) -> str:
    aformat = f"aformat=sample_fmts=fltp:sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=stereo"
    if has_audio:
        parts = [f"[{input_idx}:a]aresample={AUDIO_SAMPLE_RATE},{aformat}"]
        if normalize_audio:
            parts.append(LOUDNORM_FILTER)
            # loudnorm upsamples internally to 192 kHz; resample back so all inputs match.
            parts.append(f"aresample={AUDIO_SAMPLE_RATE},{aformat}")
        parts.append(f"apad=whole_dur={duration:.6f}")
        parts.append(f"atrim=0:{duration:.6f}")
        parts.append("asetpts=PTS-STARTPTS")
    else:
        parts = [
            f"anullsrc=r={AUDIO_SAMPLE_RATE}:cl=stereo",
            aformat,
            f"atrim=0:{duration:.6f}",
            "asetpts=PTS-STARTPTS",
        ]

    if fade_in_sec > 0.0 and fade_in_sec < duration * 0.25:
        parts.append(f"afade=t=in:st=0:d={fade_in_sec:.6f}")
    if fade_out_sec > 0.0 and fade_out_sec < duration * 0.25:
        st = max(0.0, duration - fade_out_sec)
        parts.append(f"afade=t=out:st={st:.6f}:d={fade_out_sec:.6f}")
    return ",".join(parts)


def _build_pro_filtergraph(
    clips: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    fps_str: str,
    transition_sec: float,
    normalize_audio: bool,
    burn_srt_path: Path | None,
) -> tuple[str, str, str]:
    """Build multi-clip FFmpeg filter_complex with scene-aware xfade/acrossfade & loudnorm."""
    n = len(clips)
    timeline = _compute_timeline(clips, transition_sec=transition_sec)
    same_scene_with_next = [
        (i + 1 < n and timeline[i + 1]["same_scene"]) for i in range(n)
    ]

    filters: list[str] = []
    for i, entry in enumerate(timeline):
        dur = entry["duration"]
        v_chain = _video_norm_chain(width, height, fps_str, dur)
        filters.append(f"[{i}:v]{v_chain}[v{i}]")

        need_fade_in = (i > 0 and entry["same_scene"])
        need_fade_out = same_scene_with_next[i]
        # Also apply micro-fades on cross-scene cuts if transition_sec was 0 / below min xfade.
        if i > 0 and not entry["same_scene"] and entry["overlap"] < MIN_XFADE_DURATION:
            need_fade_in = True
        if i + 1 < n and not timeline[i + 1]["same_scene"] and timeline[i + 1]["overlap"] < MIN_XFADE_DURATION:
            need_fade_out = True

        clip_has_audio = bool(entry["clip"].get("has_audio", False))
        clip_audible = bool(entry["clip"].get("audio_audible", True))
        a_chain = _audio_norm_chain(
            i,
            has_audio=clip_has_audio,
            duration=dur,
            normalize_audio=bool(normalize_audio and clip_has_audio and clip_audible),
            fade_in_sec=SAME_SCENE_AUDIO_FADE_SEC if need_fade_in else 0.0,
            fade_out_sec=SAME_SCENE_AUDIO_FADE_SEC if need_fade_out else 0.0,
        )
        filters.append(f"{a_chain}[a{i}]")

    cur_v = "v0"
    cur_a = "a0"
    cum_dur = timeline[0]["duration"]

    for i in range(1, n):
        entry = timeline[i]
        dur = entry["duration"]
        overlap = entry["overlap"]
        next_v = f"vm{i}"
        next_a = f"am{i}"

        if not entry["same_scene"] and overlap >= MIN_XFADE_DURATION:
            offset = max(0.0, cum_dur - overlap)
            filters.append(
                f"[{cur_v}][v{i}]xfade=transition=fadeblack:duration={overlap:.6f}:offset={offset:.6f},settb=AVTB[{next_v}]"
            )
            filters.append(
                f"[{cur_a}][a{i}]acrossfade=d={overlap:.6f}:c1=tri:c2=tri[{next_a}]"
            )
            cum_dur = offset + dur
        else:
            filters.append(f"[{cur_v}][v{i}]concat=n=2:v=1:a=0,settb=AVTB[{next_v}]")
            filters.append(f"[{cur_a}][a{i}]concat=n=2:v=0:a=1[{next_a}]")
            cum_dur = cum_dur + dur

        cur_v = next_v
        cur_a = next_a

    if burn_srt_path is not None:
        filters.append(f"[{cur_v}]{_subtitles_filter_expr(burn_srt_path)},format=yuv420p[vout]")
        cur_v = "vout"
    else:
        filters.append(f"[{cur_v}]format=yuv420p[vout]")
        cur_v = "vout"

    return ";".join(filters), f"[{cur_v}]", f"[{cur_a}]"


def _run_ffmpeg_encode(
    ffmpeg_bin: str,
    input_paths: list[Path],
    filter_complex: str,
    v_map: str,
    a_map: str,
    tmp_out: Path,
) -> tuple[bool, str]:
    cmd = [ffmpeg_bin, "-y"]
    for p in input_paths:
        cmd.extend(["-i", str(p)])
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            v_map,
            "-map",
            a_map,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    ok = proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0
    return ok, (proc.stderr or "")[-600:]


def _run_normalized_fallback(
    ffmpeg_bin: str,
    clips: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    fps_str: str,
    normalize_audio: bool,
    burn_srt_path: Path | None,
    tmp_out: Path,
) -> tuple[bool, str]:
    """Cleanly normalize & concat 1..N clips without xfade (guaranteed reliable fallback)."""
    input_paths = [c["path"] for c in clips]
    filters: list[str] = []
    concat_inputs: list[str] = []

    for i, clip in enumerate(clips):
        dur = clip["duration"]
        v_chain = _video_norm_chain(width, height, fps_str, dur)
        filters.append(f"[{i}:v]{v_chain}[v{i}]")
        clip_has_audio = bool(clip.get("has_audio", False))
        clip_audible = bool(clip.get("audio_audible", True))
        a_chain = _audio_norm_chain(
            i,
            has_audio=clip_has_audio,
            duration=dur,
            normalize_audio=bool(normalize_audio and clip_has_audio and clip_audible),
        )
        filters.append(f"{a_chain}[a{i}]")
        concat_inputs.append(f"[v{i}][a{i}]")

    if len(clips) == 1:
        cur_v, cur_a = "v0", "a0"
    else:
        filters.append(f"{''.join(concat_inputs)}concat=n={len(clips)}:v=1:a=1[vc][ac]")
        cur_v, cur_a = "vc", "ac"

    if burn_srt_path is not None:
        burn_filters = list(filters) + [
            f"[{cur_v}]{_subtitles_filter_expr(burn_srt_path)},format=yuv420p[vout]"
        ]
        ok, _err = _run_ffmpeg_encode(
            ffmpeg_bin, input_paths, ";".join(burn_filters), "[vout]", f"[{cur_a}]", tmp_out
        )
        if ok:
            return True, ""

    plain_filters = list(filters) + [f"[{cur_v}]format=yuv420p[vout]"]
    return _run_ffmpeg_encode(
        ffmpeg_bin, input_paths, ";".join(plain_filters), "[vout]", f"[{cur_a}]", tmp_out
    )


def _run_demuxer_concat_fallback(
    ffmpeg_bin: str,
    input_paths: list[Path],
    tmp_out: Path,
) -> tuple[bool, str]:
    """Last-resort ffmpeg concat demuxer fallback if all filtergraph passes fail."""
    list_file = tmp_out.with_suffix(".concat.txt")
    try:
        lines = []
        for p in input_paths:
            escaped = str(p).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd_re = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd_re, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
            return True, ""

        cmd_copy = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        proc2 = subprocess.run(cmd_copy, capture_output=True, text=True, check=False)
        ok = proc2.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0
        return ok, (proc2.stderr or proc.stderr or "")[-600:]
    finally:
        list_file.unlink(missing_ok=True)


def merge_cinema_clips_pro(
    clips_meta: list[dict[str, Any]],
    out_mp4: Path,
    *,
    title: str = "movie",
    width: int = 640,
    height: int = 832,
    fps: float = 24.0,
    transition_sec: float = 0.35,
    normalize_audio: bool = True,
    burn_subtitles: bool = False,
) -> dict[str, Any]:
    """Merge short-drama clips with scene-aware xfade/acrossfade, EBU R128 loudness, SRT & FCPXML."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found in PATH")

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path = out_path.with_suffix(".srt")
    fcpxml_path = out_path.with_suffix(".fcpxml")

    resolved_clips: list[dict[str, Any]] = []
    for idx, raw in enumerate(clips_meta):
        raw_p = raw.get("path")
        if not raw_p:
            continue
        p = Path(raw_p).resolve()
        if not p.is_file() or p.stat().st_size == 0:
            continue
        resolved = dict(raw)
        resolved["path"] = p
        resolved["shot_id"] = str(raw.get("shot_id") or f"clip_{idx + 1:04d}").strip()
        resolved["duration"] = _resolve_clip_duration(resolved, prefer_probe=True)
        has_audio = _probe_has_audio(p)
        resolved["has_audio"] = has_audio
        resolved["audio_audible"] = (
            _probe_audio_is_audible(ffmpeg_bin, p) if (has_audio and normalize_audio) else False
        )
        resolved_clips.append(resolved)

    if not resolved_clips:
        raise ValueError("No valid MP4 clips supplied to merge_cinema_clips_pro")

    # libx264 yuv420p requires even width and height.
    even_w = max(2, (int(width) // 2) * 2)
    even_h = max(2, (int(height) // 2) * 2)
    fps_val = float(fps) if math.isfinite(float(fps)) and float(fps) > 0 else 24.0
    fps_str = f"{fps_val:g}"

    min_dur = min(c["duration"] for c in resolved_clips)
    supports_xfade = (
        _ffmpeg_supports_filter(ffmpeg_bin, "xfade")
        and _ffmpeg_supports_filter(ffmpeg_bin, "acrossfade")
    )
    use_loudnorm = bool(normalize_audio) and _ffmpeg_supports_filter(ffmpeg_bin, "loudnorm")
    can_try_pro = len(resolved_clips) >= 2 and min_dur >= MIN_PRO_CLIP_DURATION and supports_xfade

    # Always write companion FCPXML & SRT files.
    fcpxml_text = build_fcpxml_timeline(
        title,
        resolved_clips,
        width=even_w,
        height=even_h,
        fps=fps_val,
    )
    fcpxml_path.write_text(fcpxml_text, encoding="utf-8")

    effective_transition = float(transition_sec) if (
        can_try_pro
        and math.isfinite(float(transition_sec))
        and float(transition_sec) >= MIN_XFADE_DURATION
    ) else 0.0
    srt_text = build_srt_subtitles(resolved_clips, transition_sec=effective_transition)
    srt_path.write_text(srt_text, encoding="utf-8")

    want_burn = (
        bool(burn_subtitles)
        and bool(srt_text.strip())
        and _ffmpeg_supports_filter(ffmpeg_bin, "subtitles")
    )
    burn_srt_arg: Path | None = srt_path if want_burn else None

    input_paths = [c["path"] for c in resolved_clips]
    tmp_out = out_path.with_name(f".{out_path.stem}.tmp.mp4")
    used_pro_filter = False
    last_err = ""

    try:
        rendered = False
        if can_try_pro:
            # First try with subtitle burn-in if requested and supported; fall back to non-burn pro graph.
            if burn_srt_arg is not None:
                fg, v_map, a_map = _build_pro_filtergraph(
                    resolved_clips,
                    width=even_w,
                    height=even_h,
                    fps_str=fps_str,
                    transition_sec=effective_transition,
                    normalize_audio=use_loudnorm,
                    burn_srt_path=burn_srt_arg,
                )
                rendered, last_err = _run_ffmpeg_encode(
                    ffmpeg_bin, input_paths, fg, v_map, a_map, tmp_out
                )
            if not rendered:
                fg, v_map, a_map = _build_pro_filtergraph(
                    resolved_clips,
                    width=even_w,
                    height=even_h,
                    fps_str=fps_str,
                    transition_sec=effective_transition,
                    normalize_audio=use_loudnorm,
                    burn_srt_path=None,
                )
                rendered, last_err = _run_ffmpeg_encode(
                    ffmpeg_bin, input_paths, fg, v_map, a_map, tmp_out
                )
            if not rendered and use_loudnorm:
                fg, v_map, a_map = _build_pro_filtergraph(
                    resolved_clips,
                    width=even_w,
                    height=even_h,
                    fps_str=fps_str,
                    transition_sec=effective_transition,
                    normalize_audio=False,
                    burn_srt_path=None,
                )
                rendered, last_err = _run_ffmpeg_encode(
                    ffmpeg_bin, input_paths, fg, v_map, a_map, tmp_out
                )
            if rendered:
                used_pro_filter = True

        if not rendered:
            # If we fell back from pro multi-clip filter, re-sync SRT timestamps to 0s overlap.
            if can_try_pro:
                srt_text = build_srt_subtitles(resolved_clips, transition_sec=0.0)
                srt_path.write_text(srt_text, encoding="utf-8")
                burn_srt_arg = (
                    srt_path
                    if (bool(burn_subtitles) and bool(srt_text.strip()) and _ffmpeg_supports_filter(ffmpeg_bin, "subtitles"))
                    else None
                )

            rendered, last_err = _run_normalized_fallback(
                ffmpeg_bin,
                resolved_clips,
                width=even_w,
                height=even_h,
                fps_str=fps_str,
                normalize_audio=use_loudnorm,
                burn_srt_path=burn_srt_arg,
                tmp_out=tmp_out,
            )
            if not rendered and use_loudnorm:
                # Retry normalized fallback without loudnorm in case loudnorm choked on an exotic stream.
                rendered, last_err = _run_normalized_fallback(
                    ffmpeg_bin,
                    resolved_clips,
                    width=even_w,
                    height=even_h,
                    fps_str=fps_str,
                    normalize_audio=False,
                    burn_srt_path=None,
                    tmp_out=tmp_out,
                )
            if not rendered:
                rendered, last_err = _run_demuxer_concat_fallback(ffmpeg_bin, input_paths, tmp_out)

        if not rendered:
            raise RuntimeError(f"ffmpeg post-production merge failed: {last_err}")

        tmp_out.replace(out_path)
    finally:
        tmp_out.unlink(missing_ok=True)

    probed_total = _probe_duration_exact(out_path, select_video=False)
    if probed_total is None:
        tl = _compute_timeline(
            resolved_clips,
            transition_sec=effective_transition if used_pro_filter else 0.0,
        )
        probed_total = tl[-1]["end"] if tl else 0.0

    return {
        "mp4_path": out_path,
        "srt_path": srt_path,
        "fcpxml_path": fcpxml_path,
        "total_duration": round(float(probed_total), 3),
        "clip_count": len(resolved_clips),
        "used_pro_filter": used_pro_filter,
    }
