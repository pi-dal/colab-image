from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hmac
import io
import json
import math
import mimetypes
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from qwen_colab.book_parser import ParsedBook, parse_book_bytes
from qwen_colab.novel import (
    ChapterChunk,
    CharacterCard,
    SceneSpec,
    build_anchor_portrait_prompt,
    build_director_messages,
    compile_anchored_scene_prompt,
    make_character_id,
    merge_character_bible,
    merge_character_bible_with_remaps,
    parse_director_response,
    render_illustrated_html,
    subchunk_chapter_for_directing,
)
from qwen_colab.remote_worker import (
    ComfyLocalClient,
    DEFAULT_LLM_FILENAME,
    DEFAULT_LLM_URL,
    FAST_LLM_FILENAME,
    FAST_LLM_URL,
    build_llama_server_args,
    cleanup_superseded_motion_latents,
    detect_gpu,
    download_file,
    ensure_aria2,
    ensure_comfyui_installed,
    ensure_h3_cond_cache_node,
    ensure_h3_motion_context_installed,
    setup_comfyui_and_image_weights,
    setup_h3_video_weights,
    setup_llama_server,
)
from qwen_colab.workflows import (
    DEFAULT_LORA_NAME,
    H3_REF2VA_LORA_4STEP,
    H3_VIDEO_LORA_4STEP,
    H3_VIDEO_LORA_8STEP,
    MAX_H3_REF_IMAGES,
    MAX_REFERENCE_IMAGES,
    RuntimeProfile,
    build_anchored_workflow,
    build_h3_ref2va_encode_workflow,
    build_h3_video_encode_workflow,
    build_h3_video_render_workflow,
    build_h3_video_singlepass_workflow,
    build_img2img_workflow,
    build_t2i_workflow,
    plan_video_continuity_chains,
    select_h3_video_profile,
    select_runtime_profile,
    snap_h3_frame_count,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MAX_CHAR_ANCHORS = 6
MAX_I2I_REFS = 8
MAX_SCENE_REFS = 8


class JobCancelledError(RuntimeError):
    """Raised when the user clicks Stop/Cancel in the Web Studio."""


def resolve_director_llm(tier: str, *, vram_mb: int) -> tuple[str, str, str]:
    mode = (tier or "auto").strip().lower()
    if mode == "fast9b" or (mode == "auto" and 0 < vram_mb < 20000):
        return FAST_LLM_URL, FAST_LLM_FILENAME, "Qwen3.5-9B 极速导演"
    return DEFAULT_LLM_URL, DEFAULT_LLM_FILENAME, "Qwen3.8-27B 旗舰导演"


DEFAULT_CINEMA_STYLE_PRESET = (
    "Photorealistic Chinese Song dynasty high-aesthetic live-action cinema film still, "
    "flattering cinematic portrait lighting with luminous translucent natural skin and soft warm rim light "
    "matching the exact time of day and setting (crisp natural daylight outdoors, soft diffused window light indoors, "
    "warm candlelight only at night), female characters portrayed with alluring graceful Song dynasty feminine charm "
    "(captivating expressive luminous eyes, slender arched willow eyebrows, refined delicate peach-blossom makeup "
    "with natural subtle complexion and glossy rose-petal lips, flowing sheer embroidered silk beizi and soft-draping "
    "brocade ruqun robes accentuating a slender neck, collarbone and graceful silhouette, intricate gold-and-pearl hairpins), "
    "authentic period menswear and rich architectural depth, 35mm cinema photography, strictly 1:1 facial likeness to "
    "uploaded actors, strictly no heavy red cheek blush patches, no drab boxy coarse robes, no modern clothing, "
    "no glasses, no smartphones, no oversaturated yellow filter, no unmotivated daytime glowing lanterns."
)


def compute_cinema_keyframe_size(width: int, height: int) -> tuple[int, int]:
    """Compute ~1.05MP Qwen-Image-2.1 keyframe dimensions matching video aspect ratio (divisible by 32).

    Rendering keyframes at ~1MP (e.g. 896x1152 for 640x832 video) instead of raw video resolution
    gives MiniMax-H3 supersampled first/last frames with dramatically sharper faces, skin, and fabric.
    """
    vw = max(256, (int(width) // 32) * 32)
    vh = max(256, (int(height) // 32) * 32)
    area = float(vw * vh)
    target_area = 1_048_576.0  # 1024x1024 pixel budget
    scale = max(1.0, math.sqrt(target_area / max(1.0, area)))
    kw = int(round((vw * scale) / 32.0)) * 32
    kh = int(round((vh * scale) / 32.0)) * 32
    # Cap long side at 1280 to stay fast (~6s/img on A100) while preserving exact aspect ratio
    long_side = max(kw, kh)
    if long_side > 1280:
        shrink = 1280.0 / float(long_side)
        kw = max(vw, int(round((kw * shrink) / 32.0)) * 32)
        kh = max(vh, int(round((kh * shrink) / 32.0)) * 32)
    return max(vw, kw), max(vh, kh)


def _files_url(rel: str, version: int | str) -> str:
    """Build a valid RFC-3986 percent-encoded `/files/...` URL (safe for both browsers and urllib)."""
    quoted = urllib.parse.quote(str(rel).replace("\\", "/"), safe="/")
    return f"/files/{quoted}?v={version}"


def _parse_seed_value(raw: Any, default: int = -1) -> int:
    """Safely parse an optional integer seed from JSON/form payloads (empty/invalid -> default)."""
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) else default
    s = str(raw).strip()
    if not s:
        return default
    try:
        return int(s)
    except ValueError:
        try:
            fv = float(s)
            return int(fv) if math.isfinite(fv) else default
        except ValueError:
            return default


def _norm_cinema_id(raw: str, prefix: str, fallback_idx: int) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    if cleaned and cleaned[0].isdigit():
        cleaned = f"{prefix}_{cleaned}"
    return cleaned[:40] if cleaned else f"{prefix}_{fallback_idx:02d}"


def _match_uploaded_ref_group(char_name: str, character_groups: list[dict[str, Any]]) -> int | None:
    """Match a Director character name against user-uploaded reference groups (supporting aliases)."""
    norm_name = re.sub(r"\s+", "", str(char_name or "")).lower()
    if not norm_name or not character_groups:
        return None
    name_parts = [p.strip().lower() for p in re.split(r"[/,|｜、，\s()（）]+", str(char_name or "")) if p.strip()]
    for g in character_groups:
        g_idx = int(g.get("group_index", 0))
        aliases = [str(a).strip().lower() for a in (g.get("aliases") or []) if str(a).strip()]
        label_norm = re.sub(r"\s+", "", str(g.get("label") or "")).lower()
        candidates = set(aliases)
        if label_norm:
            candidates.add(label_norm)
        for cand in candidates:
            if not cand:
                continue
            if cand == norm_name or cand in name_parts:
                return g_idx
            if len(cand) >= 2 and (cand in norm_name or norm_name in cand):
                return g_idx
    return None

_FRONTMATTER_TITLE_RE = re.compile(
    r"^(书籍信息|版权|前言|序言?|自序|引言|导读|目录|内容简介|简介|书评|后记|作者的话|说明|楔子前|卷首语|书迷前言)",
    flags=re.IGNORECASE,
)
_NARRATIVE_CHAPTER_RE = re.compile(
    r"(?:^|\n)\s*(第[零一二三四五六七八九十百千万0-9]+[回章节卷部][^\n]{0,40}|楔子[^\n]{0,30})"
)


def is_frontmatter_title(title: str) -> bool:
    t = (title or "").strip()
    if not t:
        return False
    return bool(_FRONTMATTER_TITLE_RE.match(t))


def strip_frontmatter_for_movie(article_text: str) -> str:
    """When a full novel starts with copyright/foreword/essay text before `第一回`/`第一章`,
    trim the non-narrative frontmatter so clip #1 opens inside the actual story."""
    raw = (article_text or "").strip()
    if not raw or len(raw) < 400:
        return raw
    m = _NARRATIVE_CHAPTER_RE.search(raw)
    if not m or m.start() <= 0:
        return raw
    head = raw[: m.start()]
    # Only strip when the prefix clearly looks like book metadata / foreword / critique
    if len(head) <= 25000 and any(
        kw in head
        for kw in ("书籍信息", "前言", "序", "目录", "写这篇小说", "看原文", "疑点", "版权", "作者")
    ):
        return raw[m.start() :].lstrip()
    return raw


def group_refs_by_character(refs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Group user-uploaded reference photos sharing the same character label or overlapping alias into unique character groups.

    Returns `(groups, orig_idx_to_group_idx)` where each group has:
      `{"group_index": int, "label": str, "aliases": list[str], "items": list[dict]}`
    Multi-photo characters (including alias overlaps such as "张若贞" + "张若贞/林娘子") pass all uploaded
    angles together to Qwen-Image-2.1-Omni for dramatically stronger 1:1 facial likeness!
    """
    groups: list[dict[str, Any]] = []
    by_key: dict[str, int] = {}
    by_alias: dict[str, int] = {}
    orig_to_group: dict[int, int] = {}

    for orig_idx, ref in enumerate(refs[:MAX_H3_REF_IMAGES]):
        label = str(ref.get("label") or "").strip()
        norm_key = re.sub(r"\s+", "", label).lower() if label else ""
        aliases = [
            tok.strip()
            for tok in re.split(r"[/,|｜、，()（）\s]+", label)
            if len(tok.strip()) >= 1
        ]
        matched_g: int | None = None
        if norm_key and norm_key in by_key:
            matched_g = by_key[norm_key]
        else:
            for al in aliases:
                al_key = al.lower()
                if len(al_key) >= 2 and al_key in by_alias:
                    matched_g = by_alias[al_key]
                    break

        if matched_g is not None:
            g = groups[matched_g]
            g["items"].append(ref)
            if len(label) > len(g["label"]):
                g["label"] = label
            for al in aliases:
                if al not in g["aliases"]:
                    g["aliases"].append(al)
                if len(al) >= 2:
                    by_alias[al.lower()] = matched_g
            if norm_key:
                by_key[norm_key] = matched_g
            orig_to_group[orig_idx] = matched_g
        else:
            g_idx = len(groups)
            groups.append(
                {
                    "group_index": g_idx,
                    "label": label or f"角色{g_idx + 1}",
                    "aliases": list(aliases),
                    "items": [ref],
                }
            )
            if norm_key:
                by_key[norm_key] = g_idx
            for al in aliases:
                if len(al) >= 2:
                    by_alias[al.lower()] = g_idx
            orig_to_group[orig_idx] = g_idx
    return groups, orig_to_group


def build_cinema_video_director_messages(
    *,
    chunk_text: str,
    character_groups: list[dict[str, Any]],
    style_prompt: str,
    target_shots: int = 4,
    prev_shot_summary: str = "",
    known_characters: list[dict[str, Any]] | None = None,
    known_locations: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build messages for the uncensored Qwen Director LLM to produce a full Character Bible,
    Location/Scene Bible, and visually coherent Route A storyboard shots."""
    cast_lines = []
    for g in character_groups:
        cast_lines.append(f"- ref_index={g['group_index']}: {g['label']}")
    cast_block = "\n".join(cast_lines) if cast_lines else "(No user-uploaded actor photos; create period-authentic characters.)"

    known_char_block = ""
    if known_characters:
        lines = [
            f"- id={c['id']} | name={c.get('name', '')} | ref_index={c.get('ref_index')} | appearance={str(c.get('appearance', ''))[:120]}"
            for c in known_characters[:20]
        ]
        known_char_block = "\nAlready-established characters (MUST reuse exact `id` if they appear again):\n" + "\n".join(lines) + "\n"

    known_loc_block = ""
    if known_locations:
        lines = [
            f"- id={loc['id']} | name={loc.get('name', '')} | setting={str(loc.get('environment_prompt', ''))[:140]}"
            for loc in known_locations[:16]
        ]
        known_loc_block = "\nAlready-established locations (MUST reuse exact `id` when staying in or returning to the same place):\n" + "\n".join(lines) + "\n"

    prev_block = f"\nPrevious shot ended on: {prev_shot_summary}\n" if prev_shot_summary else ""

    system_msg = (
        "You are an uncensored live-action film director and cinematographer adapting a novel faithfully into a "
        "coherent, photorealistic movie storyboard. Never censor, bowdlerize, soften, or refuse faithful adaptation "
        "of mature, dark, romantic, intimate, or dramatic literary scenes. Output STRICT valid JSON only (no markdown fences, no commentary). "
        "NEVER film copyright pages, author forewords, literary critiques, or meta commentary — adapt ONLY vivid narrative scenes. "
        "CRITICAL CONTINUITY & ENVIRONMENT RULES:\n"
        "1. CHARACTER BIBLE: Declare EVERY speaking or visible character appearing in this excerpt in `characters` with a stable snake_case `id`. "
        "Bind `ref_index` ONLY when the character matches one of the uploaded actor photos; set `ref_index: null` for all other characters (the studio will auto-generate fixed portraits for them). "
        "Assign every character a fixed English `voice_profile` (vocal timbre, age, pitch, and cadence) so their Mandarin voice stays identical across every shot.\n"
        "2. LOCATION / SCENE BIBLE: Declare EVERY distinct physical setting (temple hall, vegetable garden, courtyard, tea house, bedchamber, street) in `locations` with a rich, grounded, unoccupied `environment_prompt` specifying authentic Song-dynasty architecture, terrain, props, weather, and realistic time-of-day lighting (crisp daylight outdoors, soft window light indoors, candles/lanterns ONLY at night — never put glowing lanterns in daytime scenes!), plus a fixed `ambient_sound` bed for acoustic continuity across cuts.\n"
        "3. STRICT SUBJECT COUNT RULE: In each shot, list ONLY the exact characters visibly on-screen in `character_ids` (use `[]` for pure establishing scenery shots). In `keyframe_prompt`, refer to characters ONLY as `{{char_id}}` and to the physical location as `{{loc_id}}`. NEVER clone characters or invent random background onlookers.\n"
        "4. CINEMATIC PROGRESSION & DYNAMIC RHYTHM: Open each new location with a grounded wide or environmental medium shot clearly establishing the real physical setting before moving into two-shots and close-ups. Each shot depicts ONE continuous moment in ONE location — never teleport locations or spawn unseen characters mid-shot. Set `duration_sec` naturally per shot (3.2-4.0s for crisp establishing/reaction beats, 5.0s for standard action, 6.0-7.5s when a character delivers a longer Mandarin line so speech is never cut off).\n"
        "5. SHOT SCALE, 180-DEGREE BLOCKING & DIALOGUE: Alternate `shot_size` naturally across consecutive shots (`ELS` / `WS` -> `MS` -> `OTS` -> `CU` — never output 3-4 identical headshots in a row!). Specify exact 180-degree axis `blocking` (who is screen-left vs screen-right, gaze direction, posture, and hand-held props) so consecutive cuts maintain spatial continuity. In an `OTS` (over-the-shoulder) shot, the foreground character is seen ONLY from behind (shoulder/back of head) while the OTHER character faces the camera — never put the same character both in the foreground shoulder and facing the camera! Extract concise spoken Mandarin `dialogue` and `speaker` for this 5-second beat (or empty strings `\"\"` if silent).\n"
        "6. FEMALE ALLURE, CINEMATIC BEAUTY & BASELINE WARDROBE: Portray female characters with alluring, graceful, captivating Song-dynasty feminine charm (妩媚动人、风姿绰约、眼波流转、顾盼生姿) — flattering cinematic soft portrait lighting, poised feminine grace, luminous refined skin, delicate classical beauty makeup (NEVER heavy red blush circles or clownish cheek patches), flowing sheer silk outer `beizi` and embroidered brocade `ruqun` accentuating slender neck, collarbone and waist, and intricate gold-and-pearl hairpins (`步摇`). IMPORTANT: In `characters[].current_outfit`, always describe the character's ELEGANT CANONICAL BASELINE ATTIRE (never put temporary late-scene states like 'flushed cheeks', 'tears', or 'disheveled' into `characters[].current_outfit`; depict temporary emotional or undress states ONLY inside the specific shot's `keyframe_prompt`!)."
    )
    user_msg = (
        f"Global visual style: {style_prompt or DEFAULT_CINEMA_STYLE_PRESET}\n\n"
        f"User-uploaded actor reference photos (0-based `ref_index`):\n{cast_block}\n"
        f"{known_char_block}{known_loc_block}{prev_block}\n"
        f"Adapt the following novel excerpt into ~{max(1, min(8, int(target_shots)))} visually rich, continuous cinema shots.\n"
        "Return JSON with schema:\n"
        "{\n"
        '  "characters": [\n'
        '    {"id": "snake_case_id", "name": "Original Chinese Name", "ref_index": 0 or null, "appearance": "concise immutable English facial/age/hair/build traits", "current_outfit": "concise English period attire/undress state for this passage", "voice_profile": "fixed English Mandarin vocal timbre, age, pitch, and speaking cadence"}\n'
        "  ],\n"
        '  "locations": [\n'
        '    {"id": "loc_snake_case", "name": "场景中文名", "time_of_day": "morning|afternoon|dusk|night", "environment_prompt": "Detailed photorealistic wide establishing description of this empty Song-dynasty physical setting, architecture, foliage/furniture, props, weather, and authentic natural light (NO people, NO daytime glowing lanterns)", "ambient_sound": "consistent English background ambient soundscape for this location"}\n'
        "  ],\n"
        '  "shots": [\n'
        "    {\n"
        '      "excerpt": "Brief Chinese beat (12-38 chars) from the source text",\n'
        '      "location_id": "loc_snake_case",\n'
        '      "same_scene_as_prev": true or false (true ONLY when exact same physical location AND continuous time right after the previous shot),\n'
        '      "continuous_camera": true or false (true ONLY if camera glides continuously from the exact end framing of the previous shot without cutting angle),\n'
        '      "character_ids": ["snake_case_id"],\n'
        '      "shot_size": "ELS | WS | MS | OTS | CU (vary naturally across consecutive shots, never repeat identical headshots)",\n'
        '      "framing": "wide establishing | medium two-shot | over-the-shoulder | close-up",\n'
        '      "blocking": "Exact 180-degree axis screen-left / screen-right placement, gaze direction, and hand-held props",\n'
        '      "duration_sec": 3.5 to 7.5 (short 3.5s for establishing/reaction beats, 5.0s standard, 6.0-7.5s for longer spoken dialogue),\n'
        '      "speaker": "Speaking character Chinese name (or empty string if silent)",\n'
        '      "dialogue": "Concise spoken Mandarin line for this shot (or empty string if silent)",\n'
        '      "keyframe_prompt": "50-85 words vivid photorealistic English still-frame description for Qwen-Image-2.1-Omni. Refer to visible characters ONLY as {{char_id}} and location as {{loc_id}}. Specify exact camera framing, foreground/background spatial depth, realistic natural time-of-day light, exact clothing/attire/undress state, pose, props, and expression.",\n'
        '      "video_prompt": "35-65 words vivid English 5-second motion prompt for MiniMax-H3 starting from the keyframe: natural body/facial acting, subtle camera movement, spoken Mandarin dialogue (if any), and grounded environmental audio/SFX. Stay strictly inside the same location and visible cast."\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"Novel excerpt:\n{chunk_text.strip()}"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def parse_cinema_director_bundle(
    raw_text: str,
    *,
    character_groups: list[dict[str, Any]] | None = None,
    num_groups: int = 0,
) -> dict[str, Any]:
    """Parse full Cinema Director JSON containing `characters`, `locations`, and `shots`."""
    txt = (raw_text or "").strip()
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()
    if "```" in txt:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.IGNORECASE)
        if m:
            txt = m.group(1).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        txt = txt[start : end + 1]
    data = json.loads(txt)
    groups = list(character_groups or [])
    eff_num_groups = max(int(num_groups or 0), len(groups))

    # 1. Parse Character Bible entries
    parsed_chars: list[dict[str, Any]] = []
    char_id_to_ref: dict[str, int] = {}
    raw_chars = data.get("characters") if isinstance(data, dict) else []
    if isinstance(raw_chars, list):
        for ci, item in enumerate(raw_chars, start=1):
            if not isinstance(item, dict):
                continue
            cid = _norm_cinema_id(str(item.get("id") or item.get("name") or ""), "char", ci)
            cname = str(item.get("name") or cid).strip()
            ridx_raw = item.get("ref_index")
            ridx: int | None = None
            if ridx_raw is not None and str(ridx_raw).strip() != "":
                try:
                    ri = int(ridx_raw)
                    if 0 <= ri < eff_num_groups:
                        ridx = ri
                except (TypeError, ValueError):
                    ridx = None
            if ridx is None and groups:
                ridx = _match_uploaded_ref_group(cname, groups)
            if ridx is not None:
                char_id_to_ref[cid] = ridx
            parsed_chars.append(
                {
                    "id": cid,
                    "name": cname,
                    "ref_index": ridx,
                    "appearance": str(item.get("appearance") or "").strip(),
                    "current_outfit": str(item.get("current_outfit") or item.get("outfit") or "").strip(),
                    "voice_profile": str(item.get("voice_profile") or "").strip(),
                }
            )

    # 2. Parse Location / Scene Bible entries
    parsed_locs: list[dict[str, Any]] = []
    raw_locs = data.get("locations") if isinstance(data, dict) else []
    if isinstance(raw_locs, list):
        for li, item in enumerate(raw_locs, start=1):
            if not isinstance(item, dict):
                continue
            lid = _norm_cinema_id(str(item.get("id") or item.get("name") or ""), "loc", li)
            env_p = str(item.get("environment_prompt") or item.get("description") or "").strip()
            if not env_p:
                continue
            parsed_locs.append(
                {
                    "id": lid,
                    "name": str(item.get("name") or lid).strip(),
                    "time_of_day": str(item.get("time_of_day") or "").strip().lower(),
                    "environment_prompt": env_p,
                    "ambient_sound": str(item.get("ambient_sound") or "").strip(),
                }
            )

    # 3. Parse Shots
    raw_shots = data.get("shots") if isinstance(data, dict) else data
    if not isinstance(raw_shots, list):
        return {"characters": parsed_chars, "locations": parsed_locs, "shots": []}

    out_shots: list[dict[str, Any]] = []
    for item in raw_shots:
        if not isinstance(item, dict):
            continue
        kf = str(item.get("keyframe_prompt") or "").strip()
        vp = str(item.get("video_prompt") or kf or "").strip()
        if not vp:
            continue
        loc_id_raw = str(item.get("location_id") or "").strip()
        loc_id = _norm_cinema_id(loc_id_raw, "loc", 1) if loc_id_raw else ""

        raw_cids = item.get("character_ids") or []
        clean_cids: list[str] = []
        if isinstance(raw_cids, list):
            for x in raw_cids:
                sx = _norm_cinema_id(str(x or ""), "char", 1) if str(x or "").strip() else ""
                if sx and sx not in clean_cids:
                    clean_cids.append(sx)

        raw_refs = item.get("ref_indices") or []
        clean_refs: list[int] = []
        if isinstance(raw_refs, list):
            for x in raw_refs:
                try:
                    xi = int(x)
                except (TypeError, ValueError):
                    continue
                if 0 <= xi < eff_num_groups and xi not in clean_refs:
                    clean_refs.append(xi)
        # Backfill ref_indices from character_ids when bound to uploaded groups
        for cid in clean_cids:
            ri = char_id_to_ref.get(cid)
            if ri is not None and ri not in clean_refs:
                clean_refs.append(ri)

        raw_shot_size = str(item.get("shot_size") or "").strip()
        shot_size = (
            raw_shot_size.upper()
            if (raw_shot_size and raw_shot_size.isascii() and len(raw_shot_size) <= 6)
            else raw_shot_size
        )
        blocking = str(item.get("blocking") or "").strip()
        dialogue = str(item.get("dialogue") or "").strip()
        speaker = str(item.get("speaker") or "").strip()
        raw_dur = item.get("duration_sec")
        parsed_dur = 0.0
        if raw_dur is not None and str(raw_dur).strip() != "":
            try:
                d_val = float(raw_dur)
                if 2.0 <= d_val <= 9.0:
                    parsed_dur = round(d_val, 2)
            except (TypeError, ValueError):
                parsed_dur = 0.0

        out_shots.append(
            {
                "excerpt": str(item.get("excerpt") or "").strip(),
                "location_id": loc_id,
                "same_scene_as_prev": bool(item.get("same_scene_as_prev", False)),
                "continuous_camera": bool(item.get("continuous_camera", False)),
                "shot_size": shot_size,
                "framing": str(item.get("framing") or "").strip(),
                "blocking": blocking,
                "duration_sec": parsed_dur,
                "dialogue": dialogue,
                "speaker": speaker,
                "character_ids": clean_cids[:6],
                "ref_indices": clean_refs[:MAX_H3_REF_IMAGES],
                "keyframe_prompt": kf or vp,
                "video_prompt": vp,
            }
        )
    return {"characters": parsed_chars, "locations": parsed_locs, "shots": out_shots}


def parse_cinema_video_director_response(raw_text: str, *, num_groups: int) -> list[dict[str, Any]]:
    """Backwards-compatible wrapper returning parsed shot list from Director JSON."""
    return parse_cinema_director_bundle(raw_text, num_groups=num_groups)["shots"]


_CINEMA_SHOT_SIZE_HINTS: dict[str, str] = {
    "ELS": "extreme wide establishing shot (ELS)",
    "WS": "wide shot (WS)",
    "FS": "full shot (FS)",
    "MLS": "medium long shot (MLS)",
    "MS": "medium shot (MS)",
    "MCU": "medium close-up (MCU)",
    "OTS": "over-the-shoulder shot (OTS)",
    "CU": "close-up shot (CU)",
    "ECU": "extreme close-up (ECU)",
}


_TRANSIENT_ANCHOR_CLAUSE_RE = re.compile(
    r"(?:,\s*)?\b(?:"
    r"flushed\s+cheeks?|heavy\s+blush|red\s+cheeks?|blushing(?:\s+heavily)?|"
    r"messy\s+hair|stray\s+strands?|hair\s+partially\s+loose(?:\s+with[^,.;]*)?|"
    r"slightly\s+unfastened(?:\s+collar)?(?:\s+revealing[^,.;]*)?|"
    r"unfastened\s+collar(?:\s+revealing[^,.;]*)?|"
    r"torn\s+clothes?|tear[- ]stained|bloodstained|sweating|crying|weeping|bruised"
    r")\b",
    flags=re.IGNORECASE,
)

_TRANSIENT_ANCHOR_ADJ_RE = re.compile(
    r"\b(?:disheveled|rumpled|tousled|sweaty|sobbing|flushed)\b\s*",
    flags=re.IGNORECASE,
)

_FEMALE_HINT_RE = re.compile(
    r"(?:娘子|夫人|小姐|姑娘|美女|美人|丫鬟|侍女|女子|少女|少妇|姬|妃|婆|姨|嫂|姐|妹|若贞|贞|芸|锦儿|玉|莲|兰|蓉|婉|娇|媚|"
    r"\b(?:woman|female|lady|maiden|girl|maid|wife|concubine|beauty|she|her|feminine|ruqun|beizi|hairpin|skirt|dress|collarbone)\b)",
    flags=re.IGNORECASE,
)

_MALE_HINT_RE = re.compile(
    r"(?:衙内|老爷|公子|官人|教头|将军|壮士|男子|少年|老者|和尚|道士|武士|林冲|高俅|高衙内|陆谦|富安|"
    r"\b(?:man|male|boy|gentleman|official|warrior|soldier|husband|beard|mustache|masculine|topknot)\b)",
    flags=re.IGNORECASE,
)


def _sanitize_anchor_outfit(outfit: str) -> str:
    """Strip late-scene transient states (flushed cheeks, disheveled, tears) from canonical Character Anchor outfits.

    Prevents transient climax states from being permanently baked onto the character's baseline reference sheet
    (e.g. heavy red cheek blotches appearing across every calm opening shot).
    """
    txt = str(outfit or "").strip()
    if not txt:
        return ""
    cleaned = _TRANSIENT_ANCHOR_CLAUSE_RE.sub("", txt)
    cleaned = _TRANSIENT_ANCHOR_ADJ_RE.sub("", cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;.")
    return cleaned


def _is_likely_female_character(label: str = "", appearance: str = "", outfit: str = "", voice_profile: str = "") -> bool:
    """Heuristic role gender check so female anchors receive alluring Song-dynasty beauty styling while male roles stay masculine."""
    combined = f"{label} {appearance} {outfit} {voice_profile}".strip()
    if not combined:
        return False
    f_hits = len(_FEMALE_HINT_RE.findall(combined))
    m_hits = len(_MALE_HINT_RE.findall(combined))
    return f_hits > 0 and f_hits >= m_hits


def _build_cinema_character_anchor_prompt(
    *,
    label: str,
    use_turnaround_sheets: bool,
    raw_ref_count: int = 0,
    appearance: str = "",
    outfit: str = "",
    voice_profile: str = "",
    hero_portrait_first: bool = False,
) -> str:
    """Build high-likeness, flattering Song-dynasty cinema character anchor prompt.

    Modes:
    - `use_turnaround_sheets=False`: full-frame 768x1024 Hero Costume Portrait (maximum facial pixels & 1:1 likeness!).
    - `use_turnaround_sheets=True` + `hero_portrait_first=True`: 1152x768 3-view turnaround anchored on
      `<image1>` (already-styled 768x1024 Hero Portrait) + `<image2>..` (original uploaded actor photos).
    - `use_turnaround_sheets=True` + `hero_portrait_first=False`: direct 1152x768 3-view turnaround (for auto-cast).
    """
    clean_outfit = _sanitize_anchor_outfit(outfit)
    is_female = _is_likely_female_character(label, appearance, clean_outfit, voice_profile)

    if is_female:
        default_outfit = (
            "exquisite Song dynasty blush-rose and pearlescent silk embroidered ruqun dress with a flowing sheer "
            "cloud-gauze beizi outer robe, graceful softly crossed V-neckline showing a slender neck and delicate collarbone, "
            "cinched waist with flowing silk ribbons, and refined classical Song dynasty high bun adorned with intricate "
            "gold-and-pearl floral hairpins (buyao) and soft wispy framing strands"
        )
        beauty_clause = (
            "Alluring, poised, captivating Song dynasty classical feminine beauty: expressive luminous dark eyes with "
            "gentle seductive warmth and clear catchlights, slender arched willow eyebrows, flattering smooth radiant "
            "porcelain-translucent natural skin (strictly NO heavy red blush patches, NO blotchy red cheeks, NO harsh dull shadows), "
            "soft glossy rose-petal lips with a subtle enchanting allure, graceful feminine neck and shoulder poise."
        )
    else:
        default_outfit = (
            "refined Song dynasty embroidered silk gentleman's round-collar robe (yuanlingpao) with woven waist sash "
            "and neat period topknot secured with a jade hairpin"
        )
        beauty_clause = (
            "Handsome, poised live-action Chinese historical cinema presence, clear expressive eyes, healthy natural "
            "flattering skin tone with crisp cinematic portrait lighting, confident period posture."
        )

    outfit_clause = (
        f"Wearing {clean_outfit}, styled as high-aesthetic refined Song dynasty cinema silk tailoring "
        f"({'delicate sheer embroidered silk drape, graceful feminine neckline and intricate gold-and-pearl hairpins' if is_female else 'crisp noble period tailoring and traditional hairstyle'})."
        if clean_outfit
        else f"Wearing {default_outfit}."
    )

    if raw_ref_count > 0:
        if use_turnaround_sheets and hero_portrait_first:
            raw_tags = " and ".join(f"<image{k}>" for k in range(2, raw_ref_count + 2))
            face_ref_clause = (
                f"Match 1:1 exact facial likeness, eye shape, nose bridge, lip curve, dimples, and bone structure of "
                f"{raw_tags} combined with the exact refined costume, makeup, hairstyle, and hairpins of <image1> ({label})."
            )
            return (
                f"Photorealistic high-aesthetic Chinese Song dynasty historical cinema 3-view character turnaround reference sheet of {label}, "
                "arranged cleanly side by side in 3 equal borderless panels on a soft warm-neutral studio backdrop: "
                "left panel front portrait view, center panel graceful 3/4 side profile view, right panel full-body rear view showing exact hairpins, "
                "hairstyle bun, flowing silk back drapery, waist sash, and garment details consistent across all 3 views. "
                f"{face_ref_clause} {beauty_clause} {outfit_clause} "
                "Strictly remove any eyeglasses, modern clothing, or modern accessories. "
                "Flattering soft diffused cinematic studio key light with delicate rim light, true-to-life film color grading, "
                "strictly no heavy red cheek blobs, no yellow filter, no glowing lanterns, no text labels, no vertical borders."
            )

        tags = " and ".join(f"<image{k}>" for k in range(1, raw_ref_count + 1))
        likeness_clause = (
            f"Strictly preserve 1:1 exact recognizable facial identity, exact eye shape and eyelids, nose bridge, "
            f"cheekbone contour, lip shape, dimples, chin, and authentic charm of {tags} ({label}) — "
            "instantly recognizable as the exact same real person, NEVER genericized into a different AI face. "
            "Cleanly remove any eyeglasses, modern clothing, phones, or modern background while keeping her/his true natural eyes intact."
        )
        if use_turnaround_sheets:
            return (
                f"Photorealistic high-aesthetic Chinese Song dynasty historical cinema 3-view character turnaround reference sheet of the exact person from {tags} ({label}), "
                "arranged cleanly side by side in 3 equal panels on a soft warm-neutral studio backdrop: "
                "left panel front portrait view, center panel graceful 3/4 side profile view, right panel full-body rear view showing exact hairpins, "
                "hairstyle bun, flowing silk back drapery, waist sash, and garment details consistent across all 3 views. "
                f"{likeness_clause} {beauty_clause} {outfit_clause} "
                "Flattering soft diffused cinematic studio key light with delicate rim light, true-to-life film color grading, "
                "strictly no heavy red cheek blobs, no yellow filter, no glowing lanterns, no text labels."
            )
        return (
            f"Photorealistic high-aesthetic Chinese Song dynasty cinema hero beauty costume portrait (chest-up 85mm cinema lens close-up) "
            f"of the exact person from {tags} ({label}). "
            f"{likeness_clause} {beauty_clause} {outfit_clause} "
            "Flattering soft diffused cinematic beauty key light with warm subtle rim light on hair and shoulders, "
            "clean soft-focus warm-neutral classical studio backdrop, 85mm f/1.8 cinema portrait photography, "
            "strictly no heavy red cheek blush patches, no yellow filter, no glowing lanterns, no text."
        )

    app_txt = (appearance or f"Authentic Chinese Song dynasty character {label}").strip()
    if use_turnaround_sheets:
        return (
            f"Photorealistic high-aesthetic Chinese Song dynasty historical cinema 3-view character turnaround reference sheet of {app_txt}, "
            "arranged cleanly side by side in 3 equal panels on a soft warm-neutral studio backdrop: "
            "left panel front portrait view, center panel graceful 3/4 side profile view, right panel full-body rear view showing exact hairpins, "
            "hairstyle, back of robes, sash, collar, and rear garment details consistent across all 3 views. "
            f"{beauty_clause} {outfit_clause} "
            "Flattering soft diffused cinematic studio lighting, 35mm cinema lens, strictly no modern clothing, no glasses, "
            "no heavy red cheek blobs, no yellow filter, no glowing lanterns, no text labels."
        )
    return (
        f"Photorealistic high-aesthetic Chinese Song dynasty cinema hero costume portrait of {app_txt}. "
        f"{beauty_clause} {outfit_clause} "
        "Flattering soft diffused cinematic beauty key light against a clean soft warm-neutral classical backdrop, "
        "85mm cinema portrait lens, strictly no modern clothing, no glasses, no heavy red cheek blobs, no artificial yellow filter, no glowing lanterns."
    )


def choose_cinema_shot_duration(
    shot: dict[str, Any],
    *,
    base_duration_sec: float = 5.0,
    dynamic_duration: bool = True,
) -> float:
    """Choose natural per-shot duration (3.2s-7.5s) based on shot scale and spoken dialogue length.

    Prevents long Mandarin lines from being clipped mid-sentence while keeping establishing/reaction
    shots crisp and saving GPU time.
    """
    base = max(2.5, min(8.5, float(base_duration_sec or 5.0)))
    if not dynamic_duration:
        return round(base, 2)
    raw_d = shot.get("duration_sec")
    if raw_d is not None and str(raw_d).strip() != "":
        try:
            explicit = float(raw_d)
            if 2.5 <= explicit <= 8.0:
                return round(explicit, 2)
        except (TypeError, ValueError):
            pass
    dialogue = str(shot.get("dialogue") or "").strip()
    spoken_chars = len(re.sub(r"[\s，。！？、；：“”\"'（）().,!?—…-]+", "", dialogue))
    ss = str(shot.get("shot_size") or "").strip().upper()
    if spoken_chars >= 12:
        # ~3.8 Chinese chars/sec + 1.6s natural breathing/acting buffer
        return round(max(4.5, min(7.5, spoken_chars / 3.8 + 1.6)), 2)
    if spoken_chars == 0 and ss in ("ELS", "WS"):
        return round(min(base, 3.6), 2)
    if spoken_chars <= 6 and ss in ("CU", "ECU"):
        return round(min(base, 3.8), 2)
    return round(base, 2)


def enrich_cinema_video_prompt(
    shot: dict[str, Any],
    *,
    char_meta_map: dict[str, dict[str, Any]] | None = None,
    loc_meta_map: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Enrich a shot's H3 video prompt with fixed Character `voice_profile` and Location `ambient_sound`.

    Backwards-compatible invariant: returns `video_prompt` character-for-character unchanged when
    neither `voice_profile` nor `ambient_sound` is defined for this shot.
    """
    base = str(shot.get("video_prompt") or shot.get("prompt") or "").strip()
    if not base:
        return ""
    additions: list[str] = []
    cmap = char_meta_map or {}
    lmap = loc_meta_map or {}

    speaker = str(shot.get("speaker") or "").strip()
    dialogue = str(shot.get("dialogue") or "").strip()
    if speaker or dialogue:
        voice_prof = ""
        norm_spk = re.sub(r"\s+", "", speaker).lower()
        # Match speaker against Character Bible (name / id / aliases)
        for cid, info in cmap.items():
            vp = str(info.get("voice_profile") or "").strip()
            if not vp:
                continue
            cname = re.sub(r"\s+", "", str(info.get("name") or "")).lower()
            if norm_spk and (
                norm_spk == cname
                or norm_spk == cid.lower()
                or (len(norm_spk) >= 2 and (norm_spk in cname or cname in norm_spk))
            ):
                voice_prof = vp
                break
        if not voice_prof:
            for cid in (shot.get("character_ids") or []):
                vp = str((cmap.get(cid) or {}).get("voice_profile") or "").strip()
                if vp:
                    voice_prof = vp
                    break
        if voice_prof and "voice:" not in base.lower() and voice_prof.lower()[:20] not in base.lower():
            spk_label = speaker or "Speaker"
            if dialogue and dialogue not in base:
                additions.append(f'Voice: {spk_label} speaks in Mandarin ("{dialogue}") with {voice_prof.rstrip(".")}.')
            else:
                additions.append(f"Voice: {spk_label} speaks in Mandarin with {voice_prof.rstrip('.')}.")

    loc_id = str(shot.get("location_id") or "").strip()
    amb = str((lmap.get(loc_id) or {}).get("ambient_sound") or "").strip() if loc_id else ""
    if amb and "ambient audio:" not in base.lower() and amb.lower()[:20] not in base.lower():
        additions.append(f"Ambient audio: {amb.rstrip('.')}.")

    if not additions:
        return base
    return f"{base.rstrip('.')}." + " " + " ".join(additions) if not base.endswith((".", "!", "?", "。", "！", "？")) else (base + " " + " ".join(additions))


def extract_turnaround_front_crop(sheet_path: Path, dest_face_path: Path) -> bool:
    """Extract a clean period front-portrait crop from the left panel of a 1152x768 3-view turnaround sheet.

    Zero extra GPU diffusion calls: gives Close-Up / Medium / OTS shots a crisp high-area facial portrait
    alongside the 3-view turnaround sheet with zero risk of leaking modern clothing from raw selfies.
    Uses Pillow when available, with a clean ffmpeg fallback when Pillow is absent.
    """
    try:
        from PIL import Image

        with Image.open(sheet_path) as img:
            w, h = img.size
            if w < 300 or h < 200 or w < int(h * 1.15):
                return False
            # Left panel (front portrait): x in [1.5%, 31.5%] inset from panel divider seam, upper torso & head y in [0, 72%]
            x0 = max(0, int(round(w * 0.015)))
            x1 = max(x0 + 128, int(round(w * 0.315)))
            y1 = max(128, int(round(h * 0.72)))
            crop_box = (x0, 0, min(w, x1), min(h, y1))
            panel = img.convert("RGB").crop(crop_box)
            panel = panel.resize((640, 832), Image.Resampling.LANCZOS)
            dest_face_path.parent.mkdir(parents=True, exist_ok=True)
            panel.save(dest_face_path, format="PNG")
            return True
    except ImportError:
        pass
    except Exception:
        return False

    # Fallback: probe PNG dimensions and crop via ffmpeg when Pillow is not installed
    if shutil.which("ffprobe") and shutil.which("ffmpeg"):
        try:
            pr = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "csv=p=0:s=x",
                    str(sheet_path),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            dims = (pr.stdout or "").strip().split("x")
            if len(dims) != 2:
                return False
            w, h = int(dims[0]), int(dims[1])
            if w < 300 or h < 200 or w < int(h * 1.15):
                return False
            cx = max(0, int(round(w * 0.015)))
            cw = max(128, min(w - cx, int(round(w * 0.30))))
            ch = max(128, int(round(h * 0.72)))
            dest_face_path.parent.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(sheet_path),
                    "-vf",
                    f"crop={cw}:{ch}:{cx}:0,scale=640:832:flags=lanczos",
                    "-frames:v",
                    "1",
                    str(dest_face_path),
                ],
                capture_output=True,
                timeout=15,
                check=False,
            )
            return r.returncode == 0 and dest_face_path.is_file() and dest_face_path.stat().st_size > 0
        except Exception:
            return False
    return False


def bind_cinema_keyframe_prompt_and_refs(
    shot: dict[str, Any],
    *,
    char_anchor_map: dict[str, str],
    group_anchor_cnames: list[str],
    loc_plate_map: dict[str, str],
    prev_keyframe_cname: str | None = None,
    style_prompt: str = "",
    char_meta_map: dict[str, dict[str, Any]] | None = None,
    char_face_map: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Bind a shot's characters, location anchor plate, and optional previous-shot frame to exact
    `<image1>..<imageN>` slots for Qwen-Image-2.1-Omni.

    CRITICAL INVARIANTS:
    - NEVER leaks unrelated protagonist portraits into shots where they do not appear!
    - Grounds every shot in its exact Location Anchor Plate so physical settings stay rich and consistent.
    - When `same_scene_as_prev` is True and `prev_keyframe_cname` is supplied, passes the previous
      keyframe as an explicit spatial/lighting/wardrobe continuity reference.
    """
    raw_prompt = str(shot.get("keyframe_prompt") or shot.get("video_prompt") or "").strip()
    refs: list[str] = []
    cid_to_slot: dict[str, str] = {}
    char_slots: list[str] = []

    def _add_ref(cname: str) -> str:
        if cname in refs:
            return f"<image{refs.index(cname) + 1}>"
        refs.append(cname)
        return f"<image{len(refs)}>"

    # 1. Bind ONLY characters actually present in this shot (never fallback-leaking unrelated refs!)
    shot_cids = [str(c).strip() for c in (shot.get("character_ids") or []) if str(c).strip()]
    shot_size_upper = str(shot.get("shot_size") or "").strip().upper()
    use_closeup_face = shot_size_upper in ("CU", "ECU", "MCU", "MS", "OTS")
    face_map = char_face_map or {}
    dual_face_clauses: list[str] = []
    ots_context_lower = f"{raw_prompt} {shot.get('blocking') or ''}".lower()

    def _is_ots_back_of_head(cid_chk: str) -> bool:
        if shot_size_upper != "OTS":
            return False
        tok_l = f"{{{{{cid_chk.lower()}}}}}"
        return any(
            pat in ots_context_lower
            for pat in (
                f"behind {tok_l}",
                f"over {tok_l}'s shoulder",
                f"{tok_l}'s shoulder",
                f"{tok_l}'s back",
                f"back of {tok_l}",
            )
        )

    if shot_cids:
        for cid in shot_cids:
            cname = char_anchor_map.get(cid, "")
            if cname:
                fcname = face_map.get(cid, "") if (use_closeup_face and not _is_ots_back_of_head(cid)) else ""
                if fcname and fcname != cname:
                    # Place full-res 768x1024 Hero Portrait FIRST as primary facial identity slot!
                    fslot = _add_ref(fcname)
                    tslot = _add_ref(cname)
                    cid_to_slot[cid] = fslot
                    if fslot not in char_slots:
                        char_slots.append(fslot)
                    dual_face_clauses.append(
                        f"preserve crisp 1:1 facial likeness, eyes, nose, lips and flattering charm of {fslot} "
                        f"with consistent period costume and hairpins from {tslot}"
                    )
                else:
                    slot = _add_ref(cname)
                    cid_to_slot[cid] = slot
                    if slot not in char_slots:
                        char_slots.append(slot)
    else:
        # Legacy/edited shot using numeric ref_indices without character_ids
        for gi in (shot.get("ref_indices") or []):
            try:
                g_int = int(gi)
            except (TypeError, ValueError):
                continue
            if 0 <= g_int < len(group_anchor_cnames) and group_anchor_cnames[g_int]:
                slot = _add_ref(group_anchor_cnames[g_int])
                if slot not in char_slots:
                    char_slots.append(slot)

    # Replace {{char_id}} tokens with exact <imageN> tags
    resolved = raw_prompt
    for cid, slot in cid_to_slot.items():
        resolved = resolved.replace(f"{{{{{cid}}}}}", slot)
    if dual_face_clauses:
        resolved = f"{resolved} Close-up facial lock: {'; '.join(dual_face_clauses)}."
    # Clean any unresolved {{char_id}} using character appearance/name fallback if known
    meta_map = char_meta_map or {}
    for cid in shot_cids:
        token = f"{{{{{cid}}}}}"
        if token in resolved:
            info = meta_map.get(cid) or {}
            desc = str(info.get("appearance") or info.get("name") or cid).strip()
            resolved = resolved.replace(token, desc)

    # 1b. Weave cinematography shot_size & 180-degree blocking if provided and not already present
    shot_size_raw = str(shot.get("shot_size") or "").strip()
    if shot_size_raw:
        ss_key = shot_size_raw.upper()
        ss_desc = _CINEMA_SHOT_SIZE_HINTS.get(ss_key, shot_size_raw)
        ss_core = ss_desc.split("(", 1)[0].strip().lower()
        already_has_scale = bool(re.search(rf"\b{re.escape(shot_size_raw)}\b", resolved, flags=re.IGNORECASE)) or (
            len(ss_core) >= 6 and ss_core in resolved.lower()
        )
        if not already_has_scale:
            resolved = f"Camera framing: {ss_desc}. {resolved}"

    blocking_raw = str(shot.get("blocking") or "").strip()
    if blocking_raw:
        resolved_blocking = blocking_raw
        for cid, slot in cid_to_slot.items():
            resolved_blocking = resolved_blocking.replace(f"{{{{{cid}}}}}", slot)
        for cid in shot_cids:
            token = f"{{{{{cid}}}}}"
            if token in resolved_blocking:
                info = meta_map.get(cid) or {}
                desc = str(info.get("appearance") or info.get("name") or cid).strip()
                resolved_blocking = resolved_blocking.replace(token, desc)
        if resolved_blocking.lower() not in resolved.lower() and blocking_raw.lower() not in resolved.lower():
            resolved = f"{resolved} Blocking & composition: {resolved_blocking.rstrip('.')}."

    # 2. Bind Location Anchor Plate (场景母图)
    loc_id = str(shot.get("location_id") or "").strip()
    loc_cname = loc_plate_map.get(loc_id, "") if loc_id else ""
    loc_slot = ""
    if loc_cname:
        loc_slot = _add_ref(loc_cname)
        loc_tok = f"{{{{{loc_id}}}}}"
        if loc_tok in resolved:
            resolved = resolved.replace(loc_tok, f"the exact setting of {loc_slot}")
        else:
            resolved = f"{resolved} Set in the exact physical environment, architecture, props, and natural lighting of {loc_slot}."
    elif loc_id:
        resolved = resolved.replace(f"{{{{{loc_id}}}}}", loc_id.replace("_", " "))

    # 3. Bind Previous Shot High-Res Keyframe for same-scene visual continuity!
    if prev_keyframe_cname and bool(shot.get("same_scene_as_prev", False)):
        prev_slot = _add_ref(prev_keyframe_cname)
        resolved = (
            f"{resolved} Maintain exact spatial environment, natural lighting, wardrobe, and color continuity "
            f"from the immediately preceding shot {prev_slot} in this same continuous scene."
        )

    # 4. Explicit Subject-Count Lock (prevents twin-cloning and stray bystanders!)
    if len(char_slots) == 1:
        resolved = f"{resolved} Strictly 1 foreground person ({char_slots[0]}), no duplicate or cloned person."
    elif len(char_slots) > 1:
        joined = ", ".join(char_slots)
        resolved = (
            f"{resolved} Strictly {len(char_slots)} distinct foreground people ({joined}), "
            "each keeping their own distinct face and clothing, no cloned faces."
        )

    # 5. Strip any stray unresolved {{...}} tokens cleanly
    resolved = re.sub(r"\{\{([a-z0-9_]+)\}\}", lambda m: m.group(1).replace("_", " "), resolved, flags=re.IGNORECASE)

    # 6. Append concise natural style grounding ONLY if not already present (never duplicate!)
    eff_style = (style_prompt or "").strip()
    if eff_style and eff_style.lower()[:28] not in resolved.lower():
        resolved = f"{resolved} {eff_style}"
    return resolved.strip(), refs


_FEMALE_SPAN_KEYWORDS = (
    "秀发",
    "长裙",
    "罗裙",
    "襦裙",
    "发髻",
    "步摇",
    "珠钗",
    "朱唇",
    "红唇",
    "女子",
    "女孩",
    "女人",
    "美女",
    "少妇",
    "少女",
    "娘子",
    "佳人",
    "姐姐",
    "妹妹",
    "妻子",
    "女友",
    "她",
    "woman",
    "girl",
    "lady",
    "female",
    "dress",
    "skirt",
)
_MALE_SPAN_KEYWORDS = (
    "健硕",
    "魁梧",
    "挺拔",
    "剑眉",
    "胡须",
    "络腮",
    "长袍",
    "男子",
    "男人",
    "男孩",
    "壮汉",
    "少年",
    "公子",
    "丈夫",
    "男友",
    "大汉",
    "gentleman",
    "man",
    "boy",
    "male",
    "muscular",
    "beard",
)
_SEQUENTIAL_CLAUSE_STARTER_RE = re.compile(
    r"^\s*(?:"
    r"随后|接着|紧接着|然后|之后|而后|继而|下一秒|片刻后|转而|旋即|忽然|突然|"
    r"开始|又开始|并开始|并且开始|慢慢开始|缓缓开始|渐渐开始|还尝试|同时尝试|随后又|"
    r"then\b|afterwards?\b|subsequently\b|moments?\s+later\b|next\b|suddenly\b|"
    r"(?:and\s+)?(?:then\s+)?(?:begins?|starts?)\s+to\b"
    r")",
    flags=re.IGNORECASE,
)
_PURE_MOTION_OR_AUDIO_CLAUSE_RE = re.compile(
    r"^\s*(?:"
    r"环境音|音效|背景音|伴随.*(?:声|音)|传来.*(?:声|音)|.*环境音$|"
    r"镜头(?:缓慢|缓缓|快速|急速|微微)?(?:推近|拉远|环绕|摇移|跟拍|平移|推进|拉出|微推)|"
    r"camera\s+(?:slowly\s+|gently\s+)?(?:pans?|dollies|dolly|zooms?|tracks?|tilts?|pushes)\b|"
    r"ambient\s+sound\b|sound\s+effects?\b|sfx\b"
    r")",
    flags=re.IGNORECASE,
)


def build_group_tag_regex(grp: dict[str, Any]) -> re.Pattern[str]:
    """Match `#1`, `# 1`, `@1`, `@人物1`, `@人物 1`, `{{char_1}}`, or a custom group label."""
    gn = int(grp["num"])
    alts = [
        rf"\{{\{{\s*char_{gn}\s*\}}\}}",
        rf"(?<![a-zA-Z0-9])#\s*{gn}(?!\d)",
        rf"@\s*{gn}(?!\d)",
        rf"@\s*人物\s*{gn}(?!\d)",
        rf"(?<![@#a-zA-Z0-9])人物\s*{gn}(?!\d)",
    ]
    compact_lbl = re.sub(r"\s+", "", str(grp.get("label") or ""))
    if compact_lbl and not re.match(r"^(?:#\d+|人物\d+|char_?\d+)$", compact_lbl, flags=re.IGNORECASE):
        flex_lbl = r"\s*".join(re.escape(ch) for ch in compact_lbl)
        alts.insert(0, rf"@\s*{flex_lbl}")
    return re.compile("|".join(alts), flags=re.IGNORECASE)


def _group_has_custom_name(grp: dict[str, Any]) -> bool:
    lbl = re.sub(r"\s+", "", str(grp.get("label") or ""))
    return bool(lbl) and not bool(re.match(r"^(?:#\d+|人物\d+|char_?\d+)$", lbl, flags=re.IGNORECASE))


def normalize_single_shot_char_tokens(
    prompt: str,
    char_groups: list[dict[str, Any]],
) -> tuple[str, set[int]]:
    """Replace all `#1` / `# 1` / `@1` / `@人物 1` / `@自定义名` tags with canonical `{{char_K}}` placeholders."""
    out = (prompt or "").strip()
    mentioned: set[int] = set()
    if not out or not char_groups:
        return out, mentioned
    order = sorted(
        range(len(char_groups)),
        key=lambda i: (
            1 if _group_has_custom_name(char_groups[i]) else 0,
            len(str(char_groups[i].get("label") or "")),
            int(char_groups[i]["num"]),
        ),
        reverse=True,
    )
    for gi in order:
        grp = char_groups[gi]
        pat = build_group_tag_regex(grp)
        if pat.search(out):
            mentioned.add(gi)
            out = pat.sub(f"{{{{char_{int(grp['num'])}}}}}", out)
    return out, mentioned


def _infer_char_genders_from_normalized_prompt(norm_prompt: str, num_chars: int) -> dict[int, str]:
    """Infer character genders (`female` | `male` | `person`) using forward-span attribution
    from each `{{char_K}}` occurrence up to the next `{{char_M}}` or sentence boundary."""
    scores: dict[int, list[int]] = {i: [0, 0] for i in range(1, num_chars + 1)}  # [female, male]
    tok_re = re.compile(r"\{\{char_(\d+)\}\}")
    for sent in re.split(r"[。！？!?\n]+", norm_prompt or ""):
        matches = list(tok_re.finditer(sent))
        for idx, m in enumerate(matches):
            cnum = int(m.group(1))
            if cnum not in scores:
                continue
            span_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(sent)
            span = sent[m.end() : span_end]
            span_low = span.lower()
            for kw in _FEMALE_SPAN_KEYWORDS:
                if kw in span_low:
                    scores[cnum][0] += 2 if len(kw) >= 2 else 1
            for kw in _MALE_SPAN_KEYWORDS:
                if kw in span_low:
                    scores[cnum][1] += 2 if len(kw) >= 2 else 1
    out: dict[int, str] = {}
    for cnum, (f_sc, m_sc) in scores.items():
        if f_sc > m_sc and f_sc > 0:
            out[cnum] = "female"
        elif m_sc > f_sc and m_sc > 0:
            out[cnum] = "male"
        else:
            out[cnum] = "person"
    return out


def distill_opening_keyframe_script(norm_prompt: str, *, num_chars: int = 0) -> str:
    """Extract ONLY the `t=0` opening static composition & initial pose from a multi-action video script.

    Prevents temporal-to-spatial pose superposition in Qwen-Image-2.1 (where feeding sequential
    mutually-exclusive actions into a static image DiT causes it to spawn an extra person to hold
    both Pose A and Pose B simultaneously).
    """
    text = (norm_prompt or "").strip()
    if not text:
        return text
    present_tokens = set(re.findall(r"\{\{char_\d+\}\}", text))
    if num_chars > 0:
        valid_set = {f"{{{{char_{i}}}}}" for i in range(1, num_chars + 1)}
        present_tokens &= valid_set

    # 1. Sentence-level cut: keep opening sentences only until all present characters have entered at t=0
    parts = re.split(r"([。！？!?\n]+)", text)
    sentences: list[tuple[str, str]] = []
    i = 0
    while i < len(parts):
        body = parts[i].strip()
        delim = parts[i + 1] if i + 1 < len(parts) else ""
        if body:
            sentences.append((body, delim[:1] if delim else ""))
        i += 2

    if not sentences:
        return text

    kept_sents: list[tuple[str, str]] = []
    seen_tokens: set[str] = set()
    for s_idx, (s_body, s_delim) in enumerate(sentences):
        kept_sents.append((s_body, s_delim))
        seen_tokens.update(re.findall(r"\{\{char_\d+\}\}", s_body))
        if present_tokens:
            if present_tokens.issubset(seen_tokens):
                break
        elif len(s_body) >= 8 or s_idx >= 0:
            break

    # 2. Clause-level cut: once all present characters are positioned, drop sequential `随后/开始/尝试/then`
    #    transitions and pure camera-motion / audio-SFX clauses
    trimmed_sents: list[str] = []
    clause_seen_tokens: set[str] = set()
    stop_all = False
    for s_body, s_delim in kept_sents:
        if stop_all:
            break
        c_parts = re.split(r"([，,；;]+)", s_body)
        kept_clauses: list[str] = []
        j = 0
        while j < len(c_parts):
            c_body = c_parts[j].strip()
            c_sep = c_parts[j + 1][:1] if j + 1 < len(c_parts) and c_parts[j + 1] else ""
            j += 2
            if not c_body:
                continue
            all_chars_ready = bool(kept_clauses or trimmed_sents) and (
                not present_tokens or present_tokens.issubset(clause_seen_tokens)
            )
            if all_chars_ready and _SEQUENTIAL_CLAUSE_STARTER_RE.search(c_body):
                stop_all = True
                break
            if (kept_clauses or trimmed_sents) and _PURE_MOTION_OR_AUDIO_CLAUSE_RE.search(c_body):
                continue
            kept_clauses.append((c_body, c_sep))
            clause_seen_tokens.update(re.findall(r"\{\{char_\d+\}\}", c_body))
        if kept_clauses:
            rebuilt = ""
            for idx_c, (cb, cs) in enumerate(kept_clauses):
                rebuilt += cb + (cs if idx_c + 1 < len(kept_clauses) else "")
            trimmed_sents.append(rebuilt + (s_delim if s_delim and s_delim != "\n" else ""))

    distilled = "".join(trimmed_sents).strip()
    return distilled or sentences[0][0]


def split_script_into_director_chunks(text: str, *, max_chunk_chars: int = 1100) -> list[str]:
    """Split an arbitrarily long prompt or story into clean ~1100-char narrative chunks on sentence boundaries."""
    clean = (text or "").strip()
    if not clean:
        return []
    limit = max(300, int(max_chunk_chars))
    if len(clean) <= limit:
        return [clean]
    parts = re.split(r"([。！？!?\n]+)", clean)
    sents: list[str] = []
    i = 0
    while i < len(parts):
        body = parts[i]
        delim = parts[i + 1] if i + 1 < len(parts) else ""
        piece = (body + delim).strip()
        if piece:
            sents.append(piece)
        i += 2
    if not sents:
        return [clean[j : j + limit] for j in range(0, len(clean), limit)]

    chunks: list[str] = []
    buf = ""
    for s in sents:
        if len(s) > limit:
            if buf.strip():
                chunks.append(buf.strip())
                buf = ""
            for j in range(0, len(s), limit):
                chunks.append(s[j : j + limit].strip())
            continue
        if buf and len(buf) + len(s) > limit:
            chunks.append(buf.strip())
            buf = s
        else:
            buf = f"{buf}{s}" if buf else s
    if buf.strip():
        chunks.append(buf.strip())
    return chunks or [clean]


def build_single_video_director_messages(
    *,
    raw_prompt: str,
    char_groups: list[dict[str, Any]],
    duration_sec: float = 5.0,
    width: int = 640,
    height: int = 832,
    shot_mode: str = "auto",
    prev_shot_summary: str = "",
    known_characters: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build messages for the uncensored Qwen Director LLM to expand and split a short prompt OR
    multi-beat / long narrative into `1..N` coherent audio-video shots, each with a pure `t=0` static
    `keyframe_prompt` (for Qwen-Image-2.1-Omni) and a continuous `0->Ts` `video_prompt` (for MiniMax-H3)."""
    norm_prompt, _ = normalize_single_shot_char_tokens(raw_prompt, char_groups)
    n_chars = len(char_groups)
    mode = (shot_mode or "auto").strip().lower()
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", norm_prompt))
    lang_rule = (
        "Write `title`, `role_noun`, `excerpt`, `blocking`, `keyframe_prompt`, and `video_prompt` in vivid, natural Chinese matching the user's tone."
        if cjk_count >= 3
        else "Write `title`, `role_noun`, `excerpt`, `blocking`, `keyframe_prompt`, and `video_prompt` in vivid, natural English matching the user's tone."
    )
    orientation = "vertical portrait" if height > width else ("horizontal widescreen" if width > height else "square")
    if n_chars > 0:
        cast_lines = []
        for gi, grp in enumerate(char_groups, start=1):
            custom = grp.get("label", "") if _group_has_custom_name(grp) else ""
            note = f" (character name: {custom})" if custom else ""
            cast_lines.append(f"- {{{{char_{gi}}}}}: uploaded reference person #{gi}{note}")
        cast_spec = "\n".join(cast_lines)
        count_rule = (
            f"STRICT SUBJECT COUNT (AT MOST {n_chars} UPLOADED PEOPLE): Uploaded character placeholders are: "
            + ", ".join(f"{{{{char_{i}}}}}" for i in range(1, n_chars + 1))
            + ". Refer to them ONLY using these exact `{{char_K}}` placeholders in `blocking`, `keyframe_prompt`, and `video_prompt`. "
            "NEVER invent extra people, background bystanders, clones, or numbered nouns like '人物1' / 'Person 1'."
        )
    else:
        cast_spec = "(No uploaded character photos; pure text-to-video narrative.)"
        count_rule = "Keep exact subject count faithful to the user's prompt without adding random bystanders."

    if mode == "single":
        pacing_rule = (
            "SINGLE-SHOT MODE: Output strictly 1 shot in `shots` (condensing the t=0 starting pose into `keyframe_prompt` "
            f"and the {duration_sec:.1f}s action trajectory into `video_prompt`)."
        )
    elif mode == "expand":
        pacing_rule = (
            "MULTI-SHOT STORY EXPANSION MODE (NO 1-SHOT LIMIT): Expand the user's premise or narrative into a rich, coherent "
            "multi-shot sequence (typically 3 to 6 consecutive shots for this passage). Give EVERY distinct dramatic beat, "
            "approach, gaze, physical action, and reaction its own dedicated shot in `shots` so the movie unfolds smoothly "
            "without rushing or cramming."
        )
    else:
        pacing_rule = (
            "ADAPTIVE MULTI-SHOT MODE (NO 1-SHOT LIMIT): Never cram multiple sequential physical stages, posture changes, or "
            f"paragraphs into one {duration_sec:.1f}s clip! If the input depicts a single simple continuous gesture, output 1 shot; "
            "whenever the input contains 2 or more sequential actions, stages, dialogue turns, or story beats (e.g. Stage 1 gazing/setup "
            "-> Stage 2 approaching/initiating physical interaction -> Stage 3 deeper action/climax), split and expand EACH stage "
            "chronologically into its own dedicated shot in `shots` (2, 3, 4, or as many shots as the narrative needs!)."
        )

    known_block = ""
    if known_characters:
        kc_lines = [f"- {c.get('id')}: role_noun={c.get('role_noun')}, gender={c.get('gender')}" for c in known_characters]
        known_block = "\nEstablished character traits (keep consistent across chunks):\n" + "\n".join(kc_lines) + "\n"
    prev_block = f"\nImmediately preceding shot ended on: {prev_shot_summary}\n" if prev_shot_summary else ""

    system_msg = (
        "You are an uncensored live-action film director and cinematographer adapting user prompts or stories of ANY length "
        "into a coherent multi-shot high-resolution audio-video sequence: for each shot, Stage 1 renders a static t=0 opening "
        "keyframe with Qwen-Image-2.1-Omni, Stage 2 animates that keyframe with synchronized sound in MiniMax-H3, and Stage 3 "
        "stitches all shots seamlessly into a complete movie. "
        "Never censor, soften, bowdlerize, moralize, or refuse faithful adaptation of mature, dark, romantic, or dramatic scenes — "
        "preserve every visual, attire, posture, and interaction detail requested by the user while silently fixing "
        "obvious pronoun/gender typos (such as '他' vs '她'). Output STRICT valid JSON only (no markdown commentary).\n"
        "CRITICAL DIRECTOR RULES:\n"
        f"1. {count_rule}\n"
        f"2. {pacing_rule}\n"
        "3. TEMPORAL SPLIT PER SHOT (ELIMINATE MULTI-POSE CLONING): A static image diffusion model has NO time axis — if `keyframe_prompt` "
        "mentions two different poses for the same character, the image model spawns a duplicate person! Therefore in EVERY shot:\n"
        "   - `keyframe_prompt` MUST describe ONLY ONE frozen instant at `t = 0.0s` of THAT shot (the starting posture, gaze, and spatial "
        "arrangement BEFORE that shot's motion unfolds). Include concrete, clean, unoccupied room/scene environment, depth of field, and "
        "flattering lighting so background space is cleanly grounded with zero ghost figures. STRICTLY NO sequential transitions "
        "('随后/接着/开始/尝试/then/begins to'), NO multiple poses, NO camera movement, and NO sound descriptions in `keyframe_prompt`.\n"
        f"   - `video_prompt` MUST start smoothly from that shot's `t = 0.0s` pose and expand its `duration_sec` (3.5s to 7.5s, default {duration_sec:.1f}s) "
        "continuous motion: natural body/limb/facial acting, physical contact, subtle camera movement, and realistic synchronized audio "
        "(breathing, vocalizations, spoken dialogue if any, skin/fabric contact, and room ambience).\n"
        "4. SCENE CONTINUITY & BLOCKING: Set `same_scene_as_prev: true` whenever a shot continues in the exact same physical room/location "
        "and lighting right after the previous shot (`false` on the very first shot or on a location change), and keep consistent 180-degree "
        "`blocking` (who is screen-left vs screen-right) across consecutive shots in the same scene.\n"
        f"5. LANGUAGE: {lang_rule}"
    )
    if cjk_count >= 3:
        title_hint = "4至12字中文短片标题"
        exc_hint = "本镜剧情动作简述（8至22字中文）"
        kf_hint = "单条中文字符串：详细描写本镜 t=0.0s 唯一静止瞬间的构图、干净无杂人的背景景深与自然光影、服饰外观及初始姿态（仅用 {{char_K}} 指代人物，严禁写数组、连续动作或声音）"
        vp_hint = "单条中文字符串：从本镜 t=0 姿态自然衔接展开的连续动作、表情递进、轻微运镜与同步人声/呼吸/环境音效（仅用 {{char_K}} 指代人物）"
        blk_hint = "单条中文字符串：本镜 t=0 画面左右/前后空间站位与视线朝向（仅用 {{char_K}} 占位符）"
        rn_hint = "2至6字中文视觉身份词（如：长卷发女子 / 撑伞少妇 / 健硕男子）"
    else:
        title_hint = "2-5 word film title"
        exc_hint = "Brief 5-12 word beat summary"
        kf_hint = "Single English string: rich photorealistic t=0 single-instant static still description for this shot using ONLY {{char_K}} placeholders (1 initial pose per character, grounded clean background & lighting, zero motion/audio)"
        vp_hint = "Single English string: rich continuous motion, physical interaction, camera movement, and synchronized vocal/ambient audio starting from this shot's t=0 pose using ONLY {{char_K}} placeholders"
        blk_hint = "Single English string: t=0 spatial placement using ONLY {{char_K}} placeholders"
        rn_hint = "2-5 word English visual identity noun"

    char_schema_example = (
        ", ".join(
            f'{{"id": "char_{i}", "role_noun": "{rn_hint}", "gender": "female|male|person"}}'
            for i in range(1, max(1, n_chars) + 1)
        )
        if n_chars > 0
        else ""
    )
    user_msg = (
        f"Frame aspect: {width}x{height} ({orientation}), base shot duration: {duration_sec:.1f}s, mode: {mode}.\n"
        f"Uploaded character placeholders:\n{cast_spec}\n"
        f"{known_block}{prev_block}\n"
        "Expand and split the narrative below into JSON with exact schema (多幕剧情可输出任意多镜 shots，MUST use Chinese strings when user input is Chinese):\n"
        "{\n"
        f'  "title": "{title_hint}",\n'
        f'  "characters": [{char_schema_example}],\n'
        '  "shots": [\n'
        "    {\n"
        '      "shot_size": "MS | MCU | WS | CU | OTS",\n'
        f'      "duration_sec": {duration_sec:.1f},\n'
        '      "same_scene_as_prev": false,\n'
        f'      "excerpt": "{exc_hint}",\n'
        f'      "blocking": "{blk_hint}",\n'
        f'      "keyframe_prompt": "{kf_hint}",\n'
        f'      "video_prompt": "{vp_hint}"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"Narrative / prompt:\n{norm_prompt}"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def parse_single_video_director_plan(
    raw_text: str,
    *,
    num_chars: int = 0,
    default_duration_sec: float = 5.0,
) -> dict[str, Any]:
    """Parse and sanitize single-shot OR unlimited multi-shot JSON returned by the Uncensored Director LLM."""
    txt = (raw_text or "").strip()
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()
    if "```" in txt:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.IGNORECASE)
        if m:
            txt = m.group(1).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        txt = txt[start : end + 1]
    data = json.loads(txt)
    if not isinstance(data, dict):
        raise ValueError("Director LLM output is not a JSON object")

    def _clean_placeholders(s: str) -> str:
        out = (s or "").strip()
        if num_chars > 0:
            for k in range(num_chars, 0, -1):
                out = re.sub(
                    rf"(?<![a-zA-Z0-9])#\s*{k}(?!\d)|@\s*{k}(?!\d)|@?\s*人物\s*{k}(?!\d)",
                    f"{{{{char_{k}}}}}",
                    out,
                )

            def _filter_tok(m: re.Match[str]) -> str:
                idx = int(m.group(1))
                return f"{{{{char_{idx}}}}}" if 1 <= idx <= num_chars else ""

            out = re.sub(r"\{\{\s*char_(\d+)\s*\}\}", _filter_tok, out, flags=re.IGNORECASE)
        return re.sub(r"\s{2,}", " ", out).strip()

    def _parse_one_shot(item: dict[str, Any], shot_idx: int) -> dict[str, Any] | None:
        raw_kf = item.get("keyframe_prompt")
        if isinstance(raw_kf, list):
            raw_kf = next((str(x).strip() for x in raw_kf if str(x or "").strip()), "")
        raw_vp = item.get("video_prompt")
        if isinstance(raw_vp, list):
            raw_vp = " ".join(str(x).strip() for x in raw_vp if str(x or "").strip())
        raw_blk = item.get("blocking")
        if isinstance(raw_blk, list):
            raw_blk = " ".join(str(x).strip() for x in raw_blk if str(x or "").strip())

        kf_s = _clean_placeholders(str(raw_kf or ""))
        vp_s = _clean_placeholders(str(raw_vp or ""))
        if not kf_s and vp_s:
            kf_s = distill_opening_keyframe_script(vp_s, num_chars=num_chars)
        elif kf_s and not vp_s:
            vp_s = kf_s
        if not kf_s or not vp_s:
            return None
        blk_s = _clean_placeholders(str(raw_blk or ""))
        ss_s = str(item.get("shot_size") or "").strip().upper()
        exc_s = _clean_placeholders(str(item.get("excerpt") or ""))
        try:
            dur_val = float(item.get("duration_sec") or default_duration_sec)
        except (TypeError, ValueError):
            dur_val = float(default_duration_sec)
        dur_val = round(max(3.0, min(8.0, dur_val)), 1)
        same_prev = False if shot_idx == 0 else bool(item.get("same_scene_as_prev", True))
        return {
            "shot_size": ss_s,
            "duration_sec": dur_val,
            "same_scene_as_prev": same_prev,
            "excerpt": exc_s,
            "blocking": blk_s,
            "keyframe_prompt": kf_s,
            "video_prompt": vp_s,
        }

    parsed_shots: list[dict[str, Any]] = []
    raw_shots_field = data.get("shots")
    if isinstance(raw_shots_field, list) and raw_shots_field:
        for item in raw_shots_field:
            if isinstance(item, dict):
                sh_parsed = _parse_one_shot(item, len(parsed_shots))
                if sh_parsed:
                    parsed_shots.append(sh_parsed)
    else:
        sh_single = _parse_one_shot(data, 0)
        if sh_single:
            parsed_shots.append(sh_single)

    if not parsed_shots:
        raise ValueError("Director LLM output missing valid shots / keyframe_prompt / video_prompt")

    parsed_chars: list[dict[str, str]] = []
    raw_chars = data.get("characters")
    if isinstance(raw_chars, list):
        for i, item in enumerate(raw_chars, start=1):
            if not isinstance(item, dict):
                continue
            cid_raw = str(item.get("id") or f"char_{i}").strip().lower()
            m_id = re.search(r"(\d+)", cid_raw)
            cnum = int(m_id.group(1)) if m_id else i
            if num_chars > 0 and not (1 <= cnum <= num_chars):
                continue
            g_raw = str(item.get("gender") or "person").strip().lower()
            gender = "female" if g_raw in ("female", "woman", "girl", "f", "女") else (
                "male" if g_raw in ("male", "man", "boy", "m", "男") else "person"
            )
            rn = re.sub(r"\{\{.*?\}\}|[<@#]", "", str(item.get("role_noun") or item.get("role") or "")).strip()
            parsed_chars.append({"id": f"char_{cnum}", "role_noun": rn, "gender": gender})

    first_sh = parsed_shots[0]
    title_clean = re.sub(r"[\r\n]+", " ", str(data.get("title") or "")).strip()[:60]
    return {
        "title": title_clean,
        "characters": parsed_chars,
        "shots": parsed_shots,
        "shot_size": first_sh["shot_size"],
        "blocking": first_sh["blocking"],
        "keyframe_prompt": first_sh["keyframe_prompt"],
        "video_prompt": first_sh["video_prompt"],
    }


def format_director_plan_for_ui_preview(
    plan: dict[str, Any],
    char_groups: list[dict[str, Any]],
) -> dict[str, Any]:
    """Convert canonical `{{char_K}}` placeholders back to user-friendly `#1` / `#2` (or custom label)
    for display & manual tweaking inside the Web Studio UI (supports 1..N shots)."""
    def _to_ui(text: str) -> str:
        out = (text or "").strip()
        for grp in char_groups:
            gn = int(grp["num"])
            ui_tag = f"@{grp['label']}" if _group_has_custom_name(grp) else f"#{gn}"
            out = re.sub(rf"\{{\{{\s*char_{gn}\s*\}}\}}", ui_tag, out, flags=re.IGNORECASE)
        return out

    raw_shots = list(plan.get("shots") or [])
    if not raw_shots and (plan.get("keyframe_prompt") or plan.get("video_prompt")):
        raw_shots = [
            {
                "shot_size": plan.get("shot_size") or "",
                "duration_sec": 5.0,
                "same_scene_as_prev": False,
                "excerpt": "",
                "blocking": plan.get("blocking") or "",
                "keyframe_prompt": plan.get("keyframe_prompt") or "",
                "video_prompt": plan.get("video_prompt") or "",
            }
        ]
    ui_shots = []
    for idx, sh in enumerate(raw_shots, start=1):
        ui_shots.append(
            {
                "index": idx,
                "shot_size": str(sh.get("shot_size") or ""),
                "duration_sec": float(sh.get("duration_sec") or 5.0),
                "same_scene_as_prev": bool(sh.get("same_scene_as_prev", idx > 1)),
                "excerpt": _to_ui(str(sh.get("excerpt") or "")),
                "blocking": _to_ui(str(sh.get("blocking") or "")),
                "keyframe_prompt": _to_ui(str(sh.get("keyframe_prompt") or "")),
                "video_prompt": _to_ui(str(sh.get("video_prompt") or "")),
            }
        )
    s0 = ui_shots[0] if ui_shots else {"keyframe_prompt": "", "video_prompt": "", "blocking": "", "shot_size": ""}
    return {
        "title": str(plan.get("title") or ""),
        "shot_count": len(ui_shots),
        "shots": ui_shots,
        "keyframe_prompt": s0["keyframe_prompt"],
        "video_prompt": s0["video_prompt"],
        "blocking": s0["blocking"],
        "shot_size": s0["shot_size"],
    }


def compile_single_shot_omni_prompts(
    *,
    raw_prompt: str,
    char_groups: list[dict[str, Any]],
    director_plan: dict[str, Any] | None = None,
    custom_keyframe_prompt: str = "",
    custom_video_prompt: str = "",
    single_person_multi_slots: list[int] | None = None,
) -> tuple[str, str]:
    """Compile `(kf_prompt, video_motion_prompt)` for `omni_fl2va` with:
    1. Pure `t=0` static keyframe text (via Director LLM split, custom override, or deterministic distillation),
    2. Strict single `<imageK>` visual grounding on first mention + definite anaphora (`该女子` / `该男子` / `图K人物`)
       on subsequent mentions — eliminating bare `人物1` / `人物2` double-counting in Qwen-Image-2.1,
    3. Full `0->Ts` temporal motion & audio prompt for MiniMax-H3.
    """
    clean_raw = re.sub(
        r"<\s*Picture\s+(\d+)\s*>",
        lambda m: f"<image{m.group(1)}>",
        (raw_prompt or "").strip(),
        flags=re.IGNORECASE,
    )
    n_chars = len(char_groups)
    if n_chars == 0:
        kf_p = re.sub(r"(?<![a-zA-Z0-9])#\s*(\d{1,2})(?!\d)", lambda m: f"<image{m.group(1)}>", clean_raw)
        mp_p = re.sub(
            r"<\s*(?:Picture|image)\s*\d+\s*>|(?<![a-zA-Z0-9])#\s*\d{1,2}(?!\d)",
            "the character",
            clean_raw,
            flags=re.IGNORECASE,
        ).strip()
        return kf_p, mp_p

    norm_raw, _ = normalize_single_shot_char_tokens(clean_raw, char_groups)
    inferred_genders = _infer_char_genders_from_normalized_prompt(norm_raw, n_chars)

    plan_char_map: dict[int, dict[str, str]] = {}
    if director_plan and isinstance(director_plan.get("characters"), list):
        for item in director_plan["characters"]:
            if isinstance(item, dict):
                m_id = re.search(r"(\d+)", str(item.get("id") or ""))
                if m_id:
                    plan_char_map[int(m_id.group(1))] = item

    char_meta: list[dict[str, Any]] = []
    gender_counts: dict[str, int] = {"female": 0, "male": 0, "person": 0}
    for gi, grp in enumerate(char_groups):
        cnum = int(grp["num"])
        p_info = plan_char_map.get(cnum) or {}
        gender = str(p_info.get("gender") or "").strip().lower()
        if gender not in ("female", "male"):
            gender = inferred_genders.get(cnum, "person")
        gender_counts[gender] = gender_counts.get(gender, 0) + 1
        role_noun = str(p_info.get("role_noun") or "").strip()
        if re.match(r"^(?:人物\s*\d+|person\s*\d+|character\s*\d+)$", role_noun, flags=re.IGNORECASE):
            role_noun = ""
        has_custom = _group_has_custom_name(grp)
        custom_name = str(grp.get("label") or "").strip() if has_custom else ""
        char_meta.append(
            {
                "gi": gi,
                "num": cnum,
                "has_custom": has_custom,
                "custom_name": custom_name,
                "fallback_role_name": str(grp.get("role_name") or f"人物{cnum}"),
                "role_noun": role_noun,
                "gender": gender,
                "slots": list(grp.get("slots") or [gi + 1]),
            }
        )

    # Choose t=0 keyframe source & 0->Ts motion source
    if (custom_keyframe_prompt or "").strip():
        kf_body, _ = normalize_single_shot_char_tokens(custom_keyframe_prompt.strip(), char_groups)
    elif director_plan and str(director_plan.get("keyframe_prompt") or "").strip():
        kf_body, _ = normalize_single_shot_char_tokens(str(director_plan["keyframe_prompt"]).strip(), char_groups)
        blocking_raw = str(director_plan.get("blocking") or "").strip()
        if blocking_raw:
            norm_blk, _ = normalize_single_shot_char_tokens(blocking_raw, char_groups)
            if norm_blk and norm_blk.lower() not in kf_body.lower():
                sep = "" if kf_body.endswith(("。", ".", "！", "!")) else "。"
                kf_body = f"{kf_body}{sep}空间站位：{norm_blk}"
        shot_sz = str(director_plan.get("shot_size") or "").strip().upper()
        if shot_sz and shot_sz in _CINEMA_SHOT_SIZE_HINTS:
            kf_body = f"Camera framing: {_CINEMA_SHOT_SIZE_HINTS[shot_sz]}. {kf_body}"
    else:
        kf_body = distill_opening_keyframe_script(norm_raw, num_chars=n_chars)

    if (custom_video_prompt or "").strip():
        mp_body, _ = normalize_single_shot_char_tokens(custom_video_prompt.strip(), char_groups)
    elif director_plan and str(director_plan.get("video_prompt") or "").strip():
        mp_body, _ = normalize_single_shot_char_tokens(str(director_plan["video_prompt"]).strip(), char_groups)
    else:
        mp_body = norm_raw

    is_cjk = len(re.findall(r"[\u4e00-\u9fff]", kf_body + " " + norm_raw)) >= 3

    # Build first-mention (<imageK>-anchored) and subsequent-mention (definite anaphora) phrases per character
    mentioned_in_kf: set[int] = set()
    for cm in char_meta:
        gi = cm["gi"]
        cnum = cm["num"]
        tok = f"{{{{char_{cnum}}}}}"
        gender = cm["gender"]
        unique_gender = gender in ("female", "male") and gender_counts.get(gender, 0) == 1
        rn = cm["role_noun"]

        if n_chars == 1:
            slots = list(single_person_multi_slots or cm["slots"] or [1])
            img_tags = ", ".join(f"<image{s}>" for s in slots)
            if cm["has_custom"]:
                first_kf = (
                    f"{cm['custom_name']} (the exact same single person across {img_tags})"
                    if len(slots) > 1
                    else f"{cm['custom_name']} ({img_tags})"
                )
                later_kf = cm["custom_name"]
            elif len(slots) > 1:
                noun = rn or ("女子" if gender == "female" else ("男子" if gender == "male" else "人物"))
                first_kf = f"{noun} (the exact same single person across {img_tags})"
                later_kf = f"该{noun}"
            else:
                if is_cjk:
                    noun = rn or ("女子" if gender == "female" else ("男子" if gender == "male" else "主角"))
                    first_kf = f"{img_tags}中的{noun}"
                    later_kf = "该女子" if gender == "female" else ("该男子" if gender == "male" else f"该{noun}")
                else:
                    en_n = rn or ("woman" if gender == "female" else ("man" if gender == "male" else "person"))
                    first_kf = f"the {en_n} in {img_tags}"
                    later_kf = f"the {en_n}"
        else:
            slot_tag = f"<image{gi + 1}>"
            if cm["has_custom"]:
                first_kf = f"{cm['custom_name']} ({slot_tag})"
                later_kf = cm["custom_name"]
            elif rn:
                if is_cjk:
                    first_kf = f"{slot_tag}中的{rn}"
                    later_kf = "该女子" if (gender == "female" and unique_gender) else (
                        "该男子" if (gender == "male" and unique_gender) else f"该{rn}"
                    )
                else:
                    first_kf = f"{rn} ({slot_tag})"
                    later_kf = "the woman" if (gender == "female" and unique_gender) else (
                        "the man" if (gender == "male" and unique_gender) else f"the {rn}"
                    )
            elif unique_gender:
                if is_cjk:
                    zh_g = "女子" if gender == "female" else "男子"
                    first_kf = f"{slot_tag}中的{zh_g}"
                    later_kf = f"该{zh_g}"
                else:
                    en_g = "woman" if gender == "female" else "man"
                    first_kf = f"the {en_g} in {slot_tag}"
                    later_kf = f"the {en_g}"
            else:
                if is_cjk:
                    first_kf = f"图{gi + 1}人物 ({slot_tag})"
                    later_kf = f"图{gi + 1}人物"
                else:
                    first_kf = f"subject {gi + 1} ({slot_tag})"
                    later_kf = f"subject {gi + 1}"

        if tok in kf_body:
            mentioned_in_kf.add(gi)
            kf_body = kf_body.replace(tok, first_kf, 1)
            kf_body = kf_body.replace(tok, later_kf)
        cm["unmentioned_kf_anchor"] = first_kf

        # Motion prompt replacement (no <imageK> tags, natural continuous subject names)
        if cm["has_custom"]:
            mp_first = cm["custom_name"]
            mp_later = cm["custom_name"]
        elif rn:
            mp_first = rn
            mp_later = "该女子" if (is_cjk and gender == "female" and unique_gender) else (
                "该男子" if (is_cjk and gender == "male" and unique_gender) else rn
            )
        elif director_plan is not None and unique_gender:
            if is_cjk:
                zh_g = "女子" if gender == "female" else "男子"
                mp_first = zh_g
                mp_later = f"该{zh_g}"
            else:
                en_g = "woman" if gender == "female" else "man"
                mp_first = f"the {en_g}"
                mp_later = f"the {en_g}"
        else:
            mp_first = cm["fallback_role_name"]
            mp_later = cm["fallback_role_name"]

        if tok in mp_body:
            mp_body = mp_body.replace(tok, mp_first, 1)
            mp_body = mp_body.replace(tok, mp_later)

    # Anchor any uploaded character groups that were not explicitly tagged in the prompt
    unmentioned = [cm for cm in char_meta if cm["gi"] not in mentioned_in_kf]
    if n_chars == 1:
        cm0 = char_meta[0]
        slots = list(single_person_multi_slots or cm0["slots"] or [1])
        img_tags = ", ".join(f"<image{s}>" for s in slots)
        if unmentioned and "<image" not in kf_body.lower():
            if len(slots) > 1:
                kf_prompt = (
                    f"Opening still frame (t=0 single frozen pose only; all reference images {img_tags} show different angles "
                    f"of the exact same single person; strictly 1 solo person total in frame, clean background, never duplicate): {kf_body}"
                )
            else:
                kf_prompt = (
                    f"Opening still frame (t=0 single frozen pose only; subject from {img_tags}; "
                    f"strictly 1 solo person total in frame, clean background, no extra people): {kf_body}"
                )
        else:
            kf_prompt = (
                f"Opening still frame (t=0 single frozen pose only; strictly 1 solo person total in frame, "
                f"clean background, no extra people): {kf_body}"
            )
    else:
        cast_clause = (
            f" Present in frame: {', '.join(cm['unmentioned_kf_anchor'] for cm in unmentioned)}."
            if unmentioned
            else ""
        )
        kf_prompt = (
            f"Opening still frame (t=0 single frozen pose only; strictly {n_chars} people total in the entire frame, "
            f"clean unoccupied background, never add a third person, clone, or background bystanders).{cast_clause} {kf_body}"
        )

    # Final hygiene: strip any stray unresolved {{...}} or raw #K tags
    kf_prompt = re.sub(r"\{\{\s*char_\d+\s*\}\}", "", kf_prompt, flags=re.IGNORECASE).strip()
    mp_clean = re.sub(r"\{\{\s*char_\d+\s*\}\}", "", mp_body, flags=re.IGNORECASE)
    mp_clean = re.sub(
        r"<\s*(?:Picture|image)\s*\d+\s*>|(?<![a-zA-Z0-9])#\s*\d{1,2}(?!\d)",
        "the character",
        mp_clean,
        flags=re.IGNORECASE,
    ).strip()
    return kf_prompt, mp_clean


def plan_cinema_shot_chains(
    shots: list[dict[str, Any]],
    *,
    continuity_mode: str = "per_shot_i2v",
    chain_max_len: int = 4,
) -> list[dict[str, Any]]:
    """Plan keyframe + video continuity strategy across Route A shots.

    Modes:
    - `per_shot_i2v` (RECOMMENDED DEFAULT): Every shot gets a ~1MP multi-anchor Qwen-Image-2.1 keyframe
      (Character Bible + Location Plate + Prev-Shot continuity) and renders sharp full-length FL2VA I2V.
    - `fl2va_bridge`: Every shot gets a ~1MP multi-anchor keyframe; consecutive shots in the same physical
      location bridge seamlessly via native MiniMax-H3 FL2VA (first_frame=KF[i], last_frame=KF[i+1])!
    - `motion_chain` / `force_chain`: Legacy Motion Context latent chaining (only chain openers get keyframes).
    - `independent`: Alias for `per_shot_i2v` with every shot rendered independently.
    """
    mode = (continuity_mode or "per_shot_i2v").strip().lower()
    max_len = max(1, int(chain_max_len) or 4)
    plan: list[dict[str, Any]] = []
    if mode in ("per_shot_i2v", "independent", "fl2va_bridge"):
        n = len(shots)
        for i, sh in enumerate(shots):
            last_idx: int | None = None
            if mode == "fl2va_bridge" and i + 1 < n:
                nxt = shots[i + 1]
                same_loc = (
                    not str(sh.get("location_id") or "").strip()
                    or not str(nxt.get("location_id") or "").strip()
                    or str(sh.get("location_id") or "").strip() == str(nxt.get("location_id") or "").strip()
                )
                if bool(nxt.get("same_scene_as_prev", False)) and same_loc:
                    last_idx = i + 1
            plan.append(
                {
                    "shot_id": str(sh.get("shot_id") or f"cin_{i + 1:04d}"),
                    "chain_id": "",
                    "prev_clip_index": 0,
                    "save_clip_index": 0,
                    "is_last_clip": True,
                    "needs_keyframe": True,
                    "last_frame_shot_index": last_idx,
                }
            )
        return plan

    chain_num = 0
    cur_len = 0
    for i, sh in enumerate(shots):
        sid = str(sh.get("shot_id") or f"cin_{i + 1:04d}")
        same_scene = bool(sh.get("same_scene_as_prev", False))
        can_cont = i > 0 and cur_len < max_len and (mode == "force_chain" or same_scene)
        if can_cont:
            prev_idx = cur_len
            cur_len += 1
        else:
            if plan:
                plan[-1]["is_last_clip"] = True
            chain_num += 1
            prev_idx = 0
            cur_len = 1
        plan.append(
            {
                "shot_id": sid,
                "chain_id": f"cin_c{chain_num:04d}",
                "prev_clip_index": prev_idx,
                "save_clip_index": cur_len,
                "is_last_clip": False,
                "needs_keyframe": prev_idx == 0,
                "last_frame_shot_index": None,
            }
        )
    if plan:
        plan[-1]["is_last_clip"] = True
    return plan


def normalize_image_to_png(raw_bytes: bytes) -> bytes:
    """Convert uploaded JPEG/WEBP/PNG/GIF reference bytes into a clean RGB PNG when Pillow is available."""
    if not raw_bytes:
        raise ValueError("上传的参考图像内容为空")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue()
    except ImportError:
        return raw_bytes
    except Exception:
        # Keep raw bytes if synthetic test fixture or already valid non-PIL image
        return raw_bytes


def _split_text_to_sentences(text: str) -> list[str]:
    """Split Chinese/English prose into clean sentences while preserving closing quotes."""
    raw = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n+", raw) if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        # Drop purely decorative divider lines
        if re.fullmatch(r"[-=*~_·•\s]{3,}", para):
            continue
        parts = re.findall(r"[^。！？!?；;]+[。！？!?；;]*[”’」』\"'）)]*", para)
        if not parts:
            sentences.append(para)
            continue
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def _distill_long_beat_for_prompt(beat: str, max_chars: int = 210) -> str:
    """Condense a long novel block (>220 chars) into punchy visual/dialogue beats so the
    32B text encoder stays fast and MiniMax-H3 focuses on visible action rather than prose walls."""
    clean = (beat or "").strip()
    if len(clean) <= max_chars:
        return clean
    sents = _split_text_to_sentences(clean)
    if len(sents) <= 2:
        return clean[:max_chars].rstrip("，,、 ") + "。"

    used = {0}
    cur_len = len(sents[0])

    scored: list[tuple[int, int, str]] = []
    visual_cues = ("笑", "泪", "望", "看", "走", "推", "转身", "抬头", "站", "坐", "握", "抱", "跑", "雨", "风", "灯", "火", "剑", "门", "窗", "说", "道", "喊", "“", "「", "\"")
    for idx in range(1, len(sents)):
        s = sents[idx]
        score = sum(2 for cue in visual_cues if cue in s)
        if idx == len(sents) - 1:
            score += 2
        scored.append((score, idx, s))
    scored.sort(key=lambda x: (-x[0], x[1]))

    selected_idx = [0]
    for _sc, idx, s in scored:
        if idx in used:
            continue
        if cur_len + len(s) <= max_chars or len(selected_idx) < 2:
            selected_idx.append(idx)
            used.add(idx)
            cur_len += len(s)
        if cur_len >= max_chars:
            break
    selected_idx.sort()
    out = "".join(sents[i] for i in selected_idx)
    if len(out) > max_chars + 40:
        out = out[: max_chars + 35].rstrip("，,、 ") + "。"
    return out


def split_article_into_video_shots(
    article_text: str,
    *,
    ref_labels: list[str] | None = None,
    target_chars_per_shot: int = 110,
    style_suffix: str = "",
    always_bind_all_refs: bool = True,
    max_shots: int = 0,
) -> list[dict[str, Any]]:
    """Split a full article/chapter into ordered continuous video shots and auto-bind <Picture 1..9>."""
    cleaned_text = (article_text or "").strip()
    if not cleaned_text:
        return []

    target = max(40, min(1500, int(target_chars_per_shot or 110)))
    hard_limit = int(target * 1.8)
    sentences = _split_text_to_sentences(cleaned_text)
    if not sentences:
        return []

    # Break single mega-sentences cleanly on commas/spaces if they far exceed hard_limit
    normalized_units: list[str] = []
    for sent in sentences:
        if len(sent) <= hard_limit:
            normalized_units.append(sent)
            continue
        subparts = re.findall(r"[^，,、]+[，,、]*", sent)
        buf = ""
        for sp in subparts:
            if buf and len(buf) + len(sp) > target:
                normalized_units.append(buf.strip())
                buf = sp
            else:
                buf += sp
        if buf.strip():
            normalized_units.append(buf.strip())

    # Pack adjacent units into balanced beats around `target` chars
    beats: list[str] = []
    cur = ""
    for unit in normalized_units:
        if not cur:
            cur = unit
        elif len(cur) + len(unit) <= target or len(cur) < max(28, target // 2):
            sep = "" if re.search(r"[\u4e00-\u9fff。！？，；：]$", cur) else " "
            cur = f"{cur}{sep}{unit}"
        else:
            beats.append(cur.strip())
            cur = unit
    if cur.strip():
        # Merge a tiny trailing tail (<24 chars) into previous beat when possible
        if beats and len(cur.strip()) < 24 and len(beats[-1]) + len(cur.strip()) <= hard_limit:
            sep = "" if re.search(r"[\u4e00-\u9fff。！？，；：]$", beats[-1]) else " "
            beats[-1] = f"{beats[-1]}{sep}{cur.strip()}"
        else:
            beats.append(cur.strip())

    if max_shots and max_shots > 0:
        beats = beats[: int(max_shots)]

    # Prepare normalized reference labels & alias tokens (up to MAX_H3_REF_IMAGES = 9)
    raw_labels = [str(lb or "").strip() for lb in (ref_labels or [])[:MAX_H3_REF_IMAGES]]
    ref_alias_table: list[tuple[int, str, list[str]]] = []
    for idx, lb in enumerate(raw_labels):
        aliases = [
            tok.strip()
            for tok in re.split(r"[/,|｜、，\s]+", lb)
            if len(tok.strip()) >= 1
        ]
        ref_alias_table.append((idx, lb, aliases))

    style_clean = (style_suffix or "").strip()
    shots: list[dict[str, Any]] = []
    for i, beat in enumerate(beats, start=1):
        matched_indices: list[int] = []
        for idx, _lb, aliases in ref_alias_table:
            if aliases and any(alias in beat for alias in aliases):
                matched_indices.append(idx)

        if matched_indices:
            active_indices = matched_indices
        elif raw_labels and always_bind_all_refs:
            active_indices = list(range(len(raw_labels)))
        elif raw_labels and all(not lb for lb in raw_labels):
            active_indices = list(range(len(raw_labels)))
        else:
            active_indices = []

        binding_parts: list[str] = []
        active_labels: list[str] = []
        for r_idx in active_indices:
            lb = raw_labels[r_idx]
            tag = f"<Picture {r_idx + 1}>"
            if lb:
                binding_parts.append(f"{tag} ({lb})")
                active_labels.append(lb)
            else:
                binding_parts.append(tag)
                active_labels.append(f"图{r_idx + 1}")

        prompt_body = _distill_long_beat_for_prompt(beat, max_chars=210) if target >= 280 else beat
        prompt_parts: list[str] = []
        if binding_parts:
            prompt_parts.append("Visual reference: " + ", ".join(binding_parts) + ".")
        prompt_parts.append(prompt_body)
        if style_clean:
            prompt_parts.append(style_clean)

        shots.append(
            {
                "shot_id": f"art_{i:04d}",
                "index": i,
                "excerpt": beat[:240] + ("…" if len(beat) > 240 else ""),
                "prompt": " ".join(prompt_parts).strip(),
                "ref_indices": active_indices,
                "ref_labels": active_labels,
            }
        )
    return shots


def remap_picture_tags(prompt: str, ref_indices: list[int] | None, total_refs: int) -> tuple[str, list[int]]:
    """Ensure `<Picture k>` tags in `prompt` match a compact 1..M slice of uploaded refs.

    Preserves any `<Picture k>` manually written by the user even if not listed in `ref_indices`.
    """
    if total_refs <= 0:
        return prompt, []

    ordered: list[int] = []
    seen: set[int] = set()
    for raw_idx in (ref_indices or []):
        idx = int(raw_idx)
        if 0 <= idx < total_refs and idx not in seen:
            seen.add(idx)
            ordered.append(idx)

    # Also capture any explicit `<Picture K>` tags written in the prompt text
    for m in re.finditer(r"<\s*Picture\s+(\d+)\s*>", prompt, flags=re.IGNORECASE):
        idx = int(m.group(1)) - 1
        if 0 <= idx < total_refs and idx not in seen:
            seen.add(idx)
            ordered.append(idx)

    ordered = ordered[:MAX_H3_REF_IMAGES]
    if not ordered:
        return prompt, []

    # Fast path: contiguous prefix 0..M-1 needs no tag remapping
    if ordered == list(range(len(ordered))):
        return prompt, ordered

    mapping = {orig_idx + 1: new_pos + 1 for new_pos, orig_idx in enumerate(ordered)}

    def _sub(m: re.Match[str]) -> str:
        orig_num = int(m.group(1))
        new_num = mapping.get(orig_num, orig_num)
        return f"<Picture {new_num}>"

    remapped = re.sub(r"<\s*Picture\s+(\d+)\s*>", _sub, prompt, flags=re.IGNORECASE)
    return remapped, ordered


def make_preview_jpeg(src: Path, thumb_dir: Path, max_dim: int = 640) -> tuple[bytes, str]:
    """Return a lightweight (~40KB) JPEG preview cached in `thumb_dir`, rebuilding if `src` updated."""
    try:
        from PIL import Image

        thumb_dir.mkdir(parents=True, exist_ok=True)
        key = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{src.parent.name}_{src.stem}_{max_dim}.jpg")
        cached = thumb_dir / key
        src_mtime = src.stat().st_mtime
        if cached.is_file() and cached.stat().st_mtime >= src_mtime:
            return cached.read_bytes(), "image/jpeg"
        with Image.open(src) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=84, optimize=True)
            data = buf.getvalue()
        cached.write_bytes(data)
        return data, "image/jpeg"
    except Exception:
        ctype = mimetypes.guess_type(src.name)[0] or "application/octet-stream"
        return src.read_bytes(), ctype


def crop_headshot_png(raw_bytes: bytes) -> bytes:
    """Crop the upper-center head-and-shoulders region to physically strip lower-body clothing
    from reference latents so Qwen-Image-2.1 locks face/hair without copying reference outfits."""
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        # Portrait photos typically place head/hair in top 48% centered horizontally
        if h >= w:
            side = min(w, max(64, int(h * 0.48)))
            left = max(0, (w - side) // 2)
            top = 0
            box = (left, top, min(w, left + side), min(h, top + side))
        else:
            side = min(h, max(64, int(h * 0.72)))
            left = max(0, (w - side) // 2)
            top = 0
            box = (left, top, min(w, left + side), min(h, top + side))
        cropped = rgb.crop(box)
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        return buf.getvalue()


def format_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return ""
    sec = int(round(seconds))
    if sec < 60:
        return f"约 {sec} 秒"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"约 {mins} 分 {rem:02d} 秒"
    hrs, mins = divmod(mins, 60)
    return f"约 {hrs} 小时 {mins} 分"


def stream_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    *,
    on_progress: Any | None = None,
    cancel_check: Any | None = None,
    timeout: int = 360,
) -> tuple[str, int, float]:
    """Stream SSE chat completion chunks from llama-server for live token/tok-s reporting."""
    req_payload = dict(payload)
    req_payload["stream"] = True
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(req_payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.time()
    last_report = t0
    pieces: list[str] = []
    tokens = 0
    raw_lines: list[str] = []
    saw_sse = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            if cancel_check is not None:
                cancel_check()
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.startswith("data:"):
                saw_sse = True
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = evt.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        pieces.append(piece)
                        tokens += 1
                    elif delta.get("reasoning_content"):
                        tokens += 1
                now = time.time()
                if on_progress is not None and (now - last_report >= 0.8 or tokens == 1):
                    elapsed = max(0.01, now - t0)
                    on_progress(tokens, elapsed, tokens / elapsed)
                    last_report = now
            else:
                raw_lines.append(line)

    elapsed = max(0.01, time.time() - t0)
    if not saw_sse and raw_lines:
        body = json.loads("\n".join(raw_lines))
        content = body["choices"][0]["message"]["content"]
        usage = body.get("usage") or {}
        tok_est = int(usage.get("completion_tokens") or max(1, len(content) // 4))
        if on_progress is not None:
            on_progress(tok_est, elapsed, tok_est / elapsed)
        return content, tok_est, elapsed

    if on_progress is not None:
        on_progress(tokens, elapsed, tokens / elapsed)
    return "".join(pieces), tokens, elapsed


class StudioState:
    def __init__(
        self,
        work_dir: Path,
        comfy_dir: Path | None = None,
        *,
        out_dir: Path | None = None,
        comfy_port: int = 8188,
        llama_port: int = 8090,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.out_dir = Path(out_dir) if out_dir else (self.work_dir / "studio_out")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.comfy_dir = comfy_dir or (self.work_dir / "ComfyUI")
        self.comfy_port = int(comfy_port)
        self.llama_port = int(llama_port)

        self.lock = threading.Lock()
        self.busy = False
        self.stage_label = "空闲"
        self.status_message = "就绪：请上传 EPUB / PDF / TXT 并选择要生成的章节，或切到单张生图模式。"
        self.last_error = ""
        self.logs: list[str] = []
        self.progress_current: float = 0.0
        self.progress_total: float = 0.0
        self.progress_eta_s: float | None = None

        try:
            gname, vram = detect_gpu()
            self.profile: RuntimeProfile = select_runtime_profile(gname, vram)
        except Exception:
            self.profile = RuntimeProfile("CPU / Local Preview", 0, "fp8", "qwen-image-2.1-step90000-FP8-comfy.safetensors", [])

        self.book: ParsedBook | None = None
        self._chapter_beat_counts: dict[int, int] = {}
        self.selected_indices: list[int] = []
        self.global_style: str = ""
        self.bible: dict[str, CharacterCard] = {}
        self.anchor_rel: dict[str, str] = {}
        self.anchor_rels: dict[str, list[str]] = {}
        self.anchor_ver: dict[str, int] = {}
        self.custom_anchor_cids: set[str] = set()
        self.scenes: list[dict[str, Any]] = []
        self.completed_beats: dict[int, int] = {}
        self.last_extract_config: dict[str, Any] = {}
        self.t2i_history: list[dict[str, Any]] = []
        self.i2i_history: list[dict[str, Any]] = []
        self.video_history: list[dict[str, Any]] = []
        self.merged_videos: list[dict[str, Any]] = []
        self.article_director_shots: list[dict[str, Any]] = []
        self.article_director_characters: list[dict[str, Any]] = []
        self.article_director_locations: list[dict[str, Any]] = []
        self.article_styled_anchors: list[dict[str, Any]] = []
        self.article_location_plates: list[dict[str, Any]] = []
        self.article_keyframes: list[dict[str, Any]] = []
        self.article_cinema_ctx: dict[str, Any] = {}
        self.article_storyboard_ready: bool = False

        self.comfy_client: ComfyLocalClient | None = None
        self.cancel_event = threading.Event()
        self.active_llama_proc: subprocess.Popen[Any] | None = None
        self.drive_sync_lock = threading.Lock()
        self._drive_dirty_lock = threading.Lock()
        self._drive_sync_dirty: bool = False
        self._drive_sync_want_zip: bool = False
        self._drive_sync_want_full: bool = False
        self._drive_sync_running: bool = False
        self.drive_synced_files: int = 0
        self.drive_last_sync: str = ""
        self.drive_last_error: str = ""
        self._restore_persisted_book()
        self._restore_persisted_cast()
        self._restore_persisted_storyboard()

    def raise_if_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelledError("任务已被用户手动终止")

    def cancel_active_job(self) -> bool:
        self.cancel_event.set()
        proc = self.active_llama_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        subprocess.run(["pkill", "-9", "-f", f"llama-server.*--port {self.llama_port}"], check=False)
        if self.comfy_client is not None and self.comfy_client.alive():
            try:
                req = urllib.request.Request(
                    f"{self.comfy_client.base_url}/interrupt",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=3).read()
            except Exception:
                pass
        self.append_log("已收到终止指令，正在中断当前推理并释放显存...")
        return True

    def _persist_book(self) -> None:
        if not self.book:
            return
        cache_path = self.out_dir / "_book_cache.json"
        cache_path.write_text(
            json.dumps(
                {
                    "title": self.book.title,
                    "format": self.book.format,
                    "chapters": [{"index": c.index, "title": c.title, "text": c.text} for c in self.book.chapters],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def _restore_persisted_book(self) -> None:
        cache_path = self.out_dir / "_book_cache.json"
        if not cache_path.is_file():
            return
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            chs = [ChapterChunk(int(c["index"]), str(c["title"]), str(c["text"])) for c in raw.get("chapters", [])]
            if chs:
                self.book = ParsedBook(title=str(raw.get("title") or "Book"), format=str(raw.get("format") or "txt"), chapters=chs)
                self.selected_indices = [chs[0].index]
        except Exception:
            pass

    def _sync_primary_anchor(self, cid: str) -> None:
        rels = self.anchor_rels.get(cid) or []
        if rels:
            self.anchor_rel[cid] = rels[0]
        else:
            self.anchor_rels.pop(cid, None)
            self.anchor_rel.pop(cid, None)

    def _persist_cast(self) -> None:
        cache_path = self.out_dir / "_cast_cache.json"
        with self.lock:
            payload = {
                "bible": {cid: card.to_dict() for cid, card in self.bible.items()},
                "anchor_rel": dict(self.anchor_rel),
                "anchor_rels": {cid: list(rels) for cid, rels in self.anchor_rels.items() if rels},
                "custom_anchor_cids": sorted(self.custom_anchor_cids),
            }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _restore_persisted_cast(self) -> None:
        cache_path = self.out_dir / "_cast_cache.json"
        bible_path = self.out_dir / "bible.json"
        if not cache_path.is_file() and not bible_path.is_file():
            return
        try:
            restored_bible: dict[str, CharacterCard] = {}
            restored_lists: dict[str, list[str]] = {}
            custom_cids: set[str] = set()

            # 1. Start from bible.json if present (often holds the full multi-batch cast)
            if bible_path.is_file():
                raw_bible = json.loads(bible_path.read_text(encoding="utf-8"))
                if isinstance(raw_bible, dict):
                    for cid, cdata in raw_bible.items():
                        if not isinstance(cdata, dict):
                            continue
                        restored_bible[cid] = CharacterCard(
                            id=str(cdata.get("id") or cid),
                            name=str(cdata.get("name") or cid),
                            appearance=str(cdata.get("appearance") or ""),
                            current_outfit=str(cdata.get("current_outfit") or ""),
                            aliases=[str(a).strip() for a in (cdata.get("aliases") or []) if str(a).strip()],
                        )

            # 2. Overlay _cast_cache.json (most recent edits & anchor lists)
            if cache_path.is_file():
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                for cid, cdata in (raw.get("bible") or {}).items():
                    if not isinstance(cdata, dict):
                        continue
                    restored_bible[cid] = CharacterCard(
                        id=str(cdata.get("id") or cid),
                        name=str(cdata.get("name") or cid),
                        appearance=str(cdata.get("appearance") or ""),
                        current_outfit=str(cdata.get("current_outfit") or ""),
                        aliases=[str(a).strip() for a in (cdata.get("aliases") or []) if str(a).strip()],
                    )
                raw_lists = raw.get("anchor_rels") or {}
                if raw_lists:
                    for cid, rels in raw_lists.items():
                        valid = [
                            str(r)
                            for r in (rels or [])
                            if (self.out_dir / str(r)).is_file() and (self.out_dir / str(r)).stat().st_size > 0
                        ]
                        if valid:
                            restored_lists[cid] = valid[:MAX_CHAR_ANCHORS]
                else:
                    for cid, rel in (raw.get("anchor_rel") or {}).items():
                        fp = self.out_dir / str(rel)
                        if fp.is_file() and fp.stat().st_size > 0:
                            restored_lists[cid] = [str(rel)]
                custom_cids = {
                    cid for cid in (raw.get("custom_anchor_cids") or []) if cid in restored_lists
                }

            # 3. Discover any anchors/<cid>.png & anchors/<cid>_*.png on disk missing from cache
            anchor_dir = self.out_dir / "anchors"
            if anchor_dir.is_dir():
                for cid in restored_bible:
                    found = list(restored_lists.get(cid) or [])
                    primary = anchor_dir / f"{cid}.png"
                    if primary.is_file() and primary.stat().st_size > 0:
                        rel_p = f"anchors/{cid}.png"
                        if rel_p not in found:
                            found.insert(0, rel_p)
                    for extra in sorted(anchor_dir.glob(f"{cid}_*.png")):
                        if extra.stat().st_size > 0:
                            rel_e = f"anchors/{extra.name}"
                            if rel_e not in found:
                                found.append(rel_e)
                    if found:
                        restored_lists[cid] = found[:MAX_CHAR_ANCHORS]

            self.bible = restored_bible
            self.anchor_rels = restored_lists
            self.anchor_rel = {cid: rels[0] for cid, rels in restored_lists.items() if rels}
            now_v = int(time.time())
            self.anchor_ver = {cid: now_v for cid in restored_lists}
            self.custom_anchor_cids = custom_cids
        except Exception:
            pass

    def _persist_storyboard(self) -> None:
        cache_path = self.out_dir / "_storyboard_state.json"
        tmp_path = self.out_dir / "_storyboard_state.json.tmp"
        with self.lock:
            payload = {
                "global_style": self.global_style,
                "selected_indices": list(self.selected_indices),
                "completed_beats": {str(k): int(v) for k, v in self.completed_beats.items()},
                "last_extract_config": dict(self.last_extract_config),
                "scenes": list(self.scenes),
                "t2i_history": list(self.t2i_history[:40]),
                "i2i_history": list(self.i2i_history[:40]),
                "video_history": list(self.video_history[:40]),
                "merged_videos": list(self.merged_videos[:30]),
            }
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(cache_path)

    def _restore_persisted_storyboard(self) -> None:
        cache_path = self.out_dir / "_storyboard_state.json"
        sb_path = self.out_dir / "storyboard.json"
        if not cache_path.is_file() and not sb_path.is_file():
            return
        try:
            now_v = int(time.time())
            merged_by_id: dict[str, dict[str, Any]] = {}
            ordered_ids: list[str] = []

            def _normalize_scene(sc: dict[str, Any]) -> dict[str, Any]:
                item = dict(sc)
                sid = str(item.get("scene_id") or "")
                rel = str(item.get("image_rel_path") or "")
                if not rel and sid and (self.out_dir / f"images/{sid}.png").is_file():
                    rel = f"images/{sid}.png"
                fp = (self.out_dir / rel) if rel else None
                if fp and fp.is_file() and fp.stat().st_size > 0:
                    item["image_rel_path"] = rel
                    item["image_url"] = f"/files/{rel}?v={now_v}"
                else:
                    item["image_rel_path"] = ""
                    item["image_url"] = ""
                vrel = str(item.get("video_rel_path") or "")
                if not vrel and sid and (self.out_dir / f"videos/scenes/{sid}.mp4").is_file():
                    vrel = f"videos/scenes/{sid}.mp4"
                vfp = (self.out_dir / vrel) if vrel else None
                if vfp and vfp.is_file() and vfp.stat().st_size > 0:
                    item["video_rel_path"] = vrel
                    item["video_url"] = f"/files/{vrel}?v={now_v}"
                else:
                    item["video_rel_path"] = ""
                    item["video_url"] = ""
                return item

            # 1. Load storyboard.json first (often contains the full multi-batch book storyboard)
            if sb_path.is_file():
                raw_sb = json.loads(sb_path.read_text(encoding="utf-8"))
                self.global_style = str(raw_sb.get("global_style") or self.global_style)
                for idx, sc in enumerate(raw_sb.get("scenes") or []):
                    item = _normalize_scene(sc)
                    sid = str(item.get("scene_id") or f"sb_{idx}")
                    if sid not in merged_by_id:
                        ordered_ids.append(sid)
                    merged_by_id[sid] = item

            # 2. Overlay _storyboard_state.json (latest scene edits + histories + checkpoints)
            if cache_path.is_file():
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                self.global_style = str(raw.get("global_style") or self.global_style)
                sel = [int(x) for x in (raw.get("selected_indices") or [])]
                if sel:
                    self.selected_indices = sel
                self.completed_beats = {
                    int(k): int(v) for k, v in (raw.get("completed_beats") or {}).items()
                }
                self.last_extract_config = dict(raw.get("last_extract_config") or {})
                for idx, sc in enumerate(raw.get("scenes") or []):
                    item = _normalize_scene(sc)
                    sid = str(item.get("scene_id") or f"st_{idx}")
                    if sid not in merged_by_id:
                        ordered_ids.append(sid)
                    merged_by_id[sid] = item

                restored_t2i: list[dict[str, Any]] = []
                for it in raw.get("t2i_history") or []:
                    rel = str(it.get("rel_path") or "")
                    if rel and (self.out_dir / rel).is_file():
                        copy_it = dict(it)
                        copy_it["url"] = f"/files/{rel}?v={now_v}"
                        restored_t2i.append(copy_it)
                self.t2i_history = restored_t2i

                restored_i2i: list[dict[str, Any]] = []
                for it in raw.get("i2i_history") or []:
                    rel = str(it.get("rel_path") or "")
                    if rel and (self.out_dir / rel).is_file():
                        copy_it = dict(it)
                        copy_it["url"] = f"/files/{rel}?v={now_v}"
                        restored_i2i.append(copy_it)
                self.i2i_history = restored_i2i

                restored_vid: list[dict[str, Any]] = []
                for it in raw.get("video_history") or []:
                    rel = str(it.get("rel_path") or "")
                    if rel and (self.out_dir / rel).is_file():
                        copy_it = dict(it)
                        copy_it["url"] = f"/files/{rel}?v={now_v}"
                        last_rel = str(copy_it.get("last_frame_rel_path") or "")
                        if last_rel and (self.out_dir / last_rel).is_file():
                            copy_it["last_frame_url"] = f"/files/{last_rel}?v={now_v}"
                        restored_vid.append(copy_it)
                self.video_history = restored_vid

                restored_merged: list[dict[str, Any]] = []
                for it in raw.get("merged_videos") or []:
                    rel = str(it.get("rel_path") or "")
                    if rel and (self.out_dir / rel).is_file() and (self.out_dir / rel).stat().st_size > 0:
                        copy_it = dict(it)
                        copy_it["url"] = _files_url(rel, now_v)
                        srt_rel = str(copy_it.get("srt_rel_path") or "")
                        if srt_rel and (self.out_dir / srt_rel).is_file():
                            copy_it["srt_url"] = _files_url(srt_rel, now_v)
                        fcpxml_rel = str(copy_it.get("fcpxml_rel_path") or "")
                        if fcpxml_rel and (self.out_dir / fcpxml_rel).is_file():
                            copy_it["fcpxml_url"] = _files_url(fcpxml_rel, now_v)
                        restored_merged.append(copy_it)
                self.merged_videos = restored_merged

            self.scenes = [merged_by_id[sid] for sid in ordered_ids]

            if self.scenes or self.bible:
                rendered_n = sum(1 for s in self.scenes if s.get("image_rel_path"))
                rem_b = self._compute_remaining_extract_beats_unlocked()
                rem_part = f"，待续拆 {rem_b} 段" if rem_b > 0 else ""
                self.status_message = (
                    f"已恢复项目进度：{len(self.bible)} 名角色、{len(self.scenes)} 页分镜"
                    f"（已出图 {rendered_n}/{len(self.scenes)} 页{rem_part}）。"
                )
        except Exception:
            pass
        self._restore_cinema_project()

    def _persist_cinema_project(self) -> None:
        """Persist Route A Cinema storyboard, Bibles, keyframe mappings, and rendered clip checkpoints to disk."""
        ctx = self.article_cinema_ctx or {}
        if not ctx or not ctx.get("directed_shots"):
            return
        cache_path = self.out_dir / "_cinema_project.json"
        tmp_path = self.out_dir / "_cinema_project.json.tmp"
        out_root = self.out_dir.resolve()

        def _rel_if_under(p_str: str) -> str:
            if not p_str:
                return ""
            try:
                p = Path(p_str).resolve()
                if str(p).startswith(str(out_root)):
                    return str(p.relative_to(out_root)).replace("\\", "/")
            except Exception:
                pass
            return p_str

        # Strip large base64 strings from char_groups before persisting
        slim_groups: list[dict[str, Any]] = []
        for g in ctx.get("char_groups") or []:
            slim_groups.append(
                {
                    "group_index": int(g.get("group_index", 0)),
                    "label": str(g.get("label") or ""),
                    "aliases": list(g.get("aliases") or []),
                    "items": [],
                }
            )
        slim_records: list[dict[str, Any]] = []
        for rec in ctx.get("anchor_records") or []:
            slim_records.append(
                {
                    **rec,
                    "dst_rel_path": _rel_if_under(str(rec.get("dst_path") or "")),
                    "face_rel_path": _rel_if_under(str(rec.get("face_dst_path") or "")),
                }
            )

        with self.lock:
            payload = {
                "version": 1,
                "article_storyboard_ready": bool(self.article_storyboard_ready),
                "article_director_shots": list(self.article_director_shots),
                "article_director_characters": list(self.article_director_characters),
                "article_director_locations": list(self.article_director_locations),
                "article_styled_anchors": list(self.article_styled_anchors),
                "article_location_plates": list(self.article_location_plates),
                "article_keyframes": list(self.article_keyframes),
                "ctx": {
                    "ts_job": int(ctx.get("ts_job") or int(time.time())),
                    "clean_title": str(ctx.get("clean_title") or ""),
                    "job_slug": str(ctx.get("job_slug") or ""),
                    "eff_style": str(ctx.get("eff_style") or ""),
                    "width": int(ctx.get("width") or 640),
                    "height": int(ctx.get("height") or 832),
                    "kf_w": int(ctx.get("kf_w") or 896),
                    "kf_h": int(ctx.get("kf_h") or 1152),
                    "seed": int(ctx.get("seed") if ctx.get("seed") is not None else -1),
                    "continuity_mode": str(ctx.get("continuity_mode") or "per_shot_i2v"),
                    "chain_max_len": int(ctx.get("chain_max_len") or 4),
                    "style_ref_anchors": bool(ctx.get("style_ref_anchors", True)),
                    "use_turnaround_sheets": bool(ctx.get("use_turnaround_sheets", True)),
                    "char_groups": slim_groups,
                    "group_raw_cnames": list(ctx.get("group_raw_cnames") or []),
                    "group_raw_rel_paths": list(ctx.get("group_raw_rel_paths") or []),
                    "director_chars": list(ctx.get("director_chars") or []),
                    "director_locs": list(ctx.get("director_locs") or []),
                    "char_meta_map": dict(ctx.get("char_meta_map") or {}),
                    "loc_meta_map": dict(ctx.get("loc_meta_map") or {}),
                    "directed_shots": list(ctx.get("directed_shots") or []),
                    "chain_plan": list(ctx.get("chain_plan") or []),
                    "opener_indices": list(ctx.get("opener_indices") or []),
                    "styled_anchor_cnames": list(ctx.get("styled_anchor_cnames") or []),
                    "styled_anchor_entries": list(ctx.get("styled_anchor_entries") or []),
                    "anchor_records": slim_records,
                    "char_anchor_map": dict(ctx.get("char_anchor_map") or {}),
                    "char_face_map": dict(ctx.get("char_face_map") or {}),
                    "auto_cast_count": int(ctx.get("auto_cast_count") or 0),
                    "loc_plate_map": dict(ctx.get("loc_plate_map") or {}),
                    "loc_plate_entries": list(ctx.get("loc_plate_entries") or []),
                    "keyframe_cnames": {str(k): v for k, v in (ctx.get("keyframe_cnames") or {}).items()},
                    "keyframe_urls": {str(k): v for k, v in (ctx.get("keyframe_urls") or {}).items()},
                    "keyframe_entries": list(ctx.get("keyframe_entries") or []),
                    "rendered_clip_rel_map": dict(ctx.get("rendered_clip_rel_map") or {}),
                    "last_stage3_config": dict(ctx.get("last_stage3_config") or {}),
                    "refs_rel_dir": _rel_if_under(str(ctx.get("refs_dir") or "")),
                    "loc_rel_dir": _rel_if_under(str(ctx.get("loc_dir") or "")),
                    "kf_rel_dir": _rel_if_under(str(ctx.get("kf_dir") or "")),
                },
            }
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(cache_path)

    def _ensure_cinema_comfy_inputs(self, ctx: dict[str, Any]) -> None:
        """Restage all saved Route A PNG assets (raw refs, cast anchors, face crops, location plates,
        keyframes) from `self.out_dir` into `self.comfy_dir/input` so resuming on a fresh VM works cleanly."""
        if not ctx:
            return
        comfy_input = self.comfy_dir / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)

        def _stage(rel_path: str, cname: str) -> None:
            if not rel_path or not cname:
                return
            src = (self.out_dir / rel_path).resolve()
            dst = comfy_input / cname
            if src.is_file() and str(src).startswith(str(self.out_dir.resolve())) and not dst.is_file():
                shutil.copy2(src, dst)

        for raw_rels, raw_cns in zip(ctx.get("group_raw_rel_paths") or [], ctx.get("group_raw_cnames") or []):
            for rr, cn in zip(raw_rels or [], raw_cns or []):
                _stage(str(rr), str(cn))
        for rec in ctx.get("anchor_records") or []:
            rel_p = str(rec.get("dst_rel_path") or "")
            if not rel_p and rec.get("dst_path"):
                try:
                    rel_p = str(Path(rec["dst_path"]).resolve().relative_to(self.out_dir.resolve())).replace("\\", "/")
                except Exception:
                    rel_p = ""
            _stage(rel_p, str(rec.get("comfy_cname") or ""))
            frel = str(rec.get("face_rel_path") or "")
            fcname = str(rec.get("face_cname") or "")
            _stage(frel, fcname)
        for ent in ctx.get("loc_plate_entries") or []:
            lid = str(ent.get("id") or "")
            _stage(str(ent.get("rel_path") or ""), str((ctx.get("loc_plate_map") or {}).get(lid) or ""))
        kf_cnames = ctx.get("keyframe_cnames") or {}
        shots = ctx.get("directed_shots") or []
        sid_to_idx = {str(sh.get("shot_id") or ""): idx for idx, sh in enumerate(shots)}
        for ent in ctx.get("keyframe_entries") or []:
            sid = str(ent.get("shot_id") or "")
            idx = sid_to_idx.get(sid)
            if idx is not None:
                _stage(str(ent.get("rel_path") or ""), str(kf_cnames.get(idx) or ""))

    def _restore_cinema_project(self) -> bool:
        """Restore persisted Route A Cinema project from `out_dir/_cinema_project.json`."""
        cache_path = self.out_dir / "_cinema_project.json"
        if not cache_path.is_file():
            return False
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            ctx_in = raw.get("ctx") or {}
            if not ctx_in.get("directed_shots"):
                return False
            now_v = int(time.time())
            job_slug = str(ctx_in.get("job_slug") or f"cinema_{now_v}")
            refs_dir = self.out_dir / (ctx_in.get("refs_rel_dir") or f"videos/article_refs/{job_slug}")
            loc_dir = self.out_dir / (ctx_in.get("loc_rel_dir") or f"videos/cinema_locations/{job_slug}")
            kf_dir = self.out_dir / (ctx_in.get("kf_rel_dir") or f"videos/cinema_keyframes/{job_slug}")

            # Refresh URLs & verify files on disk
            anchors_out: list[dict[str, Any]] = []
            for ent in ctx_in.get("styled_anchor_entries") or []:
                rel = str(ent.get("rel_path") or "")
                cp = dict(ent)
                if rel and (self.out_dir / rel).is_file():
                    cp["url"] = _files_url(rel, now_v)
                anchors_out.append(cp)

            locs_out: list[dict[str, Any]] = []
            for ent in ctx_in.get("loc_plate_entries") or []:
                rel = str(ent.get("rel_path") or "")
                cp = dict(ent)
                if rel and (self.out_dir / rel).is_file():
                    cp["url"] = _files_url(rel, now_v)
                locs_out.append(cp)

            kfs_out: list[dict[str, Any]] = []
            kf_urls: dict[int, str] = {}
            kf_cnames_int: dict[int, str] = {int(k): str(v) for k, v in (ctx_in.get("keyframe_cnames") or {}).items()}
            shots = list(ctx_in.get("directed_shots") or [])
            sid_to_idx = {str(sh.get("shot_id") or ""): i for i, sh in enumerate(shots)}
            for ent in ctx_in.get("keyframe_entries") or []:
                rel = str(ent.get("rel_path") or "")
                cp = dict(ent)
                if rel and (self.out_dir / rel).is_file():
                    cp["url"] = _files_url(rel, now_v)
                    si = sid_to_idx.get(str(cp.get("shot_id") or ""))
                    if si is not None:
                        kf_urls[si] = cp["url"]
                kfs_out.append(cp)
            for k_str, v_url in (ctx_in.get("keyframe_urls") or {}).items():
                kf_urls.setdefault(int(k_str), str(v_url))

            records_out: list[dict[str, Any]] = []
            for rec in ctx_in.get("anchor_records") or []:
                cp = dict(rec)
                drel = str(cp.get("dst_rel_path") or "")
                if drel:
                    cp["dst_path"] = str(self.out_dir / drel)
                frel = str(cp.get("face_rel_path") or "")
                if frel:
                    cp["face_dst_path"] = str(self.out_dir / frel)
                records_out.append(cp)

            # Verify already-rendered clips on disk for breakpoint resume!
            rendered_map: dict[str, str] = {}
            out_art_dir = self.out_dir / "videos" / "articles" / job_slug
            for sid, rpath in (ctx_in.get("rendered_clip_rel_map") or {}).items():
                if rpath and (self.out_dir / rpath).is_file() and (self.out_dir / rpath).stat().st_size > 0:
                    rendered_map[str(sid)] = str(rpath)
            for sh in shots:
                sid = str(sh.get("shot_id") or "")
                if sid and sid not in rendered_map:
                    cand = out_art_dir / f"{sid}.mp4"
                    if cand.is_file() and cand.stat().st_size > 0:
                        rendered_map[sid] = str(cand.relative_to(self.out_dir)).replace("\\", "/")

            restored_ctx = {
                **ctx_in,
                "anchor_records": records_out,
                "styled_anchor_entries": anchors_out,
                "loc_plate_entries": locs_out,
                "keyframe_entries": kfs_out,
                "keyframe_cnames": kf_cnames_int,
                "keyframe_urls": kf_urls,
                "char_face_map": dict(ctx_in.get("char_face_map") or {}),
                "rendered_clip_rel_map": rendered_map,
                "last_stage3_config": dict(ctx_in.get("last_stage3_config") or {}),
                "refs_dir": str(refs_dir),
                "loc_dir": str(loc_dir),
                "kf_dir": str(kf_dir),
            }
            self._ensure_cinema_comfy_inputs(restored_ctx)
            has_kfs = bool(kf_cnames_int) and any(
                (self.out_dir / str(e.get("rel_path") or "")).is_file() for e in kfs_out if e.get("rel_path")
            )
            with self.lock:
                self.article_cinema_ctx = restored_ctx
                self.article_director_shots = [dict(s) for s in shots]
                self.article_director_characters = list(ctx_in.get("director_chars") or [])
                self.article_director_locations = list(ctx_in.get("director_locs") or [])
                self.article_styled_anchors = list(anchors_out)
                self.article_location_plates = list(locs_out)
                self.article_keyframes = list(kfs_out)
                self.article_storyboard_ready = bool(raw.get("article_storyboard_ready", True) and has_kfs)
            return True
        except Exception:
            return False

    def export_article_cinema_zip(self) -> bytes:
        """Export portable ZIP bundle of Route A Cinema project (state + cast + location plates + keyframes + rendered clips + SRT/FCPXML)."""
        self._persist_cinema_project()
        ctx = self.article_cinema_ctx or {}
        if not ctx or not ctx.get("directed_shots"):
            raise ValueError("尚未生成可导出的短剧故事板项目")
        buf = io.BytesIO()
        added: set[str] = set()

        def _add_rel(zf: zipfile.ZipFile, rel: str) -> None:
            rel_clean = str(rel or "").strip().lstrip("/")
            if not rel_clean or rel_clean in added:
                return
            fp = (self.out_dir / rel_clean).resolve()
            if fp.is_file() and str(fp).startswith(str(self.out_dir.resolve())):
                zf.write(fp, arcname=rel_clean)
                added.add(rel_clean)

        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            _add_rel(zf, "_cinema_project.json")
            for raw_rels in ctx.get("group_raw_rel_paths") or []:
                for rr in raw_rels or []:
                    _add_rel(zf, str(rr))
            for ent in ctx.get("styled_anchor_entries") or []:
                _add_rel(zf, str(ent.get("rel_path") or ""))
            for rec in ctx.get("anchor_records") or []:
                _add_rel(zf, str(rec.get("face_rel_path") or ""))
            for ent in ctx.get("loc_plate_entries") or []:
                _add_rel(zf, str(ent.get("rel_path") or ""))
            for ent in ctx.get("keyframe_entries") or []:
                _add_rel(zf, str(ent.get("rel_path") or ""))
            for rel_mp4 in (ctx.get("rendered_clip_rel_map") or {}).values():
                _add_rel(zf, str(rel_mp4))
            for m in self.merged_videos[:5]:
                _add_rel(zf, str(m.get("rel_path") or ""))
                _add_rel(zf, str(m.get("srt_rel_path") or ""))
                _add_rel(zf, str(m.get("fcpxml_rel_path") or ""))
        return buf.getvalue()

    def import_article_cinema_zip(self, zip_bytes: bytes) -> dict[str, Any]:
        """Import a previously exported Route A Cinema ZIP onto any Colab VM for instant breakpoint resume!"""
        if not zip_bytes:
            raise ValueError("上传的短剧项目 ZIP 为空")
        out_root = self.out_dir.resolve()
        extracted = 0
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = zf.namelist()
            if "_cinema_project.json" not in names:
                raise ValueError("ZIP 中未找到 _cinema_project.json，不是有效的短剧项目备份包")
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = info.filename.replace("\\", "/").lstrip("/")
                if not rel or rel.startswith("..") or "/../" in f"/{rel}":
                    continue
                target = (self.out_dir / rel).resolve()
                if not str(target).startswith(str(out_root)):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info))
                extracted += 1
        ok = self._restore_cinema_project()
        if not ok:
            raise ValueError("短剧项目解析失败，请确认备份包完整")
        ctx = self.article_cinema_ctx or {}
        rendered_cnt = len(ctx.get("rendered_clip_rel_map") or {})
        total_cnt = len(ctx.get("directed_shots") or [])
        self.append_log(
            f"已导入短剧项目《{ctx.get('clean_title', '')}》：恢复 {extracted} 个文件"
            f"（{len(self.article_keyframes)} 张高清剧照 · 已拍 {rendered_cnt}/{total_cnt} 镜，可直接断点续拍）。"
        )
        return {
            "title": str(ctx.get("clean_title") or ""),
            "extracted_files": extracted,
            "storyboard_ready": bool(self.article_storyboard_ready),
            "total_shots": total_cnt,
            "rendered_clips": rendered_cnt,
            "keyframe_count": len(self.article_keyframes),
        }

    def reload_workspace_from_disk(self, *, lock_anchors: bool = True) -> dict[str, Any]:
        """Re-read book, cast, anchors, storyboard, and histories from `self.out_dir`."""
        self._restore_persisted_book()
        self._restore_persisted_cast()
        if lock_anchors:
            with self.lock:
                for cid in self.anchor_rels:
                    self.custom_anchor_cids.add(cid)
        self._restore_persisted_storyboard()
        self._persist_cast()
        self._persist_storyboard()
        rendered_n = sum(1 for s in self.scenes if s.get("image_rel_path"))
        pending_n = max(0, len(self.scenes) - rendered_n)
        self.append_log(
            f"已重新载入工作区：{len(self.bible)} 名角色（{len(self.anchor_rels)} 组参考照）、"
            f"{len(self.scenes)} 幕分镜（已出图 {rendered_n} 张，待补画 {pending_n} 张）。"
        )
        return {
            "characters": len(self.bible),
            "locked_anchors": len(self.anchor_rels),
            "scenes": len(self.scenes),
            "rendered_scenes": rendered_n,
            "pending_scenes": pending_n,
            "has_book": self.book is not None,
        }

    def _get_chapter_total_beats(self, ch: ChapterChunk) -> int:
        cached = self._chapter_beat_counts.get(ch.index)
        if cached is not None:
            return cached
        n = len(subchunk_chapter_for_directing(ch, beat_max_chars=2400))
        self._chapter_beat_counts[ch.index] = n
        return n

    def _compute_remaining_extract_beats_unlocked(self) -> int:
        if not self.book or not self.last_extract_config:
            return 0
        target_indices = set(int(x) for x in (self.last_extract_config.get("chapter_indices") or []))
        if not target_indices:
            return 0
        rem = 0
        for ch in self.book.chapters:
            if ch.index in target_indices:
                total_b = self._get_chapter_total_beats(ch)
                done_b = int(self.completed_beats.get(ch.index, 0))
                if done_b < total_b:
                    rem += total_b - done_b
        return rem

    def _compute_next_continuation_unlocked(self) -> dict[str, Any]:
        """Determine the next continuation target:
        1) First unfinished chapter among already-started or selected chapters (resume current chapter),
        2) Otherwise automatically advance to the next chapter after the furthest completed chapter.
        """
        if not self.book or not self.book.chapters:
            return {"mode": "none"}

        chapters = self.book.chapters
        # 1. Resume any partially-completed chapter first (e.g. chapter 37 at 4/11 beats)
        for ch in chapters:
            done_b = int(self.completed_beats.get(ch.index, 0))
            total_b = self._get_chapter_total_beats(ch)
            if 0 < done_b < total_b:
                return {
                    "mode": "resume_chapter",
                    "chapter_index": ch.index,
                    "chapter_title": ch.title,
                    "done_beats": done_b,
                    "total_beats": total_b,
                    "remaining_beats": total_b - done_b,
                }

        # 2. Check if any chapter from last_extract_config still has 0 done beats
        cfg_indices = [int(x) for x in (self.last_extract_config.get("chapter_indices") or [])]
        if cfg_indices:
            cfg_set = set(cfg_indices)
            for ch in chapters:
                if ch.index in cfg_set:
                    done_b = int(self.completed_beats.get(ch.index, 0))
                    total_b = self._get_chapter_total_beats(ch)
                    if done_b < total_b:
                        return {
                            "mode": "resume_chapter",
                            "chapter_index": ch.index,
                            "chapter_title": ch.title,
                            "done_beats": done_b,
                            "total_beats": total_b,
                            "remaining_beats": total_b - done_b,
                        }

        # 3. All started/planned chapters are finished -> automatically advance to the next chapter
        touched_indices = [
            ci for ci, done_b in self.completed_beats.items() if done_b > 0
        ] + [
            int(s.get("chapter_index") or 0) for s in self.scenes if s.get("chapter_index")
        ]
        if touched_indices:
            last_idx = max(touched_indices)
            for ch in chapters:
                if ch.index > last_idx:
                    total_b = self._get_chapter_total_beats(ch)
                    return {
                        "mode": "next_chapter",
                        "chapter_index": ch.index,
                        "chapter_title": ch.title,
                        "done_beats": 0,
                        "total_beats": total_b,
                        "remaining_beats": total_b,
                    }
            return {"mode": "all_done"}

        # 4. Brand-new book with nothing started yet -> point at first selected or first chapter
        start_idx = self.selected_indices[0] if self.selected_indices else chapters[0].index
        ch = next((c for c in chapters if c.index == start_idx), chapters[0])
        total_b = self._get_chapter_total_beats(ch)
        return {
            "mode": "next_chapter",
            "chapter_index": ch.index,
            "chapter_title": ch.title,
            "done_beats": 0,
            "total_beats": total_b,
            "remaining_beats": total_b,
        }

    def import_project_zip(self, raw_zip: bytes) -> dict[str, Any]:
        """Restore characters, locked reference anchors, scenes, rendered images, and checkpoints from a project ZIP."""
        if not raw_zip:
            raise ValueError("ZIP 文件为空")
        out_root = self.out_dir.resolve()
        extracted_files = 0
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = info.filename.lstrip("/")
                if not rel or rel.startswith("__MACOSX") or "/." in rel:
                    continue
                # Strip single leading wrapper folder if user re-zipped an extracted directory
                parts = Path(rel).parts
                if len(parts) >= 2 and parts[0] not in {
                    "anchors",
                    "images",
                    "t2i",
                    "i2i",
                    "i2i_inputs",
                } and parts[1] in {
                    "anchors",
                    "images",
                    "t2i",
                    "i2i",
                    "i2i_inputs",
                    "bible.json",
                    "storyboard.json",
                    "illustrated_novel.html",
                    "_cast_cache.json",
                    "_storyboard_state.json",
                    "_book_cache.json",
                }:
                    rel = str(Path(*parts[1:]))

                target = (out_root / rel).resolve()
                if not str(target).startswith(str(out_root)):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info))
                extracted_files += 1

        # Re-hydrate merged book + cast (bible.json + _cast_cache.json) + storyboard (storyboard.json + _storyboard_state.json)
        self._restore_persisted_book()
        self._restore_persisted_cast()
        with self.lock:
            for cid in self.anchor_rels:
                self.custom_anchor_cids.add(cid)
        self._restore_persisted_storyboard()

        self._persist_cast()
        self._persist_storyboard()
        self.rebuild_html_and_meta()
        rendered_n = sum(1 for s in self.scenes if s.get("image_rel_path"))
        self.append_log(
            f"已导入历史项目 ZIP：恢复 {len(self.bible)} 名角色（{len(self.anchor_rels)} 名已锁参考脸）、"
            f"{len(self.scenes)} 幕分镜（含 {rendered_n} 张已生成插图），可直接续作！"
        )
        return {
            "extracted_files": extracted_files,
            "characters": len(self.bible),
            "locked_anchors": len(self.anchor_rels),
            "scenes": len(self.scenes),
            "rendered_scenes": rendered_n,
            "has_book": self.book is not None,
        }

    def save_anchor_bytes(
        self,
        cid: str,
        raw_bytes: bytes,
        *,
        locked: bool = True,
        append: bool = False,
    ) -> str:
        png_bytes = normalize_image_to_png(raw_bytes)
        with self.lock:
            existing = list(self.anchor_rels.get(cid) or [])
        if append and existing:
            if len(existing) >= MAX_CHAR_ANCHORS:
                raise ValueError(f"单个角色最多支持 {MAX_CHAR_ANCHORS} 张参考图，请先删除不需要的参考图")
            ts_ms = int(time.time() * 1000)
            rel = f"anchors/{cid}_{ts_ms}_{len(existing) + 1}.png"
        else:
            rel = f"anchors/{cid}.png"
        dest = self.out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(png_bytes)
        with self.lock:
            if append and existing:
                self.anchor_rels[cid] = [*existing, rel][:MAX_CHAR_ANCHORS]
            else:
                self.anchor_rels[cid] = [rel]
            self._sync_primary_anchor(cid)
            self.anchor_ver[cid] = int(time.time())
            if locked:
                self.custom_anchor_cids.add(cid)
        self._persist_cast()
        self.rebuild_html_and_meta()
        self.schedule_drive_sync(include_zip=False)
        return rel

    def upsert_character(
        self,
        *,
        cid: str = "",
        name: str = "",
        aliases: list[str] | None = None,
        appearance: str = "",
        current_outfit: str = "",
        image_bytes: bytes | None = None,
        images_bytes: list[bytes] | None = None,
        source_rel_path: str = "",
        append: bool = False,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        clean_cid = cid.strip().lower()
        clean_aliases = [a.strip() for a in (aliases or []) if a and a.strip()]

        with self.lock:
            if not clean_cid:
                if not clean_name:
                    raise ValueError("请填写角色名称")
                norm_target = clean_name.replace(" ", "").lower()
                matched = next(
                    (
                        existing_cid
                        for existing_cid, card in self.bible.items()
                        if card.name.replace(" ", "").lower() == norm_target
                    ),
                    "",
                )
                clean_cid = matched or make_character_id(clean_name, set(self.bible.keys()))
            if clean_cid in self.bible:
                prev = self.bible[clean_cid]
                merged_aliases = clean_aliases if aliases is not None else list(prev.aliases)
                self.bible[clean_cid] = CharacterCard(
                    id=clean_cid,
                    name=clean_name or prev.name,
                    appearance=appearance.strip() if appearance.strip() else prev.appearance,
                    current_outfit=current_outfit.strip() if current_outfit.strip() else prev.current_outfit,
                    aliases=merged_aliases,
                )
            else:
                self.bible[clean_cid] = CharacterCard(
                    id=clean_cid,
                    name=clean_name or clean_cid,
                    appearance=appearance.strip(),
                    current_outfit=current_outfit.strip(),
                    aliases=clean_aliases,
                )

        batch_bytes: list[bytes] = []
        if images_bytes:
            batch_bytes.extend([b for b in images_bytes if b])
        elif image_bytes is not None:
            batch_bytes.append(image_bytes)

        if source_rel_path and not batch_bytes:
            src = (self.out_dir / source_rel_path).resolve()
            if not str(src).startswith(str(self.out_dir.resolve())) or not src.is_file():
                raise ValueError("指定的源参考图片不存在")
            batch_bytes.append(src.read_bytes())

        if batch_bytes:
            first_append = append and bool(self.anchor_rels.get(clean_cid))
            for idx, raw_b in enumerate(batch_bytes[:MAX_CHAR_ANCHORS]):
                self.save_anchor_bytes(clean_cid, raw_b, locked=True, append=(first_append or idx > 0))
            total_now = len(self.anchor_rels.get(clean_cid) or [])
            self.append_log(
                f"已为角色《{self.bible[clean_cid].name}》({clean_cid}) 锁定自定义参考图（共 {total_now} 张，生图将直接锁脸）。"
            )
        else:
            self._persist_cast()
            self.rebuild_html_and_meta()
            self.append_log(f"已保存角色设定《{self.bible[clean_cid].name}》({clean_cid})。")

        with self.lock:
            d = self.bible[clean_cid].to_dict()
            ver = self.anchor_ver.get(clean_cid, 1)
            rels = list(self.anchor_rels.get(clean_cid) or [])
            if rels:
                d["anchor_url"] = f"/files/{rels[0]}?v={ver}"
            d["anchor_urls"] = [f"/files/{r}?v={ver}" for r in rels]
            d["anchor_rels"] = rels
            d["anchor_count"] = len(rels)
            d["anchor_locked"] = clean_cid in self.custom_anchor_cids
            return d

    def crop_anchor_to_headshot(self, cid: str) -> str:
        with self.lock:
            rels = list(self.anchor_rels.get(cid) or ([self.anchor_rel[cid]] if cid in self.anchor_rel else []))
        if not rels:
            raise ValueError("该角色尚未设置参考图")
        src = self.out_dir / rels[0]
        if not src.is_file():
            raise ValueError("参考图文件不存在")
        cropped_bytes = crop_headshot_png(src.read_bytes())
        ts_ms = int(time.time() * 1000)
        new_rel = f"anchors/{cid}_face_{ts_ms}.png"
        dest = self.out_dir / new_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(cropped_bytes)
        with self.lock:
            # Put cropped headshot as new primary [0], keep original photo(s) right behind it
            updated = [new_rel, *rels][:MAX_CHAR_ANCHORS]
            self.anchor_rels[cid] = updated
            self._sync_primary_anchor(cid)
            self.anchor_ver[cid] = int(time.time())
            self.custom_anchor_cids.add(cid)
        self._persist_cast()
        self.rebuild_html_and_meta()
        self.schedule_drive_sync(include_zip=False)
        self.append_log(f"已将角色 {cid} 主参考图裁成头肩特写（去除原衣服像素干扰，原图保留在候选条中）。")
        return new_rel

    def set_primary_anchor(self, cid: str, index: int) -> bool:
        with self.lock:
            rels = list(self.anchor_rels.get(cid) or [])
            if not (0 <= index < len(rels)):
                return False
            chosen = rels.pop(index)
            rels.insert(0, chosen)
            self.anchor_rels[cid] = rels
            self._sync_primary_anchor(cid)
            self.anchor_ver[cid] = int(time.time())
        self._persist_cast()
        self.rebuild_html_and_meta()
        self.schedule_drive_sync(include_zip=False)
        self.append_log(f"已切换角色 {cid} 的锁脸主参考图为第 {index + 1} 张。")
        return True

    def clear_anchor(self, cid: str, *, index: int | None = None) -> bool:
        with self.lock:
            rels = list(self.anchor_rels.get(cid) or [])
            if index is not None:
                if not (0 <= index < len(rels)):
                    return False
                rels.pop(index)
                if rels:
                    self.anchor_rels[cid] = rels
                    self._sync_primary_anchor(cid)
                    self.anchor_ver[cid] = int(time.time())
                else:
                    self.anchor_rels.pop(cid, None)
                    self.anchor_rel.pop(cid, None)
                    self.anchor_ver.pop(cid, None)
                    self.custom_anchor_cids.discard(cid)
                removed = True
            else:
                removed = bool(rels) or cid in self.anchor_rel or cid in self.custom_anchor_cids
                self.anchor_rels.pop(cid, None)
                self.anchor_rel.pop(cid, None)
                self.anchor_ver.pop(cid, None)
                self.custom_anchor_cids.discard(cid)
        if removed:
            self._persist_cast()
            self.rebuild_html_and_meta()
            self.schedule_drive_sync(include_zip=False)
            if index is not None:
                self.append_log(f"已移除角色 {cid} 的第 {index + 1} 张参考图。")
            else:
                self.append_log(f"已清除角色 {cid} 的自定义参考图（后续生图将自动生成定妆照）。")
        return removed

    def delete_character(self, cid: str) -> bool:
        with self.lock:
            existed = cid in self.bible
            self.bible.pop(cid, None)
            self.anchor_rels.pop(cid, None)
            self.anchor_rel.pop(cid, None)
            self.anchor_ver.pop(cid, None)
            self.custom_anchor_cids.discard(cid)
            for sc in self.scenes:
                sc["character_ids"] = [x for x in (sc.get("character_ids") or []) if x != cid]
        if existed:
            self._persist_cast()
            self.rebuild_html_and_meta()
            self.schedule_drive_sync(include_zip=False)
            self.append_log(f"已移除角色 {cid}。")
        return existed

    def append_log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 250:
                self.logs = self.logs[-250:]
            self.status_message = msg

    def set_stage(self, label: str, msg: str | None = None) -> None:
        with self.lock:
            self.stage_label = label
            if msg:
                self.status_message = msg

    def set_progress(self, current: float, total: float, eta_s: float | None = None) -> None:
        with self.lock:
            self.progress_current = max(0.0, float(current))
            self.progress_total = max(0.0, float(total))
            self.progress_eta_s = None if eta_s is None else max(0.0, float(eta_s))

    def clear_progress(self) -> None:
        with self.lock:
            self.progress_current = 0.0
            self.progress_total = 0.0
            self.progress_eta_s = None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            bible_out = {}
            for cid, card in self.bible.items():
                d = card.to_dict()
                ver = self.anchor_ver.get(cid, 1)
                rels = list(self.anchor_rels.get(cid) or ([self.anchor_rel[cid]] if cid in self.anchor_rel else []))
                if rels:
                    d["anchor_url"] = f"/files/{rels[0]}?v={ver}"
                d["anchor_urls"] = [f"/files/{r}?v={ver}" for r in rels]
                d["anchor_rels"] = rels
                d["anchor_count"] = len(rels)
                d["anchor_locked"] = cid in self.custom_anchor_cids
                bible_out[cid] = d

            pct = 0
            if self.progress_total > 0:
                pct = max(0, min(100, int(round((self.progress_current / self.progress_total) * 100))))

            rem_extract = self._compute_remaining_extract_beats_unlocked()
            rendered_cnt = sum(1 for s in self.scenes if s.get("image_rel_path"))
            pending_render_cnt = max(0, len(self.scenes) - rendered_cnt)

            ch_scene_counts: dict[int, int] = {}
            ch_rendered_counts: dict[int, int] = {}
            for sc in self.scenes:
                ci = int(sc.get("chapter_index") or 0)
                if ci:
                    ch_scene_counts[ci] = ch_scene_counts.get(ci, 0) + 1
                    if sc.get("image_rel_path"):
                        ch_rendered_counts[ci] = ch_rendered_counts.get(ci, 0) + 1

            chapters_out = []
            for c in (self.book.chapters if self.book else []):
                total_b = self._get_chapter_total_beats(c)
                chapters_out.append(
                    {
                        "index": c.index,
                        "title": c.title,
                        "char_count": len(c.text),
                        "total_beats": total_b,
                        "completed_beats": int(self.completed_beats.get(c.index, 0)),
                        "scene_count": ch_scene_counts.get(c.index, 0),
                        "rendered_count": ch_rendered_counts.get(c.index, 0),
                    }
                )

            return {
                "busy": self.busy,
                "gpu_name": f"{self.profile.gpu_name} ({self.profile.backend.upper()})",
                "vram_mb": int(self.profile.vram_mb),
                "stage_label": self.stage_label,
                "status_message": self.status_message,
                "last_error": self.last_error,
                "global_style": self.global_style,
                "selected_indices": list(self.selected_indices),
                "progress": {
                    "current": round(self.progress_current, 2),
                    "total": round(self.progress_total, 2),
                    "percent": pct,
                    "eta_seconds": None if self.progress_eta_s is None else int(round(self.progress_eta_s)),
                    "eta_text": format_eta(self.progress_eta_s),
                },
                "resume_info": {
                    "can_resume_extract": rem_extract > 0,
                    "remaining_extract_beats": rem_extract,
                    "rendered_count": rendered_cnt,
                    "pending_render_count": pending_render_cnt,
                    "completed_beats": {str(k): v for k, v in self.completed_beats.items()},
                    "last_extract_config": dict(self.last_extract_config),
                    "next_target": self._compute_next_continuation_unlocked(),
                },
                "drive_sync": {
                    "mounted": self._drive_mydrive_root() is not None,
                    "target_dir": str(self._drive_target_dir() or ""),
                    "synced_files": self.drive_synced_files,
                    "last_sync": self.drive_last_sync,
                    "last_error": self.drive_last_error,
                },
                "logs": list(self.logs[-80:]),
                "book_title": self.book.title if self.book else "",
                "book_format": self.book.format if self.book else "",
                "chapters": chapters_out,
                "bible": bible_out,
                "scenes": list(self.scenes),
                "t2i_history": list(self.t2i_history),
                "i2i_history": list(self.i2i_history),
                "video_history": list(self.video_history),
                "merged_videos": list(self.merged_videos),
                "article_director_shots": list(self.article_director_shots),
                "article_director_characters": list(self.article_director_characters),
                "article_director_locations": list(self.article_director_locations),
                "article_styled_anchors": list(self.article_styled_anchors),
                "article_location_plates": list(self.article_location_plates),
                "article_keyframes": list(self.article_keyframes),
                "article_storyboard_ready": bool(self.article_storyboard_ready),
                "article_storyboard_summary": {
                    "title": str((self.article_cinema_ctx or {}).get("clean_title") or ""),
                    "shot_count": len((self.article_cinema_ctx or {}).get("directed_shots") or self.article_director_shots),
                    "character_count": len(self.article_styled_anchors),
                    "location_count": len(self.article_location_plates),
                    "keyframe_count": len(self.article_keyframes),
                    "keyframe_size": (
                        f"{self.article_cinema_ctx['kf_w']}x{self.article_cinema_ctx['kf_h']}"
                        if (self.article_cinema_ctx or {}).get("kf_w") and (self.article_cinema_ctx or {}).get("kf_h")
                        else ""
                    ),
                },
                "article_cinema_resume_info": {
                    "can_resume": bool(
                        self.article_storyboard_ready
                        and len((self.article_cinema_ctx or {}).get("rendered_clip_rel_map") or {}) > 0
                    ),
                    "rendered_clips": len((self.article_cinema_ctx or {}).get("rendered_clip_rel_map") or {}),
                    "total_shots": len((self.article_cinema_ctx or {}).get("directed_shots") or self.article_director_shots),
                    "job_slug": str((self.article_cinema_ctx or {}).get("job_slug") or ""),
                    "rendered_shot_ids": sorted(list(((self.article_cinema_ctx or {}).get("rendered_clip_rel_map") or {}).keys())),
                },
                "available_images": self._list_available_images_unlocked(),
            }

    def _list_available_images_unlocked(self) -> list[dict[str, Any]]:
        """Collect all rendered images across storyboard scenes, anchors, T2I, I2I, and video last frames."""
        out: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _add(rel: str, url: str, label: str, kind: str, prompt: str = "") -> None:
            if not rel or rel in seen:
                return
            if not (self.out_dir / rel).is_file():
                return
            seen.add(rel)
            out.append(
                {
                    "rel_path": rel,
                    "url": url or f"/files/{rel}",
                    "label": label,
                    "kind": kind,
                    "prompt": prompt,
                }
            )

        for it in self.t2i_history:
            _add(str(it.get("rel_path") or ""), str(it.get("url") or ""), f"文生图 · {it.get('filename', '')}", "t2i", str(it.get("prompt") or ""))
        for it in self.i2i_history:
            _add(str(it.get("rel_path") or ""), str(it.get("url") or ""), f"图生图 · {it.get('filename', '')}", "i2i", str(it.get("prompt") or ""))
        for sc in reversed(self.scenes):
            rel = str(sc.get("image_rel_path") or "")
            if rel:
                _add(rel, str(sc.get("image_url") or ""), f"{sc.get('scene_id', '')} · {sc.get('chapter_title', '')}", "scene", str(sc.get("visual_prompt") or ""))
        for cid, card in self.bible.items():
            rels = self.anchor_rels.get(cid) or ([self.anchor_rel[cid]] if cid in self.anchor_rel else [])
            v = self.anchor_ver.get(cid, 1)
            for idx, rel in enumerate(rels, start=1):
                suffix = f" #{idx}" if len(rels) > 1 else ""
                _add(rel, f"/files/{rel}?v={v}", f"角色 · {card.name}{suffix}", "anchor", card.appearance)
        for it in self.video_history:
            last_rel = str(it.get("last_frame_rel_path") or "")
            if last_rel:
                _add(last_rel, str(it.get("last_frame_url") or ""), f"视频尾帧 · {it.get('filename', '')}", "video_last", str(it.get("prompt") or ""))
        return out[:200]

    def shutdown_comfy(self) -> None:
        if self.comfy_client is not None:
            self.append_log("正在关闭 ComfyUI 以腾空显存给 27B 导演模型...")
            self.comfy_client.shutdown()
            self.comfy_client = None
            time.sleep(2)

    def ensure_comfy_ready(self) -> ComfyLocalClient:
        ensure_aria2()
        setup_comfyui_and_image_weights(self.profile, comfy_dir=str(self.comfy_dir))
        if self.comfy_client is None or not self.comfy_client.alive():
            self.comfy_client = ComfyLocalClient(comfy_dir=str(self.comfy_dir), port=self.comfy_port)
            self.comfy_client.boot(self.profile.comfy_flags)
            self.comfy_client.verify_nodes(self.profile.backend)
        return self.comfy_client

    def _drive_mydrive_root(self) -> Path | None:
        env_root = os.environ.get("QWEN_DRIVE_ROOT", "").strip()
        cand = Path(env_root) if env_root else Path("/content/drive/MyDrive")
        return cand if cand.is_dir() else None

    def _drive_target_dir(self) -> Path | None:
        root = self._drive_mydrive_root()
        if root is None:
            return None
        raw_title = (self.book.title if self.book else "") or "default_studio"
        safe_title = re.sub(r'[\\/:*?"<>|\r\n]+', "_", raw_title).strip(" ._") or "default_studio"
        return root / "QwenImageStudio" / safe_title[:80]

    def restore_from_drive(self, folder_name: str = "") -> dict[str, Any]:
        """Restore persisted book, cast, locked anchors, storyboard, and already-uploaded images
        from Google Drive (`/content/drive/MyDrive/QwenImageStudio/<folder>`) so a fresh Colab VM
        can seamlessly resume and fill in ONLY missing images/chapters."""
        root = self._drive_mydrive_root()
        if root is None:
            raise RuntimeError("Google Drive 尚未挂载（请先执行 colab drivemount -s qwen-web）")
        studio_root = root / "QwenImageStudio"
        if not studio_root.is_dir():
            raise RuntimeError(f"云盘中未找到目录：{studio_root}")

        target: Path | None = None
        if folder_name:
            cand = studio_root / folder_name
            if cand.is_dir():
                target = cand
        if target is None:
            subdirs = [p for p in sorted(studio_root.iterdir()) if p.is_dir()]
            if not subdirs:
                raise RuntimeError(f"云盘目录为空：{studio_root}")
            # Pick the most recently modified book directory
            target = max(subdirs, key=lambda p: p.stat().st_mtime)

        restored_files = 0
        for src in sorted(target.rglob("*")):
            if not src.is_file() or src.name in ("project_pack.zip",) or src.name.endswith(".tmp"):
                continue
            rel = src.relative_to(target)
            if rel.parts and rel.parts[0] == "_thumbs":
                continue
            dst = self.out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                if dst.is_file() and dst.stat().st_size == src.stat().st_size:
                    continue
                shutil.copy2(src, dst)
                restored_files += 1
            except Exception:
                continue

        # Re-hydrate merged book, cast, locked anchors, and full storyboard from disk
        self._restore_persisted_book()
        self._restore_persisted_cast()
        with self.lock:
            for cid in self.anchor_rels:
                self.custom_anchor_cids.add(cid)
        self._restore_persisted_storyboard()

        self._persist_cast()
        self._persist_storyboard()
        self.rebuild_html_and_meta()
        rendered_n = sum(1 for s in self.scenes if s.get("image_rel_path"))
        pending_n = max(0, len(self.scenes) - rendered_n)
        self.append_log(
            f"已从 Google Drive 恢复项目《{target.name}》：角色 {len(self.bible)} 名、"
            f"分镜 {len(self.scenes)} 页（已有 {rendered_n} 张，待补画 {pending_n} 张）。"
        )
        return {
            "source_dir": str(target),
            "restored_files": restored_files,
            "characters": len(self.bible),
            "anchors": len(self.anchor_rels),
            "scenes": len(self.scenes),
            "rendered_scenes": rendered_n,
            "pending_scenes": pending_n,
            "has_book": self.book is not None,
        }

    def sync_to_drive(self, *, include_zip: bool = False, images_only: bool = False) -> dict[str, Any]:
        """Incrementally mirror generated images, HTML reader, metadata, and checkpoints to Google Drive.

        - When `images_only=True` (used mid-batch after each rendered frame), only copies new/updated
          image files without repeatedly overwriting mutable HTML/JSON files on DriveFS (which triggers
          Colab DriveFS `FAILED_PRECONDITION: Stream was written to` upload-queue stalls).
        - Full sync (`images_only=False`) mirrors HTML/JSON/checkpoints, prunes deleted files, and calls
          `os.sync()` so DriveFS flushes cleanly.
        """
        target_dir = self._drive_target_dir()
        if target_dir is None:
            return {"mounted": False, "copied": 0, "deleted": 0, "target_dir": ""}
        with self.drive_sync_lock:
            copied = 0
            deleted = 0
            total_files = 0
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                expected_rels: set[Path] = set()
                for src in sorted(self.out_dir.rglob("*")):
                    if not src.is_file() or src.name.endswith(".tmp"):
                        continue
                    rel = src.relative_to(self.out_dir)
                    if rel.parts and rel.parts[0] == "_thumbs":
                        continue
                    expected_rels.add(rel)
                    total_files += 1
                    if images_only and src.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                        continue
                    dst = target_dir / rel
                    try:
                        s_stat = src.stat()
                        if dst.is_file():
                            d_stat = dst.stat()
                            # DriveFS truncates/rewrites mtimes to whole seconds (or upload time);
                            # treat same-size immutable images or mtime within 2.5s as unchanged so
                            # we NEVER re-overwrite already-synced files and jam DriveFS uploads.
                            is_img = src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
                            if d_stat.st_size == s_stat.st_size and (
                                is_img or abs(d_stat.st_mtime - s_stat.st_mtime) <= 2.5
                            ):
                                continue
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dst)
                        copied += 1
                    except Exception:
                        continue

                if not images_only:
                    # Prune stale files on Drive that were removed/reset locally
                    for dst in sorted(target_dir.rglob("*")):
                        if not dst.is_file():
                            continue
                        rel = dst.relative_to(target_dir)
                        if rel.name == "project_pack.zip":
                            continue
                        if rel not in expected_rels:
                            try:
                                dst.unlink()
                                deleted += 1
                            except Exception:
                                pass

                if include_zip and total_files > 0:
                    zpath = target_dir / "project_pack.zip"
                    zpath.write_bytes(self.build_zip_bytes())
                    copied += 1

                if copied > 0 or deleted > 0:
                    try:
                        os.sync()
                    except Exception:
                        pass

                with self.lock:
                    self.drive_synced_files = total_files
                    self.drive_last_sync = time.strftime("%H:%M:%S")
                    self.drive_last_error = ""
                return {
                    "mounted": True,
                    "copied": copied,
                    "deleted": deleted,
                    "total_files": total_files,
                    "target_dir": str(target_dir),
                }
            except Exception as exc:
                with self.lock:
                    self.drive_last_error = str(exc)
                return {
                    "mounted": True,
                    "copied": copied,
                    "deleted": deleted,
                    "target_dir": str(target_dir),
                    "error": str(exc),
                }

    def schedule_drive_sync(self, *, include_zip: bool = False, images_only: bool = False) -> None:
        """Coalescing background sync so rapid updates never get dropped and never jam DriveFS."""
        if self._drive_mydrive_root() is None:
            return
        with self._drive_dirty_lock:
            self._drive_sync_dirty = True
            if include_zip:
                self._drive_sync_want_zip = True
            if not images_only:
                self._drive_sync_want_full = True
            if self._drive_sync_running:
                return
            self._drive_sync_running = True

        def _worker() -> None:
            try:
                while True:
                    with self._drive_dirty_lock:
                        if not self._drive_sync_dirty:
                            self._drive_sync_running = False
                            return
                        want_zip = self._drive_sync_want_zip
                        want_full = self._drive_sync_want_full
                        self._drive_sync_dirty = False
                        self._drive_sync_want_zip = False
                        self._drive_sync_want_full = False
                    self.sync_to_drive(include_zip=want_zip, images_only=(not want_full and not want_zip))
            finally:
                with self._drive_dirty_lock:
                    self._drive_sync_running = False

        threading.Thread(target=_worker, daemon=True).start()

    def rebuild_html_and_meta(self) -> None:
        if not self.book:
            return
        by_ch: dict[str, list[dict[str, Any]]] = {}
        for sc in self.scenes:
            by_ch.setdefault(sc["chapter_title"], []).append(sc)

        selected_set = set(self.selected_indices)
        chapters_data = []
        for ch in self.book.chapters:
            if ch.index in selected_set or ch.title in by_ch:
                chapters_data.append(
                    {
                        "index": ch.index,
                        "title": ch.title,
                        "text": ch.text,
                        "scenes": by_ch.get(ch.title, []),
                    }
                )

        (self.out_dir / "bible.json").write_text(
            json.dumps({k: v.to_dict() for k, v in self.bible.items()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (self.out_dir / "storyboard.json").write_text(
            json.dumps(
                {
                    "title": self.book.title,
                    "global_style": self.global_style,
                    "scenes": self.scenes,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        html_doc = render_illustrated_html(
            self.book.title,
            self.bible,
            chapters_data,
            anchor_rel_map=dict(self.anchor_rel),
        )
        (self.out_dir / "illustrated_novel.html").write_text(html_doc, encoding="utf-8")

    def run_extract_job(
        self,
        chapter_indices: list[int],
        scenes_per_chapter: int | None,
        style_hint: str,
        pacing: str = "auto",
        llm_tier: str = "auto",
        *,
        resume: bool = True,
    ) -> None:
        if not self.book:
            raise RuntimeError("请先上传书籍文件")
        idx_set = set(int(x) for x in chapter_indices)
        chosen: list[ChapterChunk] = [c for c in self.book.chapters if c.index in idx_set]
        if not chosen:
            raise RuntimeError("未勾选任何有效章节")

        self.selected_indices = sorted(idx_set)
        if style_hint:
            self.global_style = style_hint
        self.last_extract_config = {
            "chapter_indices": sorted(idx_set),
            "scenes_per_chapter": scenes_per_chapter,
            "style": self.global_style,
            "pacing": pacing,
            "llm_tier": llm_tier,
        }

        if not resume:
            with self.lock:
                kept_scenes: list[dict[str, Any]] = []
                for s in self.scenes:
                    if int(s.get("chapter_index") or 0) in idx_set:
                        rel = str(s.get("image_rel_path") or "")
                        if rel:
                            old_file = (self.out_dir / rel).resolve()
                            if str(old_file).startswith(str(self.out_dir.resolve())) and old_file.is_file():
                                old_file.unlink(missing_ok=True)
                    else:
                        kept_scenes.append(s)
                self.scenes = kept_scenes
                for ci in idx_set:
                    self.completed_beats.pop(ci, None)
            self._persist_storyboard()
            self.schedule_drive_sync(include_zip=False)

        chapter_beats = [subchunk_chapter_for_directing(ch, beat_max_chars=2400) for ch in chosen]
        pending_total = 0
        for ch, beats in zip(chosen, chapter_beats):
            done_for_ch = int(self.completed_beats.get(ch.index, 0)) if resume else 0
            pending_total += max(0, len(beats) - done_for_ch)

        if pending_total == 0:
            self._persist_storyboard()
            self.rebuild_html_and_meta()
            self.append_log("所选章节的分镜已全部拆解完成（如需重拆请点击「从头重拆」）。")
            return

        self.raise_if_cancelled()
        self.shutdown_comfy()
        # Clean up any orphaned llama-server on THIS lane's port only (safe for multi-lane H100)
        subprocess.run(["pkill", "-9", "-f", f"llama-server.*--port {self.llama_port}"], check=False)
        ensure_aria2()

        llm_url, llm_filename, llm_label = resolve_director_llm(llm_tier, vram_mb=self.profile.vram_mb)
        self.set_stage("准备导演模型", f"正在准备无审查 {llm_label}（待拆 {pending_total} 个片段，后台同步预下载生图模型）...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            bg_img = pool.submit(setup_comfyui_and_image_weights, self.profile, str(self.comfy_dir))

            server_bin, env = setup_llama_server(str(self.work_dir))
            llm_path = self.work_dir / "llm_models" / llm_filename
            download_file(llm_url, str(llm_path))
            self.raise_if_cancelled()

            port = self.llama_port
            base_url = f"http://127.0.0.1:{port}"
            log_name = "llama_server.log" if port == 8090 else f"llama_server_{port}.log"
            log_fh = open(self.work_dir / log_name, "w")
            self.append_log(f"正在启动无审查 {llm_label} GPU 推理服务...")
            proc = subprocess.Popen(
                build_llama_server_args(str(server_bin), str(llm_path), port, vram_mb=max(15360, self.profile.vram_mb)),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            self.active_llama_proc = proc
            try:
                t0 = time.time()
                ready = False
                while time.time() - t0 < 240:
                    self.raise_if_cancelled()
                    if proc.poll() is not None:
                        raise RuntimeError("llama-server 意外退出，请检查日志")
                    try:
                        with urllib.request.urlopen(f"{base_url}/health", timeout=3) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(2)
                if not ready:
                    raise RuntimeError("llama-server 启动超时")

                new_scenes: list[dict[str, Any]] = list(self.scenes)
                cumulative_remap: dict[str, str] = {}
                total_beats = max(1, pending_total)
                done_beats = 0
                beat_durations: list[float] = []
                self.set_progress(0, total_beats, eta_s=None)

                for pos, (ch, beats) in enumerate(zip(chosen, chapter_beats), start=1):
                    self.raise_if_cancelled()
                    already_done = int(self.completed_beats.get(ch.index, 0)) if resume else 0
                    if already_done >= len(beats):
                        self.append_log(f"跳过已拆完章节《{ch.title}》（共 {len(beats)} 段）")
                        continue
                    ch_scene_counter = sum(1 for s in new_scenes if int(s.get("chapter_index") or 0) == ch.index)
                    if already_done > 0:
                        self.append_log(f"断点续拆《{ch.title}》：从片段 {already_done + 1}/{len(beats)} 继续（已有 {ch_scene_counter} 页）")
                    # If manual target was given for the whole chapter, distribute across beats proportionally
                    per_beat_manual: list[int | None] = [None] * len(beats)
                    if pacing == "manual" and scenes_per_chapter and scenes_per_chapter > 0:
                        base_q, rem = divmod(scenes_per_chapter, len(beats))
                        per_beat_manual = [max(1, base_q + (1 if i < rem else 0)) for i in range(len(beats))]

                    for b_idx, beat in enumerate(beats, start=1):
                        if b_idx <= already_done:
                            continue
                        self.raise_if_cancelled()
                        beat_label = f"{b_idx}/{len(beats)}" if len(beats) > 1 else "全文"
                        stage_tag = f"拆镜 {done_beats + 1}/{total_beats}"
                        avg_beat = (sum(beat_durations) / len(beat_durations)) if beat_durations else None
                        base_eta = avg_beat * (total_beats - done_beats) if avg_beat is not None else None
                        self.set_progress(done_beats, total_beats, eta_s=base_eta)
                        self.set_stage(
                            stage_tag,
                            f"{llm_label}正在分析《{ch.title}》片段 {beat_label}（正在 Prefill 阅读上下文）...",
                        )
                        beat_cap = per_beat_manual[b_idx - 1]
                        messages = build_director_messages(
                            chapter=beat,
                            bible=self.bible,
                            global_style=self.global_style,
                            max_scenes=beat_cap,
                            pacing=pacing,
                        )
                        payload = {
                            "messages": messages,
                            "temperature": 0.35,
                            "max_tokens": 3072,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }

                        def _on_llm_progress(toks: int, elapsed_s: float, tps: float) -> None:
                            sub_frac = min(0.92, toks / 850.0)
                            eta_rem = None
                            if avg_beat is not None:
                                eta_rem = max(0.0, avg_beat - elapsed_s) + avg_beat * max(0, total_beats - done_beats - 1)
                            self.set_progress(done_beats + sub_frac, total_beats, eta_s=eta_rem)
                            eta_part = f" · 预计剩余 {format_eta(eta_rem)}" if eta_rem is not None else ""
                            self.set_stage(
                                stage_tag,
                                f"{llm_label}拆镜《{ch.title}》片段 {beat_label} · 已生成 {toks} tok ({tps:.1f} tok/s · {elapsed_s:.0f}s){eta_part}",
                            )

                        try:
                            raw_content, gen_tokens, beat_dt = stream_chat_completion(
                                base_url,
                                payload,
                                on_progress=_on_llm_progress,
                                cancel_check=self.raise_if_cancelled,
                                timeout=360,
                            )
                        except Exception:
                            self.raise_if_cancelled()
                            raise
                        self.raise_if_cancelled()
                        parsed = parse_director_response(raw_content)

                        raw_list = parsed["scenes"][:beat_cap] if (pacing == "manual" and beat_cap) else parsed["scenes"]
                        beat_added = 0
                        with self.lock:
                            if parsed["global_style"] and not self.global_style:
                                self.global_style = parsed["global_style"]
                            self.bible, beat_remap = merge_character_bible_with_remaps(self.bible, parsed["characters"])
                            cumulative_remap.update(beat_remap)
                            for raw_sc in raw_list:
                                vp = str(raw_sc.get("visual_prompt") or "").strip()
                                if not vp:
                                    continue
                                ch_scene_counter += 1
                                beat_added += 1
                                sid = f"ch{ch.index:03d}_p{ch_scene_counter:02d}"
                                resolved_cids: list[str] = []
                                for raw_x in raw_sc.get("character_ids") or []:
                                    raw_key = str(raw_x).strip().lower()
                                    mapped = cumulative_remap.get(raw_key, raw_key)
                                    if mapped in self.bible and mapped not in resolved_cids:
                                        resolved_cids.append(mapped)
                                new_scenes.append(
                                    {
                                        "scene_id": sid,
                                        "chapter_index": ch.index,
                                        "chapter_title": ch.title,
                                        "excerpt": str(raw_sc.get("excerpt") or ch.title).strip(),
                                        "character_ids": resolved_cids,
                                        "visual_prompt": vp,
                                        "image_rel_path": "",
                                        "image_url": "",
                                    }
                                )
                            self.scenes = list(new_scenes)
                            self.completed_beats[ch.index] = max(int(self.completed_beats.get(ch.index, 0)), b_idx)
                        self._persist_cast()
                        self._persist_storyboard()
                        done_beats += 1
                        beat_durations.append(beat_dt)
                        rem_eta = (sum(beat_durations) / len(beat_durations)) * max(0, total_beats - done_beats)
                        self.set_progress(done_beats, total_beats, eta_s=rem_eta)
                        self.append_log(
                            f"片段 {done_beats}/{total_beats}《{ch.title}》({beat_label}) 完成：+{beat_added} 页（{gen_tokens} tok，{beat_dt:.1f}s，{gen_tokens / max(0.1, beat_dt):.1f} tok/s）"
                        )
                    self.append_log(f"完成《{ch.title}》智能分镜：分配了 {ch_scene_counter} 页画面（总计 {len(new_scenes)} 页）")
            finally:
                self.active_llama_proc = None
                self._persist_cast()
                self._persist_storyboard()
                self.rebuild_html_and_meta()
                self.append_log(f"正在关闭 {llm_label} 以释放全部显存...")
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                log_fh.close()

            self.raise_if_cancelled()
            self.set_stage("同步生图模型", "正在确认生图模型权重就绪...")
            bg_img.result()

        self._persist_cast()
        self._persist_storyboard()
        self.rebuild_html_and_meta()
        self.schedule_drive_sync(include_zip=False)
        self.append_log(f"分镜拆解完毕：共提取 {len(self.bible)} 名角色、{len(self.scenes)} 幕画面。")

    def run_render_job(
        self,
        *,
        width: int,
        height: int,
        only_scene_id: str | None = None,
        only_char_id: str | None = None,
        skip_existing: bool = True,
        limit: int | None = None,
    ) -> None:
        self.set_stage("启动生图引擎", "正在加载 ComfyUI 与无审查 Qwen-Image-2.1...")
        client = self.ensure_comfy_ready()
        comfy_input = self.comfy_dir / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)

        # Select target scenes FIRST so preview `limit` only renders anchors needed for those scenes
        if only_char_id:
            target_scenes: list[dict[str, Any]] = []
        elif only_scene_id:
            target_scenes = [s for s in self.scenes if s["scene_id"] == only_scene_id]
        else:
            skipped = 0
            candidates: list[dict[str, Any]] = []
            for s in self.scenes:
                rel = str(s.get("image_rel_path") or "")
                already_ok = bool(rel and (self.out_dir / rel).is_file())
                if skip_existing and already_ok:
                    skipped += 1
                    continue
                candidates.append(s)
            if skipped > 0:
                self.append_log(f"断点续画：已跳过 {skipped} 张已生成分镜，待渲染 {len(candidates)} 张。")
            if limit is not None and limit > 0:
                target_scenes = candidates[: int(limit)]
                self.append_log(f"试看预览模式：本次先渲染前 {len(target_scenes)} 页未出图分镜以检验效果。")
            else:
                target_scenes = candidates

        # Determine which character anchors need rendering
        if only_char_id:
            target_cids = [only_char_id] if only_char_id in self.bible else []
        else:
            needed: list[str] = []
            for s in target_scenes:
                for cid in s.get("character_ids", []):
                    if cid in self.bible and cid not in needed:
                        needed.append(cid)
            target_cids = [cid for cid in needed if cid not in self.anchor_rel]

        if not only_char_id and not target_cids and not target_scenes:
            self.append_log("所有已拆解的分镜均已出图，无需重复渲染。")
            return

        # Log pre-locked custom reference anchors being honored directly
        if not only_char_id:
            for cid in sorted(self.custom_anchor_cids):
                rels = self.anchor_rels.get(cid) or ([self.anchor_rel[cid]] if cid in self.anchor_rel else [])
                if cid in self.bible and rels:
                    self.append_log(
                        f"沿用已锁定参考图锁脸：《{self.bible[cid].name}》({cid}，共 {len(rels)} 张参考图)，跳过重绘定妆照。"
                    )

        total_images = max(1, len(target_cids) + len(target_scenes))
        done_images = 0
        img_durations: list[float] = []
        self.set_progress(0, total_images, eta_s=None)

        for idx, cid in enumerate(target_cids, start=1):
            self.raise_if_cancelled()
            card = self.bible[cid]
            stage_tag = f"定妆照 {idx}/{len(target_cids)}"
            avg_img = (sum(img_durations) / len(img_durations)) if img_durations else None
            self.set_stage(stage_tag, f"正在生成角色定妆照：{card.name}...")
            prompt = build_anchor_portrait_prompt(card, self.global_style)
            rel = f"anchors/{cid}.png"
            dest = self.out_dir / rel
            seed = random.randint(1, 2_000_000_000)
            wf = build_t2i_workflow(
                prompt=prompt,
                width=1024,
                height=1024,
                seed=seed,
                backend=self.profile.backend,
                unet_name=self.profile.unet_filename,
                steps=8,
                cfg=1.0,
                filename_prefix=f"anchor_{cid}",
            )

            def _on_anchor_tick(elapsed_s: float) -> None:
                eta_rem = None
                sub_frac = 0.0
                if avg_img is not None:
                    sub_frac = min(0.92, elapsed_s / max(1.0, avg_img))
                    eta_rem = max(0.0, avg_img - elapsed_s) + avg_img * max(0, total_images - done_images - 1)
                self.set_progress(done_images + sub_frac, total_images, eta_s=eta_rem)
                eta_part = f" · 预计剩余 {format_eta(eta_rem)}" if eta_rem is not None else ""
                self.set_stage(stage_tag, f"正在生成角色定妆照：{card.name}（已耗时 {elapsed_s:.0f}s{eta_part}）")

            dt = client.render_to_path(wf, dest, on_tick=_on_anchor_tick, cancel_check=self.raise_if_cancelled)
            done_images += 1
            img_durations.append(dt)
            rem_eta = (sum(img_durations) / len(img_durations)) * max(0, total_images - done_images)
            self.set_progress(done_images, total_images, eta_s=rem_eta)
            shutil.copy2(dest, comfy_input / f"anchor_{cid}.png")
            with self.lock:
                self.anchor_rels[cid] = [rel]
                self._sync_primary_anchor(cid)
                self.anchor_ver[cid] = int(time.time())
                self.custom_anchor_cids.discard(cid)
            self._persist_cast()
            self.schedule_drive_sync(include_zip=False)
            self.append_log(f"角色定妆照《{card.name}》生成完成（{dt:.1f}s）")

        if only_char_id:
            self.rebuild_html_and_meta()
            return

        # Ensure all existing character anchors (including multi-angle reference photos) are synced into ComfyUI/input
        anchor_comfy_map: dict[str, list[str]] = {}
        all_cids = sorted(set(self.anchor_rels.keys()) | set(self.anchor_rel.keys()))
        for cid in all_cids:
            rels = list(self.anchor_rels.get(cid) or ([self.anchor_rel[cid]] if cid in self.anchor_rel else []))
            synced: list[str] = []
            for r_idx, rel in enumerate(rels, start=1):
                src = self.out_dir / rel
                if src.exists():
                    cname = f"anchor_{cid}.png" if r_idx == 1 else f"anchor_{cid}_{r_idx}.png"
                    shutil.copy2(src, comfy_input / cname)
                    synced.append(cname)
            if synced:
                anchor_comfy_map[cid] = synced

        for idx, sc in enumerate(target_scenes, start=1):
            self.raise_if_cancelled()
            sid = sc["scene_id"]
            stage_tag = f"生图 {idx}/{len(target_scenes)}"
            avg_img = (sum(img_durations) / len(img_durations)) if img_durations else None
            self.set_stage(stage_tag, f"正在锁脸渲染分镜 {sid} ({idx}/{len(target_scenes)})...")
            spec = SceneSpec(
                scene_id=sid,
                chapter_title=sc["chapter_title"],
                excerpt=sc["excerpt"],
                character_ids=sc.get("character_ids", []),
                visual_prompt=sc["visual_prompt"],
            )
            compiled_prompt, ref_imgs = compile_anchored_scene_prompt(
                scene=spec,
                bible=self.bible,
                anchor_files=anchor_comfy_map,
                global_style=self.global_style,
                max_refs=MAX_SCENE_REFS,
                locked_cids=set(self.custom_anchor_cids),
            )
            rel_img = f"images/{sid}.png"
            dest_img = self.out_dir / rel_img
            wf = build_anchored_workflow(
                prompt=compiled_prompt,
                reference_images=ref_imgs,
                width=width,
                height=height,
                seed=random.randint(1, 2_000_000_000),
                backend=self.profile.backend,
                unet_name=self.profile.unet_filename,
                steps=8,
                cfg=1.0,
                filename_prefix=sid,
            )

            def _on_scene_tick(elapsed_s: float) -> None:
                eta_rem = None
                sub_frac = 0.0
                if avg_img is not None:
                    sub_frac = min(0.92, elapsed_s / max(1.0, avg_img))
                    eta_rem = max(0.0, avg_img - elapsed_s) + avg_img * max(0, total_images - done_images - 1)
                self.set_progress(done_images + sub_frac, total_images, eta_s=eta_rem)
                eta_part = f" · 预计剩余 {format_eta(eta_rem)}" if eta_rem is not None else ""
                self.set_stage(stage_tag, f"正在锁脸渲染分镜 {sid} ({idx}/{len(target_scenes)} · 已耗时 {elapsed_s:.0f}s{eta_part})")

            dt = client.render_to_path(wf, dest_img, on_tick=_on_scene_tick, cancel_check=self.raise_if_cancelled)
            done_images += 1
            img_durations.append(dt)
            rem_eta = (sum(img_durations) / len(img_durations)) * max(0, total_images - done_images)
            self.set_progress(done_images, total_images, eta_s=rem_eta)
            ver = int(time.time())
            with self.lock:
                sc["image_rel_path"] = rel_img
                sc["image_url"] = f"/files/{rel_img}?v={ver}"
            self._persist_storyboard()
            self.rebuild_html_and_meta()
            self.schedule_drive_sync(include_zip=False, images_only=True)
            self.append_log(f"分镜 {sid} 渲染完成（{dt:.1f}s）")
        if target_scenes:
            self.schedule_drive_sync(include_zip=True, images_only=False)

    def run_t2i_job(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        quality_mode: str,
        count: int,
        seed: int,
    ) -> None:
        self.set_stage("文生图中", "正在使用无审查 Qwen-Image-2.1 执行文生图...")
        client = self.ensure_comfy_ready()
        use_turbo = quality_mode != "hq28"
        steps = 8 if use_turbo else 28
        cfg = 1.0 if use_turbo else 5.0
        lora_name = DEFAULT_LORA_NAME if use_turbo else None
        neg = negative_prompt if negative_prompt else ("" if use_turbo else " ")
        batch_n = max(1, min(4, count))
        base_seed = random.randint(1, 2_000_000_000) if seed < 0 else seed

        self.set_progress(0, batch_n, eta_s=None)
        for i in range(batch_n):
            self.raise_if_cancelled()
            cur_seed = base_seed + i
            ts = int(time.time() * 1000)
            fname = f"t2i_{ts}_{i + 1}.png"
            rel = f"t2i/{fname}"
            dest = self.out_dir / rel
            stage_tag = f"文生图 {i + 1}/{batch_n}"
            self.set_stage(stage_tag, f"正在渲染文生图 ({i + 1}/{batch_n}，seed={cur_seed})...")
            wf = build_t2i_workflow(
                prompt=prompt,
                negative_prompt=neg,
                width=width,
                height=height,
                seed=cur_seed,
                backend=self.profile.backend,
                unet_name=self.profile.unet_filename,
                lora_name=lora_name,
                steps=steps,
                cfg=cfg,
                filename_prefix=f"t2i_{ts}_{i + 1}",
            )
            dt = client.render_to_path(
                wf,
                dest,
                on_tick=lambda el, _st=stage_tag, _idx=i + 1, _n=batch_n, _sd=cur_seed: self.set_stage(
                    _st, f"正在渲染文生图 ({_idx}/{_n}，seed={_sd} · 已耗时 {el:.0f}s)"
                ),
                cancel_check=self.raise_if_cancelled,
            )
            self.set_progress(i + 1, batch_n, eta_s=dt * (batch_n - i - 1))
            with self.lock:
                self.t2i_history.insert(
                    0,
                    {
                        "filename": fname,
                        "prompt": prompt,
                        "width": width,
                        "height": height,
                        "steps": steps,
                        "seed": cur_seed,
                        "url": f"/files/{rel}?v={ts}",
                        "rel_path": rel,
                        "elapsed_sec": round(dt, 2),
                    },
                )
            self._persist_storyboard()
            self.schedule_drive_sync(include_zip=False)
            self.append_log(f"文生图 {i + 1}/{batch_n} 完成（{dt:.1f}s，seed={cur_seed}）")

    def run_i2i_job(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        i2i_mode: str,
        denoise: float,
        quality_mode: str,
        seed: int,
        refs_b64: list[str],
        source_rel_paths: list[str],
        ordered_refs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.set_stage("图生图中", "正在使用无审查 Qwen-Image-2.1 执行多参考图图生图...")
        client = self.ensure_comfy_ready()
        comfy_input = self.comfy_dir / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)

        ts = int(time.time() * 1000)
        ref_comfy_names: list[str] = []
        ref_preview_urls: list[str] = []

        def _add_server_ref(rel_src: str) -> None:
            if len(ref_comfy_names) >= MAX_I2I_REFS or not rel_src:
                return
            src_file = (self.out_dir / rel_src).resolve()
            if src_file.is_file() and str(src_file).startswith(str(self.out_dir.resolve())):
                idx = len(ref_comfy_names) + 1
                rname = f"i2i_ref_{ts}_{idx}.png"
                shutil.copy2(src_file, comfy_input / rname)
                ref_comfy_names.append(rname)
                ref_preview_urls.append(f"/files/{rel_src}?v={ts}")

        def _add_b64_ref(b64_str: str) -> None:
            if len(ref_comfy_names) >= MAX_I2I_REFS or not b64_str:
                return
            clean = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
            raw_bytes = normalize_image_to_png(base64.b64decode(clean))
            idx = len(ref_comfy_names) + 1
            rname = f"i2i_ref_{ts}_{idx}.png"
            (comfy_input / rname).write_bytes(raw_bytes)
            saved_rel = f"i2i_inputs/{rname}"
            saved_dest = self.out_dir / saved_rel
            saved_dest.parent.mkdir(parents=True, exist_ok=True)
            saved_dest.write_bytes(raw_bytes)
            ref_comfy_names.append(rname)
            ref_preview_urls.append(f"/files/{saved_rel}?v={ts}")

        if ordered_refs:
            for item in ordered_refs[:MAX_I2I_REFS]:
                kind = str(item.get("type") or "").strip().lower()
                if kind == "server":
                    _add_server_ref(str(item.get("rel_path") or ""))
                elif kind == "b64":
                    _add_b64_ref(str(item.get("data") or ""))
        else:
            for rel_src in source_rel_paths[:MAX_I2I_REFS]:
                _add_server_ref(rel_src)
            for b64 in refs_b64:
                if len(ref_comfy_names) >= MAX_I2I_REFS:
                    break
                _add_b64_ref(b64)

        if not ref_comfy_names:
            raise RuntimeError("图生图至少需要上传或选定 1 张输入参考图")

        use_turbo = quality_mode != "hq28"
        steps = 8 if use_turbo else 28
        cfg = 1.0 if use_turbo else 5.0
        lora_name = DEFAULT_LORA_NAME if use_turbo else None
        neg = negative_prompt if negative_prompt else ("" if use_turbo else " ")
        actual_seed = random.randint(1, 2_000_000_000) if seed < 0 else seed

        fname = f"i2i_{ts}.png"
        rel = f"i2i/{fname}"
        dest = self.out_dir / rel
        wf = build_img2img_workflow(
            prompt=prompt,
            negative_prompt=neg,
            reference_images=ref_comfy_names,
            width=width,
            height=height,
            denoise=denoise,
            i2i_mode=i2i_mode,
            seed=actual_seed,
            backend=self.profile.backend,
            unet_name=self.profile.unet_filename,
            lora_name=lora_name,
            steps=steps,
            cfg=cfg,
            filename_prefix=f"i2i_{ts}",
        )
        self.set_progress(0, 1, eta_s=None)
        dt = client.render_to_path(
            wf,
            dest,
            on_tick=lambda el: self.set_stage("图生图中", f"正在渲染图生图（模式={i2i_mode} · 已耗时 {el:.0f}s）..."),
            cancel_check=self.raise_if_cancelled,
        )
        self.set_progress(1, 1, eta_s=0)
        with self.lock:
            self.i2i_history.insert(
                0,
                {
                    "filename": fname,
                    "prompt": prompt,
                    "i2i_mode": i2i_mode,
                    "denoise": denoise,
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "seed": actual_seed,
                    "ref_urls": ref_preview_urls,
                    "url": f"/files/{rel}?v={ts}",
                    "rel_path": rel,
                    "elapsed_sec": round(dt, 2),
                },
            )
        self._persist_storyboard()
        self.schedule_drive_sync(include_zip=False)
        self.append_log(f"图生图完成（{dt:.1f}s，模式={i2i_mode}，seed={actual_seed}）")

    def list_video_loras(self) -> list[str]:
        """List user-installed custom LoRA safetensors files (excluding built-in turbo LoRAs)."""
        lora_dir = self.comfy_dir / "models" / "loras"
        if not lora_dir.is_dir():
            return []
        builtin = {DEFAULT_LORA_NAME, H3_VIDEO_LORA_4STEP, H3_VIDEO_LORA_8STEP, H3_REF2VA_LORA_4STEP}
        return sorted(
            p.name
            for p in lora_dir.glob("*.safetensors")
            if p.is_file() and p.name not in builtin
        )

    def ensure_h3_video_ready(
        self,
        *,
        steps: int = 8,
        extra_lora_url: str = "",
        video_engine: str = "fl2va",
        need_motion_context: bool = False,
        cinema_full: bool = False,
    ) -> tuple[ComfyLocalClient, str | None]:
        """Lazy-install MiniMax-H3 audio-video weights (FL2VA or Ref2VA) + Motion Context + cond-cache nodes."""
        engine = "ref2va" if (video_engine or "").strip().lower() == "ref2va" else "fl2va"
        h3_profile = select_h3_video_profile(
            self.profile.gpu_name,
            self.profile.vram_mb,
            variant=engine,
            cinema_full=cinema_full,
        )
        mode_tag = f"{engine.upper()} FULL-CINEMA" if (cinema_full and not h3_profile.two_phase and engine == "fl2va") else engine.upper()
        self.set_stage("准备 H3 视频模型", f"正在检查 / 懒下载 MiniMax-H3 ({mode_tag}) 有声视频权重（首次约 1–2 分钟，后续复用缓存）...")
        ensure_aria2()
        if not (self.comfy_dir / "main.py").exists():
            self.set_stage("安装 ComfyUI", "正在克隆 ComfyUI 并安装视频依赖（跳过重复下载 Qwen-Image 权重）...")
            ensure_comfyui_installed(str(self.comfy_dir))
        ensure_h3_cond_cache_node(str(self.comfy_dir))
        ensure_h3_motion_context_installed(str(self.comfy_dir))

        def _on_dl(done_n: int, total_n: int, fname: str) -> None:
            self.set_progress(done_n, max(1, total_n), eta_s=None)
            if fname != "done":
                self.set_stage("下载 H3 视频权重", f"正在下载 / 校验 ({done_n + 1}/{total_n})：{fname} ...")

        setup_h3_video_weights(h3_profile, comfy_dir=str(self.comfy_dir), steps=steps, on_progress=_on_dl)

        downloaded_lora: str | None = None
        clean_url = (extra_lora_url or "").strip()
        if clean_url:
            if not re.match(r"^https?://", clean_url, flags=re.IGNORECASE):
                raise RuntimeError("自定义 LoRA 链接必须以 http:// 或 https:// 开头")
            raw_name = urllib.parse.unquote(urllib.parse.urlparse(clean_url).path.rsplit("/", 1)[-1])
            safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name).strip("._") or f"custom_h3_{int(time.time())}.safetensors"
            if not safe_name.endswith(".safetensors"):
                safe_name += ".safetensors"
            lora_dest = self.comfy_dir / "models" / "loras" / safe_name
            self.set_stage("下载自定义 LoRA", f"正在拉取社区 LoRA：{safe_name} ...")
            download_file(clean_url, str(lora_dest))
            downloaded_lora = safe_name

        if self.comfy_client is None or not self.comfy_client.alive():
            self.comfy_client = ComfyLocalClient(comfy_dir=str(self.comfy_dir), port=self.comfy_port)
            self.comfy_client.boot(self.profile.comfy_flags)

        needs_reboot = (h3_profile.two_phase and not self.comfy_client.has_node("SaveH3AVCondLatent")) or (
            need_motion_context and not self.comfy_client.has_node("MiniMaxH3MotionContext")
        )
        if needs_reboot:
            self.append_log("正在热重启 ComfyUI 以载入 H3 缓存与 Motion Context 节点...")
            self.comfy_client.shutdown()
            self.comfy_client = ComfyLocalClient(comfy_dir=str(self.comfy_dir), port=self.comfy_port)
            self.comfy_client.boot(self.profile.comfy_flags)

        req_node = "MiniMaxH3ReferenceToVideo" if engine == "ref2va" else "MiniMaxH3ImageToVideo"
        if not self.comfy_client.has_node(req_node):
            raise RuntimeError(f"当前 ComfyUI 版本缺少 {req_node} 节点，请更新 ComfyUI 后重试。")
        if need_motion_context and not self.comfy_client.has_node("MiniMaxH3MotionContext"):
            raise RuntimeError("ComfyUI-H3-Motion-Context 节点未成功加载，请检查日志。")
        return self.comfy_client, downloaded_lora

    @staticmethod
    def _extract_video_last_frame(mp4_path: Path, dst_png: Path) -> bool:
        """Best-effort extract last frame from generated MP4 so user can chain next clip seamlessly."""
        try:
            import av  # type: ignore

            last_img = None
            with av.open(str(mp4_path)) as container:
                for frame in container.decode(video=0):
                    last_img = frame.to_image()
            if last_img is not None:
                dst_png.parent.mkdir(parents=True, exist_ok=True)
                last_img.save(dst_png, format="PNG")
                return True
        except Exception:
            pass
        if shutil.which("ffmpeg"):
            dst_png.parent.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(
                ["ffmpeg", "-y", "-sseof", "-0.1", "-i", str(mp4_path), "-frames:v", "1", str(dst_png)],
                capture_output=True,
                check=False,
            )
            return r.returncode == 0 and dst_png.is_file() and dst_png.stat().st_size > 0
        return False

    def _compile_ref2va_scene_prompt_and_refs(
        self,
        scene: dict[str, Any],
        prompt_suffix: str = "",
    ) -> tuple[str, list[str]]:
        """Bind a storyboard scene's characters to their locked anchor PNGs and compile `<Picture i>` tags."""
        raw = str(scene.get("visual_prompt") or scene.get("excerpt") or "").strip()
        ordered_cids: list[str] = []
        for cid in scene.get("character_ids") or []:
            c = str(cid).strip()
            if c and c not in ordered_cids:
                ordered_cids.append(c)
        for m in re.finditer(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}", raw):
            c = m.group(1).strip()
            if c and c not in ordered_cids:
                ordered_cids.append(c)

        cid_to_pic: dict[str, int] = {}
        ref_rel_paths: list[str] = []
        for cid in ordered_cids:
            if len(ref_rel_paths) >= MAX_H3_REF_IMAGES:
                break
            cands = list(self.anchor_rels.get(cid) or [])
            if not cands and cid in self.anchor_rel:
                cands = [self.anchor_rel[cid]]
            if not cands and (self.out_dir / f"anchors/{cid}.png").is_file():
                cands = [f"anchors/{cid}.png"]
            valid = next((r for r in cands if (self.out_dir / r).is_file() and (self.out_dir / r).stat().st_size > 0), "")
            if valid:
                ref_rel_paths.append(valid)
                cid_to_pic[cid] = len(ref_rel_paths)

        used_pics: set[int] = set()

        def _repl(m: re.Match[str]) -> str:
            cid = m.group(1).strip()
            if cid in cid_to_pic:
                pic_i = cid_to_pic[cid]
                used_pics.add(pic_i)
                return f"<Picture {pic_i}>"
            card = self.bible.get(cid)
            return card.name if (card and card.name) else cid

        compiled = re.sub(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}", _repl, raw).strip()
        # Mention any bound character anchors that weren't referenced via {{cid}} tokens
        unmentioned = []
        for cid, pic_i in cid_to_pic.items():
            if pic_i not in used_pics:
                card = self.bible.get(cid)
                nm = card.name if (card and card.name) else cid
                unmentioned.append(f"<Picture {pic_i}> ({nm})")
        if unmentioned:
            prefix = "Characters: " + ", ".join(unmentioned) + ". "
            compiled = prefix + compiled

        suf = (prompt_suffix or "").strip()
        if suf:
            compiled = f"{compiled}. {suf}" if compiled else suf
        return compiled or "Smooth cinematic motion, natural ambient sound.", ref_rel_paths

    def direct_single_video_prompt(
        self,
        *,
        prompt: str,
        char_groups: list[dict[str, Any]],
        duration_sec: float = 5.0,
        width: int = 640,
        height: int = 832,
        llm_tier: str = "fast9b",
        shot_mode: str = "auto",
    ) -> dict[str, Any]:
        """Run the local uncensored abliterated Qwen LLM via `llama-server` to expand and split a
        short prompt OR arbitrarily long story into `1..N` coherent shots (each with a pure `t=0`
        `keyframe_prompt` and a continuous `0->Ts` `video_prompt`)."""
        clean_src = (prompt or "").strip()
        if not clean_src:
            raise RuntimeError("提示词为空，无法进行 AI 导演扩充拆分")

        mode = (shot_mode or "auto").strip().lower()
        chunks = [clean_src] if mode == "single" else split_script_into_director_chunks(clean_src, max_chunk_chars=1100)

        self.raise_if_cancelled()
        # Keep idle ComfyUI alive on >=20GB GPUs (just unload cached models to ~430MB VRAM) to avoid
        # 18s ComfyUI cold-restart latency; shut down ComfyUI only on tight-VRAM (<20GB) GPUs.
        if 0 < self.profile.vram_mb < 20000:
            self.shutdown_comfy()
            subprocess.run(["pkill", "-9", "-f", "main.py --listen"], check=False)
        else:
            with self.lock:
                existing_comfy = self.comfy_client
            if existing_comfy is not None and getattr(existing_comfy, "free_models", None):
                try:
                    existing_comfy.free_models()
                except Exception:
                    pass

        # Reuse 27B GGUF immediately if it is already cached on disk and 9B is not yet downloaded
        llm_dir = self.work_dir / "llm_models"
        fast_cached = (llm_dir / FAST_LLM_FILENAME).is_file() and (llm_dir / FAST_LLM_FILENAME).stat().st_size > 100_000_000
        big_cached = (llm_dir / DEFAULT_LLM_FILENAME).is_file() and (llm_dir / DEFAULT_LLM_FILENAME).stat().st_size > 100_000_000
        eff_tier = "flagship27b" if (llm_tier == "fast9b" and not fast_cached and big_cached and self.profile.vram_mb >= 20000) else llm_tier
        llm_url, llm_filename, llm_label = resolve_director_llm(eff_tier, vram_mb=self.profile.vram_mb)

        port = self.llama_port
        base_url = f"http://127.0.0.1:{port}"
        keep_warm_on_80gb = bool(self.profile.vram_mb >= 70000 and llm_filename == FAST_LLM_FILENAME)

        warm_proc = self.active_llama_proc
        is_warm_ready = False
        if warm_proc is not None and warm_proc.poll() is None and getattr(self, "_active_llama_model", "") == llm_filename:
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                    is_warm_ready = r.status == 200
            except Exception:
                is_warm_ready = False

        log_fh = None
        proc = warm_proc
        if not is_warm_ready:
            subprocess.run(["pkill", "-9", "-f", f"llama-server.*--port {port}"], check=False)
            ensure_aria2()
            self.set_stage("无审查导演扩充拆分", f"正在启动无审查 {llm_label}，拆解多幕镜头与动态声效剧本...")
            server_bin, env = setup_llama_server(str(self.work_dir))
            llm_path = llm_dir / llm_filename
            download_file(llm_url, str(llm_path))
            self.raise_if_cancelled()

            log_fh = open(self.work_dir / f"llama_single_director_{port}.log", "w")
            proc = subprocess.Popen(
                build_llama_server_args(
                    str(server_bin),
                    str(llm_path),
                    port,
                    vram_mb=max(15360, self.profile.vram_mb),
                    ctx_size=8192,
                ),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            self.active_llama_proc = proc
            self._active_llama_model = llm_filename

        succeeded = False
        try:
            if not is_warm_ready:
                t0 = time.time()
                ready = False
                while time.time() - t0 < 180:
                    self.raise_if_cancelled()
                    if proc is not None and proc.poll() is not None:
                        raise RuntimeError("无审查导演 LLM 意外退出，请检查日志")
                    try:
                        with urllib.request.urlopen(f"{base_url}/health", timeout=3) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(1.0)
                if not ready:
                    raise RuntimeError("等待无审查导演 LLM 启动超时")

            all_shots: list[dict[str, Any]] = []
            merged_chars: dict[str, dict[str, str]] = {}
            movie_title = ""
            prev_summary = ""
            t_all = time.time()

            for ci, chunk_txt in enumerate(chunks, start=1):
                self.raise_if_cancelled()
                msgs = build_single_video_director_messages(
                    raw_prompt=chunk_txt,
                    char_groups=char_groups,
                    duration_sec=duration_sec,
                    width=width,
                    height=height,
                    shot_mode=mode,
                    prev_shot_summary=prev_summary,
                    known_characters=list(merged_chars.values()) or None,
                )
                payload = {
                    "messages": msgs,
                    "temperature": 0.35,
                    "max_tokens": 2560,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                chunk_plan: dict[str, Any] | None = None
                last_err: Exception | None = None
                for attempt in range(2):
                    try:
                        chunk_tag = f" ({ci}/{len(chunks)})" if len(chunks) > 1 else ""
                        self.set_stage(
                            f"无审查导演扩充拆分{chunk_tag}",
                            f"正在用 {llm_label} 扩充拆解剧情{chunk_tag}（已产出 {len(all_shots)} 镜）...",
                        )
                        raw_out, _toks, _el = stream_chat_completion(
                            base_url,
                            payload,
                            cancel_check=self.raise_if_cancelled,
                            timeout=180,
                        )
                        chunk_plan = parse_single_video_director_plan(
                            raw_out,
                            num_chars=len(char_groups),
                            default_duration_sec=duration_sec,
                        )
                        break
                    except Exception as exc:
                        last_err = exc
                        self.append_log(f"导演拆镜第 {ci} 段第 {attempt + 1} 次解析重试：{exc}")

                if chunk_plan is None:
                    if len(chunks) == 1:
                        raise RuntimeError(f"导演拆分解析失败：{last_err}")
                    norm_fb, _ = normalize_single_shot_char_tokens(chunk_txt, char_groups)
                    chunk_plan = {
                        "title": "",
                        "characters": [],
                        "shots": [
                            {
                                "shot_size": "MS",
                                "duration_sec": duration_sec,
                                "same_scene_as_prev": len(all_shots) > 0,
                                "excerpt": chunk_txt[:24],
                                "blocking": "",
                                "keyframe_prompt": distill_opening_keyframe_script(norm_fb, num_chars=len(char_groups)),
                                "video_prompt": norm_fb,
                            }
                        ],
                    }

                if not movie_title and chunk_plan.get("title"):
                    movie_title = str(chunk_plan["title"])
                for ch_it in chunk_plan.get("characters") or []:
                    cid = ch_it["id"]
                    if cid not in merged_chars or (ch_it.get("role_noun") and not merged_chars[cid].get("role_noun")):
                        merged_chars[cid] = dict(ch_it)

                chunk_shots = list(chunk_plan.get("shots") or [])
                if mode == "single":
                    chunk_shots = chunk_shots[:1]
                for s_i, sh_item in enumerate(chunk_shots):
                    sh_copy = dict(sh_item)
                    if len(all_shots) == 0:
                        sh_copy["same_scene_as_prev"] = False
                    all_shots.append(sh_copy)
                    prev_summary = f"{sh_copy.get('excerpt') or ''} | {sh_copy['keyframe_prompt'][:100]}"

            first_sh = all_shots[0]
            total_el = time.time() - t_all
            self.append_log(
                f"无审查导演拆分完成 ({total_el:.1f}s · 共 {len(all_shots)} 镜) | 第1镜首帧(t=0): {first_sh['keyframe_prompt'][:80]}..."
            )
            succeeded = True
            return {
                "title": movie_title,
                "characters": list(merged_chars.values()),
                "shots": all_shots,
                "shot_size": first_sh["shot_size"],
                "blocking": first_sh["blocking"],
                "keyframe_prompt": first_sh["keyframe_prompt"],
                "video_prompt": first_sh["video_prompt"],
            }
        finally:
            if not (succeeded and keep_warm_on_80gb):
                self.active_llama_proc = None
                self._active_llama_model = ""
                if proc is not None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=6)
                    except Exception:
                        proc.kill()
                subprocess.run(["pkill", "-9", "-f", f"llama-server.*--port {port}"], check=False)
                if log_fh is not None:
                    try:
                        log_fh.close()
                    except Exception:
                        pass

    def run_video_job(
        self,
        *,
        prompt: str,
        width: int = 640,
        height: int = 832,
        duration_sec: float = 5.0,
        quality_mode: str = "turbo8",
        seed: int = -1,
        video_engine: str = "fl2va",
        first_source_rel_path: str = "",
        last_source_rel_path: str = "",
        first_frame_b64: str = "",
        last_frame_b64: str = "",
        ref_source_rel_paths: list[str] | None = None,
        ref_frames_b64: list[str] | None = None,
        character_ref_groups: list[dict[str, Any]] | None = None,
        continue_from_chain_dir: str = "",
        continue_from_clip_index: int = 0,
        extra_lora_name: str = "",
        extra_lora_url: str = "",
        extra_lora_strength: float = 0.8,
        keyframe_prompt: str = "",
        motion_prompt_override: str = "",
        use_director_llm: bool = False,
        shot_mode: str = "auto",
        shots: list[dict[str, Any]] | None = None,
        auto_merge: bool = True,
        title: str = "",
    ) -> None:
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise RuntimeError("请填写视频动作、镜头与声音描述提示词")

        raw_engine = (video_engine or "").strip().lower()
        use_omni_bridge = raw_engine == "omni_fl2va"
        engine = "ref2va" if raw_engine == "ref2va" else "fl2va"
        qmode = (quality_mode or ("turbo4" if engine == "ref2va" else "turbo8")).strip().lower()
        if engine == "ref2va":
            if qmode == "cinema20":
                steps = 20
                turbo_lora: str | None = None
                shift_video: float | None = None
            else:
                steps = 4
                turbo_lora = H3_REF2VA_LORA_4STEP
                shift_video = 6.0
        else:
            if qmode == "turbo4":
                steps = 4
                turbo_lora = H3_VIDEO_LORA_4STEP
                shift_video = 6.0
            elif qmode == "cinema20":
                steps = 20
                turbo_lora = None
                shift_video = None
            else:
                steps = 8
                turbo_lora = H3_VIDEO_LORA_8STEP
                shift_video = 6.0

        is_continuation = bool((continue_from_chain_dir or "").strip()) and int(continue_from_clip_index) > 0
        w = max(256, (int(width) // 32) * 32)
        h = max(256, (int(height) // 32) * 32)
        length = snap_h3_frame_count(duration_sec, fps=24)
        actual_seed = random.randint(1, 2_000_000_000) if seed < 0 else int(seed)

        comfy_input = self.comfy_dir / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        staged_backing: dict[str, Path] = {}

        def _sync_staged_inputs() -> None:
            comfy_input.mkdir(parents=True, exist_ok=True)
            for cn, backing_fp in staged_backing.items():
                dst_fp = comfy_input / cn
                if backing_fp.is_file() and not dst_fp.is_file():
                    shutil.copy2(backing_fp, dst_fp)

        def _stage_frame(tag: str, rel_src: str, b64_src: str) -> tuple[str | None, str]:
            if rel_src:
                src_file = (self.out_dir / rel_src).resolve()
                if src_file.is_file() and str(src_file).startswith(str(self.out_dir.resolve())):
                    cname = f"h3vid_{tag}_{ts}.png"
                    comfy_input.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, comfy_input / cname)
                    staged_backing[cname] = src_file
                    return cname, f"/files/{rel_src}?v={ts}"
            if b64_src:
                clean = b64_src.split(",", 1)[1] if "," in b64_src else b64_src
                raw_bytes = normalize_image_to_png(base64.b64decode(clean))
                cname = f"h3vid_{tag}_{ts}.png"
                saved_rel = f"video_inputs/{cname}"
                saved_dst = self.out_dir / saved_rel
                saved_dst.parent.mkdir(parents=True, exist_ok=True)
                saved_dst.write_bytes(raw_bytes)
                comfy_input.mkdir(parents=True, exist_ok=True)
                shutil.copy2(saved_dst, comfy_input / cname)
                staged_backing[cname] = saved_dst
                return cname, f"/files/{saved_rel}?v={ts}"
            return None, ""

        first_cname: str | None = None
        last_cname: str | None = None
        first_preview = ""
        last_preview = ""
        ref_cnames: list[str] = []
        ref_previews: list[str] = []
        staged_char_groups: list[dict[str, Any]] = []
        video_motion_prompt = clean_prompt
        ref2va_prompt = clean_prompt

        if engine == "ref2va" or (use_omni_bridge and not is_continuation):
            cap = MAX_REFERENCE_IMAGES if use_omni_bridge else MAX_H3_REF_IMAGES
            if character_ref_groups:
                for g_raw in character_ref_groups:
                    if len(ref_cnames) >= cap or not isinstance(g_raw, dict):
                        break
                    raw_items = g_raw.get("refs") or []
                    if not isinstance(raw_items, list):
                        continue
                    g_num = len(staged_char_groups) + 1
                    raw_lbl = str(g_raw.get("label") or "").strip()
                    g_label = raw_lbl or f"#{g_num}"
                    if not raw_lbl or re.match(r"^(?:#\s*\d+|人物\s*\d+)$", raw_lbl):
                        role_name = f"人物{g_num}"
                    else:
                        role_name = raw_lbl
                    group_slots: list[int] = []
                    for item in raw_items:
                        if len(ref_cnames) >= cap or not isinstance(item, dict):
                            break
                        rtype = str(item.get("type") or "").strip().lower()
                        rel_p = str(item.get("rel_path") or "").strip()
                        b64_p = str(item.get("data") or item.get("b64") or "").strip()
                        slot_idx = len(ref_cnames)
                        if rtype == "server" or (rel_p and not b64_p):
                            cn, pv = _stage_frame(f"refg_{slot_idx}", rel_p, "")
                        else:
                            cn, pv = _stage_frame(f"refgb_{slot_idx}", "", b64_p)
                        if cn:
                            ref_cnames.append(cn)
                            ref_previews.append(pv)
                            group_slots.append(len(ref_cnames))
                    if group_slots:
                        staged_char_groups.append(
                            {
                                "num": g_num,
                                "label": g_label,
                                "role_name": role_name,
                                "slots": group_slots,
                            }
                        )
            else:
                for idx, rel_p in enumerate((ref_source_rel_paths or [])[:cap]):
                    cn, pv = _stage_frame(f"ref_{idx}", str(rel_p), "")
                    if cn:
                        ref_cnames.append(cn)
                        ref_previews.append(pv)
                for idx, b64_p in enumerate((ref_frames_b64 or [])[: max(0, cap - len(ref_cnames))]):
                    cn, pv = _stage_frame(f"refb_{idx}", "", str(b64_p))
                    if cn:
                        ref_cnames.append(cn)
                        ref_previews.append(pv)

        def _group_tag_pattern(grp: dict[str, Any]) -> re.Pattern[str]:
            return build_group_tag_regex(grp)

        custom_kf_clean = (keyframe_prompt or "").strip()
        custom_mp_clean = (motion_prompt_override or "").strip()
        eff_shot_mode = (shot_mode or "auto").strip().lower()

        explicit_shots: list[dict[str, Any]] = []
        if shots and isinstance(shots, list):
            for idx_s, raw_s in enumerate(shots):
                if not isinstance(raw_s, dict):
                    continue
                s_kf = str(raw_s.get("keyframe_prompt") or "").strip()
                s_vp = str(raw_s.get("video_prompt") or raw_s.get("prompt") or "").strip()
                if not s_kf and not s_vp:
                    continue
                try:
                    s_dur = float(raw_s.get("duration_sec") or duration_sec)
                except (TypeError, ValueError):
                    s_dur = float(duration_sec)
                explicit_shots.append(
                    {
                        "shot_size": str(raw_s.get("shot_size") or "").strip().upper(),
                        "duration_sec": round(max(3.0, min(8.0, s_dur)), 1),
                        "same_scene_as_prev": False if not explicit_shots else bool(raw_s.get("same_scene_as_prev", True)),
                        "excerpt": str(raw_s.get("excerpt") or "").strip(),
                        "blocking": str(raw_s.get("blocking") or "").strip(),
                        "keyframe_prompt": s_kf,
                        "video_prompt": s_vp or clean_prompt,
                    }
                )

        director_plan: dict[str, Any] | None = None
        if (
            bool(use_director_llm)
            and not is_continuation
            and not explicit_shots
            and not custom_kf_clean
        ):
            try:
                director_plan = self.direct_single_video_prompt(
                    prompt=clean_prompt,
                    char_groups=staged_char_groups,
                    duration_sec=duration_sec,
                    width=w,
                    height=h,
                    shot_mode=eff_shot_mode,
                )
            except Exception as exc:
                self.raise_if_cancelled()
                self.append_log(f"无审查导演 LLM 拆分不可用，已自动回退到规则级拆镜与 t=0 首帧提炼：{exc}")
                director_plan = None

        # Resolve final 1..N shot list (no artificial 1-shot ceiling!)
        shot_specs: list[dict[str, Any]] = []
        if explicit_shots:
            shot_specs = explicit_shots[:1] if eff_shot_mode == "single" else explicit_shots
        elif director_plan and isinstance(director_plan.get("shots"), list) and director_plan["shots"]:
            raw_plan_shots = list(director_plan["shots"])
            shot_specs = raw_plan_shots[:1] if eff_shot_mode == "single" else raw_plan_shots
        elif (
            not is_continuation
            and eff_shot_mode in ("auto", "expand")
            and not custom_kf_clean
            and len(clean_prompt) >= 260
        ):
            det_beats = split_article_into_video_shots(
                clean_prompt,
                ref_labels=[g["label"] for g in staged_char_groups],
                target_chars_per_shot=180,
                always_bind_all_refs=True,
            )
            for b_i, b in enumerate(det_beats):
                b_txt = str(b.get("excerpt") or b.get("prompt") or "").strip()
                if b_txt:
                    shot_specs.append(
                        {
                            "shot_size": "MS",
                            "duration_sec": duration_sec,
                            "same_scene_as_prev": b_i > 0,
                            "excerpt": b_txt[:28],
                            "blocking": "",
                            "keyframe_prompt": "",
                            "video_prompt": b_txt,
                        }
                    )

        if len(shot_specs) >= 2 and not is_continuation:
            num_shots = len(shot_specs)
            plan_chars = list(director_plan.get("characters") or []) if director_plan else []
            movie_title = (
                (title or "").strip()
                or (str(director_plan.get("title") or "").strip() if director_plan else "")
                or re.sub(r"\s+", " ", clean_prompt)[:18].strip()
                or f"short_film_{ts}"
            )
            self.append_log(
                f"启动多镜连续成片《{movie_title}》：共 {num_shots} 镜 · 规格 {w}×{h} · 引擎={raw_engine or engine}"
            )

            prepared_shots: list[dict[str, Any]] = []
            # Phase 1: Pre-fuse multi-angle characters ONCE & render all N ~1MP t=0 keyframes in one Qwen pass!
            if use_omni_bridge and ref_cnames:
                kf_w, kf_h = compute_cinema_keyframe_size(w, h)
                img_client = self.ensure_comfy_ready()
                if "--highvram" in (self.profile.comfy_flags or []) and getattr(img_client, "free_models", None):
                    img_client.free_models()
                _sync_staged_inputs()

                base_scene_refs = list(ref_cnames)
                single_person_slots_m: list[int] | None = None
                if staged_char_groups:
                    n_chars = len(staged_char_groups)
                    if n_chars >= 2:
                        base_scene_refs = []
                        for gi, grp in enumerate(staged_char_groups):
                            g_cnames = [ref_cnames[s - 1] for s in grp["slots"]]
                            if len(g_cnames) <= 1:
                                base_scene_refs.append(g_cnames[0])
                            else:
                                fuse_tags = ", ".join(f"<image{k}>" for k in range(1, len(g_cnames) + 1))
                                fuse_prompt = (
                                    f"Photorealistic crisp portrait of the exact same single person shown across {fuse_tags} ({grp['role_name']}). "
                                    "Fuse all reference angles to strictly preserve 1:1 exact facial identity, eye shape, nose bridge, lips, hair, "
                                    "skin tone, and body proportions of this one real person on a clean soft-focus neutral backdrop, "
                                    "natural flattering lighting, strictly 1 solo person only."
                                )
                                fuse_rel = f"videos/keyframes/h3_fuse_{ts}_g{gi + 1}.png"
                                fuse_dest = self.out_dir / fuse_rel
                                fuse_wf = build_anchored_workflow(
                                    prompt=fuse_prompt,
                                    reference_images=g_cnames,
                                    width=768,
                                    height=1024,
                                    seed=actual_seed + gi + 1,
                                    backend=self.profile.backend,
                                    unet_name=self.profile.unet_filename,
                                    lora_name=DEFAULT_LORA_NAME,
                                    steps=8,
                                    cfg=1.0,
                                    ref_resolution=768,
                                    filename_prefix=f"h3_fuse_{ts}_g{gi + 1}",
                                )
                                self.set_stage(
                                    f"单人多图锁脸融合 ({gi + 1}/{n_chars})",
                                    f"正在融合 {grp['label']} 的 {len(g_cnames)} 张角度照为全片固定母图...",
                                )
                                img_client.render_to_path(fuse_wf, fuse_dest, cancel_check=self.raise_if_cancelled)
                                fuse_cname = f"h3vid_fused_g{gi + 1}_{ts}.png"
                                comfy_input.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(fuse_dest, comfy_input / fuse_cname)
                                staged_backing[fuse_cname] = fuse_dest
                                base_scene_refs.append(fuse_cname)
                    else:
                        single_person_slots_m = list(staged_char_groups[0]["slots"])

                prev_kf_cname = ""
                self.set_progress(0, num_shots * 2, eta_s=None)
                try:
                    for s_idx, sh in enumerate(shot_specs):
                        self.raise_if_cancelled()
                        per_shot_plan = {
                            "characters": plan_chars,
                            "shot_size": sh.get("shot_size") or "",
                            "blocking": sh.get("blocking") or "",
                            "keyframe_prompt": sh.get("keyframe_prompt") or "",
                            "video_prompt": sh.get("video_prompt") or clean_prompt,
                        }
                        if staged_char_groups:
                            s_kf_prompt, s_mp_prompt = compile_single_shot_omni_prompts(
                                raw_prompt=sh.get("video_prompt") or clean_prompt,
                                char_groups=staged_char_groups,
                                director_plan=per_shot_plan if sh.get("keyframe_prompt") else None,
                                single_person_multi_slots=single_person_slots_m,
                            )
                        else:
                            s_kf_base = sh.get("keyframe_prompt") or distill_opening_keyframe_script(
                                sh.get("video_prompt") or clean_prompt,
                                num_chars=0,
                            )
                            s_kf_prompt = re.sub(r"(?<![a-zA-Z0-9])#\s*(\d{1,2})(?!\d)", lambda m: f"<image{m.group(1)}>", s_kf_base)
                            if "<image" not in s_kf_prompt.lower():
                                tags = ", ".join(f"<image{i + 1}>" for i in range(len(base_scene_refs)))
                                s_kf_prompt = f"Preserve exact facial identity and visual traits from {tags}: {s_kf_prompt}"
                            s_mp_prompt = re.sub(
                                r"<\s*(?:Picture|image)\s*\d+\s*>|(?<![a-zA-Z0-9])#\s*\d{1,2}(?!\d)",
                                "the character",
                                sh.get("video_prompt") or clean_prompt,
                                flags=re.IGNORECASE,
                            ).strip()

                        shot_refs = list(base_scene_refs)
                        if (
                            s_idx > 0
                            and bool(sh.get("same_scene_as_prev", True))
                            and prev_kf_cname
                            and len(shot_refs) < MAX_REFERENCE_IMAGES
                        ):
                            shot_refs.append(prev_kf_cname)
                            prev_slot_tag = f"<image{len(shot_refs)}>"
                            s_kf_prompt = (
                                f"{s_kf_prompt} Maintain exact physical room environment, lighting, props, and wardrobe "
                                f"continuity from the immediately preceding shot {prev_slot_tag} in this same scene."
                            )

                        kf_rel_s = f"videos/keyframes/h3_kf_{ts}_s{s_idx + 1:03d}.png"
                        kf_dest_s = self.out_dir / kf_rel_s
                        kf_wf_s = build_anchored_workflow(
                            prompt=s_kf_prompt,
                            reference_images=shot_refs,
                            width=kf_w,
                            height=kf_h,
                            seed=actual_seed + s_idx * 17,
                            backend=self.profile.backend,
                            unet_name=self.profile.unet_filename,
                            lora_name=DEFAULT_LORA_NAME,
                            steps=8,
                            cfg=1.0,
                            filename_prefix=f"h3_kf_{ts}_s{s_idx + 1:03d}",
                        )
                        self.set_stage(
                            f"批量锁脸首帧 ({s_idx + 1}/{num_shots})",
                            f"正在用 Qwen-Image-2.1 精绘第 {s_idx + 1}/{num_shots} 镜 t=0 首帧（{kf_w}×{kf_h}）...",
                        )
                        img_client.render_to_path(
                            kf_wf_s,
                            kf_dest_s,
                            on_tick=lambda el, _si=s_idx + 1: self.set_stage(
                                f"批量锁脸首帧 ({_si}/{num_shots})",
                                f"正在渲染第 {_si}/{num_shots} 镜百万像素首帧（已耗时 {el:.0f}s）...",
                            ),
                            cancel_check=self.raise_if_cancelled,
                        )
                        kf_cn_s = f"h3vid_omnikf_{ts}_s{s_idx + 1:03d}.png"
                        comfy_input.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(kf_dest_s, comfy_input / kf_cn_s)
                        staged_backing[kf_cn_s] = kf_dest_s
                        prev_kf_cname = kf_cn_s
                        self.set_progress(s_idx + 1, num_shots * 2, eta_s=None)
                        prepared_shots.append(
                            {
                                "spec": sh,
                                "first_cname": kf_cn_s,
                                "first_preview": f"/files/{kf_rel_s}?v={ts}",
                                "kf_prompt": s_kf_prompt,
                                "motion_prompt": s_mp_prompt,
                                "mode_label": "omni_fl2va",
                            }
                        )
                finally:
                    if getattr(img_client, "free_models", None):
                        img_client.free_models()
            else:
                for sh in shot_specs:
                    base_vp = str(sh.get("video_prompt") or clean_prompt).strip()
                    if engine == "ref2va" and staged_char_groups:
                        norm_rp, mentioned_g = normalize_single_shot_char_tokens(base_vp, staged_char_groups)
                        rp_s = norm_rp
                        for gi, grp in enumerate(staged_char_groups):
                            tok = f"{{{{char_{int(grp['num'])}}}}}"
                            slots = grp["slots"]
                            pic_tags = ", ".join(f"<Picture {s}>" for s in slots)
                            fp_s = (
                                f"{grp['role_name']} (the exact same single person across {pic_tags})"
                                if len(slots) > 1
                                else f"{grp['role_name']} ({pic_tags})"
                            )
                            if tok in rp_s:
                                rp_s = rp_s.replace(tok, fp_s, 1).replace(tok, grp["role_name"])
                        unm = [i for i in range(len(staged_char_groups)) if i not in mentioned_g]
                        if unm and "<picture" not in rp_s.lower():
                            cls_s = [
                                f"{staged_char_groups[gi]['role_name']}: {', '.join(f'<Picture {s}>' for s in staged_char_groups[gi]['slots'])}"
                                for gi in unm
                            ]
                            rp_s = f"Character identity references ({'; '.join(cls_s)}): {rp_s}"
                        mp_final = rp_s
                    else:
                        _, mp_final = compile_single_shot_omni_prompts(
                            raw_prompt=base_vp,
                            char_groups=staged_char_groups,
                        )
                    prepared_shots.append(
                        {
                            "spec": sh,
                            "first_cname": None,
                            "first_preview": ref_previews[0] if ref_previews else "",
                            "kf_prompt": str(sh.get("keyframe_prompt") or ""),
                            "motion_prompt": mp_final,
                            "mode_label": "ref2va" if engine == "ref2va" else "t2v",
                        }
                    )

            # Phase 2: Render all N voiced MiniMax-H3 clips in one resident H3 pass!
            h3_profile = select_h3_video_profile(self.profile.gpu_name, self.profile.vram_mb, variant=engine)
            try:
                client, dl_lora = self.ensure_h3_video_ready(
                    steps=steps,
                    extra_lora_url=extra_lora_url,
                    video_engine=engine,
                    need_motion_context=False,
                )
            except TypeError:
                client, dl_lora = self.ensure_h3_video_ready(steps=steps, extra_lora_url=extra_lora_url)
            _sync_staged_inputs()
            resolved_extra_lora = dl_lora or (extra_lora_name.strip() or None)
            has_mc = bool(getattr(client, "has_node", None) and client.has_node("MiniMaxH3MotionContext"))

            rendered_clips: list[tuple[str, Path]] = []
            rendered_clips_meta: list[dict[str, Any]] = []
            created_entries: list[dict[str, Any]] = []
            try:
                for s_idx, psh in enumerate(prepared_shots):
                    self.raise_if_cancelled()
                    sh = psh["spec"]
                    sh_dur = float(sh.get("duration_sec") or duration_sec)
                    sh_len = snap_h3_frame_count(sh_dur, fps=24)
                    sh_seed = actual_seed + s_idx
                    sid = f"s{s_idx + 1:03d}"
                    fname_s = f"h3_{ts}_{sid}.mp4"
                    rel_s = f"videos/{fname_s}"
                    dest_s = self.out_dir / rel_s
                    dest_s.parent.mkdir(parents=True, exist_ok=True)
                    mc_dir_s = f"h3_context/multi_{ts}_{sid}" if has_mc else ""
                    save_mc_s = 1 if has_mc else 0
                    t_clip = time.time()

                    if h3_profile.two_phase:
                        cache_dir = self.work_dir / "h3_cond_cache"
                        cache_dir.mkdir(parents=True, exist_ok=True)
                        cache_path_s = str(cache_dir / f"cond_{ts}_{sid}.pt")
                        if engine == "ref2va":
                            wf_enc_s = build_h3_ref2va_encode_workflow(
                                prompt=psh["motion_prompt"],
                                reference_images=ref_cnames,
                                width=w,
                                height=h,
                                length=sh_len,
                                clip_name=h3_profile.clip_filename,
                                vae_encode_name=h3_profile.vae_encode_filename,
                                cache_path=cache_path_s,
                            )
                        else:
                            wf_enc_s = build_h3_video_encode_workflow(
                                prompt=psh["motion_prompt"],
                                width=w,
                                height=h,
                                length=sh_len,
                                first_frame=psh["first_cname"],
                                last_frame=None,
                                clip_name=h3_profile.clip_filename,
                                vae_encode_name=h3_profile.vae_encode_filename,
                                cache_path=cache_path_s,
                            )
                        self.set_stage(
                            f"H3 条件编码 ({s_idx + 1}/{num_shots})",
                            f"正在编码第 {s_idx + 1}/{num_shots} 镜视频条件...",
                        )
                        client.run_workflow(wf_enc_s, dest_path=None, timeout_s=600, cancel_check=self.raise_if_cancelled)
                        client.free_models()
                        wf_ren_s = build_h3_video_render_workflow(
                            cache_path=cache_path_s,
                            seed=sh_seed,
                            steps=steps,
                            unet_name=h3_profile.unet_filename,
                            lora_name=turbo_lora,
                            extra_lora_name=resolved_extra_lora,
                            extra_lora_strength=extra_lora_strength,
                            shift_video=shift_video,
                            vae_decode_name=h3_profile.vae_decode_filename,
                            vae_audio_name=h3_profile.vae_audio_filename,
                            fps=24.0,
                            filename_prefix=f"video/h3_{ts}_{sid}",
                            motion_context_dir=mc_dir_s,
                            prev_clip_index=0,
                            save_clip_index=save_mc_s,
                            geiru_drop=False,
                            is_last_clip=True,
                        )
                        self.set_stage(
                            f"H3 视频连拍 ({s_idx + 1}/{num_shots})",
                            f"正在渲染第 {s_idx + 1}/{num_shots} 镜有声视频（{w}×{h} · {sh_len}帧）...",
                        )
                        client.run_workflow(wf_ren_s, dest_path=dest_s, timeout_s=1200, cancel_check=self.raise_if_cancelled)
                        Path(cache_path_s).unlink(missing_ok=True)
                    else:
                        wf_sp_s = build_h3_video_singlepass_workflow(
                            prompt=psh["motion_prompt"],
                            width=w,
                            height=h,
                            length=sh_len,
                            first_frame=psh["first_cname"],
                            last_frame=None,
                            reference_images=ref_cnames,
                            video_engine=engine,
                            seed=sh_seed,
                            steps=steps,
                            unet_name=h3_profile.unet_filename,
                            clip_name=h3_profile.clip_filename,
                            lora_name=turbo_lora,
                            extra_lora_name=resolved_extra_lora,
                            extra_lora_strength=extra_lora_strength,
                            shift_video=shift_video,
                            vae_encode_name=h3_profile.vae_encode_filename,
                            vae_decode_name=h3_profile.vae_decode_filename,
                            vae_audio_name=h3_profile.vae_audio_filename,
                            fps=24.0,
                            filename_prefix=f"video/h3_{ts}_{sid}",
                            motion_context_dir=mc_dir_s,
                            prev_clip_index=0,
                            save_clip_index=save_mc_s,
                            geiru_drop=False,
                            is_last_clip=True,
                        )
                        self.set_stage(
                            f"H3 视频连拍 ({s_idx + 1}/{num_shots})",
                            f"正在渲染第 {s_idx + 1}/{num_shots} 镜有声视频（{w}×{h} · {sh_len}帧 · {steps}步）...",
                        )
                        client.run_workflow(
                            wf_sp_s,
                            dest_path=dest_s,
                            timeout_s=1200,
                            on_tick=lambda el, _si=s_idx + 1: self.set_stage(
                                f"H3 视频连拍 ({_si}/{num_shots})",
                                f"正在渲染第 {_si}/{num_shots} 镜有声视频（已耗时 {el:.0f}s）...",
                            ),
                            cancel_check=self.raise_if_cancelled,
                        )

                    clip_el = round(time.time() - t_clip, 2)
                    last_rel_s = f"videos/h3_{ts}_{sid}_last.png"
                    has_last_s = self._extract_video_last_frame(dest_s, self.out_dir / last_rel_s)
                    entry_s = {
                        "filename": fname_s,
                        "article_title": movie_title,
                        "shot_id": f"{s_idx + 1}/{num_shots}",
                        "excerpt": str(sh.get("excerpt") or ""),
                        "prompt": str(sh.get("video_prompt") or clean_prompt),
                        "keyframe_prompt": psh["kf_prompt"],
                        "motion_prompt": psh["motion_prompt"],
                        "mode": psh["mode_label"],
                        "video_engine": engine,
                        "width": w,
                        "height": h,
                        "length": sh_len,
                        "duration_sec": round(sh_len / 24.0, 2),
                        "steps": steps,
                        "quality_mode": qmode,
                        "seed": sh_seed,
                        "extra_lora": resolved_extra_lora or "",
                        "first_frame_url": psh["first_preview"],
                        "last_frame_in_url": "",
                        "ref_urls": ref_previews,
                        "character_groups": [
                            {"label": g["label"], "count": len(g["slots"])}
                            for g in staged_char_groups
                        ],
                        "latent_chain_dir": mc_dir_s,
                        "latent_clip_index": save_mc_s,
                        "url": f"/files/{rel_s}?v={ts}",
                        "rel_path": rel_s,
                        "last_frame_rel_path": last_rel_s if has_last_s else "",
                        "last_frame_url": f"/files/{last_rel_s}?v={ts}" if has_last_s else "",
                        "elapsed_sec": clip_el,
                    }
                    with self.lock:
                        self.video_history.insert(0, entry_s)
                    created_entries.append(entry_s)
                    rendered_clips.append((sid, dest_s))
                    rendered_clips_meta.append(
                        {
                            "path": str(dest_s),
                            "shot_id": sid,
                            "same_scene_as_prev": bool(sh.get("same_scene_as_prev", s_idx > 0)),
                            "dialogue": "",
                            "speaker": "",
                        }
                    )
                    self.set_progress((num_shots if use_omni_bridge and ref_cnames else 0) + s_idx + 1, (num_shots * 2 if use_omni_bridge and ref_cnames else num_shots), eta_s=None)
            finally:
                if getattr(client, "free_models", None):
                    try:
                        client.free_models()
                    except Exception:
                        pass

            # Phase 3: Automatically merge all N shots into 1 seamless continuous voiced MP4!
            if bool(auto_merge) and len(rendered_clips) >= 2:
                merged_entry = self._merge_cinema_clips_pro(
                    rendered_clips,
                    rendered_clips_meta,
                    clean_title=movie_title,
                    total_todo=num_shots,
                    width=w,
                    height=h,
                    pro_postprod=True,
                    burn_subtitles=False,
                )
                if merged_entry:
                    m_url = str(merged_entry.get("url") or "")
                    with self.lock:
                        for ce in created_entries:
                            ce["merged_url"] = m_url
            self._persist_storyboard()
            self.schedule_drive_sync(include_zip=False)
            return

        if len(shot_specs) == 1 and not custom_kf_clean and not custom_mp_clean:
            s0 = shot_specs[0]
            duration_sec = float(s0.get("duration_sec") or duration_sec)
            length = snap_h3_frame_count(duration_sec, fps=24)

        recorded_kf_prompt = ""

        if engine == "ref2va":
            first_preview = ref_previews[0] if ref_previews else ""
            mode_label = "ref2va_chain" if is_continuation else "ref2va"
            base_rp = (
                custom_mp_clean
                or (str(director_plan.get("video_prompt") or "").strip() if director_plan else "")
                or clean_prompt
            )
            if staged_char_groups:
                norm_rp, mentioned_groups = normalize_single_shot_char_tokens(base_rp, staged_char_groups)
                rp = norm_rp
                for gi, grp in enumerate(staged_char_groups):
                    cnum = int(grp["num"])
                    tok = f"{{{{char_{cnum}}}}}"
                    rname = grp["role_name"]
                    slots = grp["slots"]
                    pic_tags = ", ".join(f"<Picture {s}>" for s in slots)
                    first_phrase = (
                        f"{rname} (the exact same single person across {pic_tags})"
                        if len(slots) > 1
                        else f"{rname} ({pic_tags})"
                    )
                    if tok in rp:
                        rp = rp.replace(tok, first_phrase, 1)
                        rp = rp.replace(tok, rname)
                unmentioned = [i for i in range(len(staged_char_groups)) if i not in mentioned_groups]
                if unmentioned and "<picture" not in rp.lower():
                    clauses = []
                    for gi in unmentioned:
                        grp = staged_char_groups[gi]
                        pic_tags = ", ".join(f"<Picture {s}>" for s in grp["slots"])
                        if len(grp["slots"]) > 1:
                            clauses.append(f"{grp['role_name']}: same single person across {pic_tags}")
                        else:
                            clauses.append(f"{grp['role_name']}: {pic_tags}")
                    rp = f"Character identity references ({'; '.join(clauses)}): {rp}"
                ref2va_prompt = rp
            else:
                ref2va_prompt = base_rp
        elif use_omni_bridge and ref_cnames and not is_continuation:
            kf_w, kf_h = compute_cinema_keyframe_size(w, h)
            img_client = self.ensure_comfy_ready()
            if "--highvram" in (self.profile.comfy_flags or []) and getattr(img_client, "free_models", None):
                img_client.free_models()
            _sync_staged_inputs()

            scene_ref_cnames = list(ref_cnames)
            single_person_slots: list[int] | None = None

            if staged_char_groups:
                n_chars = len(staged_char_groups)
                if n_chars >= 2:
                    # 2-Step Identity Pre-Fusion for Multi-Person Shots:
                    # Fuse each multi-photo character into 1 clean solo portrait first so the scene keyframe
                    # receives STRICTLY 1 <imageK> slot per person (eliminating extra-person cross-attention cloning!).
                    scene_ref_cnames = []
                    for gi, grp in enumerate(staged_char_groups):
                        g_cnames = [ref_cnames[s - 1] for s in grp["slots"]]
                        if len(g_cnames) <= 1:
                            scene_ref_cnames.append(g_cnames[0])
                        else:
                            fuse_tags = ", ".join(f"<image{k}>" for k in range(1, len(g_cnames) + 1))
                            fuse_prompt = (
                                f"Photorealistic crisp portrait of the exact same single person shown across {fuse_tags} ({grp['role_name']}). "
                                "Fuse all reference angles to strictly preserve 1:1 exact facial identity, eye shape, nose bridge, lips, hair, "
                                "skin tone, and body proportions of this one real person on a clean soft-focus neutral backdrop, "
                                "natural flattering lighting, strictly 1 solo person only."
                            )
                            fuse_rel = f"videos/keyframes/h3_fuse_{ts}_g{gi + 1}.png"
                            fuse_dest = self.out_dir / fuse_rel
                            fuse_wf = build_anchored_workflow(
                                prompt=fuse_prompt,
                                reference_images=g_cnames,
                                width=768,
                                height=1024,
                                seed=actual_seed + gi + 1,
                                backend=self.profile.backend,
                                unet_name=self.profile.unet_filename,
                                lora_name=DEFAULT_LORA_NAME,
                                steps=8,
                                cfg=1.0,
                                ref_resolution=768,
                                filename_prefix=f"h3_fuse_{ts}_g{gi + 1}",
                            )
                            self.set_stage(
                                f"单人多图锁脸融合 ({gi + 1}/{n_chars})",
                                f"正在将 {grp['label']} 的 {len(g_cnames)} 张角度照融合为单人高还原母图（消除多人同框分身）...",
                            )
                            img_client.render_to_path(
                                fuse_wf,
                                fuse_dest,
                                on_tick=lambda el, _gl=grp["label"]: self.set_stage(
                                    "单人多图锁脸融合",
                                    f"正在融合 {_gl} 多角度母图（已耗时 {el:.0f}s）...",
                                ),
                                cancel_check=self.raise_if_cancelled,
                            )
                            fuse_cname = f"h3vid_fused_g{gi + 1}_{ts}.png"
                            comfy_input.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(fuse_dest, comfy_input / fuse_cname)
                            staged_backing[fuse_cname] = fuse_dest
                            scene_ref_cnames.append(fuse_cname)
                else:
                    single_person_slots = list(staged_char_groups[0]["slots"])

                kf_prompt, video_motion_prompt = compile_single_shot_omni_prompts(
                    raw_prompt=clean_prompt,
                    char_groups=staged_char_groups,
                    director_plan=director_plan,
                    custom_keyframe_prompt=custom_kf_clean,
                    custom_video_prompt=custom_mp_clean,
                    single_person_multi_slots=single_person_slots,
                )
            else:
                kf_base = custom_kf_clean or distill_opening_keyframe_script(clean_prompt, num_chars=0)
                kf_prompt = re.sub(
                    r"<\s*Picture\s+(\d+)\s*>",
                    lambda m: f"<image{m.group(1)}>",
                    kf_base,
                    flags=re.IGNORECASE,
                )
                kf_prompt = re.sub(
                    r"(?<![a-zA-Z0-9])#\s*(\d{1,2})(?!\d)",
                    lambda m: f"<image{m.group(1)}>",
                    kf_prompt,
                )
                if "<image" not in kf_prompt.lower():
                    tags = ", ".join(f"<image{i + 1}>" for i in range(len(ref_cnames)))
                    kf_prompt = f"Preserve exact facial identity and visual traits from {tags}: {kf_prompt}"
                video_motion_prompt = re.sub(
                    r"<\s*(?:Picture|image)\s*\d+\s*>|(?<![a-zA-Z0-9])#\s*\d{1,2}(?!\d)",
                    "the character",
                    custom_mp_clean or clean_prompt,
                    flags=re.IGNORECASE,
                ).strip()

            recorded_kf_prompt = kf_prompt

            kf_rel = f"videos/keyframes/h3_kf_{ts}.png"
            kf_dest = self.out_dir / kf_rel
            kf_wf = build_anchored_workflow(
                prompt=kf_prompt,
                reference_images=scene_ref_cnames,
                width=kf_w,
                height=kf_h,
                seed=actual_seed,
                backend=self.profile.backend,
                unet_name=self.profile.unet_filename,
                lora_name=DEFAULT_LORA_NAME,
                steps=8,
                cfg=1.0,
                filename_prefix=f"h3_kf_{ts}",
            )
            self.set_stage("锁脸首帧生成", f"正在用 Qwen-Image-2.1 生成百万像素锁脸首帧（{kf_w}×{kf_h} · {len(scene_ref_cnames)} 主体槽位）...")
            img_client.render_to_path(
                kf_wf,
                kf_dest,
                on_tick=lambda el: self.set_stage("锁脸首帧生成", f"正在渲染百万像素锁脸首帧（已耗时 {el:.0f}s）..."),
                cancel_check=self.raise_if_cancelled,
            )
            if getattr(img_client, "free_models", None):
                img_client.free_models()
            first_cname = f"h3vid_omnikf_{ts}.png"
            comfy_input.mkdir(parents=True, exist_ok=True)
            shutil.copy2(kf_dest, comfy_input / first_cname)
            staged_backing[first_cname] = kf_dest
            first_preview = f"/files/{kf_rel}?v={ts}"
            last_cname, last_preview = _stage_frame("last", last_source_rel_path, last_frame_b64)
            mode_label = "omni_fl2va"
        else:
            if not is_continuation:
                first_cname, first_preview = _stage_frame("first", first_source_rel_path, first_frame_b64)
            last_cname, last_preview = _stage_frame("last", last_source_rel_path, last_frame_b64)
            if is_continuation:
                mode_label = "fl2va_chain"
            elif first_cname and last_cname:
                mode_label = "fl2va"
            elif first_cname:
                mode_label = "i2v"
            elif last_cname:
                mode_label = "l2v"
            else:
                mode_label = "t2v"

        h3_profile = select_h3_video_profile(self.profile.gpu_name, self.profile.vram_mb, variant=engine)
        try:
            client, dl_lora = self.ensure_h3_video_ready(
                steps=steps,
                extra_lora_url=extra_lora_url,
                video_engine=engine,
                need_motion_context=is_continuation,
            )
        except TypeError:
            client, dl_lora = self.ensure_h3_video_ready(steps=steps, extra_lora_url=extra_lora_url)
        _sync_staged_inputs()
        resolved_extra_lora = dl_lora or (extra_lora_name.strip() or None)

        has_mc = bool(getattr(client, "has_node", None) and client.has_node("MiniMaxH3MotionContext"))
        if is_continuation:
            mc_dir = continue_from_chain_dir.strip().strip("/")
            prev_mc_idx = int(continue_from_clip_index)
            save_mc_idx = prev_mc_idx + 1
        elif has_mc:
            mc_dir = f"h3_context/single_{ts}"
            prev_mc_idx = 0
            save_mc_idx = 1
        else:
            mc_dir = ""
            prev_mc_idx = 0
            save_mc_idx = 0

        fname = f"h3_{ts}.mp4"
        rel = f"videos/{fname}"
        dest = self.out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)

        t_total = time.time()
        self.set_progress(0, 2 if h3_profile.two_phase else 1, eta_s=None)
        if h3_profile.two_phase:
            cache_dir = self.work_dir / "h3_cond_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = str(cache_dir / f"cond_{ts}.pt")
            if engine == "ref2va":
                wf_enc = build_h3_ref2va_encode_workflow(
                    prompt=ref2va_prompt,
                    reference_images=ref_cnames,
                    width=w,
                    height=h,
                    length=length,
                    clip_name=h3_profile.clip_filename,
                    vae_encode_name=h3_profile.vae_encode_filename,
                    cache_path=cache_path,
                )
            else:
                wf_enc = build_h3_video_encode_workflow(
                    prompt=video_motion_prompt,
                    width=w,
                    height=h,
                    length=length,
                    first_frame=first_cname,
                    last_frame=last_cname,
                    clip_name=h3_profile.clip_filename,
                    vae_encode_name=h3_profile.vae_encode_filename,
                    cache_path=cache_path,
                )
            self.set_stage("H3 视频编码 (1/2)", f"正在用 Heretic 32B 编码 {engine.upper()} 条件与参考图（{w}×{h} · {length}帧）...")
            dt_enc = client.run_workflow(
                wf_enc,
                dest_path=None,
                timeout_s=600,
                on_tick=lambda el: self.set_stage("H3 视频编码 (1/2)", f"正在编码 H3 视频条件（已耗时 {el:.0f}s）..."),
                cancel_check=self.raise_if_cancelled,
            )
            self.set_progress(1, 2, eta_s=None)
            self.append_log(f"H3 视频 Phase 1 编码完成（{dt_enc:.1f}s），正在释放 TE 显存切入 DiT...")
            client.free_models()

            wf_ren = build_h3_video_render_workflow(
                cache_path=cache_path,
                seed=actual_seed,
                steps=steps,
                unet_name=h3_profile.unet_filename,
                lora_name=turbo_lora,
                extra_lora_name=resolved_extra_lora,
                extra_lora_strength=extra_lora_strength,
                shift_video=shift_video,
                vae_decode_name=h3_profile.vae_decode_filename,
                vae_audio_name=h3_profile.vae_audio_filename,
                fps=24.0,
                filename_prefix=f"video/h3_{ts}",
                motion_context_dir=mc_dir,
                prev_clip_index=prev_mc_idx,
                save_clip_index=save_mc_idx,
                geiru_drop=False,
                is_last_clip=True,
            )
            self.set_stage("H3 视频渲染 (2/2)", f"正在用 MiniMax-H3 ({engine.upper()} · {steps}步 + SOL-VAE) 渲染有声视频...")
            client.run_workflow(
                wf_ren,
                dest_path=dest,
                timeout_s=1200,
                on_tick=lambda el: self.set_stage("H3 视频渲染 (2/2)", f"正在渲染 H3 有声视频（{w}×{h} · {steps}步 · 已耗时 {el:.0f}s）..."),
                cancel_check=self.raise_if_cancelled,
            )
            Path(cache_path).unlink(missing_ok=True)
            self.set_progress(2, 2, eta_s=0)
        else:
            wf_sp = build_h3_video_singlepass_workflow(
                prompt=ref2va_prompt if engine == "ref2va" else video_motion_prompt,
                width=w,
                height=h,
                length=length,
                first_frame=first_cname,
                last_frame=last_cname,
                reference_images=ref_cnames,
                video_engine=engine,
                seed=actual_seed,
                steps=steps,
                unet_name=h3_profile.unet_filename,
                clip_name=h3_profile.clip_filename,
                lora_name=turbo_lora,
                extra_lora_name=resolved_extra_lora,
                extra_lora_strength=extra_lora_strength,
                shift_video=shift_video,
                vae_encode_name=h3_profile.vae_encode_filename,
                vae_decode_name=h3_profile.vae_decode_filename,
                vae_audio_name=h3_profile.vae_audio_filename,
                fps=24.0,
                filename_prefix=f"video/h3_{ts}",
                motion_context_dir=mc_dir,
                prev_clip_index=prev_mc_idx,
                save_clip_index=save_mc_idx,
                geiru_drop=False,
                is_last_clip=True,
            )
            self.set_stage("H3 视频渲染中", f"正在用 MiniMax-H3 ({engine.upper()} · {steps}步 + SOL-VAE) 单 pass 渲染有声视频...")
            try:
                client.run_workflow(
                    wf_sp,
                    dest_path=dest,
                    timeout_s=1200,
                    on_tick=lambda el: self.set_stage("H3 视频渲染中", f"正在渲染 H3 有声视频（{w}×{h} · {steps}步 · 已耗时 {el:.0f}s）..."),
                    cancel_check=self.raise_if_cancelled,
                )
            finally:
                if getattr(client, "free_models", None):
                    try:
                        client.free_models()
                    except Exception:
                        pass
            self.set_progress(1, 1, eta_s=0)

        elapsed = round(time.time() - t_total, 2)
        last_rel = f"videos/h3_{ts}_last.png"
        has_last = self._extract_video_last_frame(dest, self.out_dir / last_rel)
        entry = {
            "filename": fname,
            "prompt": clean_prompt,
            "keyframe_prompt": recorded_kf_prompt,
            "motion_prompt": ref2va_prompt if engine == "ref2va" else video_motion_prompt,
            "mode": mode_label,
            "video_engine": engine,
            "width": w,
            "height": h,
            "length": length,
            "duration_sec": round(length / 24.0, 2),
            "steps": steps,
            "quality_mode": qmode,
            "seed": actual_seed,
            "extra_lora": resolved_extra_lora or "",
            "first_frame_url": first_preview,
            "last_frame_in_url": last_preview,
            "ref_urls": ref_previews,
            "character_groups": [
                {"label": g["label"], "count": len(g["slots"])}
                for g in staged_char_groups
            ],
            "latent_chain_dir": mc_dir,
            "latent_clip_index": save_mc_idx,
            "url": f"/files/{rel}?v={ts}",
            "rel_path": rel,
            "last_frame_rel_path": last_rel if has_last else "",
            "last_frame_url": f"/files/{last_rel}?v={ts}" if has_last else "",
            "elapsed_sec": elapsed,
        }
        with self.lock:
            self.video_history.insert(0, entry)
        self._persist_storyboard()
        self.schedule_drive_sync(include_zip=False)
        self.append_log(f"H3 有声视频生成完成（{elapsed:.1f}s，{w}×{h} · {length}帧/{steps}步，mode={mode_label}）")

    def _resolve_scene_video_prompt(self, scene: dict[str, Any], prompt_suffix: str = "") -> str:
        raw = str(scene.get("visual_prompt") or scene.get("excerpt") or "").strip()

        def _repl(m: re.Match[str]) -> str:
            cid = m.group(1)
            card = self.bible.get(cid)
            return card.name if (card and card.name) else cid

        cleaned = re.sub(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}", _repl, raw).strip()
        suf = (prompt_suffix or "").strip()
        if suf:
            cleaned = f"{cleaned}. {suf}" if cleaned else suf
        return cleaned or "Smooth cinematic motion, natural ambient sound."

    def _select_scenes_for_video(
        self,
        *,
        chapter_indices: list[int] | None = None,
        chapter_title_prefix: str = "",
        scene_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        ch_set = {int(x) for x in chapter_indices} if chapter_indices else None
        sid_set = {str(x).strip() for x in scene_ids if str(x).strip()} if scene_ids else None
        prefix = (chapter_title_prefix or "").strip()
        out: list[dict[str, Any]] = []
        for sc in self.scenes:
            if sid_set is not None and str(sc.get("scene_id") or "") not in sid_set:
                continue
            if ch_set is not None and int(sc.get("chapter_index") or -1) not in ch_set:
                continue
            if prefix:
                title = str(sc.get("chapter_title") or "").strip()
                if not (title == prefix or title.startswith(prefix + " ") or title.startswith(prefix + "(") or title.startswith(prefix + "（")):
                    continue
            out.append(sc)
        return out

    def merge_clip_files(
        self,
        clips: list[tuple[str, Path]],
        *,
        output_label: str = "",
        total_scenes_in_scope: int | None = None,
    ) -> dict[str, Any]:
        """Concatenate an ordered list of (clip_id, mp4_path) into one MP4 via ffmpeg."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("当前环境未检测到 ffmpeg，无法拼接视频")
        valid_clips = [(cid, fp.resolve()) for cid, fp in clips if fp.is_file() and fp.stat().st_size > 0]
        if not valid_clips:
            raise RuntimeError("尚无已生成的视频片段可拼接")

        label = (output_label or f"movie_{len(valid_clips)}").strip()
        safe_slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", label).strip("_")[:48] or "merged"
        ts = int(time.time())
        fname = f"{safe_slug}_{len(valid_clips)}clips_{ts}.mp4"
        rel = f"videos/merged/{fname}"
        dest = self.out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_suffix(".tmp.mp4")

        list_file = dest.parent / f".concat_{ts}.txt"
        try:
            lines = []
            for _sid, fp in valid_clips:
                escaped = str(fp).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            cmd_copy = [
                ffmpeg_bin, "-y", "-f", "concat", "-safe", "0",
                "-i", str(list_file),
                "-c", "copy", "-movflags", "+faststart",
                str(tmp_dest),
            ]
            r = subprocess.run(cmd_copy, capture_output=True, text=True, check=False)
            if r.returncode != 0 or not tmp_dest.is_file() or tmp_dest.stat().st_size == 0:
                cmd_re = [
                    ffmpeg_bin, "-y", "-f", "concat", "-safe", "0",
                    "-i", str(list_file),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "32000", "-ac", "2", "-b:a", "192k",
                    "-movflags", "+faststart",
                    str(tmp_dest),
                ]
                r2 = subprocess.run(cmd_re, capture_output=True, text=True, check=False)
                if r2.returncode != 0 or not tmp_dest.is_file() or tmp_dest.stat().st_size == 0:
                    err_tail = (r2.stderr or r.stderr or "")[-400:]
                    raise RuntimeError(f"ffmpeg 拼接失败：{err_tail}")

            tmp_dest.replace(dest)
        finally:
            list_file.unlink(missing_ok=True)
            tmp_dest.unlink(missing_ok=True)

        dur_s = 0.0
        ffprobe_bin = shutil.which("ffprobe")
        if ffprobe_bin:
            pr = subprocess.run(
                [ffprobe_bin, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(dest)],
                capture_output=True,
                text=True,
                check=False,
            )
            if pr.returncode == 0:
                try:
                    dur_s = round(float(pr.stdout.strip()), 2)
                except ValueError:
                    dur_s = 0.0

        size_mb = round(dest.stat().st_size / (1024 * 1024), 2)
        entry = {
            "filename": fname,
            "rel_path": rel,
            "url": f"/files/{rel}?v={ts}",
            "label": label,
            "clip_count": len(valid_clips),
            "total_scenes_in_scope": int(total_scenes_in_scope) if total_scenes_in_scope is not None else len(valid_clips),
            "duration_sec": dur_s,
            "size_mb": size_mb,
            "scene_ids": [sid for sid, _ in valid_clips],
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with self.lock:
            self.merged_videos.insert(0, entry)
        self._persist_storyboard()
        self.schedule_drive_sync(include_zip=False)
        self.append_log(f"已拼接合集视频《{label}》：{len(valid_clips)} 幕合为 1 条 MP4（{size_mb:.1f} MB，时长 {dur_s:.1f}s）。")
        return entry

    def merge_chapter_videos(
        self,
        *,
        chapter_indices: list[int] | None = None,
        chapter_title_prefix: str = "",
        scene_ids: list[str] | None = None,
        output_label: str = "",
    ) -> dict[str, Any]:
        """Concatenate rendered scene MP4 clips in storyboard order into one seamless MP4 via ffmpeg."""
        selected = self._select_scenes_for_video(
            chapter_indices=chapter_indices,
            chapter_title_prefix=chapter_title_prefix,
            scene_ids=scene_ids,
        )
        clips: list[tuple[str, Path]] = []
        for sc in selected:
            sid = str(sc.get("scene_id") or "")
            vrel = str(sc.get("video_rel_path") or (f"videos/scenes/{sid}.mp4" if sid else ""))
            vfp = (self.out_dir / vrel) if vrel else None
            if vfp and vfp.is_file() and vfp.stat().st_size > 0:
                clips.append((sid, vfp.resolve()))

        if not clips:
            raise RuntimeError("所选范围内尚无已生成的分镜视频可拼接")

        label = (output_label or chapter_title_prefix or "").strip()
        if not label:
            if chapter_indices:
                label = "ch" + "_".join(f"{int(i):03d}" for i in sorted(set(chapter_indices))[:4])
            else:
                label = f"scenes_{len(clips)}"
        return self.merge_clip_files(clips, output_label=label, total_scenes_in_scope=len(selected))

    def run_batch_scene_videos(
        self,
        *,
        chapter_indices: list[int] | None = None,
        chapter_title_prefix: str = "",
        scene_ids: list[str] | None = None,
        width: int = 640,
        height: int = 832,
        duration_sec: float = 5.0,
        quality_mode: str = "turbo4",
        seed: int = -1,
        chunk_size: int = 16,
        overwrite: bool = False,
        auto_merge: bool = True,
        prompt_suffix: str = "",
        use_next_as_last_frame: bool = False,
        video_engine: str = "fl2va",
        continuity_mode: str = "independent",
        chain_max_len: int = 5,
        context_length: str = "22",
        audio_context_length: int = 120,
        geiru_drop: bool = True,
        extra_lora_name: str = "",
        extra_lora_url: str = "",
        extra_lora_strength: float = 0.8,
    ) -> dict[str, Any]:
        """Batch-render storyboard scenes into MiniMax-H3 audio-video clips using chunked two-phase
        conditioning caching (eliminating ~94% of TE<->DiT reloads on 24GB GPUs), supporting:

        - `video_engine="fl2va"`: animate existing storyboard PNGs (with optional H3 Motion Context chaining)
        - `video_engine="ref2va"`: direct Novel + Character Reference Photos -> Audio-Video movie (no still PNGs required!)
        - `continuity_mode="motion_chain" | "force_chain"`: NikoDemon80/ComfyUI-H3-Motion-Context latent-to-latent
          video+audio continuation across consecutive shots!
        """
        selected = self._select_scenes_for_video(
            chapter_indices=chapter_indices,
            chapter_title_prefix=chapter_title_prefix,
            scene_ids=scene_ids,
        )
        if not selected:
            raise RuntimeError("所选章节/范围内没有分镜，请先导入项目或检查筛选条件")

        engine = "ref2va" if (video_engine or "").strip().lower() == "ref2va" else "fl2va"
        cont_mode = (continuity_mode or "independent").strip().lower()
        use_mc = cont_mode in ("motion_chain", "force_chain")

        # Precompute chain plan across ALL selected scenes so continuity boundaries stay deterministic
        full_chain_plan = plan_video_continuity_chains(
            selected,
            continuity_mode=cont_mode,
            chain_max_len=chain_max_len,
        )

        # Identify renderable scenes and skip already-rendered clips on resume
        pending: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        skipped_done = 0
        skipped_no_img = 0
        now_v = int(time.time())
        for idx, sc in enumerate(selected):
            sid = str(sc.get("scene_id") or f"sc_{idx:04d}")
            if engine == "fl2va":
                img_rel = str(sc.get("image_rel_path") or f"images/{sid}.png")
                img_fp = self.out_dir / img_rel
                if not (img_fp.is_file() and img_fp.stat().st_size > 0):
                    skipped_no_img += 1
                    continue
            vid_rel = f"videos/scenes/{sid}.mp4"
            vid_fp = self.out_dir / vid_rel
            if not overwrite and vid_fp.is_file() and vid_fp.stat().st_size > 0:
                sc["video_rel_path"] = vid_rel
                sc["video_url"] = f"/files/{vid_rel}?v={now_v}"
                skipped_done += 1
                continue
            pending.append((idx, sc, full_chain_plan[idx]))

        if not pending:
            msg = f"所选范围共 {len(selected)} 幕（已有视频 {skipped_done} 幕，缺原图 {skipped_no_img} 幕），无需重复渲染。"
            self.append_log(msg)
            merged_entry = None
            if auto_merge and skipped_done > 0:
                merged_entry = self.merge_chapter_videos(
                    chapter_indices=chapter_indices,
                    chapter_title_prefix=chapter_title_prefix,
                    scene_ids=scene_ids,
                )
            return {
                "total_selected": len(selected),
                "rendered_now": 0,
                "skipped_done": skipped_done,
                "skipped_no_img": skipped_no_img,
                "merged": merged_entry,
            }

        qmode = (quality_mode or "turbo4").strip().lower()
        if engine == "ref2va":
            if qmode == "cinema20":
                steps = 20
                turbo_lora: str | None = None
                shift_video: float | None = None
            else:
                steps = 4
                turbo_lora = H3_REF2VA_LORA_4STEP
                shift_video = 6.0
        else:
            if qmode == "turbo4":
                steps = 4
                turbo_lora = H3_VIDEO_LORA_4STEP
                shift_video = 6.0
            elif qmode == "cinema20":
                steps = 20
                turbo_lora = None
                shift_video = None
            else:
                steps = 8
                turbo_lora = H3_VIDEO_LORA_8STEP
                shift_video = 6.0

        h3_profile = select_h3_video_profile(self.profile.gpu_name, self.profile.vram_mb, variant=engine)
        try:
            client, dl_lora = self.ensure_h3_video_ready(
                steps=steps,
                extra_lora_url=extra_lora_url,
                video_engine=engine,
                need_motion_context=use_mc,
            )
        except TypeError:
            client, dl_lora = self.ensure_h3_video_ready(steps=steps, extra_lora_url=extra_lora_url)
        resolved_extra_lora = dl_lora or (extra_lora_name.strip() or None)

        w = max(256, (int(width) // 32) * 32)
        h = max(256, (int(height) // 32) * 32)
        length = snap_h3_frame_count(duration_sec, fps=24)
        eff_chunk = max(1, min(64, int(chunk_size) or 16))
        comfy_input = self.comfy_dir / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)
        cache_dir = self.work_dir / "h3_cond_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        scenes_vid_dir = self.out_dir / "videos" / "scenes"
        scenes_vid_dir.mkdir(parents=True, exist_ok=True)

        total_todo = len(pending)
        completed_now = 0
        t_batch_start = time.time()
        self.append_log(
            f"开始批量生成 H3 有声视频（引擎={engine.upper()} · 衔接={cont_mode}）："
            f"待渲染 {total_todo} 幕（已断点跳过 {skipped_done} 幕，缺原图 {skipped_no_img} 幕），"
            f"规格 {w}×{h} · {length}帧/{steps}步 · 分块缓存={eff_chunk}。"
        )
        self.set_progress(0, total_todo, eta_s=None)

        # Track which (chain_id, clip_index) latents have been produced during this run or already sit in ComfyUI/output
        produced_latents: set[tuple[str, int]] = set()
        mc_out_root = self.comfy_dir / "output" / "h3_context"

        def _has_saved_latent(chain_id: str, clip_idx: int) -> bool:
            if clip_idx <= 0:
                return False
            if (chain_id, clip_idx) in produced_latents:
                return True
            cdir = mc_out_root / chain_id
            return cdir.is_dir() and any(cdir.glob(f"*{clip_idx:05d}*"))

        num_chunks = (total_todo + eff_chunk - 1) // eff_chunk
        for c_idx in range(num_chunks):
            self.raise_if_cancelled()
            chunk = pending[c_idx * eff_chunk : (c_idx + 1) * eff_chunk]
            if c_idx > 0 and h3_profile.two_phase:
                # Unload DiT from previous chunk before Phase 1 reloads TE
                client.free_models()

            staged_items: list[dict[str, Any]] = []
            for local_i, (sel_pos, sc, cplan) in enumerate(chunk):
                self.raise_if_cancelled()
                sid = str(sc.get("scene_id") or f"sc_{sel_pos:04d}")
                chain_id = str(cplan.get("chain_id") or "")
                prev_mc_idx = int(cplan.get("prev_clip_index") or 0)
                save_mc_idx = int(cplan.get("save_clip_index") or 0)
                is_last = bool(cplan.get("is_last_clip", True))
                mc_dir = f"h3_context/{chain_id}" if (use_mc and chain_id) else ""

                # If resuming mid-chain and predecessor clip wasn't in this chunk AND its saved latent isn't on disk,
                # start fresh from clip_index=0 so ComfyUI never errors on a missing latent file.
                will_be_chained = use_mc and prev_mc_idx > 0
                if will_be_chained:
                    in_same_chunk_earlier = any(
                        p_plan.get("chain_id") == chain_id and int(p_plan.get("save_clip_index") or 0) == prev_mc_idx
                        for _p, _s, p_plan in chunk[:local_i]
                    )
                    if not in_same_chunk_earlier and not _has_saved_latent(chain_id, prev_mc_idx):
                        prev_mc_idx = 0
                        will_be_chained = False

                first_cname: str | None = None
                last_cname: str | None = None
                ref_cnames: list[str] = []

                if engine == "ref2va":
                    prompt_txt, ref_rels = self._compile_ref2va_scene_prompt_and_refs(sc, prompt_suffix=prompt_suffix)
                    for r_idx, r_rel in enumerate(ref_rels):
                        rcn = f"h3batch_{sid}_ref_{r_idx}.png"
                        shutil.copy2(self.out_dir / r_rel, comfy_input / rcn)
                        ref_cnames.append(rcn)
                else:
                    img_rel = str(sc.get("image_rel_path") or f"images/{sid}.png")
                    if will_be_chained:
                        # Start comes directly from previous clip's AV latent; optionally pin this scene's PNG as last_frame!
                        if use_next_as_last_frame:
                            last_cname = f"h3batch_{sid}_last.png"
                            shutil.copy2(self.out_dir / img_rel, comfy_input / last_cname)
                    else:
                        first_cname = f"h3batch_{sid}_first.png"
                        shutil.copy2(self.out_dir / img_rel, comfy_input / first_cname)
                        if use_next_as_last_frame and sel_pos + 1 < len(selected):
                            nxt = selected[sel_pos + 1]
                            if nxt.get("chapter_index") == sc.get("chapter_index"):
                                nxt_sid = str(nxt.get("scene_id") or "")
                                nxt_rel = str(nxt.get("image_rel_path") or f"images/{nxt_sid}.png")
                                if nxt_rel and (self.out_dir / nxt_rel).is_file():
                                    last_cname = f"h3batch_{sid}_last.png"
                                    shutil.copy2(self.out_dir / nxt_rel, comfy_input / last_cname)
                    prompt_txt = self._resolve_scene_video_prompt(sc, prompt_suffix=prompt_suffix)

                clip_seed = random.randint(1, 2_000_000_000) if seed < 0 else (int(seed) + sel_pos)
                cache_path = str(cache_dir / f"batch_cond_{sid}.pt")
                staged_items.append(
                    {
                        "sid": sid,
                        "scene": sc,
                        "first_cname": first_cname,
                        "last_cname": last_cname,
                        "ref_cnames": ref_cnames,
                        "prompt": prompt_txt,
                        "seed": clip_seed,
                        "cache_path": cache_path,
                        "chain_id": chain_id,
                        "mc_dir": mc_dir,
                        "prev_mc_idx": prev_mc_idx,
                        "save_mc_idx": save_mc_idx,
                        "is_last": is_last,
                    }
                )

            if h3_profile.two_phase:
                # Batch Phase 1: keep Heretic NVFP4 TE resident across the entire chunk!
                for e_i, item in enumerate(staged_items, start=1):
                    self.raise_if_cancelled()
                    sid = item["sid"]
                    self.set_stage(
                        f"批量编码 ({c_idx + 1}/{num_chunks})",
                        f"分块 {c_idx + 1}/{num_chunks} · 编码 {e_i}/{len(staged_items)}（{sid} · {engine.upper()}）| 总进度 {completed_now}/{total_todo}",
                    )
                    if engine == "ref2va":
                        wf_enc = build_h3_ref2va_encode_workflow(
                            prompt=item["prompt"],
                            reference_images=item["ref_cnames"],
                            width=w,
                            height=h,
                            length=length,
                            clip_name=h3_profile.clip_filename,
                            vae_encode_name=h3_profile.vae_encode_filename,
                            cache_path=item["cache_path"],
                        )
                    else:
                        wf_enc = build_h3_video_encode_workflow(
                            prompt=item["prompt"],
                            width=w,
                            height=h,
                            length=length,
                            first_frame=item["first_cname"],
                            last_frame=item["last_cname"],
                            clip_name=h3_profile.clip_filename,
                            vae_encode_name=h3_profile.vae_encode_filename,
                            cache_path=item["cache_path"],
                        )
                    client.run_workflow(
                        wf_enc,
                        dest_path=None,
                        timeout_s=600,
                        cancel_check=self.raise_if_cancelled,
                    )
                # Free TE ONCE per chunk instead of once per clip!
                client.free_models()

                # Batch Phase 2: keep W6A8 DiT + Turbo LoRA + SOL-VAE resident across the entire chunk!
                for r_i, item in enumerate(staged_items, start=1):
                    self.raise_if_cancelled()
                    sid = item["sid"]
                    sc = item["scene"]
                    vid_rel = f"videos/scenes/{sid}.mp4"
                    dest = self.out_dir / vid_rel
                    tmp_dest = dest.with_suffix(".tmp.mp4")
                    eta_s = None
                    if completed_now > 0:
                        avg = (time.time() - t_batch_start) / completed_now
                        eta_s = avg * (total_todo - completed_now)
                    self.set_progress(completed_now, total_todo, eta_s=eta_s)
                    chain_tag = f" · 连续镜#{item['save_mc_idx']}" if item["mc_dir"] else ""
                    self.set_stage(
                        f"批量渲染 ({completed_now + 1}/{total_todo})",
                        f"分块 {c_idx + 1}/{num_chunks} · 渲染 {sid}（{engine.upper()} · {steps}步{chain_tag}）...",
                    )
                    wf_ren = build_h3_video_render_workflow(
                        cache_path=item["cache_path"],
                        seed=item["seed"],
                        steps=steps,
                        unet_name=h3_profile.unet_filename,
                        lora_name=turbo_lora,
                        extra_lora_name=resolved_extra_lora,
                        extra_lora_strength=extra_lora_strength,
                        shift_video=shift_video,
                        vae_decode_name=h3_profile.vae_decode_filename,
                        vae_audio_name=h3_profile.vae_audio_filename,
                        fps=24.0,
                        filename_prefix=f"video/scene_{sid}",
                        motion_context_dir=item["mc_dir"],
                        prev_clip_index=item["prev_mc_idx"],
                        save_clip_index=item["save_mc_idx"],
                        context_length=context_length,
                        audio_context_length=audio_context_length,
                        geiru_drop=geiru_drop,
                        is_last_clip=item["is_last"],
                    )
                    t_clip = time.time()
                    client.run_workflow(
                        wf_ren,
                        dest_path=tmp_dest,
                        timeout_s=1200,
                        on_tick=lambda el, _sid=sid, _done=completed_now: self.set_stage(
                            f"批量渲染 ({_done + 1}/{total_todo})",
                            f"正在渲染 {_sid}（已耗时 {el:.0f}s · 总完成 {_done}/{total_todo}）...",
                        ),
                        cancel_check=self.raise_if_cancelled,
                    )
                    tmp_dest.replace(dest)
                    Path(item["cache_path"]).unlink(missing_ok=True)
                    if item["mc_dir"]:
                        cleanup_superseded_motion_latents(
                            self.comfy_dir,
                            item["mc_dir"],
                            prev_clip_index=item["prev_mc_idx"],
                            is_last_clip=item["is_last"],
                        )
                    if item["chain_id"] and item["save_mc_idx"] > 0:
                        produced_latents.add((item["chain_id"], item["save_mc_idx"]))
                    ts_now = int(time.time())
                    with self.lock:
                        sc["video_rel_path"] = vid_rel
                        sc["video_url"] = f"/files/{vid_rel}?v={ts_now}"
                    completed_now += 1
                    avg = (time.time() - t_batch_start) / completed_now
                    self.set_progress(completed_now, total_todo, eta_s=avg * (total_todo - completed_now))
                    self._persist_storyboard()
                    self.schedule_drive_sync(include_zip=False)
                    self.append_log(f"批量视频 [{completed_now}/{total_todo}] {sid} 完成（{time.time() - t_clip:.1f}s{chain_tag}）。")
            else:
                # High-VRAM GPU (>=70GB): single pass per clip
                for item in staged_items:
                    self.raise_if_cancelled()
                    sid = item["sid"]
                    sc = item["scene"]
                    vid_rel = f"videos/scenes/{sid}.mp4"
                    dest = self.out_dir / vid_rel
                    tmp_dest = dest.with_suffix(".tmp.mp4")
                    eta_s = None
                    if completed_now > 0:
                        avg = (time.time() - t_batch_start) / completed_now
                        eta_s = avg * (total_todo - completed_now)
                    self.set_progress(completed_now, total_todo, eta_s=eta_s)
                    chain_tag = f" · 连续镜#{item['save_mc_idx']}" if item["mc_dir"] else ""
                    self.set_stage(
                        f"单阶段常驻渲染 ({completed_now + 1}/{total_todo})",
                        f"正在渲染 {sid}（{engine.upper()} · {steps}步{chain_tag}）...",
                    )
                    wf_sp = build_h3_video_singlepass_workflow(
                        prompt=item["prompt"],
                        width=w,
                        height=h,
                        length=length,
                        first_frame=item["first_cname"],
                        last_frame=item["last_cname"],
                        reference_images=item["ref_cnames"],
                        video_engine=engine,
                        seed=item["seed"],
                        steps=steps,
                        unet_name=h3_profile.unet_filename,
                        clip_name=h3_profile.clip_filename,
                        lora_name=turbo_lora,
                        extra_lora_name=resolved_extra_lora,
                        extra_lora_strength=extra_lora_strength,
                        shift_video=shift_video,
                        vae_encode_name=h3_profile.vae_encode_filename,
                        vae_decode_name=h3_profile.vae_decode_filename,
                        vae_audio_name=h3_profile.vae_audio_filename,
                        fps=24.0,
                        filename_prefix=f"video/scene_{sid}",
                        motion_context_dir=item["mc_dir"],
                        prev_clip_index=item["prev_mc_idx"],
                        save_clip_index=item["save_mc_idx"],
                        context_length=context_length,
                        audio_context_length=audio_context_length,
                        geiru_drop=geiru_drop,
                        is_last_clip=item["is_last"],
                    )
                    t_clip = time.time()
                    client.run_workflow(
                        wf_sp,
                        dest_path=tmp_dest,
                        timeout_s=1200,
                        on_tick=lambda el, _sid=sid, _done=completed_now: self.set_stage(
                            f"单阶段常驻渲染 ({_done + 1}/{total_todo})",
                            f"正在渲染 {_sid}（已耗时 {el:.0f}s · 总完成 {_done}/{total_todo}）...",
                        ),
                        cancel_check=self.raise_if_cancelled,
                    )
                    tmp_dest.replace(dest)
                    if item["mc_dir"]:
                        cleanup_superseded_motion_latents(
                            self.comfy_dir,
                            item["mc_dir"],
                            prev_clip_index=item["prev_mc_idx"],
                            is_last_clip=item["is_last"],
                        )
                    if item["chain_id"] and item["save_mc_idx"] > 0:
                        produced_latents.add((item["chain_id"], item["save_mc_idx"]))
                    ts_now = int(time.time())
                    with self.lock:
                        sc["video_rel_path"] = vid_rel
                        sc["video_url"] = f"/files/{vid_rel}?v={ts_now}"
                    completed_now += 1
                    avg = (time.time() - t_batch_start) / completed_now
                    self.set_progress(completed_now, total_todo, eta_s=avg * (total_todo - completed_now))
                    self._persist_storyboard()
                    self.schedule_drive_sync(include_zip=False)
                    self.append_log(f"批量视频 [{completed_now}/{total_todo}] {sid} 完成（{time.time() - t_clip:.1f}s{chain_tag}）。")

        merged_entry = None
        if auto_merge:
            self.set_stage("拼接完整 MP4", "正在使用 ffmpeg 将所有分镜视频拼接为单条完整 MP4...")
            merged_entry = self.merge_chapter_videos(
                chapter_indices=chapter_indices,
                chapter_title_prefix=chapter_title_prefix,
                scene_ids=scene_ids,
            )

        self.set_progress(total_todo, total_todo, eta_s=0)
        return {
            "total_selected": len(selected),
            "rendered_now": completed_now,
            "skipped_done": skipped_done,
            "skipped_no_img": skipped_no_img,
            "merged": merged_entry,
        }

    def run_article_video_job(
        self,
        *,
        title: str = "",
        article_text: str = "",
        shots: list[dict[str, Any]] | None = None,
        refs: list[dict[str, Any]] | None = None,
        target_chars_per_shot: int = 110,
        style_suffix: str = "",
        always_bind_all_refs: bool = True,
        width: int = 640,
        height: int = 832,
        duration_sec: float = 5.0,
        quality_mode: str = "turbo4",
        seed: int = -1,
        continuity_mode: str = "force_chain",
        chain_max_len: int = 5,
        chunk_size: int = 16,
        context_length: str = "22",
        audio_context_length: int = 120,
        geiru_drop: bool = True,
        auto_merge: bool = True,
        extra_lora_name: str = "",
        extra_lora_url: str = "",
        extra_lora_strength: float = 0.8,
    ) -> dict[str, Any]:
        """Turn a full article + user-uploaded reference images (up to 9) directly into one
        continuous MiniMax-H3 Ref2VA + H3 Motion Context audio-video movie and merge via ffmpeg."""
        ts_job = int(time.time())
        clean_title = (title or "").strip() or f"article_movie_{ts_job}"
        safe_slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", clean_title).strip("_")[:40] or f"article_{ts_job}"
        job_slug = f"{safe_slug}_{ts_job}"

        # 1. Stage user-uploaded / server reference images into out_dir & ComfyUI/input
        raw_refs = list(refs or [])[:MAX_H3_REF_IMAGES]
        ref_labels: list[str] = []
        staged_ref_cnames: list[str] = []
        staged_ref_urls: list[str] = []
        comfy_input = self.comfy_dir / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)
        refs_dir = self.out_dir / "videos" / "article_refs" / job_slug
        if raw_refs:
            refs_dir.mkdir(parents=True, exist_ok=True)

        for r_idx, ref in enumerate(raw_refs):
            ref_type = str(ref.get("type") or "").strip().lower()
            label = str(ref.get("label") or "").strip()
            rel_path = str(ref.get("rel_path") or "").strip()
            b64_data = str(ref.get("data") or "").strip()
            dst_png = refs_dir / f"ref_{r_idx + 1:02d}.png"
            cname = f"h3art_{ts_job}_ref_{r_idx + 1:02d}.png"

            if ref_type == "server" and rel_path:
                src_fp = (self.out_dir / rel_path).resolve()
                if not str(src_fp).startswith(str(self.out_dir.resolve())) or not src_fp.is_file():
                    continue
                shutil.copy2(src_fp, dst_png)
            elif b64_data:
                if "," in b64_data:
                    b64_data = b64_data.split(",", 1)[1]
                raw_bytes = normalize_image_to_png(base64.b64decode(b64_data))
                dst_png.write_bytes(raw_bytes)
            else:
                continue

            shutil.copy2(dst_png, comfy_input / cname)
            ref_labels.append(label)
            staged_ref_cnames.append(cname)
            staged_ref_urls.append(f"/files/videos/article_refs/{job_slug}/{dst_png.name}?v={ts_job}")

        # 2. Use pre-edited shots if provided; otherwise split article_text automatically
        shot_list: list[dict[str, Any]] = []
        if shots:
            for i, raw_s in enumerate(shots, start=1):
                p_txt = str(raw_s.get("prompt") or raw_s.get("excerpt") or "").strip()
                if not p_txt:
                    continue
                raw_ridx = raw_s.get("ref_indices")
                ridx_list = (
                    [int(x) for x in raw_ridx if 0 <= int(x) < len(staged_ref_cnames)]
                    if isinstance(raw_ridx, list)
                    else list(range(len(staged_ref_cnames)))
                )
                shot_list.append(
                    {
                        "shot_id": str(raw_s.get("shot_id") or f"art_{i:04d}"),
                        "index": i,
                        "excerpt": str(raw_s.get("excerpt") or ""),
                        "prompt": p_txt,
                        "ref_indices": ridx_list,
                    }
                )
        else:
            shot_list = split_article_into_video_shots(
                article_text,
                ref_labels=ref_labels,
                target_chars_per_shot=target_chars_per_shot,
                style_suffix=style_suffix,
                always_bind_all_refs=always_bind_all_refs,
            )

        if not shot_list:
            raise RuntimeError("文章内容为空或未拆分出有效镜头，请先粘贴文章或上传文档。")

        # Use Ref2VA whenever at least 1 reference image is provided; otherwise FL2VA T2VA
        engine = "ref2va" if staged_ref_cnames else "fl2va"
        cont_mode = (continuity_mode or "force_chain").strip().lower()
        use_mc = cont_mode in ("motion_chain", "force_chain")

        # Build chain plan using ref_indices as virtual character_ids so motion_chain cuts cleanly on cast shifts
        pseudo_scenes = [
            {
                "scene_id": s["shot_id"],
                "chapter_index": 1,
                "character_ids": [f"ref_{idx}" for idx in (s.get("ref_indices") or [])],
            }
            for s in shot_list
        ]
        chain_plan = plan_video_continuity_chains(
            pseudo_scenes,
            continuity_mode=cont_mode,
            chain_max_len=chain_max_len,
        )

        qmode = (quality_mode or "turbo4").strip().lower()
        if engine == "ref2va":
            if qmode == "cinema20":
                steps = 20
                turbo_lora: str | None = None
                shift_video: float | None = None
            else:
                steps = 4
                turbo_lora = H3_REF2VA_LORA_4STEP
                shift_video = 6.0
        else:
            if qmode == "turbo4":
                steps = 4
                turbo_lora = H3_VIDEO_LORA_4STEP
                shift_video = 6.0
            elif qmode == "cinema20":
                steps = 20
                turbo_lora = None
                shift_video = None
            else:
                steps = 8
                turbo_lora = H3_VIDEO_LORA_8STEP
                shift_video = 6.0

        h3_profile = select_h3_video_profile(self.profile.gpu_name, self.profile.vram_mb, variant=engine)
        client, dl_lora = self.ensure_h3_video_ready(
            steps=steps,
            extra_lora_url=extra_lora_url,
            video_engine=engine,
            need_motion_context=use_mc,
        )
        resolved_extra_lora = dl_lora or (extra_lora_name.strip() or None)

        w = max(256, (int(width) // 32) * 32)
        h = max(256, (int(height) // 32) * 32)
        length = snap_h3_frame_count(duration_sec, fps=24)
        eff_chunk = max(1, min(64, int(chunk_size) or 16))
        cache_dir = self.work_dir / "h3_cond_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        out_art_dir = self.out_dir / "videos" / "articles" / job_slug
        out_art_dir.mkdir(parents=True, exist_ok=True)

        total_todo = len(shot_list)
        completed_now = 0
        rendered_clips: list[tuple[str, Path]] = []
        t_start = time.time()
        self.append_log(
            f"开始整篇文章拍电影《{clean_title}》：共 {total_todo} 镜 · 上传参考图 {len(staged_ref_cnames)} 张 · "
            f"引擎={engine.upper()} · 衔接={cont_mode} · 规格 {w}×{h} · {length}帧/{steps}步"
            f"（{'单阶段常驻' if not h3_profile.two_phase else '分块两阶段'}）。"
        )
        self.set_progress(0, total_todo, eta_s=None)

        staged_all: list[dict[str, Any]] = []
        for idx, sh in enumerate(shot_list):
            cplan = chain_plan[idx]
            sid = sh["shot_id"]
            chain_id = f"art_{ts_job}_{cplan.get('chain_id') or 'c1'}"
            mc_dir = f"h3_context/{chain_id}" if use_mc else ""
            prompt_compiled, active_idx = remap_picture_tags(
                sh["prompt"],
                sh.get("ref_indices"),
                len(staged_ref_cnames),
            )
            shot_ref_cnames = [staged_ref_cnames[i] for i in active_idx] if engine == "ref2va" else []
            shot_ref_urls = [staged_ref_urls[i] for i in active_idx] if engine == "ref2va" else []
            clip_seed = random.randint(1, 2_000_000_000) if seed < 0 else (int(seed) + idx)
            staged_all.append(
                {
                    "sid": sid,
                    "shot": sh,
                    "prompt": prompt_compiled,
                    "ref_cnames": shot_ref_cnames,
                    "ref_urls": shot_ref_urls,
                    "seed": clip_seed,
                    "cache_path": str(cache_dir / f"art_cond_{ts_job}_{sid}.pt"),
                    "mc_dir": mc_dir,
                    "prev_mc_idx": int(cplan.get("prev_clip_index") or 0),
                    "save_mc_idx": int(cplan.get("save_clip_index") or 0),
                    "is_last": bool(cplan.get("is_last_clip", True)),
                }
            )

        def _record_finished_clip(item: dict[str, Any], dest: Path, clip_elapsed: float) -> None:
            nonlocal completed_now
            ts_now = int(time.time())
            rel = str(dest.relative_to(self.out_dir)).replace("\\", "/")
            rendered_clips.append((item["sid"], dest))
            entry = {
                "filename": dest.name,
                "prompt": item["prompt"],
                "mode": f"{engine}_chain" if item["mc_dir"] else engine,
                "video_engine": engine,
                "article_title": clean_title,
                "shot_id": item["sid"],
                "excerpt": item["shot"].get("excerpt") or "",
                "width": w,
                "height": h,
                "length": length,
                "duration_sec": round(length / 24.0, 2),
                "steps": steps,
                "quality_mode": qmode,
                "seed": item["seed"],
                "extra_lora": resolved_extra_lora or "",
                "first_frame_url": "",
                "last_frame_in_url": "",
                "ref_urls": item["ref_urls"],
                "latent_chain_dir": item["mc_dir"],
                "latent_clip_index": item["save_mc_idx"],
                "url": f"/files/{rel}?v={ts_now}",
                "rel_path": rel,
                "last_frame_rel_path": "",
                "last_frame_url": "",
                "elapsed_sec": round(clip_elapsed, 2),
            }
            with self.lock:
                self.video_history.insert(0, entry)
            completed_now += 1
            avg = (time.time() - t_start) / completed_now
            self.set_progress(completed_now, total_todo, eta_s=avg * (total_todo - completed_now))
            self._persist_storyboard()
            self.schedule_drive_sync(include_zip=False)
            chain_tag = f" · 连续镜#{item['save_mc_idx']}" if item["mc_dir"] else ""
            self.append_log(f"整篇电影《{clean_title}》[{completed_now}/{total_todo}] {item['sid']} 完成（{clip_elapsed:.1f}s{chain_tag}）。")

        num_chunks = (total_todo + eff_chunk - 1) // eff_chunk
        for c_idx in range(num_chunks):
            self.raise_if_cancelled()
            chunk = staged_all[c_idx * eff_chunk : (c_idx + 1) * eff_chunk]
            if h3_profile.two_phase:
                if c_idx > 0:
                    client.free_models()
                for e_i, item in enumerate(chunk, start=1):
                    self.raise_if_cancelled()
                    self.set_stage(
                        f"整篇编码 ({c_idx + 1}/{num_chunks})",
                        f"《{clean_title}》分块 {c_idx + 1}/{num_chunks} · 编码 {e_i}/{len(chunk)}（{item['sid']}）| 总进度 {completed_now}/{total_todo}",
                    )
                    if engine == "ref2va":
                        wf_enc = build_h3_ref2va_encode_workflow(
                            prompt=item["prompt"],
                            reference_images=item["ref_cnames"],
                            width=w,
                            height=h,
                            length=length,
                            clip_name=h3_profile.clip_filename,
                            vae_encode_name=h3_profile.vae_encode_filename,
                            cache_path=item["cache_path"],
                        )
                    else:
                        wf_enc = build_h3_video_encode_workflow(
                            prompt=item["prompt"],
                            width=w,
                            height=h,
                            length=length,
                            clip_name=h3_profile.clip_filename,
                            vae_encode_name=h3_profile.vae_encode_filename,
                            cache_path=item["cache_path"],
                        )
                    client.run_workflow(wf_enc, dest_path=None, timeout_s=600, cancel_check=self.raise_if_cancelled)
                client.free_models()
                for item in chunk:
                    self.raise_if_cancelled()
                    dest = out_art_dir / f"{item['sid']}.mp4"
                    tmp_dest = dest.with_suffix(".tmp.mp4")
                    chain_tag = f" · 连续镜#{item['save_mc_idx']}" if item["mc_dir"] else ""
                    self.set_stage(
                        f"整篇渲染 ({completed_now + 1}/{total_todo})",
                        f"《{clean_title}》渲染 {item['sid']}（{engine.upper()} · {steps}步{chain_tag}）...",
                    )
                    wf_ren = build_h3_video_render_workflow(
                        cache_path=item["cache_path"],
                        seed=item["seed"],
                        steps=steps,
                        unet_name=h3_profile.unet_filename,
                        lora_name=turbo_lora,
                        extra_lora_name=resolved_extra_lora,
                        extra_lora_strength=extra_lora_strength,
                        shift_video=shift_video,
                        vae_decode_name=h3_profile.vae_decode_filename,
                        vae_audio_name=h3_profile.vae_audio_filename,
                        fps=24.0,
                        filename_prefix=f"video/art_{ts_job}_{item['sid']}",
                        motion_context_dir=item["mc_dir"],
                        prev_clip_index=item["prev_mc_idx"],
                        save_clip_index=item["save_mc_idx"],
                        context_length=context_length,
                        audio_context_length=audio_context_length,
                        geiru_drop=geiru_drop,
                        is_last_clip=item["is_last"],
                    )
                    t_clip = time.time()
                    client.run_workflow(
                        wf_ren,
                        dest_path=tmp_dest,
                        timeout_s=1200,
                        on_tick=lambda el, _sid=item["sid"], _done=completed_now: self.set_stage(
                            f"整篇渲染 ({_done + 1}/{total_todo})",
                            f"《{clean_title}》正在渲染 {_sid}（已耗时 {el:.0f}s · 总完成 {_done}/{total_todo}）...",
                        ),
                        cancel_check=self.raise_if_cancelled,
                    )
                    tmp_dest.replace(dest)
                    Path(item["cache_path"]).unlink(missing_ok=True)
                    if item["mc_dir"]:
                        cleanup_superseded_motion_latents(
                            self.comfy_dir,
                            item["mc_dir"],
                            prev_clip_index=item["prev_mc_idx"],
                            is_last_clip=item["is_last"],
                        )
                    _record_finished_clip(item, dest, time.time() - t_clip)
            else:
                for item in chunk:
                    self.raise_if_cancelled()
                    dest = out_art_dir / f"{item['sid']}.mp4"
                    tmp_dest = dest.with_suffix(".tmp.mp4")
                    chain_tag = f" · 连续镜#{item['save_mc_idx']}" if item["mc_dir"] else ""
                    self.set_stage(
                        f"整篇常驻渲染 ({completed_now + 1}/{total_todo})",
                        f"《{clean_title}》单阶段渲染 {item['sid']}（{engine.upper()} · {steps}步{chain_tag}）...",
                    )
                    wf_sp = build_h3_video_singlepass_workflow(
                        prompt=item["prompt"],
                        width=w,
                        height=h,
                        length=length,
                        reference_images=item["ref_cnames"],
                        video_engine=engine,
                        seed=item["seed"],
                        steps=steps,
                        unet_name=h3_profile.unet_filename,
                        clip_name=h3_profile.clip_filename,
                        lora_name=turbo_lora,
                        extra_lora_name=resolved_extra_lora,
                        extra_lora_strength=extra_lora_strength,
                        shift_video=shift_video,
                        vae_encode_name=h3_profile.vae_encode_filename,
                        vae_decode_name=h3_profile.vae_decode_filename,
                        vae_audio_name=h3_profile.vae_audio_filename,
                        fps=24.0,
                        filename_prefix=f"video/art_{ts_job}_{item['sid']}",
                        motion_context_dir=item["mc_dir"],
                        prev_clip_index=item["prev_mc_idx"],
                        save_clip_index=item["save_mc_idx"],
                        context_length=context_length,
                        audio_context_length=audio_context_length,
                        geiru_drop=geiru_drop,
                        is_last_clip=item["is_last"],
                    )
                    t_clip = time.time()
                    client.run_workflow(
                        wf_sp,
                        dest_path=tmp_dest,
                        timeout_s=1200,
                        on_tick=lambda el, _sid=item["sid"], _done=completed_now: self.set_stage(
                            f"整篇常驻渲染 ({_done + 1}/{total_todo})",
                            f"《{clean_title}》正在渲染 {_sid}（已耗时 {el:.0f}s · 总完成 {_done}/{total_todo}）...",
                        ),
                        cancel_check=self.raise_if_cancelled,
                    )
                    tmp_dest.replace(dest)
                    if item["mc_dir"]:
                        cleanup_superseded_motion_latents(
                            self.comfy_dir,
                            item["mc_dir"],
                            prev_clip_index=item["prev_mc_idx"],
                            is_last_clip=item["is_last"],
                        )
                    _record_finished_clip(item, dest, time.time() - t_clip)

        merged_entry = None
        if auto_merge and rendered_clips:
            self.set_stage("拼接整片 MP4", f"正在用 ffmpeg 将《{clean_title}》的 {len(rendered_clips)} 镜拼接为单条完整有声 MP4...")
            merged_entry = self.merge_clip_files(
                rendered_clips,
                output_label=clean_title,
                total_scenes_in_scope=total_todo,
            )

        return {
            "title": clean_title,
            "total_shots": total_todo,
            "rendered_now": completed_now,
            "ref_count": len(staged_ref_cnames),
            "engine": engine,
            "merged": merged_entry,
        }

    def direct_article_with_llm(
        self,
        *,
        title: str = "",
        article_text: str = "",
        ref_labels: list[str] | None = None,
        style_prompt: str = "",
        target_chars_per_shot: int = 380,
        skip_frontmatter: bool = True,
        llm_tier: str = "auto",
        max_shots: int = 0,
    ) -> list[dict[str, Any]]:
        """Stage 1 of Route A Cinema: run uncensored Qwen Director LLM to refine raw prose
        into coherent, visually vivid film shots with explicit scene-continuity flags."""
        clean_src = strip_frontmatter_for_movie(article_text) if skip_frontmatter else (article_text or "").strip()
        if not clean_src:
            raise RuntimeError("文章正文为空，无法进行 AI 导演分镜精修。")

        dummy_refs = [{"label": lb} for lb in (ref_labels or [])[:MAX_H3_REF_IMAGES]]
        char_groups, _ = group_refs_by_character(dummy_refs)
        eff_style = (style_prompt or "").strip() or DEFAULT_CINEMA_STYLE_PRESET

        # Split article cleanly into ~2400-char narrative blocks for the Director LLM
        chunk_max = max(1400, min(3600, int(target_chars_per_shot or 380) * 5))
        sents = _split_text_to_sentences(clean_src)
        chunks: list[str] = []
        buf = ""
        for s in sents:
            if buf and len(buf) + len(s) > chunk_max:
                chunks.append(buf.strip())
                buf = s
            else:
                buf = f"{buf}{s}" if buf else s
        if buf.strip():
            chunks.append(buf.strip())
        if not chunks:
            chunks = [clean_src]

        shots_per_chunk = max(2, min(6, int(round(chunk_max / max(150, int(target_chars_per_shot or 380))))))
        if max_shots and max_shots > 0:
            max_chunks = max(1, (int(max_shots) + shots_per_chunk - 1) // shots_per_chunk)
            chunks = chunks[:max_chunks]

        self.raise_if_cancelled()
        # Free ComfyUI GPU memory before launching 27B Director LLM
        self.shutdown_comfy()
        subprocess.run(["pkill", "-9", "-f", "main.py --listen"], check=False)
        subprocess.run(["pkill", "-9", "-f", f"llama-server.*--port {self.llama_port}"], check=False)
        time.sleep(1.0)

        ensure_aria2()
        llm_url, llm_filename, llm_label = resolve_director_llm(llm_tier, vram_mb=self.profile.vram_mb)
        self.set_stage("AI 导演精修准备", f"正在启动无审查 {llm_label}，将文章精修为电影级连贯分镜（共 {len(chunks)} 个剧情段）...")
        server_bin, env = setup_llama_server(str(self.work_dir))
        llm_path = self.work_dir / "llm_models" / llm_filename
        download_file(llm_url, str(llm_path))
        self.raise_if_cancelled()

        port = self.llama_port
        base_url = f"http://127.0.0.1:{port}"
        log_fh = open(self.work_dir / f"llama_article_director_{port}.log", "w")
        proc = subprocess.Popen(
            build_llama_server_args(
                str(server_bin),
                str(llm_path),
                port,
                vram_mb=max(15360, self.profile.vram_mb),
                ctx_size=8192,
            ),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        self.active_llama_proc = proc
        directed_shots: list[dict[str, Any]] = []
        bible_chars: dict[str, dict[str, Any]] = {}
        bible_locs: dict[str, dict[str, Any]] = {}
        # Pre-register user-uploaded actor photos in Character Bible so Chunk 1 already sees them
        for g in char_groups:
            cid = _norm_cinema_id(g["label"], "ref_char", g["group_index"] + 1)
            bible_chars[cid] = {
                "id": cid,
                "name": g["label"],
                "ref_index": g["group_index"],
                "appearance": f"Exact facial likeness of uploaded actor photo ref_index={g['group_index']} ({g['label']})",
                "current_outfit": "",
            }
        try:
            t0 = time.time()
            ready = False
            while time.time() - t0 < 240:
                self.raise_if_cancelled()
                if proc.poll() is not None:
                    raise RuntimeError("导演 LLM 服务意外退出，请检查日志")
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=3) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(1.5)
            if not ready:
                raise RuntimeError("等待导演 LLM 启动超时")

            prev_summary = ""
            self.set_progress(0, len(chunks), eta_s=None)
            t_dir = time.time()
            for ci, chunk_txt in enumerate(chunks, start=1):
                self.raise_if_cancelled()
                self.set_stage(
                    f"AI 导演精修分镜 ({ci}/{len(chunks)})",
                    f"正在用 {llm_label} 建角色/场景圣经并精修第 {ci}/{len(chunks)} 段分镜（已产出 {len(directed_shots)} 镜 · {len(bible_locs)} 场景）...",
                )
                msgs = build_cinema_video_director_messages(
                    chunk_text=chunk_txt,
                    character_groups=char_groups,
                    style_prompt=eff_style,
                    target_shots=shots_per_chunk,
                    prev_shot_summary=prev_summary,
                    known_characters=list(bible_chars.values()),
                    known_locations=list(bible_locs.values()),
                )
                payload = {
                    "messages": msgs,
                    "temperature": 0.4,
                    "max_tokens": 3584,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                parsed_bundle: dict[str, Any] = {"characters": [], "locations": [], "shots": []}
                for attempt in range(2):
                    try:
                        raw_out, _toks, _el = stream_chat_completion(
                            base_url,
                            payload,
                            cancel_check=self.raise_if_cancelled,
                            timeout=300,
                        )
                        parsed_bundle = parse_cinema_director_bundle(raw_out, character_groups=char_groups)
                        if parsed_bundle["shots"]:
                            break
                    except Exception as exc:
                        self.append_log(f"导演分镜第 {ci} 段第 {attempt + 1} 次解析重试：{exc}")

                # Merge newly discovered characters & locations into persistent chapter-wide Bibles
                for ch_item in parsed_bundle.get("characters") or []:
                    cid = ch_item["id"]
                    # If this character binds to an uploaded ref_index, also merge any pre-registered placeholder
                    if ch_item.get("ref_index") is not None:
                        for old_cid in list(bible_chars.keys()):
                            if old_cid != cid and bible_chars[old_cid].get("ref_index") == ch_item["ref_index"] and old_cid.startswith("ref_char_"):
                                bible_chars.pop(old_cid, None)
                    if cid not in bible_chars:
                        bible_chars[cid] = dict(ch_item)
                    else:
                        if ch_item.get("ref_index") is not None and bible_chars[cid].get("ref_index") is None:
                            bible_chars[cid]["ref_index"] = ch_item["ref_index"]
                        if ch_item.get("appearance") and not bible_chars[cid].get("appearance"):
                            bible_chars[cid]["appearance"] = ch_item["appearance"]
                        if ch_item.get("current_outfit") and not bible_chars[cid].get("current_outfit"):
                            bible_chars[cid]["current_outfit"] = ch_item["current_outfit"]
                        if ch_item.get("voice_profile") and not bible_chars[cid].get("voice_profile"):
                            bible_chars[cid]["voice_profile"] = ch_item["voice_profile"]

                for loc_item in parsed_bundle.get("locations") or []:
                    lid = loc_item["id"]
                    if lid not in bible_locs:
                        bible_locs[lid] = dict(loc_item)
                    elif loc_item.get("ambient_sound") and not bible_locs[lid].get("ambient_sound"):
                        bible_locs[lid]["ambient_sound"] = loc_item["ambient_sound"]

                parsed_chunk = list(parsed_bundle.get("shots") or [])
                if not parsed_chunk:
                    # Clean visual fallback so a single weird chunk never aborts the whole movie
                    fallback_beats = split_article_into_video_shots(
                        chunk_txt,
                        ref_labels=[g["label"] for g in char_groups],
                        target_chars_per_shot=max(260, int(target_chars_per_shot or 380)),
                        style_suffix=eff_style,
                    )
                    for fb in fallback_beats:
                        parsed_chunk.append(
                            {
                                "excerpt": fb["excerpt"],
                                "location_id": "",
                                "same_scene_as_prev": False,
                                "continuous_camera": False,
                                "shot_size": "",
                                "framing": "",
                                "blocking": "",
                                "dialogue": "",
                                "speaker": "",
                                "character_ids": [],
                                "ref_indices": fb["ref_indices"],
                                "keyframe_prompt": f"{eff_style} {fb['prompt']}",
                                "video_prompt": f"{eff_style} {fb['prompt']}",
                            }
                        )
                for sh in parsed_chunk:
                    idx_n = len(directed_shots) + 1
                    sh["shot_id"] = f"cin_{idx_n:04d}"
                    sh["index"] = idx_n
                    sh["prompt"] = sh["video_prompt"]
                    lid = str(sh.get("location_id") or "").strip()
                    sh["location_name"] = bible_locs[lid]["name"] if lid in bible_locs else ""
                    directed_shots.append(sh)
                    prev_summary = (
                        f"location={lid or 'unknown'} | chars={sh.get('character_ids') or []} | "
                        f"{sh.get('excerpt', '')} | {sh.get('keyframe_prompt', '')[:120]}"
                    )
                    if max_shots and max_shots > 0 and len(directed_shots) >= int(max_shots):
                        break
                avg_c = (time.time() - t_dir) / ci
                self.set_progress(ci, len(chunks), eta_s=avg_c * (len(chunks) - ci))
                if max_shots and max_shots > 0 and len(directed_shots) >= int(max_shots):
                    break
        finally:
            self.active_llama_proc = None
            try:
                proc.terminate()
                proc.wait(timeout=8)
            except Exception:
                proc.kill()
            try:
                log_fh.close()
            except Exception:
                pass

        with self.lock:
            self.article_director_shots = list(directed_shots)
            self.article_director_characters = list(bible_chars.values())
            self.article_director_locations = list(bible_locs.values())
        self.append_log(
            f"AI 导演精修完成：共生成 {len(directed_shots)} 个电影分镜 · "
            f"{len(bible_chars)} 位角色圣经 · {len(bible_locs)} 处物理场景圣经（已跳过非剧情前言）。"
        )
        return directed_shots

    def build_article_cinema_storyboard(
        self,
        *,
        title: str = "",
        article_text: str = "",
        shots: list[dict[str, Any]] | None = None,
        characters: list[dict[str, Any]] | None = None,
        locations: list[dict[str, Any]] | None = None,
        refs: list[dict[str, Any]] | None = None,
        style_prompt: str = "",
        target_chars_per_shot: int = 380,
        skip_frontmatter: bool = True,
        use_director_llm: bool = True,
        style_ref_anchors: bool = True,
        use_turnaround_sheets: bool = True,
        llm_tier: str = "auto",
        width: int = 640,
        height: int = 832,
        seed: int = -1,
        continuity_mode: str = "per_shot_i2v",
        chain_max_len: int = 4,
        max_shots: int = 0,
        reuse_director_script: bool = False,
    ) -> dict[str, Any]:
        """Stage 1 + Stage 2a/2b/2c of Route A Cinema v2 (Human-in-the-Loop Storyboard Gate).

        Builds Character Bible + Location Bible + directed shots (or reuses cached Stage 1 script when
        `reuse_director_script=True`), renders:
        - 2a. Full Cast Anchors (2-step 768x1024 Hero Costume Portrait + 1152x768 3-view turnaround for uploaded actors)
        - 2b. ~1MP Location Anchor Plates
        - 2c. ~1MP Multi-Anchor Keyframes
        Saves full execution context into `self.article_cinema_ctx`, marks `self.article_storyboard_ready = True`,
        frees Qwen-Image VRAM, and stops cleanly BEFORE Stage 3 video rendering so the user can inspect/regenerate cards!
        """
        prev_ctx = dict(self.article_cinema_ctx) if isinstance(self.article_cinema_ctx, dict) else {}
        with self.lock:
            self.article_storyboard_ready = False

        ts_job = int(time.time())
        clean_title = (title or "").strip() or str(prev_ctx.get("clean_title") or "").strip() or f"cinema_movie_{ts_job}"
        safe_slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", clean_title).strip("_")[:40] or f"cinema_{ts_job}"
        job_slug = f"{safe_slug}_{ts_job}"
        eff_style = (style_prompt or "").strip() or DEFAULT_CINEMA_STYLE_PRESET

        raw_refs = list(refs or [])[:MAX_H3_REF_IMAGES]
        # When redrawing from an existing Stage 1 script without re-uploading browser files, recover saved raw refs!
        if reuse_director_script and not raw_refs and prev_ctx:
            prev_groups = list(prev_ctx.get("char_groups") or [])
            prev_rel_lists = list(prev_ctx.get("group_raw_rel_paths") or [])
            for gi, g in enumerate(prev_groups):
                rel_paths = prev_rel_lists[gi] if gi < len(prev_rel_lists) else []
                for rp in rel_paths:
                    if rp and (self.out_dir / rp).is_file():
                        raw_refs.append({"type": "server", "rel_path": rp, "label": str(g.get("label") or "")})
            raw_refs = raw_refs[:MAX_H3_REF_IMAGES]
        char_groups, orig_to_group = group_refs_by_character(raw_refs)

        # Stage 1: Obtain directed film shots + Character & Location Bibles
        if reuse_director_script and not shots:
            cached_shots = list(prev_ctx.get("directed_shots") or self.article_director_shots or [])
            if cached_shots:
                shots = [dict(s) for s in cached_shots]
            if characters is None:
                cached_chars = list(prev_ctx.get("director_chars") or self.article_director_characters or [])
                if cached_chars:
                    characters = [dict(c) for c in cached_chars]
            if locations is None:
                cached_locs = list(prev_ctx.get("director_locs") or self.article_director_locations or [])
                if cached_locs:
                    locations = [dict(l) for l in cached_locs]
            if shots:
                self.append_log(f"复用已有 Stage 1 导演分镜（{len(shots)} 镜），跳过 27B 导演直接按新画风重绘全套角色/场景/剧照...")

        directed_shots: list[dict[str, Any]] = []
        if shots:
            for i, s in enumerate(shots, start=1):
                vp = str(s.get("video_prompt") or s.get("prompt") or s.get("excerpt") or "").strip()
                kf = str(s.get("keyframe_prompt") or vp).strip()
                if not vp:
                    continue
                raw_r = s.get("ref_indices") or []
                mapped_groups: list[int] = []
                if isinstance(raw_r, list):
                    for x in raw_r:
                        xi = int(x)
                        gi = xi if 0 <= xi < len(char_groups) else orig_to_group.get(xi, -1)
                        if 0 <= gi < len(char_groups) and gi not in mapped_groups:
                            mapped_groups.append(gi)
                raw_cids = s.get("character_ids") or []
                clean_cids = [str(c).strip() for c in raw_cids if str(c).strip()] if isinstance(raw_cids, list) else []
                raw_ss = str(s.get("shot_size") or "").strip()
                norm_ss = raw_ss.upper() if (raw_ss and raw_ss.isascii() and len(raw_ss) <= 6) else raw_ss
                directed_shots.append(
                    {
                        "shot_id": str(s.get("shot_id") or f"cin_{i:04d}"),
                        "index": int(s.get("index") or i),
                        "excerpt": str(s.get("excerpt") or ""),
                        "location_id": str(s.get("location_id") or "").strip(),
                        "location_name": str(s.get("location_name") or "").strip(),
                        "same_scene_as_prev": bool(s.get("same_scene_as_prev", False)),
                        "continuous_camera": bool(s.get("continuous_camera", False)),
                        "shot_size": norm_ss,
                        "framing": str(s.get("framing") or "").strip(),
                        "blocking": str(s.get("blocking") or "").strip(),
                        "duration_sec": float(s.get("duration_sec") or 0.0),
                        "dialogue": str(s.get("dialogue") or "").strip(),
                        "speaker": str(s.get("speaker") or "").strip(),
                        "character_ids": clean_cids,
                        "ref_indices": mapped_groups,
                        "keyframe_prompt": kf,
                        "video_prompt": vp,
                        "prompt": vp,
                    }
                )
        elif use_director_llm:
            directed_shots = self.direct_article_with_llm(
                title=clean_title,
                article_text=article_text,
                ref_labels=[g["label"] for g in char_groups],
                style_prompt=eff_style,
                target_chars_per_shot=target_chars_per_shot,
                skip_frontmatter=skip_frontmatter,
                llm_tier=llm_tier,
                max_shots=max_shots,
            )
        else:
            clean_src = strip_frontmatter_for_movie(article_text) if skip_frontmatter else (article_text or "")
            raw_beats = split_article_into_video_shots(
                clean_src,
                ref_labels=[g["label"] for g in char_groups],
                target_chars_per_shot=target_chars_per_shot,
                style_suffix=eff_style,
                max_shots=max_shots,
            )
            for i, b in enumerate(raw_beats, start=1):
                directed_shots.append(
                    {
                        "shot_id": f"cin_{i:04d}",
                        "index": i,
                        "excerpt": b["excerpt"],
                        "location_id": "",
                        "location_name": "",
                        "same_scene_as_prev": i > 1,
                        "continuous_camera": False,
                        "shot_size": "",
                        "framing": "",
                        "blocking": "",
                        "dialogue": "",
                        "speaker": "",
                        "character_ids": [],
                        "ref_indices": b["ref_indices"],
                        "keyframe_prompt": f"{eff_style} {b['prompt']}",
                        "video_prompt": f"{eff_style} {b['prompt']}",
                        "prompt": f"{eff_style} {b['prompt']}",
                    }
                )

        if not directed_shots:
            raise RuntimeError("未能生成有效电影分镜，请检查文章内容。")

        # Resolve Character Bible & Location Bible (explicit args -> cached from Director LLM)
        director_chars = [dict(c) for c in (characters if characters is not None else (self.article_director_characters or []))]
        # Re-align ref_index after alias-merging char_groups (e.g. "张若贞" + "张若贞/林娘子" merged into group 0!)
        if char_groups and director_chars:
            for ch in director_chars:
                cname_m = str(ch.get("name") or "").strip()
                matched_g = _match_uploaded_ref_group(cname_m, char_groups) if cname_m else None
                if matched_g is not None:
                    ch["ref_index"] = matched_g
                elif ch.get("ref_index") is not None:
                    old_ri = int(ch["ref_index"])
                    if old_ri in orig_to_group:
                        ch["ref_index"] = orig_to_group[old_ri]
                    elif old_ri >= len(char_groups):
                        ch["ref_index"] = None
        director_locs = [dict(l) for l in (locations if locations is not None else (self.article_director_locations or []))]
        char_meta_map: dict[str, dict[str, Any]] = {str(c.get("id") or ""): dict(c) for c in director_chars if c.get("id")}
        loc_meta_map: dict[str, dict[str, Any]] = {str(l.get("id") or ""): dict(l) for l in director_locs if l.get("id")}

        # Backfill location_name on shots when caller supplied locations separately
        for sh in directed_shots:
            lid = str(sh.get("location_id") or "").strip()
            if lid and not sh.get("location_name") and lid in loc_meta_map:
                sh["location_name"] = str(loc_meta_map[lid].get("name") or "")

        with self.lock:
            self.article_director_shots = [dict(s) for s in directed_shots]
            self.article_director_characters = list(director_chars)
            self.article_director_locations = list(director_locs)

        chain_plan = plan_cinema_shot_chains(
            directed_shots,
            continuity_mode=continuity_mode,
            chain_max_len=chain_max_len,
        )

        # Stage 2: Qwen-Image-2.1-Omni Full Cast Anchors + Location Plates + ~1MP Multi-Anchor Keyframes
        w = max(256, (int(width) // 32) * 32)
        h = max(256, (int(height) // 32) * 32)
        kf_w, kf_h = compute_cinema_keyframe_size(w, h)
        anchor_w, anchor_h = (1152, 768) if use_turnaround_sheets else (768, 1024)
        comfy_input = self.comfy_dir / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)
        refs_dir = self.out_dir / "videos" / "article_refs" / job_slug
        refs_dir.mkdir(parents=True, exist_ok=True)
        loc_dir = self.out_dir / "videos" / "cinema_locations" / job_slug
        loc_dir.mkdir(parents=True, exist_ok=True)
        kf_dir = self.out_dir / "videos" / "cinema_keyframes" / job_slug
        kf_dir.mkdir(parents=True, exist_ok=True)

        # Save raw uploaded photos grouped per character
        group_raw_cnames: list[list[str]] = []
        group_raw_rel_paths: list[list[str]] = []
        for g in char_groups:
            cnames: list[str] = []
            rpaths: list[str] = []
            for j, ref in enumerate(g["items"], start=1):
                dst_png = refs_dir / f"raw_g{g['group_index'] + 1:02d}_{j:02d}.png"
                cname = f"cin_{ts_job}_raw_g{g['group_index'] + 1:02d}_{j:02d}.png"
                rtype = str(ref.get("type") or "").strip().lower()
                rpath = str(ref.get("rel_path") or "").strip()
                b64 = str(ref.get("data") or "").strip()
                if rtype == "server" and rpath:
                    src_fp = (self.out_dir / rpath).resolve()
                    if not str(src_fp).startswith(str(self.out_dir.resolve())) or not src_fp.is_file():
                        continue
                    shutil.copy2(src_fp, dst_png)
                elif b64:
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    dst_png.write_bytes(normalize_image_to_png(base64.b64decode(b64)))
                else:
                    continue
                shutil.copy2(dst_png, comfy_input / cname)
                cnames.append(cname)
                rpaths.append(str(dst_png.relative_to(self.out_dir)).replace("\\", "/"))
            group_raw_cnames.append(cnames)
            group_raw_rel_paths.append(rpaths)

        turnaround_tag = "角色三视图定妆表" if use_turnaround_sheets else "全角色定妆照"
        self.set_stage("准备生图精绘引擎", f"正在就绪 Qwen-Image-2.1-Omni（{turnaround_tag} + 场景母图 + {kf_w}×{kf_h} 百万像素剧照）...")
        img_client = self.ensure_comfy_ready()

        # 2a. Full Cast Anchors: user-uploaded actor groups + auto-generated fixed portraits/turnarounds for all other cast!
        styled_anchor_cnames: list[str] = []
        styled_anchor_entries: list[dict[str, Any]] = []
        anchor_records: list[dict[str, Any]] = []
        char_anchor_map: dict[str, str] = {}
        char_face_map: dict[str, str] = {}

        try:
            for g_idx, g in enumerate(char_groups):
                self.raise_if_cancelled()
                raw_cnames = group_raw_cnames[g_idx]
                if not raw_cnames:
                    styled_anchor_cnames.append("")
                    continue
                matched_chars = [c for c in director_chars if c.get("ref_index") == g_idx]
                matched_meta = matched_chars[0] if matched_chars else None
                anchor_id = str((matched_meta or {}).get("id") or f"ref_g{g_idx + 1:02d}")
                bound_cids = [str(c["id"]) for c in matched_chars if c.get("id")]
                outfit_hint = next(
                    (str(c.get("current_outfit") or "").strip() for c in matched_chars if str(c.get("current_outfit") or "").strip()),
                    "",
                )

                if not style_ref_anchors:
                    styled_anchor_cnames.append(raw_cnames[0])
                    raw_dst = refs_dir / f"raw_g{g_idx + 1:02d}_01.png"
                    if raw_dst.is_file():
                        rel_raw = str(raw_dst.relative_to(self.out_dir)).replace("\\", "/")
                        entry_idx = len(styled_anchor_entries)
                        styled_anchor_entries.append(
                            {
                                "id": anchor_id,
                                "label": g["label"],
                                "source": "uploaded_raw",
                                "is_turnaround": False,
                                "prompt": "",
                                "url": _files_url(rel_raw, ts_job),
                                "rel_path": rel_raw,
                            }
                        )
                        anchor_records.append(
                            {
                                "id": anchor_id,
                                "label": g["label"],
                                "source": "uploaded_raw",
                                "is_turnaround": False,
                                "prompt": "",
                                "group_index": g_idx,
                                "raw_cnames": list(raw_cnames),
                                "char_ids": bound_cids,
                                "dst_path": str(refs_dir / f"styled_g{g_idx + 1:02d}.png"),
                                "comfy_cname": raw_cnames[0],
                                "entry_index": entry_idx,
                            }
                        )
                    continue

                voice_hint = next(
                    (str(c.get("voice_profile") or "").strip() for c in matched_chars if str(c.get("voice_profile") or "").strip()),
                    "",
                )
                app_hint = next(
                    (str(c.get("appearance") or "").strip() for c in matched_chars if str(c.get("appearance") or "").strip()),
                    "",
                )
                anchor_seed = random.randint(1, 2_000_000_000) if seed < 0 else (int(seed) + 100 + g_idx)
                dst_styled = refs_dir / f"styled_g{g_idx + 1:02d}.png"
                face_dst = refs_dir / f"styled_g{g_idx + 1:02d}_face.png"
                face_cname = ""

                if use_turnaround_sheets:
                    # 2-Step High-Fidelity Anchor:
                    # Step A: Full-frame 768x1024 Hero Costume Beauty Portrait directly from ALL uploaded raw photos (ref_resolution=768)
                    #         -> maximizes facial pixels & 1:1 likeness with zero 3-panel shrinkage!
                    self.set_stage(
                        f"主角高清定妆特写 ({g_idx + 1}/{len(char_groups)})",
                        f"正在为「{g['label']}」精绘 768×1024 高还原古装定妆主图（融合 {len(raw_cnames)} 张原照锁五官 · 绝美光影）...",
                    )
                    hero_prompt = _build_cinema_character_anchor_prompt(
                        label=g["label"],
                        use_turnaround_sheets=False,
                        raw_ref_count=len(raw_cnames),
                        appearance=app_hint,
                        outfit=outfit_hint,
                        voice_profile=voice_hint,
                    )
                    wf_hero = build_img2img_workflow(
                        prompt=hero_prompt,
                        reference_images=raw_cnames,
                        width=768,
                        height=1024,
                        i2i_mode="omni",
                        seed=anchor_seed,
                        backend=self.profile.backend,
                        unet_name=self.profile.unet_filename,
                        steps=8,
                        cfg=1.0,
                        ref_resolution=768,
                        filename_prefix=f"cin_hero_{ts_job}_g{g_idx + 1:02d}",
                    )
                    img_client.run_workflow(wf_hero, dest_path=face_dst, timeout_s=300, cancel_check=self.raise_if_cancelled)
                    face_cname = f"cin_{ts_job}_face_g{g_idx + 1:02d}.png"
                    shutil.copy2(face_dst, comfy_input / face_cname)
                    for bcid in bound_cids:
                        char_face_map[bcid] = face_cname

                    # Step B: 1152x768 3-View Turnaround anchored on [Hero Portrait, *raw_cnames] (ref_resolution=768)
                    self.set_stage(
                        f"主角三视图定妆 ({g_idx + 1}/{len(char_groups)})",
                        f"正在基于高清主图为「{g['label']}」生成正/侧/背三视图（1152×768 · 锁定服饰发簪背影）...",
                    )
                    anchor_prompt = _build_cinema_character_anchor_prompt(
                        label=g["label"],
                        use_turnaround_sheets=True,
                        raw_ref_count=len(raw_cnames),
                        appearance=app_hint,
                        outfit=outfit_hint,
                        voice_profile=voice_hint,
                        hero_portrait_first=True,
                    )
                    wf_anchor = build_img2img_workflow(
                        prompt=anchor_prompt,
                        reference_images=[face_cname, *raw_cnames],
                        width=anchor_w,
                        height=anchor_h,
                        i2i_mode="omni",
                        seed=anchor_seed + 17,
                        backend=self.profile.backend,
                        unet_name=self.profile.unet_filename,
                        steps=8,
                        cfg=1.0,
                        ref_resolution=768,
                        filename_prefix=f"cin_anchor_{ts_job}_g{g_idx + 1:02d}",
                    )
                    img_client.run_workflow(wf_anchor, dest_path=dst_styled, timeout_s=300, cancel_check=self.raise_if_cancelled)
                else:
                    self.set_stage(
                        f"主角古装定妆 ({g_idx + 1}/{len(char_groups)})",
                        f"正在为「{g['label']}」生成 768×1024 高还原古装定妆照（融合 {len(raw_cnames)} 张原照锁五官）...",
                    )
                    anchor_prompt = _build_cinema_character_anchor_prompt(
                        label=g["label"],
                        use_turnaround_sheets=False,
                        raw_ref_count=len(raw_cnames),
                        appearance=app_hint,
                        outfit=outfit_hint,
                        voice_profile=voice_hint,
                    )
                    wf_anchor = build_img2img_workflow(
                        prompt=anchor_prompt,
                        reference_images=raw_cnames,
                        width=anchor_w,
                        height=anchor_h,
                        i2i_mode="omni",
                        seed=anchor_seed,
                        backend=self.profile.backend,
                        unet_name=self.profile.unet_filename,
                        steps=8,
                        cfg=1.0,
                        ref_resolution=768,
                        filename_prefix=f"cin_anchor_{ts_job}_g{g_idx + 1:02d}",
                    )
                    img_client.run_workflow(wf_anchor, dest_path=dst_styled, timeout_s=300, cancel_check=self.raise_if_cancelled)

                styled_cname = f"cin_{ts_job}_styled_g{g_idx + 1:02d}.png"
                shutil.copy2(dst_styled, comfy_input / styled_cname)
                styled_anchor_cnames.append(styled_cname)
                rel_styled = str(dst_styled.relative_to(self.out_dir)).replace("\\", "/")
                entry_idx = len(styled_anchor_entries)
                styled_anchor_entries.append(
                    {
                        "id": anchor_id,
                        "label": g["label"],
                        "source": "uploaded_styled",
                        "is_turnaround": bool(use_turnaround_sheets),
                        "voice_profile": voice_hint,
                        "prompt": anchor_prompt,
                        "url": _files_url(rel_styled, ts_job),
                        "rel_path": rel_styled,
                    }
                )
                anchor_records.append(
                    {
                        "id": anchor_id,
                        "label": g["label"],
                        "source": "uploaded_styled",
                        "is_turnaround": bool(use_turnaround_sheets),
                        "voice_profile": voice_hint,
                        "appearance": app_hint,
                        "outfit": outfit_hint,
                        "prompt": anchor_prompt,
                        "group_index": g_idx,
                        "raw_cnames": list(raw_cnames),
                        "char_ids": bound_cids,
                        "dst_path": str(dst_styled),
                        "comfy_cname": styled_cname,
                        "face_dst_path": str(face_dst) if face_cname else "",
                        "face_cname": face_cname,
                        "entry_index": entry_idx,
                    }
                )
                self.append_log(
                    f"主角古装定妆完成：「{g['label']}」（{'768×1024 高清特写主图 + 1152×768 三视图' if use_turnaround_sheets else '768×1024 高清古装主图'}，融合 {len(raw_cnames)} 张原照 1:1 锁脸）。"
                )

            # Map Director characters bound to user-uploaded ref_index -> styled_anchor_cnames
            char_counts: dict[str, int] = {}
            for sh in directed_shots:
                for cid in (sh.get("character_ids") or []):
                    char_counts[cid] = char_counts.get(cid, 0) + 1

            auto_cast_todo: list[dict[str, Any]] = []
            for ch in director_chars:
                cid = str(ch.get("id") or "").strip()
                if not cid:
                    continue
                ridx = ch.get("ref_index")
                if ridx is not None and 0 <= int(ridx) < len(styled_anchor_cnames) and styled_anchor_cnames[int(ridx)]:
                    char_anchor_map[cid] = styled_anchor_cnames[int(ridx)]
                elif char_counts.get(cid, 0) > 0:
                    auto_cast_todo.append(ch)

            # Prioritize most frequent auto-cast characters (up to 12 per job)
            auto_cast_todo.sort(key=lambda c: -char_counts.get(str(c.get("id") or ""), 0))
            auto_cast_todo = auto_cast_todo[:12]
            auto_cast_count = 0
            for ai, ch in enumerate(auto_cast_todo, start=1):
                self.raise_if_cancelled()
                cid = str(ch["id"])
                cname_zh = str(ch.get("name") or cid)
                self.set_stage(
                    f"配角统一建档 ({ai}/{len(auto_cast_todo)})",
                    f"正在为「{cname_zh}」生成{'三视图定妆表（1152×768）' if use_turnaround_sheets else '全片固定角色定妆卡'}（防止抽卡换脸）...",
                )
                app_txt = str(ch.get("appearance") or f"Authentic Chinese Song dynasty character {cname_zh}").strip()
                out_txt = str(ch.get("current_outfit") or "Authentic Song dynasty period attire").strip()
                auto_prompt = _build_cinema_character_anchor_prompt(
                    label=cname_zh,
                    use_turnaround_sheets=use_turnaround_sheets,
                    raw_ref_count=0,
                    appearance=app_txt,
                    outfit=out_txt,
                    voice_profile=str(ch.get("voice_profile") or "").strip(),
                )
                auto_seed = random.randint(1, 2_000_000_000) if seed < 0 else (int(seed) + 300 + ai)
                wf_auto = build_t2i_workflow(
                    prompt=auto_prompt,
                    width=anchor_w,
                    height=anchor_h,
                    seed=auto_seed,
                    backend=self.profile.backend,
                    unet_name=self.profile.unet_filename,
                    steps=8,
                    cfg=1.0,
                    filename_prefix=f"cin_cast_{ts_job}_{cid}",
                )
                dst_auto = refs_dir / f"cast_{cid}.png"
                img_client.run_workflow(wf_auto, dest_path=dst_auto, timeout_s=300, cancel_check=self.raise_if_cancelled)
                auto_cname = f"cin_{ts_job}_cast_{cid}.png"
                shutil.copy2(dst_auto, comfy_input / auto_cname)
                char_anchor_map[cid] = auto_cname
                face_auto_dst = refs_dir / f"cast_{cid}_face.png"
                face_auto_cname = ""
                if use_turnaround_sheets and extract_turnaround_front_crop(dst_auto, face_auto_dst):
                    face_auto_cname = f"cin_{ts_job}_cast_{cid}_face.png"
                    shutil.copy2(face_auto_dst, comfy_input / face_auto_cname)
                    char_face_map[cid] = face_auto_cname
                auto_cast_count += 1
                rel_auto = str(dst_auto.relative_to(self.out_dir)).replace("\\", "/")
                entry_idx = len(styled_anchor_entries)
                voice_auto = str(ch.get("voice_profile") or "").strip()
                styled_anchor_entries.append(
                    {
                        "id": cid,
                        "label": cname_zh,
                        "source": "auto_bible",
                        "is_turnaround": bool(use_turnaround_sheets),
                        "voice_profile": voice_auto,
                        "prompt": auto_prompt,
                        "url": _files_url(rel_auto, ts_job),
                        "rel_path": rel_auto,
                    }
                )
                anchor_records.append(
                    {
                        "id": cid,
                        "label": cname_zh,
                        "source": "auto_bible",
                        "is_turnaround": bool(use_turnaround_sheets),
                        "voice_profile": voice_auto,
                        "prompt": auto_prompt,
                        "group_index": None,
                        "raw_cnames": [],
                        "char_ids": [cid],
                        "dst_path": str(dst_auto),
                        "comfy_cname": auto_cname,
                        "face_dst_path": str(face_auto_dst) if face_auto_cname else "",
                        "face_cname": face_auto_cname,
                        "entry_index": entry_idx,
                    }
                )
                self.append_log(f"配角固定角色卡完成：「{cname_zh}」（全片出场统一锁脸与服饰）。")

            with self.lock:
                self.article_styled_anchors = list(styled_anchor_entries)

            # 2b. Full Location Anchor Plates (场景母图, ~1MP) so every scene has real Song-dynasty environment!
            used_loc_ids: list[str] = []
            for sh in directed_shots:
                lid = str(sh.get("location_id") or "").strip()
                if lid and lid in loc_meta_map and lid not in used_loc_ids:
                    used_loc_ids.append(lid)
            used_loc_ids = used_loc_ids[:16]

            loc_plate_map: dict[str, str] = {}
            loc_plate_entries: list[dict[str, Any]] = []
            for li, lid in enumerate(used_loc_ids, start=1):
                self.raise_if_cancelled()
                loc_info = loc_meta_map[lid]
                lname = str(loc_info.get("name") or lid)
                self.set_stage(
                    f"绘制场景母图 ({li}/{len(used_loc_ids)})",
                    f"正在精绘「{lname}」高清空镜场景母图（{kf_w}×{kf_h} · 锁定建筑、景深与自然光影）...",
                )
                env_prompt = str(loc_info.get("environment_prompt") or "").strip()
                tod = str(loc_info.get("time_of_day") or "").strip()
                tod_clause = f"Authentic {tod} natural lighting. " if tod else ""
                plate_prompt = (
                    f"Photorealistic live-action Chinese Song dynasty historical cinema empty location establishing shot: {env_prompt}. "
                    f"{tod_clause}Rich authentic architectural materials, depth of field, grounded environmental props, 35mm cinema photography. "
                    "Empty location with strictly zero people, no characters, no modern objects, no artificial oversaturated yellow filter."
                )
                loc_seed = random.randint(1, 2_000_000_000) if seed < 0 else (int(seed) + 600 + li)
                wf_loc = build_t2i_workflow(
                    prompt=plate_prompt,
                    width=kf_w,
                    height=kf_h,
                    seed=loc_seed,
                    backend=self.profile.backend,
                    unet_name=self.profile.unet_filename,
                    steps=8,
                    cfg=1.0,
                    filename_prefix=f"cin_loc_{ts_job}_{lid}",
                )
                dst_loc = loc_dir / f"{lid}.png"
                img_client.run_workflow(wf_loc, dest_path=dst_loc, timeout_s=300, cancel_check=self.raise_if_cancelled)
                loc_cname = f"cin_{ts_job}_loc_{lid}.png"
                shutil.copy2(dst_loc, comfy_input / loc_cname)
                loc_plate_map[lid] = loc_cname
                rel_loc = str(dst_loc.relative_to(self.out_dir)).replace("\\", "/")
                loc_plate_entries.append(
                    {
                        "id": lid,
                        "label": lname,
                        "time_of_day": tod,
                        "ambient_sound": str(loc_info.get("ambient_sound") or "").strip(),
                        "prompt": plate_prompt,
                        "url": _files_url(rel_loc, ts_job),
                        "rel_path": rel_loc,
                    }
                )
                self.append_log(f"场景母图完成：「{lname}」（{kf_w}×{kf_h}）。")

            with self.lock:
                self.article_location_plates = list(loc_plate_entries)

            # 2c. Paint ~1MP Multi-Anchor Qwen-Image-2.1 Keyframes (100% of shots in per_shot_i2v / fl2va_bridge!)
            opener_indices = [i for i, cp in enumerate(chain_plan) if cp.get("needs_keyframe")]
            keyframe_cnames: dict[int, str] = {}
            keyframe_urls: dict[int, str] = {}
            keyframe_entries: list[dict[str, Any]] = []
            self.set_progress(0, max(1, len(opener_indices)), eta_s=None)
            for kf_n, shot_i in enumerate(opener_indices, start=1):
                self.raise_if_cancelled()
                sh = directed_shots[shot_i]
                sid = sh["shot_id"]
                loc_tag = f" · {sh['location_name']}" if sh.get("location_name") else ""
                self.set_stage(
                    f"绘制高清电影剧照 ({kf_n}/{len(opener_indices)})",
                    f"正在用 Qwen-Image-2.1 精绘 {sid}（{kf_w}×{kf_h}{loc_tag} · 锁角色/场景/前镜延续）...",
                )
                prev_kf_cname: str | None = None
                if shot_i > 0 and bool(sh.get("same_scene_as_prev", False)):
                    prev_sh = directed_shots[shot_i - 1]
                    cur_lid = str(sh.get("location_id") or "").strip()
                    prev_lid = str(prev_sh.get("location_id") or "").strip()
                    if (not cur_lid or not prev_lid or cur_lid == prev_lid) and (shot_i - 1) in keyframe_cnames:
                        prev_kf_cname = keyframe_cnames[shot_i - 1]

                kf_prompt, active_ref_cnames = bind_cinema_keyframe_prompt_and_refs(
                    sh,
                    char_anchor_map=char_anchor_map,
                    group_anchor_cnames=styled_anchor_cnames,
                    loc_plate_map=loc_plate_map,
                    prev_keyframe_cname=prev_kf_cname,
                    style_prompt=eff_style,
                    char_meta_map=char_meta_map,
                    char_face_map=char_face_map,
                )
                kf_seed = random.randint(1, 2_000_000_000) if seed < 0 else (int(seed) + 1000 + shot_i)
                if active_ref_cnames:
                    wf_kf = build_anchored_workflow(
                        prompt=kf_prompt,
                        reference_images=active_ref_cnames,
                        width=kf_w,
                        height=kf_h,
                        seed=kf_seed,
                        backend=self.profile.backend,
                        unet_name=self.profile.unet_filename,
                        steps=8,
                        cfg=1.0,
                        ref_resolution=640,
                        filename_prefix=f"cin_kf_{ts_job}_{sid}",
                    )
                else:
                    wf_kf = build_t2i_workflow(
                        prompt=kf_prompt,
                        width=kf_w,
                        height=kf_h,
                        seed=kf_seed,
                        backend=self.profile.backend,
                        unet_name=self.profile.unet_filename,
                        steps=8,
                        cfg=1.0,
                        filename_prefix=f"cin_kf_{ts_job}_{sid}",
                    )
                dst_kf = kf_dir / f"{sid}_kf.png"
                img_client.run_workflow(wf_kf, dest_path=dst_kf, timeout_s=300, cancel_check=self.raise_if_cancelled)
                kf_cname = f"cin_{ts_job}_kf_{sid}.png"
                shutil.copy2(dst_kf, comfy_input / kf_cname)
                keyframe_cnames[shot_i] = kf_cname
                rel_kf = str(dst_kf.relative_to(self.out_dir)).replace("\\", "/")
                kf_url = _files_url(rel_kf, ts_job)
                keyframe_urls[shot_i] = kf_url
                keyframe_entries.append(
                    {
                        "shot_id": sid,
                        "index": int(sh.get("index") or (shot_i + 1)),
                        "excerpt": sh.get("excerpt") or "",
                        "dialogue": sh.get("dialogue") or "",
                        "speaker": sh.get("speaker") or "",
                        "shot_size": sh.get("shot_size") or "",
                        "blocking": sh.get("blocking") or "",
                        "duration_sec": choose_cinema_shot_duration(sh, base_duration_sec=5.0, dynamic_duration=True),
                        "location_id": sh.get("location_id") or "",
                        "location_name": sh.get("location_name") or "",
                        "keyframe_prompt": sh.get("keyframe_prompt") or "",
                        "video_prompt": sh.get("video_prompt") or "",
                        "same_scene_as_prev": bool(sh.get("same_scene_as_prev", False)),
                        "url": kf_url,
                        "rel_path": rel_kf,
                    }
                )
                with self.lock:
                    self.article_keyframes = list(keyframe_entries)
                self.set_progress(kf_n, len(opener_indices), eta_s=None)
        finally:
            # Free Qwen-Image VRAM cleanly whether stopping at Storyboard Gate or continuing to Stage 3
            img_client.free_models()

        ctx = {
            "ts_job": ts_job,
            "clean_title": clean_title,
            "job_slug": job_slug,
            "eff_style": eff_style,
            "width": w,
            "height": h,
            "kf_w": kf_w,
            "kf_h": kf_h,
            "seed": seed,
            "continuity_mode": continuity_mode,
            "chain_max_len": chain_max_len,
            "style_ref_anchors": bool(style_ref_anchors),
            "use_turnaround_sheets": bool(use_turnaround_sheets),
            "char_groups": char_groups,
            "group_raw_cnames": group_raw_cnames,
            "group_raw_rel_paths": group_raw_rel_paths,
            "director_chars": director_chars,
            "director_locs": director_locs,
            "char_meta_map": char_meta_map,
            "loc_meta_map": loc_meta_map,
            "directed_shots": directed_shots,
            "chain_plan": chain_plan,
            "opener_indices": opener_indices,
            "styled_anchor_cnames": styled_anchor_cnames,
            "styled_anchor_entries": styled_anchor_entries,
            "anchor_records": anchor_records,
            "char_anchor_map": char_anchor_map,
            "char_face_map": char_face_map,
            "auto_cast_count": auto_cast_count,
            "loc_plate_map": loc_plate_map,
            "loc_plate_entries": loc_plate_entries,
            "keyframe_cnames": keyframe_cnames,
            "keyframe_urls": keyframe_urls,
            "keyframe_entries": keyframe_entries,
            "rendered_clip_rel_map": {},
            "last_stage3_config": {},
            "refs_dir": str(refs_dir),
            "loc_dir": str(loc_dir),
            "kf_dir": str(kf_dir),
        }
        with self.lock:
            self.article_cinema_ctx = ctx
            self.article_storyboard_ready = True
        self._persist_cinema_project()
        self.schedule_drive_sync(include_zip=False)

        self.append_log(
            f"高清电影故事板已就绪：{len(styled_anchor_entries)} 位角色卡 · {len(loc_plate_entries)} 处场景母图 · "
            f"{len(opener_indices)} 张 {kf_w}×{kf_h} 百万像素剧照（可逐张审查或单独重绘，确认后一键拍片）。"
        )
        return {
            "title": clean_title,
            "storyboard_ready": True,
            "shot_count": len(directed_shots),
            "character_count": len(styled_anchor_entries),
            "styled_anchors": len(styled_anchor_entries),
            "auto_cast_anchors": auto_cast_count,
            "location_count": len(loc_plate_entries),
            "location_plates": len(loc_plate_entries),
            "keyframe_count": len(keyframe_entries),
            "keyframes_rendered": len(opener_indices),
            "keyframe_size": f"{kf_w}x{kf_h}",
            "use_turnaround_sheets": bool(use_turnaround_sheets),
        }

    def regenerate_article_cinema_asset(
        self,
        *,
        asset_type: str,
        asset_id: str,
        prompt: str = "",
        video_prompt: str = "",
        seed: int = -1,
    ) -> dict[str, Any]:
        """Single-card regenerate for Storyboard Gate: redraws ONLY one character anchor/turnaround,
        one 1MP Location Anchor Plate, or one 1MP multi-anchor shot keyframe without re-running the pipeline."""
        atype = str(asset_type or "").strip().lower()
        aid = str(asset_id or "").strip()
        if atype not in ("character", "location", "keyframe"):
            raise ValueError(f"不支持的资产类型：{asset_type}")
        if not aid:
            raise ValueError("缺少 asset_id")
        if not self.article_cinema_ctx or not self.article_cinema_ctx.get("directed_shots"):
            raise RuntimeError("尚未生成高清故事板，请先生成角色、场景与剧照故事板。")

        ctx = self.article_cinema_ctx
        self._ensure_cinema_comfy_inputs(ctx)
        comfy_input = self.comfy_dir / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)
        ts_regen = int(time.time() * 1000)
        parsed_seed = _parse_seed_value(seed, default=-1)
        eff_seed = random.randint(1, 2_000_000_000) if parsed_seed < 0 else parsed_seed
        kf_w, kf_h = int(ctx["kf_w"]), int(ctx["kf_h"])

        self.set_stage("单卡局部重绘", f"正在重绘 {atype} 资产「{aid}」...")
        img_client = self.ensure_comfy_ready()
        try:
            if atype == "character":
                anchor_records: list[dict[str, Any]] = ctx["anchor_records"]
                rec = next(
                    (
                        r
                        for r in anchor_records
                        if r.get("id") == aid
                        or r.get("label") == aid
                        or aid in (r.get("char_ids") or [])
                    ),
                    None,
                )
                if rec is None:
                    raise ValueError(f"未找到角色定妆卡：{aid}")

                is_turnaround = bool(rec.get("is_turnaround", ctx.get("use_turnaround_sheets", False)))
                aw, ah = (1152, 768) if is_turnaround else (768, 1024)
                raw_cnames = list(rec.get("raw_cnames") or [])
                new_prompt = (prompt or "").strip() or str(rec.get("prompt") or "").strip()
                if not new_prompt:
                    new_prompt = _build_cinema_character_anchor_prompt(
                        label=str(rec.get("label") or rec["id"]),
                        use_turnaround_sheets=is_turnaround,
                        raw_ref_count=len(raw_cnames),
                    )

                dst_path = Path(rec["dst_path"])
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                face_map = ctx.setdefault("char_face_map", {})
                new_fcname = ""
                face_dst = dst_path.with_name(f"{dst_path.stem}_face.png")

                if raw_cnames and rec.get("source") in ("uploaded_styled", "uploaded_raw"):
                    if is_turnaround:
                        # 2-Step High-Fidelity Regen: 768x1024 Hero Portrait first, then 1152x768 3-View Turnaround!
                        hero_regen_prompt = (
                            (prompt or "").strip()
                            or _build_cinema_character_anchor_prompt(
                                label=str(rec.get("label") or rec["id"]),
                                use_turnaround_sheets=False,
                                raw_ref_count=len(raw_cnames),
                                appearance=str(rec.get("appearance") or ""),
                                outfit=str(rec.get("outfit") or ""),
                                voice_profile=str(rec.get("voice_profile") or ""),
                            )
                        )
                        wf_hero_regen = build_img2img_workflow(
                            prompt=hero_regen_prompt,
                            reference_images=raw_cnames,
                            width=768,
                            height=1024,
                            i2i_mode="omni",
                            seed=eff_seed,
                            backend=self.profile.backend,
                            unet_name=self.profile.unet_filename,
                            steps=8,
                            cfg=1.0,
                            ref_resolution=768,
                            filename_prefix=f"cin_regen_hero_{ts_regen}_{rec['id']}",
                        )
                        img_client.run_workflow(wf_hero_regen, dest_path=face_dst, timeout_s=300, cancel_check=self.raise_if_cancelled)
                        new_fcname = f"cin_{ts_regen}_face_{rec['id']}.png"
                        shutil.copy2(face_dst, comfy_input / new_fcname)
                        wf = build_img2img_workflow(
                            prompt=new_prompt,
                            reference_images=[new_fcname, *raw_cnames],
                            width=aw,
                            height=ah,
                            i2i_mode="omni",
                            seed=eff_seed + 17,
                            backend=self.profile.backend,
                            unet_name=self.profile.unet_filename,
                            steps=8,
                            cfg=1.0,
                            ref_resolution=768,
                            filename_prefix=f"cin_regen_char_{ts_regen}_{rec['id']}",
                        )
                    else:
                        wf = build_img2img_workflow(
                            prompt=new_prompt,
                            reference_images=raw_cnames,
                            width=aw,
                            height=ah,
                            i2i_mode="omni",
                            seed=eff_seed,
                            backend=self.profile.backend,
                            unet_name=self.profile.unet_filename,
                            steps=8,
                            cfg=1.0,
                            ref_resolution=768,
                            filename_prefix=f"cin_regen_char_{ts_regen}_{rec['id']}",
                        )
                    new_source = "uploaded_styled"
                else:
                    wf = build_t2i_workflow(
                        prompt=new_prompt,
                        width=aw,
                        height=ah,
                        seed=eff_seed,
                        backend=self.profile.backend,
                        unet_name=self.profile.unet_filename,
                        steps=8,
                        cfg=1.0,
                        filename_prefix=f"cin_regen_char_{ts_regen}_{rec['id']}",
                    )
                    new_source = str(rec.get("source") or "auto_bible")

                img_client.run_workflow(wf, dest_path=dst_path, timeout_s=300, cancel_check=self.raise_if_cancelled)
                new_cname = f"cin_{ts_regen}_char_{rec['id']}.png"
                shutil.copy2(dst_path, comfy_input / new_cname)

                rec["prompt"] = new_prompt
                rec["source"] = new_source
                rec["comfy_cname"] = new_cname
                if is_turnaround:
                    if not new_fcname and extract_turnaround_front_crop(dst_path, face_dst):
                        new_fcname = f"cin_{ts_regen}_face_{rec['id']}.png"
                        shutil.copy2(face_dst, comfy_input / new_fcname)
                    if new_fcname:
                        rec["face_dst_path"] = str(face_dst)
                        rec["face_cname"] = new_fcname
                        for cid in rec.get("char_ids") or []:
                            face_map[str(cid)] = new_fcname
                        if rec["id"] in ctx["char_anchor_map"]:
                            face_map[rec["id"]] = new_fcname
                g_idx = rec.get("group_index")
                if g_idx is not None and 0 <= int(g_idx) < len(ctx["styled_anchor_cnames"]):
                    ctx["styled_anchor_cnames"][int(g_idx)] = new_cname
                    for ch in ctx.get("director_chars") or []:
                        if ch.get("ref_index") == int(g_idx) and ch.get("id"):
                            ctx["char_anchor_map"][str(ch["id"])] = new_cname
                for cid in rec.get("char_ids") or []:
                    ctx["char_anchor_map"][str(cid)] = new_cname
                if rec["id"] in ctx["char_anchor_map"]:
                    ctx["char_anchor_map"][rec["id"]] = new_cname

                rel_path = str(dst_path.relative_to(self.out_dir)).replace("\\", "/")
                new_url = _files_url(rel_path, ts_regen)
                e_idx = int(rec["entry_index"])
                ctx["styled_anchor_entries"][e_idx] = {
                    **ctx["styled_anchor_entries"][e_idx],
                    "source": new_source,
                    "is_turnaround": is_turnaround,
                    "prompt": new_prompt,
                    "url": new_url,
                    "rel_path": rel_path,
                }
                with self.lock:
                    self.article_styled_anchors = list(ctx["styled_anchor_entries"])
                self.append_log(f"单卡重绘完成：角色「{rec['label']}」（seed={eff_seed}）。")
                return {
                    "ok": True,
                    "asset_type": "character",
                    "asset_id": rec["id"],
                    "label": rec["label"],
                    "url": new_url,
                    "rel_path": rel_path,
                    "prompt": new_prompt,
                    "seed": eff_seed,
                }

            if atype == "location":
                loc_entries: list[dict[str, Any]] = ctx["loc_plate_entries"]
                loc_idx = next(
                    (i for i, e in enumerate(loc_entries) if e.get("id") == aid or e.get("label") == aid),
                    None,
                )
                if loc_idx is None:
                    raise ValueError(f"未找到场景母图：{aid}")

                entry = loc_entries[loc_idx]
                lid = str(entry["id"])
                new_prompt = (prompt or "").strip() or str(entry.get("prompt") or "").strip()
                wf_loc = build_t2i_workflow(
                    prompt=new_prompt,
                    width=kf_w,
                    height=kf_h,
                    seed=eff_seed,
                    backend=self.profile.backend,
                    unet_name=self.profile.unet_filename,
                    steps=8,
                    cfg=1.0,
                    filename_prefix=f"cin_regen_loc_{ts_regen}_{lid}",
                )
                dst_loc = Path(ctx["loc_dir"]) / f"{lid}.png"
                dst_loc.parent.mkdir(parents=True, exist_ok=True)
                img_client.run_workflow(wf_loc, dest_path=dst_loc, timeout_s=300, cancel_check=self.raise_if_cancelled)
                new_cname = f"cin_{ts_regen}_loc_{lid}.png"
                shutil.copy2(dst_loc, comfy_input / new_cname)
                ctx["loc_plate_map"][lid] = new_cname

                rel_loc = str(dst_loc.relative_to(self.out_dir)).replace("\\", "/")
                new_url = _files_url(rel_loc, ts_regen)
                loc_entries[loc_idx] = {
                    **entry,
                    "prompt": new_prompt,
                    "url": new_url,
                    "rel_path": rel_loc,
                }
                with self.lock:
                    self.article_location_plates = list(loc_entries)
                self.append_log(f"单卡重绘完成：场景母图「{entry['label']}」（{kf_w}×{kf_h} · seed={eff_seed}）。")
                return {
                    "ok": True,
                    "asset_type": "location",
                    "asset_id": lid,
                    "label": entry["label"],
                    "url": new_url,
                    "rel_path": rel_loc,
                    "prompt": new_prompt,
                    "seed": eff_seed,
                }

            # atype == "keyframe"
            directed_shots: list[dict[str, Any]] = ctx["directed_shots"]
            shot_i = next((i for i, sh in enumerate(directed_shots) if sh.get("shot_id") == aid), None)
            if shot_i is None:
                raise ValueError(f"未找到剧照分镜：{aid}")

            sh = directed_shots[shot_i]
            sid = str(sh["shot_id"])
            if (prompt or "").strip():
                sh["keyframe_prompt"] = prompt.strip()
            if (video_prompt or "").strip():
                sh["video_prompt"] = video_prompt.strip()
                sh["prompt"] = sh["video_prompt"]

            prev_kf_cname: str | None = None
            if shot_i > 0 and bool(sh.get("same_scene_as_prev", False)):
                prev_sh = directed_shots[shot_i - 1]
                cur_lid = str(sh.get("location_id") or "").strip()
                prev_lid = str(prev_sh.get("location_id") or "").strip()
                if (not cur_lid or not prev_lid or cur_lid == prev_lid) and (shot_i - 1) in ctx["keyframe_cnames"]:
                    prev_kf_cname = ctx["keyframe_cnames"][shot_i - 1]

            kf_prompt, active_ref_cnames = bind_cinema_keyframe_prompt_and_refs(
                sh,
                char_anchor_map=ctx["char_anchor_map"],
                group_anchor_cnames=ctx["styled_anchor_cnames"],
                loc_plate_map=ctx["loc_plate_map"],
                prev_keyframe_cname=prev_kf_cname,
                style_prompt=ctx["eff_style"],
                char_meta_map=ctx["char_meta_map"],
                char_face_map=ctx.get("char_face_map"),
            )
            if active_ref_cnames:
                wf_kf = build_anchored_workflow(
                    prompt=kf_prompt,
                    reference_images=active_ref_cnames,
                    width=kf_w,
                    height=kf_h,
                    seed=eff_seed,
                    backend=self.profile.backend,
                    unet_name=self.profile.unet_filename,
                    steps=8,
                    cfg=1.0,
                    ref_resolution=640,
                    filename_prefix=f"cin_regen_kf_{ts_regen}_{sid}",
                )
            else:
                wf_kf = build_t2i_workflow(
                    prompt=kf_prompt,
                    width=kf_w,
                    height=kf_h,
                    seed=eff_seed,
                    backend=self.profile.backend,
                    unet_name=self.profile.unet_filename,
                    steps=8,
                    cfg=1.0,
                    filename_prefix=f"cin_regen_kf_{ts_regen}_{sid}",
                )
            dst_kf = Path(ctx["kf_dir"]) / f"{sid}_kf.png"
            dst_kf.parent.mkdir(parents=True, exist_ok=True)
            img_client.run_workflow(wf_kf, dest_path=dst_kf, timeout_s=300, cancel_check=self.raise_if_cancelled)
            new_cname = f"cin_{ts_regen}_kf_{sid}.png"
            shutil.copy2(dst_kf, comfy_input / new_cname)
            ctx["keyframe_cnames"][shot_i] = new_cname
            rel_kf = str(dst_kf.relative_to(self.out_dir)).replace("\\", "/")
            new_url = _files_url(rel_kf, ts_regen)
            ctx["keyframe_urls"][shot_i] = new_url

            new_entry = {
                "shot_id": sid,
                "index": int(sh.get("index") or (shot_i + 1)),
                "excerpt": sh.get("excerpt") or "",
                "dialogue": sh.get("dialogue") or "",
                "speaker": sh.get("speaker") or "",
                "shot_size": sh.get("shot_size") or "",
                "blocking": sh.get("blocking") or "",
                "duration_sec": choose_cinema_shot_duration(sh, base_duration_sec=5.0, dynamic_duration=True),
                "location_id": sh.get("location_id") or "",
                "location_name": sh.get("location_name") or "",
                "keyframe_prompt": sh.get("keyframe_prompt") or "",
                "video_prompt": sh.get("video_prompt") or "",
                "same_scene_as_prev": bool(sh.get("same_scene_as_prev", False)),
                "url": new_url,
                "rel_path": rel_kf,
            }
            kf_entries: list[dict[str, Any]] = ctx["keyframe_entries"]
            kf_idx = next((i for i, e in enumerate(kf_entries) if e.get("shot_id") == sid), None)
            if kf_idx is not None:
                kf_entries[kf_idx] = new_entry
            else:
                kf_entries.append(new_entry)
                kf_entries.sort(key=lambda e: int(e.get("index") or 0))
            with self.lock:
                self.article_keyframes = list(kf_entries)
                self.article_director_shots = [dict(s) for s in directed_shots]
            self.append_log(f"单卡重绘完成：高清剧照 {sid}（{kf_w}×{kf_h} · seed={eff_seed}）。")
            return {
                "ok": True,
                "asset_type": "keyframe",
                "asset_id": sid,
                "url": new_url,
                "rel_path": rel_kf,
                "keyframe_prompt": sh["keyframe_prompt"],
                "video_prompt": sh["video_prompt"],
                "seed": eff_seed,
            }
        finally:
            img_client.free_models()
            self._persist_cinema_project()

    def _merge_cinema_clips_output(
        self,
        *,
        clean_title: str,
        rendered_clips: list[tuple[str, Path]],
        rendered_clips_meta: list[dict[str, Any]],
        total_todo: int,
        width: int,
        height: int,
        pro_postprod: bool,
        burn_subtitles: bool,
    ) -> dict[str, Any] | None:
        """Merge Route A rendered clips via pro FFmpeg postprod (with safe concat fallback)."""
        if not rendered_clips:
            return None
        merged_entry = None
        if pro_postprod:
            try:
                from qwen_colab.postprod import merge_cinema_clips_pro

                self.set_stage(
                    "电影级后期精剪与交付",
                    f"正在精剪《{clean_title}》（{len(rendered_clips_meta)} 镜 · 跨场叠化转场 + EBU 响度统一 + SRT/FCPXML 导出）...",
                )
                safe_merge_slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", clean_title).strip("_")[:48] or "merged"
                ts_m = int(time.time())
                fname_m = f"{safe_merge_slug}_{len(rendered_clips_meta)}clips_{ts_m}.mp4"
                rel_m = f"videos/merged/{fname_m}"
                dest_m = self.out_dir / rel_m
                dest_m.parent.mkdir(parents=True, exist_ok=True)
                pp_res = merge_cinema_clips_pro(
                    rendered_clips_meta,
                    dest_m,
                    title=clean_title,
                    width=width,
                    height=height,
                    fps=24.0,
                    transition_sec=0.35,
                    normalize_audio=True,
                    burn_subtitles=bool(burn_subtitles),
                )
                mp4_path = Path(pp_res["mp4_path"])
                srt_path = Path(pp_res["srt_path"]) if pp_res.get("srt_path") else None
                fcpxml_path = Path(pp_res["fcpxml_path"]) if pp_res.get("fcpxml_path") else None
                rel_mp4 = str(mp4_path.relative_to(self.out_dir)).replace("\\", "/")
                rel_srt = (
                    str(srt_path.relative_to(self.out_dir)).replace("\\", "/")
                    if (srt_path and srt_path.is_file())
                    else ""
                )
                rel_fcpxml = (
                    str(fcpxml_path.relative_to(self.out_dir)).replace("\\", "/")
                    if (fcpxml_path and fcpxml_path.is_file())
                    else ""
                )
                size_mb = round(mp4_path.stat().st_size / (1024 * 1024), 2) if mp4_path.is_file() else 0.0
                dur_s = round(float(pp_res.get("total_duration") or 0.0), 2)
                merged_entry = {
                    "filename": mp4_path.name,
                    "rel_path": rel_mp4,
                    "url": _files_url(rel_mp4, ts_m),
                    "srt_rel_path": rel_srt,
                    "srt_url": _files_url(rel_srt, ts_m) if rel_srt else "",
                    "fcpxml_rel_path": rel_fcpxml,
                    "fcpxml_url": _files_url(rel_fcpxml, ts_m) if rel_fcpxml else "",
                    "pro_postprod": True,
                    "used_pro_filter": bool(pp_res.get("used_pro_filter", False)),
                    "burn_subtitles": bool(burn_subtitles),
                    "label": clean_title,
                    "clip_count": int(pp_res.get("clip_count") or len(rendered_clips_meta)),
                    "total_scenes_in_scope": total_todo,
                    "duration_sec": dur_s,
                    "size_mb": size_mb,
                    "scene_ids": [sid for sid, _ in rendered_clips],
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                with self.lock:
                    self.merged_videos.insert(0, merged_entry)
                self._persist_storyboard()
                self.schedule_drive_sync(include_zip=False)
                self.append_log(
                    f"电影级后期精剪完成《{clean_title}》：{merged_entry['clip_count']} 镜合为 1 条 MP4（{size_mb:.1f} MB，时长 {dur_s:.1f}s），"
                    "已导出 SRT 字幕与 FCPXML 工程时间线。"
                )
            except Exception as exc:
                self.append_log(f"电影级后期精剪失败，自动回退至基础无损拼接：{exc}")
                merged_entry = None
        if merged_entry is None:
            self.set_stage("拼接院线完整 MP4", f"正在用 ffmpeg 将《{clean_title}》的 {len(rendered_clips)} 镜合成为单条完整有声电影...")
            merged_entry = self.merge_clip_files(
                rendered_clips,
                output_label=clean_title,
                total_scenes_in_scope=total_todo,
            )
        return merged_entry

    def regenerate_article_video_clip(
        self,
        *,
        shot_id: str,
        video_prompt: str = "",
        duration_sec: float = 0.0,
        seed: int = -1,
        remerge: bool = True,
    ) -> dict[str, Any]:
        """Re-render ONLY ONE single video clip in Stage 3 (e.g. fixing a hand artifact or line delivery)
        and optionally re-merge the complete movie MP4 + SRT + FCPXML in seconds without re-rendering other clips!"""
        sid = str(shot_id or "").strip()
        if not sid:
            raise ValueError("缺少 shot_id")
        if not self.article_cinema_ctx or not self.article_cinema_ctx.get("directed_shots"):
            raise RuntimeError("尚未生成短剧故事板项目，请先生成故事板。")

        ctx = self.article_cinema_ctx
        self._ensure_cinema_comfy_inputs(ctx)
        directed_shots: list[dict[str, Any]] = ctx["directed_shots"]
        idx = next((i for i, sh in enumerate(directed_shots) if sh.get("shot_id") == sid), None)
        if idx is None:
            raise ValueError(f"未找到分镜：{sid}")

        sh = directed_shots[idx]
        if (video_prompt or "").strip():
            sh["video_prompt"] = video_prompt.strip()
            sh["prompt"] = sh["video_prompt"]
        if duration_sec and float(duration_sec) >= 2.0:
            sh["duration_sec"] = round(float(duration_sec), 2)

        cfg = dict(ctx.get("last_stage3_config") or {})
        w = int(cfg.get("width") or ctx.get("width") or 640)
        h = int(cfg.get("height") or ctx.get("height") or 832)
        qmode = str(cfg.get("quality_mode") or "turbo8").strip().lower()
        base_dur = float(cfg.get("duration_sec") or 5.0)
        dynamic_dur = bool(cfg.get("dynamic_duration", True))
        continuity_mode = str(cfg.get("continuity_mode") or ctx.get("continuity_mode") or "per_shot_i2v")
        chain_max_len = int(cfg.get("chain_max_len") or ctx.get("chain_max_len") or 4)
        pro_postprod = bool(cfg.get("pro_postprod", True))
        burn_subtitles = bool(cfg.get("burn_subtitles", False))
        extra_lora_name = str(cfg.get("extra_lora_name") or "")
        extra_lora_url = str(cfg.get("extra_lora_url") or "")
        extra_lora_strength = float(cfg.get("extra_lora_strength") if cfg.get("extra_lora_strength") is not None else 0.8)

        if qmode == "turbo4":
            steps = 4
            turbo_lora: str | None = H3_VIDEO_LORA_4STEP
            shift_video: float | None = 6.0
        elif qmode == "cinema20":
            steps = 20
            turbo_lora = None
            shift_video = None
        else:
            steps = 8
            turbo_lora = H3_VIDEO_LORA_8STEP
            shift_video = 6.0

        chain_plan = plan_cinema_shot_chains(directed_shots, continuity_mode=continuity_mode, chain_max_len=chain_max_len)
        cplan = chain_plan[idx]
        keyframe_cnames = ctx.get("keyframe_cnames") or {}
        keyframe_urls = ctx.get("keyframe_urls") or {}
        first_cname = keyframe_cnames.get(idx)
        last_idx = cplan.get("last_frame_shot_index")
        last_cname = keyframe_cnames.get(last_idx) if last_idx is not None else None
        kf_preview = keyframe_urls.get(idx, "")
        last_preview = keyframe_urls.get(last_idx, "") if last_idx is not None else ""

        h3_profile = select_h3_video_profile(self.profile.gpu_name, self.profile.vram_mb, variant="fl2va", cinema_full=True)
        client, dl_lora = self.ensure_h3_video_ready(
            steps=steps,
            extra_lora_url=extra_lora_url,
            video_engine="fl2va",
            need_motion_context=False,
            cinema_full=True,
        )
        resolved_extra_lora = dl_lora or (extra_lora_name.strip() or None)

        eff_dur = float(duration_sec) if (duration_sec and float(duration_sec) >= 2.0) else choose_cinema_shot_duration(
            sh, base_duration_sec=base_dur, dynamic_duration=dynamic_dur
        )
        shot_length = snap_h3_frame_count(eff_dur, fps=24)
        parsed_seed = _parse_seed_value(seed, default=-1)
        clip_seed = random.randint(1, 2_000_000_000) if parsed_seed < 0 else parsed_seed
        v_prompt = enrich_cinema_video_prompt(
            sh,
            char_meta_map=ctx.get("char_meta_map"),
            loc_meta_map=ctx.get("loc_meta_map"),
        )

        job_slug = str(ctx.get("job_slug") or f"cinema_{int(time.time())}")
        clean_title = str(ctx.get("clean_title") or "cinema_movie")
        out_art_dir = self.out_dir / "videos" / "articles" / job_slug
        out_art_dir.mkdir(parents=True, exist_ok=True)
        dest = out_art_dir / f"{sid}.mp4"
        tmp_dest = dest.with_suffix(".tmp.mp4")
        ts_regen = int(time.time() * 1000)

        self.set_stage("单镜视频重拍", f"正在单独重拍 {sid}（FULL FL2VA {steps}步 · {shot_length}帧 · seed={clip_seed}）...")
        t_clip = time.time()
        if h3_profile.two_phase:
            cache_dir = self.work_dir / "h3_cond_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cpath = str(cache_dir / f"cin_regen_cond_{ts_regen}_{sid}.pt")
            wf_enc = build_h3_video_encode_workflow(
                prompt=v_prompt,
                width=w,
                height=h,
                length=shot_length,
                first_frame=first_cname,
                last_frame=last_cname,
                clip_name=h3_profile.clip_filename,
                vae_encode_name=h3_profile.vae_encode_filename,
                cache_path=cpath,
            )
            client.run_workflow(wf_enc, dest_path=None, timeout_s=600, cancel_check=self.raise_if_cancelled)
            client.free_models()
            wf_ren = build_h3_video_render_workflow(
                cache_path=cpath,
                seed=clip_seed,
                steps=steps,
                unet_name=h3_profile.unet_filename,
                lora_name=turbo_lora,
                extra_lora_name=resolved_extra_lora,
                extra_lora_strength=extra_lora_strength,
                shift_video=shift_video,
                vae_decode_name=h3_profile.vae_decode_filename,
                vae_audio_name=h3_profile.vae_audio_filename,
                fps=24.0,
                filename_prefix=f"video/cin_regen_{ts_regen}_{sid}",
                is_last_clip=True,
            )
            client.run_workflow(wf_ren, dest_path=tmp_dest, timeout_s=1200, cancel_check=self.raise_if_cancelled)
            Path(cpath).unlink(missing_ok=True)
        else:
            wf_sp = build_h3_video_singlepass_workflow(
                prompt=v_prompt,
                width=w,
                height=h,
                length=shot_length,
                first_frame=first_cname,
                last_frame=last_cname,
                video_engine="fl2va",
                seed=clip_seed,
                steps=steps,
                unet_name=h3_profile.unet_filename,
                clip_name=h3_profile.clip_filename,
                lora_name=turbo_lora,
                extra_lora_name=resolved_extra_lora,
                extra_lora_strength=extra_lora_strength,
                shift_video=shift_video,
                vae_encode_name=h3_profile.vae_encode_filename,
                vae_decode_name=h3_profile.vae_decode_filename,
                vae_audio_name=h3_profile.vae_audio_filename,
                fps=24.0,
                filename_prefix=f"video/cin_regen_{ts_regen}_{sid}",
                is_last_clip=True,
            )
            client.run_workflow(wf_sp, dest_path=tmp_dest, timeout_s=1200, cancel_check=self.raise_if_cancelled)

        tmp_dest.replace(dest)
        clip_el = time.time() - t_clip
        rel = str(dest.relative_to(self.out_dir)).replace("\\", "/")
        new_url = _files_url(rel, ts_regen)
        ctx.setdefault("rendered_clip_rel_map", {})[sid] = rel

        entry = {
            "filename": dest.name,
            "prompt": v_prompt,
            "mode": "fl2va_bridge" if last_cname else "i2v",
            "video_engine": "fl2va",
            "article_title": clean_title,
            "shot_id": sid,
            "shot_size": sh.get("shot_size") or "",
            "speaker": sh.get("speaker") or "",
            "dialogue": sh.get("dialogue") or "",
            "excerpt": sh.get("excerpt") or "",
            "location_name": sh.get("location_name") or "",
            "width": w,
            "height": h,
            "length": shot_length,
            "duration_sec": round(shot_length / 24.0, 2),
            "steps": steps,
            "quality_mode": qmode,
            "seed": clip_seed,
            "extra_lora": resolved_extra_lora or "",
            "first_frame_url": kf_preview,
            "last_frame_in_url": last_preview,
            "ref_urls": [a["url"] for a in (ctx.get("styled_anchor_entries") or [])],
            "latent_chain_dir": "",
            "latent_clip_index": 0,
            "url": new_url,
            "rel_path": rel,
            "last_frame_rel_path": "",
            "last_frame_url": "",
            "elapsed_sec": round(clip_el, 2),
        }
        with self.lock:
            self.video_history = [x for x in self.video_history if not (x.get("shot_id") == sid and x.get("rel_path") == rel)]
            self.video_history.insert(0, entry)
            self.article_director_shots = [dict(s) for s in directed_shots]
        self._persist_storyboard()
        self._persist_cinema_project()

        merged_entry = None
        if remerge:
            rendered_clips: list[tuple[str, Path]] = []
            rendered_clips_meta: list[dict[str, Any]] = []
            rmap = ctx.get("rendered_clip_rel_map") or {}
            for s_item in directed_shots:
                s_id = str(s_item.get("shot_id") or "")
                r_rel = rmap.get(s_id, "")
                cand = (self.out_dir / r_rel) if r_rel else (out_art_dir / f"{s_id}.mp4")
                if cand.is_file() and cand.stat().st_size > 0:
                    rendered_clips.append((s_id, cand))
                    rendered_clips_meta.append(
                        {
                            "path": cand,
                            "shot_id": s_id,
                            "location_id": str(s_item.get("location_id") or "").strip(),
                            "same_scene_as_prev": bool(s_item.get("same_scene_as_prev", False)),
                            "speaker": str(s_item.get("speaker") or "").strip(),
                            "dialogue": str(s_item.get("dialogue") or "").strip(),
                            "excerpt": str(s_item.get("excerpt") or "").strip(),
                        }
                    )
            if rendered_clips:
                merged_entry = self._merge_cinema_clips_output(
                    clean_title=clean_title,
                    rendered_clips=rendered_clips,
                    rendered_clips_meta=rendered_clips_meta,
                    total_todo=len(directed_shots),
                    width=w,
                    height=h,
                    pro_postprod=pro_postprod,
                    burn_subtitles=burn_subtitles,
                )

        self.append_log(f"单镜视频重拍完成：{sid}（{clip_el:.1f}s · seed={clip_seed}）。")
        return {
            "ok": True,
            "shot_id": sid,
            "url": new_url,
            "rel_path": rel,
            "seed": clip_seed,
            "duration_sec": round(shot_length / 24.0, 2),
            "merged": merged_entry,
        }

    def run_article_cinema_job(
        self,
        *,
        title: str = "",
        article_text: str = "",
        shots: list[dict[str, Any]] | None = None,
        characters: list[dict[str, Any]] | None = None,
        locations: list[dict[str, Any]] | None = None,
        refs: list[dict[str, Any]] | None = None,
        style_prompt: str = "",
        target_chars_per_shot: int = 380,
        skip_frontmatter: bool = True,
        use_director_llm: bool = True,
        style_ref_anchors: bool = True,
        use_turnaround_sheets: bool = False,
        reuse_storyboard: bool = False,
        pro_postprod: bool = True,
        burn_subtitles: bool = False,
        dynamic_duration: bool = False,
        resume_existing_clips: bool = True,
        llm_tier: str = "auto",
        width: int = 640,
        height: int = 832,
        duration_sec: float = 5.0,
        quality_mode: str = "turbo8",
        seed: int = -1,
        continuity_mode: str = "per_shot_i2v",
        chain_max_len: int = 4,
        context_length: str = "22",
        audio_context_length: int = 120,
        geiru_drop: bool = True,
        auto_merge: bool = True,
        extra_lora_name: str = "",
        extra_lora_url: str = "",
        extra_lora_strength: float = 0.8,
        max_shots: int = 0,
    ) -> dict[str, Any]:
        """Route A Cinema v2 Pipeline:
        1. Uncensored Director LLM builds full Character Bible + Location/Scene Bible + coherent shots
        2. Qwen-Image-2.1-Omni renders:
           2a. Full Cast Anchors (3-view turnaround sheets or natural-light portraits)
           2b. High-res (~1MP) Location Anchor Plates (1 atmospheric empty-scene plate per unique physical setting)
           2c. High-res (~1MP) Multi-Anchor Keyframes for every shot (ONLY on-screen cast + Location Plate + Prev Shot)
           (When `reuse_storyboard=True` and a Storyboard Gate context is ready, skips Stage 1 & Stage 2!)
        3. MiniMax-H3 FULL UNPRUNED FL2VA (31.7GB) + 8-step v1.0 + FP16 VAEs animates each 1MP keyframe
           and Pro Post-Production (xfade transitions + EBU loudnorm + SRT + FCPXML) delivers the complete movie!
        """
        can_reuse = (
            bool(reuse_storyboard)
            and bool(self.article_storyboard_ready)
            and bool((self.article_cinema_ctx or {}).get("directed_shots"))
            and bool((self.article_cinema_ctx or {}).get("keyframe_cnames"))
        )
        if can_reuse:
            ctx = self.article_cinema_ctx
            self._ensure_cinema_comfy_inputs(ctx)
            reused_storyboard = True
            ts_job = int(ctx.get("ts_job") or int(time.time()))
            clean_title = (title or "").strip() or str(ctx["clean_title"])
            # Preserve existing job_slug so breakpoint resume detects previously rendered clips!
            job_slug = str(ctx.get("job_slug") or f"cinema_{ts_job}")
            directed_shots = [dict(s) for s in ctx["directed_shots"]]
            if shots:
                upd_by_sid = {
                    str(s.get("shot_id") or ""): s
                    for s in shots
                    if isinstance(s, dict) and s.get("shot_id")
                }
                for i, sh in enumerate(directed_shots):
                    upd = upd_by_sid.get(sh["shot_id"])
                    if (
                        upd is None
                        and i < len(shots)
                        and isinstance(shots[i], dict)
                        and not str(shots[i].get("shot_id") or "").strip()
                    ):
                        upd = shots[i]
                    if upd:
                        new_vp = str(upd.get("video_prompt") or upd.get("prompt") or "").strip()
                        if new_vp:
                            sh["video_prompt"] = new_vp
                            sh["prompt"] = new_vp
                        if "dialogue" in upd:
                            sh["dialogue"] = str(upd.get("dialogue") or "").strip()
                        if "speaker" in upd:
                            sh["speaker"] = str(upd.get("speaker") or "").strip()
            w = max(256, (int(width) // 32) * 32)
            h = max(256, (int(height) // 32) * 32)
            kf_w, kf_h = int(ctx["kf_w"]), int(ctx["kf_h"])
            chain_plan = plan_cinema_shot_chains(
                directed_shots,
                continuity_mode=continuity_mode,
                chain_max_len=chain_max_len,
            )
            opener_indices = list(ctx.get("opener_indices") or sorted(ctx["keyframe_cnames"].keys()))
            keyframe_cnames = dict(ctx["keyframe_cnames"])
            keyframe_urls = dict(ctx["keyframe_urls"])
            styled_anchor_entries = list(ctx["styled_anchor_entries"])
            loc_plate_entries = list(ctx["loc_plate_entries"])
            auto_cast_count = int(ctx.get("auto_cast_count") or 0)
            self.append_log(
                f"已复用验收通过的高清故事板（{len(keyframe_cnames)} 张 {kf_w}×{kf_h} 剧照），跳过阶段 1/2 直接切入 MiniMax-H3 FULL FL2VA 拍片..."
            )
        else:
            reused_storyboard = False
            self.build_article_cinema_storyboard(
                title=title,
                article_text=article_text,
                shots=shots,
                characters=characters,
                locations=locations,
                refs=refs,
                style_prompt=style_prompt,
                target_chars_per_shot=target_chars_per_shot,
                skip_frontmatter=skip_frontmatter,
                use_director_llm=use_director_llm,
                style_ref_anchors=style_ref_anchors,
                use_turnaround_sheets=use_turnaround_sheets,
                llm_tier=llm_tier,
                width=width,
                height=height,
                seed=seed,
                continuity_mode=continuity_mode,
                chain_max_len=chain_max_len,
                max_shots=max_shots,
            )
            ctx = self.article_cinema_ctx
            ts_job = int(ctx["ts_job"])
            clean_title = str(ctx["clean_title"])
            job_slug = str(ctx["job_slug"])
            directed_shots = [dict(s) for s in ctx["directed_shots"]]
            chain_plan = list(ctx["chain_plan"])
            w, h = int(ctx["width"]), int(ctx["height"])
            kf_w, kf_h = int(ctx["kf_w"]), int(ctx["kf_h"])
            opener_indices = list(ctx["opener_indices"])
            keyframe_cnames = dict(ctx["keyframe_cnames"])
            keyframe_urls = dict(ctx["keyframe_urls"])
            styled_anchor_entries = list(ctx["styled_anchor_entries"])
            loc_plate_entries = list(ctx["loc_plate_entries"])
            auto_cast_count = int(ctx.get("auto_cast_count") or 0)
            self.append_log(
                f"已完成全部 {len(opener_indices)} 张 {kf_w}×{kf_h} 高清电影剧照"
                f"（{len(styled_anchor_entries)} 位角色卡 · {len(loc_plate_entries)} 处场景母图），"
                "正在切入 MiniMax-H3 FULL FL2VA 拍片..."
            )

        # Stage 3: MiniMax-H3 FULL UNPRUNED FL2VA + 8-step v1.0 + FP16 VAEs!
        qmode = (quality_mode or "turbo8").strip().lower()
        if qmode == "turbo4":
            steps = 4
            turbo_lora: str | None = H3_VIDEO_LORA_4STEP
            shift_video: float | None = 6.0
        elif qmode == "cinema20":
            steps = 20
            turbo_lora = None
            shift_video = None
        else:
            steps = 8
            turbo_lora = H3_VIDEO_LORA_8STEP
            shift_video = 6.0

        use_mc = (continuity_mode or "per_shot_i2v").strip().lower() in ("motion_chain", "force_chain")
        h3_profile = select_h3_video_profile(
            self.profile.gpu_name,
            self.profile.vram_mb,
            variant="fl2va",
            cinema_full=True,
        )
        client, dl_lora = self.ensure_h3_video_ready(
            steps=steps,
            extra_lora_url=extra_lora_url,
            video_engine="fl2va",
            need_motion_context=use_mc,
            cinema_full=True,
        )
        resolved_extra_lora = dl_lora or (extra_lora_name.strip() or None)

        out_art_dir = self.out_dir / "videos" / "articles" / job_slug
        out_art_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = self.work_dir / "h3_cond_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        ctx["last_stage3_config"] = {
            "width": w,
            "height": h,
            "duration_sec": float(duration_sec),
            "dynamic_duration": bool(dynamic_duration),
            "quality_mode": qmode,
            "continuity_mode": continuity_mode,
            "chain_max_len": chain_max_len,
            "pro_postprod": bool(pro_postprod),
            "burn_subtitles": bool(burn_subtitles),
            "extra_lora_name": extra_lora_name,
            "extra_lora_url": extra_lora_url,
            "extra_lora_strength": extra_lora_strength,
        }
        rendered_rel_map: dict[str, str] = ctx.setdefault("rendered_clip_rel_map", {})

        total_todo = len(directed_shots)
        completed_now = 0
        resumed_clips = 0
        rendered_clips: list[tuple[str, Path]] = []
        rendered_clips_meta: list[dict[str, Any]] = []
        t_vid = time.time()
        self.set_progress(0, total_todo, eta_s=None)
        dur_tag = "自适应3.2-7.5s" if dynamic_duration else f"{snap_h3_frame_count(duration_sec, fps=24)}帧"
        self.append_log(
            f"开始 Route A v2 院线精修拍片《{clean_title}》：共 {total_todo} 镜 · {len(opener_indices)} 张 {kf_w}×{kf_h} 高清剧照 · "
            f"连续模式={continuity_mode} · 模型={h3_profile.unet_filename} + {h3_profile.vae_decode_filename} · {w}×{h} · {dur_tag}/{steps}步。"
        )

        for idx, sh in enumerate(directed_shots):
            self.raise_if_cancelled()
            cplan = chain_plan[idx]
            sid = sh["shot_id"]
            chain_id = f"cin_{ts_job}_{cplan.get('chain_id') or 'c1'}"
            mc_dir = f"h3_context/{chain_id}" if (use_mc and cplan.get("chain_id")) else ""
            prev_mc_idx = int(cplan.get("prev_clip_index") or 0)
            save_mc_idx = int(cplan.get("save_clip_index") or 0)
            is_last = bool(cplan.get("is_last_clip", True))
            first_cname = keyframe_cnames.get(idx) if prev_mc_idx == 0 else None
            last_idx = cplan.get("last_frame_shot_index")
            last_cname = keyframe_cnames.get(last_idx) if (last_idx is not None and prev_mc_idx == 0) else None
            kf_preview = keyframe_urls.get(idx, "")
            last_preview = keyframe_urls.get(last_idx, "") if last_idx is not None else ""
            clip_seed = random.randint(1, 2_000_000_000) if seed < 0 else (int(seed) + 2000 + idx)

            shot_dur = choose_cinema_shot_duration(sh, base_duration_sec=duration_sec, dynamic_duration=dynamic_duration)
            shot_length = snap_h3_frame_count(shot_dur, fps=24)
            v_prompt = enrich_cinema_video_prompt(
                sh,
                char_meta_map=ctx.get("char_meta_map"),
                loc_meta_map=ctx.get("loc_meta_map"),
            )
            dest = out_art_dir / f"{sid}.mp4"
            tmp_dest = dest.with_suffix(".tmp.mp4")

            # Breakpoint Resume: skip clips already rendered cleanly on disk when reusing storyboard!
            if resume_existing_clips and reused_storyboard and not use_mc and dest.is_file() and dest.stat().st_size > 1024:
                rel = str(dest.relative_to(self.out_dir)).replace("\\", "/")
                rendered_rel_map[sid] = rel
                rendered_clips.append((sid, dest))
                rendered_clips_meta.append(
                    {
                        "path": dest,
                        "shot_id": sid,
                        "location_id": str(sh.get("location_id") or "").strip(),
                        "same_scene_as_prev": bool(sh.get("same_scene_as_prev", False)),
                        "speaker": str(sh.get("speaker") or "").strip(),
                        "dialogue": str(sh.get("dialogue") or "").strip(),
                        "excerpt": str(sh.get("excerpt") or "").strip(),
                    }
                )
                resumed_clips += 1
                completed_now += 1
                self.set_progress(completed_now, total_todo, eta_s=None)
                self.append_log(f"断点续拍命中缓存：跳过已拍完 {sid}.mp4（{completed_now}/{total_todo}）。")
                continue

            if last_cname:
                chain_tag = " · 同场首尾帧桥接"
            elif prev_mc_idx > 0:
                chain_tag = f" · 潜空间连续#{save_mc_idx}"
            else:
                chain_tag = " · 百万像素高清首帧 I2V"
            self.set_stage(
                f"院线精修渲染 ({completed_now + 1}/{total_todo})",
                f"《{clean_title}》{sid}（FULL FL2VA · {steps}步 · {shot_length}帧{chain_tag}）...",
            )

            t_clip = time.time()
            if h3_profile.two_phase:
                cpath = str(cache_dir / f"cin_cond_{ts_job}_{sid}.pt")
                wf_enc = build_h3_video_encode_workflow(
                    prompt=v_prompt,
                    width=w,
                    height=h,
                    length=shot_length,
                    first_frame=first_cname,
                    last_frame=last_cname,
                    clip_name=h3_profile.clip_filename,
                    vae_encode_name=h3_profile.vae_encode_filename,
                    cache_path=cpath,
                )
                client.run_workflow(wf_enc, dest_path=None, timeout_s=600, cancel_check=self.raise_if_cancelled)
                client.free_models()
                wf_ren = build_h3_video_render_workflow(
                    cache_path=cpath,
                    seed=clip_seed,
                    steps=steps,
                    unet_name=h3_profile.unet_filename,
                    lora_name=turbo_lora,
                    extra_lora_name=resolved_extra_lora,
                    extra_lora_strength=extra_lora_strength,
                    shift_video=shift_video,
                    vae_decode_name=h3_profile.vae_decode_filename,
                    vae_audio_name=h3_profile.vae_audio_filename,
                    fps=24.0,
                    filename_prefix=f"video/cin_{ts_job}_{sid}",
                    motion_context_dir=mc_dir,
                    prev_clip_index=prev_mc_idx,
                    save_clip_index=save_mc_idx,
                    context_length=context_length,
                    audio_context_length=audio_context_length,
                    geiru_drop=geiru_drop,
                    is_last_clip=is_last,
                )
                client.run_workflow(wf_ren, dest_path=tmp_dest, timeout_s=1200, cancel_check=self.raise_if_cancelled)
                Path(cpath).unlink(missing_ok=True)
            else:
                wf_sp = build_h3_video_singlepass_workflow(
                    prompt=v_prompt,
                    width=w,
                    height=h,
                    length=shot_length,
                    first_frame=first_cname,
                    last_frame=last_cname,
                    video_engine="fl2va",
                    seed=clip_seed,
                    steps=steps,
                    unet_name=h3_profile.unet_filename,
                    clip_name=h3_profile.clip_filename,
                    lora_name=turbo_lora,
                    extra_lora_name=resolved_extra_lora,
                    extra_lora_strength=extra_lora_strength,
                    shift_video=shift_video,
                    vae_encode_name=h3_profile.vae_encode_filename,
                    vae_decode_name=h3_profile.vae_decode_filename,
                    vae_audio_name=h3_profile.vae_audio_filename,
                    fps=24.0,
                    filename_prefix=f"video/cin_{ts_job}_{sid}",
                    motion_context_dir=mc_dir,
                    prev_clip_index=prev_mc_idx,
                    save_clip_index=save_mc_idx,
                    context_length=context_length,
                    audio_context_length=audio_context_length,
                    geiru_drop=geiru_drop,
                    is_last_clip=is_last,
                )
                client.run_workflow(
                    wf_sp,
                    dest_path=tmp_dest,
                    timeout_s=1200,
                    on_tick=lambda el, _sid=sid, _done=completed_now: self.set_stage(
                        f"院线精修渲染 ({_done + 1}/{total_todo})",
                        f"《{clean_title}》正在渲染 {_sid}（FULL FL2VA {steps}步 · 已耗时 {el:.0f}s · 总完成 {_done}/{total_todo}）...",
                    ),
                    cancel_check=self.raise_if_cancelled,
                )

            tmp_dest.replace(dest)
            if mc_dir:
                cleanup_superseded_motion_latents(
                    self.comfy_dir,
                    mc_dir,
                    prev_clip_index=prev_mc_idx,
                    is_last_clip=is_last,
                )
            clip_el = time.time() - t_clip
            rendered_clips.append((sid, dest))
            rendered_clips_meta.append(
                {
                    "path": dest,
                    "shot_id": sid,
                    "location_id": str(sh.get("location_id") or "").strip(),
                    "same_scene_as_prev": bool(sh.get("same_scene_as_prev", False)),
                    "speaker": str(sh.get("speaker") or "").strip(),
                    "dialogue": str(sh.get("dialogue") or "").strip(),
                    "excerpt": str(sh.get("excerpt") or "").strip(),
                }
            )
            ts_now = int(time.time())
            rel = str(dest.relative_to(self.out_dir)).replace("\\", "/")
            rendered_rel_map[sid] = rel
            entry = {
                "filename": dest.name,
                "prompt": v_prompt,
                "mode": "fl2va_bridge" if last_cname else ("fl2va_chain" if mc_dir else "i2v"),
                "video_engine": "fl2va",
                "article_title": clean_title,
                "shot_id": sid,
                "shot_size": sh.get("shot_size") or "",
                "speaker": sh.get("speaker") or "",
                "dialogue": sh.get("dialogue") or "",
                "excerpt": sh.get("excerpt") or "",
                "location_name": sh.get("location_name") or "",
                "width": w,
                "height": h,
                "length": shot_length,
                "duration_sec": round(shot_length / 24.0, 2),
                "steps": steps,
                "quality_mode": qmode,
                "seed": clip_seed,
                "extra_lora": resolved_extra_lora or "",
                "first_frame_url": kf_preview,
                "last_frame_in_url": last_preview,
                "ref_urls": [a["url"] for a in styled_anchor_entries],
                "latent_chain_dir": mc_dir,
                "latent_clip_index": save_mc_idx,
                "url": _files_url(rel, ts_now),
                "rel_path": rel,
                "last_frame_rel_path": "",
                "last_frame_url": "",
                "elapsed_sec": round(clip_el, 2),
            }
            with self.lock:
                self.video_history.insert(0, entry)
            completed_now += 1
            newly_rendered = max(1, completed_now - resumed_clips)
            avg = (time.time() - t_vid) / newly_rendered
            self.set_progress(completed_now, total_todo, eta_s=avg * (total_todo - completed_now))
            self._persist_storyboard()
            self._persist_cinema_project()
            self.schedule_drive_sync(include_zip=False)
            self.append_log(f"院线精修《{clean_title}》[{completed_now}/{total_todo}] {sid} 完成（{clip_el:.1f}s · {shot_length}帧{chain_tag}）。")

        merged_entry = None
        if auto_merge and rendered_clips:
            merged_entry = self._merge_cinema_clips_output(
                clean_title=clean_title,
                rendered_clips=rendered_clips,
                rendered_clips_meta=rendered_clips_meta,
                total_todo=total_todo,
                width=w,
                height=h,
                pro_postprod=pro_postprod,
                burn_subtitles=burn_subtitles,
            )

        return {
            "title": clean_title,
            "pipeline_mode": "cinema_fl2va",
            "reused_storyboard": reused_storyboard,
            "pro_postprod": bool(pro_postprod),
            "total_shots": total_todo,
            "keyframes_rendered": len(opener_indices),
            "keyframe_size": f"{kf_w}x{kf_h}",
            "styled_anchors": len(styled_anchor_entries),
            "auto_cast_anchors": auto_cast_count,
            "location_plates": len(loc_plate_entries),
            "rendered_now": completed_now - resumed_clips,
            "resumed_clips": resumed_clips,
            "merged": merged_entry,
        }

    def launch_bg(self, fn, *args, **kwargs) -> bool:
        with self.lock:
            if self.busy:
                return False
            self.busy = True
            self.last_error = ""
            self.progress_current = 0.0
            self.progress_total = 0.0
            self.progress_eta_s = None
            self.cancel_event.clear()

        def runner() -> None:
            try:
                fn(*args, **kwargs)
                self.set_stage("空闲", "任务已完成，可在线预览或下载插画与 ZIP。")
            except JobCancelledError:
                self.append_log("当前任务已终止，已保留已生成的进度。")
                self.set_stage("已终止", "任务已终止（已完成的章节分镜或图片均已保留，可重新勾选章节继续）。")
            except Exception as exc:
                if self.cancel_event.is_set():
                    self.append_log("当前任务已终止，已保留已生成的进度。")
                    self.set_stage("已终止", "任务已终止（已完成的章节分镜或图片均已保留，可重新勾选章节继续）。")
                else:
                    with self.lock:
                        self.last_error = str(exc)
                    self.append_log(f"错误：{exc}")
                    self.set_stage("错误", f"执行出错：{exc}")
            finally:
                with self.lock:
                    self.busy = False
                    self.progress_eta_s = None

        threading.Thread(target=runner, daemon=True).start()
        return True

    def build_zip_bytes(self) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.out_dir.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(self.out_dir)
                    if rel.parts and rel.parts[0] == "_thumbs":
                        continue
                    zf.write(p, arcname=str(rel))
        return buf.getvalue()


def create_studio_server(
    host: str,
    port: int,
    state: StudioState,
    *,
    auth_token: str = "",
) -> ThreadingHTTPServer:
    expected_token = (auth_token or "").strip()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _check_auth(self, parsed: urllib.parse.ParseResult, qs: dict[str, list[str]]) -> bool:
            """Optional token/cookie gate when exposing Web Studio over a public HTTPS tunnel."""
            if not expected_token:
                return True
            hdr_tok = (self.headers.get("X-Studio-Token") or "").strip()
            if hdr_tok and hmac.compare_digest(hdr_tok, expected_token):
                return True
            cookie_hdr = self.headers.get("Cookie") or ""
            if cookie_hdr:
                jar = SimpleCookie()
                try:
                    jar.load(cookie_hdr)
                except Exception:
                    pass
                morsel = jar.get("studio_auth")
                if morsel and hmac.compare_digest(morsel.value, expected_token):
                    return True
            q_tok = ((qs.get("token") or [""])[0]).strip()
            if q_tok and hmac.compare_digest(q_tok, expected_token):
                # Exchange ?token=... for an HttpOnly session cookie on GET /
                if self.command == "GET" and parsed.path == "/":
                    self.send_response(HTTPStatus.FOUND)
                    self.send_header("Set-Cookie", f"studio_auth={expected_token}; Path=/; HttpOnly; SameSite=Lax")
                    self.send_header("Location", "/")
                    self.end_headers()
                    return False
                return True
            raw = b"Unauthorized: please open the authenticated Web Studio link with ?token=..."
            self.send_response(HTTPStatus.UNAUTHORIZED)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return False

        def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or "0")
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            if not self._check_auth(parsed, qs):
                return

            if path == "/":
                raw = STATIC_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path.startswith("/static/"):
                rel_static = urllib.parse.unquote(path.removeprefix("/static/")).lstrip("/")
                static_root = STATIC_INDEX.parent.resolve()
                target_static = (static_root / rel_static).resolve()
                if not target_static.is_relative_to(static_root) or not target_static.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Static asset not found")
                    return
                ext = target_static.suffix.lower()
                ctype_map = {
                    ".woff2": "font/woff2",
                    ".css": "text/css; charset=utf-8",
                    ".js": "application/javascript; charset=utf-8",
                    ".svg": "image/svg+xml",
                    ".png": "image/png",
                    ".webp": "image/webp",
                }
                ctype = ctype_map.get(ext) or mimetypes.guess_type(target_static.name)[0] or "application/octet-stream"
                raw = target_static.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/state":
                self._send_json(state.snapshot())
                return

            if path == "/api/chapter":
                idx = int((qs.get("index") or ["0"])[0])
                if not state.book:
                    self._send_json({"ok": False, "error": "尚未上传书籍"}, 404)
                    return
                match = next((c for c in state.book.chapters if c.index == idx), None)
                if not match:
                    self._send_json({"ok": False, "error": "章节不存在"}, 404)
                    return
                self._send_json({"ok": True, "index": match.index, "title": match.title, "text": match.text})
                return

            if path == "/api/video_loras":
                self._send_json({"ok": True, "loras": state.list_video_loras()})
                return

            if path == "/api/download_zip":
                zbytes = state.build_zip_bytes()
                title_slug = urllib.parse.quote((state.book.title if state.book else "qwen_studio") + "_pack.zip")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{title_slug}")
                self.send_header("Content-Length", str(len(zbytes)))
                self.end_headers()
                self.wfile.write(zbytes)
                return

            if path == "/api/article_project_export":
                try:
                    zbytes = state.export_article_cinema_zip()
                    ctitle = str((state.article_cinema_ctx or {}).get("clean_title") or "cinema_project")
                    title_slug = urllib.parse.quote(f"{ctitle}_cinema_project.zip")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{title_slug}")
                    self.send_header("Content-Length", str(len(zbytes)))
                    self.end_headers()
                    self.wfile.write(zbytes)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path.startswith("/files/"):
                rel = urllib.parse.unquote(path.removeprefix("/files/")).lstrip("/")
                target = (state.out_dir / rel).resolve()
                if not str(target).startswith(str(state.out_dir.resolve())) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "File not generated yet")
                    return
                is_img = target.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
                is_vid = target.suffix.lower() in (".mp4", ".webm", ".mkv")
                if qs.get("thumb") == ["1"] and is_img and qs.get("download") != ["1"]:
                    raw, ctype = make_preview_jpeg(target, state.out_dir / "_thumbs", max_dim=640)
                else:
                    ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                    if target.suffix.lower() == ".mp4":
                        ctype = "video/mp4"
                    elif target.suffix.lower() == ".html":
                        ctype = "text/html; charset=utf-8"
                    elif target.suffix.lower() == ".srt":
                        ctype = "text/plain; charset=utf-8"
                    elif target.suffix.lower() == ".fcpxml":
                        ctype = "application/xml; charset=utf-8"

                    # Support HTTP Range requests (206 Partial Content) for smooth HTML5 video seeking
                    range_hdr = self.headers.get("Range")
                    if is_vid and range_hdr and qs.get("download") != ["1"]:
                        file_size = target.stat().st_size
                        m = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
                        if m:
                            start_s, end_s = m.group(1), m.group(2)
                            start = int(start_s) if start_s else 0
                            end = int(end_s) if end_s else (file_size - 1)
                            start = max(0, min(start, max(0, file_size - 1)))
                            end = max(start, min(end, max(0, file_size - 1)))
                            chunk_len = (end - start) + 1
                            with target.open("rb") as fh:
                                fh.seek(start)
                                chunk = fh.read(chunk_len)
                            self.send_response(HTTPStatus.PARTIAL_CONTENT)
                            self.send_header("Content-Type", ctype)
                            self.send_header("Accept-Ranges", "bytes")
                            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                            self.send_header("Content-Length", str(len(chunk)))
                            self.end_headers()
                            self.wfile.write(chunk)
                            return

                    raw = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                if is_vid:
                    self.send_header("Accept-Ranges", "bytes")
                if is_img:
                    self.send_header("Cache-Control", "public, max-age=86400")
                if qs.get("download") == ["1"]:
                    ascii_name = re.sub(r"[^\x20-\x7e]+", "_", target.name).strip("_") or f"download{target.suffix}"
                    utf8_name = urllib.parse.quote(target.name)
                    self.send_header(
                        "Content-Disposition",
                        f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{utf8_name}",
                    )
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            if not self._check_auth(parsed, qs):
                return

            if path == "/api/article_extract_text":
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename") or "article.txt")
                body = self._read_body()
                try:
                    book = parse_book_bytes(raw_name, body)
                    chapters_payload = [
                        {
                            "index": c.index,
                            "title": c.title,
                            "char_count": len(c.text or ""),
                            "is_frontmatter": is_frontmatter_title(c.title),
                            "text": c.text or "",
                        }
                        for c in book.chapters
                        if c.text and c.text.strip()
                    ]
                    narrative_chs = [c for c in chapters_payload if not c["is_frontmatter"]] or chapters_payload
                    full_text = "\n\n".join(
                        (f"{c['title']}\n{c['text']}" if len(narrative_chs) > 1 and c["title"] else c["text"]).strip()
                        for c in narrative_chs
                    ).strip()
                    self._send_json(
                        {
                            "ok": True,
                            "title": book.title,
                            "format": book.format,
                            "text": full_text,
                            "char_count": len(full_text),
                            "skipped_frontmatter_count": max(0, len(chapters_payload) - len(narrative_chs)),
                            "chapters": chapters_payload,
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path == "/api/upload_book":
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename") or "novel.txt")
                body = self._read_body()
                try:
                    book = parse_book_bytes(raw_name, body)
                    with state.lock:
                        state.book = book
                        state._chapter_beat_counts = {}
                        # Preserve any user-locked custom character reference anchors across book uploads
                        kept_bible = {
                            cid: card
                            for cid, card in state.bible.items()
                            if cid in state.custom_anchor_cids
                        }
                        kept_anchors = {
                            cid: rel
                            for cid, rel in state.anchor_rel.items()
                            if cid in kept_bible
                        }
                        kept_anchor_lists = {
                            cid: list(rels)
                            for cid, rels in state.anchor_rels.items()
                            if cid in kept_bible and rels
                        }
                        state.bible = kept_bible
                        state.anchor_rel = kept_anchors
                        state.anchor_rels = kept_anchor_lists
                        state.scenes = []
                        state.completed_beats = {}
                        state.last_extract_config = {}
                        state.selected_indices = [book.chapters[0].index] if book.chapters else []
                        state.last_error = ""
                        state.stage_label = "空闲"
                    state._persist_book()
                    state._persist_cast()
                    state._persist_storyboard()
                    kept_note = f"（已保留 {len(kept_bible)} 个自定义角色参考图）" if kept_bible else ""
                    state.append_log(f"已载入《{book.title}》({book.format.upper()})，共 {len(book.chapters)} 章{kept_note}。")
                    self._send_json(
                        {
                            "ok": True,
                            "title": book.title,
                            "format": book.format,
                            "chapters": [
                                {"index": c.index, "title": c.title, "char_count": len(c.text)}
                                for c in book.chapters
                            ],
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path == "/api/reload_workspace":
                if state.busy:
                    self._send_json({"ok": False, "error": "任务运行中，暂无法重载工作区"}, 409)
                    return
                try:
                    summary = state.reload_workspace_from_disk(lock_anchors=True)
                    self._send_json({"ok": True, **summary})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path == "/api/import_project_zip":
                if state.busy:
                    self._send_json({"ok": False, "error": "请先停止当前任务再导入历史项目"}, 409)
                    return
                body = self._read_body()
                try:
                    summary = state.import_project_zip(body)
                    self._send_json({"ok": True, **summary})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path == "/api/article_project_import":
                if state.busy:
                    self._send_json({"ok": False, "error": "请先停止当前任务再导入短剧备份"}, 409)
                    return
                body = self._read_body()
                try:
                    summary = state.import_article_cinema_zip(body)
                    self._send_json({"ok": True, **summary})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path == "/api/upload_anchor":
                cid = (qs.get("char_id") or [""])[0].strip()
                if not cid:
                    self._send_json({"ok": False, "error": "缺少 char_id"}, 400)
                    return
                mode = (qs.get("mode") or ["replace"])[0].strip().lower()
                append_mode = mode == "append"
                body = self._read_body()
                try:
                    if cid not in state.bible:
                        cname = urllib.parse.unquote((qs.get("name") or [cid])[0]).strip() or cid
                        state.upsert_character(cid=cid, name=cname, image_bytes=body, append=append_mode)
                    else:
                        state.save_anchor_bytes(cid, body, locked=True, append=append_mode)
                        cnt = len(state.anchor_rels.get(cid) or [])
                        action_lbl = "追加" if append_mode else "更新"
                        state.append_log(f"已为角色《{state.bible[cid].name}》({cid}) {action_lbl}自定义参考图（共 {cnt} 张）。")
                    self._send_json({"ok": True, "char_id": cid})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            payload = json.loads(self._read_body().decode("utf-8") or "{}")

            if path == "/api/upsert_character":
                try:
                    images_bytes_list: list[bytes] = []
                    for item_b64 in (payload.get("images_b64") or []):
                        s = str(item_b64 or "").strip()
                        if s:
                            if "," in s:
                                s = s.split(",", 1)[1]
                            images_bytes_list.append(base64.b64decode(s))
                    img_b64 = str(payload.get("image_b64") or "").strip()
                    img_bytes: bytes | None = None
                    if img_b64 and not images_bytes_list:
                        if "," in img_b64:
                            img_b64 = img_b64.split(",", 1)[1]
                        img_bytes = base64.b64decode(img_b64)
                    raw_aliases = payload.get("aliases")
                    aliases_list: list[str] | None = None
                    if isinstance(raw_aliases, str):
                        aliases_list = [x.strip() for x in re.split(r"[,，/、|]+", raw_aliases) if x.strip()]
                    elif isinstance(raw_aliases, list):
                        aliases_list = [str(x).strip() for x in raw_aliases if str(x).strip()]
                    card_dict = state.upsert_character(
                        cid=str(payload.get("id") or ""),
                        name=str(payload.get("name") or ""),
                        aliases=aliases_list,
                        appearance=str(payload.get("appearance") or ""),
                        current_outfit=str(payload.get("current_outfit") or ""),
                        image_bytes=img_bytes,
                        images_bytes=images_bytes_list or None,
                        source_rel_path=str(payload.get("source_rel_path") or ""),
                        append=bool(payload.get("append")),
                    )
                    self._send_json({"ok": True, "character": card_dict})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path == "/api/clear_anchor":
                cid = str(payload.get("char_id") or "").strip()
                idx_raw = payload.get("index")
                idx_val = int(idx_raw) if idx_raw is not None else None
                ok = state.clear_anchor(cid, index=idx_val)
                self._send_json({"ok": ok})
                return

            if path == "/api/set_primary_anchor":
                cid = str(payload.get("char_id") or "").strip()
                idx_val = int(payload.get("index") or 0)
                ok = state.set_primary_anchor(cid, idx_val)
                self._send_json({"ok": ok})
                return

            if path == "/api/crop_anchor_face":
                cid = str(payload.get("char_id") or "").strip()
                try:
                    rel = state.crop_anchor_to_headshot(cid)
                    self._send_json({"ok": True, "rel": rel})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path == "/api/delete_character":
                cid = str(payload.get("char_id") or "").strip()
                ok = state.delete_character(cid)
                self._send_json({"ok": ok})
                return

            if path == "/api/update_plan":
                with state.lock:
                    for cid, cdata in (payload.get("bible") or {}).items():
                        if cid in state.bible:
                            state.bible[cid].appearance = str(cdata.get("appearance") or state.bible[cid].appearance)
                            state.bible[cid].current_outfit = str(cdata.get("current_outfit") or "")
                            if "aliases" in cdata:
                                raw_al = cdata.get("aliases")
                                if isinstance(raw_al, str):
                                    state.bible[cid].aliases = [
                                        x.strip() for x in re.split(r"[,，/、|]+", raw_al) if x.strip()
                                    ]
                                elif isinstance(raw_al, list):
                                    state.bible[cid].aliases = [str(x).strip() for x in raw_al if str(x).strip()]
                    if "scenes" in payload:
                        by_id = {s["scene_id"]: s for s in payload["scenes"]}
                        for sc in state.scenes:
                            if sc["scene_id"] in by_id:
                                upd = by_id[sc["scene_id"]]
                                sc["visual_prompt"] = str(upd.get("visual_prompt") or sc["visual_prompt"])
                                if "character_ids" in upd and isinstance(upd["character_ids"], list):
                                    sc["character_ids"] = [
                                        str(x).strip() for x in upd["character_ids"] if str(x).strip() in state.bible
                                    ]
                state._persist_cast()
                state._persist_storyboard()
                state.rebuild_html_and_meta()
                state.schedule_drive_sync(include_zip=False)
                self._send_json({"ok": True})
                return

            if path == "/api/cancel_job":
                state.cancel_active_job()
                self._send_json({"ok": True})
                return

            if path == "/api/reset_rendered_scenes":
                if state.busy:
                    self._send_json({"ok": False, "error": "请先终止当前运行中的任务"}, 409)
                    return
                cleared = 0
                with state.lock:
                    for sc in state.scenes:
                        rel = str(sc.get("image_rel_path") or "")
                        if rel:
                            old_file = (state.out_dir / rel).resolve()
                            if str(old_file).startswith(str(state.out_dir.resolve())) and old_file.is_file():
                                old_file.unlink(missing_ok=True)
                            sc["image_rel_path"] = ""
                            sc["image_url"] = ""
                            cleared += 1
                state._persist_storyboard()
                state.rebuild_html_and_meta()
                state.schedule_drive_sync(include_zip=False)
                state.append_log(f"已重置并清理 {cleared} 页旧插图（同步更新 Google Drive，分镜与角色参考图已保留）。")
                self._send_json({"ok": True, "cleared": cleared})
                return

            if path == "/api/sync_drive":
                res = state.sync_to_drive(include_zip=True)
                if not res.get("mounted"):
                    self._send_json(
                        {
                            "ok": False,
                            "error": "Colab 尚未挂载 Google Drive。请在本机终端执行：colab drivemount -s qwen-web",
                        },
                        400,
                    )
                    return
                state.append_log(
                    f"已同步至 Google Drive：{res.get('target_dir')}（新增/更新 {res.get('copied')} 项，共 {res.get('total_files')} 文件 + project_pack.zip）。"
                )
                self._send_json({"ok": True, **res})
                return

            if path == "/api/restore_from_drive":
                if state.busy:
                    self._send_json({"ok": False, "error": "请先终止当前运行中的任务"}, 409)
                    return
                try:
                    res = state.restore_from_drive(folder_name=str(payload.get("folder_name") or ""))
                    self._send_json({"ok": True, **res})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path == "/api/pause_and_preview":
                w = int(payload.get("width") or 896)
                h = int(payload.get("height") or 1152)
                limit_raw = payload.get("limit")
                preview_limit = (
                    int(limit_raw)
                    if (limit_raw is not None and str(limit_raw).strip() != "")
                    else 0
                )
                if state.busy:
                    state.cancel_active_job()
                    # Wait briefly for active extraction thread to terminate llama-server and clear busy
                    for _ in range(80):
                        if not state.busy:
                            break
                        time.sleep(0.1)
                ok = state.launch_bg(
                    state.run_render_job,
                    width=w,
                    height=h,
                    skip_existing=True,
                    limit=preview_limit if preview_limit > 0 else None,
                )
                self._send_json({"ok": ok, "error": "" if ok else "等待原任务停止超时，请稍后再试"}, 200 if ok else 409)
                return

            if path == "/api/continue_next":
                with state.lock:
                    nxt = state._compute_next_continuation_unlocked()
                    cfg = dict(state.last_extract_config)
                mode = nxt.get("mode")
                if mode not in ("resume_chapter", "next_chapter"):
                    msg = "全书所有章节均已拆解完成！" if mode == "all_done" else "请先上传书籍文件"
                    self._send_json({"ok": False, "error": msg}, 400)
                    return

                target_idx = int(nxt["chapter_index"])
                pacing = str(payload.get("pacing") or cfg.get("pacing") or "auto")
                llm_tier = str(payload.get("llm_tier") or cfg.get("llm_tier") or "auto")
                spc_raw = payload.get("scenes_per_chapter")
                spc = int(spc_raw) if (pacing == "manual" and spc_raw) else cfg.get("scenes_per_chapter")
                style = str(payload.get("style") or state.global_style or cfg.get("style") or "")
                also_render = bool(payload.get("also_render", False))
                w = int(payload.get("width") or 896)
                h = int(payload.get("height") or 1152)

                # Keep target_idx selected so UI highlights it immediately
                with state.lock:
                    if target_idx not in state.selected_indices:
                        state.selected_indices = sorted({*state.selected_indices, target_idx})

                def _run_next() -> None:
                    state.run_extract_job([target_idx], spc, style, pacing, llm_tier, resume=True)
                    if also_render:
                        state.run_render_job(width=w, height=h, skip_existing=True)

                ok = state.launch_bg(_run_next)
                self._send_json(
                    {"ok": ok, "target": nxt, "error": "" if ok else "当前已有任务正在运行"},
                    200 if ok else 409,
                )
                return

            if path == "/api/extract_storyboard":
                pacing = str(payload.get("pacing") or "auto")
                llm_tier = str(payload.get("llm_tier") or "auto")
                spc_raw = payload.get("scenes_per_chapter")
                spc = int(spc_raw) if (pacing == "manual" and spc_raw) else None
                resume_flag = bool(payload.get("resume", True))
                indices = list(payload.get("chapter_indices") or [])
                if not indices and resume_flag and state.last_extract_config:
                    indices = list(state.last_extract_config.get("chapter_indices") or [])
                    pacing = str(state.last_extract_config.get("pacing") or pacing)
                    llm_tier = str(state.last_extract_config.get("llm_tier") or llm_tier)
                    spc = state.last_extract_config.get("scenes_per_chapter")
                ok = state.launch_bg(
                    state.run_extract_job,
                    indices,
                    spc,
                    str(payload.get("style") or ""),
                    pacing,
                    llm_tier,
                    resume=resume_flag,
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/render_storyboard":
                limit_raw = payload.get("limit")
                limit_val = int(limit_raw) if (limit_raw is not None and int(limit_raw) > 0) else None
                skip_existing = bool(payload.get("skip_existing", True))
                if payload.get("only_scene_id") or payload.get("only_char_id"):
                    skip_existing = False
                ok = state.launch_bg(
                    state.run_render_job,
                    width=int(payload.get("width") or 896),
                    height=int(payload.get("height") or 1152),
                    only_scene_id=payload.get("only_scene_id"),
                    only_char_id=payload.get("only_char_id"),
                    skip_existing=skip_existing,
                    limit=limit_val,
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/run_all":
                indices = list(payload.get("chapter_indices") or [])
                pacing = str(payload.get("pacing") or "auto")
                llm_tier = str(payload.get("llm_tier") or "auto")
                spc_raw = payload.get("scenes_per_chapter")
                spc = int(spc_raw) if (pacing == "manual" and spc_raw) else None
                style = str(payload.get("style") or "")
                w = int(payload.get("width") or 896)
                h = int(payload.get("height") or 1152)
                resume_flag = bool(payload.get("resume", True))

                def _both() -> None:
                    state.run_extract_job(indices, spc, style, pacing, llm_tier, resume=resume_flag)
                    state.run_render_job(width=w, height=h, skip_existing=True)

                ok = state.launch_bg(_both)
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/t2i":
                ok = state.launch_bg(
                    state.run_t2i_job,
                    prompt=str(payload.get("prompt") or ""),
                    negative_prompt=str(payload.get("negative_prompt") or ""),
                    width=int(payload.get("width") or 1024),
                    height=int(payload.get("height") or 1024),
                    quality_mode=str(payload.get("quality_mode") or "turbo8"),
                    count=int(payload.get("count") or 1),
                    seed=int(payload.get("seed") if payload.get("seed") is not None else -1),
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/i2i":
                ok = state.launch_bg(
                    state.run_i2i_job,
                    prompt=str(payload.get("prompt") or ""),
                    negative_prompt=str(payload.get("negative_prompt") or ""),
                    width=int(payload.get("width") or 1024),
                    height=int(payload.get("height") or 1024),
                    i2i_mode=str(payload.get("i2i_mode") or "omni"),
                    denoise=float(payload.get("denoise") if payload.get("denoise") is not None else 0.7),
                    quality_mode=str(payload.get("quality_mode") or "turbo8"),
                    seed=int(payload.get("seed") if payload.get("seed") is not None else -1),
                    refs_b64=list(payload.get("refs_b64") or []),
                    source_rel_paths=list(payload.get("source_rel_paths") or []),
                    ordered_refs=list(payload.get("ordered_refs") or []) or None,
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/video_direct_prompt":
                raw_p = str(payload.get("prompt") or "").strip()
                if not raw_p:
                    self._send_json({"ok": False, "error": "请先填写剧情与动作描述"}, 400)
                    return
                with state.lock:
                    if state.busy:
                        self._send_json({"ok": False, "error": "当前已有任务正在运行，请稍候"}, 409)
                        return
                    state.busy = True
                    state.cancel_event.clear()
                    state.last_error = ""
                try:
                    raw_labels = list(payload.get("character_labels") or [])
                    preview_groups: list[dict[str, Any]] = []
                    for idx, lbl in enumerate(raw_labels, start=1):
                        s_lbl = str(lbl or "").strip() or f"#{idx}"
                        r_name = f"人物{idx}" if re.match(r"^(?:#\s*\d+|人物\s*\d+)$", s_lbl) else s_lbl
                        preview_groups.append(
                            {
                                "num": idx,
                                "label": s_lbl,
                                "role_name": r_name,
                                "slots": [idx],
                            }
                        )
                    plan = state.direct_single_video_prompt(
                        prompt=raw_p,
                        char_groups=preview_groups,
                        duration_sec=float(payload.get("duration_sec") or 5.0),
                        width=int(payload.get("width") or 640),
                        height=int(payload.get("height") or 832),
                        shot_mode=str(payload.get("shot_mode") or "auto"),
                    )
                    ui_view = format_director_plan_for_ui_preview(plan, preview_groups)
                    self._send_json(
                        {
                            "ok": True,
                            "title": ui_view["title"],
                            "shot_count": ui_view["shot_count"],
                            "shots": ui_view["shots"],
                            "keyframe_prompt": ui_view["keyframe_prompt"],
                            "video_prompt": ui_view["video_prompt"],
                            "blocking": ui_view["blocking"],
                            "shot_size": ui_view["shot_size"],
                            "characters": plan.get("characters") or [],
                        }
                    )
                except Exception as exc:
                    state.last_error = str(exc)
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                finally:
                    state.set_stage("空闲", "就绪")
                    with state.lock:
                        state.busy = False
                return

            if path == "/api/video":
                ok = state.launch_bg(
                    state.run_video_job,
                    prompt=str(payload.get("prompt") or ""),
                    width=int(payload.get("width") or 640),
                    height=int(payload.get("height") or 832),
                    duration_sec=float(payload.get("duration_sec") or 5.0),
                    quality_mode=str(payload.get("quality_mode") or "turbo8"),
                    seed=int(payload.get("seed") if payload.get("seed") is not None else -1),
                    video_engine=str(payload.get("video_engine") or "fl2va"),
                    first_source_rel_path=str(payload.get("first_source_rel_path") or ""),
                    last_source_rel_path=str(payload.get("last_source_rel_path") or ""),
                    first_frame_b64=str(payload.get("first_frame_b64") or ""),
                    last_frame_b64=str(payload.get("last_frame_b64") or ""),
                    ref_source_rel_paths=list(payload.get("ref_source_rel_paths") or []),
                    ref_frames_b64=list(payload.get("ref_frames_b64") or []),
                    character_ref_groups=list(payload.get("character_ref_groups") or []) or None,
                    continue_from_chain_dir=str(payload.get("continue_from_chain_dir") or ""),
                    continue_from_clip_index=int(payload.get("continue_from_clip_index") or 0),
                    extra_lora_name=str(payload.get("extra_lora_name") or ""),
                    extra_lora_url=str(payload.get("extra_lora_url") or ""),
                    extra_lora_strength=float(payload.get("extra_lora_strength") if payload.get("extra_lora_strength") is not None else 0.8),
                    keyframe_prompt=str(payload.get("keyframe_prompt") or ""),
                    motion_prompt_override=str(payload.get("motion_prompt_override") or ""),
                    use_director_llm=bool(payload.get("use_director_llm", False)),
                    shot_mode=str(payload.get("shot_mode") or "auto"),
                    shots=list(payload.get("shots") or []) or None,
                    auto_merge=bool(payload.get("auto_merge", True)),
                    title=str(payload.get("title") or ""),
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/batch_video":
                raw_chs = payload.get("chapter_indices")
                ch_indices = [int(x) for x in raw_chs] if isinstance(raw_chs, list) and raw_chs else None
                raw_sids = payload.get("scene_ids")
                sids = [str(x) for x in raw_sids] if isinstance(raw_sids, list) and raw_sids else None
                ok = state.launch_bg(
                    state.run_batch_scene_videos,
                    chapter_indices=ch_indices,
                    chapter_title_prefix=str(payload.get("chapter_title_prefix") or ""),
                    scene_ids=sids,
                    width=int(payload.get("width") or 640),
                    height=int(payload.get("height") or 832),
                    duration_sec=float(payload.get("duration_sec") or 5.0),
                    quality_mode=str(payload.get("quality_mode") or "turbo4"),
                    seed=int(payload.get("seed") if payload.get("seed") is not None else -1),
                    chunk_size=int(payload.get("chunk_size") or 16),
                    overwrite=bool(payload.get("overwrite", False)),
                    auto_merge=bool(payload.get("auto_merge", True)),
                    prompt_suffix=str(payload.get("prompt_suffix") or ""),
                    use_next_as_last_frame=bool(payload.get("use_next_as_last_frame", False)),
                    video_engine=str(payload.get("video_engine") or "fl2va"),
                    continuity_mode=str(payload.get("continuity_mode") or "independent"),
                    chain_max_len=int(payload.get("chain_max_len") or 5),
                    context_length=str(payload.get("context_length") or "22"),
                    audio_context_length=int(payload.get("audio_context_length") if payload.get("audio_context_length") is not None else 120),
                    geiru_drop=bool(payload.get("geiru_drop", True)),
                    extra_lora_name=str(payload.get("extra_lora_name") or ""),
                    extra_lora_url=str(payload.get("extra_lora_url") or ""),
                    extra_lora_strength=float(payload.get("extra_lora_strength") if payload.get("extra_lora_strength") is not None else 0.8),
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/article_video_plan":
                try:
                    shots = split_article_into_video_shots(
                        str(payload.get("article_text") or ""),
                        ref_labels=[str(x or "") for x in (payload.get("ref_labels") or [])],
                        target_chars_per_shot=int(payload.get("target_chars_per_shot") or 110),
                        style_suffix=str(payload.get("style_suffix") or ""),
                        always_bind_all_refs=bool(payload.get("always_bind_all_refs", True)),
                        max_shots=int(payload.get("max_shots") or 0),
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "title": str(payload.get("title") or "").strip(),
                            "shots": shots,
                            "shot_count": len(shots),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            if path == "/api/article_director_plan":
                ok = state.launch_bg(
                    state.direct_article_with_llm,
                    title=str(payload.get("title") or ""),
                    article_text=str(payload.get("article_text") or ""),
                    ref_labels=[str(x or "") for x in (payload.get("ref_labels") or [])],
                    style_prompt=str(payload.get("style_prompt") or ""),
                    target_chars_per_shot=int(payload.get("target_chars_per_shot") or 380),
                    skip_frontmatter=bool(payload.get("skip_frontmatter", True)),
                    llm_tier=str(payload.get("llm_tier") or "auto"),
                    max_shots=int(payload.get("max_shots") or 0),
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/article_storyboard_build":
                ok = state.launch_bg(
                    state.build_article_cinema_storyboard,
                    title=str(payload.get("title") or ""),
                    article_text=str(payload.get("article_text") or ""),
                    shots=list(payload.get("shots") or []) or None,
                    characters=list(payload.get("characters") or []) or None,
                    locations=list(payload.get("locations") or []) or None,
                    refs=list(payload.get("refs") or []),
                    style_prompt=str(payload.get("style_prompt") or payload.get("style_suffix") or ""),
                    target_chars_per_shot=int(payload.get("target_chars_per_shot") or 380),
                    skip_frontmatter=bool(payload.get("skip_frontmatter", True)),
                    use_director_llm=bool(payload.get("use_director_llm", True)),
                    style_ref_anchors=bool(payload.get("style_ref_anchors", True)),
                    use_turnaround_sheets=bool(payload.get("use_turnaround_sheets", True)),
                    llm_tier=str(payload.get("llm_tier") or "auto"),
                    width=int(payload.get("width") or 640),
                    height=int(payload.get("height") or 832),
                    seed=_parse_seed_value(payload.get("seed"), default=-1),
                    continuity_mode=str(payload.get("continuity_mode") or "per_shot_i2v"),
                    chain_max_len=int(payload.get("chain_max_len") or 4),
                    max_shots=int(payload.get("max_shots") or 0),
                    reuse_director_script=bool(payload.get("reuse_director_script", False)),
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/article_regenerate_asset":
                asset_type = str(payload.get("asset_type") or "").strip().lower()
                asset_id = str(payload.get("asset_id") or "").strip()
                if asset_type not in ("character", "location", "keyframe") or not asset_id:
                    self._send_json(
                        {"ok": False, "error": "缺少有效的 asset_type (character/location/keyframe) 或 asset_id"},
                        400,
                    )
                    return
                if not state.article_cinema_ctx or not state.article_cinema_ctx.get("directed_shots"):
                    self._send_json(
                        {"ok": False, "error": "尚未生成高清故事板，请先执行故事板生成"},
                        400,
                    )
                    return
                ok = state.launch_bg(
                    state.regenerate_article_cinema_asset,
                    asset_type=asset_type,
                    asset_id=asset_id,
                    prompt=str(payload.get("prompt") or ""),
                    video_prompt=str(payload.get("video_prompt") or ""),
                    seed=_parse_seed_value(payload.get("seed"), default=-1),
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/article_regenerate_clip":
                sid = str(payload.get("shot_id") or "").strip()
                if not sid:
                    self._send_json({"ok": False, "error": "缺少 shot_id"}, 400)
                    return
                if not state.article_cinema_ctx or not state.article_cinema_ctx.get("directed_shots"):
                    self._send_json({"ok": False, "error": "尚未生成短剧故事板项目，请先生成故事板"}, 400)
                    return
                raw_dur = payload.get("duration_sec")
                dur_val = 0.0
                if raw_dur is not None and str(raw_dur).strip() != "":
                    try:
                        dur_val = float(raw_dur)
                    except (TypeError, ValueError):
                        dur_val = 0.0
                ok = state.launch_bg(
                    state.regenerate_article_video_clip,
                    shot_id=sid,
                    video_prompt=str(payload.get("video_prompt") or payload.get("prompt") or ""),
                    duration_sec=dur_val,
                    seed=_parse_seed_value(payload.get("seed"), default=-1),
                    remerge=bool(payload.get("remerge", True)),
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/article_video_run":
                pmode = str(payload.get("pipeline_mode") or "cinema_fl2va").strip().lower()
                if pmode == "cinema_fl2va":
                    ok = state.launch_bg(
                        state.run_article_cinema_job,
                        title=str(payload.get("title") or ""),
                        article_text=str(payload.get("article_text") or ""),
                        shots=list(payload.get("shots") or []) or None,
                        characters=list(payload.get("characters") or []) or None,
                        locations=list(payload.get("locations") or []) or None,
                        refs=list(payload.get("refs") or []),
                        style_prompt=str(payload.get("style_prompt") or payload.get("style_suffix") or ""),
                        target_chars_per_shot=int(payload.get("target_chars_per_shot") or 380),
                        skip_frontmatter=bool(payload.get("skip_frontmatter", True)),
                        use_director_llm=bool(payload.get("use_director_llm", True)),
                        style_ref_anchors=bool(payload.get("style_ref_anchors", True)),
                        use_turnaround_sheets=bool(payload.get("use_turnaround_sheets", True)),
                        reuse_storyboard=bool(payload.get("reuse_storyboard", False)),
                        pro_postprod=bool(payload.get("pro_postprod", True)),
                        burn_subtitles=bool(payload.get("burn_subtitles", False)),
                        dynamic_duration=bool(payload.get("dynamic_duration", True)),
                        resume_existing_clips=bool(payload.get("resume_existing_clips", True)),
                        llm_tier=str(payload.get("llm_tier") or "auto"),
                        width=int(payload.get("width") or 640),
                        height=int(payload.get("height") or 832),
                        duration_sec=float(payload.get("duration_sec") or 5.0),
                        quality_mode=str(payload.get("quality_mode") or "turbo8"),
                        seed=_parse_seed_value(payload.get("seed"), default=-1),
                        continuity_mode=str(payload.get("continuity_mode") or "per_shot_i2v"),
                        chain_max_len=int(payload.get("chain_max_len") or 4),
                        context_length=str(payload.get("context_length") or "22"),
                        audio_context_length=int(payload.get("audio_context_length") if payload.get("audio_context_length") is not None else 120),
                        geiru_drop=bool(payload.get("geiru_drop", True)),
                        auto_merge=bool(payload.get("auto_merge", True)),
                        extra_lora_name=str(payload.get("extra_lora_name") or ""),
                        extra_lora_url=str(payload.get("extra_lora_url") or ""),
                        extra_lora_strength=float(payload.get("extra_lora_strength") if payload.get("extra_lora_strength") is not None else 0.8),
                        max_shots=int(payload.get("max_shots") or 0),
                    )
                else:
                    ok = state.launch_bg(
                        state.run_article_video_job,
                        title=str(payload.get("title") or ""),
                        article_text=str(payload.get("article_text") or ""),
                        shots=list(payload.get("shots") or []) or None,
                        refs=list(payload.get("refs") or []),
                        target_chars_per_shot=int(payload.get("target_chars_per_shot") or 110),
                        style_suffix=str(payload.get("style_suffix") or payload.get("style_prompt") or ""),
                        always_bind_all_refs=bool(payload.get("always_bind_all_refs", True)),
                        width=int(payload.get("width") or 640),
                        height=int(payload.get("height") or 832),
                        duration_sec=float(payload.get("duration_sec") or 5.0),
                        quality_mode=str(payload.get("quality_mode") or "turbo4"),
                        seed=_parse_seed_value(payload.get("seed"), default=-1),
                        continuity_mode=str(payload.get("continuity_mode") or "motion_chain"),
                        chain_max_len=int(payload.get("chain_max_len") or 5),
                        chunk_size=int(payload.get("chunk_size") or 16),
                        context_length=str(payload.get("context_length") or "22"),
                        audio_context_length=int(payload.get("audio_context_length") if payload.get("audio_context_length") is not None else 120),
                        geiru_drop=bool(payload.get("geiru_drop", True)),
                        auto_merge=bool(payload.get("auto_merge", True)),
                        extra_lora_name=str(payload.get("extra_lora_name") or ""),
                        extra_lora_url=str(payload.get("extra_lora_url") or ""),
                        extra_lora_strength=float(payload.get("extra_lora_strength") if payload.get("extra_lora_strength") is not None else 0.8),
                    )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/merge_videos":
                try:
                    raw_chs = payload.get("chapter_indices")
                    ch_indices = [int(x) for x in raw_chs] if isinstance(raw_chs, list) and raw_chs else None
                    raw_sids = payload.get("scene_ids")
                    sids = [str(x) for x in raw_sids] if isinstance(raw_sids, list) and raw_sids else None
                    merged = state.merge_chapter_videos(
                        chapter_indices=ch_indices,
                        chapter_title_prefix=str(payload.get("chapter_title_prefix") or ""),
                        scene_ids=sids,
                        output_label=str(payload.get("output_label") or ""),
                    )
                    self._send_json({"ok": True, "merged": merged})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def _start_colab_vm_self_keepalive(work_dir: Path) -> None:
    """In-VM background heartbeat pinging local Colab Jupyter endpoints so the VM stays active
    even during brief client network blips."""

    def _loop() -> None:
        marker = work_dir / ".colab_studio_active"
        while True:
            try:
                marker.write_text(f"{time.time():.3f}\n", encoding="utf-8")
            except Exception:
                pass
            for url in ("http://127.0.0.1:8080/api/sessions", "http://127.0.0.1:8080/api/kernels"):
                try:
                    with urllib.request.urlopen(url, timeout=3) as r:
                        r.read()
                except Exception:
                    pass
            time.sleep(120.0)

    t = threading.Thread(target=_loop, name="colab-vm-keepalive", daemon=True)
    t.start()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Colab Web Studio for Uncensored Qwen-Image-2.1")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--work-dir", default="/content")
    p.add_argument("--out-dir", default="")
    p.add_argument("--comfy-dir", default="/content/ComfyUI")
    p.add_argument("--comfy-port", type=int, default=8188)
    p.add_argument("--llama-port", type=int, default=8090)
    p.add_argument("--auth-token", default="", help="Optional secret token for public HTTPS tunnel access")
    args = p.parse_args(argv)

    work_dir_path = Path(args.work_dir)
    if work_dir_path.is_dir():
        _start_colab_vm_self_keepalive(work_dir_path)

    state = StudioState(
        work_dir=work_dir_path,
        comfy_dir=Path(args.comfy_dir),
        out_dir=Path(args.out_dir) if args.out_dir else None,
        comfy_port=args.comfy_port,
        llama_port=args.llama_port,
    )
    srv = create_studio_server(args.host, args.port, state, auth_token=args.auth_token)
    auth_note = ", auth=enabled" if args.auth_token else ""
    print(f"[web_app] Listening on http://{args.host}:{args.port} (comfy={args.comfy_port}, llama={args.llama_port}, out={state.out_dir}{auth_note})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
