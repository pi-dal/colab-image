from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from qwen_colab.web_app import (
    StudioState,
    bind_cinema_keyframe_prompt_and_refs,
    choose_cinema_shot_duration,
    create_studio_server,
    enrich_cinema_video_prompt,
    extract_turnaround_front_crop,
    group_refs_by_character,
    parse_cinema_director_bundle,
)
from qwen_colab.workflows import RuntimeProfile


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _wait_idle(base_url: str, timeout_s: float = 20.0) -> dict:
    deadline = time.time() + timeout_s
    last = {}
    while time.time() < deadline:
        _, last = _http_json(f"{base_url}/api/state")
        if not last.get("busy"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"Server stayed busy: {last.get('stage_label')} / {last.get('status_message')}")


def _make_sample_mp4(path: Path, *, duration: float = 1.6, color: str = "sienna", freq: int = 440) -> bytes:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x208:d={duration}:r=24",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate=32000:duration={duration}",
            "-t",
            str(duration),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path.read_bytes()


def _make_sample_png(path: Path, width: int, height: int, color: str = "sienna") -> bytes:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={width}x{height}:d=0.1",
            "-frames:v",
            "1",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path.read_bytes()


def test_voice_ambient_dynamic_duration_and_dual_face_turnaround(tmp_path):
    groups, _ = group_refs_by_character([{"label": "林娘子", "data": "a"}])
    raw = json.dumps(
        {
            "characters": [
                {
                    "id": "lin_niangzi",
                    "name": "林娘子",
                    "ref_index": 0,
                    "appearance": "graceful Song woman",
                    "current_outfit": "celadon ruqun",
                    "voice_profile": "gentle clear young Northern Chinese soprano voice, calm measured cadence",
                }
            ],
            "locations": [
                {
                    "id": "loc_temple",
                    "name": "东岳庙",
                    "time_of_day": "afternoon",
                    "environment_prompt": "Song Taoist temple courtyard",
                    "ambient_sound": "gentle breeze through cypress trees, crackling incense embers, distant temple bell",
                }
            ],
            "shots": [
                {
                    "excerpt": "空镜建场",
                    "location_id": "loc_temple",
                    "same_scene_as_prev": False,
                    "shot_size": "ELS",
                    "character_ids": [],
                    "keyframe_prompt": "Wide establishing of {{loc_temple}}.",
                    "video_prompt": "Slow pan across ancient courtyard.",
                },
                {
                    "excerpt": "长台词情绪戏",
                    "location_id": "loc_temple",
                    "same_scene_as_prev": True,
                    "shot_size": "CU",
                    "speaker": "林娘子",
                    "dialogue": "官人远行在外，奴家每日在此焚香祈愿，只盼一家平安无事，切莫招惹是非。",
                    "character_ids": ["lin_niangzi"],
                    "keyframe_prompt": "Close-up of {{lin_niangzi}} in {{loc_temple}}.",
                    "video_prompt": "She speaks softly with trembling eyelashes.",
                },
            ],
        },
        ensure_ascii=False,
    )
    bundle = parse_cinema_director_bundle(raw, character_groups=groups)
    assert "soprano" in bundle["characters"][0]["voice_profile"]
    assert "temple bell" in bundle["locations"][0]["ambient_sound"]

    # Dynamic duration: silent ELS -> crisp 3.6s; long 30-char dialogue -> 7.5s!
    d_els = choose_cinema_shot_duration(bundle["shots"][0], base_duration_sec=5.0, dynamic_duration=True)
    d_long = choose_cinema_shot_duration(bundle["shots"][1], base_duration_sec=5.0, dynamic_duration=True)
    assert d_els == 3.6
    assert d_long >= 6.5
    assert choose_cinema_shot_duration(bundle["shots"][0], base_duration_sec=5.0, dynamic_duration=False) == 5.0

    # Video prompt enrichment injects voice_profile + ambient_sound; leaves empty Bibles unchanged
    char_map = {c["id"]: c for c in bundle["characters"]}
    loc_map = {l["id"]: l for l in bundle["locations"]}
    enriched = enrich_cinema_video_prompt(bundle["shots"][1], char_meta_map=char_map, loc_meta_map=loc_map)
    assert "soprano" in enriched
    assert "temple bell" in enriched
    assert enrich_cinema_video_prompt(bundle["shots"][1], char_meta_map={}, loc_meta_map={}) == bundle["shots"][1]["video_prompt"]

    # Real 1152x768 turnaround PNG front-panel crop + dual-anchor close-up binding
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        sheet = tmp_path / "sheet.png"
        face = tmp_path / "face.png"
        _make_sample_png(sheet, 1152, 768, color="sienna")
        assert extract_turnaround_front_crop(sheet, face) is True
        dims = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(face)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert dims == "640x832"

    # CU binds BOTH turnaround sheet AND front face crop; WS binds turnaround only!
    p_cu, r_cu = bind_cinema_keyframe_prompt_and_refs(
        bundle["shots"][1],
        char_anchor_map={"lin_niangzi": "turnaround.png"},
        group_anchor_cnames=["turnaround.png"],
        loc_plate_map={"loc_temple": "temple.png"},
        char_face_map={"lin_niangzi": "face.png"},
    )
    assert "turnaround.png" in r_cu and "face.png" in r_cu
    assert "Close-up facial lock:" in p_cu

    ws_shot = {**bundle["shots"][1], "shot_size": "WS"}
    p_ws, r_ws = bind_cinema_keyframe_prompt_and_refs(
        ws_shot,
        char_anchor_map={"lin_niangzi": "turnaround.png"},
        group_anchor_cnames=["turnaround.png"],
        loc_plate_map={"loc_temple": "temple.png"},
        char_face_map={"lin_niangzi": "face.png"},
    )
    assert r_ws == ["turnaround.png", "temple.png"]
    assert "Close-up facial lock:" not in p_ws


def test_fresh_vm_zip_import_breakpoint_resume_clip_regen_and_watcher_sync(tmp_path):
    from watch_article_movie import api_get_json, sync_cinema_project_backup, sync_video_outputs

    has_ffmpeg = shutil.which("ffmpeg") is not None
    clip_bytes = (
        _make_sample_mp4(tmp_path / "sample.mp4", duration=1.5, color="sienna", freq=440)
        if has_ffmpeg
        else (b"0000ftypmp42" + b"X" * 2048)
    )
    clip_bytes_regen = (
        _make_sample_mp4(tmp_path / "sample_regen.mp4", duration=1.5, color="navy", freq=580)
        if has_ffmpeg
        else (b"0000ftypmp42REGEN" + b"Y" * 2048)
    )

    sheet_png = _make_sample_png(tmp_path / "sheet_ref.png", 1152, 768, color="sienna") if has_ffmpeg else b"\x89PNG\r\n\x1a\nsheet"
    kf_png = _make_sample_png(tmp_path / "kf_ref.png", 896, 1152, color="navy") if has_ffmpeg else b"\x89PNG\r\n\x1a\nkf"
    fake_b64 = base64.b64encode(kf_png).decode("ascii")

    chars = [
        {
            "id": "lin_niangzi",
            "name": "林娘子",
            "ref_index": 0,
            "appearance": "graceful Song woman",
            "current_outfit": "celadon ruqun",
            "voice_profile": "gentle clear Northern Chinese soprano voice",
        }
    ]
    locs = [
        {
            "id": "loc_temple",
            "name": "东岳庙正殿",
            "time_of_day": "afternoon",
            "environment_prompt": "Song temple stone courtyard",
            "ambient_sound": "gentle afternoon breeze and soft incense crackle",
        }
    ]
    shots = [
        {
            "shot_id": "cin_0001",
            "index": 1,
            "excerpt": "入庙远景",
            "location_id": "loc_temple",
            "same_scene_as_prev": False,
            "shot_size": "ELS",
            "character_ids": [],
            "keyframe_prompt": "Wide establishing of {{loc_temple}}.",
            "video_prompt": "Slow pan across courtyard.",
        },
        {
            "shot_id": "cin_0002",
            "index": 2,
            "excerpt": "娘子祷告",
            "location_id": "loc_temple",
            "same_scene_as_prev": True,
            "shot_size": "CU",
            "speaker": "林娘子",
            "dialogue": "愿夫君此行一路平安顺遂，早日归家团聚，切莫惹下祸端。",
            "character_ids": ["lin_niangzi"],
            "keyframe_prompt": "Close-up of {{lin_niangzi}} in {{loc_temple}}.",
            "video_prompt": "She bows with gentle resolve.",
        },
        {
            "shot_id": "cin_0003",
            "index": 3,
            "excerpt": "转身离去",
            "location_id": "loc_temple",
            "same_scene_as_prev": True,
            "shot_size": "MS",
            "character_ids": ["lin_niangzi"],
            "keyframe_prompt": "Medium shot of {{lin_niangzi}} turning in {{loc_temple}}.",
            "video_prompt": "She turns gracefully down the stone steps.",
        },
    ]

    # === VM #1: Build storyboard & pre-render Clip 1 ONLY (simulate Colab disconnect after Clip 1!) ===
    vm1 = StudioState(work_dir=tmp_path / "vm1")
    vm1.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "fp8", "qwen.safetensors", ["--highvram"])

    class FakeImg1:
        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            w = wf["5"]["inputs"]["width"]
            dest_path.write_bytes(sheet_png if w == 1152 else kf_png)
            return 0.1

    vm1.ensure_comfy_ready = lambda: FakeImg1()
    vm1.build_article_cinema_storyboard(
        title="断点续拍实测",
        shots=shots,
        characters=chars,
        locations=locs,
        refs=[{"type": "b64", "data": fake_b64, "label": "林娘子"}],
        use_turnaround_sheets=True,
        width=640,
        height=832,
        seed=11,
    )
    assert (vm1.out_dir / "_cinema_project.json").is_file()
    # Dual-anchor face crop was automatically extracted!
    assert "lin_niangzi" in vm1.article_cinema_ctx["char_face_map"]

    # Simulate Clip 1 already rendered before disconnect
    job_slug = vm1.article_cinema_ctx["job_slug"]
    clip1_path = vm1.out_dir / "videos" / "articles" / job_slug / "cin_0001.mp4"
    clip1_path.parent.mkdir(parents=True, exist_ok=True)
    clip1_path.write_bytes(clip_bytes)
    vm1.article_cinema_ctx["rendered_clip_rel_map"]["cin_0001"] = f"videos/articles/{job_slug}/cin_0001.mp4"
    vm1._persist_cinema_project()

    exported_zip = vm1.export_article_cinema_zip()
    assert len(exported_zip) > 500

    # === VM #2: Brand-new empty Colab VM imports ZIP, resumes from Clip 2 (skips Clip 1!), then regens Clip 2! ===
    vm2 = StudioState(work_dir=tmp_path / "vm2")
    vm2.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "fp8", "qwen.safetensors", ["--highvram"])
    vid_wfs2: list[dict] = []

    class FakeVid2:
        def has_node(self, n):
            return True

        def run_workflow(self, wf, dest_path=None, **kwargs):
            vid_wfs2.append(wf)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(clip_bytes_regen if len(vid_wfs2) >= 3 else clip_bytes)
            return 0.2

    vm2.ensure_h3_video_ready = lambda **kw: (FakeVid2(), None)
    srv = create_studio_server("127.0.0.1", 0, vm2)
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Import backup ZIP onto fresh VM #2 via HTTP!
        req_imp = urllib.request.Request(
            f"{base_url}/api/article_project_import",
            data=exported_zip,
            headers={"Content-Type": "application/zip"},
            method="POST",
        )
        with urllib.request.urlopen(req_imp, timeout=15) as r:
            imp_body = json.loads(r.read().decode("utf-8"))
        assert imp_body["ok"] is True
        assert imp_body["storyboard_ready"] is True
        assert imp_body["rendered_clips"] == 1
        assert imp_body["total_shots"] == 3

        # Verify ComfyUI inputs were auto-restaged onto fresh VM #2!
        for cn in vm2.article_cinema_ctx["keyframe_cnames"].values():
            assert (vm2.comfy_dir / "input" / cn).is_file()

        # 2. Resume Stage 3 on VM #2: MUST skip cin_0001 and render ONLY cin_0002 & cin_0003!
        code, body = _http_json(
            f"{base_url}/api/article_video_run",
            method="POST",
            payload={
                "pipeline_mode": "cinema_fl2va",
                "reuse_storyboard": True,
                "resume_existing_clips": True,
                "dynamic_duration": True,
                "pro_postprod": True,
                "auto_merge": has_ffmpeg,
                "continuity_mode": "per_shot_i2v",
                "width": 640,
                "height": 832,
                "duration_sec": 5.0,
            },
        )
        assert code == 200 and body["ok"] is True
        snap = _wait_idle(base_url, timeout_s=30.0)
        assert snap["last_error"] == ""
        # ONLY 2 video workflows executed (cin_0001 was skipped via breakpoint resume!)
        assert len(vid_wfs2) == 2
        # cin_0002 has long dialogue -> dynamic frames > 124 and carries voice_profile + ambient_sound!
        assert vid_wfs2[0]["4"]["inputs"]["length"] > 124
        assert "soprano" in vid_wfs2[0]["4"]["inputs"]["prompt"]
        assert "incense crackle" in vid_wfs2[0]["4"]["inputs"]["prompt"]
        assert snap["article_cinema_resume_info"]["rendered_clips"] == 3

        # 3. Single-clip video regenerate on cin_0002 (+1 video call + automatic re-merge!)
        code_r, body_r = _http_json(
            f"{base_url}/api/article_regenerate_clip",
            method="POST",
            payload={"shot_id": "cin_0002", "video_prompt": "Refined close-up acting.", "seed": 888, "remerge": has_ffmpeg},
        )
        assert code_r == 200 and body_r["ok"] is True
        snap2 = _wait_idle(base_url, timeout_s=30.0)
        assert snap2["last_error"] == ""
        assert len(vid_wfs2) == 3
        assert "Refined close-up acting." in vid_wfs2[2]["4"]["inputs"]["prompt"]
        if has_ffmpeg:
            assert len(snap2["merged_videos"]) == 2

        # 4. Verify watch_article_movie.py syncs MP4 + SRT + FCPXML + storyboard PNGs + backup ZIP!
        local_out = tmp_path / "mac_sync"
        st_live = api_get_json(base_url, "/api/state")
        new_c, new_m = sync_video_outputs(base_url, st_live, local_out)
        assert len(new_c) >= 2
        if has_ffmpeg:
            assert len(new_m) >= 1
            assert any(local_out.rglob("*.srt"))
            assert any(local_out.rglob("*.fcpxml"))
        assert any((local_out / "storyboard").rglob("*.png"))
        bak_zip, sig = sync_cinema_project_backup(base_url, st_live, local_out)
        assert bak_zip is not None and bak_zip.is_file() and bak_zip.stat().st_size > 500
        # Calling again with same sig is a no-op!
        bak_zip2, _ = sync_cinema_project_backup(base_url, st_live, local_out, last_sig=sig)
        assert bak_zip2 is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_female_allure_alias_merge_hero_portrait_and_ots_anti_clone():
    from qwen_colab.web_app import (
        DEFAULT_CINEMA_STYLE_PRESET,
        _build_cinema_character_anchor_prompt,
        _is_likely_female_character,
        _sanitize_anchor_outfit,
        bind_cinema_keyframe_prompt_and_refs,
        group_refs_by_character,
    )

    # 1. Alias-overlap merge: "张若贞" + "张若贞/林娘子" merge into ONE multi-photo group!
    groups, orig_map = group_refs_by_character(
        [
            {"label": "张若贞", "data": "p1"},
            {"label": "张若贞/林娘子", "data": "p2"},
            {"label": "高衙内", "data": "p3"},
        ]
    )
    assert len(groups) == 2
    assert len(groups[0]["items"]) == 2
    assert groups[0]["label"] == "张若贞/林娘子"
    assert orig_map == {0: 0, 1: 0, 2: 1}

    # 2. Transient climax state stripping (never bake clownish "flushed cheeks" / "disheveled" into base anchor!)
    sanitized = _sanitize_anchor_outfit(
        "Disheveled pale pink Song dynasty silk hanfu, slightly unfastened collar revealing collarbone, hair partially loose with a few stray strands, flushed cheeks"
    )
    assert "flushed" not in sanitized.lower()
    assert "disheveled" not in sanitized.lower()
    assert "pale pink Song dynasty silk hanfu" in sanitized

    # 3. Gender-aware alluring beauty prompt vs masculine prompt + 1:1 likeness lock
    assert _is_likely_female_character(label="张若贞/林娘子") is True
    assert _is_likely_female_character(label="高衙内", outfit="official robe") is False

    hero_female = _build_cinema_character_anchor_prompt(
        label="张若贞/林娘子",
        use_turnaround_sheets=False,
        raw_ref_count=2,
        outfit="Disheveled pale pink silk hanfu, flushed cheeks",
    )
    assert "<image1> and <image2>" in hero_female
    assert "flushed" not in hero_female.lower()
    assert "alluring" in hero_female.lower()
    assert "no heavy red blush" in hero_female.lower()
    assert "no beauty airbrushing" not in hero_female.lower()

    turn_from_hero = _build_cinema_character_anchor_prompt(
        label="张若贞/林娘子",
        use_turnaround_sheets=True,
        raw_ref_count=2,
        hero_portrait_first=True,
    )
    assert "<image1>" in turn_from_hero and "<image2> and <image3>" in turn_from_hero
    assert "alluring" in DEFAULT_CINEMA_STYLE_PRESET.lower()

    # 4. CU puts crisp full-res Hero Portrait FIRST as primary <image1> identity anchor!
    p_cu, r_cu = bind_cinema_keyframe_prompt_and_refs(
        {
            "shot_id": "cin_0003",
            "shot_size": "CU",
            "character_ids": ["ref_char_02"],
            "location_id": "luo_temple",
            "keyframe_prompt": "Close-up of {{ref_char_02}} smiling gracefully in {{luo_temple}}.",
        },
        char_anchor_map={"ref_char_02": "turnaround_lin.png"},
        group_anchor_cnames=["turnaround_lin.png"],
        loc_plate_map={"luo_temple": "temple.png"},
        char_face_map={"ref_char_02": "hero_lin_face.png"},
    )
    assert r_cu[0] == "hero_lin_face.png"
    assert "turnaround_lin.png" in r_cu
    assert "Close-up of <image1> smiling" in p_cu

    # 5. OTS anti-cloning: back-of-head foreground shoulder character MUST NOT receive front face close-up,
    # while the character facing the camera DOES receive their crisp Hero Portrait!
    p_ots, r_ots = bind_cinema_keyframe_prompt_and_refs(
        {
            "shot_id": "cin_0004",
            "shot_size": "OTS",
            "character_ids": ["ref_char_03", "ref_char_02"],
            "location_id": "luo_temple",
            "blocking": "Screen-left: {{ref_char_03}}'s shoulder and back of head in foreground. Screen-right: {{ref_char_02}} facing camera.",
            "keyframe_prompt": "Over-the-shoulder shot from behind {{ref_char_03}} looking at {{ref_char_02}} in {{luo_temple}}.",
        },
        char_anchor_map={"ref_char_03": "turn_gao.png", "ref_char_02": "turn_lin.png"},
        group_anchor_cnames=["turn_lin.png", "turn_gao.png"],
        loc_plate_map={"luo_temple": "temple.png"},
        char_face_map={"ref_char_03": "hero_gao_face.png", "ref_char_02": "hero_lin_face.png"},
    )
    assert "hero_gao_face.png" not in r_ots
    assert "turn_gao.png" in r_ots
    assert "hero_lin_face.png" in r_ots
    assert "Close-up facial lock:" in p_ots
