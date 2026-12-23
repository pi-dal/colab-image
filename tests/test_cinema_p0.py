from __future__ import annotations

import base64
import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from qwen_colab.web_app import (
    StudioState,
    bind_cinema_keyframe_prompt_and_refs,
    build_cinema_video_director_messages,
    create_studio_server,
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


def _wait_idle(base_url: str, timeout_s: float = 15.0) -> dict:
    deadline = time.time() + timeout_s
    last = {}
    while time.time() < deadline:
        _st, last = _http_json(f"{base_url}/api/state")
        if not last.get("busy"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"Server stayed busy after {timeout_s}s: {last.get('stage_label')} / {last.get('status_message')}")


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


def _sample_bundle() -> tuple[list[dict], list[dict], list[dict]]:
    characters = [
        {
            "id": "lin_niangzi",
            "name": "林娘子",
            "ref_index": 0,
            "appearance": "graceful Song dynasty noblewoman with dark pinned hair",
            "current_outfit": "pale celadon silk ruqun with embroidered sash",
        },
        {
            "id": "jin_er",
            "name": "锦儿",
            "ref_index": None,
            "appearance": "lively young Song dynasty maidservant with twin hair buns",
            "current_outfit": "indigo cotton jacket and pleated skirt",
        },
    ]
    locations = [
        {
            "id": "loc_temple",
            "name": "东岳庙正殿",
            "time_of_day": "afternoon",
            "environment_prompt": "Grand Song Taoist temple stone courtyard with bronze incense tripod in crisp afternoon sunlight",
        },
        {
            "id": "loc_corridor",
            "name": "长廊回院",
            "time_of_day": "dusk",
            "environment_prompt": "Wooden Song dynasty covered corridor overlooking autumn courtyard in golden dusk light",
        },
    ]
    shots = [
        {
            "shot_id": "cin_0001",
            "index": 1,
            "excerpt": "林娘子步入东岳庙大殿上香",
            "location_id": "loc_temple",
            "location_name": "东岳庙正殿",
            "same_scene_as_prev": False,
            "continuous_camera": False,
            "shot_size": "WS",
            "framing": "wide establishing",
            "blocking": "{{lin_niangzi}} on screen-left walking right toward the bronze tripod holding incense sticks",
            "speaker": "林娘子",
            "dialogue": "愿夫君平安顺遂。",
            "character_ids": ["lin_niangzi"],
            "ref_indices": [0],
            "keyframe_prompt": "In {{loc_temple}}, {{lin_niangzi}} stands before the bronze incense burner.",
            "video_prompt": "Slow dolly forward as she lifts incense gently in afternoon breeze.",
        },
        {
            "shot_id": "cin_0002",
            "index": 2,
            "excerpt": "锦儿快步上前低声提醒",
            "location_id": "loc_temple",
            "location_name": "东岳庙正殿",
            "same_scene_as_prev": True,
            "continuous_camera": False,
            "shot_size": "OTS",
            "framing": "over-the-shoulder",
            "blocking": "{{lin_niangzi}} shoulder foreground screen-left; {{jin_er}} screen-right looking left with worried gaze",
            "speaker": "锦儿",
            "dialogue": "娘子，外面似有恶客闯入！",
            "character_ids": ["lin_niangzi", "jin_er"],
            "ref_indices": [0],
            "keyframe_prompt": "In {{loc_temple}}, {{lin_niangzi}} turns as {{jin_er}} speaks urgently.",
            "video_prompt": "Maidservant leans in whispering urgently while silk sleeves sway.",
        },
        {
            "shot_id": "cin_0003",
            "index": 3,
            "excerpt": "黄昏长廊回望",
            "location_id": "loc_corridor",
            "location_name": "长廊回院",
            "same_scene_as_prev": False,
            "continuous_camera": False,
            "shot_size": "CU",
            "framing": "close-up",
            "blocking": "{{lin_niangzi}} center-right gazing off screen-left clutching silk handkerchief",
            "speaker": "",
            "dialogue": "",
            "character_ids": ["lin_niangzi"],
            "ref_indices": [0],
            "keyframe_prompt": "In {{loc_corridor}}, {{lin_niangzi}} pauses by wooden pillar.",
            "video_prompt": "Subtle push-in on her resolute eyes as dusk wind stirs hair strands.",
        },
    ]
    return characters, locations, shots


def test_cinematography_director_schema_parsing_and_keyframe_binding():
    groups, _ = group_refs_by_character([{"label": "张若贞/林娘子", "data": "a"}])

    # 1. Director prompt instructs shot_size, 180-degree blocking, dialogue, and speaker
    msgs = build_cinema_video_director_messages(
        chunk_text="林娘子入庙上香，锦儿急报高衙内带人闯入。",
        character_groups=groups,
        style_prompt="Photorealistic Song dynasty film",
        target_shots=3,
    )
    combined_prompt = msgs[0]["content"] + "\n" + msgs[1]["content"]
    for token in ("shot_size", "ELS", "WS", "MS", "OTS", "CU", "blocking", "180-degree", "dialogue", "speaker"):
        assert token in combined_prompt

    # 2. Parser preserves shot_size, blocking, dialogue, speaker + backwards-compatible empty defaults
    raw_json = json.dumps(
        {
            "characters": [
                {"id": "lin_niangzi", "name": "林娘子", "ref_index": 0, "appearance": "graceful woman", "current_outfit": "celadon ruqun"},
                {"id": "jin_er", "name": "锦儿", "ref_index": None, "appearance": "young maid", "current_outfit": "indigo jacket"},
            ],
            "locations": [
                {"id": "loc_temple", "name": "东岳庙", "time_of_day": "afternoon", "environment_prompt": "Song temple courtyard"}
            ],
            "shots": [
                {
                    "excerpt": "锦儿急报",
                    "location_id": "loc_temple",
                    "same_scene_as_prev": False,
                    "character_ids": ["lin_niangzi", "jin_er"],
                    "shot_size": "ots",
                    "blocking": "{{lin_niangzi}} screen-left; {{jin_er}} screen-right looking left holding bamboo basket",
                    "speaker": "锦儿",
                    "dialogue": "娘子快走！",
                    "keyframe_prompt": "In {{loc_temple}}, {{lin_niangzi}} listens to {{jin_er}}.",
                    "video_prompt": "Maidservant urges her forward.",
                },
                {
                    "excerpt": "空镜切转",
                    "location_id": "loc_temple",
                    "same_scene_as_prev": True,
                    "character_ids": ["lin_niangzi"],
                    "keyframe_prompt": "Over-the-shoulder shot (OTS) of {{lin_niangzi}} turning.",
                    "video_prompt": "She turns slowly.",
                },
            ],
        },
        ensure_ascii=False,
    )
    bundle = parse_cinema_director_bundle(raw_json, character_groups=groups)
    sh0, sh1 = bundle["shots"]
    assert sh0["shot_size"] == "OTS"
    assert "screen-left" in sh0["blocking"]
    assert sh0["speaker"] == "锦儿"
    assert sh0["dialogue"] == "娘子快走！"
    # Legacy shot omitting new fields defaults cleanly to ""
    assert sh1["shot_size"] == ""
    assert sh1["blocking"] == ""
    assert sh1["dialogue"] == ""
    assert sh1["speaker"] == ""

    # 3. Keyframe binding weaves shot_size & blocking (resolving {{char_id}} tokens) when absent
    prompt0, refs0 = bind_cinema_keyframe_prompt_and_refs(
        sh0,
        char_anchor_map={"lin_niangzi": "lin.png", "jin_er": "jin.png"},
        group_anchor_cnames=["lin.png"],
        loc_plate_map={"loc_temple": "temple.png"},
    )
    assert refs0 == ["lin.png", "jin.png", "temple.png"]
    assert "over-the-shoulder shot (OTS)" in prompt0
    assert "Blocking & composition:" in prompt0
    assert "<image1> screen-left; <image2> screen-right" in prompt0
    assert "{{" not in prompt0

    # 4. Deduplication: when shot_size and blocking are already present, do not repeat them
    sh_dup = dict(sh0)
    sh_dup["keyframe_prompt"] = (
        "Over-the-shoulder shot (OTS) in {{loc_temple}}: "
        "{{lin_niangzi}} screen-left; {{jin_er}} screen-right looking left holding bamboo basket."
    )
    prompt_dup, _ = bind_cinema_keyframe_prompt_and_refs(
        sh_dup,
        char_anchor_map={"lin_niangzi": "lin.png", "jin_er": "jin.png"},
        group_anchor_cnames=["lin.png"],
        loc_plate_map={"loc_temple": "temple.png"},
    )
    assert "Camera framing:" not in prompt_dup
    assert "Blocking & composition:" not in prompt_dup


def test_turnaround_sheets_1152x768_vs_portrait_768x1024(tmp_path):
    chars, locs, shots = _sample_bundle()
    fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nactor_ref").decode("ascii")

    # Mode A: use_turnaround_sheets=True -> 1152x768 3-view turnaround sheets for uploaded + auto-cast
    state_t = StudioState(work_dir=tmp_path / "turnaround")
    state_t.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "fp8", "qwen.safetensors", ["--highvram"])
    wfs_t: list[dict] = []
    freed = {"count": 0}

    class FakeImg:
        def free_models(self):
            freed["count"] += 1

        def run_workflow(self, wf, dest_path=None, **kwargs):
            wfs_t.append(wf)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"\x89PNG\r\n\x1a\nturnaround_sheet")
            return 0.2

    state_t.ensure_comfy_ready = lambda: FakeImg()
    summary = state_t.build_article_cinema_storyboard(
        title="三视图测试",
        shots=shots,
        characters=chars,
        locations=locs,
        refs=[{"type": "b64", "data": fake_b64, "label": "张若贞/林娘子"}],
        use_turnaround_sheets=True,
        width=640,
        height=832,
        seed=42,
    )
    assert summary["storyboard_ready"] is True
    assert summary["use_turnaround_sheets"] is True
    assert summary["character_count"] == 2
    assert summary["location_count"] == 2
    assert summary["keyframe_count"] == 3
    assert freed["count"] == 1
    assert state_t.article_storyboard_ready is True

    # Uploaded lead uses 2-step High-Fidelity Anchor:
    # Workflow 0 = 768x1024 Hero Costume Portrait (ref_resolution=768),
    # Workflow 1 = 1152x768 3-view turnaround anchored on [Hero Portrait, raw_ref],
    # Workflow 2 = 1152x768 auto-cast 3-view turnaround!
    assert wfs_t[0]["5"]["inputs"]["width"] == 768 and wfs_t[0]["5"]["inputs"]["height"] == 1024
    assert wfs_t[1]["5"]["inputs"]["width"] == 1152 and wfs_t[1]["5"]["inputs"]["height"] == 768
    assert wfs_t[2]["5"]["inputs"]["width"] == 1152 and wfs_t[2]["5"]["inputs"]["height"] == 768
    assert "3-view character turnaround" in wfs_t[1]["4"]["inputs"]["prompt"]
    assert "rear view" in wfs_t[1]["4"]["inputs"]["prompt"]
    assert "3-view character turnaround" in wfs_t[2]["4"]["inputs"]["prompt"]
    # Location plates (3, 4) & keyframes (5, 6, 7) remain 896x1152 (~1MP)
    assert wfs_t[3]["5"]["inputs"]["width"] == 896 and wfs_t[3]["5"]["inputs"]["height"] == 1152
    assert wfs_t[5]["5"]["inputs"]["width"] == 896 and wfs_t[5]["5"]["inputs"]["height"] == 1152

    snap = state_t.snapshot()
    assert snap["article_storyboard_ready"] is True
    assert snap["article_storyboard_summary"]["keyframe_size"] == "896x1152"
    assert all(a["is_turnaround"] is True and a["prompt"] and a["id"] for a in snap["article_styled_anchors"])
    assert all(p["prompt"] and p["id"] for p in snap["article_location_plates"])
    assert snap["article_keyframes"][0]["shot_size"] == "WS"
    assert snap["article_keyframes"][0]["dialogue"] == "愿夫君平安顺遂。"
    assert snap["article_keyframes"][1]["shot_size"] == "OTS"
    assert snap["article_keyframes"][1]["speaker"] == "锦儿"

    # Mode B: use_turnaround_sheets=False -> 768x1024 portraits
    state_p = StudioState(work_dir=tmp_path / "portrait")
    state_p.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "fp8", "qwen.safetensors", ["--highvram"])
    wfs_p: list[dict] = []

    class FakeImgP:
        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            wfs_p.append(wf)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"\x89PNG\r\n\x1a\nportrait")
            return 0.2

    state_p.ensure_comfy_ready = lambda: FakeImgP()
    state_p.build_article_cinema_storyboard(
        title="单人定妆测试",
        shots=shots,
        characters=chars,
        locations=locs,
        refs=[{"type": "b64", "data": fake_b64, "label": "张若贞/林娘子"}],
        use_turnaround_sheets=False,
        width=640,
        height=832,
        seed=42,
    )
    assert wfs_p[0]["5"]["inputs"]["width"] == 768 and wfs_p[0]["5"]["inputs"]["height"] == 1024
    assert wfs_p[1]["5"]["inputs"]["width"] == 768 and wfs_p[1]["5"]["inputs"]["height"] == 1024
    assert all(a["is_turnaround"] is False for a in state_p.snapshot()["article_styled_anchors"])


def test_storyboard_gate_http_regenerate_and_reuse_pro_postprod(tmp_path):
    chars, locs, shots = _sample_bundle()
    fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nlead_selfie").decode("ascii")
    has_ffmpeg = shutil.which("ffmpeg") is not None
    clip_bytes_list: list[bytes] = []
    if has_ffmpeg:
        clip_bytes_list = [
            _make_sample_mp4(tmp_path / "c1.mp4", duration=1.6, color="sienna", freq=440),
            _make_sample_mp4(tmp_path / "c2.mp4", duration=1.6, color="navy", freq=550),
            _make_sample_mp4(tmp_path / "c3.mp4", duration=1.6, color="darkgreen", freq=660),
        ]
    else:
        clip_bytes_list = [b"0000ftypmp42C1", b"0000ftypmp42C2", b"0000ftypmp42C3"]

    state = StudioState(work_dir=tmp_path / "studio")
    state.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "fp8", "qwen.safetensors", ["--highvram"])

    img_wfs: list[dict] = []
    vid_wfs: list[dict] = []
    img_freed = {"count": 0}
    vid_idx = {"i": 0}

    class FakeImg:
        def free_models(self):
            img_freed["count"] += 1

        def run_workflow(self, wf, dest_path=None, **kwargs):
            img_wfs.append(wf)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"\x89PNG\r\n\x1a\nimg_" + str(len(img_wfs)).encode("ascii"))
            return 0.1

    class FakeVid:
        def has_node(self, n):
            return True

        def run_workflow(self, wf, dest_path=None, **kwargs):
            vid_wfs.append(wf)
            idx = vid_idx["i"] % len(clip_bytes_list)
            vid_idx["i"] += 1
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(clip_bytes_list[idx])
            return 0.2

    state.ensure_comfy_ready = lambda: FakeImg()
    state.ensure_h3_video_ready = lambda **kw: (FakeVid(), None)

    srv = create_studio_server("127.0.0.1", 0, state)
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 0. Regenerate before storyboard build returns 400; invalid args return 400
        code_bad, body_bad = _http_json(
            f"{base_url}/api/article_regenerate_asset",
            method="POST",
            payload={"asset_type": "", "asset_id": ""},
        )
        assert code_bad == 400 and body_bad["ok"] is False

        code_nobuild, body_nobuild = _http_json(
            f"{base_url}/api/article_regenerate_asset",
            method="POST",
            payload={"asset_type": "keyframe", "asset_id": "cin_0001"},
        )
        assert code_nobuild == 400 and body_nobuild["ok"] is False

        # 1. POST /api/article_storyboard_build stops cleanly BEFORE Stage 3 with article_storyboard_ready=True
        code, body = _http_json(
            f"{base_url}/api/article_storyboard_build",
            method="POST",
            payload={
                "title": "岳庙风波",
                "shots": shots,
                "characters": chars,
                "locations": locs,
                "refs": [{"type": "b64", "data": fake_b64, "label": "张若贞/林娘子"}],
                "use_turnaround_sheets": True,
                "continuity_mode": "per_shot_i2v",
                "width": 640,
                "height": 832,
                "seed": 77,
            },
        )
        assert code == 200 and body["ok"] is True
        snap = _wait_idle(base_url)
        assert snap["last_error"] == ""
        assert snap["article_storyboard_ready"] is True
        assert snap["article_storyboard_summary"] == {
            "title": "岳庙风波",
            "shot_count": 3,
            "character_count": 2,
            "location_count": 2,
            "keyframe_count": 3,
            "keyframe_size": "896x1152",
        }
        # Uploaded lead (2-step Hero Portrait + Turnaround = 2) + 1 auto-cast + 2 location plates + 3 keyframes = 8 Qwen-Image calls, ZERO video calls!
        assert len(img_wfs) == 8
        assert len(vid_wfs) == 0
        assert img_freed["count"] == 1

        orig_char_url = snap["article_styled_anchors"][0]["url"]
        orig_loc_url = snap["article_location_plates"][0]["url"]
        orig_kf2_url = snap["article_keyframes"][1]["url"]
        orig_char_cname = state.article_cinema_ctx["char_anchor_map"]["lin_niangzi"]
        orig_loc_cname = state.article_cinema_ctx["loc_plate_map"]["loc_temple"]

        # 2. Single-card regenerate: uploaded character (2-step Hero Portrait + 1152x768 Turnaround!)
        code, body = _http_json(
            f"{base_url}/api/article_regenerate_asset",
            method="POST",
            payload={
                "asset_type": "character",
                "asset_id": "lin_niangzi",
                "prompt": "Updated 3-view turnaround sheet of Lin Niangzi in ivory silk ruqun",
                "seed": 901,
            },
        )
        assert code == 200 and body["ok"] is True
        snap = _wait_idle(base_url)
        assert snap["last_error"] == ""
        assert len(img_wfs) == 10
        assert img_wfs[-2]["5"]["inputs"]["width"] == 768 and img_wfs[-2]["5"]["inputs"]["height"] == 1024
        assert img_wfs[-1]["5"]["inputs"]["width"] == 1152 and img_wfs[-1]["5"]["inputs"]["height"] == 768
        assert "ivory silk ruqun" in img_wfs[-1]["4"]["inputs"]["prompt"]
        assert snap["article_styled_anchors"][0]["url"] != orig_char_url
        assert snap["article_styled_anchors"][0]["prompt"] == "Updated 3-view turnaround sheet of Lin Niangzi in ivory silk ruqun"
        new_char_cname = state.article_cinema_ctx["char_anchor_map"]["lin_niangzi"]
        assert new_char_cname != orig_char_cname
        assert (state.comfy_dir / "input" / new_char_cname).is_file()

        # 3. Single-card regenerate: location (1 workflow only, 896x1152!)
        code, body = _http_json(
            f"{base_url}/api/article_regenerate_asset",
            method="POST",
            payload={
                "asset_type": "location",
                "asset_id": "loc_temple",
                "prompt": "Sunlit Song temple courtyard with tall cypress trees and crisp shadows",
                "seed": 902,
            },
        )
        assert code == 200 and body["ok"] is True
        snap = _wait_idle(base_url)
        assert snap["last_error"] == ""
        assert len(img_wfs) == 11
        assert img_wfs[-1]["5"]["inputs"]["width"] == 896 and img_wfs[-1]["5"]["inputs"]["height"] == 1152
        assert snap["article_location_plates"][0]["url"] != orig_loc_url
        new_loc_cname = state.article_cinema_ctx["loc_plate_map"]["loc_temple"]
        assert new_loc_cname != orig_loc_cname
        assert (state.comfy_dir / "input" / new_loc_cname).is_file()

        # 4. Single-card regenerate: keyframe cin_0002 (picks up UPDATED character + UPDATED location!)
        code, body = _http_json(
            f"{base_url}/api/article_regenerate_asset",
            method="POST",
            payload={
                "asset_type": "keyframe",
                "asset_id": "cin_0002",
                "prompt": "Tense OTS in {{loc_temple}}: {{lin_niangzi}} glances over shoulder at {{jin_er}}.",
                "video_prompt": "Updated Stage 3 motion: she turns sharply with resolute gaze.",
                "seed": 903,
            },
        )
        assert code == 200 and body["ok"] is True
        snap = _wait_idle(base_url)
        assert snap["last_error"] == ""
        assert len(img_wfs) == 12
        kf_wf = img_wfs[-1]
        loaded_images = [
            node["inputs"]["image"]
            for node in kf_wf.values()
            if isinstance(node, dict) and node.get("class_type") == "LoadImage"
        ]
        # Verify regenerated keyframe automatically uses the freshly regenerated character & location plate!
        assert new_char_cname in loaded_images
        assert new_loc_cname in loaded_images
        assert snap["article_keyframes"][1]["url"] != orig_kf2_url
        assert snap["article_keyframes"][1]["video_prompt"] == "Updated Stage 3 motion: she turns sharply with resolute gaze."
        assert snap["article_director_shots"][1]["video_prompt"] == "Updated Stage 3 motion: she turns sharply with resolute gaze."
        regen_kf2_cname = state.article_cinema_ctx["keyframe_cnames"][1]
        assert img_freed["count"] == 4  # 1 initial build + 3 single-card regens

        # 5. Stage 3 via POST /api/article_video_run with reuse_storyboard=True & pro_postprod=True
        #    MUST skip Stage 1 & Stage 2 (ZERO new Qwen-Image calls!) and deliver MP4 + SRT + FCPXML!
        code, body = _http_json(
            f"{base_url}/api/article_video_run",
            method="POST",
            payload={
                "pipeline_mode": "cinema_fl2va",
                "title": "岳庙风波",
                "reuse_storyboard": True,
                "pro_postprod": True,
                "burn_subtitles": False,
                "auto_merge": has_ffmpeg,
                "continuity_mode": "per_shot_i2v",
                "width": 640,
                "height": 832,
                "duration_sec": 5.0,
                "quality_mode": "turbo8",
            },
        )
        assert code == 200 and body["ok"] is True
        snap = _wait_idle(base_url, timeout_s=30.0)
        assert snap["last_error"] == ""
        # ZERO additional image workflows! Stage 1 & Stage 2 were skipped!
        assert len(img_wfs) == 12
        # All 3 video clips rendered in Stage 3!
        assert len(vid_wfs) == 3
        # Clip 2 uses the freshly regenerated keyframe & updated video_prompt!
        ff_node_id = vid_wfs[1]["4"]["inputs"]["first_frame"][0]
        assert vid_wfs[1][ff_node_id]["inputs"]["image"] == regen_kf2_cname
        assert vid_wfs[1]["4"]["inputs"]["prompt"] == "Updated Stage 3 motion: she turns sharply with resolute gaze."

        if has_ffmpeg:
            assert len(snap["merged_videos"]) == 1
            merged = snap["merged_videos"][0]
            assert merged["pro_postprod"] is True
            assert merged["clip_count"] == 3
            assert merged["url"].startswith("/files/videos/merged/")
            assert merged["srt_url"].startswith("/files/videos/merged/")
            assert merged["fcpxml_url"].startswith("/files/videos/merged/")

            # Verify HTTP /files/ serves MP4, SRT, and FCPXML with exact MIME types & valid contents!
            with urllib.request.urlopen(f"{base_url}{merged['url']}", timeout=10) as r_mp4:
                assert r_mp4.status == 200
                assert r_mp4.headers.get("Content-Type") == "video/mp4"
                assert len(r_mp4.read()) > 1024

            with urllib.request.urlopen(f"{base_url}{merged['srt_url']}", timeout=10) as r_srt:
                assert r_srt.status == 200
                assert "text/plain" in (r_srt.headers.get("Content-Type") or "")
                srt_body = r_srt.read().decode("utf-8")
                assert "林娘子: 愿夫君平安顺遂。" in srt_body
                assert "锦儿: 娘子，外面似有恶客闯入！" in srt_body
                assert "黄昏长廊回望" in srt_body

            with urllib.request.urlopen(f"{base_url}{merged['fcpxml_url']}", timeout=10) as r_xml:
                assert r_xml.status == 200
                assert "application/xml" in (r_xml.headers.get("Content-Type") or "")
                xml_body = r_xml.read().decode("utf-8")
                root = ET.fromstring(xml_body)
                assert root.tag == "fcpxml"
                assert len(root.findall(".//asset-clip")) == 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_reuse_storyboard_honors_caller_video_prompt_overrides_and_busy_409(tmp_path):
    chars, locs, shots = _sample_bundle()
    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "fp8", "qwen.safetensors", ["--highvram"])
    img_calls = {"n": 0}
    vid_prompts: list[str] = []

    class FakeImg:
        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            img_calls["n"] += 1
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"\x89PNG\r\n\x1a\nimg")
            return 0.1

    class FakeVid:
        def has_node(self, n):
            return True

        def run_workflow(self, wf, dest_path=None, **kwargs):
            vid_prompts.append(wf["4"]["inputs"]["prompt"])
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"0000ftypmp42VID")
            return 0.1

    state.ensure_comfy_ready = lambda: FakeImg()
    state.ensure_h3_video_ready = lambda **kw: (FakeVid(), None)

    state.build_article_cinema_storyboard(
        title="覆写测试",
        shots=shots,
        characters=chars,
        locations=locs,
        use_turnaround_sheets=True,
    )
    img_count_after_build = img_calls["n"]

    # Direct call with reuse_storyboard=True + sparse shot_id override targeting ONLY cin_0002
    # Must NOT bleed onto cin_0001 via positional fallback!
    orig_vp1 = shots[0]["video_prompt"]
    orig_vp3 = shots[2]["video_prompt"]
    res = state.run_article_cinema_job(
        title="覆写测试",
        shots=[{"shot_id": "cin_0002", "video_prompt": "ONLY_SHOT_2_OVERRIDE"}],
        reuse_storyboard=True,
        auto_merge=False,
    )
    assert res["reused_storyboard"] is True
    assert img_calls["n"] == img_count_after_build  # Stage 1 & 2 completely skipped
    assert vid_prompts == [orig_vp1, "ONLY_SHOT_2_OVERRIDE", orig_vp3]

    # HTTP 409 check when busy + empty/non-numeric seed resilience across endpoints
    srv = create_studio_server("127.0.0.1", 0, state)
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Empty / invalid seed strings must NOT crash do_POST with ValueError / RemoteDisconnected
        code_empty, body_empty = _http_json(
            f"{base_url}/api/article_regenerate_asset",
            method="POST",
            payload={"asset_type": "keyframe", "asset_id": "cin_0001", "seed": ""},
        )
        assert code_empty == 200 and body_empty["ok"] is True
        snap_empty = _wait_idle(base_url)
        assert snap_empty["last_error"] == ""

        code_bad_seed, body_bad_seed = _http_json(
            f"{base_url}/api/article_regenerate_asset",
            method="POST",
            payload={"asset_type": "location", "asset_id": "loc_temple", "seed": "not-a-number"},
        )
        assert code_bad_seed == 200 and body_bad_seed["ok"] is True
        snap_bad = _wait_idle(base_url)
        assert snap_bad["last_error"] == ""

        code_run_empty_seed, body_run_empty_seed = _http_json(
            f"{base_url}/api/article_video_run",
            method="POST",
            payload={
                "pipeline_mode": "cinema_fl2va",
                "title": "空种子测试",
                "reuse_storyboard": True,
                "auto_merge": False,
                "seed": "",
            },
        )
        assert code_run_empty_seed == 200 and body_run_empty_seed["ok"] is True
        snap_run = _wait_idle(base_url)
        assert snap_run["last_error"] == ""

        with state.lock:
            state.busy = True
        code, body = _http_json(
            f"{base_url}/api/article_regenerate_asset",
            method="POST",
            payload={"asset_type": "keyframe", "asset_id": "cin_0001", "seed": ""},
        )
        assert code == 409 and body["ok"] is False
    finally:
        with state.lock:
            state.busy = False
        srv.shutdown()
        srv.server_close()
