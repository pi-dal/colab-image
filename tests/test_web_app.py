import base64
import io
import json
import threading
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

from qwen_colab.book_parser import ParsedBook
from qwen_colab.novel import ChapterChunk, CharacterCard
from qwen_colab.web_app import (
    StudioState,
    create_studio_server,
    format_eta,
    resolve_director_llm,
    stream_chat_completion,
)


def test_resolve_director_llm_picks_fast_9b_on_t4_and_27b_on_l4():
    fast_url, fast_fn, fast_label = resolve_director_llm("auto", vram_mb=15360)
    assert "9B-abliterated" in fast_fn
    assert "9B" in fast_label
    assert fast_url.endswith(fast_fn)

    pro_url, pro_fn, pro_label = resolve_director_llm("auto", vram_mb=23034)
    assert "27B-abliterated" in pro_fn
    assert "27B" in pro_label
    assert pro_url.endswith(pro_fn)

    forced_fast = resolve_director_llm("fast9b", vram_mb=40960)
    assert "9B-abliterated" in forced_fast[1]


def test_stream_chat_completion_parses_sse_and_reports_progress():
    class FakeLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert req_body.get("stream") is True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = ['{"global_style":"noir",', '"characters":[],', '"scenes":[]}']
            for ch in chunks:
                line = f"data: {json.dumps({'choices': [{'delta': {'content': ch}}]})}\n\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = HTTPServer(("127.0.0.1", 0), FakeLlamaHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    seen = []
    try:
        content, toks, elapsed = stream_chat_completion(
            f"http://127.0.0.1:{port}",
            {"messages": [{"role": "user", "content": "hi"}]},
            on_progress=lambda tk, el, tps: seen.append((tk, el, tps)),
        )
        assert json.loads(content)["global_style"] == "noir"
        assert toks == 3
        assert elapsed > 0
        assert len(seen) >= 1 and seen[-1][0] == 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_studio_state_progress_and_eta_snapshot(tmp_path):
    state = StudioState(work_dir=tmp_path)
    state.set_progress(2.5, 5, eta_s=135)
    snap = state.snapshot()
    assert snap["progress"]["percent"] == 50
    assert snap["progress"]["eta_seconds"] == 135
    assert snap["progress"]["eta_text"] == "约 2 分 15 秒"
    assert format_eta(42) == "约 42 秒"


def test_web_api_cancel_job_interrupts_busy_task(tmp_path):
    state = StudioState(work_dir=tmp_path)
    gate = threading.Event()
    released = threading.Event()

    def slow_job():
        gate.set()
        for _ in range(50):
            state.raise_if_cancelled()
            released.wait(0.02)

    assert state.launch_bg(slow_job) is True
    assert gate.wait(timeout=2)

    server = create_studio_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        req = urllib.request.Request(f"{base}/api/cancel_job", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            resp = json.loads(r.read().decode("utf-8"))
            assert resp["ok"] is True

        for _ in range(40):
            if not state.busy:
                break
            released.wait(0.05)
        assert state.busy is False
        assert state.stage_label == "已终止"
    finally:
        server.shutdown()
        server.server_close()



def test_web_api_upload_book_list_chapters_and_download_zip(tmp_path):
    state = StudioState(work_dir=tmp_path)
    server = create_studio_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. GET / serves UI HTML with all 3 explicit workspaces (小说 / 文生图 / 图生图)
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200
            assert "epub" in html.lower()
            assert "文生图" in html
            assert "图生图" in html
            assert "LLM 自动分配" in html

        # 2. Upload a multi-chapter TXT book
        raw_txt = "第一章 初遇\n雨夜书店。\n\n第二章 重逢\n天台霓虹。\n\n第三章 远航\n黎明码头。".encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/upload_book",
            data=raw_txt,
            headers={"X-Filename": "harbor.txt", "Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            resp = json.loads(r.read().decode("utf-8"))
            assert resp["ok"] is True
            assert len(resp["chapters"]) == 3
            assert resp["chapters"][1]["title"] == "第二章 重逢"

        # 3. Verify GET /api/state reflects uploaded chapters & GET /api/chapter/2 returns full text
        with urllib.request.urlopen(f"{base}/api/chapter?index=2", timeout=5) as r:
            ch2 = json.loads(r.read().decode("utf-8"))
            assert "天台霓虹" in ch2["text"]

        # 4. Verify ZIP download works cleanly
        with urllib.request.urlopen(f"{base}/api/download_zip", timeout=5) as r:
            zbytes = r.read()
            assert r.status == 200
            assert zbytes[:2] == b"PK"
    finally:
        server.shutdown()
        server.server_close()



def test_preset_character_reference_image_lifecycle_and_persistence(tmp_path):
    state = StudioState(work_dir=tmp_path)
    server = create_studio_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    fake_png = b"\x89PNG\r\n\x1a\nfake-image-payload"
    try:
        # 1. Pre-register a character with MULTIPLE custom reference images BEFORE uploading a book
        req = urllib.request.Request(
            f"{base}/api/upsert_character",
            data=json.dumps(
                {
                    "name": "林娘子",
                    "aliases": "张若贞, 林夫人",
                    "appearance": "",
                    "images_b64": [
                        base64.b64encode(fake_png).decode("ascii"),
                        base64.b64encode(fake_png + b"2").decode("ascii"),
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            res = json.loads(r.read().decode("utf-8"))
            assert res["ok"] is True
            cid = res["character"]["id"]
            assert res["character"]["anchor_locked"] is True
            assert res["character"]["anchor_count"] == 2
            assert len(res["character"]["anchor_urls"]) == 2
            assert res["character"]["aliases"] == ["张若贞", "林夫人"]

        # Append a 3rd reference angle via /api/upload_anchor?mode=append
        app_req = urllib.request.Request(
            f"{base}/api/upload_anchor?char_id={cid}&mode=append",
            data=fake_png + b"3",
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(app_req, timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True
        assert len(state.anchor_rels[cid]) == 3

        # 2. Uploading a book preserves the pre-locked custom character & ALL 3 reference images
        book_req = urllib.request.Request(
            f"{base}/api/upload_book",
            data="第一回 庙会\n林娘子焚香。".encode("utf-8"),
            headers={"X-Filename": "book.txt", "Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(book_req, timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True

        with urllib.request.urlopen(f"{base}/api/state", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert cid in st["bible"]
            assert st["bible"][cid]["anchor_locked"] is True
            assert st["bible"][cid]["anchor_count"] == 3
            anchor_url = st["bible"][cid]["anchor_url"]
            assert anchor_url.startswith(f"/files/anchors/{cid}.png")

        # 3. Verify a brand-new StudioState restores all 3 persisted reference anchors from disk
        restarted = StudioState(work_dir=tmp_path)
        assert cid in restarted.bible
        assert cid in restarted.custom_anchor_cids
        assert restarted.anchor_rel[cid] == f"anchors/{cid}.png"
        assert len(restarted.anchor_rels[cid]) == 3

        # Remove just the 2nd reference angle (index=1) -> 2 remaining
        rm_one = urllib.request.Request(
            f"{base}/api/clear_anchor",
            data=json.dumps({"char_id": cid, "index": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(rm_one, timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True
        assert len(state.anchor_rels[cid]) == 2

        # 4. Bind an existing generated image (t2i) to a second character via source_rel_path
        t2i_file = state.out_dir / "t2i" / "sample.png"
        t2i_file.parent.mkdir(parents=True, exist_ok=True)
        t2i_file.write_bytes(fake_png)
        bind_req = urllib.request.Request(
            f"{base}/api/upsert_character",
            data=json.dumps({"name": "高衙内", "source_rel_path": "t2i/sample.png"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(bind_req, timeout=5) as r:
            res2 = json.loads(r.read().decode("utf-8"))
            assert res2["ok"] is True
            cid2 = res2["character"]["id"]
            assert res2["character"]["anchor_locked"] is True

        # 5. Scene character_ids can be reassigned via /api/update_plan
        state.scenes = [
            {
                "scene_id": "ch001_p01",
                "chapter_index": 1,
                "chapter_title": "第一回",
                "excerpt": "林娘子焚香",
                "character_ids": [cid],
                "visual_prompt": "Temple courtyard",
                "image_rel_path": "",
                "image_url": "",
            }
        ]
        upd_req = urllib.request.Request(
            f"{base}/api/update_plan",
            data=json.dumps(
                {
                    "bible": {},
                    "scenes": [{"scene_id": "ch001_p01", "visual_prompt": "Updated prompt", "character_ids": [cid, cid2]}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(upd_req, timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True
        assert state.scenes[0]["character_ids"] == [cid, cid2]

        # 6. Clear anchor & delete character
        clr_req = urllib.request.Request(
            f"{base}/api/clear_anchor",
            data=json.dumps({"char_id": cid2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(clr_req, timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True
        assert cid2 not in state.custom_anchor_cids

        del_req = urllib.request.Request(
            f"{base}/api/delete_character",
            data=json.dumps({"char_id": cid2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(del_req, timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True
        assert cid2 not in state.bible
        assert state.scenes[0]["character_ids"] == [cid]
    finally:
        server.shutdown()
        server.server_close()



def test_project_zip_import_restores_bible_locked_anchors_scenes_and_images(tmp_path):
    # Build a project ZIP matching the structure of downloaded illustrated packs
    fake_png = b"\x89PNG\r\n\x1a\nfake-png"
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr(
            "bible.json",
            json.dumps(
                {
                    "lin_niangzi": {
                        "id": "lin_niangzi",
                        "name": "林娘子",
                        "appearance": "elegant Song dynasty woman",
                        "current_outfit": "celadon robe",
                        "aliases": ["张若贞"],
                    }
                },
                ensure_ascii=False,
            ),
        )
        zf.writestr(
            "storyboard.json",
            json.dumps(
                {
                    "title": "贞芸劫",
                    "global_style": "cinematic film still",
                    "scenes": [
                        {
                            "scene_id": "ch004_p01",
                            "chapter_index": 4,
                            "chapter_title": "第一回",
                            "excerpt": "焚香祷告",
                            "character_ids": ["lin_niangzi"],
                            "visual_prompt": "Temple hall",
                            "image_rel_path": "images/ch004_p01.png",
                        },
                        {
                            "scene_id": "ch004_p02",
                            "chapter_index": 4,
                            "chapter_title": "第一回",
                            "excerpt": "转身相遇",
                            "character_ids": ["lin_niangzi"],
                            "visual_prompt": "Corridor encounter",
                            "image_rel_path": "",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
        )
        zf.writestr("anchors/lin_niangzi.png", fake_png)
        zf.writestr("anchors/lin_niangzi_2.png", fake_png + b"2")
        zf.writestr("images/ch004_p01.png", fake_png + b"scene1")

    state = StudioState(work_dir=tmp_path)
    server = create_studio_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        req = urllib.request.Request(
            f"{base}/api/import_project_zip",
            data=zbuf.getvalue(),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            resp = json.loads(r.read().decode("utf-8"))
            assert resp["ok"] is True
            assert resp["characters"] == 1
            assert resp["locked_anchors"] == 1
            assert resp["scenes"] == 2
            assert resp["rendered_scenes"] == 1

        with urllib.request.urlopen(f"{base}/api/state", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["bible"]["lin_niangzi"]["anchor_locked"] is True
            assert st["bible"]["lin_niangzi"]["anchor_count"] == 2
            assert st["resume_info"]["rendered_count"] == 1
            assert st["resume_info"]["pending_render_count"] == 1
    finally:
        server.shutdown()
        server.server_close()



def test_render_job_skip_existing_and_preview_limit_only_renders_needed_subset(tmp_path):
    state = StudioState(work_dir=tmp_path)
    state.book = ParsedBook(title="测试书", format="txt", chapters=[ChapterChunk(1, "第一回", "正文")])
    state.bible = {
        "c1": CharacterCard("c1", "林娘子", "woman", "robe"),
        "c2": CharacterCard("c2", "路人甲", "minor char", "shirt"),
    }
    # Pre-create scene 1 image on disk; scenes 2, 3, 4 are unrendered; c2 only appears in scene 4
    img1 = state.out_dir / "images" / "s1.png"
    img1.parent.mkdir(parents=True, exist_ok=True)
    img1.write_bytes(b"\x89PNG\r\n\x1a\nalready")
    state.scenes = [
        {"scene_id": "s1", "chapter_index": 1, "chapter_title": "第一回", "excerpt": "a", "character_ids": ["c1"], "visual_prompt": "p1", "image_rel_path": "images/s1.png", "image_url": "/files/images/s1.png"},
        {"scene_id": "s2", "chapter_index": 1, "chapter_title": "第一回", "excerpt": "b", "character_ids": ["c1"], "visual_prompt": "p2", "image_rel_path": "", "image_url": ""},
        {"scene_id": "s3", "chapter_index": 1, "chapter_title": "第一回", "excerpt": "c", "character_ids": ["c1"], "visual_prompt": "p3", "image_rel_path": "", "image_url": ""},
        {"scene_id": "s4", "chapter_index": 1, "chapter_title": "第一回", "excerpt": "d", "character_ids": ["c2"], "visual_prompt": "p4", "image_rel_path": "", "image_url": ""},
    ]

    rendered_files: list[str] = []

    class FakeComfy:
        def render_to_path(self, wf, dest_png, **kwargs):
            dest_png.parent.mkdir(parents=True, exist_ok=True)
            dest_png.write_bytes(b"\x89PNG\r\n\x1a\nnew")
            rendered_files.append(dest_png.name)
            return 0.1

    state.ensure_comfy_ready = lambda: FakeComfy()
    # Preview limit=2 should skip s1, render anchor c1 (NOT c2!) and scenes s2 & s3 only
    state.run_render_job(width=896, height=1152, skip_existing=True, limit=2)
    assert rendered_files == ["c1.png", "s2.png", "s3.png"]
    assert state.scenes[1]["image_rel_path"] == "images/s2.png"
    assert state.scenes[2]["image_rel_path"] == "images/s3.png"
    assert state.scenes[3]["image_rel_path"] == ""


def test_storyboard_checkpoint_persistence_and_resume_info_counts(tmp_path):
    state = StudioState(work_dir=tmp_path)
    long_text = "\n\n".join(["这是一个长段落用来触发分段拆镜测试。" * 40 for _ in range(5)])
    state.book = ParsedBook(title="长章测试", format="txt", chapters=[ChapterChunk(1, "第一回", long_text)])
    state._persist_book()
    state.selected_indices = [1]
    state.global_style = "cinematic film still"
    state.completed_beats = {1: 1}
    state.last_extract_config = {"chapter_indices": [1], "pacing": "auto", "llm_tier": "auto", "scenes_per_chapter": None, "style": "cinematic film still"}
    t2i_img = state.out_dir / "t2i" / "demo.png"
    t2i_img.parent.mkdir(parents=True, exist_ok=True)
    t2i_img.write_bytes(b"\x89PNG\r\n\x1a\nt2i")
    state.t2i_history = [{"filename": "demo.png", "prompt": "hi", "rel_path": "t2i/demo.png", "url": "/files/t2i/demo.png"}]
    state.scenes = [{"scene_id": "ch001_p01", "chapter_index": 1, "chapter_title": "第一回", "excerpt": "段", "character_ids": [], "visual_prompt": "v", "image_rel_path": "", "image_url": ""}]
    state._persist_storyboard()

    restarted = StudioState(work_dir=tmp_path)
    snap = restarted.snapshot()
    assert snap["selected_indices"] == [1]
    assert snap["global_style"] == "cinematic film still"
    assert snap["chapters"][0]["completed_beats"] == 1
    assert snap["chapters"][0]["total_beats"] >= 2
    assert snap["chapters"][0]["scene_count"] == 1
    assert len(snap["t2i_history"]) == 1
    assert "已恢复项目进度" in snap["status_message"]
    assert snap["resume_info"]["can_resume_extract"] is True
    assert snap["resume_info"]["remaining_extract_beats"] >= 1
    assert snap["resume_info"]["next_target"]["mode"] == "resume_chapter"
    assert snap["resume_info"]["next_target"]["chapter_index"] == 1

    # Once Chapter 1 completes all beats, next_target automatically advances to Chapter 2
    state.book = ParsedBook(
        title="长章测试",
        format="txt",
        chapters=[
            ChapterChunk(1, "第一回", long_text),
            ChapterChunk(2, "第二回", "新章节正文。"),
        ],
    )
    total_b1 = snap["chapters"][0]["total_beats"]
    state.completed_beats = {1: total_b1}
    snap2 = state.snapshot()
    assert snap2["resume_info"]["next_target"]["mode"] == "next_chapter"
    assert snap2["resume_info"]["next_target"]["chapter_index"] == 2
    assert snap2["resume_info"]["next_target"]["chapter_title"] == "第二回"


def test_drive_auto_sync_mirrors_outputs_and_zip_when_mounted(tmp_path, monkeypatch):
    drive_root = tmp_path / "fake_mydrive"
    drive_root.mkdir()
    monkeypatch.setenv("QWEN_DRIVE_ROOT", str(drive_root))

    state = StudioState(work_dir=tmp_path / "work")
    state.book = ParsedBook(title="贞芸劫/试看", format="epub", chapters=[ChapterChunk(1, "第一回", "正文")])
    img = state.out_dir / "images" / "ch001_p01.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    img.write_bytes(b"\x89PNG\r\n\x1a\nimg1")
    (state.out_dir / "illustrated_novel.html").write_text("<html>ok</html>", encoding="utf-8")

    res = state.sync_to_drive(include_zip=True)
    assert res["mounted"] is True
    assert res["copied"] >= 2
    target = drive_root / "QwenImageStudio" / "贞芸劫_试看"
    assert (target / "images" / "ch001_p01.png").is_file()
    assert (target / "illustrated_novel.html").is_file()
    assert (target / "project_pack.zip").is_file()

    # Incremental second sync copies 0 unchanged files even when DriveFS truncates mtime to whole seconds
    import os
    drv_img = target / "images" / "ch001_p01.png"
    st_now = drv_img.stat()
    os.utime(drv_img, (st_now.st_atime, int(st_now.st_mtime) - 5))
    res2 = state.sync_to_drive(include_zip=False)
    assert res2["copied"] == 0
    assert res2["deleted"] == 0

    # Overwriting a re-rendered image updates Drive; deleting a local stale image prunes Drive
    img.write_bytes(b"\x89PNG\r\n\x1a\nimg1-rerendered-v2")
    res3 = state.sync_to_drive(include_zip=False)
    assert res3["copied"] == 1
    assert (target / "images" / "ch001_p01.png").read_bytes() == b"\x89PNG\r\n\x1a\nimg1-rerendered-v2"

    img.unlink()
    res4 = state.sync_to_drive(include_zip=False)
    assert res4["deleted"] == 1
    assert not (target / "images" / "ch001_p01.png").exists()

    snap = state.snapshot()
    assert snap["drive_sync"]["mounted"] is True
    assert snap["drive_sync"]["synced_files"] >= 1


def test_restore_from_drive_rehydrates_existing_images_and_marks_missing_for_rerender(tmp_path, monkeypatch):
    drive_root = tmp_path / "fake_mydrive"
    proj = drive_root / "QwenImageStudio" / "贞芸劫"
    (proj / "anchors").mkdir(parents=True)
    (proj / "images").mkdir(parents=True)
    (proj / "bible.json").write_text(
        json.dumps({"c1": {"id": "c1", "name": "林娘子", "appearance": "woman", "current_outfit": ""}}, ensure_ascii=False),
        encoding="utf-8",
    )
    (proj / "storyboard.json").write_text(
        json.dumps(
            {
                "title": "贞芸劫",
                "global_style": "cinematic",
                "scenes": [
                    {"scene_id": "ch004_p01", "chapter_index": 4, "chapter_title": "第一回", "excerpt": "a", "character_ids": ["c1"], "visual_prompt": "p1", "image_rel_path": "images/ch004_p01.png"},
                    {"scene_id": "ch004_p02", "chapter_index": 4, "chapter_title": "第一回", "excerpt": "b", "character_ids": ["c1"], "visual_prompt": "p2", "image_rel_path": "images/ch004_p02.png"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (proj / "anchors" / "c1.png").write_bytes(b"\x89PNG\r\n\x1a\nface")
    # Only scene 1 made it to Drive; scene 2 is missing
    (proj / "images" / "ch004_p01.png").write_bytes(b"\x89PNG\r\n\x1a\nimg1")
    monkeypatch.setenv("QWEN_DRIVE_ROOT", str(drive_root))

    fresh = StudioState(work_dir=tmp_path / "fresh_vm")
    res = fresh.restore_from_drive()
    assert res["characters"] == 1
    assert res["anchors"] == 1
    assert res["scenes"] == 2
    assert res["rendered_scenes"] == 1
    assert res["pending_scenes"] == 1
    assert fresh.scenes[0]["image_rel_path"] == "images/ch004_p01.png"
    assert fresh.scenes[1]["image_rel_path"] == ""


def test_h3_video_manifest_and_cond_cache_node(tmp_path):
    from qwen_colab.remote_worker import build_h3_video_model_manifest, ensure_h3_cond_cache_node
    from qwen_colab.workflows import select_h3_video_profile

    l4_prof = select_h3_video_profile("NVIDIA L4", 23034)
    manifest = build_h3_video_model_manifest(l4_prof, comfy_dir=str(tmp_path / "ComfyUI"), steps=8)
    names = [m["name"] for m in manifest]
    assert "minimax_h3_fl2va_pruned_w6a8.safetensors" in names
    assert "qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors" in names
    assert "minimax_h3_video_vae_int8_convrot.safetensors" in names
    assert "minimax_h3_sol_vae_int8_convrot.safetensors" in names
    assert "minimax_h3_audio_vae_fp32.safetensors" in names
    # Exact verified HF filename (8-step has NO _768p suffix!)
    assert "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" in names

    node_file = ensure_h3_cond_cache_node(str(tmp_path / "ComfyUI"))
    assert node_file.is_file()
    code = node_file.read_text(encoding="utf-8")
    assert "SaveH3AVCondLatent" in code
    assert "LoadH3AVCondLatent" in code
    assert "NestedTensor" in code


def test_web_app_h3_video_job_available_images_range_streaming_and_ui(tmp_path):
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile("NVIDIA L4", 23034, "fp8", "qwen.safetensors", [])
    # Pre-populate a rendered storyboard image & t2i image so user can pick existing photos for video
    img1 = state.out_dir / "images" / "ch035_p10.png"
    img1.parent.mkdir(parents=True, exist_ok=True)
    img1.write_bytes(b"\x89PNG\r\n\x1a\nframe1")
    t2i_img = state.out_dir / "t2i" / "shot_1.png"
    t2i_img.parent.mkdir(parents=True, exist_ok=True)
    t2i_img.write_bytes(b"\x89PNG\r\n\x1a\nt2ishot")
    state.scenes = [
        {
            "scene_id": "ch035_p10",
            "chapter_index": 35,
            "chapter_title": "第三十五回",
            "excerpt": "秦儿掩嘴一笑",
            "character_ids": [],
            "visual_prompt": "Maid smiling in sunlit courtyard",
            "image_rel_path": "images/ch035_p10.png",
            "image_url": "/files/images/ch035_p10.png",
        }
    ]
    state.t2i_history = [{"filename": "shot_1.png", "prompt": "demo", "rel_path": "t2i/shot_1.png", "url": "/files/t2i/shot_1.png"}]

    calls: list[str] = []

    class FakeComfyVideo:
        def free_models(self):
            calls.append("free")

        def run_workflow(self, wf, dest_path=None, **kwargs):
            if dest_path is None:
                calls.append("encode")
                # Confirm keyframe copied into ComfyUI/input and wired into MiniMaxH3ImageToVideo
                assert wf["4"]["class_type"] == "MiniMaxH3ImageToVideo"
                assert "first_frame" in wf["4"]["inputs"]
                return 1.2
            calls.append("render")
            assert wf["15"]["class_type"] == "SaveVideo"
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"0000ftypmp42FAKE_MP4_STREAM_DATA_1234567890")
            return 2.5

    state.ensure_h3_video_ready = lambda steps=8, extra_lora_url="": (FakeComfyVideo(), None)

    state.run_video_job(
        prompt="Gentle breeze swaying leaves, soft footsteps",
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        seed=42,
        first_source_rel_path="images/ch035_p10.png",
        last_source_rel_path="",
        first_frame_b64="",
        last_frame_b64="",
    )
    # L4 triggers Two-Phase Batch Conditioning Cache: encode -> free -> render!
    assert calls == ["encode", "free", "render"]
    assert len(state.video_history) == 1
    vid_entry = state.video_history[0]
    assert vid_entry["width"] == 640
    assert vid_entry["height"] == 832
    assert vid_entry["steps"] == 8
    assert vid_entry["length"] == 124
    assert vid_entry["mode"] == "i2v"
    assert (state.out_dir / vid_entry["rel_path"]).is_file()

    # Persistence across restart
    restarted = StudioState(work_dir=tmp_path)
    snap = restarted.snapshot()
    assert len(snap["video_history"]) == 1
    assert any(im["rel_path"] == "images/ch035_p10.png" for im in snap["available_images"])
    assert any(im["rel_path"] == "t2i/shot_1.png" for im in snap["available_images"])

    # HTTP server: GET / serves video tab UI, GET /files/videos/... supports Range 206, POST /api/video routes cleanly
    server = create_studio_server("127.0.0.1", 0, restarted)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            html_txt = r.read().decode("utf-8")
            assert "tabVideo" in html_txt
            assert "videoWorkspace" in html_txt
            assert "sendToVideo" in html_txt

        # HTTP Range request for smooth browser MP4 seeking
        req = urllib.request.Request(
            f"{base}/files/{vid_entry['rel_path']}",
            headers={"Range": "bytes=0-11"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 206
            assert r.headers.get("Content-Type") == "video/mp4"
            assert r.headers.get("Accept-Ranges") == "bytes"
            assert r.headers.get("Content-Range", "").startswith("bytes 0-11/")
            assert r.read() == b"0000ftypmp42"
    finally:
        server.shutdown()
        server.server_close()



def test_serve_colab_slice_cached_bytes_range():
    from serve_colab import slice_cached_bytes

    raw = b"0123456789ABCDEF"
    st, hdrs, body = slice_cached_bytes(raw, "")
    assert st == 200 and body == raw
    assert ("Accept-Ranges", "bytes") in hdrs

    st, hdrs, body = slice_cached_bytes(raw, "bytes=0-3")
    assert st == 206 and body == b"0123"
    assert ("Content-Range", "bytes 0-3/16") in hdrs

    st, hdrs, body = slice_cached_bytes(raw, "bytes=12-")
    assert st == 206 and body == b"CDEF"
    assert ("Content-Range", "bytes 12-15/16") in hdrs

    st, hdrs, body = slice_cached_bytes(raw, "bytes=-4")
    assert st == 206 and body == b"CDEF"
    assert ("Content-Range", "bytes 12-15/16") in hdrs

    st, _, body = slice_cached_bytes(raw, "bytes=99-100")
    assert st == 416 and body == b""


def test_reload_workspace_merges_full_storyboard_and_bible(tmp_path):
    state = StudioState(work_dir=tmp_path)
    out = state.out_dir
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "anchors").mkdir(parents=True, exist_ok=True)
    (out / "images" / "ch004_p01.png").write_bytes(b"\x89PNG\r\n\x1a\nch004")
    (out / "images" / "ch035_p10.png").write_bytes(b"\x89PNG\r\n\x1a\nch035")
    (out / "anchors" / "char_lin.png").write_bytes(b"\x89PNG\r\n\x1a\nlin")
    (out / "anchors" / "char_qin.png").write_bytes(b"\x89PNG\r\n\x1a\nqin")

    # bible.json has 2 characters while _cast_cache.json only has 1
    (out / "bible.json").write_text(
        json.dumps(
            {
                "char_lin": {"id": "char_lin", "name": "林冲", "appearance": "Tall warrior"},
                "char_qin": {"id": "char_qin", "name": "秦儿", "appearance": "Maid with braid"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out / "_cast_cache.json").write_text(
        json.dumps(
            {"bible": {"char_qin": {"id": "char_qin", "name": "秦儿", "appearance": "Maid with side braid"}}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    # storyboard.json has full book (2 scenes) while _storyboard_state.json only has latest batch (1 scene)
    (out / "storyboard.json").write_text(
        json.dumps(
            {
                "title": "全书",
                "global_style": "Film still",
                "scenes": [
                    {
                        "scene_id": "ch004_p01",
                        "chapter_index": 4,
                        "chapter_title": "第一回",
                        "excerpt": "初入古刹",
                        "visual_prompt": "Wide shot of {{char_lin}}",
                    },
                    {
                        "scene_id": "ch035_p10",
                        "chapter_index": 35,
                        "chapter_title": "第十九回 (2)",
                        "excerpt": "秦儿掩嘴一笑",
                        "visual_prompt": "Medium shot of {{char_qin}}",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out / "_storyboard_state.json").write_text(
        json.dumps(
            {
                "global_style": "Film still",
                "scenes": [
                    {
                        "scene_id": "ch035_p10",
                        "chapter_index": 35,
                        "chapter_title": "第十九回 (2)",
                        "excerpt": "秦儿掩嘴一笑（更新）",
                        "visual_prompt": "Medium shot of {{char_qin}} smiling",
                        "image_rel_path": "images/ch035_p10.png",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    server = create_studio_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/reload_workspace", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            res = json.loads(r.read().decode("utf-8"))
        assert res["ok"] is True
        assert res["characters"] == 2
        assert res["locked_anchors"] == 2
        assert res["scenes"] == 2
        assert res["rendered_scenes"] == 2
        sids = [s["scene_id"] for s in state.scenes]
        assert sids == ["ch004_p01", "ch035_p10"]
        assert state.scenes[1]["excerpt"] == "秦儿掩嘴一笑（更新）"
        assert state.bible["char_qin"].appearance == "Maid with side braid"
    finally:
        server.shutdown()
        server.server_close()



def test_batch_chapter_video_chunked_two_phase_resume_and_ffmpeg_merge(tmp_path):
    import shutil
    import subprocess
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile("NVIDIA L4", 23034, "fp8", "qwen.safetensors", [])
    (state.out_dir / "images").mkdir(parents=True, exist_ok=True)
    for sid in ("ch034_p01", "ch034_p02", "ch035_p01"):
        (state.out_dir / "images" / f"{sid}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + sid.encode())

    state.bible = {
        "char_qin": CharacterCard(id="char_qin", name="秦儿", appearance="Maid with braid"),
    }
    state.scenes = [
        {
            "scene_id": "ch034_p01",
            "chapter_index": 34,
            "chapter_title": "第十九回",
            "excerpt": "第一幕",
            "visual_prompt": "Wide shot of {{char_qin}} walking into courtyard",
            "image_rel_path": "images/ch034_p01.png",
            "image_url": "/files/images/ch034_p01.png",
        },
        {
            "scene_id": "ch034_p02",
            "chapter_index": 34,
            "chapter_title": "第十九回",
            "excerpt": "第二幕",
            "visual_prompt": "Close up of {{char_qin}} smiling softly",
            "image_rel_path": "images/ch034_p02.png",
            "image_url": "/files/images/ch034_p02.png",
        },
        {
            "scene_id": "ch035_p01",
            "chapter_index": 35,
            "chapter_title": "第十九回 (2)",
            "excerpt": "第三幕",
            "visual_prompt": "Medium shot of {{char_qin}} turning around",
            "image_rel_path": "images/ch035_p01.png",
            "image_url": "/files/images/ch035_p01.png",
        },
    ]

    # Create a tiny valid MP4 template via ffmpeg if available so real ffmpeg concat is tested!
    sample_mp4 = tmp_path / "sample.mp4"
    has_ffmpeg = shutil.which("ffmpeg") is not None
    if has_ffmpeg:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=160x160:d=0.4:r=24",
                "-f", "lavfi", "-i", "anullsrc=r=32000:cl=stereo",
                "-t", "0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(sample_mp4),
            ],
            check=True,
            capture_output=True,
        )
    sample_bytes = sample_mp4.read_bytes() if sample_mp4.is_file() else b"0000ftypmp42FAKE"

    calls: list[str] = []
    seen_prompts: list[str] = []

    class FakeBatchComfy:
        def free_models(self):
            calls.append("free")

        def run_workflow(self, wf, dest_path=None, **kwargs):
            if dest_path is None:
                calls.append("encode")
                seen_prompts.append(wf["4"]["inputs"]["prompt"])
                return 0.5
            calls.append("render")
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(sample_bytes)
            return 1.0

    state.ensure_h3_video_ready = lambda steps=4, extra_lora_url="": (FakeBatchComfy(), None)

    # Chunk size 2 over 3 scenes matching title prefix "第十九回":
    # Chunk 1: encode, encode, free, render, render, free -> Chunk 2: encode, free, render, free
    state.run_batch_scene_videos(
        chapter_title_prefix="第十九回",
        width=640,
        height=832,
        duration_sec=3.0,
        quality_mode="turbo4",
        chunk_size=2,
        overwrite=False,
        auto_merge=has_ffmpeg,
    )

    assert calls == ["encode", "encode", "free", "render", "render", "free", "encode", "free", "render"]
    # Tokens {{char_qin}} cleanly resolved to character name 秦儿!
    assert all("{{" not in p and "秦儿" in p for p in seen_prompts)
    for sid in ("ch034_p01", "ch034_p02", "ch035_p01"):
        assert (state.out_dir / "videos" / "scenes" / f"{sid}.mp4").is_file()
    assert all(sc.get("video_rel_path") for sc in state.scenes)

    # Checkpoint/Resume: re-running with overwrite=False skips all 3 clips!
    calls.clear()
    state.run_batch_scene_videos(
        chapter_title_prefix="第十九回",
        chunk_size=2,
        overwrite=False,
        auto_merge=False,
    )
    assert calls == []

    # Delete 1 clip -> resumes ONLY that 1 missing clip!
    (state.out_dir / "videos" / "scenes" / "ch034_p02.mp4").unlink()
    calls.clear()
    state.run_batch_scene_videos(
        chapter_title_prefix="第十九回",
        chunk_size=2,
        overwrite=False,
        auto_merge=False,
    )
    assert calls == ["encode", "free", "render"]

    if has_ffmpeg:
        assert len(state.merged_videos) == 1
        merged_rel = state.merged_videos[0]["rel_path"]
        assert (state.out_dir / merged_rel).is_file()
        assert state.merged_videos[0]["clip_count"] == 3

        # Persistence across restart + HTTP POST /api/merge_videos & UI markers
        restarted = StudioState(work_dir=tmp_path)
        assert len(restarted.merged_videos) == 1
        assert all(sc.get("video_rel_path") for sc in restarted.scenes)

        server = create_studio_server("127.0.0.1", 0, restarted)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/merge_videos",
                data=json.dumps({"chapter_title_prefix": "第十九回"}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                res = json.loads(r.read().decode("utf-8"))
            assert res["ok"] is True
            assert res["merged"]["clip_count"] == 3

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                html_txt = r.read().decode("utf-8")
            assert "batchVideoScope" in html_txt
            assert "runBatchVideoJob" in html_txt
            assert "mergeChapterVideos" in html_txt
        finally:
            server.shutdown()
            server.server_close()


def test_batch_video_colab_incremental_download_resume_and_local_merge(tmp_path):
    import shutil
    import subprocess
    from batch_video_colab import (
        compute_pending_scene_ids,
        match_scope_scenes,
        merge_local_videos,
        sync_available_scene_videos,
    )

    state = StudioState(work_dir=tmp_path / "remote")
    (state.out_dir / "videos" / "scenes").mkdir(parents=True, exist_ok=True)
    has_ffmpeg = shutil.which("ffmpeg") is not None
    sample_mp4 = tmp_path / "clip.mp4"
    if has_ffmpeg:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "color=c=navy:s=160x160:d=0.4:r=24",
                "-f", "lavfi", "-i", "anullsrc=r=32000:cl=stereo",
                "-t", "0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(sample_mp4),
            ],
            check=True,
            capture_output=True,
        )
    clip_bytes = sample_mp4.read_bytes() if sample_mp4.is_file() else b"0000ftypmp42DEMO"
    (state.out_dir / "videos" / "scenes" / "ch034_p01.mp4").write_bytes(clip_bytes)
    (state.out_dir / "videos" / "scenes" / "ch034_p02.mp4").write_bytes(clip_bytes)

    state.scenes = [
        {"scene_id": "ch034_p01", "chapter_index": 34, "chapter_title": "第十九回", "image_rel_path": "images/ch034_p01.png", "video_url": "/files/videos/scenes/ch034_p01.mp4?v=1"},
        {"scene_id": "ch034_p02", "chapter_index": 34, "chapter_title": "第十九回", "image_rel_path": "images/ch034_p02.png", "video_url": "/files/videos/scenes/ch034_p02.mp4?v=1"},
        {"scene_id": "ch034_p03", "chapter_index": 34, "chapter_title": "第十九回", "image_rel_path": "images/ch034_p03.png", "video_url": ""},
    ]

    local_scenes = tmp_path / "local_out" / "scenes"
    server = create_studio_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        scoped = match_scope_scenes(state.scenes, chapter_prefix="第十九回")
        assert len(scoped) == 3

        # Incremental download pulls the 2 finished remote MP4s immediately
        dl1 = sync_available_scene_videos(f"http://127.0.0.1:{port}", scoped, local_scenes)
        assert [sid for sid, _, _ in dl1] == ["ch034_p01", "ch034_p02"]
        # Second sync is a no-op (already cached on local Mac)
        dl2 = sync_available_scene_videos(f"http://127.0.0.1:{port}", scoped, local_scenes)
        assert dl2 == []

        # Local checkpoint skips already-downloaded scenes even if Colab restarts!
        pending, already_local, missing_img = compute_pending_scene_ids(scoped, local_scenes, overwrite=False)
        assert pending == ["ch034_p03"]
        assert already_local == 2
        assert missing_img == 0

        if has_ffmpeg:
            out_mp4, n_clips, dur_s = merge_local_videos(
                ["ch034_p01", "ch034_p02", "ch034_p03"],
                local_scenes,
                tmp_path / "local_out" / "merged.mp4",
            )
            assert out_mp4.is_file() and out_mp4.stat().st_size > 0
            assert n_clips == 2
            assert dur_s > 0.5
    finally:
        server.shutdown()
        server.server_close()



def test_ensure_comfyui_installed_cleans_partial_dir_and_filters_torch(tmp_path, monkeypatch):
    from qwen_colab import remote_worker

    comfy_dir = tmp_path / "ComfyUI"
    # Simulate the exact bug: custom_nodes created before ComfyUI clone (no main.py!)
    (comfy_dir / "custom_nodes" / "h3_av_cond_cache").mkdir(parents=True, exist_ok=True)
    (comfy_dir / "custom_nodes" / "h3_av_cond_cache" / "__init__.py").write_text("# stale", encoding="utf-8")

    cmds = []

    def fake_run(cmd, **kwargs):
        cmds.append(cmd)
        if cmd[:2] == ["git", "clone"]:
            # git clone requires destination dir NOT to exist!
            assert not comfy_dir.exists()
            comfy_dir.mkdir(parents=True)
            (comfy_dir / "main.py").write_text("# comfy", encoding="utf-8")
            (comfy_dir / "requirements.txt").write_text(
                "torch>=2.5\ntorchvision\ntorchaudio\nav>=14.0\ncomfy-kitchen\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(remote_worker.subprocess, "run", fake_run)
    remote_worker.ensure_comfyui_installed(str(comfy_dir))
    assert len(cmds) == 2
    assert cmds[0][:2] == ["git", "clone"]
    filtered_reqs = (comfy_dir / ".requirements_notorch.txt").read_text(encoding="utf-8")
    assert "torch" not in filtered_reqs
    assert "av>=14.0" in filtered_reqs
    assert "comfy-kitchen" in filtered_reqs


def test_batch_ref2va_direct_from_novel_and_motion_context_chain(tmp_path):
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile("NVIDIA L4", 23034, "fp8", "qwen.safetensors", [])
    # ZERO scene PNGs! Only character reference portraits + novel scenes!
    (state.out_dir / "anchors").mkdir(parents=True, exist_ok=True)
    (state.out_dir / "anchors" / "char_qin.png").write_bytes(b"\x89PNG\r\n\x1a\nqin")
    (state.out_dir / "anchors" / "char_lin.png").write_bytes(b"\x89PNG\r\n\x1a\nlin")
    state.bible = {
        "char_qin": CharacterCard(id="char_qin", name="秦儿", appearance="Maid with braid"),
        "char_lin": CharacterCard(id="char_lin", name="林冲", appearance="Tall warrior"),
    }
    state.anchor_rels = {"char_qin": ["anchors/char_qin.png"], "char_lin": ["anchors/char_lin.png"]}
    state.anchor_rel = {"char_qin": "anchors/char_qin.png", "char_lin": "anchors/char_lin.png"}
    state.scenes = [
        {
            "scene_id": "ch001_p01",
            "chapter_index": 1,
            "chapter_title": "第一回",
            "excerpt": "庭院对话",
            "character_ids": ["char_qin", "char_lin"],
            "visual_prompt": "{{char_qin}} hands tea to {{char_lin}} in a sunlit courtyard",
            "image_rel_path": "",
            "image_url": "",
        },
        {
            "scene_id": "ch001_p02",
            "chapter_index": 1,
            "chapter_title": "第一回",
            "excerpt": "林冲接茶",
            "character_ids": ["char_lin"],
            "visual_prompt": "{{char_lin}} nods gently and drinks the warm tea",
            "image_rel_path": "",
            "image_url": "",
        },
        {
            "scene_id": "ch001_p03",
            "chapter_index": 1,
            "chapter_title": "第一回",
            "excerpt": "秦儿转身离开",
            "character_ids": ["char_qin"],
            "visual_prompt": "{{char_qin}} turns and walks down the stone path",
            "image_rel_path": "",
            "image_url": "",
        },
    ]

    enc_wfs = []
    ren_wfs = []

    class FakeRef2VAComfy:
        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            if dest_path is None:
                enc_wfs.append(wf)
                return 0.4
            ren_wfs.append(wf)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"0000ftypmp42REF2VA_MC")
            return 1.0

    state.ensure_h3_video_ready = lambda steps=4, extra_lora_url="", video_engine="fl2va", need_motion_context=False: (FakeRef2VAComfy(), None)

    res = state.run_batch_scene_videos(
        chapter_indices=[1],
        video_engine="ref2va",
        continuity_mode="motion_chain",
        chain_max_len=2,
        quality_mode="turbo4",
        chunk_size=16,
        overwrite=False,
        auto_merge=False,
    )
    assert res["rendered_now"] == 3
    assert res["skipped_no_img"] == 0
    # Phase 1: all 3 scenes encoded via MiniMaxH3ReferenceToVideo with <Picture 1>/<Picture 2>
    assert len(enc_wfs) == 3
    assert enc_wfs[0]["4"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    assert "<Picture 1>" in enc_wfs[0]["4"]["inputs"]["prompt"]
    assert "<Picture 2>" in enc_wfs[0]["4"]["inputs"]["prompt"]
    assert "{{" not in enc_wfs[0]["4"]["inputs"]["prompt"]
    assert "ref_images.ref_image_0" in enc_wfs[0]["4"]["inputs"]
    assert "ref_images.ref_image_1" in enc_wfs[0]["4"]["inputs"]
    # Phase 2: Clip 1 (prev=0, save=1, last=False) -> Clip 2 (prev=1, save=2, last=True) -> Clip 3 (cast/max_len break: prev=0, save=1, last=True)
    assert len(ren_wfs) == 3
    assert ren_wfs[0]["21"]["inputs"]["clip_index"] == 0
    assert ren_wfs[0]["23"]["inputs"]["clip_index"] == 1
    assert ren_wfs[0]["24"]["inputs"]["last_clip"] is False
    assert ren_wfs[1]["21"]["inputs"]["clip_index"] == 1
    assert ren_wfs[1]["23"]["inputs"]["clip_index"] == 2
    assert ren_wfs[1]["24"]["inputs"]["last_clip"] is True
    assert ren_wfs[2]["21"]["inputs"]["clip_index"] == 0
    assert ren_wfs[2]["24"]["inputs"]["last_clip"] is True


def test_comfy_run_workflow_ignores_saved_safetensors_latents(tmp_path, monkeypatch):
    from qwen_colab.remote_worker import ComfyLocalClient

    comfy_dir = tmp_path / "ComfyUI"
    (comfy_dir / "output" / "h3_context" / "c0001").mkdir(parents=True)
    (comfy_dir / "output" / "video").mkdir(parents=True)
    (comfy_dir / "output" / "h3_context" / "c0001" / "clip_00001.safetensors").write_bytes(b"SAFETENSORS_NOT_MP4")
    (comfy_dir / "output" / "video" / "scene_01_00001_.mp4").write_bytes(b"0000ftypmp42REAL_VIDEO")

    class FakeResp:
        def __init__(self, obj):
            self._raw = json.dumps(obj).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=30):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("/prompt"):
            return FakeResp({"prompt_id": "pid-1"})
        # Latent output node appears BEFORE SaveVideo in outputs dict (exact bug observed on L4!)
        return FakeResp(
            {
                "pid-1": {
                    "status": {"status_str": "success"},
                    "outputs": {
                        "23": {"latents": [{"filename": "clip_00001.safetensors", "subfolder": "h3_context/c0001"}]},
                        "15": {"images": [{"filename": "scene_01_00001_.mp4", "subfolder": "video"}]},
                    },
                }
            }
        )

    import qwen_colab.remote_worker as rw

    monkeypatch.setattr(rw.urllib.request, "urlopen", fake_urlopen)
    client = ComfyLocalClient(comfy_dir=str(comfy_dir), port=8188)
    dest = tmp_path / "mc_shot_01.tmp.mp4"
    client.run_workflow({"1": {}}, dest_path=dest)
    assert dest.read_bytes() == b"0000ftypmp42REAL_VIDEO"


def test_split_article_into_video_shots_and_remap_picture_tags():
    from qwen_colab.web_app import remap_picture_tags, split_article_into_video_shots

    article = (
        "暮色降临，细雨落在青石巷口。林冲披着蓑衣缓步走入客栈，抬头望向柜台。\n\n"
        "掌柜秦儿正擦拭茶盏，见来人风尘仆仆，便递上一壶热茶。窗外风声骤急，灯笼摇曳不定。"
    )
    shots = split_article_into_video_shots(
        article,
        ref_labels=["林冲/林教头", "秦儿", "客栈"],
        target_chars_per_shot=45,
        style_suffix="电影级光影，自然环境音。",
        always_bind_all_refs=True,
    )
    assert len(shots) >= 2
    # Shot 1 mentions 林冲 & 客栈 -> binds Picture 1 and Picture 3
    assert shots[0]["ref_indices"] == [0, 2]
    assert "<Picture 1> (林冲/林教头)" in shots[0]["prompt"]
    assert "<Picture 3> (客栈)" in shots[0]["prompt"]
    assert "电影级光影" in shots[0]["prompt"]

    # Remapping [0, 2] out of 3 refs compacts <Picture 3> -> <Picture 2>
    remapped, active = remap_picture_tags(
        "Visual reference: <Picture 1>, <Picture 3>. 林冲走入客栈。",
        [0, 2],
        total_refs=3,
    )
    assert active == [0, 2]
    assert "<Picture 1>" in remapped and "<Picture 2>" in remapped and "<Picture 3>" not in remapped

    # Manual <Picture 2> typed by user is preserved and auto-included
    remapped2, active2 = remap_picture_tags("Focus on <Picture 2> smiling.", [], total_refs=3)
    assert active2 == [1]
    assert remapped2 == "Focus on <Picture 1> smiling."


def test_article_video_endpoints_a100_singlepass_and_auth_token(tmp_path):
    import base64
    import http.client
    import shutil
    import subprocess
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    # Simulate A100 80GB (>=70GB single-pass INT8-ConvRot resident!)
    state.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "bf16", "qwen.safetensors", [])

    has_ffmpeg = shutil.which("ffmpeg") is not None
    sample_mp4 = tmp_path / "sample_art.mp4"
    if has_ffmpeg:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "color=c=darkslategray:s=160x160:d=0.4:r=24",
                "-f", "lavfi", "-i", "anullsrc=r=32000:cl=stereo",
                "-t", "0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(sample_mp4),
            ],
            check=True,
            capture_output=True,
        )
    sample_bytes = sample_mp4.read_bytes() if sample_mp4.is_file() else b"0000ftypmp42FAKE"

    seen_wfs: list[dict] = []

    class FakeA100Comfy:
        def has_node(self, name):
            return True

        def free_models(self):
            raise AssertionError("A100 80GB single-pass must not call free_models()")

        def run_workflow(self, wf, dest_path=None, **kwargs):
            seen_wfs.append(wf)
            assert dest_path is not None
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(sample_bytes)
            return 0.8

    state.ensure_h3_video_ready = lambda **kw: (FakeA100Comfy(), None)

    fake_png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake_ref_img").decode("ascii")
    res = state.run_article_video_job(
        title="雨夜客栈",
        article_text=(
            "暮色沉沉，细雨斜斜落在青石巷口，瓦檐滴水连成银线。林冲披着湿透的蓑衣缓步推开客栈木门，抖落肩头水珠，环顾寂静的大堂。\n\n"
            "柜台后的掌柜秦儿听见门响，抬头露出温和笑意，转身提来一壶滚烫的清茶递过去。窗外骤起一阵春雷，檐下红灯笼被狂风吹得剧烈摇曳。"
        ),
        refs=[
            {"type": "b64", "data": fake_png_b64, "label": "林冲"},
            {"type": "b64", "data": fake_png_b64, "label": "秦儿"},
        ],
        target_chars_per_shot=45,
        duration_sec=5.0,
        quality_mode="turbo4",
        continuity_mode="force_chain",
        auto_merge=has_ffmpeg,
    )
    assert res["engine"] == "ref2va"
    assert res["ref_count"] == 2
    assert res["total_shots"] >= 2
    assert res["rendered_now"] == res["total_shots"]
    assert len(seen_wfs) == res["total_shots"]
    # Verify single-pass Ref2VA + H3 Motion Context chaining!
    assert seen_wfs[0]["4"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    assert seen_wfs[0]["41"]["inputs"]["clip_index"] == 0
    assert seen_wfs[0]["43"]["inputs"]["clip_index"] == 1
    assert seen_wfs[1]["41"]["inputs"]["clip_index"] == 1
    assert seen_wfs[1]["43"]["inputs"]["clip_index"] == 2
    assert len(state.video_history) == res["total_shots"]
    if has_ffmpeg:
        assert res["merged"] is not None
        assert res["merged"]["clip_count"] == res["total_shots"]
        assert (state.out_dir / res["merged"]["rel_path"]).is_file()

    # Test HTTP endpoints + optional --auth-token cookie gate
    server = create_studio_server("127.0.0.1", 0, state, auth_token="secret-a100-tok")
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # Unauthenticated request -> 401
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/state")
        r = conn.getresponse()
        r.read()
        assert r.status == 401
        conn.close()

        # GET /?token=... -> 302 redirect setting HttpOnly cookie
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/?token=secret-a100-tok")
        r = conn.getresponse()
        r.read()
        assert r.status == 302
        cookie_hdr = r.getheader("Set-Cookie") or ""
        assert "studio_auth=secret-a100-tok" in cookie_hdr
        conn.close()

        # Authenticated with cookie -> GET /api/state returns vram_mb=81920, POST /api/article_video_plan works!
        cookie_val = cookie_hdr.split(";", 1)[0]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/state", headers={"Cookie": cookie_val})
        r = conn.getresponse()
        snap = json.loads(r.read().decode("utf-8"))
        assert r.status == 200 and snap["vram_mb"] == 81920
        conn.close()

        # Extract text + plan endpoints
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/article_extract_text",
            body="第一段剧情内容。\n\n第二段剧情内容。".encode("utf-8"),
            headers={"Cookie": cookie_val, "X-Filename": "demo.txt"},
        )
        r = conn.getresponse()
        ext = json.loads(r.read().decode("utf-8"))
        assert r.status == 200 and ext["ok"] is True and "第一段" in ext["text"]
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/article_video_plan",
            body=json.dumps({"title": "测试", "article_text": ext["text"], "ref_labels": ["主角"]}).encode("utf-8"),
            headers={"Cookie": cookie_val, "Content-Type": "application/json"},
        )
        r = conn.getresponse()
        plan = json.loads(r.read().decode("utf-8"))
        assert r.status == 200 and plan["ok"] is True and plan["shot_count"] >= 1
        conn.close()
    finally:
        server.shutdown()
        server.server_close()



def test_watch_article_movie_incremental_download_with_auth_token(tmp_path):
    from watch_article_movie import api_get_json, sync_video_outputs

    state = StudioState(work_dir=tmp_path / "remote")
    clip_fp = state.out_dir / "videos" / "articles" / "demo_1001" / "art_0001.mp4"
    clip_fp.parent.mkdir(parents=True, exist_ok=True)
    clip_fp.write_bytes(b"0000ftypmp42CLIP1")
    clip_fp2 = state.out_dir / "videos" / "articles" / "测试电影_1002" / "art_0001.mp4"
    clip_fp2.parent.mkdir(parents=True, exist_ok=True)
    clip_fp2.write_bytes(b"0000ftypmp42CLIP2")
    merged_fp = state.out_dir / "videos" / "merged" / "测试电影_1clips.mp4"
    merged_fp.parent.mkdir(parents=True, exist_ok=True)
    merged_fp.write_bytes(b"0000ftypmp42MERGED")

    state.video_history = [
        {
            "filename": "art_0001.mp4",
            "article_title": "测试电影",
            "rel_path": "videos/articles/测试电影_1002/art_0001.mp4",
            "url": "/files/videos/articles/测试电影_1002/art_0001.mp4?v=2",
        },
        {
            "filename": "art_0001.mp4",
            "article_title": "测试电影",
            "rel_path": "videos/articles/demo_1001/art_0001.mp4",
            "url": "/files/videos/articles/demo_1001/art_0001.mp4?v=1",
        },
    ]
    state.merged_videos = [
        {
            "filename": "测试电影_1clips.mp4",
            "url": "/files/videos/merged/测试电影_1clips.mp4?v=1",
        }
    ]

    server = create_studio_server("127.0.0.1", 0, state, auth_token="watch-tok-123")
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    local_out = tmp_path / "local_dl"
    try:
        snap = api_get_json(base, "/api/state", token="watch-tok-123")
        new_c, new_m = sync_video_outputs(base, snap, local_out, token="watch-tok-123")
        assert len(new_c) == 2
        assert {p.read_bytes() for p in new_c} == {b"0000ftypmp42CLIP1", b"0000ftypmp42CLIP2"}
        assert len(new_m) == 1 and new_m[0].read_bytes() == b"0000ftypmp42MERGED"

        # Second pass skips already downloaded files!
        new_c2, new_m2 = sync_video_outputs(base, snap, local_out, token="watch-tok-123")
        assert new_c2 == [] and new_m2 == []
    finally:
        server.shutdown()
        server.server_close()



def test_rolling_motion_latent_gc_and_long_beat_distillation(tmp_path):
    from qwen_colab.remote_worker import cleanup_superseded_motion_latents
    from qwen_colab.web_app import split_article_into_video_shots

    comfy_dir = tmp_path / "ComfyUI"
    chain = comfy_dir / "output" / "h3_context" / "c001"
    chain.mkdir(parents=True)
    f1 = chain / "clip_00001.safetensors"
    f2 = chain / "clip_00002.safetensors"
    f1.write_bytes(b"latent1")
    f2.write_bytes(b"latent2")

    # After clip 2 finishes (prev_clip_index=1, is_last_clip=False), clip 1 is deleted and clip 2 stays!
    removed = cleanup_superseded_motion_latents(comfy_dir, "h3_context/c001", prev_clip_index=1, is_last_clip=False)
    assert removed == 1
    assert not f1.exists() and f2.exists()

    # After last clip finishes (is_last_clip=True), entire chain folder is cleaned!
    removed2 = cleanup_superseded_motion_latents(comfy_dir, "h3_context/c001", prev_clip_index=2, is_last_clip=True)
    assert removed2 == 1
    assert not chain.exists()

    # Long-novel beat distillation keeps prompts punchy (<300 chars) even when target=650
    long_block = (
        "暮色沉沉，细雨落在青石巷口。"
        + "坊间行人寥寥，远处传来更夫敲梆子的声音，街道两旁店铺陆续关门落锁。" * 10
        + "林冲推开客栈木门，抬头望向柜台。掌柜秦儿笑道：“客官里面请。”"
    )
    shots = split_article_into_video_shots(long_block, ref_labels=["林冲", "秦儿"], target_chars_per_shot=650)
    assert len(shots) == 1
    assert len(shots[0]["prompt"]) < 340
    assert "林冲" in shots[0]["prompt"] and "秦儿" in shots[0]["prompt"]


def test_route_a_cinema_pipeline_frontmatter_grouping_anchors_keyframes_and_full_fl2va(tmp_path):
    import base64
    import shutil
    import subprocess
    from qwen_colab.web_app import (
        group_refs_by_character,
        parse_cinema_video_director_response,
        plan_cinema_shot_chains,
        strip_frontmatter_for_movie,
    )
    from qwen_colab.workflows import (
        H3_VIDEO_LORA_8STEP,
        H3_VIDEO_UNET_FULL_INT8,
        H3_VIDEO_VAE_ENCODE_FP16,
        H3_VIDEO_VAE_SOL_FP16,
        RuntimeProfile,
        select_h3_video_profile,
    )

    # 1. Verify full-cinema profile selection on A100 80GB
    a100_cinema = select_h3_video_profile("NVIDIA A100-SXM4-80GB", 81920, variant="fl2va", cinema_full=True)
    assert a100_cinema.unet_filename == H3_VIDEO_UNET_FULL_INT8
    assert a100_cinema.vae_encode_filename == H3_VIDEO_VAE_ENCODE_FP16
    assert a100_cinema.vae_decode_filename == H3_VIDEO_VAE_SOL_FP16
    assert a100_cinema.two_phase is False

    # 2. Frontmatter stripper skips foreword/copyright before 第一回
    book_txt = "书籍信息\n前言：写这篇小说是为了分析四个疑点。\n" + ("书评内容。" * 80) + "\n第一回 雨夜客栈\n细雨落在青石巷口。"
    stripped = strip_frontmatter_for_movie(book_txt)
    assert stripped.startswith("第一回 雨夜客栈")

    # 3. Character ref grouping collapses 2 photos of same character into 1 multi-angle group
    groups, orig_map = group_refs_by_character(
        [
            {"label": "高衙内", "data": "a"},
            {"label": "张若贞/林娘子", "data": "b1"},
            {"label": "张若贞/林娘子", "data": "b2"},
        ]
    )
    assert len(groups) == 2
    assert len(groups[1]["items"]) == 2
    assert orig_map == {0: 0, 1: 1, 2: 1}

    # 4. Director JSON parser + scene-aware chain planner
    raw_dir = json.dumps(
        {
            "shots": [
                {"excerpt": "客栈推门", "same_scene_as_prev": False, "ref_indices": [0], "keyframe_prompt": "Song courtyard <image1>", "video_prompt": "Slow push in"},
                {"excerpt": "走近柜台", "same_scene_as_prev": True, "ref_indices": [0, 1], "keyframe_prompt": "Counter <image1> <image2>", "video_prompt": "Continues walking"},
                {"excerpt": "次日庙前", "same_scene_as_prev": False, "ref_indices": [1], "keyframe_prompt": "Temple dawn <image1>", "video_prompt": "Morning breeze"},
            ]
        },
        ensure_ascii=False,
    )
    parsed = parse_cinema_video_director_response(raw_dir, num_groups=2)
    assert len(parsed) == 3
    plan = plan_cinema_shot_chains(parsed, continuity_mode="motion_chain", chain_max_len=4)
    assert [p["needs_keyframe"] for p in plan] == [True, False, True]
    assert [p["prev_clip_index"] for p in plan] == [0, 1, 0]
    assert [p["save_clip_index"] for p in plan] == [1, 2, 1]
    assert [p["is_last_clip"] for p in plan] == [False, True, True]

    # 5. End-to-end Route A execution (styled anchors -> 2 scene-opening keyframes -> 3 FULL FL2VA 8-step clips -> merge)
    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "fp8", "qwen.safetensors", ["--highvram"])
    has_ffmpeg = shutil.which("ffmpeg") is not None
    sample_mp4 = tmp_path / "cin.mp4"
    if has_ffmpeg:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "color=c=sienna:s=160x160:d=0.4:r=24",
                "-f", "lavfi", "-i", "anullsrc=r=32000:cl=stereo",
                "-t", "0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(sample_mp4),
            ],
            check=True,
            capture_output=True,
        )
    sample_bytes = sample_mp4.read_bytes() if sample_mp4.is_file() else b"0000ftypmp42CIN"

    img_wfs: list[dict] = []
    vid_wfs: list[dict] = []

    class FakeImgComfy:
        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            img_wfs.append(wf)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"\x89PNG\r\n\x1a\ncinema_png")
            return 0.5

    class FakeVidComfy:
        def has_node(self, n):
            return True

        def run_workflow(self, wf, dest_path=None, **kwargs):
            vid_wfs.append(wf)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(sample_bytes)
            return 1.0

    state.ensure_comfy_ready = lambda: FakeImgComfy()
    state.ensure_h3_video_ready = lambda **kw: (FakeVidComfy(), None)

    fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nmodern_selfie").decode("ascii")
    res = state.run_article_cinema_job(
        title="宋代测试",
        shots=parsed,
        refs=[
            {"type": "b64", "data": fake_b64, "label": "高衙内"},
            {"type": "b64", "data": fake_b64, "label": "张若贞/林娘子"},
            {"type": "b64", "data": fake_b64, "label": "张若贞/林娘子"},
        ],
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        continuity_mode="motion_chain",
        auto_merge=has_ffmpeg,
    )
    assert res["styled_anchors"] == 2
    assert res["keyframes_rendered"] == 2
    assert res["rendered_now"] == 3
    # 2 styled anchors + 2 scene-opening keyframes = 4 Qwen-Image-2.1 calls!
    assert len(img_wfs) == 4
    # Second character anchor merges BOTH uploaded photos as image_1 & image_2!
    assert "images.image_1" in img_wfs[1]["4"]["inputs"]
    assert "images.image_2" in img_wfs[1]["4"]["inputs"]
    # 3 FULL FL2VA 8-step v1.0 video clips with FP16 VAEs!
    assert len(vid_wfs) == 3
    assert vid_wfs[0]["1"]["inputs"]["unet_name"] == H3_VIDEO_UNET_FULL_INT8
    assert vid_wfs[0]["2"]["inputs"]["lora_name"] == H3_VIDEO_LORA_8STEP
    assert vid_wfs[0]["10"]["inputs"]["vae_name"] == H3_VIDEO_VAE_SOL_FP16
    assert "first_frame" in vid_wfs[0]["4"]["inputs"]
    assert "first_frame" not in vid_wfs[1]["4"]["inputs"]
    assert "first_frame" in vid_wfs[2]["4"]["inputs"]
    assert len(state.article_styled_anchors) == 2
    if has_ffmpeg:
        assert res["merged"]["clip_count"] == 3


def test_route_a_v2_character_location_bibles_1mp_keyframes_and_fl2va_bridge(tmp_path):
    import base64
    from qwen_colab.web_app import (
        bind_cinema_keyframe_prompt_and_refs,
        compute_cinema_keyframe_size,
        group_refs_by_character,
        parse_cinema_director_bundle,
        plan_cinema_shot_chains,
    )
    from qwen_colab.workflows import RuntimeProfile

    # 1. Keyframe size upscales 640x832 video -> ~1.03MP 896x1152 preserving aspect ratio
    kw, kh = compute_cinema_keyframe_size(640, 832)
    assert (kw, kh) == (896, 1152)
    assert kw * kh >= 1_000_000

    # 2. Full Director bundle parses Character Bible (uploaded + auto-cast) + Location Bible + Shots
    groups, _ = group_refs_by_character([{"label": "张若贞/林娘子", "data": "a"}])
    bundle_json = json.dumps(
        {
            "characters": [
                {"id": "lin_niangzi", "name": "林娘子", "ref_index": None, "appearance": "graceful Song woman", "current_outfit": "pale celadon silk ruqun"},
                {"id": "lu_zhishen", "name": "鲁智深", "ref_index": None, "appearance": "burly muscular bald monk", "current_outfit": "dark grey hemp monk robe"},
                {"id": "jin_er", "name": "锦儿", "ref_index": None, "appearance": "lively young Song maidservant", "current_outfit": "simple indigo cotton jacket"},
            ],
            "locations": [
                {"id": "loc_garden", "name": "大相国寺菜园", "time_of_day": "morning", "environment_prompt": "Song monastery vegetable garden with willow trees in crisp morning sunlight"},
                {"id": "loc_temple", "name": "东岳庙正殿", "time_of_day": "afternoon", "environment_prompt": "Grand Song Taoist temple stone courtyard and bronze incense tripod in afternoon sunlight"},
            ],
            "shots": [
                {
                    "excerpt": "鲁智深菜园饮酒",
                    "location_id": "loc_garden",
                    "same_scene_as_prev": False,
                    "character_ids": ["lu_zhishen"],
                    "keyframe_prompt": "Wide shot in {{loc_garden}}: {{lu_zhishen}} drinking wine beside willow trees.",
                    "video_prompt": "Monk raises bowl and laughs under morning willow trees.",
                },
                {
                    "excerpt": "林娘子岳庙上香",
                    "location_id": "loc_temple",
                    "same_scene_as_prev": False,
                    "character_ids": ["lin_niangzi"],
                    "keyframe_prompt": "Medium shot in {{loc_temple}}: {{lin_niangzi}} holding incense by stone steps.",
                    "video_prompt": "She bows gently as incense smoke curls upward.",
                },
                {
                    "excerpt": "锦儿上前低语",
                    "location_id": "loc_temple",
                    "same_scene_as_prev": True,
                    "character_ids": ["lin_niangzi", "jin_er"],
                    "keyframe_prompt": "Two-shot in {{loc_temple}}: {{lin_niangzi}} turns as {{jin_er}} steps beside her.",
                    "video_prompt": "Maidservant leans close speaking softly in Mandarin.",
                },
            ],
        },
        ensure_ascii=False,
    )
    bundle = parse_cinema_director_bundle(bundle_json, character_groups=groups)
    # Alias matcher automatically bound lin_niangzi -> ref_index=0 even though LLM omitted it!
    chars_by_id = {c["id"]: c for c in bundle["characters"]}
    assert chars_by_id["lin_niangzi"]["ref_index"] == 0
    assert chars_by_id["lu_zhishen"]["ref_index"] is None
    assert len(bundle["locations"]) == 2
    assert len(bundle["shots"]) == 3

    # 3. No leaked protagonist portrait when shot only features lu_zhishen!
    prompt_s1, refs_s1 = bind_cinema_keyframe_prompt_and_refs(
        bundle["shots"][0],
        char_anchor_map={"lin_niangzi": "lead.png", "lu_zhishen": "lu.png", "jin_er": "jin.png"},
        group_anchor_cnames=["lead.png"],
        loc_plate_map={"loc_garden": "garden.png", "loc_temple": "temple.png"},
        prev_keyframe_cname=None,
    )
    assert refs_s1 == ["lu.png", "garden.png"]
    assert "lead.png" not in refs_s1
    assert "<image1>" in prompt_s1 and "<image2>" in prompt_s1
    assert "Strictly 1 foreground person" in prompt_s1

    # 4. Same-scene shot 3 binds BOTH distinct characters + Location Plate + Prev Shot Keyframe!
    prompt_s3, refs_s3 = bind_cinema_keyframe_prompt_and_refs(
        bundle["shots"][2],
        char_anchor_map={"lin_niangzi": "lead.png", "lu_zhishen": "lu.png", "jin_er": "jin.png"},
        group_anchor_cnames=["lead.png"],
        loc_plate_map={"loc_garden": "garden.png", "loc_temple": "temple.png"},
        prev_keyframe_cname="kf_0002.png",
    )
    assert refs_s3 == ["lead.png", "jin.png", "temple.png", "kf_0002.png"]
    assert "Strictly 2 distinct foreground people" in prompt_s3
    assert "<image4>" in prompt_s3

    # 5. Chain planner: per_shot_i2v vs fl2va_bridge
    p_i2v = plan_cinema_shot_chains(bundle["shots"], continuity_mode="per_shot_i2v")
    assert all(x["needs_keyframe"] and x["prev_clip_index"] == 0 and x["last_frame_shot_index"] is None for x in p_i2v)

    p_bridge = plan_cinema_shot_chains(bundle["shots"], continuity_mode="fl2va_bridge")
    assert [x["needs_keyframe"] for x in p_bridge] == [True, True, True]
    # Shot 0 -> Shot 1 crosses locations (garden -> temple): NO bridge!
    # Shot 1 -> Shot 2 is same location (temple) & same_scene_as_prev=True: BRIDGED via last_frame!
    assert [x["last_frame_shot_index"] for x in p_bridge] == [None, 2, None]

    # 6. End-to-end execution in fl2va_bridge mode verifying 1MP plates, cast bible, keyframes, and FL2VA last_frame!
    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "fp8", "qwen.safetensors", ["--highvram"])
    img_wfs: list[dict] = []
    vid_wfs: list[dict] = []

    class FakeImg:
        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            img_wfs.append(wf)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            return 0.4

    class FakeVid:
        def has_node(self, n):
            return True

        def run_workflow(self, wf, dest_path=None, **kwargs):
            vid_wfs.append(wf)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"0000ftypmp42VID")
            return 0.8

    state.ensure_comfy_ready = lambda: FakeImg()
    state.ensure_h3_video_ready = lambda **kw: (FakeVid(), None)

    fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nphoto").decode("ascii")
    res = state.run_article_cinema_job(
        title="水浒实测",
        shots=bundle["shots"],
        characters=bundle["characters"],
        locations=bundle["locations"],
        refs=[{"type": "b64", "data": fake_b64, "label": "张若贞/林娘子"}],
        width=640,
        height=832,
        continuity_mode="fl2va_bridge",
        auto_merge=False,
    )
    assert res["keyframe_size"] == "896x1152"
    assert res["styled_anchors"] == 3  # 1 uploaded + 2 auto-cast (lu_zhishen, jin_er)
    assert res["auto_cast_anchors"] == 2
    assert res["location_plates"] == 2
    assert res["keyframes_rendered"] == 3
    # 1 uploaded anchor + 2 auto cast + 2 location plates + 3 keyframes = 8 Qwen-Image-2.1 calls
    assert len(img_wfs) == 8
    # Location plates & keyframes rendered at 896x1152 (NOT 640x832!)
    assert img_wfs[3]["5"]["inputs"]["width"] == 896 and img_wfs[3]["5"]["inputs"]["height"] == 1152
    assert img_wfs[5]["5"]["inputs"]["width"] == 896 and img_wfs[5]["5"]["inputs"]["height"] == 1152
    # Shot 3 keyframe workflow receives 4 references (lin_niangzi, jin_er, loc_temple plate, shot 2 kf)
    assert "images.image_4" in img_wfs[7]["4"]["inputs"]
    # Video workflows: Shot 1 has first_frame only; Shot 2 bridges into Shot 3 via first_frame + last_frame!
    assert len(vid_wfs) == 3
    assert "first_frame" in vid_wfs[0]["4"]["inputs"] and "last_frame" not in vid_wfs[0]["4"]["inputs"]
    assert "first_frame" in vid_wfs[1]["4"]["inputs"] and "last_frame" in vid_wfs[1]["4"]["inputs"]
    assert "first_frame" in vid_wfs[2]["4"]["inputs"] and "last_frame" not in vid_wfs[2]["4"]["inputs"]
    snap = state.snapshot()
    assert len(snap["article_styled_anchors"]) == 3
    assert len(snap["article_location_plates"]) == 2
    assert len(snap["article_keyframes"]) == 3


def test_run_video_job_omni_fl2va_locks_reference_face_into_keyframe_then_renders_video(tmp_path):
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile(
        gpu_name="NVIDIA L4",
        vram_mb=23000,
        backend="fp8",
        unet_filename="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        comfy_flags=[],
    )
    events: list[str] = []
    captured_img_wf: list[dict] = []
    captured_vid_enc_wf: list[dict] = []

    class FakeImgClient:
        def render_to_path(self, wf, dest, **kwargs):
            events.append("qwen_keyframe")
            captured_img_wf.append(wf)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"\x89PNG\r\n\x1a\nKEYFRAME_1MP")
            return 1.4

        def free_models(self):
            events.append("free_qwen")

    class FakeVidClient:
        def has_node(self, name):
            return False

        def free_models(self):
            events.append("free_h3_te")

        def run_workflow(self, wf, dest_path=None, **kwargs):
            if dest_path is None:
                events.append("h3_encode")
                captured_vid_enc_wf.append(wf)
                return 1.1
            events.append("h3_render")
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"0000ftypmp42OMNI_FL2VA")
            return 2.3

    state.ensure_comfy_ready = lambda: FakeImgClient()
    state.ensure_h3_video_ready = lambda **kw: (FakeVidClient(), None)

    fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nREF_FACE").decode("ascii")
    state.run_video_job(
        prompt="雨夜竹林石阶前，<Picture 1> 撑伞缓步回眸轻声开口，雨滴敲打竹叶声",
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        seed=77,
        video_engine="omni_fl2va",
        ref_frames_b64=[fake_b64],
    )

    assert events == ["qwen_keyframe", "free_qwen", "h3_encode", "free_h3_te", "h3_render"]
    assert len(captured_img_wf) == 1
    img_wf = captured_img_wf[0]
    # Supersampled ~1MP keyframe matching 640x832 aspect ratio -> 896x1152
    assert img_wf["5"]["inputs"]["width"] == 896
    assert img_wf["5"]["inputs"]["height"] == 1152
    assert "images.image_1" in img_wf["4"]["inputs"]
    assert "<image1>" in img_wf["4"]["inputs"]["prompt"]

    # H3 FL2VA receives the newly generated 1MP keyframe as first_frame
    assert len(captured_vid_enc_wf) == 1
    assert captured_vid_enc_wf[0]["4"]["class_type"] == "MiniMaxH3ImageToVideo"
    assert "first_frame" in captured_vid_enc_wf[0]["4"]["inputs"]

    assert len(state.video_history) == 1
    entry = state.video_history[0]
    assert entry["mode"] == "omni_fl2va"
    assert entry["first_frame_url"].startswith("/files/videos/keyframes/")
    assert len(entry["ref_urls"]) == 1


def test_web_app_serves_self_hosted_static_fonts_and_blocks_traversal(tmp_path):
    state = StudioState(work_dir=tmp_path)
    server = create_studio_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/static/fonts/dm-sans-latin.woff2", timeout=5) as r:
            assert r.status == 200
            assert "woff2" in (r.headers.get("Content-Type") or "")
            assert len(r.read()) > 10000
        try:
            urllib.request.urlopen(f"{base}/static/../web_app.py", timeout=5)
            raise AssertionError("Expected 404 on static path traversal")
        except urllib.error.HTTPError as err:
            assert err.code == 404
    finally:
        server.shutdown()
        server.server_close()



def test_run_video_job_fuses_multiple_reference_photos_of_same_person_into_single_identity(tmp_path):
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile(
        gpu_name="NVIDIA L4",
        vram_mb=23000,
        backend="fp8",
        unet_filename="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        comfy_flags=[],
    )
    server_img_rel = "images/lin_side.png"
    server_img_fp = state.out_dir / server_img_rel
    server_img_fp.parent.mkdir(parents=True, exist_ok=True)
    server_img_fp.write_bytes(b"\x89PNG\r\n\x1a\nSIDE_ANGLE")

    captured_img_wf: list[dict] = []
    captured_vid_enc_wf: list[dict] = []

    class FakeImgClient:
        def render_to_path(self, wf, dest, **kwargs):
            captured_img_wf.append(wf)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"\x89PNG\r\n\x1a\nKEYFRAME_1MP")
            return 1.2

        def free_models(self):
            pass

    class FakeVidClient:
        def has_node(self, name):
            return False

        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            if dest_path is None:
                captured_vid_enc_wf.append(wf)
                return 1.0
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"0000ftypmp42MULTI_REF")
            return 2.0

    state.ensure_comfy_ready = lambda: FakeImgClient()
    state.ensure_h3_video_ready = lambda **kw: (FakeVidClient(), None)

    b64_front = base64.b64encode(b"\x89PNG\r\n\x1a\nFRONT_ANGLE").decode("ascii")
    b64_half = base64.b64encode(b"\x89PNG\r\n\x1a\nHALF_BODY").decode("ascii")
    b64_lu1 = base64.b64encode(b"\x89PNG\r\n\x1a\nLU_FRONT").decode("ascii")
    b64_lu2 = base64.b64encode(b"\x89PNG\r\n\x1a\nLU_SIDE").decode("ascii")

    state.run_video_job(
        prompt="雨夜竹林石阶前，@林娘子 撑油纸伞缓缓回眸对 @陆谦 轻声开口",
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        seed=99,
        video_engine="omni_fl2va",
        character_ref_groups=[
            {
                "label": "林娘子",
                "refs": [
                    {"type": "b64", "data": b64_front},
                    {"type": "server", "rel_path": server_img_rel},
                    {"type": "b64", "data": b64_half},
                ],
            },
            {
                "label": "陆谦",
                "refs": [
                    {"type": "b64", "data": b64_lu1},
                    {"type": "b64", "data": b64_lu2},
                ],
            },
        ],
    )

    # 2 multi-photo characters -> 2 single-person fusion passes + 1 final 2-slot scene keyframe pass = 3 passes
    assert len(captured_img_wf) == 3
    assert "images.image_3" in captured_img_wf[0]["4"]["inputs"]
    assert "images.image_2" in captured_img_wf[1]["4"]["inputs"]
    img_inputs = captured_img_wf[2]["4"]["inputs"]
    assert "images.image_1" in img_inputs and "images.image_2" in img_inputs
    assert "images.image_3" not in img_inputs
    # Mixed b64 -> server -> b64 order preserved (slot 2 came from server_img_rel)
    assert state.video_history[0]["ref_urls"][1].startswith(f"/files/{server_img_rel}?")

    kf_prompt = img_inputs["prompt"]
    assert kf_prompt.count("<image1>") == 1 and kf_prompt.count("<image2>") == 1
    assert "林娘子" in kf_prompt and "陆谦" in kf_prompt
    assert "2 people" in kf_prompt.lower()

    motion_prompt = captured_vid_enc_wf[0]["4"]["inputs"]["prompt"]
    assert "@林娘子" not in motion_prompt and "@陆谦" not in motion_prompt
    assert "<image" not in motion_prompt
    assert "林娘子" in motion_prompt and "陆谦" in motion_prompt
    assert state.video_history[0]["character_groups"] == [
        {"label": "林娘子", "count": 3},
        {"label": "陆谦", "count": 2},
    ]


def test_api_video_endpoint_forwards_character_ref_groups_and_supports_over_8_angles_for_single_person(tmp_path):
    import time
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mb=81920,
        backend="fp8",
        unet_filename="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        comfy_flags=["--highvram"],
    )
    captured_img_wf: list[dict] = []

    class FakeImgClient:
        def render_to_path(self, wf, dest, **kwargs):
            captured_img_wf.append(wf)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"\x89PNG\r\n\x1a\nKF_10_ANGLES")
            return 1.0

        def free_models(self):
            pass

    class FakeVidClient:
        def has_node(self, name):
            return False

        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            if dest_path is not None:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(b"0000ftypmp42TEN_ANGLES")
            return 1.5

    state.ensure_comfy_ready = lambda: FakeImgClient()
    state.ensure_h3_video_ready = lambda **kw: (FakeVidClient(), None)

    server = create_studio_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        ten_refs = [
            {"type": "b64", "data": base64.b64encode(f"\x89PNG\r\n\x1a\nANGLE_{i}".encode()).decode("ascii")}
            for i in range(10)
        ]
        req = urllib.request.Request(
            f"{base}/api/video",
            data=json.dumps(
                {
                    "prompt": "月下庭院回廊，她轻摇团扇含笑开口说话",
                    "width": 640,
                    "height": 832,
                    "duration_sec": 5.0,
                    "quality_mode": "turbo8",
                    "seed": 123,
                    "video_engine": "omni_fl2va",
                    "character_ref_groups": [{"label": "人物1", "refs": ten_refs}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True

        deadline = time.time() + 5.0
        while state.busy and time.time() < deadline:
            time.sleep(0.05)

        assert not state.busy
        assert state.last_error == ""
        assert len(captured_img_wf) == 1
        img_inputs = captured_img_wf[0]["4"]["inputs"]
        # All 10 angles of the single person are passed to Qwen-Image-2.1-Omni (up to 16 supported)
        assert "images.image_10" in img_inputs
        assert "<image10>" in img_inputs["prompt"]
        assert "same single person" in img_inputs["prompt"].lower()
    finally:
        server.shutdown()
        server.server_close()



def test_run_video_job_on_cold_vm_preserves_staged_refs_when_comfyui_first_clones(tmp_path):
    import shutil
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mb=81920,
        backend="fp8",
        unet_filename="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        comfy_flags=["--highvram"],
    )

    class ColdBootImgClient:
        def render_to_path(self, wf, dest, **kwargs):
            # Every LoadImage node in the workflow must exist inside state.comfy_dir / "input"
            for node in wf.values():
                if isinstance(node, dict) and node.get("class_type") == "LoadImage":
                    img_name = node["inputs"]["image"]
                    assert (state.comfy_dir / "input" / img_name).is_file(), f"Missing staged input {img_name}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"\x89PNG\r\n\x1a\nCOLD_VM_KF")
            return 1.0

        def free_models(self):
            pass

    class ColdBootVidClient:
        def has_node(self, name):
            return False

        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            for node in wf.values():
                if isinstance(node, dict) and node.get("class_type") == "LoadImage":
                    img_name = node["inputs"]["image"]
                    assert (state.comfy_dir / "input" / img_name).is_file(), f"Missing H3 input {img_name}"
            if dest_path is not None:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(b"0000ftypmp42COLD_VM_OK")
            return 1.0

    def fake_cold_ensure_comfy_ready():
        # Mirrors ensure_comfyui_installed() on a fresh Colab VM where main.py does not exist yet
        if not (state.comfy_dir / "main.py").exists():
            if state.comfy_dir.exists():
                shutil.rmtree(state.comfy_dir)
            state.comfy_dir.mkdir(parents=True, exist_ok=True)
            (state.comfy_dir / "main.py").write_text("# ComfyUI\n", encoding="utf-8")
        return ColdBootImgClient()

    state.ensure_comfy_ready = fake_cold_ensure_comfy_ready
    state.ensure_h3_video_ready = lambda **kw: (ColdBootVidClient(), None)

    b64_a = base64.b64encode(b"\x89PNG\r\n\x1a\nCOLD_A").decode("ascii")
    b64_b = base64.b64encode(b"\x89PNG\r\n\x1a\nCOLD_B").decode("ascii")
    state.run_video_job(
        prompt="庭院月色下回眸轻声说话",
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        seed=42,
        video_engine="omni_fl2va",
        character_ref_groups=[{"label": "#1", "refs": [{"type": "b64", "data": b64_a}, {"type": "b64", "data": b64_b}]}],
    )
    assert len(state.video_history) == 1


def test_run_video_job_hash_tags_prefuse_multiperson_refs_into_one_slot_each_and_handle_ime_spaces(tmp_path):
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile(
        gpu_name="NVIDIA L4",
        vram_mb=23000,
        backend="fp8",
        unet_filename="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        comfy_flags=[],
    )
    captured_img_wf: list[dict] = []
    captured_vid_enc_wf: list[dict] = []

    class FakeImgClient:
        def render_to_path(self, wf, dest, **kwargs):
            captured_img_wf.append(wf)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"\x89PNG\r\n\x1a\nRENDERED_PNG")
            return 1.0

        def free_models(self):
            pass

    class FakeVidClient:
        def has_node(self, name):
            return False

        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            if dest_path is None:
                captured_vid_enc_wf.append(wf)
                return 1.0
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"0000ftypmp42HASH_FUSED")
            return 1.5

    state.ensure_comfy_ready = lambda: FakeImgClient()
    state.ensure_h3_video_ready = lambda **kw: (FakeVidClient(), None)

    p1_a = base64.b64encode(b"\x89PNG\r\n\x1a\nP1_A").decode("ascii")
    p1_b = base64.b64encode(b"\x89PNG\r\n\x1a\nP1_B").decode("ascii")
    p1_c = base64.b64encode(b"\x89PNG\r\n\x1a\nP1_C").decode("ascii")
    p2_a = base64.b64encode(b"\x89PNG\r\n\x1a\nP2_A").decode("ascii")

    state.run_video_job(
        prompt="#1 静坐在茶亭石凳旁，#2站在阶前注视着 # 1，随后 #1 对 # 2 轻声开口，# 2 伸手递过茶盏给 #1",
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        seed=88,
        video_engine="omni_fl2va",
        character_ref_groups=[
            {"label": "#1", "refs": [{"type": "b64", "data": p1_a}, {"type": "b64", "data": p1_b}, {"type": "b64", "data": p1_c}]},
            {"label": "#2", "refs": [{"type": "b64", "data": p2_a}]},
        ],
    )

    # Pass 1 fuses #1's 3 angles into a single portrait; Pass 2 renders the 2-person keyframe with strictly 2 image slots!
    assert len(captured_img_wf) == 2
    fuse_inputs = captured_img_wf[0]["4"]["inputs"]
    assert "images.image_1" in fuse_inputs and "images.image_2" in fuse_inputs and "images.image_3" in fuse_inputs
    assert "images.image_4" not in fuse_inputs

    kf_inputs = captured_img_wf[1]["4"]["inputs"]
    assert "images.image_1" in kf_inputs and "images.image_2" in kf_inputs
    assert "images.image_3" not in kf_inputs
    kf_prompt = kf_inputs["prompt"]
    # Each character's visual <imageK> anchor appears ONCE (not repeated 4 times across clauses)
    assert kf_prompt.count("<image1>") == 1
    assert kf_prompt.count("<image2>") == 1
    assert "# 2" not in kf_prompt and "#2" not in kf_prompt and "# 1" not in kf_prompt and "#1" not in kf_prompt
    assert "2 people" in kf_prompt.lower()

    motion_prompt = captured_vid_enc_wf[0]["4"]["inputs"]["prompt"]
    assert "#" not in motion_prompt and "<image" not in motion_prompt
    assert "人物1" in motion_prompt and "人物2" in motion_prompt


def test_consecutive_omni_fl2va_jobs_on_80gb_highvram_free_h3_weights_and_never_oom(tmp_path):
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mb=81920,
        backend="fp8",
        unet_filename="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        comfy_flags=["--highvram"],
    )
    vram_state = {"pinned_mb": 0}

    class HighVramComfySimulator:
        def has_node(self, name):
            return True

        def free_models(self):
            vram_state["pinned_mb"] = 0

        def render_to_path(self, wf, dest, **kwargs):
            # Qwen-Image-2.1 requires ~26 GB; under --highvram, previously pinned models stay resident unless freed!
            if vram_state["pinned_mb"] + 26000 > 79000:
                raise RuntimeError("CUDA out of memory: H3 models still pinned in --highvram")
            vram_state["pinned_mb"] = max(vram_state["pinned_mb"], 26000)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"\x89PNG\r\n\x1a\nKF_80GB")
            return 1.0

        def run_workflow(self, wf, dest_path=None, **kwargs):
            # Single-pass H3 (DiT + 32B TE + 3 VAEs) pins ~61 GB in --highvram
            if vram_state["pinned_mb"] + 61000 > 79000 and vram_state["pinned_mb"] != 61000:
                raise RuntimeError("CUDA out of memory: Qwen models still pinned in --highvram")
            vram_state["pinned_mb"] = 61000
            if dest_path is not None:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(b"0000ftypmp42_80GB_CLIP")
            return 2.0

    sim = HighVramComfySimulator()
    state.ensure_comfy_ready = lambda: sim
    state.ensure_h3_video_ready = lambda **kw: (sim, None)

    ref_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nACTOR").decode("ascii")
    # Job 1 succeeds
    state.run_video_job(
        prompt="#1 在窗前轻声说话",
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        seed=1,
        video_engine="omni_fl2va",
        character_ref_groups=[{"label": "#1", "refs": [{"type": "b64", "data": ref_b64}]}],
    )
    # Job 2 back-to-back must ALSO succeed without OOM!
    state.run_video_job(
        prompt="#1 转身微笑开口",
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        seed=2,
        video_engine="omni_fl2va",
        character_ref_groups=[{"label": "#1", "refs": [{"type": "b64", "data": ref_b64}]}],
    )
    assert len(state.video_history) == 2
    assert vram_state["pinned_mb"] == 0


def test_compile_single_shot_omni_prompts_distills_t0_pose_and_eliminates_bare_role_double_counting():
    from qwen_colab.web_app import compile_single_shot_omni_prompts

    groups = [
        {"num": 1, "label": "#1", "role_name": "人物1", "slots": [1]},
        {"num": 2, "label": "#2", "role_name": "人物2", "slots": [2]},
    ]
    raw_script = (
        "@人物 1 一卷秀发，长裙曳地，静坐在竹亭石案一侧，神色温婉，发髻点缀步摇。"
        "@人物 2站在阶前，健硕挺拔的身姿面向@人物 1，两人隔案默然相望。"
        "@人物 1 缓步起身向前，开始递出书卷给 @人物 2，还尝试转身欲走，@人物 2 抬手挽留@人物 1 并轻声开口。"
    )
    kf_prompt, motion_prompt = compile_single_shot_omni_prompts(
        raw_prompt=raw_script,
        char_groups=groups,
    )

    # 1. t=0 keyframe keeps ONLY the opening static setup (Sentences 1-2) and drops Sentence 3's sequential actions!
    assert "静坐在竹亭石案一侧" in kf_prompt
    assert "隔案默然相望" in kf_prompt
    assert "开始递出书卷" not in kf_prompt
    assert "还尝试转身欲走" not in kf_prompt
    assert "抬手挽留" not in kf_prompt

    # 2. Strict single <imageK> visual anchor per character + definite coreference (ZERO bare '人物1'/'人物2' tokens!)
    assert kf_prompt.count("<image1>") == 1
    assert kf_prompt.count("<image2>") == 1
    assert "人物1" not in kf_prompt
    assert "人物2" not in kf_prompt
    assert "该女子" in kf_prompt
    assert "2" in kf_prompt and "people" in kf_prompt.lower()

    # 3. Full 0->5s motion prompt retains ALL 3 sentences for MiniMax-H3
    assert "静坐在竹亭石案一侧" in motion_prompt
    assert "开始递出书卷" in motion_prompt
    assert "抬手挽留" in motion_prompt
    assert "<image" not in motion_prompt and "@人物" not in motion_prompt


def test_single_video_director_messages_and_parser_normalize_hash_tags_and_enforce_t0_split():
    from qwen_colab.web_app import (
        build_single_video_director_messages,
        compile_single_shot_omni_prompts,
        normalize_single_shot_char_tokens,
        parse_single_video_director_plan,
    )

    groups = [
        {"num": 1, "label": "#1", "role_name": "人物1", "slots": [1]},
        {"num": 2, "label": "#2", "role_name": "人物2", "slots": [2]},
    ]
    norm_txt, mentioned = normalize_single_shot_char_tokens(
        "#1 静坐在窗侧，# 2 站在案旁注视着 @人物 1，随后 #1 缓步走近 #2",
        groups,
    )
    assert norm_txt == "{{char_1}} 静坐在窗侧，{{char_2}} 站在案旁注视着 {{char_1}}，随后 {{char_1}} 缓步走近 {{char_2}}"
    assert mentioned == {0, 1}

    msgs = build_single_video_director_messages(
        raw_prompt="#1 静坐在窗侧，#2 站在案旁注视着 #1，随后 #1 缓步走近 #2 轻声交谈",
        char_groups=groups,
        duration_sec=5.0,
        width=640,
        height=832,
    )
    assert len(msgs) == 2
    assert "uncensored" in msgs[0]["content"].lower()
    assert "{{char_1}}" in msgs[1]["content"] and "{{char_2}}" in msgs[1]["content"]

    fake_llm_reply = """<think>split t=0 vs motion</think>
```json
{
  "characters": [
    {"id": "char_1", "role_noun": "青裙女子", "gender": "female"},
    {"id": "char_2", "role_noun": "挺拔男子", "gender": "male"}
  ],
  "shot_size": "MS",
  "blocking": "{{char_1}} 位于画面左侧窗前静坐，{{char_2}} 位于画面右侧书案旁站立面向 {{char_1}}",
  "keyframe_prompt": "柔和日光书斋内景，背景虚化干净无杂人，柔和侧逆光勾勒人物轮廓。{{char_1}} 静坐在木窗左侧抬头凝望，{{char_2}} 站在画面右侧书案旁与 {{char_1}} 默然对视。{{char_3}}",
  "video_prompt": "从双人对视起始，{{char_1}} 缓缓起身走近 {{char_2}} 轻声交谈，{{char_2}} 递过手中书卷给 {{char_1}}，镜头缓慢微推，伴随书页翻动声与室外风吹竹叶声。"
}
```"""
    plan = parse_single_video_director_plan(fake_llm_reply, num_chars=2)
    assert "{{char_3}}" not in plan["keyframe_prompt"]
    assert plan["shot_size"] == "MS"

    kf_prompt, motion_prompt = compile_single_shot_omni_prompts(
        raw_prompt="#1 静坐在窗侧，#2 站在案旁注视着 #1，随后 #1 缓步走近 #2 轻声交谈",
        char_groups=groups,
        director_plan=plan,
    )
    assert kf_prompt.count("<image1>") == 1
    assert kf_prompt.count("<image2>") == 1
    assert "人物1" not in kf_prompt and "人物2" not in kf_prompt
    assert "青裙女子" in kf_prompt and "挺拔男子" in kf_prompt
    assert "轻声交谈" not in kf_prompt
    assert "轻声交谈" in motion_prompt and "书页翻动声" in motion_prompt
    assert "{{" not in kf_prompt and "{{" not in motion_prompt


def test_run_video_job_uses_uncensored_director_llm_and_api_preview_endpoint_works(tmp_path):
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mb=81920,
        backend="fp8",
        unet_filename="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        comfy_flags=[],
    )
    captured_img_wf: list[dict] = []
    captured_vid_enc_wf: list[dict] = []
    director_calls: list[dict] = []

    class FakeImgClient:
        def render_to_path(self, wf, dest, **kwargs):
            captured_img_wf.append(wf)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"\x89PNG\r\n\x1a\nKF_DIRECTED")
            return 1.0

        def free_models(self):
            pass

    class FakeVidClient:
        def has_node(self, name):
            return False

        def free_models(self):
            pass

        def run_workflow(self, wf, dest_path=None, **kwargs):
            captured_vid_enc_wf.append(wf)
            if dest_path is None:
                return 1.0
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"0000ftypmp42DIRECTED_CLIP")
            return 1.5

    def fake_direct_single_video_prompt(*, prompt, char_groups, duration_sec=5.0, width=640, height=832, **kwargs):
        director_calls.append({"prompt": prompt, "num_groups": len(char_groups)})
        return {
            "characters": [
                {"id": "char_1", "role_noun": "红衣女子", "gender": "female"},
                {"id": "char_2", "role_noun": "黑衣男子", "gender": "male"},
            ],
            "shot_size": "MCU",
            "blocking": "{{char_1}} 位于画面左侧回眸，{{char_2}} 位于画面右侧驻足凝视",
            "keyframe_prompt": "清雅茶室中近景，背景虚化无杂人，{{char_1}} 在左侧茶案旁静坐抬头，{{char_2}} 在右侧窗边站立凝视 {{char_1}}。",
            "video_prompt": "{{char_1}} 缓缓起身走向 {{char_2}} 轻声问候，{{char_2}} 伸手递上书卷给 {{char_1}}，伴随茶水倾倒声与衣袂摩擦声。",
        }

    state.ensure_comfy_ready = lambda: FakeImgClient()
    state.ensure_h3_video_ready = lambda **kw: (FakeVidClient(), None)
    state.direct_single_video_prompt = fake_direct_single_video_prompt

    p1 = base64.b64encode(b"\x89PNG\r\n\x1a\nA1").decode("ascii")
    p2 = base64.b64encode(b"\x89PNG\r\n\x1a\nA2").decode("ascii")
    state.run_video_job(
        prompt="#1 坐在茶案旁看 #2，随后起身走向 #2 交谈",
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        seed=77,
        video_engine="omni_fl2va",
        use_director_llm=True,
        character_ref_groups=[
            {"label": "#1", "refs": [{"type": "b64", "data": p1}]},
            {"label": "#2", "refs": [{"type": "b64", "data": p2}]},
        ],
    )

    assert len(director_calls) == 1
    kf_sent = captured_img_wf[0]["4"]["inputs"]["prompt"]
    vid_sent = captured_vid_enc_wf[0]["4"]["inputs"]["prompt"]
    assert kf_sent.count("<image1>") == 1 and kf_sent.count("<image2>") == 1
    assert "红衣女子" in kf_sent and "黑衣男子" in kf_sent
    assert "起身走向" not in kf_sent
    assert "起身走向" in vid_sent and "衣袂摩擦声" in vid_sent
    assert state.video_history[0]["keyframe_prompt"]
    assert state.video_history[0]["motion_prompt"]

    # Also verify /api/video_direct_prompt preview endpoint returns editable t=0 + motion prompts
    server = create_studio_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/video_direct_prompt",
            data=json.dumps(
                {
                    "prompt": "#1 坐在茶案旁看 #2，随后起身走向 #2 交谈",
                    "character_labels": ["#1", "#2"],
                    "duration_sec": 5.0,
                    "width": 640,
                    "height": 832,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["ok"] is True
            assert "静坐抬头" in body["keyframe_prompt"]
            assert "起身走向" in body["video_prompt"]
    finally:
        server.shutdown()
        server.server_close()


















def test_direct_single_video_prompt_runs_real_method_frees_comfy_vram_and_streams_llama(tmp_path, monkeypatch):
    import http.server
    from pathlib import Path
    from qwen_colab import web_app
    from qwen_colab.workflows import RuntimeProfile

    freed = {"count": 0}

    class DummyComfy:
        def free_models(self):
            freed["count"] += 1

    class FakeLlamaHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                reply = json.dumps(
                    {
                        "characters": [
                            {"id": "char_1", "role_noun": "撑伞女子", "gender": "female"},
                            {"id": "char_2", "role_noun": "高大男子", "gender": "male"},
                        ],
                        "shot_size": "MS",
                        "blocking": "{{char_1}} 位于左侧石阶驻足，{{char_2}} 位于右侧廊下站立",
                        "keyframe_prompt": "庭院竹林回廊，背景虚化干净，{{char_1}} 撑伞站在左侧石阶抬头凝望，{{char_2}} 站在廊前与 {{char_1}} 默然对视。",
                        "video_prompt": "{{char_1}} 缓步走上石阶向 {{char_2}} 轻声开口，{{char_2}} 抬手替 {{char_1}} 接过雨伞，伴随细雨声。",
                    },
                    ensure_ascii=False,
                )
                sse = (
                    "data: "
                    + json.dumps({"choices": [{"delta": {"content": reply}}]}, ensure_ascii=False)
                    + "\n\ndata: [DONE]\n\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(sse)

    llama_httpd = http.server.HTTPServer(("127.0.0.1", 0), FakeLlamaHandler)
    llama_port = llama_httpd.server_address[1]
    t_llama = threading.Thread(target=llama_httpd.serve_forever, daemon=True)
    t_llama.start()

    try:
        state = StudioState(work_dir=tmp_path, llama_port=llama_port)
        state.profile = RuntimeProfile(
            gpu_name="NVIDIA A100-SXM4-80GB",
            vram_mb=81920,
            backend="fp8",
            unet_filename="qwen-image-2.1-step90000-FP8-comfy.safetensors",
            comfy_flags=[],
        )
        state.comfy_client = DummyComfy()

        monkeypatch.setattr(web_app, "ensure_aria2", lambda: None)
        monkeypatch.setattr(web_app, "setup_llama_server", lambda wd: (tmp_path / "llama-server", {}))
        monkeypatch.setattr(web_app, "download_file", lambda url, dst: Path(dst).parent.mkdir(parents=True, exist_ok=True))

        class FakeProc:
            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        real_popen = web_app.subprocess.Popen
        popen_calls = {"count": 0}

        def _counting_popen(args, **kw):
            if "llama-server" in str(args[0]):
                popen_calls["count"] += 1
                return FakeProc()
            return real_popen(args, **kw)

        monkeypatch.setattr(web_app.subprocess, "Popen", _counting_popen)
        monkeypatch.setattr(web_app.subprocess, "run", lambda *a, **kw: None)

        plan = state.direct_single_video_prompt(
            prompt="#1 撑伞站在石阶看 #2，随后走上石阶与 #2 交谈",
            char_groups=[
                {"num": 1, "label": "#1", "role_name": "人物1", "slots": [1]},
                {"num": 2, "label": "#2", "role_name": "人物2", "slots": [2]},
            ],
            duration_sec=5.0,
            width=640,
            height=832,
        )
        assert freed["count"] == 1
        assert popen_calls["count"] == 1
        assert "默然对视" in plan["keyframe_prompt"]
        assert "走上石阶" not in plan["keyframe_prompt"]
        assert "走上石阶" in plan["video_prompt"]

        # Second call on 80GB A100 reuses warm llama-server without respawning
        plan2 = state.direct_single_video_prompt(
            prompt="#1 与 #2 对视微笑，随后 #2 轻握 #1 的手",
            char_groups=[
                {"num": 1, "label": "#1", "role_name": "人物1", "slots": [1]},
                {"num": 2, "label": "#2", "role_name": "人物2", "slots": [2]},
            ],
        )
        assert popen_calls["count"] == 1
        assert plan2["keyframe_prompt"]
    finally:
        llama_httpd.shutdown()
        llama_httpd.server_close()


def test_parse_video_director_plan_supports_unlimited_multi_shot_list_and_expand_mode():
    from qwen_colab.web_app import (
        build_single_video_director_messages,
        format_director_plan_for_ui_preview,
        parse_single_video_director_plan,
    )

    groups = [
        {"num": 1, "label": "#1", "role_name": "人物1", "slots": [1]},
        {"num": 2, "label": "#2", "role_name": "人物2", "slots": [2]},
    ]
    msgs = build_single_video_director_messages(
        raw_prompt="#1 与 #2 在竹林石阶重逢交谈",
        char_groups=groups,
        duration_sec=5.0,
        width=640,
        height=832,
        shot_mode="expand",
    )
    assert "shots" in msgs[1]["content"]
    assert "expand" in msgs[0]["content"].lower() or "多幕" in msgs[1]["content"] or "multi-shot" in msgs[0]["content"].lower()

    multi_json = """```json
{
  "title": "竹林重逢",
  "characters": [
    {"id": "char_1", "role_noun": "青裙女子", "gender": "female"},
    {"id": "char_2", "role_noun": "挺拔男子", "gender": "male"}
  ],
  "shots": [
    {
      "shot_size": "MS",
      "duration_sec": 4.5,
      "same_scene_as_prev": false,
      "excerpt": "石阶驻足对视",
      "blocking": "{{char_1}} 站在左侧竹径，{{char_2}} 站在右侧亭前凝视",
      "keyframe_prompt": "晨雾竹林庭院，{{char_1}} 伫立在石阶左侧回眸，{{char_2}} 站在右侧亭边驻足与 {{char_1}} 对视。{{char_5}}",
      "video_prompt": "{{char_2}} 缓步走向 {{char_1}}，目光专注，伴随轻柔脚步声与风吹竹叶声。"
    },
    {
      "shot_size": "MCU",
      "duration_sec": 5.5,
      "same_scene_as_prev": true,
      "excerpt": "走近递交书信",
      "blocking": "{{char_1}} 在左抬头，{{char_2}} 在右递出书函",
      "keyframe_prompt": "同一晨雾竹林中近景，{{char_1}} 抬头凝望面前的 {{char_2}}，{{char_2}} 双手递出书函静止定格。",
      "video_prompt": "{{char_1}} 伸手接过 {{char_2}} 递来的书函，{{char_2}} 轻声开口嘱咐，镜头微推。"
    },
    {
      "shot_size": "CU",
      "duration_sec": 5.0,
      "same_scene_as_prev": true,
      "excerpt": "展信微笑点头",
      "blocking": "{{char_1}} 与 {{char_2}} 近景相对",
      "keyframe_prompt": "同一竹林晨光特写，{{char_1}} 手执书函展颜微笑，{{char_2}} 含笑注视 {{char_1}} 的静止瞬间。",
      "video_prompt": "{{char_1}} 展开书函点头致意，{{char_2}} 微笑回应，伴随清脆鸟鸣与微风环境音。"
    }
  ]
}
```"""
    plan = parse_single_video_director_plan(multi_json, num_chars=2)
    assert plan["title"] == "竹林重逢"
    assert len(plan["shots"]) == 3
    assert "{{char_5}}" not in plan["shots"][0]["keyframe_prompt"]
    assert plan["shots"][1]["same_scene_as_prev"] is True
    assert plan["shots"][1]["duration_sec"] == 5.5

    ui_view = format_director_plan_for_ui_preview(plan, groups)
    assert len(ui_view["shots"]) == 3
    assert "#1" in ui_view["shots"][0]["keyframe_prompt"]
    assert "#2" in ui_view["shots"][2]["video_prompt"]


def test_direct_single_video_prompt_chunks_long_narrative_without_truncating_shots(tmp_path, monkeypatch):
    import http.server
    from pathlib import Path
    from qwen_colab import web_app
    from qwen_colab.workflows import RuntimeProfile

    llm_requests: list[str] = []

    class MultiChunkLlamaHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                raw_body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                user_txt = raw_body["messages"][-1]["content"]
                llm_requests.append(user_txt)
                idx = len(llm_requests)
                reply = json.dumps(
                    {
                        "title": "长篇测试",
                        "characters": [
                            {"id": "char_1", "role_noun": "青衣女子", "gender": "female"},
                            {"id": "char_2", "role_noun": "黑衣男子", "gender": "male"},
                        ],
                        "shots": [
                            {
                                "shot_size": "MS",
                                "duration_sec": 5.0,
                                "same_scene_as_prev": idx > 1,
                                "excerpt": f"第{idx}段A",
                                "blocking": "{{char_1}} 在左，{{char_2}} 在右",
                                "keyframe_prompt": f"第{idx}段首镜静止定格：{{{{char_1}}}} 与 {{{{char_2}}}} 对视。",
                                "video_prompt": f"第{idx}段首镜动态：{{{{char_1}}}} 向 {{{{char_2}}}} 轻声开口。",
                            },
                            {
                                "shot_size": "CU",
                                "duration_sec": 5.0,
                                "same_scene_as_prev": True,
                                "excerpt": f"第{idx}段B",
                                "blocking": "{{char_1}} 与 {{char_2}} 近景",
                                "keyframe_prompt": f"第{idx}段次镜静止定格：{{{{char_1}}}} 凝视 {{{{char_2}}}}。",
                                "video_prompt": f"第{idx}段次镜动态：{{{{char_2}}}} 轻抚 {{{{char_1}}}} 肩头。",
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
                sse = (
                    "data: "
                    + json.dumps({"choices": [{"delta": {"content": reply}}]}, ensure_ascii=False)
                    + "\n\ndata: [DONE]\n\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(sse)

    httpd = http.server.HTTPServer(("127.0.0.1", 0), MultiChunkLlamaHandler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        state = StudioState(work_dir=tmp_path, llama_port=port)
        state.profile = RuntimeProfile("NVIDIA A100-SXM4-80GB", 81920, "fp8", "qwen-fp8.safetensors", [])
        monkeypatch.setattr(web_app, "ensure_aria2", lambda: None)
        monkeypatch.setattr(web_app, "setup_llama_server", lambda wd: (tmp_path / "llama-server", {}))
        monkeypatch.setattr(web_app, "download_file", lambda url, dst: Path(dst).parent.mkdir(parents=True, exist_ok=True))

        class FakeProc:
            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        real_popen = web_app.subprocess.Popen
        monkeypatch.setattr(
            web_app.subprocess,
            "Popen",
            lambda args, **kw: FakeProc() if "llama-server" in str(args[0]) else real_popen(args, **kw),
        )
        monkeypatch.setattr(web_app.subprocess, "run", lambda *a, **kw: None)

        # ~2600 chars across 30 sentences -> must split into >=2 chunks and accumulate all 4+ shots!
        long_story = "。".join(
            f"第{i}幕场景里，#1 缓步走近窗前凝望夜色，#2 站在身后轻声呼唤 #1 的名字并伸手相迎"
            for i in range(1, 75)
        )
        plan = state.direct_single_video_prompt(
            prompt=long_story,
            char_groups=[
                {"num": 1, "label": "#1", "role_name": "人物1", "slots": [1]},
                {"num": 2, "label": "#2", "role_name": "人物2", "slots": [2]},
            ],
            shot_mode="auto",
        )
        assert len(llm_requests) >= 2
        assert len(plan["shots"]) == 2 * len(llm_requests)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_run_video_job_batches_multi_shot_keyframes_with_scene_continuity_and_auto_merges_full_mp4(tmp_path):
    from qwen_colab.workflows import RuntimeProfile

    state = StudioState(work_dir=tmp_path)
    state.profile = RuntimeProfile(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mb=81920,
        backend="fp8",
        unet_filename="qwen-image-2.1-step90000-FP8-comfy.safetensors",
        comfy_flags=[],
    )
    phase_trace: list[str] = []
    captured_kf_wfs: list[dict] = []
    captured_vid_wfs: list[dict] = []
    merged_calls: list[dict] = []

    class FakeImgClient:
        def render_to_path(self, wf, dest, **kwargs):
            phase_trace.append("img")
            captured_kf_wfs.append(wf)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"\x89PNG\r\n\x1a\nKF_MULTI")
            return 1.0

        def free_models(self):
            phase_trace.append("img_free")

    class FakeVidClient:
        def has_node(self, name):
            return False

        def free_models(self):
            phase_trace.append("vid_free")

        def run_workflow(self, wf, dest_path=None, **kwargs):
            phase_trace.append("vid")
            captured_vid_wfs.append(wf)
            if dest_path is not None:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(b"0000ftypmp42MULTI_CLIP")
            return 1.5

    def fake_direct(*, prompt, char_groups, **kwargs):
        return {
            "title": "庭院三幕连拍",
            "characters": [
                {"id": "char_1", "role_noun": "青裙女子", "gender": "female"},
                {"id": "char_2", "role_noun": "高大男子", "gender": "male"},
            ],
            "shots": [
                {
                    "shot_size": "MS",
                    "duration_sec": 5.0,
                    "same_scene_as_prev": False,
                    "excerpt": "第一幕：亭前对视",
                    "blocking": "{{char_1}} 在左静坐，{{char_2}} 在右站立",
                    "keyframe_prompt": "晨光茶亭内景，{{char_1}} 静坐在石桌左侧抬头，{{char_2}} 站在桌旁低头对视。",
                    "video_prompt": "{{char_1}} 与 {{char_2}} 默然对视，微风吹动衣袂。",
                },
                {
                    "shot_size": "MCU",
                    "duration_sec": 5.0,
                    "same_scene_as_prev": True,
                    "excerpt": "第二幕：起身走近",
                    "blocking": "{{char_1}} 起身走近 {{char_2}}",
                    "keyframe_prompt": "同一晨光茶亭中近景，{{char_1}} 站在面前的 {{char_2}} 身前静止瞬间。",
                    "video_prompt": "{{char_1}} 轻声向 {{char_2}} 问候，伴随风吹竹叶声。",
                },
                {
                    "shot_size": "CU",
                    "duration_sec": 5.0,
                    "same_scene_as_prev": True,
                    "excerpt": "第三幕：递交茶盏",
                    "blocking": "{{char_2}} 递茶给 {{char_1}} 特写",
                    "keyframe_prompt": "同一茶亭特写，{{char_2}} 双手奉上青瓷茶盏，{{char_1}} 伸手欲接定格。",
                    "video_prompt": "{{char_1}} 接过 {{char_2}} 递来的茶盏微笑致谢，镜头微推。",
                },
            ],
        }

    def fake_merge_pro(
        rendered_clips,
        rendered_clips_meta,
        *,
        clean_title,
        total_todo,
        width,
        height,
        pro_postprod,
        burn_subtitles,
    ):
        merged_calls.append({"count": len(rendered_clips), "title": clean_title})
        mp4_rel = "videos/merged/full_3shots.mp4"
        mp4_fp = state.out_dir / mp4_rel
        mp4_fp.parent.mkdir(parents=True, exist_ok=True)
        mp4_fp.write_bytes(b"0000ftypmp42MERGED_FULL")
        entry = {
            "filename": "full_3shots.mp4",
            "rel_path": mp4_rel,
            "url": f"/files/{mp4_rel}?v=1",
            "label": clean_title,
            "clip_count": len(rendered_clips),
            "duration_sec": 15.0,
            "size_mb": 1.2,
            "pro_postprod": True,
        }
        state.merged_videos.insert(0, entry)
        return entry

    state.ensure_comfy_ready = lambda: FakeImgClient()
    state.ensure_h3_video_ready = lambda **kw: (FakeVidClient(), None)
    state.direct_single_video_prompt = fake_direct
    state._merge_cinema_clips_pro = fake_merge_pro

    p1a = base64.b64encode(b"\x89PNG\r\n\x1a\nP1A").decode("ascii")
    p1b = base64.b64encode(b"\x89PNG\r\n\x1a\nP1B").decode("ascii")
    p2a = base64.b64encode(b"\x89PNG\r\n\x1a\nP2A").decode("ascii")

    state.run_video_job(
        prompt="#1 坐在石桌旁看 #2，随后起身走近 #2，最后接过 #2 递来的茶盏",
        width=640,
        height=832,
        duration_sec=5.0,
        quality_mode="turbo8",
        seed=100,
        video_engine="omni_fl2va",
        use_director_llm=True,
        shot_mode="auto",
        character_ref_groups=[
            {"label": "#1", "refs": [{"type": "b64", "data": p1a}, {"type": "b64", "data": p1b}]},
            {"label": "#2", "refs": [{"type": "b64", "data": p2a}]},
        ],
    )

    # 1 fusion pass for #1 + 3 shot keyframes = 4 Qwen passes, ALL before the 3 H3 video passes (no ping-pong!)
    assert phase_trace == ["img", "img", "img", "img", "img_free", "vid", "vid", "vid", "vid_free"]
    assert len(captured_kf_wfs) == 4
    # Shot 1 keyframe uses 2 character slots; Shot 2 & Shot 3 (same_scene_as_prev=True) also bind prev keyframe as <image3>!
    assert "images.image_2" in captured_kf_wfs[1]["4"]["inputs"]
    assert "images.image_3" not in captured_kf_wfs[1]["4"]["inputs"]
    assert "images.image_3" in captured_kf_wfs[2]["4"]["inputs"]
    assert "<image3>" in captured_kf_wfs[2]["4"]["inputs"]["prompt"]
    assert "2 people" in captured_kf_wfs[2]["4"]["inputs"]["prompt"].lower()

    # All 3 individual clips recorded + 1 automatically merged full-length MP4!
    assert len(state.video_history) == 3
    assert len(merged_calls) == 1 and merged_calls[0]["count"] == 3
    assert len(state.merged_videos) == 1 and state.merged_videos[0]["clip_count"] == 3
