import base64
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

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
