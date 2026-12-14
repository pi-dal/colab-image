from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import mimetypes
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
    detect_gpu,
    download_file,
    ensure_aria2,
    setup_comfyui_and_image_weights,
    setup_llama_server,
)
from qwen_colab.workflows import (
    DEFAULT_LORA_NAME,
    RuntimeProfile,
    build_anchored_workflow,
    build_img2img_workflow,
    build_t2i_workflow,
    select_runtime_profile,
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
    def __init__(self, work_dir: Path, comfy_dir: Path | None = None) -> None:
        self.work_dir = Path(work_dir)
        self.out_dir = self.work_dir / "studio_out"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.comfy_dir = comfy_dir or (self.work_dir / "ComfyUI")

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
        self.selected_indices: list[int] = []
        self.global_style: str = ""
        self.bible: dict[str, CharacterCard] = {}
        self.anchor_rel: dict[str, str] = {}
        self.anchor_rels: dict[str, list[str]] = {}
        self.anchor_ver: dict[str, int] = {}
        self.custom_anchor_cids: set[str] = set()
        self.scenes: list[dict[str, Any]] = []
        self.t2i_history: list[dict[str, Any]] = []
        self.i2i_history: list[dict[str, Any]] = []

        self.comfy_client: ComfyLocalClient | None = None
        self.cancel_event = threading.Event()
        self.active_llama_proc: subprocess.Popen[Any] | None = None
        self._restore_persisted_book()
        self._restore_persisted_cast()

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
        subprocess.run(["pkill", "-9", "-f", "llama-server"], check=False)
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
        if not cache_path.is_file():
            return
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            restored_bible: dict[str, CharacterCard] = {}
            for cid, cdata in (raw.get("bible") or {}).items():
                restored_bible[cid] = CharacterCard(
                    id=str(cdata.get("id") or cid),
                    name=str(cdata.get("name") or cid),
                    appearance=str(cdata.get("appearance") or ""),
                    current_outfit=str(cdata.get("current_outfit") or ""),
                    aliases=[str(a).strip() for a in (cdata.get("aliases") or []) if str(a).strip()],
                )
            restored_lists: dict[str, list[str]] = {}
            raw_lists = raw.get("anchor_rels") or {}
            if raw_lists:
                for cid, rels in raw_lists.items():
                    valid = [str(r) for r in (rels or []) if (self.out_dir / str(r)).is_file()]
                    if valid:
                        restored_lists[cid] = valid[:MAX_CHAR_ANCHORS]
            else:
                for cid, rel in (raw.get("anchor_rel") or {}).items():
                    if (self.out_dir / rel).is_file():
                        restored_lists[cid] = [str(rel)]

            self.bible = restored_bible
            self.anchor_rels = restored_lists
            self.anchor_rel = {cid: rels[0] for cid, rels in restored_lists.items() if rels}
            now_v = int(time.time())
            self.anchor_ver = {cid: now_v for cid in restored_lists}
            self.custom_anchor_cids = {
                cid for cid in (raw.get("custom_anchor_cids") or []) if cid in restored_lists
            }
        except Exception:
            pass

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

            return {
                "busy": self.busy,
                "gpu_name": f"{self.profile.gpu_name} ({self.profile.backend.upper()})",
                "stage_label": self.stage_label,
                "status_message": self.status_message,
                "last_error": self.last_error,
                "progress": {
                    "current": round(self.progress_current, 2),
                    "total": round(self.progress_total, 2),
                    "percent": pct,
                    "eta_seconds": None if self.progress_eta_s is None else int(round(self.progress_eta_s)),
                    "eta_text": format_eta(self.progress_eta_s),
                },
                "logs": list(self.logs[-80:]),
                "book_title": self.book.title if self.book else "",
                "book_format": self.book.format if self.book else "",
                "chapters": [
                    {"index": c.index, "title": c.title, "char_count": len(c.text)}
                    for c in (self.book.chapters if self.book else [])
                ],
                "bible": bible_out,
                "scenes": list(self.scenes),
                "t2i_history": list(self.t2i_history),
                "i2i_history": list(self.i2i_history),
            }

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
            self.comfy_client = ComfyLocalClient(comfy_dir=str(self.comfy_dir))
            self.comfy_client.boot(self.profile.comfy_flags)
            self.comfy_client.verify_nodes(self.profile.backend)
        return self.comfy_client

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
    ) -> None:
        if not self.book:
            raise RuntimeError("请先上传书籍文件")
        idx_set = set(chapter_indices)
        chosen: list[ChapterChunk] = [c for c in self.book.chapters if c.index in idx_set]
        if not chosen:
            raise RuntimeError("未勾选任何有效章节")

        self.selected_indices = sorted(idx_set)
        if style_hint:
            self.global_style = style_hint

        self.raise_if_cancelled()
        self.shutdown_comfy()
        # Clean up any orphaned llama-server from a previous crash/hot-reload so port 8090 & VRAM are free
        subprocess.run(["pkill", "-9", "-f", "llama-server"], check=False)
        ensure_aria2()

        llm_url, llm_filename, llm_label = resolve_director_llm(llm_tier, vram_mb=self.profile.vram_mb)
        self.set_stage("准备导演模型", f"正在准备无审查 {llm_label}（后台同步预下载生图模型）...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            bg_img = pool.submit(setup_comfyui_and_image_weights, self.profile, str(self.comfy_dir))

            server_bin, env = setup_llama_server(str(self.work_dir))
            llm_path = self.work_dir / "llm_models" / llm_filename
            download_file(llm_url, str(llm_path))
            self.raise_if_cancelled()

            port = 8090
            base_url = f"http://127.0.0.1:{port}"
            log_fh = open(self.work_dir / "llama_server.log", "w")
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

                new_scenes: list[dict[str, Any]] = []
                cumulative_remap: dict[str, str] = {}
                chapter_beats = [subchunk_chapter_for_directing(ch, beat_max_chars=2400) for ch in chosen]
                total_beats = max(1, sum(len(b) for b in chapter_beats))
                done_beats = 0
                beat_durations: list[float] = []
                self.set_progress(0, total_beats, eta_s=None)

                for pos, (ch, beats) in enumerate(zip(chosen, chapter_beats), start=1):
                    self.raise_if_cancelled()
                    ch_scene_counter = 0
                    # If manual target was given for the whole chapter, distribute across beats proportionally
                    per_beat_manual: list[int | None] = [None] * len(beats)
                    if pacing == "manual" and scenes_per_chapter and scenes_per_chapter > 0:
                        base_q, rem = divmod(scenes_per_chapter, len(beats))
                        per_beat_manual = [max(1, base_q + (1 if i < rem else 0)) for i in range(len(beats))]

                    for b_idx, beat in enumerate(beats, start=1):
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
        self.rebuild_html_and_meta()
        self.append_log(f"分镜拆解完毕：共提取 {len(self.bible)} 名角色、{len(self.scenes)} 幕画面。")

    def run_render_job(
        self,
        *,
        width: int,
        height: int,
        only_scene_id: str | None = None,
        only_char_id: str | None = None,
    ) -> None:
        self.set_stage("启动生图引擎", "正在加载 ComfyUI 与无审查 Qwen-Image-2.1...")
        client = self.ensure_comfy_ready()
        comfy_input = self.comfy_dir / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)

        # Determine which character anchors need rendering
        if only_char_id:
            target_cids = [only_char_id] if only_char_id in self.bible else []
        elif only_scene_id:
            sc_matches = [s for s in self.scenes if s["scene_id"] == only_scene_id]
            needed = [cid for s in sc_matches for cid in s.get("character_ids", [])]
            target_cids = [cid for cid in needed if cid in self.bible and cid not in self.anchor_rel]
        else:
            needed = []
            for s in self.scenes:
                for cid in s.get("character_ids", []):
                    if cid in self.bible and cid not in needed:
                        needed.append(cid)
            target_cids = [cid for cid in needed if cid not in self.anchor_rel]

        # Log pre-locked custom reference anchors being honored directly
        if not only_char_id:
            for cid in sorted(self.custom_anchor_cids):
                rels = self.anchor_rels.get(cid) or ([self.anchor_rel[cid]] if cid in self.anchor_rel else [])
                if cid in self.bible and rels:
                    self.append_log(
                        f"沿用已锁定参考图锁脸：《{self.bible[cid].name}》({cid}，共 {len(rels)} 张参考图)，跳过重绘定妆照。"
                    )

        target_scenes = [] if only_char_id else [s for s in self.scenes if (not only_scene_id or s["scene_id"] == only_scene_id)]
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
            self.rebuild_html_and_meta()
            self.append_log(f"分镜 {sid} 渲染完成（{dt:.1f}s）")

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
        self.append_log(f"图生图完成（{dt:.1f}s，模式={i2i_mode}，seed={actual_seed}）")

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
                    zf.write(p, arcname=str(p.relative_to(self.out_dir)))
        return buf.getvalue()


def create_studio_server(host: str, port: int, state: StudioState) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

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

            if path == "/":
                raw = STATIC_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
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

            if path.startswith("/files/"):
                rel = urllib.parse.unquote(path.removeprefix("/files/")).lstrip("/")
                target = (state.out_dir / rel).resolve()
                if not str(target).startswith(str(state.out_dir.resolve())) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "File not generated yet")
                    return
                raw = target.read_bytes()
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                if target.suffix == ".html":
                    ctype = "text/html; charset=utf-8"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                if qs.get("download") == ["1"]:
                    self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/api/upload_book":
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename") or "novel.txt")
                body = self._read_body()
                try:
                    book = parse_book_bytes(raw_name, body)
                    with state.lock:
                        state.book = book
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
                        state.selected_indices = [book.chapters[0].index] if book.chapters else []
                        state.last_error = ""
                        state.stage_label = "空闲"
                    state._persist_book()
                    state._persist_cast()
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
                state.rebuild_html_and_meta()
                self._send_json({"ok": True})
                return

            if path == "/api/cancel_job":
                state.cancel_active_job()
                self._send_json({"ok": True})
                return

            if path == "/api/extract_storyboard":
                pacing = str(payload.get("pacing") or "auto")
                llm_tier = str(payload.get("llm_tier") or "auto")
                spc_raw = payload.get("scenes_per_chapter")
                spc = int(spc_raw) if (pacing == "manual" and spc_raw) else None
                ok = state.launch_bg(
                    state.run_extract_job,
                    list(payload.get("chapter_indices") or []),
                    spc,
                    str(payload.get("style") or ""),
                    pacing,
                    llm_tier,
                )
                self._send_json({"ok": ok, "error": "" if ok else "当前已有任务正在运行"}, 200 if ok else 409)
                return

            if path == "/api/render_storyboard":
                ok = state.launch_bg(
                    state.run_render_job,
                    width=int(payload.get("width") or 896),
                    height=int(payload.get("height") or 1152),
                    only_scene_id=payload.get("only_scene_id"),
                    only_char_id=payload.get("only_char_id"),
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

                def _both() -> None:
                    state.run_extract_job(indices, spc, style, pacing, llm_tier)
                    state.run_render_job(width=w, height=h)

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

            self.send_error(HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Colab Web Studio for Uncensored Qwen-Image-2.1")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--work-dir", default="/content")
    p.add_argument("--comfy-dir", default="/content/ComfyUI")
    args = p.parse_args(argv)

    state = StudioState(work_dir=Path(args.work_dir), comfy_dir=Path(args.comfy_dir))
    srv = create_studio_server(args.host, args.port, state)
    print(f"[web_app] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
