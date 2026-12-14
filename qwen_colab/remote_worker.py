from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from qwen_colab.novel import (
    CharacterCard,
    SceneSpec,
    build_anchor_portrait_prompt,
    build_director_messages,
    compile_anchored_scene_prompt,
    merge_character_bible,
    parse_director_response,
    render_illustrated_html,
    split_novel_into_chapters,
)
from qwen_colab.workflows import (
    DEFAULT_CLIP_NAME,
    DEFAULT_LORA_NAME,
    DEFAULT_VAE_NAME,
    RuntimeProfile,
    build_anchored_workflow,
    build_t2i_workflow,
    select_runtime_profile,
)

CHATRLABS_QUANT_REPO = "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/resolve/main"
CHATRLABS_LORA_REPO = "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/resolve/main"
COMFY_QWEN_REPO = "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main"

DEFAULT_LLM_URL = (
    "https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF/resolve/main/"
    "Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf"
)
DEFAULT_LLM_FILENAME = "Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf"

FAST_LLM_URL = (
    "https://huggingface.co/mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF/resolve/main/"
    "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf"
)
FAST_LLM_FILENAME = "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf"

LLAMA_CPP_TAG = "b13171"
LLAMA_SERVER_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/"
    f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
LLAMA_CUDART_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/"
    f"cudart-llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def detect_gpu() -> tuple[str, int]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout.strip()
        first = out.splitlines()[0]
        name, mem = [x.strip() for x in first.split(",", 1)]
        return name, int(float(mem))
    except Exception as exc:
        raise RuntimeError(f"No NVIDIA GPU detected on this Colab runtime: {exc}") from exc


def build_model_manifest(
    profile: RuntimeProfile,
    *,
    include_llm: bool,
    comfy_dir: str = "/content/ComfyUI",
    work_dir: str = "/content",
    llm_url: str = DEFAULT_LLM_URL,
    llm_filename: str = DEFAULT_LLM_FILENAME,
) -> list[dict[str, str]]:
    items = [
        {
            "stage": "image",
            "name": profile.unet_filename,
            "url": f"{CHATRLABS_QUANT_REPO}/{profile.unet_filename}",
            "dest": f"{comfy_dir}/models/diffusion_models/{profile.unet_filename}",
        },
        {
            "stage": "image",
            "name": DEFAULT_LORA_NAME,
            "url": f"{CHATRLABS_LORA_REPO}/{DEFAULT_LORA_NAME}",
            "dest": f"{comfy_dir}/models/loras/{DEFAULT_LORA_NAME}",
        },
        {
            "stage": "image",
            "name": DEFAULT_CLIP_NAME,
            "url": f"{COMFY_QWEN_REPO}/text_encoders/{DEFAULT_CLIP_NAME}",
            "dest": f"{comfy_dir}/models/text_encoders/{DEFAULT_CLIP_NAME}",
        },
        {
            "stage": "image",
            "name": DEFAULT_VAE_NAME,
            "url": f"{COMFY_QWEN_REPO}/vae/{DEFAULT_VAE_NAME}",
            "dest": f"{comfy_dir}/models/vae/{DEFAULT_VAE_NAME}",
        },
    ]
    if include_llm:
        items.append(
            {
                "stage": "llm",
                "name": llm_filename,
                "url": llm_url,
                "dest": f"{work_dir}/llm_models/{llm_filename}",
            }
        )
    return items


def ensure_aria2() -> bool:
    if shutil.which("aria2c"):
        return True
    log("Installing aria2 for multi-connection high-speed model downloads...")
    subprocess.run(
        ["apt-get", "update", "-qq"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    subprocess.run(
        ["apt-get", "install", "-y", "-qq", "aria2"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return shutil.which("aria2c") is not None


DOWNLOAD_LOCK = threading.Lock()


def download_file(url: str, dest: str) -> None:
    with DOWNLOAD_LOCK:
        dest_path = Path(dest)
        if dest_path.exists() and dest_path.stat().st_size > 1024 * 1024 and not Path(f"{dest}.aria2").exists():
            log(f"Cached: {dest_path.name} ({dest_path.stat().st_size / (1024**3):.2f} GiB)")
            return

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        log(f"Downloading {dest_path.name} ...")
        if shutil.which("aria2c"):
            cmd = [
                "aria2c",
                "-x",
                "8",
                "-s",
                "8",
                "-k",
                "1M",
                "--continue=true",
                "--quiet=true",
                "--allow-overwrite=true",
                "-d",
                str(dest_path.parent),
                "-o",
                dest_path.name,
                url,
            ]
        else:
            cmd = ["curl", "-sS", "-L", "-C", "-", "--retry", "3", "-o", str(dest_path), url]

        subprocess.run(cmd, check=True)
        elapsed = max(0.1, time.time() - t0)
        gb = dest_path.stat().st_size / (1024**3)
        log(f"Downloaded {dest_path.name} ({gb:.2f} GiB in {elapsed:.1f}s, {gb * 1024 / elapsed:.0f} MiB/s)")


def setup_comfyui_and_image_weights(profile: RuntimeProfile, comfy_dir: str = "/content/ComfyUI") -> None:
    cpath = Path(comfy_dir)
    if not (cpath / "main.py").exists():
        log("Cloning ComfyUI...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", comfy_dir],
            check=True,
        )
        log("Installing ComfyUI Python requirements (reusing Colab CUDA PyTorch)...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", f"{comfy_dir}/requirements.txt"],
            check=True,
        )

    if profile.backend == "gguf":
        gguf_node_dir = cpath / "custom_nodes" / "ComfyUI-GGUF"
        if not gguf_node_dir.exists():
            log("Cloning leejet/ComfyUI-GGUF for T4 GGUF support...")
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/leejet/ComfyUI-GGUF.git", str(gguf_node_dir)],
                check=True,
            )
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-r", str(gguf_node_dir / "requirements.txt")],
                check=True,
            )

    manifest = build_model_manifest(profile, include_llm=False, comfy_dir=comfy_dir)
    for item in manifest:
        download_file(item["url"], item["dest"])
    log("Stage 2 (ComfyUI + Uncensored Qwen-Image-2.1) files ready.")


def needs_cudart_bundle(ldd_outputs: list[str]) -> bool:
    return any("not found" in out for out in ldd_outputs)


def build_llama_server_args(server_bin: str, llm_path: str, port: int, *, vram_mb: int) -> list[str]:
    ctx_size = "8192" if vram_mb < 20000 else "16384"
    return [
        server_bin,
        "-m",
        llm_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-np",
        "1",
        "-c",
        ctx_size,
        "-fa",
        "off",
        "-b",
        "2048",
        "-ub",
        "512",
        "--reasoning-budget",
        "0",
    ]


def setup_llama_server(work_dir: str = "/content") -> tuple[Path, dict[str, str]]:
    llama_dir = Path(work_dir) / "llama_bin"
    llama_dir.mkdir(parents=True, exist_ok=True)
    candidates = list(llama_dir.rglob("llama-server"))
    if not candidates:
        tar_path = llama_dir / "llama-cuda.tar.gz"
        download_file(LLAMA_SERVER_TAR_URL, str(tar_path))
        subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(llama_dir)], check=True)
        tar_path.unlink(missing_ok=True)
        candidates = list(llama_dir.rglob("llama-server"))

    if not candidates:
        raise RuntimeError("llama-server binary not found after extracting llama.cpp archive")
    server_bin = candidates[0]
    server_bin.chmod(0o755)

    def build_env() -> dict[str, str]:
        so_dirs = sorted({str(p.parent) for p in llama_dir.rglob("*.so*")})
        ld_parts = [*so_dirs, "/usr/local/cuda/lib64", os.environ.get("LD_LIBRARY_PATH", "")]
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = ":".join(p for p in ld_parts if p)
        env.setdefault("CUDA_MODULE_LOADING", "LAZY")
        return env

    env = build_env()
    targets = [server_bin, *llama_dir.rglob("libggml-cuda*.so*")]
    ldd_outputs = [
        subprocess.run(["ldd", str(t)], capture_output=True, text=True, env=env, check=False).stdout
        for t in targets
    ]
    if needs_cudart_bundle(ldd_outputs):
        log("Downloading matching CUDA 12.8 runtime shared libraries for libggml-cuda.so...")
        cudart_tar = llama_dir / "cudart.tar.gz"
        download_file(LLAMA_CUDART_TAR_URL, str(cudart_tar))
        subprocess.run(["tar", "-xzf", str(cudart_tar), "-C", str(llama_dir)], check=True)
        cudart_tar.unlink(missing_ok=True)
        env = build_env()

    return server_bin, env


def run_stage1_director_llm(
    *,
    novel_text: str,
    max_scenes_per_chapter: int,
    style_hint: str,
    work_dir: str,
    llm_url: str,
    llm_filename: str,
    vram_mb: int,
    cleanup_llm_file: bool,
) -> tuple[dict[str, CharacterCard], list[dict[str, Any]], str]:
    server_bin, env = setup_llama_server(work_dir)
    llm_path = Path(work_dir) / "llm_models" / llm_filename
    download_file(llm_url, str(llm_path))

    port = 8090
    base_url = f"http://127.0.0.1:{port}"
    log_file = open(Path(work_dir) / "llama_server.log", "w")
    log(f"Booting Uncensored Director LLM ({llm_filename}) on GPU...")
    proc = subprocess.Popen(
        build_llama_server_args(str(server_bin), str(llm_path), port, vram_mb=vram_mb),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 240:
            if proc.poll() is not None:
                tail = Path(work_dir, "llama_server.log").read_text(errors="replace")[-2000:]
                raise RuntimeError(f"llama-server exited prematurely:\n{tail}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=3) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(2)
        if not ready:
            tail = Path(work_dir, "llama_server.log").read_text(errors="replace")[-2000:]
            raise RuntimeError(f"llama-server timed out booting:\n{tail}")

        log("Uncensored Director LLM ready. Splitting novel and extracting rolling bible & storyboard...")
        chapters = split_novel_into_chapters(novel_text, max_chars=5500)
        bible: dict[str, CharacterCard] = {}
        global_style = style_hint
        chapters_plan: list[dict[str, Any]] = []

        for ch in chapters:
            log(f"Directing chapter {ch.index}/{len(chapters)}: {ch.title} ({len(ch.text)} chars)...")
            messages = build_director_messages(
                chapter=ch,
                bible=bible,
                global_style=global_style,
                max_scenes=max_scenes_per_chapter,
            )
            payload = {
                "messages": messages,
                "temperature": 0.35,
                "max_tokens": 3072,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            parsed: dict[str, Any] | None = None
            last_err: Exception | None = None
            for attempt in range(2):
                try:
                    req = urllib.request.Request(
                        f"{base_url}/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    content = body["choices"][0]["message"]["content"]
                    parsed = parse_director_response(content)
                    break
                except Exception as exc:
                    last_err = exc
                    payload.pop("response_format", None)
                    log(f"  Retry director JSON parse on chapter {ch.index}: {exc}")
            if parsed is None:
                raise RuntimeError(f"Director LLM failed on chapter {ch.index}: {last_err}")

            if parsed["global_style"] and not style_hint:
                global_style = parsed["global_style"]
            bible = merge_character_bible(bible, parsed["characters"])

            ch_scenes: list[dict[str, Any]] = []
            for s_idx, raw_sc in enumerate(parsed["scenes"][:max_scenes_per_chapter], start=1):
                sid = f"ch{ch.index:02d}_s{s_idx:02d}"
                cids = [
                    cid
                    for cid in (
                        str(x).strip().lower() for x in (raw_sc.get("character_ids") or [])
                    )
                    if cid in bible
                ]
                spec = SceneSpec(
                    scene_id=sid,
                    chapter_title=ch.title,
                    excerpt=str(raw_sc.get("excerpt") or ch.title).strip(),
                    character_ids=cids,
                    visual_prompt=str(raw_sc.get("visual_prompt") or "").strip(),
                )
                if spec.visual_prompt:
                    ch_scenes.append(spec.to_dict())

            chapters_plan.append(
                {
                    "index": ch.index,
                    "title": ch.title,
                    "text": ch.text,
                    "scenes": ch_scenes,
                }
            )
        return bible, chapters_plan, global_style or "cinematic high-detail illustration, natural lighting"
    finally:
        log("Shutting down Stage 1 LLM to release 100% GPU VRAM...")
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_file.close()
        if cleanup_llm_file and llm_path.exists():
            llm_path.unlink(missing_ok=True)
            log(f"Removed temporary {llm_filename} to reclaim Colab disk space.")


class ComfyLocalClient:
    def __init__(self, comfy_dir: str = "/content/ComfyUI", port: int = 8188) -> None:
        self.comfy_dir = Path(comfy_dir)
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_handle: Any = None

    def alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/system_stats", timeout=4) as r:
                return r.status == 200
        except Exception:
            return False

    def boot(self, flags: list[str]) -> None:
        if self.alive():
            log("ComfyUI already running on 127.0.0.1:8188.")
            return
        log_path = self.comfy_dir.parent / "comfyui.log"
        self.log_handle = open(log_path, "w")
        cmd = [
            sys.executable,
            "main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            str(self.port),
            *flags,
        ]
        log(f"Booting headless ComfyUI: {' '.join(cmd)}")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.comfy_dir),
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
        )
        t0 = time.time()
        while not self.alive():
            if self.proc.poll() is not None or time.time() - t0 > 300:
                tail = log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"ComfyUI failed to boot:\n{tail}")
            time.sleep(2)
        log(f"ComfyUI ready in {time.time() - t0:.1f}s.")

    def verify_nodes(self, backend: str) -> None:
        with urllib.request.urlopen(f"{self.base_url}/object_info", timeout=30) as r:
            info = json.loads(r.read().decode("utf-8"))
        required = ["CLIPLoader", "VAELoader", "TextEncodeQwenImage21", "QwenImage21Cache", "LoraLoaderModelOnly"]
        required.append("UnetLoaderGGUF" if backend == "gguf" else "UNETLoader")
        missing = [n for n in required if n not in info]
        if missing:
            raise RuntimeError(f"ComfyUI missing required Qwen-Image-2.1 nodes: {missing}")

    def render_to_path(
        self,
        workflow: dict[str, Any],
        dest_png: Path,
        timeout_s: int = 600,
        *,
        on_tick: Any | None = None,
        cancel_check: Any | None = None,
    ) -> float:
        t0 = time.time()
        req = urllib.request.Request(
            f"{self.base_url}/prompt",
            data=json.dumps({"prompt": workflow}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                resp = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI rejected workflow ({err.code}): {detail}") from err

        prompt_id = resp["prompt_id"]
        last_beat = time.time()
        while time.time() - t0 < timeout_s:
            if cancel_check is not None:
                cancel_check()
            with urllib.request.urlopen(f"{self.base_url}/history/{prompt_id}", timeout=15) as r:
                hist = json.loads(r.read().decode("utf-8"))
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error: {json.dumps(status, ensure_ascii=False)}")
                for node_out in entry.get("outputs", {}).values():
                    images = node_out.get("images") or []
                    if images:
                        img_meta = images[0]
                        subfolder = img_meta.get("subfolder", "")
                        fname = img_meta["filename"]
                        src = self.comfy_dir / "output" / subfolder / fname if subfolder else self.comfy_dir / "output" / fname
                        dest_png.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dest_png)
                        return time.time() - t0
            elapsed = time.time() - t0
            if on_tick is not None:
                on_tick(elapsed)
            if time.time() - last_beat >= 12:
                log(f"  ... rendering {dest_png.name} ({elapsed:.0f}s elapsed)")
                last_beat = time.time()
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for ComfyUI prompt {prompt_id}")

    def shutdown(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log_handle:
            self.log_handle.close()


def pack_output_tar(out_dir: Path, tar_path: Path) -> None:
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir, arcname=".")
    log(f"Packed job outputs into {tar_path} ({tar_path.stat().st_size / (1024**2):.2f} MiB)")


def cmd_prompt(args: argparse.Namespace) -> None:
    gpu_name, vram_mb = detect_gpu()
    profile = select_runtime_profile(gpu_name, vram_mb)
    log(f"GPU: {gpu_name} ({vram_mb} MiB) -> backend={profile.backend}, model={profile.unet_filename}")

    ensure_aria2()
    setup_comfyui_and_image_weights(profile, comfy_dir=args.comfy_dir)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = ComfyLocalClient(comfy_dir=args.comfy_dir)
    client.boot(profile.comfy_flags)
    try:
        client.verify_nodes(profile.backend)
        ref_names: list[str] = []
        input_dir = Path(args.comfy_dir) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        for ref_path in args.ref_image or []:
            p = Path(ref_path)
            shutil.copy2(p, input_dir / p.name)
            ref_names.append(p.name)

        wf = build_anchored_workflow(
            prompt=args.prompt,
            reference_images=ref_names,
            width=args.width,
            height=args.height,
            seed=args.seed,
            backend=profile.backend,
            unet_name=profile.unet_filename,
            steps=args.steps,
            cfg=args.cfg,
            filename_prefix="single_out",
        )
        dest_png = out_dir / "output.png"
        dt = client.render_to_path(wf, dest_png)
        log(f"Rendered {dest_png} in {dt:.1f}s")
        meta = {
            "mode": "prompt",
            "gpu": gpu_name,
            "vram_mb": vram_mb,
            "backend": profile.backend,
            "prompt": args.prompt,
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "seed": args.seed,
            "elapsed_sec": round(dt, 2),
            "files": ["output.png"],
        }
        (out_dir / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.tar_out:
            pack_output_tar(out_dir, Path(args.tar_out))
    finally:
        if not args.keep_comfy:
            client.shutdown()


def cmd_novel(args: argparse.Namespace) -> None:
    gpu_name, vram_mb = detect_gpu()
    profile = select_runtime_profile(gpu_name, vram_mb)
    log(f"GPU: {gpu_name} ({vram_mb} MiB) -> backend={profile.backend}, model={profile.unet_filename}")

    novel_path = Path(args.novel_file)
    novel_text = novel_path.read_text(encoding="utf-8")
    novel_title = args.title or novel_path.stem

    ensure_aria2()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Overlap Stage 2 model/ComfyUI download on background network thread while Stage 1 LLM runs on GPU!
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        bg_stage2 = pool.submit(setup_comfyui_and_image_weights, profile, args.comfy_dir)
        bible, chapters_plan, global_style = run_stage1_director_llm(
            novel_text=novel_text,
            max_scenes_per_chapter=args.scenes_per_chapter,
            style_hint=args.style,
            work_dir=args.work_dir,
            llm_url=args.llm_url,
            llm_filename=args.llm_filename,
            vram_mb=vram_mb,
            cleanup_llm_file=not args.keep_llm_file,
        )
        log("Waiting for overlapped Stage 2 download thread (if not already finished)...")
        bg_stage2.result()

    (out_dir / "bible.json").write_text(
        json.dumps({k: v.to_dict() for k, v in bible.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    client = ComfyLocalClient(comfy_dir=args.comfy_dir)
    client.boot(profile.comfy_flags)
    try:
        client.verify_nodes(profile.backend)
        comfy_input = Path(args.comfy_dir) / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)

        # 1. Render Canonical Character Anchor Portraits for characters appearing in scenes
        used_cids: list[str] = []
        for ch in chapters_plan:
            for sc in ch["scenes"]:
                for cid in sc["character_ids"]:
                    if cid in bible and cid not in used_cids:
                        used_cids.append(cid)

        anchor_comfy_files: dict[str, str] = {}
        anchor_rel_map: dict[str, str] = {}
        for idx, cid in enumerate(used_cids):
            card = bible[cid]
            anchor_prompt = build_anchor_portrait_prompt(card, global_style)
            anchor_rel = f"anchors/{cid}.png"
            anchor_dest = out_dir / anchor_rel
            log(f"Rendering Character Anchor [{idx + 1}/{len(used_cids)}]: {card.name} ({cid})...")
            wf = build_t2i_workflow(
                prompt=anchor_prompt,
                width=1024,
                height=1024,
                seed=args.seed + idx * 101,
                backend=profile.backend,
                unet_name=profile.unet_filename,
                steps=args.steps,
                cfg=args.cfg,
                filename_prefix=f"anchor_{cid}",
            )
            dt = client.render_to_path(wf, anchor_dest)
            comfy_anchor_name = f"anchor_{cid}.png"
            shutil.copy2(anchor_dest, comfy_input / comfy_anchor_name)
            anchor_comfy_files[cid] = comfy_anchor_name
            anchor_rel_map[cid] = anchor_rel
            log(f"  Anchor {card.name} ready in {dt:.1f}s")

        # 2. Render Face-Locked Chapter Scenes
        total_scenes = sum(len(ch["scenes"]) for ch in chapters_plan)
        done_count = 0
        for ch in chapters_plan:
            # Update current outfits per chapter if needed
            for sc_dict in ch["scenes"]:
                done_count += 1
                spec = SceneSpec(
                    scene_id=sc_dict["scene_id"],
                    chapter_title=ch["title"],
                    excerpt=sc_dict["excerpt"],
                    character_ids=sc_dict["character_ids"],
                    visual_prompt=sc_dict["visual_prompt"],
                )
                compiled_prompt, ref_imgs = compile_anchored_scene_prompt(
                    scene=spec,
                    bible=bible,
                    anchor_files=anchor_comfy_files,
                    global_style=global_style,
                )
                rel_img = f"images/{spec.scene_id}.png"
                dest_img = out_dir / rel_img
                log(f"Rendering Scene [{done_count}/{total_scenes}] {spec.scene_id} (refs={ref_imgs})...")
                wf = build_anchored_workflow(
                    prompt=compiled_prompt,
                    reference_images=ref_imgs,
                    width=args.width,
                    height=args.height,
                    seed=args.seed + 1000 + done_count * 37,
                    backend=profile.backend,
                    unet_name=profile.unet_filename,
                    steps=args.steps,
                    cfg=args.cfg,
                    filename_prefix=spec.scene_id,
                )
                dt = client.render_to_path(wf, dest_img)
                sc_dict["compiled_prompt"] = compiled_prompt
                sc_dict["reference_images"] = ref_imgs
                sc_dict["image_rel_path"] = rel_img
                sc_dict["elapsed_sec"] = round(dt, 2)
                log(f"  Scene {spec.scene_id} rendered in {dt:.1f}s")

        (out_dir / "storyboard.json").write_text(
            json.dumps(
                {
                    "title": novel_title,
                    "gpu": gpu_name,
                    "backend": profile.backend,
                    "global_style": global_style,
                    "chapters": chapters_plan,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        html_doc = render_illustrated_html(novel_title, bible, chapters_plan, anchor_rel_map=anchor_rel_map)
        (out_dir / "illustrated_novel.html").write_text(html_doc, encoding="utf-8")
        log(f"Generated illustrated reader: {out_dir / 'illustrated_novel.html'}")

        if args.tar_out:
            pack_output_tar(out_dir, Path(args.tar_out))
    finally:
        if not args.keep_comfy:
            client.shutdown()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab GPU remote worker for Uncensored Qwen-Image-2.1")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--comfy-dir", default="/content/ComfyUI")
    common.add_argument("--work-dir", default="/content")
    common.add_argument("--out-dir", default="/content/job_out")
    common.add_argument("--tar-out", default="/content/job_out.tar.gz")
    common.add_argument("--width", type=int, default=1024)
    common.add_argument("--height", type=int, default=1024)
    common.add_argument("--steps", type=int, default=8)
    common.add_argument("--cfg", type=float, default=1.0)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--keep-comfy", action="store_true")

    sp_prompt = sub.add_parser("prompt", parents=[common], help="Generate or edit single image")
    sp_prompt.add_argument("--prompt", required=True)
    sp_prompt.add_argument("--ref-image", action="append", default=[])
    sp_prompt.set_defaults(func=cmd_prompt)

    sp_novel = sub.add_parser("novel", parents=[common], help="Run full uncensored Novel -> Storyboard -> Anchored Images")
    sp_novel.add_argument("--novel-file", required=True)
    sp_novel.add_argument("--title", default="")
    sp_novel.add_argument("--style", default="")
    sp_novel.add_argument("--scenes-per-chapter", type=int, default=1)
    sp_novel.add_argument("--llm-url", default=DEFAULT_LLM_URL)
    sp_novel.add_argument("--llm-filename", default=DEFAULT_LLM_FILENAME)
    sp_novel.add_argument("--keep-llm-file", action="store_true")
    sp_novel.set_defaults(func=cmd_novel)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
