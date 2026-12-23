import json

from qwen_colab.remote_worker import (
    build_llama_server_args,
    build_model_manifest,
    needs_cudart_bundle,
)
from qwen_colab.workflows import select_runtime_profile
from run_colab import (
    build_gpu_fallback_order,
    build_inline_unpack_script,
    parse_endpoint_from_status,
    poll_remote_worker_loop,
    should_stop_session,
    wait_until_contents_ready,
)


def test_parse_endpoint_from_status_extracts_server_endpoint():
    line = "[qwenimg-123] gpu-l4-s-ase1b0-2c7xcb3jfqjlj | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
    assert parse_endpoint_from_status(line) == "gpu-l4-s-ase1b0-2c7xcb3jfqjlj"
    assert parse_endpoint_from_status("invalid output") == ""


def test_wait_until_contents_ready_retries_until_zero():
    calls = []
    outcomes = iter([1, 1, 0])

    def fake_ls() -> int:
        calls.append(1)
        return next(outcomes)

    wait_until_contents_ready(ls_check_fn=fake_ls, max_attempts=5, delay_s=0.0)
    assert len(calls) == 3



def test_build_inline_unpack_script_roundtrips_tar_bytes(tmp_path):
    import io
    import subprocess
    import sys
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        payload = b"hello colab"
        info = tarfile.TarInfo(name="sub/hello.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    dest_dir = tmp_path / "remote_content"
    script_text = build_inline_unpack_script(buf.getvalue(), dest_dir=str(dest_dir))
    res = subprocess.run([sys.executable, "-c", script_text], capture_output=True, text=True, check=True)
    assert "OK: bundle unpacked" in res.stdout
    assert (dest_dir / "sub" / "hello.txt").read_bytes() == b"hello colab"



def test_poll_remote_worker_loop_survives_transient_ws_drop_and_streams_exact_bytes():
    responses = iter(
        [
            (0, json.dumps({"offset": 6, "chunk": "hello\n", "status": "running", "rc": None})),
            (1, "RuntimeError: Connection was lost."),  # transient colab exec drop
            (0, json.dumps({"offset": 11, "chunk": "done\n", "status": "exited", "rc": 0})),
        ]
    )
    printed: list[str] = []

    def fake_probe(offset: int) -> tuple[int, str]:
        return next(responses)

    rc = poll_remote_worker_loop(
        probe_fn=fake_probe,
        on_chunk=printed.append,
        poll_interval_s=0.0,
        max_consecutive_errors=3,
    )
    assert rc == 0
    assert "".join(printed) == "hello\ndone\n"


def test_poll_remote_worker_loop_raises_on_nonzero_worker_exit():
    responses = iter(
        [
            (0, json.dumps({"offset": 5, "chunk": "boom\n", "status": "exited", "rc": 2})),
        ]
    )
    printed: list[str] = []
    try:
        poll_remote_worker_loop(
            probe_fn=lambda off: next(responses),
            on_chunk=printed.append,
            poll_interval_s=0.0,
        )
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "exit code 2" in str(exc)
    assert "".join(printed) == "boom\n"



def test_build_model_manifest_fp8_includes_llm_only_when_requested():
    profile = select_runtime_profile("NVIDIA L4", 24000)
    t2i_items = build_model_manifest(profile, include_llm=False, comfy_dir="/content/ComfyUI", work_dir="/content")
    paths = [item["dest"] for item in t2i_items]
    assert "/content/ComfyUI/models/diffusion_models/qwen-image-2.1-step90000-FP8-comfy.safetensors" in paths
    assert "/content/ComfyUI/models/loras/chatrlabs-omni-turbo-8step-fp32.safetensors" in paths
    assert "/content/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors" in paths
    assert "/content/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors" in paths
    assert not any("abliterated" in p for p in paths)

    novel_items = build_model_manifest(profile, include_llm=True, comfy_dir="/content/ComfyUI", work_dir="/content")
    novel_paths = [item["dest"] for item in novel_items]
    assert any("abliterated" in p for p in novel_paths)


def test_build_gpu_fallback_order_prioritizes_24gb_capable_tiers():
    assert build_gpu_fallback_order("L4") == ["L4", "A100", "T4"]
    assert build_gpu_fallback_order("A100") == ["A100", "L4", "T4"]


def test_needs_cudart_bundle_detects_missing_cublas_in_dlopened_plugin():
    ldd_server = "\tlibggml.so => /content/llama_bin/libggml.so\n"
    ldd_cuda_plugin = "\tlibcublas.so.12 => not found\n"
    assert needs_cudart_bundle([ldd_server, ldd_cuda_plugin]) is True
    assert needs_cudart_bundle([ldd_server]) is False


def test_build_llama_server_args_uses_single_slot_and_8k_ctx_on_t4():
    t4_cmd = build_llama_server_args("/bin/llama-server", "/m.gguf", 8090, vram_mb=15360)
    assert "-np" in t4_cmd and t4_cmd[t4_cmd.index("-np") + 1] == "1"
    assert t4_cmd[t4_cmd.index("-c") + 1] == "8192"
    assert t4_cmd[t4_cmd.index("-fa") + 1] == "off"
    assert "-ctk" not in t4_cmd and "-ctv" not in t4_cmd
    assert t4_cmd[t4_cmd.index("--reasoning-budget") + 1] == "0"

    l4_cmd = build_llama_server_args("/bin/llama-server", "/m.gguf", 8090, vram_mb=23034)
    assert l4_cmd[l4_cmd.index("-c") + 1] == "16384"
    assert l4_cmd[l4_cmd.index("-fa") + 1] == "on"


def test_should_stop_session_defaults_to_true_for_zero_idle_burn():
    assert should_stop_session(keep_session=False) is True
    assert should_stop_session(keep_session=True) is False


def test_comfy_local_client_shutdown_terminates_orphaned_port_listener(tmp_path):
    import socket
    import subprocess
    import sys
    import time
    from qwen_colab.remote_worker import ComfyLocalClient

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    orphan_code = (
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.end_headers(); self.wfile.write(b'{}')\n"
        f"HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
    )
    orphan_proc = subprocess.Popen([sys.executable, "-c", orphan_code])
    try:
        client = ComfyLocalClient(comfy_dir=str(tmp_path), port=port)
        assert client.proc is None
        deadline = time.time() + 5.0
        while not client.alive() and time.time() < deadline:
            time.sleep(0.05)
        assert client.alive() is True

        client.shutdown()
        orphan_proc.wait(timeout=4.0)
        assert client.alive() is False
    finally:
        if orphan_proc.poll() is None:
            orphan_proc.kill()
            orphan_proc.wait(timeout=2.0)


def test_remote_keepalive_script_records_heartbeat_and_heals_down_web_app(tmp_path):
    import socket
    import subprocess
    import sys
    import urllib.request
    from serve_colab import build_remote_keepalive_script

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    dummy_app = tmp_path / "dummy_web_app.py"
    pid_log = tmp_path / "spawns.txt"
    dummy_app.write_text(
        "import os, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        f"open({str(pid_log)!r}, 'a').write(str(os.getpid()) + '\\n')\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.end_headers(); self.wfile.write(b'{\"ok\":true}')\n"
        "HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n",
        encoding="utf-8",
    )
    hb_file = tmp_path / "keepalive.ts"
    script = build_remote_keepalive_script(
        remote_port=port,
        work_dir=str(tmp_path),
        heartbeat_file=str(hb_file),
        spawn_cmd=[sys.executable, str(dummy_app), str(port)],
    )
    try:
        r1 = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        assert "HEALED" in r1.stdout
        assert hb_file.is_file()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3) as resp:
            assert resp.status == 200

        r2 = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        assert "ALIVE_OK" in r2.stdout
        spawns = [ln.strip() for ln in pid_log.read_text().splitlines() if ln.strip()]
        assert len(spawns) == 1
    finally:
        if pid_log.is_file():
            import os, signal
            for ln in pid_log.read_text().splitlines():
                if ln.strip():
                    try:
                        os.kill(int(ln.strip()), signal.SIGKILL)
                    except OSError:
                        pass
