#!/usr/bin/env python3
"""Provision Colab GPU VM, start the Uncensored Qwen-Image-2.1 Web Studio on Colab,
and tunnel remote 127.0.0.1:7860 securely to local http://127.0.0.1:7860 via `colab ssh`.

Zero local ML compute, zero public tunnel exposure. Stopping this process (or running
`./serve_colab.py --stop`) immediately releases the Colab GPU VM so zero idle CU burns.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import http.client
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from run_colab import (
    get_usage_summary,
    parse_endpoint_from_status,
    provision_session,
    run_colab_cli,
    run_colab_with_retry,
    upload_bundle_to_colab,
)

STATE_FILE = Path(__file__).resolve().parent / ".active_web_session.txt"
PID_FILE = Path(__file__).resolve().parent / ".active_web_pid.txt"


def slice_cached_bytes(data: bytes, range_header: str) -> tuple[int, list[tuple[str, str]], bytes]:
    """Slice cached file bytes for HTTP Range requests (required for Safari/Chrome MP4 playback)."""
    total = len(data)
    hdr = (range_header or "").strip()
    if not hdr or not hdr.lower().startswith("bytes="):
        return 200, [("Accept-Ranges", "bytes")], data
    spec = hdr[6:].split(",")[0].strip()
    if "-" not in spec or total == 0:
        return 416, [("Content-Range", f"bytes */{total}")], b""
    start_s, end_s = spec.split("-", 1)
    try:
        if not start_s:
            suffix = int(end_s)
            if suffix <= 0:
                return 416, [("Content-Range", f"bytes */{total}")], b""
            start = max(0, total - suffix)
            end = total - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else total - 1
    except ValueError:
        return 416, [("Content-Range", f"bytes */{total}")], b""
    if start < 0 or start >= total or end < start:
        return 416, [("Content-Range", f"bytes */{total}")], b""
    end = min(end, total - 1)
    chunk = data[start : end + 1]
    return (
        206,
        [
            ("Accept-Ranges", "bytes"),
            ("Content-Range", f"bytes {start}-{end}/{total}"),
        ],
        chunk,
    )


def find_ssh_identity() -> str:
    ssh_dir = Path.home() / ".ssh"
    for pattern in ("id_ed25519*", "id_ecdsa*"):
        for pub in sorted(ssh_dir.glob(f"{pattern}.pub")):
            priv = pub.with_suffix("")
            if priv.exists():
                return str(priv)
    raise RuntimeError(
        "No Ed25519/ECDSA SSH key found in ~/.ssh (Colab SSH rejects RSA). "
        "Generate one with: ssh-keygen -t ed25519"
    )


def build_remote_keepalive_script(
    *,
    remote_port: int = 7860,
    work_dir: str = "/content",
    heartbeat_file: str = "/tmp/.colab_keepalive",
    spawn_cmd: list[str] | None = None,
) -> str:
    """Build a lightweight Python snippet executed inside the Colab Jupyter kernel every few minutes.

    1. Exercises real Jupyter kernel execution so Colab's idle-kernel reaper never releases the GPU VM.
    2. Verifies `qwen_colab.web_app` is still listening on `127.0.0.1:<remote_port>`, automatically
       respawning it in-place (preserving `/content/studio_out`) if it ever died.
    """
    cmd_expr = (
        json.dumps(list(spawn_cmd))
        if spawn_cmd is not None
        else f"[sys.executable, '-u', '-m', 'qwen_colab.web_app', '--host', '127.0.0.1', '--port', {str(int(remote_port))!r}]"
    )
    log_path = str(Path(work_dir) / "web_app.log")
    return (
        "import os, subprocess, sys, time, urllib.request\n"
        f"hb = {heartbeat_file!r}\n"
        "os.makedirs(os.path.dirname(hb) or '.', exist_ok=True)\n"
        "with open(hb, 'w', encoding='utf-8') as f:\n"
        "    f.write(f'{time.time():.3f}\\n')\n"
        f"url = 'http://127.0.0.1:{int(remote_port)}/api/state'\n"
        "try:\n"
        "    with urllib.request.urlopen(url, timeout=3) as r:\n"
        "        if r.status == 200:\n"
        "            print('ALIVE_OK', int(time.time()))\n"
        "            sys.exit(0)\n"
        "except Exception:\n"
        "    pass\n"
        f"lf = open({log_path!r}, 'a')\n"
        f"p = subprocess.Popen({cmd_expr}, cwd={work_dir!r}, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
        "lf.close()\n"
        "for _ in range(20):\n"
        "    try:\n"
        "        with urllib.request.urlopen(url, timeout=2) as r:\n"
        "            if r.status == 200:\n"
        "                print('ALIVE_HEALED pid=', p.pid)\n"
        "                sys.exit(0)\n"
        "    except Exception:\n"
        "        time.sleep(0.3)\n"
        "print('ALIVE_HEAL_PENDING pid=', p.pid)\n"
    )


def run_remote_kernel_keepalive(session_name: str, remote_port: int = 7860) -> bool:
    """Refresh Colab runtime proxy token and execute a Jupyter kernel heartbeat + web_app health check."""
    run_colab_cli(["status", "-s", session_name], check=False, capture=True)
    with tempfile.TemporaryDirectory() as tmp:
        hb_script = Path(tmp) / "keepalive.py"
        hb_script.write_text(build_remote_keepalive_script(remote_port=remote_port), encoding="utf-8")
        for attempt in range(3):
            res = run_colab_cli(["exec", "-s", session_name, "--timeout", "40", "-f", str(hb_script)], check=False, capture=True)
            out = (res.stdout or "").strip()
            if "ALIVE_HEALED" in out:
                print(f"[keepalive] Auto-healed remote web_app on '{session_name}': {out}", flush=True)
            if res.returncode == 0:
                return True
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
    return False


def launch_remote_web_server(session_name: str, remote_port: int = 7860) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        boot = Path(tmp) / "boot_web.py"
        boot.write_text(
            "import subprocess, sys, time, urllib.request\n"
            "subprocess.run(['pkill', '-9', '-f', 'qwen_colab.web_app'], check=False)\n"
            "subprocess.run(['pkill', '-9', '-f', 'llama-server'], check=False)\n"
            "subprocess.run(['pkill', '-9', '-f', 'ComfyUI/main.py'], check=False)\n"
            "time.sleep(1)\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pypdf'], check=False)\n"
            "lf = open('/content/web_app.log', 'w')\n"
            f"p = subprocess.Popen([sys.executable, '-u', '-m', 'qwen_colab.web_app', '--host', '127.0.0.1', '--port', '{remote_port}'], cwd='/content', start_new_session=True, stdout=lf, stderr=subprocess.STDOUT)\n"
            "for _ in range(20):\n"
            "    try:\n"
            f"        with urllib.request.urlopen('http://127.0.0.1:{remote_port}/api/state', timeout=2) as r:\n"
            "            if r.status == 200:\n"
            "                print('OK: remote web_app listening pid=', p.pid)\n"
            "                break\n"
            "    except Exception:\n"
            "        time.sleep(0.5)\n",
            encoding="utf-8",
        )
        run_colab_with_retry(["exec", "-s", session_name, "--timeout", "120", "-f", str(boot)])


def _stop_session_with_retry(tok: str) -> bool:
    for attempt in range(1, 5):
        r = run_colab_cli(["stop", "-s", tok], check=False, capture=True)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).lower()
        if r.returncode == 0 or "no session" in out or "not found" in out:
            return True
        time.sleep(1.5 * attempt)
    return False


def stop_saved_session() -> None:
    tokens: list[str] = []
    if STATE_FILE.exists():
        tokens = [ln.strip() for ln in STATE_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Remove STATE_FILE first so any live serve_colab.py watchdog never auto-respawns via `colab ssh`
        STATE_FILE.unlink(missing_ok=True)
    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            if pid > 1 and pid != os.getpid():
                os.kill(pid, signal.SIGTERM)
                for _ in range(15):
                    try:
                        os.kill(pid, 0)
                        time.sleep(0.2)
                    except OSError:
                        break
        except Exception:
            pass
        PID_FILE.unlink(missing_ok=True)
    for tok in tokens:
        _stop_session_with_retry(tok)
    print(get_usage_summary(), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Serve Uncensored Qwen-Image-2.1 Web Studio from Colab")
    p.add_argument("--gpu", default="L4", help="Preferred Colab GPU (L4 -> A100 -> T4)")
    p.add_argument("--bind-host", default="0.0.0.0", help="Local interface to bind SSH tunnel (default: 0.0.0.0 for Tailscale/LAN)")
    p.add_argument("--port", type=int, default=7860, help="Local port to bind (http://<bind-host>:<port>)")
    p.add_argument("--session", default="qwen-web")
    p.add_argument("--reuse-session", action="store_true")
    p.add_argument("--keep-session", action="store_true", help="Keep Colab VM alive when tunnel exits")
    p.add_argument("--setup-only", action="store_true", help="Provision Colab VM and start remote web_app, then exit keeping VM alive")
    p.add_argument("--tunnel-only", action="store_true", help="Only open local SSH tunnel to an already set up session")
    p.add_argument("--stop", action="store_true", help="Stop active web session and exit")
    args = p.parse_args()

    if args.stop:
        stop_saved_session()
        return

    identity = find_ssh_identity()
    session_name = args.session
    endpoint = ""
    tunnel_proc: subprocess.Popen[str] | None = None

    print("=== Quota Before Starting Web Studio ===", flush=True)
    print(get_usage_summary(), flush=True)

    try:
        if args.tunnel_only:
            st = run_colab_cli(["status", "-s", session_name], check=True, capture=True)
            endpoint = parse_endpoint_from_status(st.stdout or "")
            gpu = args.gpu
            STATE_FILE.write_text(f"{session_name}\n{endpoint}\n", encoding="utf-8")
            PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
        else:
            if not args.reuse_session:
                gpu, endpoint = provision_session(session_name, args.gpu)
            else:
                st = run_colab_cli(["status", "-s", session_name], check=False, capture=True)
                endpoint = parse_endpoint_from_status(st.stdout or "")
                gpu = args.gpu

            STATE_FILE.write_text(f"{session_name}\n{endpoint}\n", encoding="utf-8")
            PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
            upload_bundle_to_colab(session_name, {})
            launch_remote_web_server(session_name, remote_port=7860)
            if args.setup_only:
                print(f"[web] Setup complete on Colab {gpu} ({session_name} / {endpoint}).", flush=True)
                return

        internal_port = args.port + 10000
        proxy_cmd = f"colab ssh --force --proxy-mode -i {shlex.quote(identity)} -s {shlex.quote(session_name)}"
        ssh_cmd = [
            "ssh",
            "-N",
            "-L",
            f"127.0.0.1:{internal_port}:127.0.0.1:7860",
            "-i",
            identity,
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "TCPKeepAlive=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "root@colab-runtime",
        ]

        def _spawn_tunnel() -> subprocess.Popen[str]:
            return subprocess.Popen(ssh_cmd, text=True, start_new_session=True)

        def _kill_tunnel(proc: subprocess.Popen[str] | None) -> None:
            if not proc:
                return
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    proc.kill()

        def _probe_internal(timeout_s: float = 3.0) -> bool:
            conn = None
            try:
                conn = http.client.HTTPConnection("127.0.0.1", internal_port, timeout=timeout_s)
                conn.request("GET", "/api/state")
                resp = conn.getresponse()
                resp.read()
                return resp.status == 200
            except Exception:
                return False
            finally:
                if conn:
                    conn.close()

        def _wait_tunnel_ready(proc: subprocess.Popen[str], max_wait_s: float = 35.0) -> bool:
            deadline = time.time() + max_wait_s
            while time.time() < deadline:
                if proc.poll() is not None:
                    return False
                if _probe_internal(timeout_s=3.0):
                    return True
                time.sleep(0.8)
            return False

        tunnel_state: dict[str, object] = {"proc": None}
        tunnel_sem = threading.Semaphore(1)
        reconnect_lock = threading.Lock()
        cache_dir = Path(tempfile.gettempdir()) / "qwen_studio_proxy_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        state_cache: dict[str, object] = {"ts": 0.0, "body": b"", "ctype": "application/json; charset=utf-8"}

        def _reconnect_tunnel(reason: str) -> bool:
            with reconnect_lock:
                if not args.tunnel_only and not STATE_FILE.exists():
                    print("[web] Session was stopped externally; aborting SSH reconnect to avoid spawning a new VM.", flush=True)
                    return False
                print(f"[web] Reconnecting SSH tunnel ({reason})...", flush=True)
                _kill_tunnel(tunnel_state["proc"])  # type: ignore[arg-type]
                tunnel_state["proc"] = None
                time.sleep(1.5)
                for attempt in range(1, 6):
                    if not args.tunnel_only and not STATE_FILE.exists():
                        return False
                    print(f"[web] Opening encrypted SSH tunnel to Colab ({gpu}) [attempt {attempt}/5]...", flush=True)
                    p = _spawn_tunnel()
                    tunnel_state["proc"] = p
                    if _wait_tunnel_ready(p, max_wait_s=35.0):
                        print(f"[web] SSH tunnel ready on 127.0.0.1:{internal_port}.", flush=True)
                        return True
                    _kill_tunnel(p)
                    tunnel_state["proc"] = None
                    time.sleep(2)
                return False

        if not _reconnect_tunnel("initial startup"):
            raise RuntimeError("Timed out waiting for local SSH forward to respond on /api/state after 5 attempts")
        tunnel_proc = tunnel_state["proc"]  # type: ignore[assignment]

        def _forward_serialized(
            method: str,
            req_path: str,
            headers: dict[str, str],
            body: bytes,
            timeout_s: float,
        ) -> tuple[int, list[tuple[str, str]], bytes]:
            last_err: Exception | None = None
            for attempt in range(2):
                with tunnel_sem:
                    # Coalesce rapid /api/state polls within 0.6s
                    if method == "GET" and req_path == "/api/state":
                        if time.time() - float(state_cache["ts"]) < 0.6 and state_cache["body"]:
                            return 200, [("Content-Type", str(state_cache["ctype"]))], bytes(state_cache["body"])
                    conn = None
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", internal_port, timeout=timeout_s)
                        conn.request(method, req_path, body=body if body else None, headers=headers)
                        resp = conn.getresponse()
                        data = resp.read()
                        resp_headers = [
                            (k, v)
                            for k, v in resp.getheaders()
                            if k.lower() not in ("transfer-encoding", "connection", "content-length")
                        ]
                        if method == "GET" and req_path == "/api/state" and resp.status == 200:
                            state_cache["ts"] = time.time()
                            state_cache["body"] = data
                        return resp.status, resp_headers, data
                    except Exception as exc:
                        last_err = exc
                        # Heal stalled/dead SSH WebSocket bridge immediately
                        if attempt == 0:
                            _reconnect_tunnel(f"upstream error on {method} {req_path}: {exc}")
                    finally:
                        if conn:
                            conn.close()
            raise RuntimeError(f"Upstream Colab tunnel unavailable: {last_err}")

        class LocalProxyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def _handle(self, method: str) -> None:
                req_path = self.path
                # Serve immutable versioned images/thumbnails directly from local Mac cache (<1ms, zero SSH traffic!)
                is_cacheable = (
                    method == "GET"
                    and req_path.startswith("/files/")
                    and ("v=" in req_path or "thumb=1" in req_path)
                    and "download=1" not in req_path
                )
                cache_key = hashlib.sha1(req_path.encode("utf-8")).hexdigest() if is_cacheable else ""
                cache_bin = cache_dir / f"{cache_key}.bin" if is_cacheable else None
                cache_ct = cache_dir / f"{cache_key}.ct" if is_cacheable else None
                if is_cacheable and cache_bin and cache_ct and cache_bin.is_file() and cache_ct.is_file():
                    data = cache_bin.read_bytes()
                    ctype = cache_ct.read_text(encoding="utf-8").strip() or "application/octet-stream"
                    status, extra_headers, payload = slice_cached_bytes(data, self.headers.get("Range") or "")
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "public, max-age=86400")
                    for hk, hv in extra_headers:
                        self.send_header(hk, hv)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    if payload:
                        self.wfile.write(payload)
                    return

                length = int(self.headers.get("Content-Length") or "0")
                body = self.rfile.read(length) if length > 0 else b""
                fwd_headers: dict[str, str] = {}
                for h in ("Content-Type", "X-Filename", "Accept", "Range"):
                    if h in self.headers:
                        fwd_headers[h] = self.headers[h]

                if (
                    req_path.startswith("/api/download_zip")
                    or req_path.startswith("/api/sync_drive")
                    or req_path.startswith("/api/import_project_zip")
                    or req_path.startswith("/api/merge_videos")
                    or req_path.startswith("/api/video_direct_prompt")
                ):
                    timeout_s = 180.0
                elif req_path.startswith("/files/") and (".mp4" in req_path.lower() or ".webm" in req_path.lower()):
                    timeout_s = 60.0
                elif method == "POST":
                    timeout_s = 45.0
                else:
                    timeout_s = 12.0

                try:
                    status, resp_headers, data = _forward_serialized(method, req_path, fwd_headers, body, timeout_s)
                except Exception as exc:
                    err = f'{{"ok":false,"error":{str(exc)!r}}}'.encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                if is_cacheable and status == 200 and cache_bin and cache_ct and data:
                    ctype = next((v for k, v in resp_headers if k.lower() == "content-type"), "application/octet-stream")
                    try:
                        cache_bin.write_bytes(data)
                        cache_ct.write_text(ctype, encoding="utf-8")
                    except Exception:
                        pass

                self.send_response(status)
                for k, v in resp_headers:
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

        proxy_server = ThreadingHTTPServer((args.bind_host, args.port), LocalProxyHandler)
        proxy_thread = threading.Thread(target=proxy_server.serve_forever, daemon=True)
        proxy_thread.start()

        caffeinate_proc: subprocess.Popen[bytes] | None = None
        if sys.platform == "darwin" and shutil.which("caffeinate"):
            try:
                caffeinate_proc = subprocess.Popen(
                    ["caffeinate", "-i", "-w", str(os.getpid())],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                caffeinate_proc = None

        keepalive_interval_s = 120.0
        last_keepalive_ts = time.monotonic()

        def _keepalive_worker() -> None:
            while STATE_FILE.exists():
                time.sleep(keepalive_interval_s)
                if not STATE_FILE.exists():
                    return
                try:
                    run_remote_kernel_keepalive(session_name, remote_port=7860)
                except Exception as exc:
                    print(f"[keepalive] warning: {exc}", flush=True)

        ka_thread = threading.Thread(target=_keepalive_worker, name="colab-kernel-keepalive", daemon=True)
        ka_thread.start()

        local_url = f"http://127.0.0.1:{args.port}"
        print(f"\n============================================================", flush=True)
        print(f"READY! Colab Uncensored Web Studio is live at: {local_url}", flush=True)
        if args.bind_host == "0.0.0.0":
            print(f"Bound on 0.0.0.0:{args.port} (accessible via Tailscale / LAN IP)", flush=True)
        print(f"Serialized local cache proxy -> SSH tunnel 127.0.0.1:{internal_port}", flush=True)
        print(f"Remote GPU: {gpu} | Session: {session_name} ({endpoint})", flush=True)
        print(f"Keepalive active: Jupyter kernel heartbeat + token refresh every {int(keepalive_interval_s)}s", flush=True)
        print(f"Stop billing anytime with: python3 ./serve_colab.py --stop", flush=True)
        print(f"============================================================\n", flush=True)

        def _handle_sig(_sig, _frame) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _handle_sig)
        while True:
            if not args.tunnel_only and not STATE_FILE.exists():
                print("[web] Stop requested via serve_colab.py --stop; exiting daemon cleanly.", flush=True)
                raise KeyboardInterrupt
            cur_p = tunnel_state["proc"]
            if cur_p is None or cur_p.poll() is not None:  # type: ignore[union-attr]
                if not _reconnect_tunnel("ssh process exited"):
                    raise KeyboardInterrupt
            time.sleep(3)
    except KeyboardInterrupt:
        print("\n[web] Shutting down tunnel...", flush=True)
    finally:
        try:
            proxy_server.shutdown()
            proxy_server.server_close()
        except Exception:
            pass
        cur_p = tunnel_state["proc"] if "tunnel_state" in locals() else tunnel_proc
        if cur_p and cur_p.poll() is None:  # type: ignore[union-attr]
            try:
                os.killpg(cur_p.pid, signal.SIGTERM)  # type: ignore[union-attr]
            except Exception:
                cur_p.terminate()  # type: ignore[union-attr]
        PID_FILE.unlink(missing_ok=True)
        if not args.keep_session and not args.setup_only:
            print(f"[web] Stopping Colab session '{session_name}'...", flush=True)
            if not _stop_session_with_retry(session_name) and endpoint:
                _stop_session_with_retry(endpoint)
            STATE_FILE.unlink(missing_ok=True)
            print(get_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
