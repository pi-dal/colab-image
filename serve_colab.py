#!/usr/bin/env python3
"""Provision Colab GPU VM, start the Uncensored Qwen-Image-2.1 Web Studio on Colab,
and tunnel remote 127.0.0.1:7860 securely to local http://127.0.0.1:7860 via `colab ssh`.

Zero local ML compute, zero public tunnel exposure. Stopping this process (or running
`./serve_colab.py --stop`) immediately releases the Colab GPU VM so zero idle CU burns.
"""

from __future__ import annotations

import argparse
import glob
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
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


def stop_saved_session() -> None:
    if STATE_FILE.exists():
        lines = STATE_FILE.read_text(encoding="utf-8").splitlines()
        for tok in lines:
            tok = tok.strip()
            if tok:
                run_colab_cli(["stop", "-s", tok], check=False)
        STATE_FILE.unlink(missing_ok=True)
    print(get_usage_summary(), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Serve Uncensored Qwen-Image-2.1 Web Studio from Colab")
    p.add_argument("--gpu", default="L4", help="Preferred Colab GPU (L4 -> A100 -> T4)")
    p.add_argument("--port", type=int, default=7860, help="Local port to bind (http://127.0.0.1:<port>)")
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
        else:
            if not args.reuse_session:
                gpu, endpoint = provision_session(session_name, args.gpu)
            else:
                st = run_colab_cli(["status", "-s", session_name], check=False, capture=True)
                endpoint = parse_endpoint_from_status(st.stdout or "")
                gpu = args.gpu

            STATE_FILE.write_text(f"{session_name}\n{endpoint}\n", encoding="utf-8")
            upload_bundle_to_colab(session_name, {})
            launch_remote_web_server(session_name, remote_port=7860)
            if args.setup_only:
                print(f"[web] Setup complete on Colab {gpu} ({session_name} / {endpoint}).", flush=True)
                return

        proxy_cmd = f"colab ssh --force --proxy-mode -i {shlex.quote(identity)} -s {shlex.quote(session_name)}"
        ssh_cmd = [
            "ssh",
            "-N",
            "-L",
            f"127.0.0.1:{args.port}:127.0.0.1:7860",
            "-i",
            identity,
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=20",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "root@colab-runtime",
        ]
        print(f"[web] Opening encrypted SSH tunnel to Colab ({gpu})...", flush=True)
        tunnel_proc = subprocess.Popen(ssh_cmd, text=True)

        local_url = f"http://127.0.0.1:{args.port}"
        ready = False
        for _ in range(40):
            if tunnel_proc.poll() is not None:
                raise RuntimeError(f"SSH port forward exited with code {tunnel_proc.returncode}")
            try:
                with urllib.request.urlopen(f"{local_url}/api/state", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)

        if not ready:
            raise RuntimeError("Timed out waiting for local SSH forward to respond on /api/state")

        print(f"\n============================================================", flush=True)
        print(f"READY! Colab Uncensored Web Studio is live at: {local_url}", flush=True)
        print(f"Remote GPU: {gpu} | Session: {session_name} ({endpoint})", flush=True)
        print(f"Stop billing anytime with: python3 ./serve_colab.py --stop", flush=True)
        print(f"============================================================\n", flush=True)

        def _handle_sig(_sig, _frame) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _handle_sig)
        while True:
            rc = tunnel_proc.poll()
            if rc is not None:
                print("[web] SSH tunnel disconnected; reconnecting...", flush=True)
                tunnel_proc = subprocess.Popen(ssh_cmd, text=True)
            time.sleep(3)
    except KeyboardInterrupt:
        print("\n[web] Shutting down tunnel...", flush=True)
    finally:
        if tunnel_proc and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        if not args.keep_session and not args.setup_only:
            print(f"[web] Stopping Colab session '{session_name}'...", flush=True)
            if run_colab_cli(["stop", "-s", session_name], check=False, capture=True).returncode != 0 and endpoint:
                run_colab_cli(["stop", "-s", endpoint], check=False)
            STATE_FILE.unlink(missing_ok=True)
            print(get_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
