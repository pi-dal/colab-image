#!/usr/bin/env python3
"""Zero-local-compute Colab orchestrator for Uncensored Qwen-Image-2.1 + Uncensored LLM.

Provisions a Colab GPU VM (default L4 for lowest total CU/job), uploads lightweight worker
scripts + input text/reference files, streams remote execution, downloads rendered artifacts,
and ALWAYS runs `colab stop` in a finally block (unless --keep-session is passed) so zero
idle compute units burn.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def build_gpu_fallback_order(preferred_gpu: str) -> list[str]:
    pref = preferred_gpu.upper()
    cost_priority = ["L4", "A100", "T4", "G4", "H100"]
    ordered = [pref] + [g for g in cost_priority if g != pref]
    return ordered[:3]


def should_stop_session(*, keep_session: bool) -> bool:
    return not keep_session


def run_colab_cli(args: list[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    import os
    env = dict(os.environ)
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "1")
    env.setdefault("COLAB_CLI_RETRY_BACKOFF", "2")
    cmd = ["colab", *args]
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        capture_output=capture,
        env=env,
    )


def get_usage_summary() -> str:
    res = run_colab_cli(["usage"], check=False, capture=True)
    return res.stdout.strip() if res.returncode == 0 else "(unable to query usage)"


def parse_endpoint_from_status(status_text: str) -> str:
    m = re.search(r"\[[^\]]+\]\s+([^\s|]+)\s+\|", status_text)
    return m.group(1).strip() if m else ""


def wait_until_contents_ready(*, ls_check_fn, max_attempts: int = 25, delay_s: float = 3.0) -> None:
    for i in range(max_attempts):
        if ls_check_fn() == 0:
            return
        if i < max_attempts - 1:
            time.sleep(delay_s)
    raise RuntimeError("Timed out waiting for Colab VM /content filesystem proxy to come online.")


def provision_session(session_name: str, preferred_gpu: str) -> tuple[str, str]:
    for gpu in build_gpu_fallback_order(preferred_gpu):
        print(f"[runner] Requesting Colab session '{session_name}' with --gpu {gpu} ...", flush=True)
        res = run_colab_cli(["new", "-s", session_name, "--gpu", gpu], check=False, capture=True)
        if res.returncode == 0:
            st = run_colab_cli(["status", "-s", session_name], check=False, capture=True)
            endpoint = parse_endpoint_from_status(st.stdout or "")
            print(f"[runner] Provisioned '{session_name}' on {gpu} (endpoint={endpoint or 'unknown'}). Checking container proxy...", flush=True)
            try:
                wait_until_contents_ready(
                    ls_check_fn=lambda: run_colab_cli(["ls", "-s", session_name], check=False, capture=True).returncode,
                    max_attempts=6,
                    delay_s=2.0,
                )
                print(f"[runner] Container proxy ready for '{session_name}' on {gpu}.", flush=True)
                return gpu, endpoint
            except RuntimeError:
                print(f"[runner] Regional proxy for {gpu} ({endpoint}) returned 404; releasing dead VM and trying next GPU tier...", flush=True)
                if run_colab_cli(["stop", "-s", session_name], check=False, capture=True).returncode != 0 and endpoint:
                    run_colab_cli(["stop", "-s", endpoint], check=False)
                continue
        err_msg = (res.stderr or res.stdout).strip()
        print(f"[runner] GPU {gpu} unavailable ({err_msg}); trying next cost tier...", flush=True)
    raise RuntimeError("Failed to provision any reachable Colab GPU runtime (L4/A100/T4).")


def build_inline_unpack_script(tar_bytes: bytes, dest_dir: str = "/content") -> str:
    b64 = base64.b64encode(tar_bytes).decode("ascii")
    return (
        "import base64, io, os, tarfile\n"
        f"dest = {json.dumps(dest_dir)}\n"
        "os.makedirs(dest, exist_ok=True)\n"
        f"raw = base64.b64decode({json.dumps(b64)})\n"
        "with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tf:\n"
        "    tf.extractall(dest, filter='data')\n"
        "print('OK: bundle unpacked on', dest)\n"
    )


def run_colab_with_retry(args: list[str], *, attempts: int = 4, delay_s: float = 3.0) -> None:
    last_err: subprocess.CalledProcessError | None = None
    for i in range(attempts):
        try:
            run_colab_cli(args, check=True)
            return
        except subprocess.CalledProcessError as exc:
            last_err = exc
            if i < attempts - 1:
                time.sleep(delay_s * (i + 1))
    assert last_err is not None
    raise last_err


def upload_bundle_to_colab(session_name: str, extra_files: dict[str, Path]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle_tar = Path(tmp) / "bundle.tar.gz"
        with tarfile.open(bundle_tar, "w:gz") as tf:
            for py_file in (ROOT_DIR / "qwen_colab").rglob("*"):
                if py_file.is_file() and "__pycache__" not in py_file.parts:
                    tf.add(py_file, arcname=str(py_file.relative_to(ROOT_DIR)))
            for remote_rel, local_path in extra_files.items():
                tf.add(local_path, arcname=remote_rel)

        tar_bytes = bundle_tar.read_bytes()
        unpack_script = Path(tmp) / "unpack.py"
        if len(tar_bytes) <= 4 * 1024 * 1024:
            unpack_script.write_text(build_inline_unpack_script(tar_bytes, "/content"), encoding="utf-8")
            run_colab_with_retry(["exec", "-s", session_name, "--timeout", "120", "-f", str(unpack_script)])
        else:
            # Warm up kernel/proxy first so /api/contents/content is mounted
            warmup = Path(tmp) / "warmup.py"
            warmup.write_text("import os; print('OK: kernel warm', os.getcwd())\n", encoding="utf-8")
            run_colab_with_retry(["exec", "-s", session_name, "--timeout", "60", "-f", str(warmup)])
            run_colab_with_retry(["upload", "-s", session_name, str(bundle_tar), "/content/bundle.tar.gz"])
            unpack_script.write_text(
                "import tarfile\n"
                "with tarfile.open('/content/bundle.tar.gz', 'r:gz') as tf:\n"
                "    tf.extractall('/content', filter='data')\n"
                "print('OK: bundle unpacked on /content')\n",
                encoding="utf-8",
            )
            run_colab_with_retry(["exec", "-s", session_name, "--timeout", "120", "-f", str(unpack_script)])


def poll_remote_worker_loop(
    *,
    probe_fn,
    on_chunk,
    poll_interval_s: float = 5.0,
    max_consecutive_errors: int = 8,
) -> int:
    offset = 0
    consecutive_errors = 0
    while True:
        rc_cli, raw = probe_fn(offset)
        if rc_cli != 0:
            consecutive_errors += 1
            if consecutive_errors >= max_consecutive_errors:
                raise RuntimeError(f"Lost contact with Colab session after {consecutive_errors} retries: {raw}")
            time.sleep(poll_interval_s)
            continue

        consecutive_errors = 0
        # Find last JSON line emitted by probe
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip().startswith("{")]
        if not lines:
            time.sleep(poll_interval_s)
            continue
        state = json.loads(lines[-1])
        chunk = state.get("chunk") or ""
        if chunk:
            on_chunk(chunk)
        offset = int(state.get("offset", offset))
        if state.get("status") == "exited":
            worker_rc = int(state.get("rc") if state.get("rc") is not None else 1)
            if worker_rc != 0:
                raise RuntimeError(f"Remote Colab worker failed with exit code {worker_rc}")
            return worker_rc
        time.sleep(poll_interval_s)


def exec_remote_worker(session_name: str, worker_argv: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        launcher = Path(tmp) / "launch_detached.py"
        launcher.write_text(
            "import json, os, subprocess, sys\n"
            "for f in ('/content/worker.log', '/content/worker.rc', '/content/worker.pid'):\n"
            "    if os.path.exists(f): os.remove(f)\n"
            "runner_code = (\n"
            "    'import subprocess, sys\\n'\n"
            f"    'argv = {json.dumps(worker_argv)}\\n'\n"
            "    'with open(\"/content/worker.log\", \"w\", buffering=1) as lf:\\n'\n"
            "    '    rc = subprocess.call([sys.executable, \"-u\", \"-m\", \"qwen_colab.remote_worker\", *argv], cwd=\"/content\", stdout=lf, stderr=subprocess.STDOUT)\\n'\n"
            "    'with open(\"/content/worker.rc\", \"w\") as rf:\\n'\n"
            "    '    rf.write(str(rc))\\n'\n"
            ")\n"
            "open('/content/_bg_runner.py', 'w').write(runner_code)\n"
            "p = subprocess.Popen([sys.executable, '-u', '/content/_bg_runner.py'], cwd='/content', start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "open('/content/worker.pid', 'w').write(str(p.pid))\n"
            "print('OK: launched detached worker pid', p.pid)\n",
            encoding="utf-8",
        )
        run_colab_cli(["exec", "-s", session_name, "--timeout", "60", "-f", str(launcher)])

        probe_script = Path(tmp) / "probe.py"

        def probe_fn(offset: int) -> tuple[int, str]:
            probe_script.write_text(
                "import json, os\n"
                f"off = {offset}\n"
                "chunk = ''\n"
                "if os.path.exists('/content/worker.log'):\n"
                "    with open('/content/worker.log', 'rb') as f:\n"
                "        f.seek(off)\n"
                "        data = f.read(262144)\n"
                "        off += len(data)\n"
                "        chunk = data.decode('utf-8', errors='replace')\n"
                "status = 'running'\n"
                "rc = None\n"
                "if os.path.exists('/content/worker.rc'):\n"
                "    txt = open('/content/worker.rc').read().strip()\n"
                "    if txt:\n"
                "        status = 'exited'\n"
                "        rc = int(txt)\n"
                "elif os.path.exists('/content/worker.pid'):\n"
                "    pid = int(open('/content/worker.pid').read().strip())\n"
                "    try:\n"
                "        os.kill(pid, 0)\n"
                "    except OSError:\n"
                "        status = 'exited'\n"
                "        rc = 1\n"
                "print(json.dumps({'offset': off, 'chunk': chunk, 'status': status, 'rc': rc}))\n",
                encoding="utf-8",
            )
            res = run_colab_cli(["exec", "-s", session_name, "--timeout", "30", "-f", str(probe_script)], check=False, capture=True)
            return res.returncode, (res.stdout or "") + "\n" + (res.stderr or "")

        poll_remote_worker_loop(
            probe_fn=probe_fn,
            on_chunk=lambda s: print(s, end="", flush=True),
            poll_interval_s=5.0,
        )


def download_and_extract_results(session_name: str, remote_tar: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local_tar = Path(tmp) / "job_out.tar.gz"
        run_colab_with_retry(["download", "-s", session_name, remote_tar, str(local_tar)])
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(out_dir, filter="data")
    print(f"[runner] Extracted Colab outputs to: {out_dir}", flush=True)


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Uncensored Qwen-Image-2.1 100% on Google Colab")
    p.add_argument("--gpu", default="L4", help="Preferred Colab GPU (default: L4 for lowest CU/job)")
    p.add_argument("--session", default="", help="Session name (auto-generated if empty; reuse with --reuse-session)")
    p.add_argument("--reuse-session", action="store_true", help="Attach to an already running session name")
    p.add_argument("--keep-session", action="store_true", help="Do NOT run `colab stop` on exit (warning: burns CU while idle)")

    sub = p.add_subparsers(dest="mode", required=True)

    sp_p = sub.add_parser("prompt", help="Generate/edit an image on Colab from a prompt")
    sp_p.add_argument("prompt", help="Text prompt")
    sp_p.add_argument("--ref", action="append", default=[], help="Optional local reference image path(s) (up to 8)")
    sp_p.add_argument("--width", type=int, default=1024)
    sp_p.add_argument("--height", type=int, default=1024)
    sp_p.add_argument("--steps", type=int, default=8)
    sp_p.add_argument("--seed", type=int, default=42)
    sp_p.add_argument("--out-dir", default="./outputs/single")

    sp_n = sub.add_parser("novel", help="Feed a novel .txt to Colab: Uncensored LLM storyboard + Face-locked Qwen-Image-2.1")
    sp_n.add_argument("novel_file", help="Path to novel .txt file")
    sp_n.add_argument("--title", default="")
    sp_n.add_argument("--style", default="")
    sp_n.add_argument("--scenes-per-chapter", type=int, default=1)
    sp_n.add_argument("--width", type=int, default=1024)
    sp_n.add_argument("--height", type=int, default=1024)
    sp_n.add_argument("--steps", type=int, default=8)
    sp_n.add_argument("--seed", type=int, default=42)
    sp_n.add_argument("--out-dir", default="./outputs/novel")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_cli().parse_args(argv)
    session_name = args.session or f"qwenimg-{int(time.time()) % 100000}"
    out_dir = Path(args.out_dir).resolve()

    print("=== Quota Before Run ===", flush=True)
    print(get_usage_summary(), flush=True)
    t_start = time.time()

    created = False
    endpoint = ""
    try:
        if not args.reuse_session:
            _, endpoint = provision_session(session_name, args.gpu)
            created = True
        else:
            st = run_colab_cli(["status", "-s", session_name], check=False, capture=True)
            endpoint = parse_endpoint_from_status(st.stdout or "")

        extra_files: dict[str, Path] = {}
        remote_tar = "/content/job_out.tar.gz"
        remote_out = "/content/job_out"

        if args.mode == "prompt":
            remote_refs: list[str] = []
            for idx, rpath in enumerate(args.ref[:8], start=1):
                lp = Path(rpath).resolve()
                rel = f"job_inputs/ref_{idx}_{lp.name}"
                extra_files[rel] = lp
                remote_refs.append(f"/content/{rel}")

            upload_bundle_to_colab(session_name, extra_files)
            worker_argv = [
                "prompt",
                "--prompt",
                args.prompt,
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--steps",
                str(args.steps),
                "--seed",
                str(args.seed),
                "--out-dir",
                remote_out,
                "--tar-out",
                remote_tar,
            ]
            for rref in remote_refs:
                worker_argv.extend(["--ref-image", rref])
            if args.keep_session:
                worker_argv.append("--keep-comfy")
        else:
            novel_lp = Path(args.novel_file).resolve()
            extra_files["job_inputs/novel.txt"] = novel_lp
            upload_bundle_to_colab(session_name, extra_files)
            worker_argv = [
                "novel",
                "--novel-file",
                "/content/job_inputs/novel.txt",
                "--title",
                args.title or novel_lp.stem,
                "--style",
                args.style,
                "--scenes-per-chapter",
                str(args.scenes_per_chapter),
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--steps",
                str(args.steps),
                "--seed",
                str(args.seed),
                "--out-dir",
                remote_out,
                "--tar-out",
                remote_tar,
            ]
            if args.keep_session:
                worker_argv.append("--keep-comfy")

        exec_remote_worker(session_name, worker_argv)
        download_and_extract_results(session_name, remote_tar, out_dir)
    finally:
        if should_stop_session(keep_session=args.keep_session):
            print(f"[runner] Stopping Colab session '{session_name}' immediately to prevent idle CU burn...", flush=True)
            res = run_colab_cli(["stop", "-s", session_name], check=False, capture=True)
            if res.returncode != 0 and endpoint:
                run_colab_cli(["stop", "-s", endpoint], check=False)
        print(f"=== Run Finished in {time.time() - t_start:.1f}s | Quota After Run ===", flush=True)
        print(get_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
