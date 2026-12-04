#!/usr/bin/env python3
"""
Production Colab Launcher for Qwen3-TTS Runtime.

Starts the FastAPI/Uvicorn TTS server, ensures persistent API keys exist,
opens a public HTTPS tunnel (Cloudflare Quick Tunnel, Cloudflare Named Tunnel,
or ngrok), verifies /health, writes runtime_connection.json, and prints
ready-to-use API_URL + API_KEY + cURL/Python snippets.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.security.auth import APIKeyStore, _write_secure_json

TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
NGROK_HEADERS = {"ngrok-skip-browser-warning": "true"}


def _pid_matches(pid: int, keywords: tuple[str, ...]) -> bool:
    try:
        cmdline_path = Path(f"/proc/{pid}/cmdline")
        if not cmdline_path.exists():
            return False
        cmdline = cmdline_path.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore").lower()
        return any(kw in cmdline for kw in keywords)
    except Exception:
        return False


def _stop_pid(pid: int, keywords: tuple[str, ...], timeout: float = 10.0) -> bool:
    if not pid or pid == os.getpid() or not _pid_matches(pid, keywords):
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.25)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return True


def stop_previous_processes(conn_file: Path, tunnel_provider: str) -> None:
    """Cleanly stop any previous managed server/tunnel processes before relaunching."""
    stopped_any = False
    if conn_file.exists():
        try:
            prev = json.loads(conn_file.read_text(encoding="utf-8"))
            prev_tunnel_pid = prev.get("tunnel_pid")
            prev_server_pid = prev.get("server_pid")
            if isinstance(prev_tunnel_pid, int) and _stop_pid(prev_tunnel_pid, ("ngrok", "cloudflared")):
                print(f"[launcher] Stopped previous tunnel process (pid={prev_tunnel_pid}).")
                stopped_any = True
            if isinstance(prev_server_pid, int) and _stop_pid(prev_server_pid, ("uvicorn", "app.main:app")):
                print(f"[launcher] Stopped previous FastAPI server process (pid={prev_server_pid}).")
                stopped_any = True
        except Exception:
            pass

    # Also clean up any orphaned ngrok agent so ngrok free tier never hits ERR_NGROK_108
    if tunnel_provider == "ngrok" and Path("/proc").exists():
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == os.getpid():
                continue
            if _pid_matches(pid, ("ngrok",)) and _pid_matches(pid, ("http", "start")):
                if _stop_pid(pid, ("ngrok",), timeout=5.0):
                    print(f"[launcher] Stopped orphaned ngrok agent (pid={pid}).")
                    stopped_any = True

    if stopped_any:
        time.sleep(1.0)


def ensure_ngrok_binary() -> str:
    # Prefer the native ngrok binary managed by pyngrok over pyngrok's /usr/local/bin/ngrok python shim
    try:
        from pyngrok import conf, installer

        cfg = conf.get_default()
        ngrok_path = cfg.ngrok_path
        if not os.path.exists(ngrok_path):
            print("[launcher] Installing ngrok binary via pyngrok...")
            installer.install_ngrok(ngrok_path)
        if os.path.exists(ngrok_path):
            return str(ngrok_path)
    except Exception:
        pass

    existing = shutil.which("ngrok")
    if existing:
        return existing
    raise RuntimeError("ngrok binary tidak ditemukan. Install pyngrok atau binary ngrok terlebih dahulu.")


def ensure_cloudflared() -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    target = Path("/usr/local/bin/cloudflared")
    if not os.access(target.parent, os.W_OK):
        target = PROJECT_ROOT / "data" / "bin" / "cloudflared"
        target.parent.mkdir(parents=True, exist_ok=True)

    print("[launcher] Downloading cloudflared binary...")
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        resp = client.get(url)
        resp.raise_for_status()
        target.write_bytes(resp.content)
    target.chmod(0o755)
    return str(target)


def wait_for_health(base_url: str, timeout: float = 300.0) -> dict:
    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{base_url.rstrip('/')}/health", timeout=5.0)
            if resp.status_code == 200:
                return resp.json()
            last_err = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"Server did not become healthy at {base_url}/health within {timeout}s ({last_err}).")


def start_cloudflared_quick(
    port: int,
    log_path: Path,
    daemon: bool = False,
    timeout: float = 45.0,
) -> tuple[subprocess.Popen, str]:
    cf_bin = ensure_cloudflared()
    cmd = [
        cf_bin,
        "tunnel",
        "--url",
        f"http://127.0.0.1:{port}",
        "--no-autoupdate",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=daemon,
    )
    log_fh.close()

    deadline = time.time() + timeout
    while time.time() < deadline:
        if log_path.exists():
            content = log_path.read_text(encoding="utf-8", errors="ignore")
            match = TRYCLOUDFLARE_RE.search(content)
            if match:
                return proc, match.group(0)
        if proc.poll() is not None:
            snippet = log_path.read_text(encoding="utf-8", errors="ignore")[-800:] if log_path.exists() else ""
            raise RuntimeError(f"cloudflared exited unexpectedly (code={proc.returncode}). Log:\n{snippet}")
        time.sleep(0.5)

    proc.terminate()
    raise RuntimeError(
        "Timed out waiting for Cloudflare Quick Tunnel URL. Check internet connectivity or try --tunnel ngrok."
    )


def start_cloudflared_named(token: str, daemon: bool = False) -> subprocess.Popen:
    cf_bin = ensure_cloudflared()
    cmd = [cf_bin, "tunnel", "--no-autoupdate", "run", "--token", token]
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=daemon,
    )


def _extract_ngrok_log_error(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    errors: list[str] = []
    for raw in lines[-40:]:
        raw = raw.strip()
        if not raw:
            continue
        try:
            item = json.loads(raw)
            lvl = str(item.get("lvl", "")).lower()
            err = item.get("err") or item.get("error")
            msg = item.get("msg", "")
            if lvl in {"eror", "error", "crit"} or err:
                errors.append(f"{msg}: {err}" if err else str(msg))
        except Exception:
            if "err" in raw.lower() or "error" in raw.lower():
                errors.append(raw)
    if errors:
        return "\n".join(errors[-5:])
    return "\n".join(lines[-10:])


def start_ngrok(
    port: int,
    authtoken: Optional[str],
    domain: Optional[str],
    log_path: Path,
    daemon: bool = False,
    timeout: float = 30.0,
) -> tuple[subprocess.Popen, str]:
    ngrok_bin = ensure_ngrok_binary()
    token = (authtoken or "").strip()

    if token:
        cfg_res = subprocess.run(
            [ngrok_bin, "config", "add-authtoken", token],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if cfg_res.returncode != 0:
            raise RuntimeError(f"Failed to configure ngrok authtoken: {cfg_res.stderr.strip()}")
    else:
        default_cfg = Path.home() / ".config" / "ngrok" / "ngrok.yml"
        has_saved_token = default_cfg.exists() and "authtoken:" in default_cfg.read_text(encoding="utf-8", errors="ignore")
        if not has_saved_token:
            raise RuntimeError(
                "NGROK_AUTHTOKEN belum diisi! Dapatkan authtoken gratis di "
                "https://dashboard.ngrok.com/get-started/your-authtoken dan simpan di Colab Secrets."
            )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    cmd = [
        ngrok_bin,
        "http",
        f"http://127.0.0.1:{port}",
        "--log",
        str(log_path),
        "--log-format",
        "json",
        "--log-level",
        "info",
    ]
    if domain and domain.strip():
        clean_domain = domain.strip()
        if not clean_domain.startswith(("http://", "https://")):
            clean_domain = f"https://{clean_domain}"
        cmd.extend(["--url", clean_domain])

    env = os.environ.copy()
    if token:
        env["NGROK_AUTHTOKEN"] = token

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=daemon,
    )

    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            detail = _extract_ngrok_log_error(log_path)
            raise RuntimeError(
                f"ngrok berhenti sebelum tunnel aktif (exit code {proc.returncode}).\n"
                f"Detail log ({log_path}):\n{detail}"
            )
        try:
            resp = httpx.get("http://127.0.0.1:4040/api/tunnels", timeout=2.0)
            if resp.status_code == 200:
                tunnels = resp.json().get("tunnels", [])
                https_urls = [
                    str(t.get("public_url"))
                    for t in tunnels
                    if str(t.get("public_url", "")).startswith("https://")
                ]
                if https_urls:
                    return proc, https_urls[0].rstrip("/")
                if tunnels and tunnels[0].get("public_url"):
                    url = str(tunnels[0]["public_url"]).replace("http://", "https://", 1).rstrip("/")
                    return proc, url
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)

    detail = _extract_ngrok_log_error(log_path)
    proc.terminate()
    raise RuntimeError(
        f"Timed out waiting for ngrok tunnel URL after {timeout}s ({last_err}).\n"
        f"Detail log ({log_path}):\n{detail}"
    )


def print_banner(
    api_url: str,
    local_url: str,
    api_key: str,
    admin_key: str,
    health: dict,
    conn_file: Path,
) -> None:
    line = "=" * 78
    print(f"\n{line}")
    print("  QWEN3-TTS PRODUCTION API IS LIVE!")
    print(line)
    print(f"  PUBLIC API URL : {api_url}")
    print(f"  LOCAL API URL  : {local_url}")
    print(f"  SWAGGER DOCS   : {api_url}/docs")
    print(f"  API KEY        : {api_key}")
    print(f"  ADMIN API KEY  : {admin_key}")
    print(f"  DEVICE / GPU   : {health.get('device')} ({health.get('gpu_name') or 'CPU'})")
    print(f"  LOADED MODELS  : {', '.join(health.get('loaded_models', [])) or 'lazy-on-demand'}")
    print(f"  CREDENTIALS    : {conn_file}")
    print(line)
    print("\n--- Quick Test: Bahasa Indonesia (alkhrzmy/qwen3-tts-0.6b-indonesian) ---")
    print(
        f"""curl -X POST "{api_url}/v1/tts/custom-voice" \\
  -H "Authorization: Bearer {api_key}" \\
  -H "Content-Type: application/json" \\
  -d '{{"text":"Selamat pagi! Ini adalah server produksi Qwen3 TTS Bahasa Indonesia dari Colab.","language":"id","response_format":"wav"}}' \\
  --output test_id.wav"""
    )
    print("\n--- Quick Test: Multilingual CustomVoice + Style (Qwen3-TTS-12Hz-1.7B-CustomVoice) ---")
    print(
        f"""curl -X POST "{api_url}/v1/tts/custom-voice" \\
  -H "Authorization: Bearer {api_key}" \\
  -H "Content-Type: application/json" \\
  -d '{{"text":"Welcome to our production voice API!","speaker":"Ryan","language":"English","instruct":"Speak warmly and enthusiastically.","response_format":"mp3"}}' \\
  --output test_en.mp3"""
    )
    print("\n--- Quick Test: Voice Cloning (Upload Reference Audio) ---")
    print(
        f"""curl -X POST "{api_url}/v1/tts/voice-clone/upload" \\
  -H "Authorization: Bearer {api_key}" \\
  -F "text=Halo, ini suara hasil voice cloning yang siap produksi." \\
  -F "language=Auto" \\
  -F "ref_text=Transkrip audio referensi di sini" \\
  -F "ref_audio=@sample_voice.wav" \\
  --output test_clone.wav"""
    )
    print(f"\n{line}\n", flush=True)


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Launch Qwen3-TTS production API server and expose a public HTTPS URL from Colab."
    )
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument(
        "--tunnel",
        choices=["cloudflared", "cloudflared-named", "ngrok", "none"],
        default=settings.tunnel_provider,
    )
    parser.add_argument(
        "--public-url",
        default=None,
        help="Optional custom domain URL (used for display when tunnel=cloudflared-named).",
    )
    parser.add_argument(
        "--preload",
        default=None,
        help="Override TTS_PRELOAD_MODELS (e.g. 'none', 'indonesian', 'indonesian,custom_voice', 'all').",
    )
    parser.add_argument(
        "--backend",
        choices=["qwen", "mock"],
        default=None,
        help="Override TTS_ENGINE_BACKEND ('qwen' for production, 'mock' for dry-run).",
    )
    parser.add_argument(
        "--rotate-key",
        action="store_true",
        help="Generate a brand-new client API key before starting.",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Exit launcher after printing credentials while leaving server + tunnel running (useful in Colab cells).",
    )
    args = parser.parse_args()

    # 0. Keep Colab Notebooks/tts-runtime.ipynb in sync only when source is newer
    try:
        from scripts.sync_notebook import DEFAULT_SOURCE, DEFAULT_TARGET, sync_once

        if DEFAULT_SOURCE.exists() and DEFAULT_TARGET.parent.exists():
            if not DEFAULT_TARGET.exists() or DEFAULT_SOURCE.stat().st_mtime > DEFAULT_TARGET.stat().st_mtime:
                sync_once(DEFAULT_SOURCE, DEFAULT_TARGET, quiet=True)
    except Exception:
        pass

    conn_file = settings.resolved_secrets_dir / "runtime_connection.json"
    stop_previous_processes(conn_file, tunnel_provider=args.tunnel)

    # 1. Bootstrap or rotate API keys
    key_store = APIKeyStore(
        secrets_dir=settings.resolved_secrets_dir,
        env_client_key=settings.api_key,
        env_admin_key=settings.admin_api_key,
    )
    creds = key_store.ensure_bootstrap_keys()
    if args.rotate_key:
        _, new_raw = key_store.create_key(name="colab-rotated-client", role="client")
        creds["api_key"] = new_raw
        _write_secure_json(key_store.bootstrap_file, creds)

    api_key = creds.get("api_key") or settings.api_key or "<use-your-configured-TTS_API_KEY>"
    admin_key = creds.get("admin_api_key") or settings.admin_api_key or "<use-your-configured-TTS_ADMIN_API_KEY>"

    # 2. Launch Uvicorn server subprocess
    settings.ensure_directories()
    settings.apply_hf_env()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["HF_HOME"] = str(settings.hf_home)
    env["HF_HUB_CACHE"] = str(settings.hf_home / "hub")
    if args.preload is not None:
        env["TTS_PRELOAD_MODELS"] = args.preload
    if args.backend is not None:
        env["TTS_ENGINE_BACKEND"] = args.backend

    logs_dir = settings.data_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    server_log_path = logs_dir / "uvicorn.log"

    uvicorn_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--workers",
        "1",
        "--proxy-headers",
        "--forwarded-allow-ips",
        "*",
    ]
    print(f"[launcher] Starting FastAPI server on {args.host}:{args.port} (logs: {server_log_path})...")
    log_fh = open(server_log_path, "a", encoding="utf-8")
    server_proc = subprocess.Popen(
        uvicorn_cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=args.daemon,
    )
    log_fh.close()

    local_url = f"http://127.0.0.1:{args.port}"
    tunnel_proc: Optional[subprocess.Popen] = None

    def _cleanup(*_unused: object) -> None:
        if tunnel_proc and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        if server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()

    try:
        print("[launcher] Waiting for server startup & configured model preload (may take 1-3 min on first download)...")
        health = wait_for_health(local_url, timeout=600.0)

        # 3. Start tunnel
        public_url = local_url
        if args.tunnel == "cloudflared":
            print("[launcher] Opening Cloudflare Quick Tunnel...")
            tunnel_proc, public_url = start_cloudflared_quick(
                args.port,
                log_path=logs_dir / "cloudflared.log",
                daemon=args.daemon,
            )
        elif args.tunnel == "cloudflared-named":
            token = settings.cloudflared_token or os.getenv("CLOUDFLARED_TOKEN")
            if not token:
                raise RuntimeError("CLOUDFLARED_TOKEN is required for --tunnel cloudflared-named.")
            print("[launcher] Opening Cloudflare Named Tunnel (permanent domain)...")
            tunnel_proc = start_cloudflared_named(token, daemon=args.daemon)
            public_url = (
                args.public_url
                or settings.public_url
                or os.getenv("TTS_PUBLIC_URL")
                or "https://<your-cloudflare-tunnel-domain>"
            ).rstrip("/")
        elif args.tunnel == "ngrok":
            print("[launcher] Opening ngrok tunnel...")
            tunnel_proc, public_url = start_ngrok(
                args.port,
                authtoken=settings.ngrok_authtoken or os.getenv("NGROK_AUTHTOKEN"),
                domain=settings.ngrok_domain or os.getenv("NGROK_DOMAIN"),
                log_path=logs_dir / "ngrok.log",
                daemon=args.daemon,
            )

        # Verify public URL reachability if HTTPS tunnel started
        if public_url.startswith("https://") and "<your-" not in public_url:
            public_ok = False
            last_public_err = ""
            for _ in range(15):
                if tunnel_proc and tunnel_proc.poll() is not None:
                    raise RuntimeError(f"Tunnel process exited unexpectedly (code={tunnel_proc.returncode}).")
                try:
                    r = httpx.get(f"{public_url}/health", headers=NGROK_HEADERS, timeout=5.0)
                    if r.status_code == 200:
                        public_ok = True
                        break
                    last_public_err = f"HTTP {r.status_code}"
                except Exception as exc:
                    last_public_err = str(exc)
                time.sleep(1.5)
            if not public_ok:
                raise RuntimeError(
                    f"Public tunnel URL {public_url}/health tidak bisa diakses ({last_public_err})."
                )

        conn_payload = {
            "api_url": public_url,
            "local_url": local_url,
            "docs_url": f"{public_url}/docs",
            "api_key": api_key,
            "admin_api_key": admin_key,
            "tunnel_provider": args.tunnel,
            "server_pid": server_proc.pid,
            "tunnel_pid": tunnel_proc.pid if tunnel_proc else None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "health": health,
        }
        _write_secure_json(conn_file, conn_payload)

        # Also emit ready-to-paste MCP client config pointing to this BASE_URL + API_KEY
        mcp_config_file = settings.resolved_secrets_dir / "mcp_client_config.json"
        mcp_payload = {
            "mcpServers": {
                "qwen3-tts": {
                    "command": "python",
                    "args": [str(PROJECT_ROOT / "mcp_server" / "server.py")],
                    "env": {
                        "TTS_BASE_URL": public_url,
                        "TTS_API_KEY": api_key,
                    },
                }
            }
        }
        _write_secure_json(mcp_config_file, mcp_payload)

        print_banner(public_url, local_url, api_key, admin_key, health, conn_file)
        print(f"  MCP CONFIG     : {mcp_config_file}\n", flush=True)

        if args.daemon:
            print("[launcher] Running in daemon mode. Server and tunnel stay alive in background.")
            return 0

        signal.signal(signal.SIGINT, lambda *_: (_cleanup(), sys.exit(0)))
        signal.signal(signal.SIGTERM, lambda *_: (_cleanup(), sys.exit(0)))

        print("[launcher] Press Ctrl+C to stop the server and tunnel.")
        while server_proc.poll() is None:
            time.sleep(2.0)
        return server_proc.returncode or 0

    except Exception as exc:
        print(f"[launcher] ERROR: {exc}", file=sys.stderr)
        _cleanup()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
