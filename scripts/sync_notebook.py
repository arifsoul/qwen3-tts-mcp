#!/usr/bin/env python3
"""
Keep `qwen3-tts-mcp/colab_launcher.ipynb` synced to `Colab Notebooks/tts-runtime.ipynb`.

Why file-copy + watcher instead of symlink:
Google Drive FUSE does not expose POSIX symlinks reliably to the Google Colab web UI,
so keeping a real copy synced via SHA-256 comparison guarantees Colab always opens
the latest notebook cleanly.

Usage:
  python3 scripts/sync_notebook.py --once          # Sync immediately once
  python3 scripts/sync_notebook.py --watch         # Continuously watch & auto-sync
  python3 scripts/sync_notebook.py --status        # Print sync status & SHA-256 hashes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "colab_launcher.ipynb"
DEFAULT_TARGET = Path("/content/drive/MyDrive/Colab Notebooks/tts-runtime.ipynb")
PID_FILE = PROJECT_ROOT / "data" / "logs" / "sync_notebook.pid"


def sha256_file(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_once(source: Path, target: Path, quiet: bool = False) -> bool:
    """
    Copy `source` -> `target` if content differs.
    Returns True if target was updated, False if already in sync.
    """
    if not source.exists():
        raise FileNotFoundError(f"Source notebook not found: {source}")

    # Validate source is valid JSON before overwriting target (prevents half-written saves)
    raw_bytes = source.read_bytes()
    try:
        json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Source notebook is not valid JSON (skipping sync): {exc}") from exc

    src_hash = hashlib.sha256(raw_bytes).hexdigest()
    dst_hash = sha256_file(target)

    if src_hash == dst_hash:
        if not quiet:
            print(f"[sync] Already in sync (sha256={src_hash[:12]}).")
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    # Write directly in-place via binary open to preserve Google Drive file ID!
    # (Using os.replace on Drive FUSE can create a new Drive file ID and break open tabs/links.)
    with open(target, "wb") as fh:
        fh.write(raw_bytes)
        fh.flush()
        os.fsync(fh.fileno())

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if not quiet:
        print(
            f"[sync] {ts} | Synced {source.name} -> {target} "
            f"({len(raw_bytes)} bytes, sha256={src_hash[:12]})",
            flush=True,
        )
    return True


def watch_loop(source: Path, target: Path, interval: float = 2.0) -> int:
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")

    stop = False

    def _handle_stop(*_args: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    print(
        f"[sync] Watching {source} -> {target} every {interval:.1f}s (pid={os.getpid()})...",
        flush=True,
    )

    last_mtime_ns: Optional[int] = None
    last_size: Optional[int] = None

    # Initial sync immediately
    try:
        sync_once(source, target)
        st = source.stat()
        last_mtime_ns = st.st_mtime_ns
        last_size = st.st_size
    except Exception as exc:
        print(f"[sync] Initial sync warning: {exc}", file=sys.stderr, flush=True)

    while not stop:
        time.sleep(interval)
        try:
            if not source.exists():
                continue
            st = source.stat()
            if st.st_mtime_ns != last_mtime_ns or st.st_size != last_size or not target.exists():
                sync_once(source, target)
                last_mtime_ns = st.st_mtime_ns
                last_size = st.st_size
        except Exception as exc:
            print(f"[sync] Sync check warning: {exc}", file=sys.stderr, flush=True)

    try:
        if PID_FILE.exists() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_FILE.unlink()
    except OSError:
        pass
    print("[sync] Watcher stopped.", flush=True)
    return 0


def print_status(source: Path, target: Path) -> int:
    src_hash = sha256_file(source)
    dst_hash = sha256_file(target)
    watcher_pid: Optional[int] = None
    watcher_alive = False
    if PID_FILE.exists():
        try:
            watcher_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            os.kill(watcher_pid, 0)
            watcher_alive = True
        except Exception:
            watcher_alive = False

    payload = {
        "source": str(source),
        "target": str(target),
        "source_sha256": src_hash,
        "target_sha256": dst_hash,
        "in_sync": bool(src_hash and src_hash == dst_hash),
        "watcher_pid": watcher_pid,
        "watcher_running": watcher_alive,
    }
    print(json.dumps(payload, indent=2))
    return 0 if payload["in_sync"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync qwen3-tts-mcp/colab_launcher.ipynb -> Colab Notebooks/tts-runtime.ipynb."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--interval", type=float, default=2.0, help="Polling interval in seconds for --watch.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Run a single sync and exit.")
    mode.add_argument("--watch", action="store_true", help="Continuously watch and auto-sync changes.")
    mode.add_argument("--status", action="store_true", help="Check whether source and target are in sync.")
    args = parser.parse_args()

    if args.status:
        return print_status(args.source, args.target)
    if args.watch:
        return watch_loop(args.source, args.target, interval=args.interval)
    sync_once(args.source, args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
