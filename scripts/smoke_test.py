#!/usr/bin/env python3
"""End-to-end live smoke test against a running Qwen3-TTS server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_connection() -> dict:
    conn_file = PROJECT_ROOT / "data" / "secrets" / "runtime_connection.json"
    if conn_file.exists():
        return json.loads(conn_file.read_text(encoding="utf-8"))
    return {}


def main() -> int:
    conn = load_connection()
    default_url = os.getenv("TTS_BASE_URL") or conn.get("api_url") or "http://127.0.0.1:8000"
    default_key = os.getenv("TTS_API_KEY") or conn.get("api_key") or ""
    parser = argparse.ArgumentParser(description="Smoke-test Qwen3-TTS API endpoints.")
    parser.add_argument("--url", default=default_url)
    parser.add_argument("--api-key", default=default_key)
    parser.add_argument("--ref-audio", default=None, help="Optional reference WAV/MP3 path to test voice cloning.")
    parser.add_argument("--ref-text", default=None, help="Optional transcript for --ref-audio.")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "tmp" / "smoke_outputs"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_headers = {"ngrok-skip-browser-warning": "true"}
    headers = {**base_headers, "Authorization": f"Bearer {args.api_key}"} if args.api_key else dict(base_headers)

    print(f"[smoke] Target URL: {args.url}")
    with httpx.Client(base_url=args.url.rstrip("/"), headers=base_headers, timeout=180.0) as client:
        # 1. Health
        r = client.get("/health")
        r.raise_for_status()
        print("[1/5] /health OK:", json.dumps(r.json(), indent=2))

        # 2. Models
        r = client.get("/v1/models", headers=headers)
        r.raise_for_status()
        print("[2/5] /v1/models OK:", [m["id"] for m in r.json()["models"]])

        # 3. Indonesian TTS
        r = client.post(
            "/v1/tts/custom-voice",
            headers=headers,
            json={
                "text": "Halo, selamat pagi. Ini adalah pengujian sistem teks ke suara bahasa Indonesia.",
                "language": "id",
                "response_format": "wav",
            },
        )
        r.raise_for_status()
        id_wav = out_dir / "test_indonesian.wav"
        id_wav.write_bytes(r.content)
        print(
            f"[3/5] Indonesian TTS OK -> {id_wav} ({len(r.content)} bytes, "
            f"model={r.headers.get('X-TTS-Model')}, latency={r.headers.get('X-TTS-Latency-Ms')}ms)"
        )

        # 4. Multilingual CustomVoice + Style Instruct
        r = client.post(
            "/v1/tts/custom-voice",
            headers=headers,
            json={
                "text": "Hello! Your production Qwen3 TTS API is running smoothly.",
                "speaker": "Ryan",
                "language": "English",
                "instruct": "Speak clearly and warmly.",
                "response_format": "mp3",
            },
        )
        r.raise_for_status()
        en_mp3 = out_dir / "test_custom_en.mp3"
        en_mp3.write_bytes(r.content)
        print(
            f"[4/5] CustomVoice TTS OK -> {en_mp3} ({len(r.content)} bytes, "
            f"model={r.headers.get('X-TTS-Model')}, latency={r.headers.get('X-TTS-Latency-Ms')}ms)"
        )

        # 5. Voice Clone (uses --ref-audio if given, otherwise reuses generated id_wav)
        ref_path = Path(args.ref_audio) if args.ref_audio else id_wav
        ref_text = (
            args.ref_text
            if args.ref_audio
            else "Halo, selamat pagi. Ini adalah pengujian sistem teks ke suara bahasa Indonesia."
        )
        with open(ref_path, "rb") as fh:
            r = client.post(
                "/v1/voices",
                headers=headers,
                data={
                    "name": "smoke_test_voice",
                    "language": "Auto",
                    "ref_text": ref_text or "",
                },
                files={"ref_audio": (ref_path.name, fh, "audio/wav")},
            )
        r.raise_for_status()
        voice = r.json()
        voice_id = voice["voice_id"]

        r = client.post(
            "/v1/tts/voice-clone",
            headers=headers,
            json={
                "text": "Ini adalah suara hasil kloning menggunakan profil suara yang tersimpan.",
                "voice_id": voice_id,
                "language": "Auto",
                "response_format": "wav",
            },
        )
        r.raise_for_status()
        clone_wav = out_dir / "test_voice_clone.wav"
        clone_wav.write_bytes(r.content)
        print(
            f"[5/5] Voice Clone OK -> {clone_wav} ({len(r.content)} bytes, "
            f"voice_id={voice_id}, latency={r.headers.get('X-TTS-Latency-Ms')}ms)"
        )

        # Cleanup temporary smoke voice
        client.delete(f"/v1/voices/{voice_id}", headers=headers)

    print("\nAll smoke tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
