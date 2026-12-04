#!/usr/bin/env python3
"""
Batch-transcribe stored voice profiles in `data/voices/` using Whisper (`large-v3`)
so every profile has an accurate `ref_text` and runs in ICL mode (`x_vector_only_mode: false`).

Usage:
  python3 scripts/transcribe_voices.py              # Transcribe profiles missing ref_text
  python3 scripts/transcribe_voices.py --force      # Re-transcribe all profiles
  python3 scripts/transcribe_voices.py --model large-v3 --language id
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings
from app.core.transcriber import AudioTranscriber
from app.core.voice_store import VoiceStore


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe stored reference WAVs in data/voices/ with Whisper."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override Whisper model (default: from .env / TTS_WHISPER_MODEL, e.g. large-v3).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language hint override (default: each profile's language).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe even if profile already has ref_text.",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Transcribe only a single voice_id or voice name.",
    )
    args = parser.parse_args()

    settings = Settings()
    settings.ensure_directories()
    settings.apply_hf_env()
    if args.model:
        settings.whisper_model = args.model
    # Keep Whisper loaded across the batch so we only load it once
    settings.whisper_unload_after_use = False

    store = VoiceStore(settings.resolved_voices_dir)
    transcriber = AudioTranscriber(settings)

    profiles = store.list_all()
    if args.voice:
        target = store.get(args.voice)
        if target is None:
            print(f"[error] Voice '{args.voice}' not found.", file=sys.stderr)
            return 1
        profiles = [target]

    to_process = [
        p
        for p in sorted(profiles, key=lambda item: item.name.lower())
        if args.force or not (p.ref_text and p.ref_text.strip())
    ]

    print(
        f"[whisper] Model={settings.whisper_model} | Total profiles={len(profiles)} | "
        f"To transcribe={len(to_process)}"
    )
    if not to_process:
        print("[whisper] All profiles already have ref_text (use --force to re-transcribe).")
        return 0

    t_start = time.perf_counter()
    updated_count = 0
    try:
        for idx, profile in enumerate(to_process, start=1):
            lang_hint = args.language or profile.language
            res = transcriber.transcribe(profile.audio_path, language=lang_hint)
            if not res.text:
                print(
                    f"[{idx}/{len(to_process)}] WARN {profile.name} ({profile.voice_id}): empty transcript"
                )
                continue
            store.update(
                profile.voice_id,
                ref_text=res.text,
                x_vector_only_mode=False,
            )
            updated_count += 1
            print(
                f"[{idx}/{len(to_process)}] OK {profile.name} ({profile.voice_id}) "
                f"[{res.language} {res.language_probability:.2f}, {res.device}, {res.elapsed_ms:.0f}ms]: "
                f"{res.text}"
            )
    finally:
        transcriber.unload()

    total_s = time.perf_counter() - t_start
    print(
        f"\n[whisper] Done! Updated {updated_count}/{len(to_process)} profiles to ICL mode "
        f"(x_vector_only_mode=false) in {total_s:.1f}s."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
