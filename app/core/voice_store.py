"""Persistent cloned voice profile storage with in-memory prompt caching."""

from __future__ import annotations

import json
import logging
import secrets
import shutil
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


@dataclass
class VoiceProfile:
    voice_id: str
    name: str
    description: Optional[str]
    language: str
    ref_text: Optional[str]
    x_vector_only_mode: bool
    duration_seconds: float
    sample_rate: int
    created_at: str
    audio_path: str

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "name": self.name,
            "description": self.description,
            "language": self.language,
            "ref_text": self.ref_text,
            "x_vector_only_mode": self.x_vector_only_mode,
            "duration_seconds": self.duration_seconds,
            "sample_rate": self.sample_rate,
            "created_at": self.created_at,
        }


class VoiceStore:
    """
    Stores normalized reference WAVs + metadata under `<voices_dir>/<voice_id>/`.
    Caches precomputed Qwen3-TTS `VoiceClonePromptItem` objects per `(voice_id, model_id)`
    so repeated synthesis calls skip prompt extraction overhead.
    """

    def __init__(self, voices_dir: Path) -> None:
        self.voices_dir = Path(voices_dir)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._profiles: Dict[str, VoiceProfile] = {}
        self._prompt_cache: Dict[Tuple[str, str], Any] = {}
        self._load_all()

    def _load_all(self) -> None:
        with self._lock:
            self._profiles.clear()
            for entry in sorted(self.voices_dir.iterdir()):
                if not entry.is_dir():
                    continue
                meta_file = entry / "metadata.json"
                wav_file = entry / "reference.wav"
                if not meta_file.exists() or not wav_file.exists():
                    continue
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    meta["audio_path"] = str(wav_file)
                    profile = VoiceProfile(**meta)
                    self._profiles[profile.voice_id] = profile
                except Exception as exc:
                    logger.warning("Skipping corrupt voice profile %s: %s", entry, exc)

    def create(
        self,
        name: str,
        wav: np.ndarray,
        sample_rate: int,
        duration_seconds: float,
        ref_text: Optional[str] = None,
        language: str = "Auto",
        description: Optional[str] = None,
        x_vector_only_mode: Optional[bool] = None,
    ) -> VoiceProfile:
        with self._lock:
            voice_id = f"voice_{secrets.token_hex(6)}"
            voice_dir = self.voices_dir / voice_id
            voice_dir.mkdir(parents=True, exist_ok=True)

            wav_path = voice_dir / "reference.wav"
            sf.write(wav_path, wav, sample_rate, format="WAV", subtype="PCM_16")

            clean_ref_text = ref_text.strip() if ref_text and ref_text.strip() else None
            use_xvec = (
                bool(x_vector_only_mode)
                if x_vector_only_mode is not None
                else (clean_ref_text is None)
            )

            profile = VoiceProfile(
                voice_id=voice_id,
                name=name.strip(),
                description=description.strip() if description else None,
                language=language or "Auto",
                ref_text=clean_ref_text,
                x_vector_only_mode=use_xvec,
                duration_seconds=duration_seconds,
                sample_rate=sample_rate,
                created_at=datetime.now(timezone.utc).isoformat(),
                audio_path=str(wav_path),
            )
            meta_dict = asdict(profile)
            meta_dict.pop("audio_path", None)
            (voice_dir / "metadata.json").write_text(
                json.dumps(meta_dict, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._profiles[voice_id] = profile
            return profile

    def get(self, voice_id: str) -> Optional[VoiceProfile]:
        with self._lock:
            direct = self._profiles.get(voice_id)
            if direct is not None:
                return direct
            low = voice_id.strip().lower()
            for profile in self._profiles.values():
                if profile.name.lower() == low:
                    return profile
            return None

    def has(self, voice_id: str) -> bool:
        return self.get(voice_id) is not None

    def list_all(self) -> List[VoiceProfile]:
        with self._lock:
            return sorted(
                self._profiles.values(),
                key=lambda p: p.created_at,
                reverse=True,
            )

    def update(
        self,
        voice_id: str,
        *,
        ref_text: Optional[str] = None,
        language: Optional[str] = None,
        description: Optional[str] = None,
        x_vector_only_mode: Optional[bool] = None,
    ) -> Optional[VoiceProfile]:
        with self._lock:
            existing = self.get(voice_id)
            if existing is None:
                return None

            new_ref_text = (
                ref_text.strip()
                if (ref_text is not None and ref_text.strip())
                else existing.ref_text
            )
            new_language = (
                language.strip()
                if (language is not None and language.strip())
                else existing.language
            )
            new_description = (
                description.strip()
                if (description is not None and description.strip())
                else existing.description
            )
            if x_vector_only_mode is not None:
                new_xvec = bool(x_vector_only_mode)
            else:
                new_xvec = new_ref_text is None

            updated = VoiceProfile(
                voice_id=existing.voice_id,
                name=existing.name,
                description=new_description,
                language=new_language,
                ref_text=new_ref_text,
                x_vector_only_mode=new_xvec,
                duration_seconds=existing.duration_seconds,
                sample_rate=existing.sample_rate,
                created_at=existing.created_at,
                audio_path=existing.audio_path,
            )
            meta_dict = asdict(updated)
            meta_dict.pop("audio_path", None)
            voice_dir = self.voices_dir / existing.voice_id
            (voice_dir / "metadata.json").write_text(
                json.dumps(meta_dict, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._profiles[existing.voice_id] = updated
            self._invalidate_prompt_cache(existing.voice_id)
            return updated

    def delete(self, voice_id: str) -> bool:
        with self._lock:
            profile = self._profiles.pop(voice_id, None)
            if profile is None:
                return False
            self._invalidate_prompt_cache(voice_id)
            voice_dir = self.voices_dir / voice_id
            if voice_dir.exists():
                shutil.rmtree(voice_dir, ignore_errors=True)
            return True

    def get_cached_prompt(self, voice_id: str, model_id: str) -> Optional[Any]:
        with self._lock:
            return self._prompt_cache.get((voice_id, model_id))

    def set_cached_prompt(self, voice_id: str, model_id: str, prompt: Any) -> None:
        with self._lock:
            self._prompt_cache[(voice_id, model_id)] = prompt

    def _invalidate_prompt_cache(self, voice_id: str) -> None:
        stale = [k for k in self._prompt_cache if k[0] == voice_id]
        for k in stale:
            self._prompt_cache.pop(k, None)

    def clear_prompt_cache(self) -> None:
        with self._lock:
            self._prompt_cache.clear()
