"""Automatic reference-audio transcription via Whisper (`faster-whisper`) for ICL voice cloning."""

from __future__ import annotations

import ctypes
import gc
import glob
import logging
import site
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import anyio
import librosa
import numpy as np
import soundfile as sf
import torch

from app.config import Settings

logger = logging.getLogger(__name__)

WHISPER_LANGUAGE_MAP = {
    "id": "id",
    "id-id": "id",
    "id_id": "id",
    "ind": "id",
    "indo": "id",
    "indonesian": "id",
    "bahasa": "id",
    "bahasa indonesia": "id",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "english": "en",
    "zh": "zh",
    "zh-cn": "zh",
    "chinese": "zh",
    "mandarin": "zh",
    "ja": "ja",
    "jp": "ja",
    "japanese": "ja",
    "ko": "ko",
    "kr": "ko",
    "korean": "ko",
    "de": "de",
    "german": "de",
    "fr": "fr",
    "french": "fr",
    "ru": "ru",
    "russian": "ru",
    "pt": "pt",
    "portuguese": "pt",
    "es": "es",
    "spanish": "es",
    "it": "it",
    "italian": "it",
}

# Minimum free GPU VRAM (in GiB) required to load Whisper large-v3 in int8_float16 safely
_MIN_FREE_CUDA_GB = 2.4
_CUDA_LIBS_PRELOADED = False


def _preload_ctranslate2_cuda_libs() -> None:
    """
    Ensure cuBLAS 12 / cuDNN 9 shared libraries bundled via pip (`nvidia-cublas-cu12`,
    `nvidia-cudnn-cu12`) are globally visible to CTranslate2 before CUDA inference.
    """
    global _CUDA_LIBS_PRELOADED
    if _CUDA_LIBS_PRELOADED:
        return
    _CUDA_LIBS_PRELOADED = True

    roots = set(site.getsitepackages())
    for p in sys.path:
        if p and ("site-packages" in p or "dist-packages" in p):
            roots.add(p)

    patterns = [
        "nvidia/cublas/lib/libcublas*.so.12",
        "nvidia/cudnn/lib/libcudnn*.so.9",
    ]
    for root in sorted(roots):
        for rel in patterns:
            for lib_path in sorted(glob.glob(str(Path(root) / rel))):
                try:
                    ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    continue


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    model: str
    device: str
    compute_type: str
    elapsed_ms: float


class AudioTranscriber:
    """
    VRAM-safe Whisper transcriber backed by `faster-whisper`.

    Automatically selects CUDA (`int8_float16`) when sufficient GPU VRAM is free,
    or falls back to CPU (`int8`, 0 MB VRAM) so loaded Qwen3-TTS models are never OOM-killed.
    Always passes a 16 kHz mono float32 numpy waveform to `faster-whisper`, avoiding PyAV issues.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._model: Optional[Any] = None
        self._loaded_device: Optional[str] = None
        self._loaded_compute_type: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return bool(self.settings.auto_transcribe)

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    @staticmethod
    def normalize_language_hint(language: Optional[str]) -> Optional[str]:
        if not language:
            return None
        key = language.strip().lower()
        if not key or key == "auto":
            return None
        return WHISPER_LANGUAGE_MAP.get(key)

    def _resolve_device_and_compute(self) -> Tuple[str, str]:
        req_dev = (self.settings.whisper_device or "auto").strip().lower()
        req_ct = (self.settings.whisper_compute_type or "auto").strip().lower()

        cuda_ok = False
        free_gb = 0.0
        if torch.cuda.is_available():
            try:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                free_gb = free_bytes / (1024**3)
                cuda_ok = True
            except Exception:
                cuda_ok = False

        if req_dev == "auto":
            device = "cuda" if (cuda_ok and free_gb >= _MIN_FREE_CUDA_GB) else "cpu"
        elif req_dev.startswith("cuda"):
            if cuda_ok:
                device = "cuda"
            else:
                logger.warning("Requested Whisper CUDA device unavailable; falling back to CPU.")
                device = "cpu"
        else:
            device = "cpu"

        if req_ct == "auto":
            compute_type = "int8_float16" if device == "cuda" else "int8"
        else:
            compute_type = req_ct

        return device, compute_type

    def _get_or_load_model(self) -> Tuple[Any, str, str]:
        with self._lock:
            if self._model is not None:
                assert self._loaded_device is not None
                assert self._loaded_compute_type is not None
                return self._model, self._loaded_device, self._loaded_compute_type

            from faster_whisper import WhisperModel

            device, compute_type = self._resolve_device_and_compute()
            if device == "cuda":
                _preload_ctranslate2_cuda_libs()
            download_root = str(self.settings.hf_home / "hub")
            Path(download_root).mkdir(parents=True, exist_ok=True)

            t0 = time.perf_counter()
            logger.info(
                "Loading Whisper '%s' (device=%s, compute_type=%s, cache=%s)",
                self.settings.whisper_model,
                device,
                compute_type,
                download_root,
            )
            try:
                model = WhisperModel(
                    self.settings.whisper_model,
                    device=device,
                    compute_type=compute_type,
                    download_root=download_root,
                )
            except Exception as exc:
                if device == "cuda":
                    logger.warning(
                        "Loading Whisper on CUDA failed (%s); falling back to CPU int8.",
                        exc,
                    )
                    device = "cpu"
                    compute_type = "int8"
                    model = WhisperModel(
                        self.settings.whisper_model,
                        device=device,
                        compute_type=compute_type,
                        download_root=download_root,
                    )
                else:
                    raise

            elapsed = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "Loaded Whisper '%s' on %s (%s) in %.1f ms",
                self.settings.whisper_model,
                device,
                compute_type,
                elapsed,
            )
            self._model = model
            self._loaded_device = device
            self._loaded_compute_type = compute_type
            return model, device, compute_type

    def unload(self) -> None:
        with self._lock:
            if self._model is None:
                return
            logger.info("Unloading Whisper model to free memory.")
            self._model = None
            self._loaded_device = None
            self._loaded_compute_type = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _prepare_audio_16k(
        audio: Union[str, Path, Tuple[np.ndarray, int]],
    ) -> np.ndarray:
        if isinstance(audio, (str, Path)):
            wav, sr = sf.read(str(audio), dtype="float32")
        else:
            wav, sr = audio
            wav = np.asarray(wav, dtype=np.float32)

        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if int(sr) != 16000:
            wav = librosa.resample(wav, orig_sr=int(sr), target_sr=16000).astype(np.float32)
        return wav

    def transcribe(
        self,
        audio: Union[str, Path, Tuple[np.ndarray, int]],
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        t0 = time.perf_counter()
        lang_hint = self.normalize_language_hint(language)

        if self.settings.engine_backend == "mock":
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            detected = lang_hint or "id"
            mock_text = (
                "Halo, ini adalah transkrip otomatis audio referensi bahasa Indonesia."
                if detected == "id"
                else "Hello, this is an automatic reference audio transcript."
            )
            return TranscriptionResult(
                text=mock_text,
                language=detected,
                language_probability=1.0,
                model=f"mock-{self.settings.whisper_model}",
                device="cpu",
                compute_type="mock",
                elapsed_ms=elapsed_ms,
            )

        wav_16k = self._prepare_audio_16k(audio)

        with self._lock:
            model, device, compute_type = self._get_or_load_model()
            try:
                try:
                    segments, info = model.transcribe(
                        wav_16k,
                        language=lang_hint,
                        beam_size=5,
                        vad_filter=True,
                        condition_on_previous_text=False,
                    )
                    text = " ".join(
                        seg.text.strip() for seg in segments if seg.text.strip()
                    ).strip()
                    detected_lang = getattr(info, "language", None) or lang_hint or "auto"
                    lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
                except Exception as exc:
                    if device == "cuda":
                        logger.warning(
                            "Whisper CUDA transcription failed (%s); retrying on CPU int8.",
                            exc,
                        )
                        self.unload()
                        from faster_whisper import WhisperModel

                        device = "cpu"
                        compute_type = "int8"
                        model = WhisperModel(
                            self.settings.whisper_model,
                            device=device,
                            compute_type=compute_type,
                            download_root=str(self.settings.hf_home / "hub"),
                        )
                        self._model = model
                        self._loaded_device = device
                        self._loaded_compute_type = compute_type
                        segments, info = model.transcribe(
                            wav_16k,
                            language=lang_hint,
                            beam_size=5,
                            vad_filter=True,
                            condition_on_previous_text=False,
                        )
                        text = " ".join(
                            seg.text.strip() for seg in segments if seg.text.strip()
                        ).strip()
                        detected_lang = (
                            getattr(info, "language", None) or lang_hint or "auto"
                        )
                        lang_prob = float(
                            getattr(info, "language_probability", 0.0) or 0.0
                        )
                    else:
                        raise
            finally:
                if self.settings.whisper_unload_after_use and device == "cuda":
                    self.unload()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "Transcribed reference audio (lang=%s, prob=%.2f, chars=%d, elapsed=%.1f ms)",
            detected_lang,
            lang_prob,
            len(text),
            elapsed_ms,
        )
        return TranscriptionResult(
            text=text,
            language=detected_lang,
            language_probability=round(lang_prob, 4),
            model=self.settings.whisper_model,
            device=device,
            compute_type=compute_type,
            elapsed_ms=elapsed_ms,
        )

    async def transcribe_async(
        self,
        audio: Union[str, Path, Tuple[np.ndarray, int]],
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        return await anyio.to_thread.run_sync(lambda: self.transcribe(audio, language=language))

    async def resolve_ref_text(
        self,
        audio: Union[str, Path, Tuple[np.ndarray, int]],
        ref_text: Optional[str],
        x_vector_only_mode: Optional[bool],
        language: Optional[str] = None,
        auto_transcribe: Optional[bool] = None,
    ) -> Tuple[Optional[str], bool]:
        """
        Resolve `(final_ref_text, was_auto_transcribed)`.
        Runs Whisper automatically when `ref_text` is empty, `x_vector_only_mode` is not True,
        and auto-transcription is enabled.
        """
        clean_ref = ref_text.strip() if ref_text and ref_text.strip() else None
        if clean_ref is not None:
            return clean_ref, False
        if x_vector_only_mode is True:
            return None, False

        should_transcribe = self.enabled if auto_transcribe is None else bool(auto_transcribe)
        if not should_transcribe:
            return None, False

        try:
            result = await self.transcribe_async(audio, language=language)
            if result.text:
                return result.text, True
            logger.warning(
                "Whisper returned an empty transcript for reference audio; falling back to x-vector mode."
            )
            return None, False
        except Exception as exc:
            logger.warning(
                "Auto-transcription failed (%s); falling back to x-vector mode.",
                exc,
            )
            return None, False
