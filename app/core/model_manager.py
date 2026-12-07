"""VRAM-aware Multi-Model Manager for Qwen3-TTS (CustomVoice, Indonesian, Voice Clone)."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import anyio
import numpy as np
import torch

from app.config import Settings
from app.core.audio import adjust_speed, stitch_audio_chunks
from app.core.emotion_dsp import apply_emotion_dsp
from app.core.emotions import (
    build_instruct,
    parse_emotions,
    parse_tagged_segments,
    prosody_speed,
)
from app.core.text_chunker import split_text_chunks
from app.core.tone_converter import ToneColorConverterWrapper
from app.core.voice_store import VoiceProfile, VoiceStore

logger = logging.getLogger(__name__)

CUSTOM_VOICE_SPEAKERS: Dict[str, Dict[str, str]] = {
    "Vivian": {
        "description": "Bright, slightly edgy young female voice.",
        "native_language": "Chinese",
    },
    "Serena": {
        "description": "Warm, gentle young female voice.",
        "native_language": "Chinese",
    },
    "Uncle_Fu": {
        "description": "Seasoned male voice with a low, mellow timbre.",
        "native_language": "Chinese",
    },
    "Dylan": {
        "description": "Youthful Beijing male voice with a clear, natural timbre.",
        "native_language": "Chinese (Beijing Dialect)",
    },
    "Eric": {
        "description": "Lively Chengdu male voice with a slightly husky brightness.",
        "native_language": "Chinese (Sichuan Dialect)",
    },
    "Ryan": {
        "description": "Dynamic male voice with strong rhythmic drive.",
        "native_language": "English",
    },
    "Aiden": {
        "description": "Sunny American male voice with a clear midrange.",
        "native_language": "English",
    },
    "Ono_Anna": {
        "description": "Playful Japanese female voice with a light, nimble timbre.",
        "native_language": "Japanese",
    },
    "Sohee": {
        "description": "Warm Korean female voice with rich emotion.",
        "native_language": "Korean",
    },
}

INDONESIAN_SPEAKERS: Dict[str, Dict[str, str]] = {
    "indonesian_speaker": {
        "description": "Fine-tuned Bahasa Indonesia speaker (alkhrzmy/qwen3-tts-0.6b-indonesian).",
        "native_language": "Indonesian",
    },
}

OPENAI_VOICE_MAP: Dict[str, Tuple[str, str]] = {
    # OpenAI voice -> (model_key, speaker_name)
    "alloy": ("custom_voice", "Vivian"),
    "shimmer": ("custom_voice", "Serena"),
    "echo": ("custom_voice", "Ryan"),
    "fable": ("custom_voice", "Aiden"),
    "onyx": ("custom_voice", "Uncle_Fu"),
    "nova": ("custom_voice", "Sohee"),
    "sage": ("custom_voice", "Ono_Anna"),
    "ash": ("custom_voice", "Dylan"),
    "coral": ("custom_voice", "Eric"),
    "indonesian": ("indonesian", "indonesian_speaker"),
    "indonesian_speaker": ("indonesian", "indonesian_speaker"),
    "indo": ("indonesian", "indonesian_speaker"),
    "id": ("indonesian", "indonesian_speaker"),
}

INDONESIAN_LANGUAGE_ALIASES = {
    "id",
    "id-id",
    "id_id",
    "ind",
    "indo",
    "indonesian",
    "bahasa",
    "bahasa indonesia",
}

QWEN_LANGUAGE_MAP: Dict[str, str] = {
    "auto": "Auto",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "chinese": "Chinese",
    "mandarin": "Chinese",
    "en": "English",
    "en-us": "English",
    "en-gb": "English",
    "english": "English",
    "ja": "Japanese",
    "jp": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "kr": "Korean",
    "korean": "Korean",
    "de": "German",
    "german": "German",
    "fr": "French",
    "french": "French",
    "ru": "Russian",
    "russian": "Russian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
}


class QueueFullError(RuntimeError):
    """Raised when the inference queue has reached capacity."""


class InferenceTimeoutError(TimeoutError):
    """Raised when inference exceeds configured timeout."""


@dataclass
class SynthesisResult:
    wav: np.ndarray
    sample_rate: int
    model_key: str
    model_id: str
    speaker_or_voice: str
    language_used: str
    chunks_count: int
    elapsed_ms: float
    emotion: Optional[str] = None
    emotion_mode: Optional[str] = None  # instruct | voice_variant | prosody


class _MockQwen3TTSModel:
    """Deterministic lightweight mock for CI/unit testing without downloading weights."""

    def __init__(self, model_key: str, model_id: str) -> None:
        self.model_key = model_key
        self.model_id = model_id
        self.sample_rate = 24000

    def _synth_tone(self, seed_text: str, base_freq: float = 220.0) -> np.ndarray:
        digest = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16)
        freq = base_freq + (digest % 220)
        duration = min(2.0, max(0.25, len(seed_text) * 0.015))
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        env = np.minimum(1.0, np.minimum(t * 20.0, (duration - t) * 20.0))
        wav = (0.25 * np.sin(2.0 * np.pi * freq * t) * env).astype(np.float32)
        return wav

    def generate_custom_voice(
        self,
        text: str,
        speaker: str,
        language: str = "Auto",
        instruct: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[np.ndarray], int]:
        seed = f"{self.model_key}|{speaker}|{language}|{instruct or ''}|{text}"
        return [self._synth_tone(seed, base_freq=240.0)], self.sample_rate

    def create_voice_clone_prompt(
        self,
        ref_audio: Any,
        ref_text: Optional[str] = None,
        x_vector_only_mode: bool = False,
    ) -> Dict[str, Any]:
        return {
            "mock_prompt": True,
            "ref_text": ref_text,
            "x_vector_only_mode": x_vector_only_mode,
        }

    def generate_voice_clone(
        self,
        text: str,
        language: str = "Auto",
        ref_audio: Any = None,
        ref_text: Optional[str] = None,
        x_vector_only_mode: bool = False,
        voice_clone_prompt: Any = None,
        **kwargs: Any,
    ) -> Tuple[List[np.ndarray], int]:
        seed = f"clone|{language}|{ref_text or ''}|{bool(voice_clone_prompt)}|{text}"
        return [self._synth_tone(seed, base_freq=300.0)], self.sample_rate

    def get_supported_speakers(self) -> List[str]:
        if self.model_key == "indonesian":
            return list(INDONESIAN_SPEAKERS.keys())
        if self.model_key == "custom_voice":
            return list(CUSTOM_VOICE_SPEAKERS.keys())
        return []

    def get_supported_languages(self) -> List[str]:
        return list(dict.fromkeys(QWEN_LANGUAGE_MAP.values()))


class ModelManager:
    """
    Manages loading, LRU eviction, routing, and concurrency-safe inference
    across Qwen3-TTS CustomVoice, Indonesian Fine-Tune, and Base Voice-Clone models.
    """

    def __init__(self, settings: Settings, voice_store: VoiceStore) -> None:
        self.settings = settings
        self.voice_store = voice_store

        self.model_ids: Dict[str, str] = {
            "custom_voice": settings.custom_voice_model_id,
            "indonesian": settings.indonesian_model_id,
            "voice_clone": settings.voice_clone_model_id,
        }

        self._models: "OrderedDict[str, Any]" = OrderedDict()
        self._load_lock = threading.RLock()

        # Async execution concurrency & queue tracking
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_inference)
        self._state_lock = asyncio.Lock()
        self.active_inferences: int = 0
        self.queued_inferences: int = 0

        self.resolved_device, self.resolved_dtype, self.resolved_attn = (
            self._detect_hardware_config()
        )
        self.max_loaded_models = self._resolve_max_loaded_models()

        settings.apply_hf_env()

        self.tone_converter = ToneColorConverterWrapper(
            backend=settings.engine_backend,
            device=self.resolved_device,
        )

    def _detect_hardware_config(self) -> Tuple[str, torch.dtype, str]:
        req_dev = self.settings.device.strip().lower()
        cuda_ok = torch.cuda.is_available()

        if req_dev == "auto":
            device = "cuda:0" if cuda_ok else "cpu"
        else:
            device = req_dev if (req_dev == "cpu" or cuda_ok) else "cpu"

        req_dtype = self.settings.dtype.strip().lower()
        req_attn = self.settings.attn_implementation.strip().lower()

        if device.startswith("cuda") and cuda_ok:
            major, _ = torch.cuda.get_device_capability(0)
            if req_dtype == "auto":
                # Qwen3-TTS overflows fp16 dynamic range on T4/Volta/Turing GPUs;
                # prefer bfloat16 when supported by PyTorch/CUDA, otherwise float32.
                if major >= 8 or torch.cuda.is_bf16_supported():
                    dtype = torch.bfloat16
                else:
                    dtype = torch.float32
            elif req_dtype == "bfloat16":
                dtype = torch.bfloat16
            elif req_dtype == "float16":
                dtype = torch.float16
            else:
                dtype = torch.float32

            if req_attn == "auto":
                if major >= 8 and self._is_flash_attn_available():
                    attn = "flash_attention_2"
                else:
                    attn = "sdpa"
            else:
                attn = req_attn
        else:
            dtype = torch.float32
            attn = "eager" if req_attn == "auto" else req_attn

        return device, dtype, attn

    @staticmethod
    def _is_flash_attn_available() -> bool:
        try:
            import flash_attn  # noqa: F401

            return True
        except Exception:
            return False

    def _resolve_max_loaded_models(self) -> int:
        if self.settings.max_loaded_models > 0:
            return self.settings.max_loaded_models
        if self.settings.engine_backend == "mock":
            return 3
        if torch.cuda.is_available() and self.resolved_device.startswith("cuda"):
            props = torch.cuda.get_device_properties(0)
            total_gb = props.total_memory / (1024**3)
            if total_gb >= 13.5:
                return 3
            if total_gb >= 8.0:
                return 2
            return 1
        return 1

    def get_hardware_status(self) -> Dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        info: Dict[str, Any] = {
            "backend": self.settings.engine_backend,
            "device": self.resolved_device,
            "dtype": str(self.resolved_dtype),
            "attn_implementation": self.resolved_attn,
            "cuda_available": cuda_ok,
            "gpu_name": None,
            "vram_allocated_mb": None,
            "vram_total_mb": None,
            "max_loaded_models": self.max_loaded_models,
        }
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_allocated_mb"] = round(
                torch.cuda.memory_allocated(0) / (1024**2), 1
            )
            info["vram_total_mb"] = round(props.total_memory / (1024**2), 1)
        return info

    @property
    def loaded_models(self) -> List[str]:
        with self._load_lock:
            return list(self._models.keys())

    def _evict_if_needed(self, incoming_key: str) -> None:
        while (
            len(self._models) >= self.max_loaded_models
            and incoming_key not in self._models
        ):
            evicted_key, evicted_model = self._models.popitem(last=False)
            logger.info("Evicting LRU model '%s' to free memory.", evicted_key)
            if evicted_key == "voice_clone":
                self.voice_store.clear_prompt_cache()
            del evicted_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def get_model(self, model_key: str) -> Any:
        if model_key not in self.model_ids:
            raise ValueError(f"Unknown model key '{model_key}'.")

        with self._load_lock:
            if model_key in self._models:
                self._models.move_to_end(model_key)
                return self._models[model_key]

            self._evict_if_needed(model_key)
            model_id = self.model_ids[model_key]
            t0 = time.perf_counter()

            if self.settings.engine_backend == "mock":
                logger.info("Loading MOCK model '%s' (%s)", model_key, model_id)
                model = _MockQwen3TTSModel(model_key=model_key, model_id=model_id)
            else:
                model = self._load_real_qwen_model(model_key, model_id)

            elapsed = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "Loaded model '%s' (%s) on %s in %.1f ms",
                model_key,
                model_id,
                self.resolved_device,
                elapsed,
            )
            self._models[model_key] = model
            return model

    def _load_real_qwen_model(self, model_key: str, model_id: str) -> Any:
        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "Package 'qwen-tts' is not installed. Run `bash scripts/setup_colab.sh` or `pip install -r requirements.txt`."
            ) from exc

        load_kwargs: Dict[str, Any] = {
            "device_map": self.resolved_device,
            "dtype": self.resolved_dtype,
        }
        if self.resolved_device.startswith("cuda") and self.resolved_attn != "eager":
            load_kwargs["attn_implementation"] = self.resolved_attn

        logger.info(
            "Loading Qwen3-TTS model '%s' from '%s' (device=%s, dtype=%s, attn=%s)",
            model_key,
            model_id,
            self.resolved_device,
            self.resolved_dtype,
            load_kwargs.get("attn_implementation", "eager"),
        )
        try:
            return Qwen3TTSModel.from_pretrained(model_id, **load_kwargs)
        except Exception as exc:
            # Graceful fallback if flash_attention_2 or sdpa fails on older GPU
            if "attn_implementation" in load_kwargs:
                logger.warning(
                    "Loading with attn_implementation=%s failed (%s); retrying with default eager attention.",
                    load_kwargs["attn_implementation"],
                    exc,
                )
                load_kwargs.pop("attn_implementation", None)
                return Qwen3TTSModel.from_pretrained(model_id, **load_kwargs)
            raise

    async def preload_configured_models(self) -> None:
        keys = self.settings.preload_model_list
        if not keys:
            logger.info("Preloading disabled; models will load lazily on first request.")
            return
        for key in keys[: self.max_loaded_models]:
            try:
                await anyio.to_thread.run_sync(self.get_model, key)
            except Exception as exc:
                logger.error("Failed to preload model '%s': %s", key, exc)

    def unload_all(self) -> None:
        with self._load_lock:
            self._models.clear()
            self.voice_store.clear_prompt_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _is_indonesian_language(language: Optional[str]) -> bool:
        if not language:
            return False
        return language.strip().lower() in INDONESIAN_LANGUAGE_ALIASES

    @staticmethod
    def _normalize_qwen_language(language: Optional[str], for_indonesian_model: bool) -> str:
        if for_indonesian_model:
            # alkhrzmy/qwen3-tts-0.6b-indonesian uses language="auto"
            return "auto"
        if not language or not language.strip():
            return "Auto"
        key = language.strip().lower()
        if key in INDONESIAN_LANGUAGE_ALIASES:
            return "Auto"
        return QWEN_LANGUAGE_MAP.get(key, "Auto")

    @staticmethod
    def _canonicalize_custom_speaker(speaker: Optional[str]) -> str:
        if not speaker:
            return "Vivian"
        low = speaker.strip().lower()
        if low in OPENAI_VOICE_MAP:
            return OPENAI_VOICE_MAP[low][1]
        for valid in CUSTOM_VOICE_SPEAKERS:
            if valid.lower() == low:
                return valid
        raise ValueError(
            f"Unsupported CustomVoice speaker '{speaker}'. "
            f"Supported speakers: {', '.join(CUSTOM_VOICE_SPEAKERS.keys())}."
        )

    def resolve_routing(
        self,
        model: Optional[str],
        voice: Optional[str],
        language: Optional[str],
    ) -> Tuple[str, str]:
        """
        Resolve `(model_key, resolved_voice_or_speaker)` cleanly across
        Indonesian, CustomVoice, and Registered Voice Clone profiles.
        """
        m = (model or "auto").strip().lower()
        v = (voice or "").strip()
        v_low = v.lower()

        # 1. Registered cloned voice takes top priority if voice matches a stored voice_id
        if v and self.voice_store.has(v):
            return "voice_clone", v

        # 2. Explicit model request
        if m in {"indonesian", "qwen3-indonesian", "id"}:
            return "indonesian", "indonesian_speaker"
        if m in {"voice_clone", "qwen3-voice-clone", "clone"}:
            if not v or not self.voice_store.has(v):
                raise ValueError(
                    "Voice clone model requires a registered 'voice_id' or use POST /v1/tts/voice-clone with reference audio."
                )
            return "voice_clone", v
        if m in {"custom_voice", "qwen3-custom-voice"}:
            if v_low in {"indonesian_speaker", "indonesian", "indo", "id"}:
                return "indonesian", "indonesian_speaker"
            return "custom_voice", self._canonicalize_custom_speaker(v or "Vivian")

        # 3. Auto / OpenAI model aliases (tts-1, tts-1-hd, auto)
        if v_low in {"indonesian_speaker", "indonesian", "indo", "id"} or self._is_indonesian_language(language):
            return "indonesian", "indonesian_speaker"

        if v_low in OPENAI_VOICE_MAP:
            mapped_model, mapped_speaker = OPENAI_VOICE_MAP[v_low]
            return mapped_model, mapped_speaker

        return "custom_voice", self._canonicalize_custom_speaker(v or "Vivian")

    async def _run_serialized(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        async with self._state_lock:
            if self.queued_inferences >= self.settings.max_queue_size:
                raise QueueFullError(
                    f"Inference queue full ({self.settings.max_queue_size} pending). Please retry shortly."
                )
            self.queued_inferences += 1

        try:
            async with self._semaphore:
                async with self._state_lock:
                    self.queued_inferences -= 1
                    self.active_inferences += 1
                try:
                    with anyio.fail_after(self.settings.inference_timeout_seconds):
                        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
                except TimeoutError as exc:
                    raise InferenceTimeoutError(
                        f"Inference timed out after {self.settings.inference_timeout_seconds}s."
                    ) from exc
                finally:
                    async with self._state_lock:
                        self.active_inferences -= 1
        except BaseException:
            # Ensure queued counter is decremented if cancelled before acquiring semaphore
            async with self._state_lock:
                if self.queued_inferences > 0 and self.active_inferences == 0:
                    self.queued_inferences -= 1
            raise

    async def _synthesize_custom_voice_core(
        self,
        text: str,
        model: str = "auto",
        speaker: Optional[str] = None,
        language: str = "Auto",
        instruct: Optional[str] = None,
        speed: float = 1.0,
        gen_kwargs: Optional[Dict[str, Any]] = None,
    ) -> SynthesisResult:
        model_key, resolved_speaker = self.resolve_routing(model, speaker, language)
        if model_key == "voice_clone":
            return await self.synthesize_voice_clone_by_id(
                text=text,
                voice_id=resolved_speaker,
                language=language,
                speed=speed,
                gen_kwargs=gen_kwargs,
            )

        is_id = model_key == "indonesian"
        qwen_lang = self._normalize_qwen_language(language, for_indonesian_model=is_id)
        chunks = split_text_chunks(text, max_chars=self.settings.chunk_max_chars)
        if not chunks:
            raise ValueError("Input text is empty after normalization.")

        t0 = time.perf_counter()

        def _infer() -> Tuple[np.ndarray, int]:
            tts = self.get_model(model_key)
            wav_parts: List[np.ndarray] = []
            sample_rate = 24000
            extra = dict(gen_kwargs or {})

            for chunk in chunks:
                call_kwargs: Dict[str, Any] = {
                    "text": chunk,
                    "speaker": resolved_speaker,
                    "language": qwen_lang,
                    **extra,
                }
                if not is_id and instruct and instruct.strip():
                    call_kwargs["instruct"] = instruct.strip()

                wavs, sr = tts.generate_custom_voice(**call_kwargs)
                sample_rate = int(sr)
                wav_parts.append(wavs[0])

            combined = stitch_audio_chunks(
                wav_parts, sample_rate, pause_ms=self.settings.chunk_pause_ms
            )
            combined = adjust_speed(combined, sample_rate, speed)
            return combined, sample_rate

        wav, sr = await self._run_serialized(_infer)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SynthesisResult(
            wav=wav,
            sample_rate=sr,
            model_key=model_key,
            model_id=self.model_ids[model_key],
            speaker_or_voice=resolved_speaker,
            language_used=qwen_lang,
            chunks_count=len(chunks),
            elapsed_ms=elapsed_ms,
        )

    async def _synthesize_with_tone_convert(
        self,
        text: str,
        language: str,
        final_instruct: Optional[str],
        speed: float,
        gen_kwargs: Optional[Dict[str, Any]],
        speaker_label: str,
        tgt_se_loader: Any,
    ) -> SynthesisResult:
        """Two-stage emotion transfer: CustomVoice (instruct) -> OpenVoice v2 ToneColorConverter."""
        base_res = await self._synthesize_custom_voice_core(
            text=text,
            model="custom_voice",
            speaker="Vivian",
            language=language,
            instruct=final_instruct,
            speed=speed,
            gen_kwargs=gen_kwargs,
        )

        def _convert() -> np.ndarray:
            tgt_se = tgt_se_loader()
            converted, _ = self.tone_converter.convert(
                src_wav=base_res.wav,
                src_sr=base_res.sample_rate,
                tgt_se=tgt_se,
            )
            return converted

        t0 = time.perf_counter()
        converted_wav = await self._run_serialized(_convert)
        convert_ms = (time.perf_counter() - t0) * 1000.0
        return SynthesisResult(
            wav=converted_wav,
            sample_rate=base_res.sample_rate,
            model_key="voice_clone",
            model_id=f"{base_res.model_id}+openvoice_v2",
            speaker_or_voice=speaker_label,
            language_used=base_res.language_used,
            chunks_count=base_res.chunks_count,
            elapsed_ms=round(base_res.elapsed_ms + convert_ms, 2),
        )

    async def _synthesize_single_segment(
        self,
        text: str,
        model: str = "auto",
        speaker: Optional[str] = None,
        language: str = "Auto",
        instruct: Optional[str] = None,
        speed: float = 1.0,
        gen_kwargs: Optional[Dict[str, Any]] = None,
        emotion: Optional[str] = None,
        intensity: Optional[str] = None,
        emotion_mode: str = "auto",
    ) -> SynthesisResult:
        if not (emotion and emotion.strip()):
            return await self._synthesize_custom_voice_core(
                text=text,
                model=model,
                speaker=speaker,
                language=language,
                instruct=instruct,
                speed=speed,
                gen_kwargs=gen_kwargs,
            )

        mode = (emotion_mode or "auto").strip().lower()
        if mode not in {"auto", "tone_convert", "instruct", "prosody"}:
            raise ValueError(
                "emotion_mode must be 'auto', 'tone_convert', 'instruct', or 'prosody'."
            )
        emotions = parse_emotions(emotion)
        canonical = "+".join(e.id for e in emotions)
        final_instruct = build_instruct(emotion, intensity, instruct)

        model_key, resolved = self.resolve_routing(model, speaker, language)

        if model_key == "voice_clone" and mode != "instruct":
            profile = self.voice_store.get(resolved)
            if mode == "tone_convert":
                if profile is None:
                    raise KeyError(f"Voice profile '{resolved}' not found.")
                eff_lang = language if (language and language != "Auto") else profile.language
                result = await self._synthesize_with_tone_convert(
                    text=text,
                    language=eff_lang,
                    final_instruct=final_instruct,
                    speed=speed,
                    gen_kwargs=gen_kwargs,
                    speaker_label=profile.voice_id,
                    tgt_se_loader=lambda: self.tone_converter.extract_se_from_file(
                        profile.audio_path, cache_key=profile.voice_id
                    ),
                )
                applied = "tone_convert"
            elif mode == "prosody":
                result = await self.synthesize_voice_clone_by_id(
                    text=text,
                    voice_id=resolved,
                    language=language,
                    speed=prosody_speed(emotion, intensity, speed),
                    gen_kwargs=gen_kwargs,
                )
                applied = "prosody"
            elif (
                mode == "auto"
                and profile is not None
                and (variant := self.voice_store.get(f"{profile.name}_{emotions[0].id}")) is not None
                and variant.voice_id != profile.voice_id
            ):
                result = await self.synthesize_voice_clone_by_id(
                    text=text,
                    voice_id=variant.voice_id,
                    language=language,
                    speed=speed,
                    gen_kwargs=gen_kwargs,
                )
                applied = "voice_variant"
            else:
                # Keep the exact preset voice & Indonesian accent, then shape emotion acoustically
                base_res = await self.synthesize_voice_clone_by_id(
                    text=text,
                    voice_id=resolved,
                    language=language,
                    speed=1.0,
                    gen_kwargs=gen_kwargs,
                )
                shaped_wav = await anyio.to_thread.run_sync(
                    lambda: apply_emotion_dsp(
                        base_res.wav,
                        base_res.sample_rate,
                        emotion=emotion,
                        intensity=intensity,
                        base_speed=speed,
                        apply_speed=True,
                    )
                )
                result = replace(base_res, wav=shaped_wav)
                applied = "prosody_dsp"
        elif model_key == "indonesian" and mode != "instruct":
            # Keep native Indonesian 0.6B accent instead of routing to foreign-accented CustomVoice
            base_res = await self._synthesize_custom_voice_core(
                text=text,
                model="indonesian",
                speaker="indonesian_speaker",
                language=language,
                instruct=None,
                speed=1.0,
                gen_kwargs=gen_kwargs,
            )
            shaped_wav = await anyio.to_thread.run_sync(
                lambda: apply_emotion_dsp(
                    base_res.wav,
                    base_res.sample_rate,
                    emotion=emotion,
                    intensity=intensity,
                    base_speed=speed,
                    apply_speed=True,
                )
            )
            result = replace(base_res, wav=shaped_wav)
            applied = "prosody_dsp"
        else:
            if model_key == "custom_voice":
                cv_speaker = resolved
            elif speaker and speaker.strip().lower() in {k.lower() for k in CUSTOM_VOICE_SPEAKERS}:
                cv_speaker = self._canonicalize_custom_speaker(speaker)
            else:
                cv_speaker = "Vivian"
            result = await self._synthesize_custom_voice_core(
                text=text,
                model="custom_voice",
                speaker=cv_speaker,
                language=language,
                instruct=final_instruct,
                speed=speed,
                gen_kwargs=gen_kwargs,
            )
            applied = "instruct"

        return replace(result, emotion=canonical, emotion_mode=applied)

    async def synthesize_custom_voice(
        self,
        text: str,
        model: str = "auto",
        speaker: Optional[str] = None,
        language: str = "Auto",
        instruct: Optional[str] = None,
        speed: float = 1.0,
        gen_kwargs: Optional[Dict[str, Any]] = None,
        emotion: Optional[str] = None,
        intensity: Optional[str] = None,
        emotion_mode: str = "auto",
    ) -> SynthesisResult:
        """Synthesize speech with optional emotion/expression control and inline `[emotion]` tags.

        Emotion strategy:
        - Inline tags like `[sedih] Aku kecewa. [tertawa] Haha! [/] Normal` work in any language.
        - Built-in / Indonesian speaker -> real emotion via 1.7B CustomVoice `instruct`.
        - Registered cloned voice -> two-stage `tone_convert` (CustomVoice `instruct` ->
          OpenVoice v2 ToneColorConverter to preserve the preset voice's timbre), or
          `<voice>_<emotion>` (`voice_variant`) if registered.
        """
        segments, used_tags = parse_tagged_segments(
            text, default_emotion=emotion, default_intensity=intensity
        )
        if not segments:
            raise ValueError("Input text is empty after normalization.")

        if not used_tags and len(segments) == 1:
            seg = segments[0]
            return await self._synthesize_single_segment(
                text=seg.text,
                model=model,
                speaker=speaker,
                language=language,
                instruct=instruct,
                speed=speed,
                gen_kwargs=gen_kwargs,
                emotion=seg.emotion,
                intensity=seg.intensity,
                emotion_mode=emotion_mode,
            )

        wav_parts: List[np.ndarray] = []
        total_chunks = 0
        total_ms = 0.0
        first_res: Optional[SynthesisResult] = None
        target_sr = 24000
        used_emotions: List[str] = []
        used_modes: List[str] = []

        for seg in segments:
            res = await self._synthesize_single_segment(
                text=seg.text,
                model=model,
                speaker=speaker,
                language=language,
                instruct=instruct,
                speed=speed,
                gen_kwargs=gen_kwargs,
                emotion=seg.emotion,
                intensity=seg.intensity,
                emotion_mode=emotion_mode,
            )
            if first_res is None:
                first_res = res
                target_sr = res.sample_rate
            wav = res.wav
            if res.sample_rate != target_sr:
                import librosa

                wav = librosa.resample(
                    wav, orig_sr=res.sample_rate, target_sr=target_sr
                ).astype(np.float32)
            wav_parts.append(wav)
            total_chunks += res.chunks_count
            total_ms += res.elapsed_ms
            if res.emotion and res.emotion not in used_emotions:
                used_emotions.append(res.emotion)
            if res.emotion_mode and res.emotion_mode not in used_modes:
                used_modes.append(res.emotion_mode)

        assert first_res is not None
        combined = stitch_audio_chunks(
            wav_parts,
            target_sr,
            pause_ms=min(self.settings.chunk_pause_ms, 80),
            fade_ms=15,
        )
        return SynthesisResult(
            wav=combined,
            sample_rate=target_sr,
            model_key=first_res.model_key,
            model_id=first_res.model_id,
            speaker_or_voice=first_res.speaker_or_voice,
            language_used=first_res.language_used,
            chunks_count=total_chunks,
            elapsed_ms=round(total_ms, 2),
            emotion=",".join(used_emotions) if used_emotions else None,
            emotion_mode=(
                used_modes[0]
                if len(used_modes) == 1
                else ("mixed" if used_modes else None)
            ),
        )

    async def synthesize_voice_clone_by_id(
        self,
        text: str,
        voice_id: str,
        language: str = "Auto",
        speed: float = 1.0,
        gen_kwargs: Optional[Dict[str, Any]] = None,
    ) -> SynthesisResult:
        profile = self.voice_store.get(voice_id)
        if profile is None:
            raise KeyError(f"Voice profile '{voice_id}' not found.")

        qwen_lang = self._normalize_qwen_language(
            language if language and language != "Auto" else profile.language,
            for_indonesian_model=False,
        )
        chunks = split_text_chunks(text, max_chars=self.settings.chunk_max_chars)
        if not chunks:
            raise ValueError("Input text is empty after normalization.")

        t0 = time.perf_counter()

        def _infer() -> Tuple[np.ndarray, int]:
            tts = self.get_model("voice_clone")
            model_id = self.model_ids["voice_clone"]
            prompt = self.voice_store.get_cached_prompt(profile.voice_id, model_id)
            if prompt is None:
                logger.info(
                    "Computing and caching voice clone prompt for '%s' (%s)",
                    profile.voice_id,
                    profile.name,
                )
                prompt = tts.create_voice_clone_prompt(
                    ref_audio=profile.audio_path,
                    ref_text=profile.ref_text,
                    x_vector_only_mode=profile.x_vector_only_mode,
                )
                self.voice_store.set_cached_prompt(profile.voice_id, model_id, prompt)

            wav_parts: List[np.ndarray] = []
            sample_rate = 24000
            extra = dict(gen_kwargs or {})

            for chunk in chunks:
                wavs, sr = tts.generate_voice_clone(
                    text=chunk,
                    language=qwen_lang,
                    voice_clone_prompt=prompt,
                    **extra,
                )
                sample_rate = int(sr)
                wav_parts.append(wavs[0])

            combined = stitch_audio_chunks(
                wav_parts, sample_rate, pause_ms=self.settings.chunk_pause_ms
            )
            combined = adjust_speed(combined, sample_rate, speed)
            return combined, sample_rate

        wav, sr = await self._run_serialized(_infer)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SynthesisResult(
            wav=wav,
            sample_rate=sr,
            model_key="voice_clone",
            model_id=self.model_ids["voice_clone"],
            speaker_or_voice=profile.voice_id,
            language_used=qwen_lang,
            chunks_count=len(chunks),
            elapsed_ms=elapsed_ms,
        )

    async def synthesize_voice_clone_oneshot(
        self,
        text: str,
        ref_wav: np.ndarray,
        ref_sr: int,
        ref_text: Optional[str] = None,
        x_vector_only_mode: Optional[bool] = None,
        language: str = "Auto",
        speed: float = 1.0,
        gen_kwargs: Optional[Dict[str, Any]] = None,
        emotion: Optional[str] = None,
        intensity: Optional[str] = None,
    ) -> SynthesisResult:
        segments, used_tags = parse_tagged_segments(
            text, default_emotion=emotion, default_intensity=intensity
        )
        if not segments:
            raise ValueError("Input text is empty after normalization.")

        if used_tags or (emotion and emotion.strip()):
            wav_parts: List[np.ndarray] = []
            total_chunks = 0
            total_ms = 0.0
            first_res: Optional[SynthesisResult] = None
            target_sr = 24000
            used_emotions: List[str] = []
            used_modes: List[str] = []
            for seg in segments:
                res = await self._synthesize_voice_clone_oneshot_core(
                    text=seg.text,
                    ref_wav=ref_wav,
                    ref_sr=ref_sr,
                    ref_text=ref_text,
                    x_vector_only_mode=x_vector_only_mode,
                    language=language,
                    speed=1.0 if seg.emotion else speed,
                    gen_kwargs=gen_kwargs,
                )
                if seg.emotion:
                    ems = parse_emotions(seg.emotion)
                    canonical = "+".join(e.id for e in ems)
                    shaped_wav = await anyio.to_thread.run_sync(
                        lambda r=res, s=seg: apply_emotion_dsp(
                            r.wav,
                            r.sample_rate,
                            emotion=s.emotion or "",
                            intensity=s.intensity,
                            base_speed=speed,
                            apply_speed=True,
                        )
                    )
                    res = replace(
                        res,
                        wav=shaped_wav,
                        emotion=canonical,
                        emotion_mode="prosody_dsp",
                    )
                if first_res is None:
                    first_res = res
                    target_sr = res.sample_rate
                wav = res.wav
                if res.sample_rate != target_sr:
                    import librosa

                    wav = librosa.resample(
                        wav, orig_sr=res.sample_rate, target_sr=target_sr
                    ).astype(np.float32)
                wav_parts.append(wav)
                total_chunks += res.chunks_count
                total_ms += res.elapsed_ms
                if res.emotion and res.emotion not in used_emotions:
                    used_emotions.append(res.emotion)
                if res.emotion_mode and res.emotion_mode not in used_modes:
                    used_modes.append(res.emotion_mode)

            assert first_res is not None
            combined = stitch_audio_chunks(
                wav_parts, target_sr, pause_ms=self.settings.chunk_pause_ms
            )
            return SynthesisResult(
                wav=combined,
                sample_rate=target_sr,
                model_key=first_res.model_key,
                model_id=first_res.model_id,
                speaker_or_voice="oneshot_clone",
                language_used=first_res.language_used,
                chunks_count=total_chunks,
                elapsed_ms=round(total_ms, 2),
                emotion=",".join(used_emotions) if used_emotions else None,
                emotion_mode=(
                    used_modes[0]
                    if len(used_modes) == 1
                    else ("mixed" if used_modes else None)
                ),
            )

        return await self._synthesize_voice_clone_oneshot_core(
            text=segments[0].text,
            ref_wav=ref_wav,
            ref_sr=ref_sr,
            ref_text=ref_text,
            x_vector_only_mode=x_vector_only_mode,
            language=language,
            speed=speed,
            gen_kwargs=gen_kwargs,
        )

    async def _synthesize_voice_clone_oneshot_core(
        self,
        text: str,
        ref_wav: np.ndarray,
        ref_sr: int,
        ref_text: Optional[str] = None,
        x_vector_only_mode: Optional[bool] = None,
        language: str = "Auto",
        speed: float = 1.0,
        gen_kwargs: Optional[Dict[str, Any]] = None,
    ) -> SynthesisResult:
        clean_ref_text = ref_text.strip() if ref_text and ref_text.strip() else None
        use_xvec = (
            bool(x_vector_only_mode)
            if x_vector_only_mode is not None
            else (clean_ref_text is None)
        )
        if not use_xvec and not clean_ref_text:
            raise ValueError(
                "ref_text is required when x_vector_only_mode=false. Provide ref_text or set x_vector_only_mode=true."
            )

        qwen_lang = self._normalize_qwen_language(language, for_indonesian_model=False)
        chunks = split_text_chunks(text, max_chars=self.settings.chunk_max_chars)
        if not chunks:
            raise ValueError("Input text is empty after normalization.")

        t0 = time.perf_counter()

        def _infer() -> Tuple[np.ndarray, int]:
            tts = self.get_model("voice_clone")
            # Build reusable prompt once across all chunks for speed & voice consistency
            prompt = tts.create_voice_clone_prompt(
                ref_audio=(ref_wav, ref_sr),
                ref_text=clean_ref_text,
                x_vector_only_mode=use_xvec,
            )
            wav_parts: List[np.ndarray] = []
            sample_rate = 24000
            extra = dict(gen_kwargs or {})

            for chunk in chunks:
                wavs, sr = tts.generate_voice_clone(
                    text=chunk,
                    language=qwen_lang,
                    voice_clone_prompt=prompt,
                    **extra,
                )
                sample_rate = int(sr)
                wav_parts.append(wavs[0])

            combined = stitch_audio_chunks(
                wav_parts, sample_rate, pause_ms=self.settings.chunk_pause_ms
            )
            combined = adjust_speed(combined, sample_rate, speed)
            return combined, sample_rate

        wav, sr = await self._run_serialized(_infer)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SynthesisResult(
            wav=wav,
            sample_rate=sr,
            model_key="voice_clone",
            model_id=self.model_ids["voice_clone"],
            speaker_or_voice="oneshot_clone",
            language_used=qwen_lang,
            chunks_count=len(chunks),
            elapsed_ms=elapsed_ms,
        )

    def get_catalog(self) -> Dict[str, Any]:
        loaded = set(self.loaded_models)
        return {
            "models": [
                {
                    "id": "qwen3-custom-voice",
                    "key": "custom_voice",
                    "huggingface_repo": self.model_ids["custom_voice"],
                    "capabilities": ["custom_voice", "style_instruct", "multilingual"],
                    "loaded": "custom_voice" in loaded,
                    "speakers": CUSTOM_VOICE_SPEAKERS,
                    "languages": list(dict.fromkeys(QWEN_LANGUAGE_MAP.values())),
                },
                {
                    "id": "qwen3-indonesian",
                    "key": "indonesian",
                    "huggingface_repo": self.model_ids["indonesian"],
                    "capabilities": ["custom_voice", "indonesian"],
                    "loaded": "indonesian" in loaded,
                    "speakers": INDONESIAN_SPEAKERS,
                    "languages": ["Indonesian", "Auto"],
                },
                {
                    "id": "qwen3-voice-clone",
                    "key": "voice_clone",
                    "huggingface_repo": self.model_ids["voice_clone"],
                    "capabilities": [
                        "voice_clone_oneshot",
                        "voice_clone_profiles",
                        "icl_mode",
                        "x_vector_only_mode",
                    ],
                    "loaded": "voice_clone" in loaded,
                    "registered_voices_count": len(self.voice_store.list_all()),
                    "languages": ["Auto", "Indonesian", *list(dict.fromkeys(QWEN_LANGUAGE_MAP.values()))[1:]],
                },
            ]
        }
