"""OpenVoice v2 Tone Color Converter wrapper for applying target speaker timbre
onto expressive speech synthesized by Qwen3-TTS CustomVoice.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Optional, Tuple

import librosa
import numpy as np
import torch

logger = logging.getLogger("qwen3_tts.tone_converter")

OPENVOICE_V2_REPO = "myshell-ai/OpenVoiceV2"


class ToneColorConverterWrapper:
    """Lazy-loading OpenVoice v2 ToneColorConverter with in-memory speaker embedding cache."""

    def __init__(
        self,
        backend: str = "qwen",
        device: str = "cpu",
        repo_id: str = OPENVOICE_V2_REPO,
        tau: float = 0.3,
    ) -> None:
        self.backend = backend
        self.device = device
        self.repo_id = repo_id
        self.tau = tau

        self._lock = threading.RLock()
        self._model: Any = None
        self._hps: Any = None
        self._spectrogram_torch: Any = None
        self._se_cache: Dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if self.backend == "mock":
                self._model = "mock"
                return

            try:
                from openvoice.mel_processing import spectrogram_torch
                from openvoice.models import SynthesizerTrn
                from openvoice.utils import get_hparams_from_file
            except ImportError as exc:
                raise RuntimeError(
                    "OpenVoice is not installed. Run: "
                    "pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git"
                ) from exc

            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(self.repo_id, "converter/config.json")
            ckpt_path = hf_hub_download(self.repo_id, "converter/checkpoint.pth")

            hps = get_hparams_from_file(cfg_path)
            model = SynthesizerTrn(
                len(getattr(hps, "symbols", [])),
                hps.data.filter_length // 2 + 1,
                n_speakers=hps.data.n_speakers,
                **hps.model,
            ).to(self.device)
            model.eval()

            checkpoint_dict = torch.load(ckpt_path, map_location=torch.device(self.device))
            missing, unexpected = model.load_state_dict(checkpoint_dict["model"], strict=False)
            logger.info(
                "Loaded OpenVoice v2 ToneColorConverter from %s on %s (missing=%d, unexpected=%d)",
                self.repo_id,
                self.device,
                len(missing),
                len(unexpected),
            )
            self._hps = hps
            self._model = model
            self._spectrogram_torch = spectrogram_torch

    def _to_spec(self, wav: np.ndarray, sr: int) -> torch.Tensor:
        target_sr = int(self._hps.data.sampling_rate)
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if sr != target_sr:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr).astype(np.float32)

        # Ensure minimum length so STFT / ref_enc never fails on tiny utterances like "Ha!"
        min_samples = max(int(target_sr * 0.4), int(self._hps.data.filter_length) * 2)
        if len(arr) < min_samples:
            arr = np.pad(arr, (0, min_samples - len(arr)))

        y = torch.from_numpy(arr).float().unsqueeze(0).to(self.device)
        return self._spectrogram_torch(
            y,
            self._hps.data.filter_length,
            target_sr,
            self._hps.data.hop_length,
            self._hps.data.win_length,
            center=False,
        ).to(self.device)

    def extract_se_from_array(self, wav: np.ndarray, sr: int) -> Any:
        self._ensure_loaded()
        if self.backend == "mock":
            arr = np.asarray(wav, dtype=np.float32)
            return {"mock_se": float(np.mean(np.abs(arr))) if len(arr) else 0.1}

        spec = self._to_spec(wav, sr)
        with torch.no_grad():
            g = self._model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)
        return g.detach()

    def extract_se_from_file(self, audio_path: str, cache_key: Optional[str] = None) -> Any:
        self._ensure_loaded()
        if cache_key and cache_key in self._se_cache:
            return self._se_cache[cache_key]

        if self.backend == "mock":
            se = {"mock_se_key": cache_key or audio_path}
        else:
            import soundfile as sf

            wav, sr = sf.read(audio_path, dtype="float32")
            se = self.extract_se_from_array(wav, int(sr))

        if cache_key:
            self._se_cache[cache_key] = se
        return se

    def invalidate_cache(self, cache_key: str) -> None:
        self._se_cache.pop(cache_key, None)

    def convert(
        self,
        src_wav: np.ndarray,
        src_sr: int,
        tgt_se: Any,
        tau: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        """Convert timbre of `src_wav` to `tgt_se` while preserving pitch, rhythm, and emotion."""
        self._ensure_loaded()
        if self.backend == "mock":
            arr = np.asarray(src_wav, dtype=np.float32).copy()
            return arr, src_sr

        hps = self._hps
        target_sr = int(hps.data.sampling_rate)
        arr = np.asarray(src_wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if src_sr != target_sr:
            arr = librosa.resample(arr, orig_sr=src_sr, target_sr=target_sr).astype(np.float32)

        orig_len = len(arr)
        min_samples = max(int(target_sr * 0.4), int(hps.data.filter_length) * 2)
        if len(arr) < min_samples:
            arr_padded = np.pad(arr, (0, min_samples - len(arr)))
        else:
            arr_padded = arr

        y = torch.from_numpy(arr_padded).float().unsqueeze(0).to(self.device)
        spec = self._spectrogram_torch(
            y,
            hps.data.filter_length,
            target_sr,
            hps.data.hop_length,
            hps.data.win_length,
            center=False,
        ).to(self.device)
        spec_lengths = torch.LongTensor([spec.size(-1)]).to(self.device)

        with torch.no_grad():
            src_se = self._model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)
            converted = (
                self._model.voice_conversion(
                    spec,
                    spec_lengths,
                    sid_src=src_se,
                    sid_tgt=tgt_se,
                    tau=self.tau if tau is None else tau,
                )[0][0, 0]
                .data.cpu()
                .float()
                .numpy()
            )

        if len(converted) > orig_len > 0:
            converted = converted[:orig_len]

        # Resample back to src_sr (e.g. 24000 Hz) so it matches Qwen3-TTS output rate
        if target_sr != src_sr:
            converted = librosa.resample(
                converted, orig_sr=target_sr, target_sr=src_sr
            ).astype(np.float32)
        return converted.astype(np.float32), src_sr
