"""Acoustic emotion & prosody DSP shaping for voices without native `instruct`
(e.g., Indonesian 0.6B model and cloned preset voices), keeping speaker identity
and native Indonesian accent 100% intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from app.core.audio import adjust_speed
from app.core.emotions import (
    _INTENSITY_SPEED_WEIGHT,
    parse_emotions,
    resolve_intensity,
)


@dataclass(frozen=True)
class EmotionDSPProfile:
    pitch_semitones: float = 0.0
    gain_db: float = 0.0
    lowpass_hz: Optional[float] = None
    highpass_hz: Optional[float] = None
    tremolo_hz: float = 0.0
    tremolo_depth: float = 0.0
    breath_noise: float = 0.0


# Acoustic profiles keyed by canonical emotion id.
_DSP_PROFILES = {
    # Positive
    "happy": EmotionDSPProfile(pitch_semitones=1.4, gain_db=1.0),
    "excited": EmotionDSPProfile(pitch_semitones=2.1, gain_db=2.0),
    "joyful": EmotionDSPProfile(pitch_semitones=1.8, gain_db=1.5),
    "laughing": EmotionDSPProfile(pitch_semitones=2.0, gain_db=1.0, tremolo_hz=7.0, tremolo_depth=0.14),
    "amused": EmotionDSPProfile(pitch_semitones=1.0, gain_db=0.5),
    "proud": EmotionDSPProfile(pitch_semitones=-0.4, gain_db=1.2),
    "grateful": EmotionDSPProfile(pitch_semitones=0.4, gain_db=-0.5, lowpass_hz=6500.0),
    "loving": EmotionDSPProfile(pitch_semitones=0.5, gain_db=-1.5, lowpass_hz=5500.0),
    "hopeful": EmotionDSPProfile(pitch_semitones=0.8, gain_db=0.5),
    "relieved": EmotionDSPProfile(pitch_semitones=-0.3, gain_db=-1.0, lowpass_hz=6200.0),
    "surprised": EmotionDSPProfile(pitch_semitones=2.5, gain_db=1.8),
    # Negative
    "sad": EmotionDSPProfile(pitch_semitones=-1.5, gain_db=-2.0, lowpass_hz=5000.0),
    "crying": EmotionDSPProfile(pitch_semitones=-1.2, gain_db=-2.5, lowpass_hz=4800.0, tremolo_hz=5.5, tremolo_depth=0.22),
    "angry": EmotionDSPProfile(pitch_semitones=0.9, gain_db=3.0, highpass_hz=120.0),
    "annoyed": EmotionDSPProfile(pitch_semitones=0.5, gain_db=1.2),
    "frustrated": EmotionDSPProfile(pitch_semitones=-0.5, gain_db=1.5),
    "disappointed": EmotionDSPProfile(pitch_semitones=-1.3, gain_db=-1.8, lowpass_hz=5200.0),
    "scared": EmotionDSPProfile(pitch_semitones=1.8, gain_db=-1.0, tremolo_hz=6.5, tremolo_depth=0.18),
    "nervous": EmotionDSPProfile(pitch_semitones=1.1, gain_db=-0.8, tremolo_hz=5.8, tremolo_depth=0.12),
    "lonely": EmotionDSPProfile(pitch_semitones=-1.6, gain_db=-2.5, lowpass_hz=4800.0),
    "guilty": EmotionDSPProfile(pitch_semitones=-1.0, gain_db=-2.5, lowpass_hz=5200.0),
    "disgusted": EmotionDSPProfile(pitch_semitones=-0.7, gain_db=0.5),
    "jealous": EmotionDSPProfile(pitch_semitones=0.4, gain_db=0.5),
    "sarcastic": EmotionDSPProfile(pitch_semitones=-0.3, gain_db=0.0),
    "contemptuous": EmotionDSPProfile(pitch_semitones=-0.9, gain_db=0.5),
    # Calm / neutral
    "neutral": EmotionDSPProfile(),
    "calm": EmotionDSPProfile(pitch_semitones=-0.6, gain_db=-1.0, lowpass_hz=6000.0),
    "soothing": EmotionDSPProfile(pitch_semitones=-0.8, gain_db=-2.0, lowpass_hz=5000.0),
    "whisper": EmotionDSPProfile(pitch_semitones=0.3, gain_db=-6.5, highpass_hz=280.0, lowpass_hz=4500.0, breath_noise=0.015),
    "sleepy": EmotionDSPProfile(pitch_semitones=-1.8, gain_db=-3.0, lowpass_hz=4500.0),
    "serious": EmotionDSPProfile(pitch_semitones=-1.1, gain_db=0.8),
    "thoughtful": EmotionDSPProfile(pitch_semitones=-0.8, gain_db=-1.0, lowpass_hz=5600.0),
    # Styles
    "professional": EmotionDSPProfile(pitch_semitones=-0.3, gain_db=0.5),
    "friendly": EmotionDSPProfile(pitch_semitones=0.8, gain_db=0.5),
    "confident": EmotionDSPProfile(pitch_semitones=-0.5, gain_db=1.5),
    "storytelling": EmotionDSPProfile(pitch_semitones=-0.3, gain_db=0.5),
    "dramatic": EmotionDSPProfile(pitch_semitones=-0.6, gain_db=1.8),
    "news_anchor": EmotionDSPProfile(pitch_semitones=-0.4, gain_db=1.2, highpass_hz=100.0),
    "commanding": EmotionDSPProfile(pitch_semitones=-1.3, gain_db=2.2),
    "urgent": EmotionDSPProfile(pitch_semitones=1.6, gain_db=2.0),
    "shouting": EmotionDSPProfile(pitch_semitones=1.4, gain_db=4.0, highpass_hz=140.0),
    "sing_song": EmotionDSPProfile(pitch_semitones=1.5, gain_db=0.5, tremolo_hz=4.0, tremolo_depth=0.08),
    "cute": EmotionDSPProfile(pitch_semitones=2.4, gain_db=0.5),
    "mysterious": EmotionDSPProfile(pitch_semitones=-1.7, gain_db=-2.2, lowpass_hz=4600.0),
    "sassy": EmotionDSPProfile(pitch_semitones=1.0, gain_db=1.0),
    "motivational": EmotionDSPProfile(pitch_semitones=0.8, gain_db=2.0),
    "empathetic": EmotionDSPProfile(pitch_semitones=-0.5, gain_db=-1.2, lowpass_hz=5600.0),
}


def _blend_profiles(emotion_ids: Iterable[str], weight: float) -> EmotionDSPProfile:
    profs: List[EmotionDSPProfile] = [
        _DSP_PROFILES.get(eid, EmotionDSPProfile()) for eid in emotion_ids
    ]
    if not profs:
        return EmotionDSPProfile()
    n = float(len(profs))
    pitch = sum(p.pitch_semitones for p in profs) / n * weight
    gain = sum(p.gain_db for p in profs) / n * weight
    lps = [p.lowpass_hz for p in profs if p.lowpass_hz is not None]
    hps = [p.highpass_hz for p in profs if p.highpass_hz is not None]
    trem_hz = max(p.tremolo_hz for p in profs)
    trem_depth = min(0.35, sum(p.tremolo_depth for p in profs) / n * weight)
    breath = min(0.03, sum(p.breath_noise for p in profs) / n * weight)
    return EmotionDSPProfile(
        pitch_semitones=pitch,
        gain_db=gain,
        lowpass_hz=(sum(lps) / len(lps)) if lps else None,
        highpass_hz=(sum(hps) / len(hps)) if hps else None,
        tremolo_hz=trem_hz,
        tremolo_depth=trem_depth,
        breath_noise=breath,
    )


def apply_emotion_dsp(
    wav: np.ndarray,
    sample_rate: int,
    emotion: str,
    intensity: Optional[str] = None,
    base_speed: float = 1.0,
    apply_speed: bool = True,
) -> np.ndarray:
    """Apply expressive pitch, timbre EQ, tremolo, dynamics, and tempo shaping
    while preserving the speaker's voice identity and Indonesian accent.
    """
    ems = parse_emotions(emotion)
    level = resolve_intensity(intensity)
    weight = _INTENSITY_SPEED_WEIGHT[level]
    prof = _blend_profiles([e.id for e in ems], weight)

    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if len(arr) < 128:
        return arr

    # 1. Pitch shift (formant/timbre preserved as closely as possible via librosa phase vocoder)
    if abs(prof.pitch_semitones) >= 0.15:
        arr = librosa.effects.pitch_shift(
            arr, sr=sample_rate, n_steps=float(prof.pitch_semitones), bins_per_octave=12
        ).astype(np.float32)

    # 2. Spectral EQ (warmth for sad/whisper/soothing, clarity for angry/whisper)
    nyq = 0.5 * float(sample_rate)
    if prof.highpass_hz is not None and 20.0 < prof.highpass_hz < nyq * 0.85:
        sos = butter(2, prof.highpass_hz / nyq, btype="highpass", output="sos")
        arr = sosfilt(sos, arr).astype(np.float32)
    if prof.lowpass_hz is not None and 200.0 < prof.lowpass_hz < nyq * 0.9:
        sos = butter(2, prof.lowpass_hz / nyq, btype="lowpass", output="sos")
        arr = sosfilt(sos, arr).astype(np.float32)

    # 3. Subtle breathiness for whisper
    if prof.breath_noise > 0.0:
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, prof.breath_noise, size=len(arr)).astype(np.float32)
        env = np.minimum(1.0, np.abs(arr) * 8.0 + 0.1).astype(np.float32)
        arr = arr + noise * env

    # 4. Tremolo for crying / scared / nervous / laughing
    if prof.tremolo_depth > 0.0 and prof.tremolo_hz > 0.0:
        t = np.arange(len(arr), dtype=np.float32) / float(sample_rate)
        lfo = 1.0 - prof.tremolo_depth * 0.5 * (1.0 - np.sin(2.0 * np.pi * prof.tremolo_hz * t))
        arr = (arr * lfo).astype(np.float32)

    # 5. Gain / dynamics
    if abs(prof.gain_db) >= 0.1:
        gain = float(10.0 ** (prof.gain_db / 20.0))
        arr = (arr * gain).astype(np.float32)

    # 6. Tempo (if not already applied during base synthesis)
    if apply_speed:
        factor = 1.0
        for e in ems:
            factor *= 1.0 + (e.speed - 1.0) * weight / len(ems)
        eff_speed = max(0.5, min(2.0, base_speed * factor))
        arr = adjust_speed(arr, sample_rate, eff_speed)

    # Peak protection
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak > 0.98:
        arr = (arr / peak) * 0.95
    return arr.astype(np.float32)
