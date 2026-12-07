"""Tests for emotion/expression support, inline [emotion] tags, and two-stage tone conversion (mock backend)."""

from __future__ import annotations

import pytest

from app.core.emotions import (
    build_instruct,
    get_emotion,
    list_emotions,
    parse_emotions,
    parse_tagged_segments,
    prosody_speed,
    resolve_intensity,
)
from tests.test_api import _make_sample_wav_bytes, client_and_keys  # noqa: F401


def test_catalog_size_and_indonesian_aliases():
    assert len(list_emotions()) >= 40
    assert get_emotion("sedih").id == "sad"
    assert get_emotion("Marah").id == "angry"
    assert get_emotion("berbisik").id == "whisper"
    assert get_emotion("news anchor").id == "news_anchor"
    with pytest.raises(ValueError):
        get_emotion("nonexistent")


def test_blend_intensity_and_instruct():
    assert [e.id for e in parse_emotions("sedih+berharap")] == ["sad", "hopeful"]
    assert resolve_intensity("tinggi") == "high"
    text = build_instruct("sad", "high", "slow down at the end")
    assert "sad" in text and "slow down" in text and len(text) <= 500
    assert build_instruct(None) is None
    assert prosody_speed("sad", "medium", 1.0) < 1.0 < prosody_speed("urgent", "medium", 1.0)
    assert prosody_speed(None, None, 1.2) == 1.2


def test_inline_emotion_tag_parser():
    segs, used = parse_tagged_segments(
        "[sedih:tinggi] Aku kecewa. [tertawa] Haha! [/] Normal lagi."
    )
    assert used is True
    assert [(s.text, s.emotion, s.intensity) for s in segs] == [
        ("Aku kecewa.", "sad", "high"),
        ("Haha!", "laughing", None),
        ("Normal lagi.", None, None),
    ]

    # Unknown bracketed text is preserved as literal text
    segs2, used2 = parse_tagged_segments("Catatan [1] pada menit [00:12].")
    assert used2 is False
    assert len(segs2) == 1 and "[1]" in segs2[0].text and "[00:12]" in segs2[0].text


def test_emotions_endpoint_and_indonesian_emotion_keeps_native_accent(client_and_keys):  # noqa: F811
    client, api_key, _ = client_and_keys
    h = {"Authorization": f"Bearer {api_key}"}
    r = client.get("/v1/emotions", headers=h)
    assert r.status_code == 200 and r.json()["total"] >= 40
    assert "inline_tag_syntax" in r.json()

    r = client.post(
        "/v1/tts/custom-voice",
        headers=h,
        json={"text": "Aku sangat sedih hari ini.", "language": "id", "emotion": "sedih", "intensity": "high"},
    )
    assert r.status_code == 200
    assert r.headers["X-TTS-Model"] == "indonesian"
    assert r.headers["X-TTS-Emotion"] == "sad"
    assert r.headers["X-TTS-Emotion-Mode"] == "prosody_dsp"

    plain = client.post("/v1/tts/custom-voice", headers=h, json={"text": "Halo dunia.", "language": "id"})
    assert plain.headers["X-TTS-Model"] == "indonesian"
    assert "X-TTS-Emotion" not in plain.headers

    bad = client.post("/v1/tts/custom-voice", headers=h, json={"text": "x", "emotion": "zzz"})
    assert bad.status_code == 400


def test_inline_tags_across_languages(client_and_keys):  # noqa: F811
    client, api_key, _ = client_and_keys
    h = {"Authorization": f"Bearer {api_key}"}

    for lang, expected_mode, text in [
        ("id", "prosody_dsp", "[sedih] Aku kecewa. [tertawa] Haha! [/] Biasa lagi."),
        ("English", "instruct", "[happy:high] What a great day! [whisper] Keep it secret."),
        ("Japanese", "instruct", "[excited] すごいですね！"),
    ]:
        r = client.post(
            "/v1/tts/synthesize",
            headers=h,
            json={"text": text, "language": lang},
        )
        assert r.status_code == 200, r.text
        assert "X-TTS-Emotion" in r.headers
        assert r.headers["X-TTS-Emotion-Mode"] == expected_mode


def test_clone_voice_emotion_consistent_preset_and_overrides(client_and_keys):  # noqa: F811
    client, api_key, _ = client_and_keys
    h = {"Authorization": f"Bearer {api_key}"}
    wav = _make_sample_wav_bytes(5.0)
    for name in ("bram", "bram_sad"):
        r = client.post(
            "/v1/voices",
            headers=h,
            data={"name": name, "ref_text": "tes", "language": "Indonesian"},
            files={"ref_audio": (f"{name}.wav", wav, "audio/wav")},
        )
        assert r.status_code in (200, 201), r.text

    # Registered sibling variant takes priority in auto mode
    r = client.post("/v1/tts/voice-clone", headers=h, json={"text": "Halo.", "voice_id": "bram", "emotion": "sad"})
    assert r.status_code == 200 and r.headers["X-TTS-Emotion-Mode"] == "voice_variant"

    # Without sibling variant, auto mode keeps the exact preset voice + prosody_dsp (never mixed!)
    r = client.post("/v1/tts/voice-clone", headers=h, json={"text": "Halo.", "voice_id": "bram", "emotion": "angry"})
    assert r.status_code == 200
    assert r.headers["X-TTS-Model"] == "voice_clone"
    assert r.headers["X-TTS-Emotion-Mode"] == "prosody_dsp"

    # Inline tags on cloned preset voice keep the exact same voice across tagged & neutral segments
    r = client.post(
        "/v1/tts/voice-clone",
        headers=h,
        json={"text": "[marah] Jangan ganggu! [/] Baiklah.", "voice_id": "bram", "language": "id"},
    )
    assert r.status_code == 200
    assert r.headers["X-TTS-Model"] == "voice_clone"
    assert r.headers["X-TTS-Emotion"] == "angry"
    assert r.headers["X-TTS-Emotion-Mode"] == "prosody_dsp"

    # Explicit tone_convert / prosody / instruct overrides still work
    r = client.post(
        "/v1/tts/voice-clone",
        headers=h,
        json={"text": "Halo.", "voice_id": "bram", "emotion": "angry", "emotion_mode": "tone_convert"},
    )
    assert r.status_code == 200 and r.headers["X-TTS-Emotion-Mode"] == "tone_convert"

    r = client.post(
        "/v1/tts/voice-clone",
        headers=h,
        json={"text": "Halo.", "voice_id": "bram", "emotion": "angry", "emotion_mode": "prosody"},
    )
    assert r.status_code == 200 and r.headers["X-TTS-Emotion-Mode"] == "prosody"

    r = client.post(
        "/v1/tts/custom-voice",
        headers=h,
        json={"text": "Halo.", "speaker": "bram", "emotion": "angry", "emotion_mode": "instruct"},
    )
    assert r.status_code == 200 and r.headers["X-TTS-Emotion-Mode"] == "instruct"
