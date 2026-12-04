"""Comprehensive pytest suite for Qwen3-TTS Production Runtime (uses mock backend)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.text_chunker import split_text_chunks
from app.main import create_app


def _make_sample_wav_bytes(duration_sec: float = 2.0, sr: int = 24000) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    wav = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def client_and_keys(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        TTS_ENGINE_BACKEND="mock",
        TTS_PRELOAD_MODELS="indonesian,custom_voice",
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_SECRETS_DIR=str(tmp_path / "data" / "secrets"),
        TTS_VOICES_DIR=str(tmp_path / "data" / "voices"),
        TTS_AUTH_ENABLED=True,
        TTS_RATE_LIMIT_RPM=120,
        TTS_RATE_LIMIT_BURST=30,
        TTS_CHUNK_MAX_CHARS=100,
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        creds_path = settings.resolved_secrets_dir / "bootstrap_credentials.json"
        creds = json.loads(creds_path.read_text(encoding="utf-8"))
        yield client, creds["api_key"], creds["admin_api_key"]


def test_health_and_ready_public(client_and_keys):
    client, _, _ = client_and_keys
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend"] == "mock"
    assert set(body["loaded_models"]) == {"indonesian", "custom_voice"}

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True


def test_auth_enforcement(client_and_keys):
    client, api_key, _ = client_and_keys

    # Missing key -> 401
    r = client.get("/v1/models")
    assert r.status_code == 401

    # Invalid key -> 401
    r = client.get("/v1/models", headers={"Authorization": "Bearer qtts_invalid"})
    assert r.status_code == 401

    # Valid Bearer key -> 200
    r = client.get("/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    assert r.status_code == 200
    model_ids = [m["id"] for m in r.json()["models"]]
    assert "qwen3-indonesian" in model_ids
    assert "qwen3-custom-voice" in model_ids
    assert "qwen3-voice-clone" in model_ids

    # Valid X-API-Key header -> 200
    r = client.get("/v1/speakers", headers={"X-API-Key": api_key})
    assert r.status_code == 200
    assert "indonesian_speaker" in r.json()["indonesian"]
    assert "Vivian" in r.json()["custom_voice"]


def test_indonesian_auto_routing(client_and_keys):
    client, api_key, _ = client_and_keys
    headers = {"Authorization": f"Bearer {api_key}"}

    r = client.post(
        "/v1/tts/custom-voice",
        headers=headers,
        json={
            "text": "Selamat pagi Indonesia, ini adalah uji coba produksi.",
            "language": "id",
            "response_format": "wav",
        },
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["X-TTS-Model"] == "indonesian"
    assert r.headers["X-TTS-Model-Repo"] == "alkhrzmy/qwen3-tts-0.6b-indonesian"
    assert r.headers["X-TTS-Voice"] == "indonesian_speaker"
    assert r.headers["X-TTS-Language"] == "auto"
    assert len(r.content) > 1000


def test_custom_voice_and_multiformat_and_chunking(client_and_keys):
    client, api_key, _ = client_and_keys
    headers = {"Authorization": f"Bearer {api_key}"}

    long_text = (
        "Sentence one is here to test multi-chunk synthesis. "
        "Sentence two continues the paragraph smoothly with natural pauses. "
        "Sentence three ensures the chunker splits cleanly above the limit."
    )
    for fmt, expected_mime in [
        ("wav", "audio/wav"),
        ("mp3", "audio/mpeg"),
        ("flac", "audio/flac"),
        ("ogg", "audio/ogg"),
        ("pcm", "audio/pcm"),
    ]:
        r = client.post(
            "/v1/tts/custom-voice",
            headers=headers,
            json={
                "text": long_text,
                "speaker": "Ryan",
                "language": "English",
                "instruct": "Warm and energetic.",
                "response_format": fmt,
                "speed": 1.1,
            },
        )
        assert r.status_code == 200, f"Format {fmt} failed: {r.text}"
        assert r.headers["content-type"] == expected_mime
        assert r.headers["X-TTS-Model"] == "custom_voice"
        assert r.headers["X-TTS-Voice"] == "Ryan"
        assert int(r.headers["X-TTS-Chunks"]) >= 2
        assert len(r.content) > 500


def test_voice_clone_oneshot_upload_and_base64(client_and_keys):
    client, api_key, _ = client_and_keys
    headers = {"Authorization": f"Bearer {api_key}"}
    wav_bytes = _make_sample_wav_bytes(duration_sec=2.5)

    # 1. Multipart upload with ref_text (ICL mode)
    r = client.post(
        "/v1/tts/voice-clone/upload",
        headers=headers,
        data={
            "text": "Halo, ini hasil kloning suara sekali pakai.",
            "ref_text": "Ini contoh suara referensi saya.",
            "language": "Indonesian",
            "response_format": "wav",
        },
        files={"ref_audio": ("ref.wav", wav_bytes, "audio/wav")},
    )
    assert r.status_code == 200
    assert r.headers["X-TTS-Model"] == "voice_clone"
    assert r.headers["X-TTS-Language"] == "Auto"
    assert len(r.content) > 1000

    # 2. JSON base64 without ref_text (auto x_vector_only_mode)
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    r2 = client.post(
        "/v1/tts/voice-clone",
        headers=headers,
        json={
            "text": "Cloning without transcript using x-vector mode.",
            "ref_audio_base64": b64,
            "language": "English",
            "response_format": "wav",
        },
    )
    assert r2.status_code == 200
    assert r2.headers["X-TTS-Model"] == "voice_clone"


def test_voice_profile_crud_and_openai_speech_compat(client_and_keys):
    client, api_key, _ = client_and_keys
    headers = {"Authorization": f"Bearer {api_key}"}
    wav_bytes = _make_sample_wav_bytes(duration_sec=3.0)

    # Create persistent voice profile
    create = client.post(
        "/v1/voices",
        headers=headers,
        data={
            "name": "Suara Founder",
            "description": "Voice clone untuk narasi produk",
            "language": "Auto",
            "ref_text": "Selamat datang di layanan kami.",
        },
        files={"ref_audio": ("founder.wav", wav_bytes, "audio/wav")},
    )
    assert create.status_code == 201
    voice = create.json()
    voice_id = voice["voice_id"]
    assert voice["name"] == "Suara Founder"
    assert voice["x_vector_only_mode"] is False

    # List voices
    listing = client.get("/v1/voices", headers=headers)
    assert listing.status_code == 200
    assert listing.json()["total"] == 1

    # Synthesize via /v1/tts/voice-clone using voice_id
    r_clone = client.post(
        "/v1/tts/voice-clone",
        headers=headers,
        json={
            "text": "Halo semuanya, ini suara kloning tersimpan.",
            "voice_id": voice_id,
            "response_format": "wav",
        },
    )
    assert r_clone.status_code == 200
    assert r_clone.headers["X-TTS-Voice"] == voice_id

    # OpenAI-compatible /v1/audio/speech routed directly to cloned voice_id
    r_oai_clone = client.post(
        "/v1/audio/speech",
        headers=headers,
        json={
            "model": "tts-1",
            "voice": voice_id,
            "input": "Testing OpenAI SDK drop-in compatibility with cloned voice.",
            "response_format": "mp3",
        },
    )
    assert r_oai_clone.status_code == 200
    assert r_oai_clone.headers["X-TTS-Model"] == "voice_clone"
    assert r_oai_clone.headers["content-type"] == "audio/mpeg"

    # OpenAI-compatible /v1/audio/speech routed to Indonesian model
    r_oai_id = client.post(
        "/v1/audio/speech",
        headers=headers,
        json={
            "model": "qwen3-indonesian",
            "voice": "indonesian_speaker",
            "input": "Halo dari endpoint OpenAI compatible.",
            "response_format": "wav",
        },
    )
    assert r_oai_id.status_code == 200
    assert r_oai_id.headers["X-TTS-Model"] == "indonesian"

    # Delete voice profile
    deleted = client.delete(f"/v1/voices/{voice_id}", headers=headers)
    assert deleted.status_code == 200
    assert client.get(f"/v1/voices/{voice_id}", headers=headers).status_code == 404


def test_voice_register_auto_transcribe_and_retranscribe(client_and_keys):
    client, api_key, _ = client_and_keys
    headers = {"Authorization": f"Bearer {api_key}"}
    wav_bytes = _make_sample_wav_bytes(duration_sec=2.5)

    # 1. Register voice WITHOUT ref_text -> auto-transcribes & enables ICL mode
    r_auto = client.post(
        "/v1/voices",
        headers=headers,
        data={"name": "Auto Transcribed ID", "language": "Indonesian"},
        files={"ref_audio": ("indo.wav", wav_bytes, "audio/wav")},
    )
    assert r_auto.status_code == 201
    v_auto = r_auto.json()
    assert v_auto["ref_text"] is not None and len(v_auto["ref_text"]) > 5
    assert v_auto["x_vector_only_mode"] is False

    # 2. Register voice with x_vector_only_mode=true -> skips auto-transcribe
    r_xvec = client.post(
        "/v1/voices",
        headers=headers,
        data={
            "name": "XVec Voice",
            "language": "Indonesian",
            "x_vector_only_mode": "true",
        },
        files={"ref_audio": ("xvec.wav", wav_bytes, "audio/wav")},
    )
    assert r_xvec.status_code == 201
    v_xvec = r_xvec.json()
    assert v_xvec["ref_text"] is None
    assert v_xvec["x_vector_only_mode"] is True

    # 3. Upgrade existing x-vector voice via POST /v1/voices/{id}/transcribe -> ICL mode
    r_tr = client.post(
        f"/v1/voices/{v_xvec['voice_id']}/transcribe",
        headers=headers,
        json={"language": "id"},
    )
    assert r_tr.status_code == 200
    v_upgraded = r_tr.json()
    assert v_upgraded["ref_text"] is not None and len(v_upgraded["ref_text"]) > 5
    assert v_upgraded["x_vector_only_mode"] is False

    # 4. JSON base64 registration without ref_text -> also auto-transcribes
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    r_json = client.post(
        "/v1/voices/json",
        headers=headers,
        json={
            "name": "JSON Auto Voice",
            "language": "Indonesian",
            "ref_audio_base64": b64,
        },
    )
    assert r_json.status_code == 201
    v_json = r_json.json()
    assert v_json["ref_text"] is not None
    assert v_json["x_vector_only_mode"] is False


def test_admin_key_lifecycle(client_and_keys):
    client, api_key, admin_key = client_and_keys

    # Non-admin client key cannot access admin routes -> 403
    r_forbidden = client.get(
        "/v1/admin/keys", headers={"Authorization": f"Bearer {api_key}"}
    )
    assert r_forbidden.status_code == 403

    admin_headers = {"Authorization": f"Bearer {admin_key}"}
    # Create a new client key
    r_new = client.post(
        "/v1/admin/keys",
        headers=admin_headers,
        json={"name": "mobile-app", "role": "client", "rate_limit_rpm": 30},
    )
    assert r_new.status_code == 201
    new_data = r_new.json()
    new_key = new_data["api_key"]
    new_key_id = new_data["key_id"]

    # New key works
    assert (
        client.get("/v1/models", headers={"Authorization": f"Bearer {new_key}"}).status_code
        == 200
    )

    # Revoke key
    r_rev = client.delete(f"/v1/admin/keys/{new_key_id}", headers=admin_headers)
    assert r_rev.status_code == 200
    assert r_rev.json()["revoked"] is True

    # Revoked key is rejected immediately
    assert (
        client.get("/v1/models", headers={"Authorization": f"Bearer {new_key}"}).status_code
        == 401
    )


def test_text_chunker_boundaries():
    text = "Kalimat pertama selesai. Kalimat kedua juga cukup panjang untuk dipecah! Kalimat ketiga pendek."
    chunks = split_text_chunks(text, max_chars=55)
    assert len(chunks) >= 2
    assert all(len(c) <= 55 for c in chunks)
