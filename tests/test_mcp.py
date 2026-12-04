"""End-to-end tests for the thin MCP Server wrapper against the live FastAPI app."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import mcp_server.server as mcp_mod
from app.config import Settings
from app.main import create_app


def _write_sample_wav(path: Path, duration_sec: float = 2.0, sr: int = 24000) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    wav = (0.25 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    sf.write(path, wav, sr, format="WAV", subtype="PCM_16")
    return path


@pytest.fixture()
def mcp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(
        _env_file=None,
        TTS_ENGINE_BACKEND="mock",
        TTS_PRELOAD_MODELS="indonesian,custom_voice",
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_SECRETS_DIR=str(tmp_path / "data" / "secrets"),
        TTS_VOICES_DIR=str(tmp_path / "data" / "voices"),
        TTS_AUTH_ENABLED=True,
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as test_client:
        creds_path = settings.resolved_secrets_dir / "bootstrap_credentials.json"
        creds = json.loads(creds_path.read_text(encoding="utf-8"))
        api_key = creds["api_key"]

        monkeypatch.setenv("TTS_BASE_URL", "http://testserver")
        monkeypatch.setenv("TTS_API_KEY", api_key)
        monkeypatch.setenv("TTS_OUTPUT_DIR", str(tmp_path / "mcp_out"))

        # Route MCP wrapper's HTTP client directly into FastAPI TestClient
        monkeypatch.setattr(
            mcp_mod,
            "_build_client",
            lambda client_override=None: (
                test_client,
                False,
                {"Authorization": f"Bearer {api_key}"},
            ),
        )
        yield tmp_path


def test_mcp_tools_end_to_end(mcp_env: Path):
    # 1. Health
    health = mcp_mod.tts_health()
    assert health["status"] == "ok"
    assert health["backend"] == "mock"

    # 2. List models & speakers
    catalog = mcp_mod.tts_list_models_and_speakers()
    assert len(catalog["models"]) == 3
    assert "indonesian_speaker" in catalog["speakers"]["indonesian"]

    # 3. Indonesian TTS
    out_id = mcp_mod.tts_indonesian(
        text="Halo, ini pengujian MCP Bahasa Indonesia.",
        response_format="wav",
    )
    assert Path(out_id["saved_path"]).exists()
    assert out_id["model"] == "indonesian"
    assert out_id["bytes"] > 1000

    # 4. Multilingual CustomVoice + Style Instruct
    out_en = mcp_mod.tts_custom_voice(
        text="Hello from the MCP wrapper!",
        speaker="Ryan",
        language="English",
        instruct="Warm and clear.",
        response_format="mp3",
    )
    assert Path(out_en["saved_path"]).exists()
    assert out_en["model"] == "custom_voice"
    assert out_en["format"] == "mp3"

    # 5. Register voice profile + Voice Clone by ID + One-shot Voice Clone + Delete
    ref_wav = _write_sample_wav(mcp_env / "ref.wav")
    voice = mcp_mod.tts_register_voice(
        name="MCP Cloned Voice",
        ref_audio_path=str(ref_wav),
        ref_text="Halo ini audio referensi.",
        language="Auto",
    )
    voice_id = voice["voice_id"]
    assert voice_id.startswith("voice_")

    out_clone_id = mcp_mod.tts_voice_clone(
        text="Suara ini dihasilkan memakai voice_id melalui MCP.",
        voice_id=voice_id,
        response_format="wav",
    )
    assert Path(out_clone_id["saved_path"]).exists()
    assert out_clone_id["model"] == "voice_clone"
    assert out_clone_id["voice"] == voice_id

    out_clone_oneshot = mcp_mod.tts_voice_clone(
        text="One-shot cloning via MCP.",
        ref_audio_path=str(ref_wav),
        ref_text="Halo ini audio referensi.",
        response_format="wav",
    )
    assert Path(out_clone_oneshot["saved_path"]).exists()
    assert out_clone_oneshot["model"] == "voice_clone"

    deleted = mcp_mod.tts_delete_voice(voice_id)
    assert deleted["deleted"] is True

    # 6. Register voice via MCP WITHOUT ref_text -> auto-transcribed into ICL mode
    auto_voice = mcp_mod.tts_register_voice(
        name="MCP Auto Transcribed",
        ref_audio_path=str(ref_wav),
        language="Indonesian",
    )
    assert auto_voice["voice_id"].startswith("voice_")
    assert auto_voice["ref_text"] is not None and len(auto_voice["ref_text"]) > 5
    assert auto_voice["x_vector_only_mode"] is False

    # 7. Re-transcribe existing voice via MCP tool
    re_tr = mcp_mod.tts_transcribe_voice(
        voice_id=auto_voice["voice_id"],
        language="Indonesian",
    )
    assert re_tr["ref_text"] is not None
    assert re_tr["x_vector_only_mode"] is False

    assert mcp_mod.tts_delete_voice(auto_voice["voice_id"])["deleted"] is True


def test_mcp_dynamic_configure_and_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_file = tmp_path / "connection.json"
    monkeypatch.setenv("TTS_LOCAL_CONFIG_PATH", str(cfg_file))
    monkeypatch.delenv("TTS_BASE_URL", raising=False)
    monkeypatch.delenv("TTS_API_KEY", raising=False)
    monkeypatch.setattr(mcp_mod, "DEFAULT_CONN_FILE", tmp_path / "missing_conn.json")
    mcp_mod._RUNTIME_CONFIG.clear()

    # 1. Initially unconfigured
    initial = mcp_mod.tts_get_config()
    assert initial["configured"] is False

    # 2. Configure dynamically (strips trailing /docs) without verify
    res1 = mcp_mod.tts_configure(
        base_url="https://abc-123.ngrok-free.app/docs",
        api_key="qtts_live_secret_token_1234",
        save=True,
        verify=False,
    )
    assert res1["configured"] is True
    assert res1["base_url"] == "https://abc-123.ngrok-free.app"
    assert res1["api_key_set"] is True
    assert cfg_file.exists()

    # 3. Updating only base_url preserves previously saved api_key (typical ngrok restart)
    mcp_mod._RUNTIME_CONFIG.clear()
    res2 = mcp_mod.tts_configure(
        base_url="https://new-999.ngrok-free.app/",
        save=True,
        verify=False,
    )
    assert res2["base_url"] == "https://new-999.ngrok-free.app"
    assert res2["api_key_set"] is True
    resolved_url, resolved_key, _ = mcp_mod._resolve_connection()
    assert resolved_url == "https://new-999.ngrok-free.app"
    assert resolved_key == "qtts_live_secret_token_1234"

    # 4. Per-call override wins over saved config
    over_url, over_key, _ = mcp_mod._resolve_connection(
        base_url_override="https://oneshot.ngrok-free.app/health",
        api_key_override="qtts_live_override_key",
    )
    assert over_url == "https://oneshot.ngrok-free.app"
    assert over_key == "qtts_live_override_key"
    mcp_mod._RUNTIME_CONFIG.clear()
