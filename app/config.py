"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Server
    app_name: str = Field(default="Qwen3-TTS Production API", alias="TTS_APP_NAME")
    env: str = Field(default="production", alias="TTS_ENV")
    host: str = Field(default="0.0.0.0", alias="TTS_HOST")
    port: int = Field(default=8000, alias="TTS_PORT")
    log_level: str = Field(default="INFO", alias="TTS_LOG_LEVEL")
    log_format: Literal["text", "json"] = Field(default="text", alias="TTS_LOG_FORMAT")
    cors_origins: str = Field(default="*", alias="TTS_CORS_ORIGINS")

    # Engine backend
    engine_backend: Literal["qwen", "mock"] = Field(
        default="qwen", alias="TTS_ENGINE_BACKEND"
    )

    # HuggingFace models
    custom_voice_model_id: str = Field(
        default="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        alias="TTS_CUSTOM_VOICE_MODEL_ID",
    )
    indonesian_model_id: str = Field(
        default="alkhrzmy/qwen3-tts-0.6b-indonesian",
        alias="TTS_INDONESIAN_MODEL_ID",
    )
    voice_clone_model_id: str = Field(
        default="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        alias="TTS_VOICE_CLONE_MODEL_ID",
    )
    auto_transcribe: bool = Field(default=True, alias="TTS_AUTO_TRANSCRIBE")
    whisper_model: str = Field(default="large-v3", alias="TTS_WHISPER_MODEL")
    whisper_device: str = Field(default="auto", alias="TTS_WHISPER_DEVICE")
    whisper_compute_type: str = Field(default="auto", alias="TTS_WHISPER_COMPUTE_TYPE")
    whisper_unload_after_use: bool = Field(
        default=True, alias="TTS_WHISPER_UNLOAD_AFTER_USE"
    )
    hf_token: Optional[str] = Field(default=None, alias="HF_TOKEN")
    hf_home: Path = Field(default=PROJECT_ROOT / "hf_cache", alias="HF_HOME")

    # Hardware / VRAM
    device: str = Field(default="auto", alias="TTS_DEVICE")
    dtype: str = Field(default="auto", alias="TTS_DTYPE")
    attn_implementation: str = Field(default="auto", alias="TTS_ATTN_IMPLEMENTATION")
    preload_models: str = Field(
        default="indonesian,custom_voice", alias="TTS_PRELOAD_MODELS"
    )
    max_loaded_models: int = Field(default=0, alias="TTS_MAX_LOADED_MODELS")

    # Concurrency & Safety
    max_concurrent_inference: int = Field(
        default=1, ge=1, alias="TTS_MAX_CONCURRENT_INFERENCE"
    )
    max_queue_size: int = Field(default=16, ge=1, alias="TTS_MAX_QUEUE_SIZE")
    inference_timeout_seconds: float = Field(
        default=180.0, ge=5.0, alias="TTS_INFERENCE_TIMEOUT_SECONDS"
    )
    max_text_length: int = Field(default=5000, ge=100, alias="TTS_MAX_TEXT_LENGTH")
    chunk_max_chars: int = Field(default=320, ge=80, alias="TTS_CHUNK_MAX_CHARS")
    chunk_pause_ms: int = Field(default=180, ge=0, alias="TTS_CHUNK_PAUSE_MS")
    max_upload_mb: int = Field(default=20, ge=1, alias="TTS_MAX_UPLOAD_MB")
    min_ref_audio_seconds: float = Field(
        default=1.0, ge=0.2, alias="TTS_MIN_REF_AUDIO_SECONDS"
    )
    max_ref_audio_seconds: float = Field(
        default=60.0, ge=3.0, alias="TTS_MAX_REF_AUDIO_SECONDS"
    )

    # Security & Rate Limiting
    auth_enabled: bool = Field(default=True, alias="TTS_AUTH_ENABLED")
    api_key: Optional[str] = Field(default=None, alias="TTS_API_KEY")
    admin_api_key: Optional[str] = Field(default=None, alias="TTS_ADMIN_API_KEY")
    rate_limit_rpm: int = Field(default=60, ge=1, alias="TTS_RATE_LIMIT_RPM")
    rate_limit_burst: int = Field(default=15, ge=1, alias="TTS_RATE_LIMIT_BURST")

    # Storage paths
    data_dir: Path = Field(default=PROJECT_ROOT / "data", alias="TTS_DATA_DIR")
    secrets_dir: Optional[Path] = Field(default=None, alias="TTS_SECRETS_DIR")
    voices_dir: Optional[Path] = Field(default=None, alias="TTS_VOICES_DIR")

    # Tunnel
    tunnel_provider: Literal["cloudflared", "cloudflared-named", "ngrok", "none"] = (
        Field(default="cloudflared", alias="TTS_TUNNEL_PROVIDER")
    )
    cloudflared_token: Optional[str] = Field(default=None, alias="CLOUDFLARED_TOKEN")
    public_url: Optional[str] = Field(default=None, alias="TTS_PUBLIC_URL")
    ngrok_authtoken: Optional[str] = Field(default=None, alias="NGROK_AUTHTOKEN")
    ngrok_domain: Optional[str] = Field(default=None, alias="NGROK_DOMAIN")

    @field_validator("data_dir", "hf_home", mode="before")
    @classmethod
    def _resolve_data_dir(cls, value: object) -> Path:
        raw = str(value).strip() if value is not None else ""
        if not raw:
            return (PROJECT_ROOT / "hf_cache").resolve()
        path = Path(raw)
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        return path

    @field_validator("secrets_dir", "voices_dir", mode="before")
    @classmethod
    def _resolve_optional_path(cls, value: object) -> Optional[Path]:
        if value is None or str(value).strip() == "":
            return None
        path = Path(str(value))
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        return path

    @property
    def resolved_secrets_dir(self) -> Path:
        return self.secrets_dir or (self.data_dir / "secrets")

    @property
    def resolved_voices_dir(self) -> Path:
        return self.voices_dir or (self.data_dir / "voices")

    @property
    def cors_origin_list(self) -> List[str]:
        raw = self.cors_origins.strip()
        if raw == "*" or not raw:
            return ["*"]
        return [item.strip() for item in raw.split(",") if item.strip()]

    @property
    def preload_model_list(self) -> List[str]:
        raw = self.preload_models.strip().lower()
        if not raw or raw in {"none", "off", "false", "0"}:
            return []
        if raw == "all":
            return ["indonesian", "custom_voice", "voice_clone"]
        allowed = {"custom_voice", "indonesian", "voice_clone"}
        return [m.strip() for m in raw.split(",") if m.strip() in allowed]

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_secrets_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_voices_dir.mkdir(parents=True, exist_ok=True)
        self.hf_home.mkdir(parents=True, exist_ok=True)
        (self.hf_home / "hub").mkdir(parents=True, exist_ok=True)
        try:
            self.resolved_secrets_dir.chmod(0o700)
        except OSError:
            pass

    def apply_hf_env(self) -> None:
        import os

        os.environ["HF_HOME"] = str(self.hf_home)
        os.environ["HF_HUB_CACHE"] = str(self.hf_home / "hub")
        if self.hf_token:
            os.environ["HF_TOKEN"] = self.hf_token


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
