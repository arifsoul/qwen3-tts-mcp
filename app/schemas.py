"""Pydantic v2 request and response schemas for the Qwen3-TTS API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

AudioFormat = Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"]
ModelAlias = Literal[
    "auto",
    "custom_voice",
    "qwen3-custom-voice",
    "indonesian",
    "qwen3-indonesian",
    "voice_clone",
    "qwen3-voice-clone",
    "tts-1",
    "tts-1-hd",
]


class GenerationParams(BaseModel):
    """Optional decoding hyperparameters forwarded to Qwen3-TTS."""

    temperature: Optional[float] = Field(default=None, ge=0.05, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1, le=200)
    repetition_penalty: Optional[float] = Field(default=None, ge=0.8, le=2.0)
    max_new_tokens: Optional[int] = Field(default=None, ge=64, le=8192)
    do_sample: Optional[bool] = Field(default=None)

    def to_kwargs(self) -> Dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class CustomVoiceRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to synthesize.")
    model: Optional[str] = Field(
        default="auto",
        description=(
            "Target model alias: 'auto', 'qwen3-custom-voice', or 'qwen3-indonesian'."
        ),
    )
    speaker: Optional[str] = Field(
        default=None,
        description=(
            "Speaker name. For Indonesian: 'indonesian_speaker'. "
            "For CustomVoice: Vivian, Serena, Uncle_Fu, Dylan, Eric, Ryan, Aiden, Ono_Anna, Sohee."
        ),
    )
    language: str = Field(
        default="Auto",
        description=(
            "Language code or name (e.g. 'id', 'Indonesian', 'English', 'Chinese', 'Auto')."
        ),
    )
    instruct: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Optional natural-language style/emotion instruction (supported by 1.7B CustomVoice).",
    )
    emotion: Optional[str] = Field(
        default=None,
        max_length=100,
        description=(
            "Emotion/expression, e.g. 'happy', 'sedih', 'marah', or a blend 'sad+hopeful'. "
            "See GET /v1/emotions. Works for Indonesian text too."
        ),
    )
    intensity: Optional[str] = Field(default=None, description="'low', 'medium' (default) or 'high'.")
    emotion_mode: str = Field(
        default="auto",
        description="'auto' (cloned voice -> variant/prosody, built-in -> instruct) or 'instruct' (force real emotion via CustomVoice).",
    )
    response_format: AudioFormat = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    generation: Optional[GenerationParams] = None


class VoiceCloneJSONRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Target text to speak in the cloned voice.")
    language: str = Field(
        default="Auto",
        description="Target language ('Auto', 'Indonesian', 'English', 'Chinese', etc.).",
    )
    voice_id: Optional[str] = Field(
        default=None,
        description="ID of a previously registered voice profile from POST /v1/voices.",
    )
    ref_audio_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded reference audio (WAV/MP3/OGG/FLAC/M4A; 3-15s recommended).",
    )
    ref_audio_url: Optional[str] = Field(
        default=None,
        description="Public HTTP(S) URL to a reference audio clip.",
    )
    ref_text: Optional[str] = Field(
        default=None,
        max_length=2000,
        description=(
            "Transcript of the reference audio for highest-quality ICL voice cloning. "
            "If omitted and auto_transcribe is enabled, the server automatically transcribes "
            "the reference audio with Whisper to enable ICL mode."
        ),
    )
    x_vector_only_mode: Optional[bool] = Field(
        default=None,
        description="Force x-vector only cloning (skips auto-transcription, slightly lower similarity).",
    )
    auto_transcribe: Optional[bool] = Field(
        default=None,
        description="Override server default for Whisper auto-transcription when ref_text is omitted.",
    )
    emotion: Optional[str] = Field(default=None, max_length=100, description="Emotion for voice cloning (uses '<name>_<emotion>' variant or two-stage OpenVoice v2 tone conversion).")
    intensity: Optional[str] = Field(default=None)
    emotion_mode: str = Field(
        default="auto",
        description="'auto', 'tone_convert', 'instruct', or 'prosody'.",
    )
    response_format: AudioFormat = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    generation: Optional[GenerationParams] = None

    @model_validator(mode="after")
    def _validate_reference_source(self) -> "VoiceCloneJSONRequest":
        sources = [
            bool(self.voice_id),
            bool(self.ref_audio_base64),
            bool(self.ref_audio_url),
        ]
        if sum(sources) != 1:
            raise ValueError(
                "Provide exactly one of 'voice_id', 'ref_audio_base64', or 'ref_audio_url'."
            )
        return self


class UnifiedSynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    model: str = Field(default="auto")
    voice: Optional[str] = Field(
        default=None,
        description="Built-in speaker name OR registered cloned voice_id.",
    )
    language: str = Field(default="Auto")
    instruct: Optional[str] = Field(default=None, max_length=500)
    emotion: Optional[str] = Field(
        default=None,
        max_length=100,
        description=(
            "Emotion/expression, e.g. 'happy', 'sedih', 'marah', or a blend 'sad+hopeful'. "
            "See GET /v1/emotions. Works for Indonesian text too."
        ),
    )
    intensity: Optional[str] = Field(default=None, description="'low', 'medium' (default) or 'high'.")
    emotion_mode: str = Field(
        default="auto",
        description="'auto' (cloned voice -> variant/prosody, built-in -> instruct) or 'instruct' (force real emotion via CustomVoice).",
    )
    response_format: AudioFormat = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    generation: Optional[GenerationParams] = None


class OpenAISpeechRequest(BaseModel):
    """OpenAI-compatible /v1/audio/speech request payload."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(
        default="qwen3-custom-voice",
        description="Supports 'qwen3-indonesian', 'qwen3-custom-voice', 'qwen3-voice-clone', 'tts-1', 'tts-1-hd', or 'auto'.",
    )
    input: str = Field(..., min_length=1, description="Text to synthesize.")
    voice: str = Field(
        default="Vivian",
        description="Speaker name, OpenAI alias (alloy/echo/fable/onyx/nova/shimmer), 'indonesian_speaker', or a registered voice_id.",
    )
    response_format: AudioFormat = Field(default="mp3")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    language: Optional[str] = Field(default=None)
    instructions: Optional[str] = Field(default=None, max_length=500)
    emotion: Optional[str] = Field(
        default=None,
        max_length=100,
        description=(
            "Emotion/expression, e.g. 'happy', 'sedih', 'marah', or a blend 'sad+hopeful'. "
            "See GET /v1/emotions. Works for Indonesian text too."
        ),
    )
    intensity: Optional[str] = Field(default=None, description="'low', 'medium' (default) or 'high'.")
    emotion_mode: str = Field(
        default="auto",
        description="'auto' (cloned voice -> variant/prosody, built-in -> instruct) or 'instruct' (force real emotion via CustomVoice).",
    )


class VoiceProfileResponse(BaseModel):
    voice_id: str
    name: str
    description: Optional[str] = None
    language: str = "Auto"
    ref_text: Optional[str] = None
    x_vector_only_mode: bool = False
    duration_seconds: float
    sample_rate: int
    created_at: str


class VoiceListResponse(BaseModel):
    voices: List[VoiceProfileResponse]
    total: int


class CreateVoiceJSONRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = Field(default=None, max_length=500)
    language: str = Field(default="Auto")
    ref_text: Optional[str] = Field(default=None, max_length=2000)
    x_vector_only_mode: Optional[bool] = Field(default=None)
    auto_transcribe: Optional[bool] = Field(default=None)
    ref_audio_base64: Optional[str] = Field(default=None)
    ref_audio_url: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def _validate_source(self) -> "CreateVoiceJSONRequest":
        if bool(self.ref_audio_base64) == bool(self.ref_audio_url):
            raise ValueError(
                "Provide exactly one of 'ref_audio_base64' or 'ref_audio_url'."
            )
        return self


class VoiceTranscribeRequest(BaseModel):
    language: Optional[str] = Field(
        default=None,
        description="Optional language hint for Whisper (e.g. 'id', 'Indonesian', 'English', 'Auto').",
    )


class APIKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    role: Literal["client", "admin"] = Field(default="client")
    rate_limit_rpm: Optional[int] = Field(default=None, ge=1, le=10000)


class APIKeyRecordPublic(BaseModel):
    key_id: str
    name: str
    role: Literal["client", "admin"]
    prefix: str
    created_at: str
    revoked: bool = False
    rate_limit_rpm: Optional[int] = None


class APIKeyCreateResponse(APIKeyRecordPublic):
    api_key: str = Field(
        ..., description="Plaintext API key (shown only once at creation)."
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    backend: str
    device: str
    cuda_available: bool
    gpu_name: Optional[str] = None
    vram_allocated_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    loaded_models: List[str]
    registered_voices: int
    active_inferences: int
    queued_inferences: int
