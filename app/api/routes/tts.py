"""TTS synthesis endpoints: Unified, CustomVoice/Indonesian, Voice Cloning, and OpenAI-compatible."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import Response

from app.api.deps import (
    get_app_settings,
    get_model_manager,
    get_transcriber,
    require_api_key,
)
from app.config import Settings
from app.core.emotions import list_emotions
from app.core.audio import (
    AudioProcessingError,
    decode_base64_audio,
    encode_audio,
    fetch_url_audio,
    load_and_normalize_reference_audio,
)
from app.core.model_manager import (
    InferenceTimeoutError,
    ModelManager,
    QueueFullError,
    SynthesisResult,
)
from app.core.transcriber import AudioTranscriber
from app.schemas import (
    AudioFormat,
    CustomVoiceRequest,
    OpenAISpeechRequest,
    UnifiedSynthesizeRequest,
    VoiceCloneJSONRequest,
)

router = APIRouter(tags=["Text-to-Speech"], dependencies=[Depends(require_api_key)])


def _validate_text_length(text: str, settings: Settings) -> None:
    if len(text) > settings.max_text_length:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Text exceeds maximum allowed length of {settings.max_text_length} characters.",
        )


def _build_audio_response(
    request: Request,
    result: SynthesisResult,
    fmt: str,
) -> Response:
    audio_bytes, mime = encode_audio(result.wav, result.sample_rate, fmt=fmt)
    headers = {
        "Content-Disposition": f'inline; filename="speech.{fmt}"',
        "X-TTS-Model": result.model_key,
        "X-TTS-Model-Repo": result.model_id,
        "X-TTS-Voice": result.speaker_or_voice,
        "X-TTS-Language": result.language_used,
        "X-TTS-Sample-Rate": str(result.sample_rate),
        "X-TTS-Chunks": str(result.chunks_count),
        "X-TTS-Latency-Ms": str(result.elapsed_ms),
    }
    if result.emotion:
        headers["X-TTS-Emotion"] = result.emotion
        headers["X-TTS-Emotion-Mode"] = result.emotion_mode or "none"
    remaining = getattr(request.state, "rate_limit_remaining", None)
    if remaining is not None:
        headers["X-RateLimit-Remaining"] = str(remaining)
    return Response(content=audio_bytes, media_type=mime, headers=headers)


def _map_inference_error(exc: Exception) -> HTTPException:
    if isinstance(exc, AudioProcessingError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, QueueFullError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
            headers={"Retry-After": "5"},
        )
    if isinstance(exc, InferenceTimeoutError):
        return HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc))
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"TTS synthesis failed: {exc}",
    )


@router.get("/v1/emotions", summary="List supported emotions/expressions (EN + Bahasa Indonesia aliases)")
async def list_supported_emotions() -> dict:
    items = list_emotions()
    return {
        "emotions": items,
        "total": len(items),
        "intensities": ["low", "medium", "high"],
        "inline_tag_syntax": "[emotion], [emotion:intensity], [emotion1+emotion2], [/] to reset",
        "usage": (
            "Pass `emotion` (and optional `intensity`) OR embed inline `[emotion]` tags directly "
            "in `text` (e.g. '[sedih] Aku kecewa. [tertawa] Haha! [/] Normal.') across any language "
            "and any built-in or cloned preset voice."
        ),
    }


@router.post("/v1/tts/synthesize", summary="Unified smart-routed TTS synthesis")
async def synthesize_unified(
    request: Request,
    payload: UnifiedSynthesizeRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.text, settings)
    try:
        result = await manager.synthesize_custom_voice(
            text=payload.text,
            model=payload.model,
            speaker=payload.voice,
            language=payload.language,
            instruct=payload.instruct,
            emotion=payload.emotion,
            intensity=payload.intensity,
            emotion_mode=payload.emotion_mode,
            speed=payload.speed,
            gen_kwargs=payload.generation.to_kwargs() if payload.generation else None,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/tts/custom-voice",
    summary="CustomVoice (1.7B Multilingual + Instruct) & Indonesian (0.6B) synthesis",
)
async def synthesize_custom_voice(
    request: Request,
    payload: CustomVoiceRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.text, settings)
    try:
        result = await manager.synthesize_custom_voice(
            text=payload.text,
            model=payload.model or "auto",
            speaker=payload.speaker,
            language=payload.language,
            instruct=payload.instruct,
            emotion=payload.emotion,
            intensity=payload.intensity,
            emotion_mode=payload.emotion_mode,
            speed=payload.speed,
            gen_kwargs=payload.generation.to_kwargs() if payload.generation else None,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/tts/voice-clone",
    summary="Voice cloning via registered voice_id, base64 audio, or audio URL",
)
async def synthesize_voice_clone_json(
    request: Request,
    payload: VoiceCloneJSONRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
    transcriber: AudioTranscriber = Depends(get_transcriber),
) -> Response:
    _validate_text_length(payload.text, settings)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    gen_kwargs = payload.generation.to_kwargs() if payload.generation else None

    try:
        if payload.voice_id:
            result = await manager.synthesize_custom_voice(
                text=payload.text,
                model="voice_clone",
                speaker=payload.voice_id,
                language=payload.language,
                speed=payload.speed,
                gen_kwargs=gen_kwargs,
                emotion=payload.emotion,
                intensity=payload.intensity,
                emotion_mode=payload.emotion_mode,
            )
            return _build_audio_response(request, result, payload.response_format)

        if payload.ref_audio_base64:
            raw_bytes = decode_base64_audio(payload.ref_audio_base64, max_bytes=max_bytes)
        else:
            assert payload.ref_audio_url is not None
            raw_bytes = await fetch_url_audio(payload.ref_audio_url, max_bytes=max_bytes)

        ref_wav, ref_sr, _ = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
        resolved_ref_text, _ = await transcriber.resolve_ref_text(
            audio=(ref_wav, ref_sr),
            ref_text=payload.ref_text,
            x_vector_only_mode=payload.x_vector_only_mode,
            language=payload.language,
            auto_transcribe=payload.auto_transcribe,
        )
        result = await manager.synthesize_voice_clone_oneshot(
            text=payload.text,
            ref_wav=ref_wav,
            ref_sr=ref_sr,
            ref_text=resolved_ref_text,
            x_vector_only_mode=payload.x_vector_only_mode,
            language=payload.language,
            speed=payload.speed,
            gen_kwargs=gen_kwargs,
            emotion=payload.emotion,
            intensity=payload.intensity,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/tts/voice-clone/upload",
    summary="One-shot voice cloning via multipart audio file upload",
)
async def synthesize_voice_clone_upload(
    request: Request,
    text: str = Form(..., min_length=1, description="Target text to synthesize."),
    ref_audio: UploadFile = File(..., description="Reference audio clip (WAV/MP3/OGG/FLAC/M4A; 3-15s recommended)."),
    ref_text: Optional[str] = Form(
        default=None,
        description="Optional transcript of reference audio. If omitted, automatically transcribed with Whisper for ICL mode.",
    ),
    language: str = Form(default="Auto"),
    x_vector_only_mode: Optional[bool] = Form(default=None),
    auto_transcribe: Optional[bool] = Form(default=None),
    response_format: AudioFormat = Form(default="wav"),
    speed: float = Form(default=1.0, ge=0.5, le=2.0),
    emotion: Optional[str] = Form(default=None),
    intensity: Optional[str] = Form(default=None),
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
    transcriber: AudioTranscriber = Depends(get_transcriber),
) -> Response:
    _validate_text_length(text, settings)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes = await ref_audio.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded audio exceeds maximum limit of {settings.max_upload_mb} MB.",
        )

    try:
        ref_wav, ref_sr, _ = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
        resolved_ref_text, _ = await transcriber.resolve_ref_text(
            audio=(ref_wav, ref_sr),
            ref_text=ref_text,
            x_vector_only_mode=x_vector_only_mode,
            language=language,
            auto_transcribe=auto_transcribe,
        )
        result = await manager.synthesize_voice_clone_oneshot(
            text=text,
            ref_wav=ref_wav,
            ref_sr=ref_sr,
            ref_text=resolved_ref_text,
            x_vector_only_mode=x_vector_only_mode,
            language=language,
            speed=speed,
            emotion=emotion,
            intensity=intensity,
        )
        return _build_audio_response(request, result, response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/audio/speech",
    summary="OpenAI-compatible Speech Synthesis endpoint (drop-in for OpenAI SDK)",
)
async def openai_audio_speech(
    request: Request,
    payload: OpenAISpeechRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.input, settings)
    try:
        result = await manager.synthesize_custom_voice(
            text=payload.input,
            model=payload.model,
            speaker=payload.voice,
            language=payload.language or "Auto",
            instruct=payload.instructions,
            emotion=payload.emotion,
            intensity=payload.intensity,
            emotion_mode=payload.emotion_mode,
            speed=payload.speed,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc
