"""Persistent cloned voice profile CRUD endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.deps import (
    get_app_settings,
    get_transcriber,
    get_voice_store,
    require_api_key,
)
from app.config import Settings
from app.core.audio import (
    AudioProcessingError,
    decode_base64_audio,
    fetch_url_audio,
    load_and_normalize_reference_audio,
)
from app.core.transcriber import AudioTranscriber
from app.core.voice_store import VoiceStore
from app.schemas import (
    CreateVoiceJSONRequest,
    VoiceListResponse,
    VoiceProfileResponse,
    VoiceTranscribeRequest,
)

router = APIRouter(
    prefix="/v1/voices",
    tags=["Voice Cloning Profiles"],
    dependencies=[Depends(require_api_key)],
)


@router.post(
    "",
    response_model=VoiceProfileResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a reusable cloned voice profile via multipart audio upload (auto-transcribes via Whisper if ref_text omitted)",
)
async def create_voice_upload(
    name: str = Form(..., min_length=1, max_length=100),
    ref_audio: UploadFile = File(..., description="Reference voice audio (3-15s clean speech recommended)."),
    ref_text: Optional[str] = Form(
        default=None,
        description="Optional transcript of the reference clip. If omitted, automatically transcribed with Whisper for ICL mode.",
    ),
    language: str = Form(default="Auto"),
    description: Optional[str] = Form(default=None),
    x_vector_only_mode: Optional[bool] = Form(default=None),
    auto_transcribe: Optional[bool] = Form(default=None),
    settings: Settings = Depends(get_app_settings),
    voice_store: VoiceStore = Depends(get_voice_store),
    transcriber: AudioTranscriber = Depends(get_transcriber),
) -> VoiceProfileResponse:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes = await ref_audio.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded audio exceeds maximum limit of {settings.max_upload_mb} MB.",
        )

    try:
        wav, sr, duration = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
    except AudioProcessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    resolved_ref_text, _ = await transcriber.resolve_ref_text(
        audio=(wav, sr),
        ref_text=ref_text,
        x_vector_only_mode=x_vector_only_mode,
        language=language,
        auto_transcribe=auto_transcribe,
    )

    profile = voice_store.create(
        name=name,
        wav=wav,
        sample_rate=sr,
        duration_seconds=duration,
        ref_text=resolved_ref_text,
        language=language,
        description=description,
        x_vector_only_mode=x_vector_only_mode,
    )
    return VoiceProfileResponse(**profile.to_public_dict())


@router.post(
    "/json",
    response_model=VoiceProfileResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a reusable cloned voice profile via base64 or URL (auto-transcribes via Whisper if ref_text omitted)",
)
async def create_voice_json(
    payload: CreateVoiceJSONRequest,
    settings: Settings = Depends(get_app_settings),
    voice_store: VoiceStore = Depends(get_voice_store),
    transcriber: AudioTranscriber = Depends(get_transcriber),
) -> VoiceProfileResponse:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        if payload.ref_audio_base64:
            raw_bytes = decode_base64_audio(payload.ref_audio_base64, max_bytes=max_bytes)
        else:
            assert payload.ref_audio_url is not None
            raw_bytes = await fetch_url_audio(payload.ref_audio_url, max_bytes=max_bytes)

        wav, sr, duration = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
    except AudioProcessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    resolved_ref_text, _ = await transcriber.resolve_ref_text(
        audio=(wav, sr),
        ref_text=payload.ref_text,
        x_vector_only_mode=payload.x_vector_only_mode,
        language=payload.language,
        auto_transcribe=payload.auto_transcribe,
    )

    profile = voice_store.create(
        name=payload.name,
        wav=wav,
        sample_rate=sr,
        duration_seconds=duration,
        ref_text=resolved_ref_text,
        language=payload.language,
        description=payload.description,
        x_vector_only_mode=payload.x_vector_only_mode,
    )
    return VoiceProfileResponse(**profile.to_public_dict())


@router.get("", response_model=VoiceListResponse, summary="List all registered voice profiles")
async def list_voices(
    voice_store: VoiceStore = Depends(get_voice_store),
) -> VoiceListResponse:
    items = [VoiceProfileResponse(**p.to_public_dict()) for p in voice_store.list_all()]
    return VoiceListResponse(voices=items, total=len(items))


@router.get("/{voice_id}", response_model=VoiceProfileResponse, summary="Get voice profile details")
async def get_voice(
    voice_id: str,
    voice_store: VoiceStore = Depends(get_voice_store),
) -> VoiceProfileResponse:
    profile = voice_store.get(voice_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice profile '{voice_id}' not found.",
        )
    return VoiceProfileResponse(**profile.to_public_dict())


@router.post(
    "/{voice_id}/transcribe",
    response_model=VoiceProfileResponse,
    summary="Transcribe (or re-transcribe) an existing voice profile with Whisper and enable ICL mode",
)
async def transcribe_voice_profile(
    voice_id: str,
    payload: Optional[VoiceTranscribeRequest] = None,
    voice_store: VoiceStore = Depends(get_voice_store),
    transcriber: AudioTranscriber = Depends(get_transcriber),
) -> VoiceProfileResponse:
    profile = voice_store.get(voice_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice profile '{voice_id}' not found.",
        )

    lang_hint = (payload.language if payload and payload.language else profile.language)
    try:
        result = await transcriber.transcribe_async(profile.audio_path, language=lang_hint)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Whisper transcription failed: {exc}",
        ) from exc

    if not result.text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Whisper returned an empty transcript for this voice profile.",
        )

    updated = voice_store.update(
        profile.voice_id,
        ref_text=result.text,
        x_vector_only_mode=False,
    )
    assert updated is not None
    return VoiceProfileResponse(**updated.to_public_dict())


@router.delete("/{voice_id}", summary="Delete a registered voice profile")
async def delete_voice(
    voice_id: str,
    voice_store: VoiceStore = Depends(get_voice_store),
) -> dict:
    deleted = voice_store.delete(voice_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice profile '{voice_id}' not found.",
        )
    return {"deleted": True, "voice_id": voice_id}
