"""FastAPI application factory, lifecycle hooks, middleware, and error handlers."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import health, keys, tts, voices
from app.config import Settings, get_settings
from app.core.model_manager import ModelManager
from app.core.rate_limit import TokenBucketRateLimiter
from app.core.transcriber import AudioTranscriber
from app.core.voice_store import VoiceStore
from app.logging_config import configure_logging
from app.security.auth import APIKeyStore

logger = logging.getLogger(__name__)


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    settings = custom_settings or get_settings()
    settings.ensure_directories()
    settings.apply_hf_env()
    configure_logging(level=settings.log_level, fmt=settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting %s v%s (env=%s, backend=%s)",
            settings.app_name,
            __version__,
            settings.env,
            settings.engine_backend,
        )
        key_store = APIKeyStore(
            secrets_dir=settings.resolved_secrets_dir,
            env_client_key=settings.api_key,
            env_admin_key=settings.admin_api_key,
        )
        creds = key_store.ensure_bootstrap_keys()
        if creds.get("api_key"):
            logger.info(
                "Bootstrap credentials ready in %s",
                key_store.bootstrap_file,
            )

        voice_store = VoiceStore(settings.resolved_voices_dir)
        model_manager = ModelManager(settings=settings, voice_store=voice_store)
        transcriber = AudioTranscriber(settings=settings)
        rate_limiter = TokenBucketRateLimiter(
            default_rpm=settings.rate_limit_rpm,
            default_burst=settings.rate_limit_burst,
        )

        app.state.settings = settings
        app.state.key_store = key_store
        app.state.voice_store = voice_store
        app.state.model_manager = model_manager
        app.state.transcriber = transcriber
        app.state.rate_limiter = rate_limiter

        await model_manager.preload_configured_models()
        logger.info(
            "Runtime ready | device=%s | loaded_models=%s | voices=%d | auto_transcribe=%s (%s)",
            model_manager.resolved_device,
            model_manager.loaded_models,
            len(voice_store.list_all()),
            settings.auto_transcribe,
            settings.whisper_model,
        )
        yield
        logger.info("Shutting down %s; releasing models...", settings.app_name)
        transcriber.unload()
        model_manager.unload_all()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Production-ready Qwen3-TTS API Server supporting:\n"
            "- **Bahasa Indonesia** (`alkhrzmy/qwen3-tts-0.6b-indonesian`)\n"
            "- **Multilingual CustomVoice + Style Control** (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`)\n"
            "- **Zero-Shot & Persistent Voice Cloning** (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`)\n"
            "- **OpenAI-compatible `/v1/audio/speech`**"
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Request-ID",
            "X-TTS-Model",
            "X-TTS-Model-Repo",
            "X-TTS-Voice",
            "X-TTS-Language",
            "X-TTS-Sample-Rate",
            "X-TTS-Chunks",
            "X-TTS-Latency-Ms",
            "X-RateLimit-Remaining",
        ],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception("Unhandled error for %s %s: %s", request.method, request.url.path, exc)
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": req_id},
                headers={"X-Request-ID": req_id},
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "%s %s -> %d (%.1f ms) [%s]",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            req_id,
        )
        return response

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {
            "service": settings.app_name,
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "endpoints": {
                "openai_speech": "/v1/audio/speech",
                "unified_tts": "/v1/tts/synthesize",
                "custom_voice": "/v1/tts/custom-voice",
                "voice_clone_json": "/v1/tts/voice-clone",
                "voice_clone_upload": "/v1/tts/voice-clone/upload",
                "voices_crud": "/v1/voices",
                "models": "/v1/models",
                "speakers": "/v1/speakers",
            },
        }

    app.include_router(health.router)
    app.include_router(tts.router)
    app.include_router(voices.router)
    app.include_router(keys.router)

    return app


app = create_app()
