"""FastAPI dependencies for authentication, admin authorization, and rate limiting."""

from __future__ import annotations

from typing import Optional

from fastapi import Depends, Header, HTTPException, Request, status

from app.config import Settings
from app.core.model_manager import ModelManager
from app.core.rate_limit import TokenBucketRateLimiter
from app.core.transcriber import AudioTranscriber
from app.core.voice_store import VoiceStore
from app.security.auth import APIKeyRecord, APIKeyStore


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_key_store(request: Request) -> APIKeyStore:
    return request.app.state.key_store


def get_rate_limiter(request: Request) -> TokenBucketRateLimiter:
    return request.app.state.rate_limiter


def get_voice_store(request: Request) -> VoiceStore:
    return request.app.state.voice_store


def get_model_manager(request: Request) -> ModelManager:
    return request.app.state.model_manager


def get_transcriber(request: Request) -> AudioTranscriber:
    return request.app.state.transcriber


def _extract_raw_key(
    authorization: Optional[str],
    x_api_key: Optional[str],
) -> Optional[str]:
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization and authorization.strip():
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return authorization.strip()
    return None


async def require_api_key(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_app_settings),
    key_store: APIKeyStore = Depends(get_key_store),
    limiter: TokenBucketRateLimiter = Depends(get_rate_limiter),
) -> Optional[APIKeyRecord]:
    if not settings.auth_enabled:
        client_id = request.client.host if request.client else "anonymous"
        allowed, retry_after, _ = await limiter.check(client_id)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry later.",
                headers={"Retry-After": str(retry_after)},
            )
        return None

    raw_key = _extract_raw_key(authorization, x_api_key)
    record = key_store.verify(raw_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Pass 'Authorization: Bearer <API_KEY>' or 'X-API-Key: <API_KEY>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    allowed, retry_after, remaining = await limiter.check(
        record.key_id, rpm_override=record.rate_limit_rpm
    )
    request.state.rate_limit_remaining = remaining
    request.state.api_key_id = record.key_id

    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded for this API key.",
            headers={"Retry-After": str(retry_after)},
        )
    return record


async def require_admin_key(
    record: Optional[APIKeyRecord] = Depends(require_api_key),
    settings: Settings = Depends(get_app_settings),
) -> Optional[APIKeyRecord]:
    if not settings.auth_enabled:
        return None
    if record is None or record.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin API key required for this operation.",
        )
    return record
