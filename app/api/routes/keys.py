"""Admin API key management endpoints (create, list, revoke)."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_key_store, require_admin_key
from app.schemas import APIKeyCreateRequest, APIKeyCreateResponse, APIKeyRecordPublic
from app.security.auth import APIKeyStore

router = APIRouter(
    prefix="/v1/admin/keys",
    tags=["Admin & API Keys"],
    dependencies=[Depends(require_admin_key)],
)


@router.get("", response_model=List[APIKeyRecordPublic], summary="List all API keys")
async def list_api_keys(
    key_store: APIKeyStore = Depends(get_key_store),
) -> List[APIKeyRecordPublic]:
    return [APIKeyRecordPublic(**rec.to_public_dict()) for rec in key_store.list_keys()]


@router.post(
    "",
    response_model=APIKeyCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate a new client or admin API key",
)
async def create_api_key(
    payload: APIKeyCreateRequest,
    key_store: APIKeyStore = Depends(get_key_store),
) -> APIKeyCreateResponse:
    record, raw_key = key_store.create_key(
        name=payload.name,
        role=payload.role,
        rate_limit_rpm=payload.rate_limit_rpm,
    )
    return APIKeyCreateResponse(**record.to_public_dict(), api_key=raw_key)


@router.delete("/{key_id}", response_model=APIKeyRecordPublic, summary="Revoke an API key")
async def revoke_api_key(
    key_id: str,
    key_store: APIKeyStore = Depends(get_key_store),
) -> APIKeyRecordPublic:
    record = key_store.revoke_key(key_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"API key '{key_id}' not found (or is defined via environment variable).",
        )
    return APIKeyRecordPublic(**record.to_public_dict())
