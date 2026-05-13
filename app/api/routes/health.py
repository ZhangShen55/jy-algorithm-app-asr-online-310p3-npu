from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_asr_service
from app.services.asr_service import ASRService

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/status")
async def status(svc: ASRService = Depends(get_asr_service)) -> dict:
    return await svc.get_status()
