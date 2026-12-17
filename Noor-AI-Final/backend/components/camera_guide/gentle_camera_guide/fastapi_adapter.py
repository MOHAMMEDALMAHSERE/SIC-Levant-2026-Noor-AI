"""FastAPI adapter for Noor AI (advisory only).

Usage inside the existing Noor backend (no other endpoint changes are required):

    from gentle_camera_guide.fastapi_adapter import build_router, init_guide, advisory_for_bytes
    app.include_router(build_router())          # adds POST /api/vision/quality and GET /api/vision/quality/health
    init_guide("models/gentle_camera_guide")    # once, at startup (lifespan)

Optional: inside the existing POST /api/vision/analyze handler, AFTER the detector has run,
attach ``advisory_for_bytes(image_bytes)`` to the response. It never raises, never blocks the
detector result and returns None when the guide is unavailable.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .core import GentleCameraGuide, GuideLoadError, Limits, MODEL_VERSION

log = logging.getLogger("gentle_camera_guide")
_STATE: dict = {"guide": None, "error": "not_initialized"}
_SEM = asyncio.Semaphore(2)  # bounded concurrency; superseded frames should be dropped by the client


class Advice(BaseModel):
    en: str
    ar: str


class Signals(BaseModel):
    brightness: float
    sharpness: float
    rule_label: Literal["usable", "blurry", "too_dark"]
    too_dark_vetoed: bool = False


class QualityResult(BaseModel):
    status: Literal["classified", "uncertain", "error"]
    label: Optional[Literal["usable", "blurry", "too_dark"]] = None
    suggested_label: Optional[Literal["usable", "blurry", "too_dark"]] = None
    confidence: Optional[float] = Field(None, ge=0, le=1, description="Uncalibrated score, not a probability")
    probabilities: Optional[dict[str, float]] = None
    advice: Optional[Advice] = None
    signals: Optional[Signals] = None
    calibrated: bool = False
    code: Optional[str] = None
    message: Optional[str] = None
    model_version: str = MODEL_VERSION


class Health(BaseModel):
    available: bool
    model_version: str = MODEL_VERSION
    device: Optional[str] = None
    error: Optional[str] = None


def init_guide(model_dir: str, device: str = "auto", threads: int | None = 2) -> bool:
    """Load once. On failure the guide is marked unavailable; Noor keeps working."""
    try:
        _STATE["guide"] = GentleCameraGuide.load(model_dir, device=device, threads=threads)
        _STATE["error"] = None
        log.info("Gentle Camera Guide %s loaded on %s", MODEL_VERSION, _STATE["guide"].device)
        return True
    except GuideLoadError as exc:
        _STATE["guide"], _STATE["error"] = None, exc.code
        log.warning("Gentle Camera Guide unavailable: %s", exc.code)
        return False


def set_guide(guide: GentleCameraGuide | None) -> None:
    _STATE["guide"], _STATE["error"] = guide, (None if guide else "not_initialized")


def advisory_for_bytes(data: bytes) -> dict | None:
    guide = _STATE["guide"]
    if guide is None:
        return None
    try:
        return guide.analyze(data)
    except Exception:  # noqa: BLE001 - advisory must never break the caller
        log.exception("advisory failed")
        return None


def build_router(prefix: str = "/api/vision", max_bytes: int = Limits().max_bytes) -> APIRouter:
    router = APIRouter(prefix=prefix, tags=["gentle-camera-guide"])

    @router.get("/quality/health", response_model=Health)
    def health() -> Health:
        g = _STATE["guide"]
        return Health(available=g is not None, device=g.device if g else None, error=_STATE["error"])

    @router.post("/quality", response_model=QualityResult, response_model_exclude_none=True)
    async def quality(image: UploadFile = File(...)) -> QualityResult:
        g = _STATE["guide"]
        if g is None:
            raise HTTPException(status_code=503, detail="camera_guide_unavailable")
        data = await image.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(status_code=413, detail="too_large")
        async with _SEM:
            result = await asyncio.to_thread(g.analyze, data)
        if result["status"] == "error" and result["code"] != "inference_failed":
            raise HTTPException(status_code=413 if result["code"] == "too_large" else 422, detail=result["code"])
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail="inference_failed")
        return QualityResult(**result)

    return router
