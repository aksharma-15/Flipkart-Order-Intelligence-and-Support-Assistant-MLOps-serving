"""REST API routes (v1) for the Flipkart assistant.

Endpoints:
  POST /v1/chat            -> agent turn (guardrails + RAG + return-risk tool)
  POST /v1/return-risk     -> score one order with the Part 1 pipeline
  POST /v1/classify-image  -> Fashion-MNIST ResNet-18 classification (multipart)

All CPU/ML inference runs in ``asyncio.to_thread`` so the event loop is never
blocked. Heavy third-party imports are deferred to call time.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.schemas.assistant import (
    ChatRequest,
    ChatResponse,
    ImageClassifyResponse,
    ReturnRiskRequest,
    ReturnRiskResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["v1"])
_settings = get_settings()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Run one turn of the LangGraph support agent."""
    from app.services import agent_graph

    def _run() -> ChatResponse:
        return agent_graph.run_agent_response(request.message, request.memory)

    return await asyncio.to_thread(_run)


@router.post("/return-risk", response_model=ReturnRiskResponse)
async def return_risk(request: ReturnRiskRequest):
    """Score one order with the leakage-free Part 1 pipeline."""
    from app.services import return_risk as rr

    def _run() -> ReturnRiskResponse:
        pred = rr.predict_return_risk(request.order_features.model_dump())
        return ReturnRiskResponse(**pred)

    return await asyncio.to_thread(_run)


@router.post("/classify-image", response_model=ImageClassifyResponse)
async def classify_image(file: UploadFile = File(...)):
    """Classify an uploaded product image with the Part 2 ResNet-18 model."""
    from app.services import vision

    data = await file.read()

    def _run() -> ImageClassifyResponse:
        res = vision.classify_image_bytes(data)
        return ImageClassifyResponse(
            predicted_category=res["predicted_category"],
            confidence=res["confidence"],
        )

    return await asyncio.to_thread(_run)


@router.get("/classify-image/sample/{sample_name}", response_model=ImageClassifyResponse)
async def classify_image_sample(sample_name: str):
    """Convenience: classify a file from ``data/sample_images`` (no upload needed)."""
    from pathlib import Path

    from app.services import vision

    sample_dir = _settings.sample_images_dir
    p = Path(sample_dir)
    if not p.is_absolute():
        from app.config import REPO_ROOT

        p = REPO_ROOT / p
    candidate = p / sample_name
    if not candidate.exists():
        return JSONResponse(status_code=404, content={"error": f"no sample {sample_name}"})

    def _run() -> ImageClassifyResponse:
        res = vision.classify_image_path(str(candidate))
        return ImageClassifyResponse(
            predicted_category=res["predicted_category"],
            confidence=res["confidence"],
        )

    return await asyncio.to_thread(_run)
