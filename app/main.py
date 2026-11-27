"""FastAPI application entrypoint for the Flipkart Order Intelligence API.

* ``lifespan`` eagerly loads the return-risk pipeline and vision model (with a
  warm-up forward pass) so the first request is fast, and tolerates a missing
  MLflow server by dropping into a local ``sqlite``-backed tracking store.
* ``/healthz`` liveness: always 200 once the process is up.
* ``/readyz`` readiness: reports which model subsystems are loaded; ``ready``
  only when every required artifact is available, otherwise ``degraded``.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings
from app.schemas.assistant import HealthResponse, ReadyResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("flipkart.api")

settings = get_settings()


def _init_mlflow() -> None:
    """Connect to MLflow gracefully; fall back to a local sqlite store.

    Full experiment tracking + the model registry (with aliases like
    ``champion``) activate automatically when ``MLFLOW_TRACKING_URI`` points at
    a real server. Locally / in CI we use an embedded sqlite file so that
    ``mlflow.*`` calls never raise on a missing server.
    """
    try:
        import mlflow

        uri = settings.mlflow_tracking_uri
        if uri and uri.startswith("http"):
            mlflow.set_tracking_uri(uri)
        else:
            os.makedirs("mlruns", exist_ok=True)
            os.environ.setdefault("MLFLOW_TRACKING_URI", uri)
            mlflow.set_tracking_uri(uri)
        try:
            mlflow.set_experiment(settings.mlflow_experiment_name)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("MLflow experiment setup skipped: %s", exc)
        logger.info("MLflow tracking initialised at %s", mlflow.get_tracking_uri())
    except Exception as exc:  # MLflow not installed / unreachable.
        logger.warning("MLflow unavailable, running without experiment tracking: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.services import return_risk, vision

    _init_mlflow()

    # Return-risk pipeline.
    try:
        return_risk.load_return_risk_model()
        app.state.return_risk_loaded = True
    except Exception as exc:
        app.state.return_risk_loaded = False
        logger.warning("Return-risk model not loaded: %s", exc)

    # Vision model + warm-up pass.
    try:
        vision.load_vision_model()
        vision.warmup()
        app.state.vision_loaded = True
    except Exception as exc:
        app.state.vision_loaded = False
        logger.warning("Vision model not loaded: %s", exc)

    # RAG index (lazy; only warms the embedder cache if available).
    try:
        from app.services import rag_faiss

        rag_faiss.load_rag_index()
        app.state.rag_loaded = True
    except Exception as exc:
        app.state.rag_loaded = False
        logger.warning("RAG index not loaded (policy KB unavailable): %s", exc)

    yield
    logger.info("Shutting down Flipkart Order Intelligence API.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/healthz", response_model=HealthResponse, tags=["ops"])
async def healthz() -> HealthResponse:
    return HealthResponse(service=settings.app_name, version=settings.app_version)


@app.get("/readyz", response_model=ReadyResponse, tags=["ops"])
async def readyz() -> ReadyResponse:
    rr = bool(getattr(app.state, "return_risk_loaded", False))
    vis = bool(getattr(app.state, "vision_loaded", False))
    rag = bool(getattr(app.state, "rag_loaded", False))
    ready = rr and vis  # RAG (policy) is optional for core readiness.
    status = "ready" if ready else "degraded"
    detail = None if ready else "One or more required models failed to load."
    return ReadyResponse(
        status=status,
        return_risk_loaded=rr,
        vision_loaded=vis,
        rag_loaded=rag,
        t_star_rf=settings.t_star_rf,
        faiss_threshold=settings.faiss_threshold,
        detail=detail,
    )


@app.get("/", tags=["ops"])
async def root() -> dict:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/healthz",
        "ready": "/readyz",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
