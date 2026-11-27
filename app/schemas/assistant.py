"""Pydantic v2 request/response schemas for the Flipkart assistant API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """POST /v1/chat — one user turn, with optional conversational memory."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        examples=["Can you evaluate the return risk for this order?"],
    )
    memory: Optional[dict[str, Any]] = Field(
        default=None,
        description="Prior conversational memory, e.g. {\"order_id\": \"10423\"}. "
        "Pass the ``memory`` from the previous response to preserve multi-turn state "
        "(see transcript_05_multiturn_state). Omit/{} for a fresh conversation "
        "(see transcript_06_fresh_conversation).",
        examples=[{"order_id": "10423"}],
    )


class ChatResponse(BaseModel):
    """Strict JSON schema emitted by the agent's response_node."""

    answer: str
    source: str = Field(
        description="One of: policy_kb | return_risk_tool | image_classifier_tool | guardrail"
    )
    confidence: float = Field(ge=0.0, le=1.0)
    intent: Optional[str] = Field(
        default=None, description="policy | risk | image | blocked"
    )
    memory: dict[str, Any] = Field(default_factory=dict)
    similarity_distance: Optional[float] = Field(
        default=None,
        description="Faiss L2 distance for policy intents (groundedness readout).",
    )


class OrderFeatures(BaseModel):
    """Raw order features matching ``data/orders_dataset.csv`` columns.

    Every field has a default (the notebook's ``mock_features`` profile) so
    partial payloads still score. The saved pipeline imputes/scales internally,
    so missing ``rating_given`` (MAR, 13.05%) is handled by the pipeline.
    """

    order_id: int = 9999
    product_category: str = "Electronics"
    price_inr: float = 1500.0
    discount_pct: float = 10.0
    payment_method: str = "COD"
    customer_tenure_days: int = 200
    num_previous_orders: int = 5
    num_previous_returns: int = 1
    delivery_distance_km: float = 15.0
    delivery_days: int = 3
    is_weekend_order: int = 0
    rating_given: Optional[float] = 4.0


class ReturnRiskRequest(BaseModel):
    """POST /v1/return-risk — score one order."""

    order_features: OrderFeatures = Field(default_factory=OrderFeatures)
    order_id: Optional[str] = Field(
        default=None,
        description="Optional display order id (echoed in the response).",
    )


class ReturnRiskResponse(BaseModel):
    predicted_return_probability: float = Field(ge=0.0, le=1.0)
    risk_bucket: str = Field(description="Low | Medium | High (anchored to t*_rf)")
    t_star_rf: float
    threshold_used: float


class ImageClassifyResponse(BaseModel):
    """POST /v1/classify-image — Fashion-MNIST ResNet-18 prediction."""

    predicted_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    top_k: Optional[list[dict[str, Any]]] = None


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str
    version: str


class ReadyResponse(BaseModel):
    status: str = Field(description="ready | degraded")
    return_risk_loaded: bool
    vision_loaded: bool
    rag_loaded: bool
    t_star_rf: float
    faiss_threshold: float
    detail: Optional[str] = None
