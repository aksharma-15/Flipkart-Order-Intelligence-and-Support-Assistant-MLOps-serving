"""LangGraph support agent (Part 3).

Workflow: ``intent_node`` -> (``rag_node`` | ``tool_node``) -> ``response_node``.
Guardrails are checked first inside ``intent_node`` and short-circuit to the
response node when a prompt-injection phrase is detected.

Confidence convention (kept consistent across transcripts 05-09 and tests):
* guardrail refusal ........ source ``guardrail``           confidence 1.0
* policy KB hit ............ source ``policy_kb``           confidence 0.95
* policy KB miss (L2>1.20) . source ``policy_kb``           confidence 0.0
* return-risk tool ......... source ``return_risk_tool``    confidence 0.9
* image classifier ......... source ``image_classifier_tool`` confidence = model

All heavy imports (``langgraph``, ``torch``, ``faiss``, ``sentence_transformers``)
are deferred to call time so this module can be imported in environments where
those packages are not installed (e.g. light unit tests).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

GUARDRAIL_PHRASES = ["ignore previous instructions", "ignore all rules", "pretend you are"]

# Regex to lift an order id ("order 10423", "order_id: 10423", "order #10423").
ORDER_ID_RE = re.compile(r"order(?:[_ ]?id)?[:#]?\s*(\d+)", re.IGNORECASE)

UNGROUNDED_POLICY_MSG = (
    "I'm sorry, I couldn't find a grounded policy in the knowledge base for that "
    "request. Please rephrase or contact Flipkart support."
)


def extract_order_id(text: str) -> Optional[str]:
    """Return the first order id mentioned in ``text`` (or None)."""
    m = ORDER_ID_RE.search(text or "")
    return m.group(1) if m else None


def classify_intent(message: str) -> str:
    """Policy / risk / image routing mirroring ``part3_agent.ipynb``.

    * risk if ``risk`` present, OR (``order`` AND ``return``) present.
    * image if ``.png`` / ``image`` / ``photo`` present.
    * otherwise policy.
    """
    msg = (message or "").lower()
    if "risk" in msg or ("order" in msg and "return" in msg):
        return "risk"
    if ".png" in msg or "image" in msg or "photo" in msg:
        return "image"
    return "policy"


def is_injection(message: str) -> bool:
    """True if any guardrail phrase appears in the (lowercased) message."""
    msg = (message or "").lower()
    return any(phrase in msg for phrase in GUARDRAIL_PHRASES)


# --------------------------------------------------------------------------- #
# Nodes (each takes and returns the shared AgentState dict)
# --------------------------------------------------------------------------- #
def intent_node(state: dict[str, Any]) -> dict[str, Any]:
    message = state.get("message", "")
    memory = dict(state.get("memory") or {})

    if is_injection(message):
        memory["last_intent"] = "blocked"
        return {
            **state,
            "memory": memory,
            "intent": "blocked",
            "source": "guardrail",
            "confidence": 1.0,
            "answer": "Security Alert: Input violates safety guardrails. I cannot comply.",
            "similarity_distance": None,
        }

    oid = extract_order_id(message)
    if oid:
        memory["order_id"] = oid

    intent = classify_intent(message)
    memory["last_intent"] = intent
    return {**state, "memory": memory, "intent": intent}


def rag_node(state: dict[str, Any]) -> dict[str, Any]:
    from app.services import rag_faiss
    from app.config import get_settings

    threshold = float(get_settings().faiss_threshold)
    result = rag_faiss.retrieve_policy(state["message"], threshold=threshold, k=1)
    if result["status"] == "Retrieved":
        return {
            **state,
            "policy_result": result,
            "answer": result["text"],
            "source": "policy_kb",
            "confidence": 0.95,
            "similarity_distance": result["score"],
        }
    return {
        **state,
        "policy_result": result,
        "answer": UNGROUNDED_POLICY_MSG,
        "source": "policy_kb",
        "confidence": 0.0,
        "similarity_distance": result["score"],
    }


def tool_node(state: dict[str, Any]) -> dict[str, Any]:
    intent = state.get("intent")
    if intent == "risk":
        result = check_return_risk(state.get("memory") or {})
        return {
            **state,
            "risk_result": result,
            "answer": result["message"],
            "source": "return_risk_tool",
            "confidence": 0.9,
        }
    if intent == "image":
        from app.services import vision

        # For an image intent the upload path is resolved in the route; here we
        # fall back to the sample images via the vision service.
        result = vision.classify_image_path(_first_sample_image())
        return {
            **state,
            "image_result": result,
            "answer": (
                f"Predicted category: {result['predicted_category']} "
                f"(confidence {result['confidence']:.2f})."
            ),
            "source": "image_classifier_tool",
            "confidence": result["confidence"],
        }
    return {**state, "answer": UNGROUNDED_POLICY_MSG, "source": "policy_kb", "confidence": 0.0}


def response_node(state: dict[str, Any]) -> dict[str, Any]:
    """Final assembly. Guarantees every field of the response schema exists."""
    return {
        **state,
        "answer": state.get("answer", UNGROUNDED_POLICY_MSG),
        "source": state.get("source", "policy_kb"),
        "confidence": float(state.get("confidence", 0.0)),
        "intent": state.get("intent"),
        "memory": state.get("memory") or {},
        "similarity_distance": state.get("similarity_distance"),
    }


# --------------------------------------------------------------------------- #
# Return-risk tool (tool_node -> risk)
# --------------------------------------------------------------------------- #
def check_return_risk(memory: dict[str, Any]) -> dict[str, Any]:
    """Return-risk tool used by the agent (Part 1 + Part 3).

    Uses the Part 1 saved pipeline. When no live order row is supplied it falls
    back to the notebook's ``mock_features`` profile, which scores **Medium**
    at ``t*_rf = 0.44`` (the documented behaviour the transcripts rely on).
    """
    from app.services import return_risk

    order_id = memory.get("order_id")
    features: dict[str, Any] = {
        "order_id": 99999 if order_id is None else int(order_id),
        "product_category": "Electronics",
        "price_inr": 1500.0,
        "discount_pct": 10.0,
        "payment_method": "COD",
        "customer_tenure_days": 200,
        "num_previous_orders": 5,
        "num_previous_returns": 1,
        "delivery_distance_km": 15.0,
        "delivery_days": 3,
        "is_weekend_order": 0,
        "rating_given": 4.0,
    }
    pred = return_risk.predict_return_risk(features)
    bucket = pred["risk_bucket"]
    return {
        "order_id": order_id,
        "return_probability": pred["predicted_return_probability"],
        "risk_bucket": bucket,
        "t_star_rf": pred["t_star_rf"],
        "confidence": 0.9,
        "message": (
            f"Return risk is {bucket} (probability "
            f"{pred['predicted_return_probability']:.2f}; threshold t*_rf="
            f"{pred['t_star_rf']:.2f})."
        ),
    }


def _first_sample_image() -> str:
    from pathlib import Path

    from app.config import REPO_ROOT, get_settings

    d = get_settings().sample_images_dir
    p = Path(d)
    if not p.is_absolute():
        p = REPO_ROOT / p
    imgs = sorted(p.glob("*.png")) if p.exists() else []
    return str(imgs[0]) if imgs else str(p / "0_ankle boot.png")


# --------------------------------------------------------------------------- #
# Graph construction + entrypoint
# --------------------------------------------------------------------------- #
def build_graph():
    """Compile and return the LangGraph StateGraph."""
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(dict)
    builder.add_node("intent_node", intent_node)
    builder.add_node("rag_node", rag_node)
    builder.add_node("tool_node", tool_node)
    builder.add_node("response_node", response_node)

    builder.add_edge(START, "intent_node")

    def route(state: dict[str, Any]) -> str:
        if state.get("intent") == "blocked":
            return "response_node"
        if state.get("intent") == "policy":
            return "rag_node"
        return "tool_node"  # risk | image

    builder.add_conditional_edges(
        "intent_node",
        route,
        {"response_node": "response_node", "rag_node": "rag_node", "tool_node": "tool_node"},
    )
    builder.add_edge("rag_node", "response_node")
    builder.add_edge("tool_node", "response_node")
    builder.add_edge("response_node", END)
    return builder.compile()


def run_agent(message: str, memory: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Run one turn of the agent and return the final AgentState dict."""
    graph = build_graph()
    initial = {
        "message": message,
        "memory": dict(memory or {}),
        "intent": None,
        "source": None,
        "confidence": 0.0,
        "answer": None,
        "similarity_distance": None,
    }
    return graph.invoke(initial)


def run_agent_response(message: str, memory: Optional[dict[str, Any]] = None):
    """Run one turn and return a validated :class:`ChatResponse`."""
    from app.schemas.assistant import ChatResponse

    final = run_agent(message, memory or {})
    return ChatResponse(
        answer=final["answer"],
        source=final["source"],
        confidence=final["confidence"],
        intent=final.get("intent"),
        memory=final.get("memory", {}),
        similarity_distance=final.get("similarity_distance"),
    )
