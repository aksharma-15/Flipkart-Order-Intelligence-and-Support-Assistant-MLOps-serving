"""Return-risk service — wraps ``models/return_risk_model.pkl`` (Part 1).

The artifact is a dict ``{"pipeline": <sklearn Pipeline>, "t_star_rf": 0.44,
"feature_columns": [...]}``. This service also tolerates a bare pipeline for
backwards compatibility. Risk buckets are anchored to ``t*_rf`` exactly as in
``part3_agent.ipynb``:

* ``prob < t*_rf``            -> ``Low``
* ``t*_rf <= prob < t*+0.15`` -> ``Medium``
* ``prob >= t*_rf + 0.15``    -> ``High``
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Defaults mirror the notebook's mock_features so partial dicts still score.
DEFAULT_FEATURES: dict[str, Any] = {
    "order_id": 9999,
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

_lock = threading.Lock()
_pipeline: Any = None
_t_star_rf: float = 0.44
_feature_columns: list[str] = list(DEFAULT_FEATURES.keys())
_loaded_path: Optional[Path] = None


def _resolve_path(path: str | Path | None) -> Path:
    from app.config import get_settings

    if path is not None:
        return Path(path)
    return get_settings().return_risk_model_abs


def load_return_risk_model(path: str | Path | None = None) -> dict[str, Any]:
    """Load (once) and return ``{"pipeline", "t_star_rf", "feature_columns"}``."""
    global _pipeline, _t_star_rf, _feature_columns, _loaded_path

    resolved = _resolve_path(path)
    with _lock:
        if _pipeline is not None and _loaded_path == resolved:
            return {
                "pipeline": _pipeline,
                "t_star_rf": _t_star_rf,
                "feature_columns": _feature_columns,
            }
        if not resolved.exists():
            raise FileNotFoundError(
                f"Return-risk model not found at {resolved}. "
                "Train it with: python pipelines/train_return_risk.py"
            )
        import joblib

        artifact = joblib.load(resolved)
        if isinstance(artifact, dict) and "pipeline" in artifact:
            _pipeline = artifact["pipeline"]
            _t_star_rf = float(artifact.get("t_star_rf", 0.44))
            _feature_columns = list(
                artifact.get("feature_columns", list(DEFAULT_FEATURES.keys()))
            )
        else:  # Bare pipeline fallback.
            _pipeline = artifact
            from app.config import get_settings

            _t_star_rf = float(get_settings().t_star_rf)
            _feature_columns = list(DEFAULT_FEATURES.keys())
        _loaded_path = resolved
        logger.info(
            "Loaded return-risk pipeline from %s (t*_rf=%.2f, %d features)",
            resolved,
            _t_star_rf,
            len(_feature_columns),
        )
        return {
            "pipeline": _pipeline,
            "t_star_rf": _t_star_rf,
            "feature_columns": _feature_columns,
        }


def is_loaded() -> bool:
    return _pipeline is not None


def get_t_star_rf() -> float:
    if _pipeline is None:
        load_return_risk_model()
    return _t_star_rf


def bucket_for_probability(prob: float, t_star: float | None = None, offset: float = 0.15) -> str:
    """Map a probability to Low/Medium/High using the Part 3 cut points."""
    t = float(t_star) if t_star is not None else get_t_star_rf()
    if prob < t:
        return "Low"
    if prob >= t + offset:
        return "High"
    return "Medium"


def predict_return_risk(order_features: dict[str, Any]) -> dict[str, Any]:
    """Score one order dict. Missing keys are filled from DEFAULT_FEATURES."""
    import pandas as pd

    bundle = load_return_risk_model()
    pipeline = bundle["pipeline"]
    t_star = float(bundle["t_star_rf"])
    cols = bundle["feature_columns"]

    row: dict[str, Any] = {}
    for col in cols:
        if col in order_features and order_features[col] is not None:
            row[col] = order_features[col]
        elif col in DEFAULT_FEATURES:
            row[col] = DEFAULT_FEATURES[col]
        else:
            row[col] = None
    df = pd.DataFrame([row], columns=cols)
    prob = float(pipeline.predict_proba(df)[0][1])
    return {
        "predicted_return_probability": prob,
        "risk_bucket": bucket_for_probability(prob, t_star),
        "t_star_rf": t_star,
        "threshold_used": t_star,
    }
