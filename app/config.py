"""Environment-based configuration for the Flipkart Order Intelligence API.

All values can be overridden via environment variables (prefix ``FLIPKART_``).
Defaults are pinned to the ground-truth values from Parts 1-3 so the service
behaves identically to the notebooks out of the box:

* ``t_star_rf = 0.44`` — F1-maximising threshold for the Random Forest
  return-risk pipeline (Part 1, ``models/return_risk_model.pkl``).
* ``faiss_threshold = 1.20`` — L2 groundedness threshold for the Faiss
  ``IndexFlatL2`` policy retriever (Part 3).
* ``embedding_model = all-MiniLM-L6-v2`` — SentenceTransformer embedder.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

# Repo root = parent of the ``app`` package directory.
REPO_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


try:  # Preferred: pydantic-settings (listed in requirements.txt).
    from pydantic import Field
    from pydantic_settings import BaseSettings, SettingsConfigDict

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_prefix="FLIPKART_",
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore",
        )

        app_name: str = Field(default="Flipkart Order Intelligence & Support Assistant")
        app_version: str = Field(default="1.0.0")
        environment: str = Field(default="local")
        debug: bool = Field(default=False)

        # Repository / provenance metadata.
        repo_url: str = Field(
            default="https://github.com/aksharma-15/Flipkart-Order-Intelligence-and-Support-Assistant.git"
        )
        repo_branch: str = Field(default="main")

        # Model artifacts (paths relative to repo root unless absolute).
        return_risk_model_path: str = Field(default="models/return_risk_model.pkl")
        vision_model_path: str = Field(default="models/product_classifier.pt")
        orders_dataset_path: str = Field(default="data/orders_dataset.csv")
        sample_images_dir: str = Field(default="data/sample_images")
        transcripts_dir: str = Field(default="data/transcripts")

        # Part 1 ground truth.
        t_star_rf: float = Field(default=0.44)
        risk_high_offset: float = Field(default=0.15)

        # Part 2 ground truth.
        vision_num_classes: int = Field(default=10)
        vision_image_size: int = Field(default=224)

        # Part 3 ground truth.
        embedding_model: str = Field(default="all-MiniLM-L6-v2")
        faiss_threshold: float = Field(default=1.20)
        rag_top_k: int = Field(default=3)

        # MLflow (graceful in local/test; full registry when a server is set).
        mlflow_tracking_uri: str = Field(default="sqlite:///mlflow.db")
        mlflow_experiment_name: str = Field(default="flipkart-order-intelligence")
        mlflow_register_models: bool = Field(default=False)
        return_risk_model_name: str = Field(default="return-risk-rf")
        vision_model_name: str = Field(default="product-classifier-resnet18")
        model_alias_champion: str = Field(default="champion")

        # Serving.
        device: str = Field(default="cpu")
        host: str = Field(default="0.0.0.0")
        port: int = Field(default=8000)

        @property
        def return_risk_model_abs(self) -> Path:
            p = Path(self.return_risk_model_path)
            return p if p.is_absolute() else REPO_ROOT / p

        @property
        def vision_model_abs(self) -> Path:
            p = Path(self.vision_model_path)
            return p if p.is_absolute() else REPO_ROOT / p

except ImportError:  # Fallback when pydantic-settings is not installed (e.g. minimal test env).

    from pydantic import BaseModel, Field

    class Settings(BaseModel):  # type: ignore[no-redef]
        app_name: str = Field(default=_env("FLIPKART_APP_NAME", "Flipkart Order Intelligence & Support Assistant"))
        app_version: str = Field(default=_env("FLIPKART_APP_VERSION", "1.0.0"))
        environment: str = Field(default=_env("FLIPKART_ENVIRONMENT", "local"))
        debug: bool = Field(default=_env("FLIPKART_DEBUG", "false").lower() in ("1", "true", "yes"))

        repo_url: str = Field(
            default=_env(
                "FLIPKART_REPO_URL",
                "https://github.com/aksharma-15/Flipkart-Order-Intelligence-and-Support-Assistant.git",
            )
        )
        repo_branch: str = Field(default=_env("FLIPKART_REPO_BRANCH", "main"))

        return_risk_model_path: str = Field(default=_env("FLIPKART_RETURN_RISK_MODEL_PATH", "models/return_risk_model.pkl"))
        vision_model_path: str = Field(default=_env("FLIPKART_VISION_MODEL_PATH", "models/product_classifier.pt"))
        orders_dataset_path: str = Field(default=_env("FLIPKART_ORDERS_DATASET_PATH", "data/orders_dataset.csv"))
        sample_images_dir: str = Field(default=_env("FLIPKART_SAMPLE_IMAGES_DIR", "data/sample_images"))
        transcripts_dir: str = Field(default=_env("FLIPKART_TRANSCRIPTS_DIR", "data/transcripts"))

        t_star_rf: float = Field(default=_env_float("FLIPKART_T_STAR_RF", 0.44))
        risk_high_offset: float = Field(default=_env_float("FLIPKART_RISK_HIGH_OFFSET", 0.15))

        vision_num_classes: int = Field(default=_env_int("FLIPKART_VISION_NUM_CLASSES", 10))
        vision_image_size: int = Field(default=_env_int("FLIPKART_VISION_IMAGE_SIZE", 224))

        embedding_model: str = Field(default=_env("FLIPKART_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
        faiss_threshold: float = Field(default=_env_float("FLIPKART_FAISS_THRESHOLD", 1.20))
        rag_top_k: int = Field(default=_env_int("FLIPKART_RAG_TOP_K", 3))

        mlflow_tracking_uri: str = Field(default=_env("FLIPKART_MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow_experiment_name: str = Field(default=_env("FLIPKART_MLFLOW_EXPERIMENT_NAME", "flipkart-order-intelligence"))
        mlflow_register_models: bool = Field(
            default=_env("FLIPKART_MLFLOW_REGISTER_MODELS", "false").lower() in ("1", "true", "yes")
        )
        return_risk_model_name: str = Field(default=_env("FLIPKART_RETURN_RISK_MODEL_NAME", "return-risk-rf"))
        vision_model_name: str = Field(default=_env("FLIPKART_VISION_MODEL_NAME", "product-classifier-resnet18"))
        model_alias_champion: str = Field(default=_env("FLIPKART_MODEL_ALIAS_CHAMPION", "champion"))

        device: str = Field(default=_env("FLIPKART_DEVICE", "cpu"))
        host: str = Field(default=_env("FLIPKART_HOST", "0.0.0.0"))
        port: int = Field(default=_env_int("FLIPKART_PORT", 8000))

        @property
        def return_risk_model_abs(self) -> Path:
            p = Path(self.return_risk_model_path)
            return p if p.is_absolute() else REPO_ROOT / p

        @property
        def vision_model_abs(self) -> Path:
            p = Path(self.vision_model_path)
            return p if p.is_absolute() else REPO_ROOT / p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings (read env once per process)."""
    return Settings()


# Convenience module-level singleton for ``from app.config import settings``.
settings = get_settings()
