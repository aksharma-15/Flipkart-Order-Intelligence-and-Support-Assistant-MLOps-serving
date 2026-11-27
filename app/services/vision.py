"""Vision service — Fashion-MNIST ResNet-18 classifier (Part 2).

The artifact ``models/product_classifier.pt`` is a bare ``state_dict`` for
``resnet18`` with ``fc`` replaced by ``Linear(512, 10)``. Inference uses the
exact Part 2 preprocessing: Grayscale(3) -> Resize(224) -> ToTensor ->
ImageNet Normalize. ``weights=None`` is used at construction because the
pretrained backbone weights are already baked into the saved ``state_dict``;
this also keeps serving fully offline.
"""

from __future__ import annotations

import io
import logging
import threading
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

_lock = threading.Lock()
_model: Any = None
_transform: Any = None
_device: Any = None
_loaded_path: Optional[Path] = None


def _resolve_path(path: str | Path | None) -> Path:
    from app.config import get_settings

    if path is not None:
        return Path(path)
    return get_settings().vision_model_abs


def _build_transform():
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def load_vision_model(path: str | Path | None = None):
    """Load (once) the ResNet-18 classifier and return the model."""
    global _model, _transform, _device, _loaded_path

    resolved = _resolve_path(path)
    with _lock:
        if _model is not None and _loaded_path == resolved:
            return _model
        if not resolved.exists():
            raise FileNotFoundError(
                f"Vision model not found at {resolved}. "
                "Train it with: python pipelines/train_vision.py"
            )
        import torch
        from torchvision import models

        from app.config import get_settings

        settings = get_settings()
        _device = torch.device(
            "cuda" if (settings.device == "cuda" and torch.cuda.is_available()) else "cpu"
        )
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, settings.vision_num_classes)
        state = torch.load(resolved, map_location=_device)
        model.load_state_dict(state)
        model.to(_device)
        model.eval()
        _model = model
        _transform = _build_transform()
        _loaded_path = resolved
        logger.info("Loaded vision model from %s on %s", resolved, _device)
        return _model


def is_loaded() -> bool:
    return _model is not None


def warmup() -> None:
    """Run one dummy forward pass so the first real request is fast."""
    import torch

    model = load_vision_model()
    dummy = torch.zeros((1, 3, 224, 224), device=_device)
    with torch.no_grad():
        model(dummy)
    logger.info("Vision warm-up pass complete.")


def _predict_tensor(tensor) -> dict[str, Any]:
    import torch

    model = load_vision_model()
    with torch.no_grad():
        outputs = model(tensor.to(_device))
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        conf, pred = torch.max(probs, 0)
    return {
        "predicted_category": CLASS_NAMES[int(pred.item())],
        "confidence": float(conf.item()),
    }


def classify_image_path(image_path: str | Path) -> dict[str, Any]:
    """Classify an image file on disk (mirrors the notebook helper)."""
    from PIL import Image

    load_vision_model()
    try:
        img = Image.open(image_path)
        tensor = _transform(img).unsqueeze(0)
        return _predict_tensor(tensor)
    except Exception as exc:  # Notebook behaviour: never raise on bad images.
        logger.warning("Image classification failed for %s: %s", image_path, exc)
        return {"predicted_category": "Error loading image", "confidence": 0.0}


def classify_image_bytes(data: bytes) -> dict[str, Any]:
    """Classify raw image bytes (used by the multipart upload endpoint)."""
    from PIL import Image

    load_vision_model()
    try:
        img = Image.open(io.BytesIO(data))
        tensor = _transform(img).unsqueeze(0)
        return _predict_tensor(tensor)
    except Exception as exc:
        logger.warning("Image classification failed for uploaded bytes: %s", exc)
        return {"predicted_category": "Error loading image", "confidence": 0.0}
