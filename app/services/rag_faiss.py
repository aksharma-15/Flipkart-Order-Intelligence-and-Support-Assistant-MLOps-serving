"""RAG service — Faiss ``IndexFlatL2`` policy retriever (Part 3).

Knowledge base: 12 Flipkart-style policy chunks (``doc1``..``doc12``).
Embedder: ``SentenceTransformer('all-MiniLM-L6-v2')``.
Groundedness: refuse when the nearest L2 distance is strictly ``> 1.20``.

Loading is lazy and thread-safe so the API can start (and ``/healthz`` can
serve) even before the embedding model is downloaded. If the embedder cannot
be loaded, :func:`retrieve_policy` raises ``RuntimeError`` with a clear
message instead of silently returning a fabricated policy.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Exact KB from part3_agent.ipynb — do not reword; transcripts depend on it.
KB_STRUCTURE: list[dict[str, str]] = [
    {"chunk_id": "c1", "parent_doc_id": "doc1", "text": "Apparel and footwear can be returned within 14 days of delivery. Tags must remain attached."},
    {"chunk_id": "c2", "parent_doc_id": "doc2", "text": "Electronics have a 7-day return window. Devices must be unactivated."},
    {"chunk_id": "c3", "parent_doc_id": "doc3", "text": "Home category items have a 10-day return window."},
    {"chunk_id": "c4", "parent_doc_id": "doc4", "text": "COD refund timelines are 5-7 business days after reverse pickup."},
    {"chunk_id": "c5", "parent_doc_id": "doc5", "text": "Standard delivery SLA is 3-5 days for metro cities."},
    {"chunk_id": "c6", "parent_doc_id": "doc6", "text": "Reverse pickup is eligible for items priced above 500 INR."},
    {"chunk_id": "c7", "parent_doc_id": "doc7", "text": "Prepaid card refunds are credited within 24-48 hours."},
    {"chunk_id": "c8", "parent_doc_id": "doc8", "text": "UPI refunds are processed instantly but may take 24 hours to reflect."},
    {"chunk_id": "c9", "parent_doc_id": "doc9", "text": "Large appliances require a technician visit before a return is approved."},
    {"chunk_id": "c10", "parent_doc_id": "doc10", "text": "Wallet refunds are credited instantly to the user's Flipkart Wallet."},
    {"chunk_id": "c11", "parent_doc_id": "doc11", "text": "Missing accessories must be reported within 48 hours of delivery."},
    {"chunk_id": "c12", "parent_doc_id": "doc12", "text": "Defective product claims require photographic proof uploaded to the app."},
]

_lock = threading.Lock()
_embedder: Any = None
_index: Any = None
_loaded = False


def load_rag_index() -> dict[str, Any]:
    """Build (once) the embedder + Faiss index. Returns status info."""
    global _embedder, _index, _loaded

    with _lock:
        if _loaded and _index is not None:
            return {"loaded": True, "num_chunks": len(KB_STRUCTURE)}
        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            from app.config import get_settings

            model_name = get_settings().embedding_model
            _embedder = SentenceTransformer(model_name)
            texts = [item["text"] for item in KB_STRUCTURE]
            embeddings = _embedder.encode(texts)
            _index = faiss.IndexFlatL2(embeddings.shape[1])
            _index.add(np.array(embeddings, dtype=np.float32))
            _loaded = True
            logger.info(
                "Built Faiss IndexFlatL2 with %d chunks (dim=%d)",
                len(KB_STRUCTURE),
                embeddings.shape[1],
            )
            return {"loaded": True, "num_chunks": len(KB_STRUCTURE)}
        except Exception as exc:
            logger.warning("RAG index unavailable: %s", exc)
            raise RuntimeError(
                "Policy retriever is unavailable (embedding model / faiss not ready). "
                f"Install requirements and ensure '{model_name}' can be downloaded, "
                f"or mock app.services.rag_faiss.retrieve_policy in tests. Cause: {exc}"
            ) from exc


def is_loaded() -> bool:
    return _loaded and _index is not None


def retrieve_policy(query: str, threshold: float | None = None, k: int = 1) -> dict[str, Any]:
    """Retrieve the nearest policy chunk with a groundedness check.

    Returns ``{"text", "score", "status", "parent_doc_id", "chunk_id"}`` where
    ``text`` is ``None`` and ``status`` is
    ``"Refused: Below Groundedness Threshold"`` when distance > threshold.
    """
    from app.config import get_settings

    if threshold is None:
        threshold = float(get_settings().faiss_threshold)
    if not is_loaded():
        load_rag_index()
    assert _embedder is not None and _index is not None
    query_emb = _embedder.encode([query])
    distances, indices = _index.search(np.array(query_emb, dtype=np.float32), k=k)
    best_idx = int(indices[0][0])
    best_dist = float(distances[0][0])
    if best_dist > threshold:
        return {
            "text": None,
            "score": best_dist,
            "status": "Refused: Below Groundedness Threshold",
            "parent_doc_id": None,
            "chunk_id": None,
        }
    chunk = KB_STRUCTURE[best_idx]
    return {
        "text": chunk["text"],
        "score": best_dist,
        "status": "Retrieved",
        "parent_doc_id": chunk["parent_doc_id"],
        "chunk_id": chunk["chunk_id"],
    }


def retrieve_top_k(query: str, k: int = 3) -> tuple[list[float], list[int]]:
    """Raw top-k search (used by ``pipelines/eval_rag.py`` for P@3/R@3)."""
    if not is_loaded():
        load_rag_index()
    assert _embedder is not None and _index is not None
    query_emb = _embedder.encode([query])
    distances, indices = _index.search(np.array(query_emb, dtype=np.float32), k=k)
    return [float(d) for d in distances[0]], [int(i) for i in indices[0]]


def parent_docs_for_indices(indices: list[int]) -> list[str]:
    """Map chunk indices to deduplicated parent doc ids (eval protocol)."""
    docs: list[str] = []
    for idx in indices:
        parent = KB_STRUCTURE[idx]["parent_doc_id"]
        if parent not in docs:
            docs.append(parent)
    return docs
