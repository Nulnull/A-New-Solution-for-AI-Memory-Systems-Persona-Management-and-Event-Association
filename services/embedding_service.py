"""
Embedding Service: singleton that loads a sentence-transformers model
and provides vectorization + similarity search utilities.

All encode operations are offloaded to a thread pool to avoid blocking
the async event loop.

Place this file at: services/embedding_service.py
"""
import logging
import asyncio
import numpy as np
from typing import List, Optional

logger = logging.getLogger(__name__)

# ─── Singleton ───────────────────────────────────────────────────────

_instance: Optional["EmbeddingService"] = None


def get_embedding_service() -> "EmbeddingService":
    """Return the global EmbeddingService singleton (lazy-init)."""
    global _instance
    if _instance is None:
        _instance = EmbeddingService()
    return _instance


class EmbeddingService:
    """
    Wraps a sentence-transformers model for local embedding generation.

    • Model is loaded lazily on first call to ensure_loaded().
    • All heavy computation is run in a thread executor so it never
      blocks the FastAPI event loop.
    • Provides cosine similarity helpers for in-memory vector search.
    """

    def __init__(self):
        self._model = None
        self._model_name: str = ""
        self._dim: int = 0          # embedding dimension (set after load)
        self._load_lock = asyncio.Lock()

    # ─── Model Loading ───────────────────────────────────────────────

    def _load_model_sync(self, model_name: str):
        """Synchronous model loading (called inside executor)."""
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {model_name} ...")
        model = SentenceTransformer(model_name)
        # Warm up with a dummy encode to pre-compile
        dummy = model.encode(["warmup"], show_progress_bar=False)
        dim = dummy.shape[1]
        logger.info(f"Embedding model loaded: {model_name} (dim={dim})")
        return model, dim

    async def ensure_loaded(self, model_name: str = ""):
        """
        Ensure the model is loaded. Safe to call multiple times —
        only the first call actually loads; subsequent calls are no-ops.
        """
        if self._model is not None:
            return

        async with self._load_lock:
            # Double-check after acquiring lock
            if self._model is not None:
                return

            from app_config import AppConfig
            cfg = AppConfig()
            if not model_name:
                model_name = cfg.hyper.get("embedding_model_name", "all-MiniLM-L6-v2")

            loop = asyncio.get_running_loop()
            model, dim = await loop.run_in_executor(None, self._load_model_sync, model_name)
            self._model = model
            self._model_name = model_name
            self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # ─── Encoding ────────────────────────────────────────────────────

    def _encode_sync(self, texts: List[str]) -> np.ndarray:
        """Synchronous batch encode. Returns (N, dim) float32 array."""
        if not self._model:
            raise RuntimeError("Embedding model not loaded. Call ensure_loaded() first.")
        return self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

    async def encode(self, texts: List[str]) -> np.ndarray:
        """
        Async batch encode. Returns (N, dim) float32 ndarray.
        Embeddings are L2-normalized so dot product == cosine similarity.
        """
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._encode_sync, texts)

    async def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text. Returns (dim,) float32 vector."""
        result = await self.encode([text])
        return result[0]

    # ─── Similarity Utilities ────────────────────────────────────────

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        Cosine similarity between two vectors.
        If vectors are already L2-normalized, this is just the dot product.
        """
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    @staticmethod
    def cosine_similarity_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """
        Cosine similarity between a query vector (dim,) and a matrix (N, dim).
        Returns: (N,) similarity scores.
        Since embeddings are L2-normalized, this simplifies to matrix @ query.
        """
        if matrix.shape[0] == 0:
            return np.array([], dtype=np.float32)
        q_norm = np.linalg.norm(query)
        if q_norm == 0:
            return np.zeros(matrix.shape[0], dtype=np.float32)
        query_n = query / q_norm
        m_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        m_norms = np.where(m_norms == 0, 1, m_norms)
        matrix_n = matrix / m_norms
        return (matrix_n @ query_n).astype(np.float32)

    @staticmethod
    def top_k_indices(scores: np.ndarray, k: int, threshold: float = 0.0) -> List[int]:
        """
        Return indices of top-k scores that exceed threshold,
        sorted by score descending.
        """
        if scores.size == 0:
            return []
        mask = scores >= threshold
        valid_indices = np.where(mask)[0]
        if valid_indices.size == 0:
            return []
        valid_scores = scores[valid_indices]
        sorted_order = np.argsort(-valid_scores)
        top = sorted_order[:k]
        return valid_indices[top].tolist()

    # ─── Serialization Helpers (for SQLite BLOB) ─────────────────────

    @staticmethod
    def to_bytes(vec: np.ndarray) -> bytes:
        """Serialize a float32 vector to bytes for SQLite BLOB storage."""
        return vec.astype(np.float32).tobytes()

    @staticmethod
    def from_bytes(data: bytes, dim: int = 0) -> np.ndarray:
        """Deserialize bytes back to a float32 vector."""
        return np.frombuffer(data, dtype=np.float32).copy()

    @staticmethod
    def from_bytes_or_none(data, dim: int = 0) -> Optional[np.ndarray]:
        """Safely deserialize, returning None if data is None or empty."""
        if data is None or len(data) == 0:
            return None
        return np.frombuffer(data, dtype=np.float32).copy()