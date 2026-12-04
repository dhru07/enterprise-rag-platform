import math
from collections.abc import Sequence
from typing import Protocol


class EmbeddingError(Exception):
    """Base exception for embedding generation errors."""


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when the embedding client is misconfigured."""


class EmbeddingProviderError(EmbeddingError):
    """Raised when the embedding provider fails after retries."""


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of vector (safe on zero vectors)."""
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return [float(value) for value in vector]
    return [float(value) / norm for value in vector]


class EmbeddingClient(Protocol):
    """Protocol for dense text embedding providers."""

    model_name: str
    dimensions: int

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        title: str | None = None,
    ) -> list[list[float]]:
        """Generate normalized document embeddings for indexing."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized query embedding for retrieval."""
        ...
