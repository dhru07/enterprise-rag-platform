import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.ingestion.embeddings.base import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
    l2_normalize,
)

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gemini-embedding-001"
_DEFAULT_DIMENSIONS = 1536
_FULL_MODEL_DIMENSIONS = 3072
_MAX_BATCH_SIZE = 100


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError):
        return exc.code is None or exc.code == 429 or exc.code >= 500
    return False


class GeminiEmbeddingClient:
    """Gemini embedding client with batching, retries, and MRL normalization."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = _DEFAULT_MODEL,
        dimensions: int = _DEFAULT_DIMENSIONS,
        batch_size: int = 50,
        max_retries: int = 3,
        base_delay_seconds: float = 0.5,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if dimensions <= 0:
            raise EmbeddingConfigurationError(
                "dimensions must be greater than zero."
            )
        if not 1 <= batch_size <= _MAX_BATCH_SIZE:
            raise EmbeddingConfigurationError(
                f"batch_size must be between 1 and {_MAX_BATCH_SIZE}."
            )
        if max_retries < 0:
            raise EmbeddingConfigurationError(
                "max_retries cannot be negative."
            )

        self.api_key = api_key
        self.model_name = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self._client = client
        self._sleep_fn = sleep_fn

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise EmbeddingConfigurationError(
                    "GEMINI_API_KEY is required to generate Gemini embeddings."
                )
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        client = self._get_client()

        config_kwargs: dict[str, Any] = {
            "task_type": task_type,
            "output_dimensionality": self.dimensions,
        }
        if title and task_type == "RETRIEVAL_DOCUMENT":
            config_kwargs["title"] = title

        config = genai_types.EmbedContentConfig(**config_kwargs)

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self.model_name,
                    contents=list(texts),
                    config=config,
                )
                embeddings = response.embeddings or []
                if len(embeddings) != len(texts):
                    raise EmbeddingProviderError(
                        f"Expected {len(texts)} embeddings, received "
                        f"{len(embeddings)}."
                    )

                vectors: list[list[float]] = []
                for item in embeddings:
                    values = list(item.values or [])
                    if len(values) != self.dimensions:
                        raise EmbeddingProviderError(
                            f"Expected vector of dimension {self.dimensions}, "
                            f"received {len(values)}."
                        )
                    if self.dimensions < _FULL_MODEL_DIMENSIONS:
                        vectors.append(l2_normalize(values))
                    else:
                        vectors.append(values)

                return vectors

            except EmbeddingProviderError:
                raise
            except Exception as exc:
                last_error = exc
                if not _is_retryable_error(exc) or attempt >= self.max_retries:
                    raise EmbeddingProviderError(
                        f"Gemini embedding request failed: {exc}"
                    ) from exc

                delay = self.base_delay_seconds * (2**attempt)
                logger.warning(
                    "Retrying Gemini embedding batch after transient error.",
                    extra={
                        "attempt": attempt + 1,
                        "max_retries": self.max_retries,
                        "delay_seconds": delay,
                        "model": self.model_name,
                    },
                )
                self._sleep_fn(delay)

        raise EmbeddingProviderError(
            f"Gemini embedding request failed after retries: {last_error}"
        )

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        title: str | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            all_vectors.extend(
                self._embed_batch(
                    batch,
                    task_type="RETRIEVAL_DOCUMENT",
                    title=title,
                )
            )
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Query text cannot be empty.")
        vectors = self._embed_batch(
            [text],
            task_type="RETRIEVAL_QUERY",
        )
        return vectors[0]
