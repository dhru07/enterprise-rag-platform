import math
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.ingestion.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
    GeminiEmbeddingClient,
    l2_normalize,
)


class _FakeModels:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    def embed_content(self, *, model, contents, config):
        self.calls.append((model, list(contents), config))
        return self._handler(model, contents, config)


class _FakeGenAIClient:
    def __init__(self, handler):
        self.models = _FakeModels(handler)


def test_l2_normalize_produces_unit_vector():
    normalized = l2_normalize([3.0, 4.0])
    assert math.isclose(normalized[0], 0.6, rel_tol=1e-6)
    assert math.isclose(normalized[1], 0.8, rel_tol=1e-6)
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_missing_api_key_raises_configuration_error():
    client = GeminiEmbeddingClient(api_key=None)
    with pytest.raises(EmbeddingConfigurationError, match="GEMINI_API_KEY"):
        client.embed_documents(["hello"])


def test_embed_documents_batches_normalizes_and_sets_task_type():
    def handler(model, contents, config):
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[3.0, 4.0, 0.0, 0.0])
                for _ in contents
            ]
        )

    fake_genai = _FakeGenAIClient(handler)
    client = GeminiEmbeddingClient(
        client=fake_genai,
        model="gemini-embedding-001",
        dimensions=4,
        batch_size=2,
    )

    vectors = client.embed_documents(
        ["chunk 1", "chunk 2", "chunk 3"],
        title="Employee Handbook",
    )

    assert len(vectors) == 3
    assert len(fake_genai.models.calls) == 2
    assert len(fake_genai.models.calls[0][1]) == 2
    assert len(fake_genai.models.calls[1][1]) == 1

    _, _, first_config = fake_genai.models.calls[0]
    assert first_config.task_type == "RETRIEVAL_DOCUMENT"
    assert first_config.output_dimensionality == 4
    assert first_config.title == "Employee Handbook"

    # Truncated dimension (<3072) must be L2-normalized.
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-6)


def test_embed_query_uses_retrieval_query_task_type():
    def handler(model, contents, config):
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.0, 3.0, 4.0, 0.0])]
        )

    fake_genai = _FakeGenAIClient(handler)
    client = GeminiEmbeddingClient(client=fake_genai, dimensions=4)

    vector = client.embed_query("What is the leave policy?")

    assert len(fake_genai.models.calls) == 1
    _, _, config = fake_genai.models.calls[0]
    assert config.task_type == "RETRIEVAL_QUERY"
    assert math.isclose(vector[1], 0.6, rel_tol=1e-6)
    assert math.isclose(vector[2], 0.8, rel_tol=1e-6)


def test_retries_transient_errors_with_exponential_backoff():
    attempts = 0
    sleep_delays: list[float] = []

    def handler(model, contents, config):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise genai_errors.ServerError(503, {"error": {"message": "busy"}})
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0, 0.0])]
        )

    fake_genai = _FakeGenAIClient(handler)
    client = GeminiEmbeddingClient(
        client=fake_genai,
        dimensions=4,
        max_retries=3,
        base_delay_seconds=0.25,
        sleep_fn=sleep_delays.append,
    )

    vectors = client.embed_documents(["retry me"])

    assert attempts == 3
    assert sleep_delays == [0.25, 0.5]
    assert vectors == [[1.0, 0.0, 0.0, 0.0]]


def test_non_retryable_client_error_fails_immediately():
    attempts = 0
    sleep_delays: list[float] = []

    def handler(model, contents, config):
        nonlocal attempts
        attempts += 1
        raise genai_errors.ClientError(400, {"error": {"message": "bad request"}})

    fake_genai = _FakeGenAIClient(handler)
    client = GeminiEmbeddingClient(
        client=fake_genai,
        dimensions=4,
        max_retries=3,
        sleep_fn=sleep_delays.append,
    )

    with pytest.raises(EmbeddingProviderError, match="Gemini embedding request failed"):
        client.embed_documents(["bad"])

    assert attempts == 1
    assert sleep_delays == []
