import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

import groq
import httpx
import pytest
from google.genai import errors as genai_errors

from app.generation import (
    NO_ANSWER_TEXT,
    AnswerService,
    ConversationTurn,
    FallbackLLMClient,
    GeminiLLMClient,
    GroqLLMClient,
    LLMConfigurationError,
    LLMProviderError,
    LLMResponse,
    build_generation_messages,
    extract_citation_indices,
    validate_citations,
)
from app.ingestion.chunking.tokenizer import WhitespaceTokenCounter
from app.retrieval.context_builder import ContextBuilder, ContextCitation
from app.retrieval.filters import RetrievalFilters
from app.retrieval.schemas import RetrievedChunk


def _make_retrieved_chunk(
    content: str,
    *,
    score: float = 0.9,
    version_number: int = 1,
    section_title: str = "Leave Policy",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_version_id=uuid.uuid4(),
        version_number=version_number,
        chunk_index=0,
        content=content,
        content_hash=f"hash-{uuid.uuid4().hex}",
        document_title="Employee Handbook",
        original_filename="handbook.pdf",
        file_type="pdf",
        page_start=2,
        page_end=2,
        section_title=section_title,
        publication_status="published",
        score=score,
        retrieval_source="hybrid",
    )


def test_gemini_llm_client_maps_history_retries_and_usage():
    attempts = 0
    delays: list[float] = []
    captured_calls = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            nonlocal attempts
            attempts += 1
            captured_calls.append((model, contents, config))
            if attempts == 1:
                raise genai_errors.ServerError(503, {"error": {"message": "busy"}})
            return SimpleNamespace(
                text="Staff get 25 days [1].",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=40,
                    candidates_token_count=8,
                    total_token_count=48,
                ),
            )

    client = GeminiLLMClient(
        client=SimpleNamespace(models=_FakeModels()),
        max_retries=2,
        base_delay_seconds=0.1,
        sleep_fn=delays.append,
    )

    resp = client.generate(
        system_prompt="Be grounded.",
        messages=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "How many leave days?"},
        ],
    )

    assert attempts == 2
    assert delays == [0.1]
    assert resp.provider == "gemini"
    assert resp.text == "Staff get 25 days [1]."
    assert resp.prompt_tokens == 40
    assert resp.completion_tokens == 8
    assert resp.total_tokens == 48

    _, contents, config = captured_calls[0]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert config.system_instruction == "Be grounded."


def test_groq_llm_client_retries_and_missing_key():
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        GroqLLMClient(api_key=None).generate(
            system_prompt="sys",
            messages=[{"role": "user", "content": "hi"}],
        )

    attempts = 0

    class _FakeCompletions:
        def create(self, *, model, messages, temperature, max_tokens):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(429, request=req)
                raise groq.RateLimitError("rate limited", response=resp, body=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Groq answer [1]."))],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5, total_tokens=25),
            )

    fake_groq = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    client = GroqLLMClient(client=fake_groq, max_retries=1, base_delay_seconds=0.0, sleep_fn=lambda _: None)

    result = client.generate(
        system_prompt="System rule",
        messages=[{"role": "user", "content": "Question"}],
    )
    assert attempts == 2
    assert result.provider == "groq"
    assert result.text == "Groq answer [1]."
    assert result.total_tokens == 25


def test_fallback_llm_client_switches_to_groq_on_gemini_failure():
    class _FailingPrimary:
        provider_name = "gemini"
        model_name = "gemini-2.5-flash"

        def generate(self, **kwargs):
            raise LLMProviderError("Gemini 503 unavailable")

    class _HealthyFallback:
        provider_name = "groq"
        model_name = "llama-3.3-70b-versatile"

        def generate(self, **kwargs):
            return LLMResponse(
                text="Fallback answer [1].",
                provider="groq",
                model="llama-3.3-70b-versatile",
            )

    client = FallbackLLMClient(
        primary=_FailingPrimary(),
        fallback=_HealthyFallback(),
    )
    resp = client.generate(
        system_prompt="sys",
        messages=[{"role": "user", "content": "q"}],
    )
    assert resp.provider == "groq"
    assert resp.used_fallback is True
    assert resp.text == "Fallback answer [1]."


def test_citation_extraction_and_validation():
    c1 = ContextCitation(
        citation_index=1,
        organization_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_version_id=uuid.uuid4(),
        version_number=2,
        chunk_id=uuid.uuid4(),
        chunk_index=0,
        content_hash="h1",
        document_title="Policy",
        original_filename="policy.pdf",
        file_type="pdf",
        page_start=1,
        page_end=1,
        section_title="Leave",
        publication_status="published",
        relevance_score=0.9,
        excerpt="25 days",
    )

    assert extract_citation_indices("Claim [1, 2] and again [1].") == [1, 2]

    valid = validate_citations("Employees get 25 days [1].", [c1])
    assert valid.is_valid is True
    assert valid.used_citations == [c1]

    invalid_ref = validate_citations("Employees get 25 days [99].", [c1])
    assert invalid_ref.is_valid is False
    assert invalid_ref.invalid_indices == [99]

    missing_ref = validate_citations("Employees get 25 days.", [c1])
    assert missing_ref.is_valid is False
    assert "missing" in (missing_ref.error_reason or "").lower()

    no_ans = validate_citations(NO_ANSWER_TEXT, [c1])
    assert no_ans.is_valid is True
    assert no_ans.is_no_answer is True


def test_build_generation_messages_includes_history_and_temporal_scope():
    chunk = _make_retrieved_chunk("Historical 2025 policy granted 20 days.", score=0.9)
    assembled = ContextBuilder(
        min_top_score=0.1,
        min_chunk_score=0.1,
        tokenizer=WhitespaceTokenCounter(),
    ).build([chunk])

    sys_prompt, messages = build_generation_messages(
        question="What was the policy in March 2025?",
        assembled_context=assembled,
        history=[
            ConversationTurn(role="user", content="Hi"),
            ConversationTurn(role="assistant", content="Hello!"),
        ],
        as_of=datetime(2025, 3, 1, tzinfo=UTC),
    )

    assert "Authorized Evidence" in sys_prompt
    assert len(messages) == 3
    assert "2025-03-01" in messages[-1]["content"]


def test_answer_service_short_circuits_no_answer_without_calling_llm():
    llm_calls = 0

    class _SpyLLM:
        provider_name = "gemini"
        model_name = "gemini-2.5-flash"

        def generate(self, **kwargs):
            nonlocal llm_calls
            llm_calls += 1
            return LLMResponse(text="should not run", provider="gemini", model="m")

    class _EmptyRetriever:
        def retrieve(self, query, *, filters, top_k=10):
            return []

    service = AnswerService(
        retriever=_EmptyRetriever(),
        llm_client=_SpyLLM(),
        context_builder=ContextBuilder(tokenizer=WhitespaceTokenCounter()),
    )

    result = service.answer(
        question="Unknown topic",
        filters=RetrievalFilters(organization_id=uuid.uuid4()),
    )

    assert llm_calls == 0
    assert result.answered is False
    assert result.status == "no_answer"
    assert result.refusal_reason == "no_evidence_retrieved"
    assert result.citations == []


def test_answer_service_retries_invalid_citations_and_fails_closed():
    chunk = _make_retrieved_chunk("Employees receive 25 annual leave days.", score=0.95)

    class _StaticRetriever:
        def retrieve(self, query, *, filters, top_k=10):
            return [chunk]

    # Case 1: Model fixes invalid citation [9] on retry.
    responses = iter([
        LLMResponse(text="Employees get 25 days [9].", provider="gemini", model="m"),
        LLMResponse(text="Employees get 25 days [1].", provider="gemini", model="m"),
    ])

    class _SequenceLLM:
        provider_name = "gemini"
        model_name = "m"

        def __init__(self, seq):
            self._seq = seq

        def generate(self, **kwargs):
            return next(self._seq)

    service = AnswerService(
        retriever=_StaticRetriever(),
        llm_client=_SequenceLLM(responses),
        context_builder=ContextBuilder(
            min_top_score=0.1,
            min_chunk_score=0.1,
            tokenizer=WhitespaceTokenCounter(),
        ),
    )

    res = service.answer(
        question="How many days?",
        filters=RetrievalFilters(organization_id=chunk.organization_id),
    )
    assert res.answered is True
    assert res.status == "answered"
    assert len(res.citations) == 1
    assert res.citations[0].chunk_id == chunk.chunk_id

    # Case 2: Model keeps hallucinating [99] -> fails closed.
    bad_responses = iter([
        LLMResponse(text="Claim [99].", provider="gemini", model="m"),
        LLMResponse(text="Still bad [99].", provider="gemini", model="m"),
    ])
    failing_service = AnswerService(
        retriever=_StaticRetriever(),
        llm_client=_SequenceLLM(bad_responses),
        context_builder=ContextBuilder(
            min_top_score=0.1,
            min_chunk_score=0.1,
            tokenizer=WhitespaceTokenCounter(),
        ),
    )
    failed_res = failing_service.answer(
        question="How many days?",
        filters=RetrievalFilters(organization_id=chunk.organization_id),
    )
    assert failed_res.answered is False
    assert failed_res.status == "citation_validation_failed"
    assert failed_res.citations == []
