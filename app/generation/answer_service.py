from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from app.generation.citations import validate_citations
from app.generation.llm import LLMClient
from app.generation.prompts import (
    NO_ANSWER_TEXT,
    ConversationTurn,
    build_generation_messages,
)
from app.retrieval.context_builder import ContextBuilder, ContextCitation
from app.retrieval.filters import RetrievalFilters
from app.retrieval.reranker import NoOpReranker, Reranker
from app.retrieval.schemas import RetrievedChunk

AnswerStatus = Literal["answered", "no_answer", "citation_validation_failed"]


class Retriever(Protocol):
    """Protocol satisfied by Dense, Sparse, and Hybrid retrievers."""

    def retrieve(
        self,
        query: str,
        *,
        filters: RetrievalFilters,
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        ...


@dataclass(frozen=True)
class AnswerResult:
    """Grounded answer response with verified citations and provenance."""

    question: str
    answer: str
    status: AnswerStatus
    answered: bool
    citations: list[ContextCitation]
    retrieved_count: int
    context_tokens: int
    refusal_reason: str | None = None
    provider: str | None = None
    model: str | None = None
    used_fallback: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class AnswerService:
    """End-to-end RAG answer service: retrieve, rerank, gate, generate, verify."""

    def __init__(
        self,
        *,
        retriever: Retriever,
        llm_client: LLMClient,
        reranker: Reranker | None = None,
        context_builder: ContextBuilder | None = None,
        retrieval_top_k: int = 20,
        rerank_top_k: int = 5,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        retry_on_invalid_citations: bool = True,
    ) -> None:
        if retrieval_top_k <= 0 or rerank_top_k <= 0:
            raise ValueError("retrieval_top_k and rerank_top_k must be positive.")

        self.retriever = retriever
        self.llm_client = llm_client
        self.reranker = reranker or NoOpReranker()
        self.context_builder = context_builder or ContextBuilder()
        self.retrieval_top_k = retrieval_top_k
        self.rerank_top_k = rerank_top_k
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.retry_on_invalid_citations = retry_on_invalid_citations

    def answer(
        self,
        *,
        question: str,
        filters: RetrievalFilters,
        history: Sequence[ConversationTurn] | None = None,
    ) -> AnswerResult:
        if not question or not question.strip():
            raise ValueError("Question must not be empty.")

        candidates = self.retriever.retrieve(
            question,
            filters=filters,
            top_k=self.retrieval_top_k,
        )
        reranked = self.reranker.rerank(
            question,
            candidates,
            top_k=self.rerank_top_k,
        )
        assembled = self.context_builder.build(reranked)

        if not assembled.should_answer:
            return AnswerResult(
                question=question,
                answer=NO_ANSWER_TEXT,
                status="no_answer",
                answered=False,
                citations=[],
                retrieved_count=len(candidates),
                context_tokens=0,
                refusal_reason=assembled.refusal_reason,
            )

        system_prompt, messages = build_generation_messages(
            question=question,
            assembled_context=assembled,
            history=history,
            as_of=filters.as_of,
            include_historical=filters.include_historical,
        )

        llm_response = self.llm_client.generate(
            system_prompt=system_prompt,
            messages=messages,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )

        validation = validate_citations(llm_response.text, assembled.citations)

        if not validation.is_valid and self.retry_on_invalid_citations:
            valid_numbers = ", ".join(
                f"[{c.citation_index}]" for c in assembled.citations
            )
            correction_messages = [
                *messages,
                {"role": "assistant", "content": llm_response.text},
                {
                    "role": "user",
                    "content": (
                        f"Your previous answer failed citation validation "
                        f"({validation.error_reason}). Rewrite the answer using "
                        f"ONLY valid citation markers ({valid_numbers}), or "
                        f"respond with '{NO_ANSWER_TEXT}' if evidence is insufficient."
                    ),
                },
            ]
            llm_response = self.llm_client.generate(
                system_prompt=system_prompt,
                messages=correction_messages,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
            validation = validate_citations(
                llm_response.text,
                assembled.citations,
            )

        if not validation.is_valid:
            return AnswerResult(
                question=question,
                answer=NO_ANSWER_TEXT,
                status="citation_validation_failed",
                answered=False,
                citations=[],
                retrieved_count=len(candidates),
                context_tokens=assembled.total_tokens,
                refusal_reason=validation.error_reason,
                provider=llm_response.provider,
                model=llm_response.model,
                used_fallback=llm_response.used_fallback,
                prompt_tokens=llm_response.prompt_tokens,
                completion_tokens=llm_response.completion_tokens,
            )

        if validation.is_no_answer:
            return AnswerResult(
                question=question,
                answer=NO_ANSWER_TEXT,
                status="no_answer",
                answered=False,
                citations=[],
                retrieved_count=len(candidates),
                context_tokens=assembled.total_tokens,
                refusal_reason="llm_insufficient_evidence",
                provider=llm_response.provider,
                model=llm_response.model,
                used_fallback=llm_response.used_fallback,
                prompt_tokens=llm_response.prompt_tokens,
                completion_tokens=llm_response.completion_tokens,
            )

        return AnswerResult(
            question=question,
            answer=llm_response.text,
            status="answered",
            answered=True,
            citations=validation.used_citations,
            retrieved_count=len(candidates),
            context_tokens=assembled.total_tokens,
            refusal_reason=None,
            provider=llm_response.provider,
            model=llm_response.model,
            used_fallback=llm_response.used_fallback,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
        )
