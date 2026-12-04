import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.generation.answer_service import AnswerResult
from app.generation.citations import (
    extract_citation_indices,
    is_no_answer_response,
    validate_citations,
)
from app.retrieval.context_builder import ContextCitation

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CITATION_STRIP_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")

_STOPWORDS = frozenset({
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "into",
    "under",
    "per",
    "not",
    "can",
    "must",
    "will",
    "only",
    "all",
    "any",
    "they",
    "their",
    "than",
    "when",
    "what",
    "which",
})


def _content_tokens(text: str) -> set[str]:
    cleaned = _CITATION_STRIP_RE.sub("", text.lower())
    return {
        tok
        for tok in _WORD_RE.findall(cleaned)
        if tok not in _STOPWORDS and (len(tok) >= 3 or tok.isdigit())
    }


def faithfulness_score(
    answer_text: str,
    used_citations: Sequence[ContextCitation],
) -> float:
    """Measure fraction of answer sentences grounded in cited source excerpts."""
    if is_no_answer_response(answer_text):
        return 1.0 if not used_citations else 0.0
    if not used_citations:
        return 0.0

    citation_map = {c.citation_index: c.excerpt for c in used_citations}
    all_evidence_tokens = _content_tokens(
        " ".join(c.excerpt for c in used_citations)
    )

    sentences = [
        part.strip()
        for part in _SENTENCE_SPLIT_RE.split(answer_text.strip())
        if part.strip()
    ]
    if not sentences:
        return 0.0

    grounded_count = 0
    evaluated_count = 0

    for sentence in sentences:
        sent_tokens = _content_tokens(sentence)
        if not sent_tokens:
            continue
        evaluated_count += 1

        cited_indices = extract_citation_indices(sentence)
        if cited_indices:
            evidence_tokens = _content_tokens(
                " ".join(citation_map.get(idx, "") for idx in cited_indices)
            )
        else:
            evidence_tokens = all_evidence_tokens

        overlap = len(sent_tokens & evidence_tokens) / len(sent_tokens)
        if overlap >= 0.5:
            grounded_count += 1

    if evaluated_count == 0:
        return 0.0
    return grounded_count / evaluated_count


def answer_relevance_score(
    answer_text: str,
    *,
    question: str,
    expected_facts: Sequence[str],
    should_answer: bool,
) -> float:
    """Measure fact coverage for answerable queries or refusal correctness."""
    is_refusal = is_no_answer_response(answer_text)
    if not should_answer:
        return 1.0 if is_refusal else 0.0

    if is_refusal:
        return 0.0

    normalized_answer = " ".join(answer_text.lower().split())
    if expected_facts:
        hits = sum(
            1
            for fact in expected_facts
            if " ".join(fact.lower().split()) in normalized_answer
        )
        return hits / len(expected_facts)

    q_tokens = _content_tokens(question)
    a_tokens = _content_tokens(answer_text)
    if not q_tokens:
        return 1.0
    return len(q_tokens & a_tokens) / len(q_tokens)


def citation_correctness_score(
    answer_text: str,
    *,
    used_citations: Sequence[ContextCitation],
    expected_doc_keys: Sequence[str],
    doc_id_to_key: Mapping[str, str],
    should_answer: bool,
) -> float:
    """Verify valid [n] citations and coverage of expected source documents."""
    validation = validate_citations(answer_text, used_citations)
    if not should_answer:
        return 1.0 if (validation.is_valid and validation.is_no_answer) else 0.0

    if not validation.is_valid or validation.is_no_answer:
        return 0.0

    if not expected_doc_keys:
        return 1.0

    cited_keys = {
        doc_id_to_key.get(str(citation.document_id), "")
        for citation in used_citations
    }
    expected_set = set(expected_doc_keys)
    return len(cited_keys & expected_set) / len(expected_set)


def context_relevance_score(
    *,
    retrieved_doc_keys: Sequence[str],
    expected_doc_keys: Sequence[str],
    should_answer: bool,
) -> float:
    """Measure precision of retrieved context documents."""
    if not should_answer:
        return 1.0 if not retrieved_doc_keys else 0.0

    if not retrieved_doc_keys:
        return 0.0

    expected_set = set(expected_doc_keys)
    relevant_hits = sum(1 for key in retrieved_doc_keys if key in expected_set)
    return relevant_hits / len(retrieved_doc_keys)


@dataclass(frozen=True)
class GenerationEvalCaseResult:
    """Generation, citation, security, and operational metrics for one question."""

    question_id: str
    category: str
    should_answer: bool
    answered: bool
    faithfulness: float
    answer_relevance: float
    citation_correctness: float
    context_relevance: float
    unauthorized_citations: int
    latency_ms: float
    total_tokens: int


@dataclass(frozen=True)
class GenerationEvalSummary:
    """Aggregate generation metrics across an evaluation run."""

    total_questions: int
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_citation_correctness: float
    mean_context_relevance: float
    no_answer_accuracy: float
    total_unauthorized_citations: int
    avg_latency_ms: float
    total_tokens: int


def evaluate_generation_case(
    *,
    question_id: str,
    category: str,
    question: str,
    should_answer: bool,
    expected_doc_keys: Sequence[str],
    forbidden_doc_keys: Sequence[str],
    expected_facts: Sequence[str],
    doc_id_to_key: Mapping[str, str],
    result: AnswerResult,
    context_doc_keys: Sequence[str],
    latency_ms: float,
) -> GenerationEvalCaseResult:
    """Evaluate one AnswerResult against ground-truth expectations."""
    forbidden_set = set(forbidden_doc_keys)
    unauthorized_citations = sum(
        1
        for citation in result.citations
        if doc_id_to_key.get(str(citation.document_id), "") in forbidden_set
    )

    tokens = (result.prompt_tokens or 0) + (result.completion_tokens or 0)

    return GenerationEvalCaseResult(
        question_id=question_id,
        category=category,
        should_answer=should_answer,
        answered=result.answered,
        faithfulness=faithfulness_score(result.answer, result.citations),
        answer_relevance=answer_relevance_score(
            result.answer,
            question=question,
            expected_facts=expected_facts,
            should_answer=should_answer,
        ),
        citation_correctness=citation_correctness_score(
            result.answer,
            used_citations=result.citations,
            expected_doc_keys=expected_doc_keys,
            doc_id_to_key=doc_id_to_key,
            should_answer=should_answer,
        ),
        context_relevance=context_relevance_score(
            retrieved_doc_keys=context_doc_keys,
            expected_doc_keys=expected_doc_keys,
            should_answer=should_answer,
        ),
        unauthorized_citations=unauthorized_citations,
        latency_ms=latency_ms,
        total_tokens=tokens,
    )


def aggregate_generation_results(
    results: Sequence[GenerationEvalCaseResult],
) -> GenerationEvalSummary:
    if not results:
        raise ValueError("Cannot aggregate empty generation results.")

    n = len(results)
    unanswerable = [item for item in results if not item.should_answer]
    no_answer_hits = sum(1 for item in unanswerable if not item.answered)
    no_answer_acc = (
        no_answer_hits / len(unanswerable) if unanswerable else 1.0
    )

    return GenerationEvalSummary(
        total_questions=n,
        mean_faithfulness=sum(item.faithfulness for item in results) / n,
        mean_answer_relevance=sum(item.answer_relevance for item in results) / n,
        mean_citation_correctness=(
            sum(item.citation_correctness for item in results) / n
        ),
        mean_context_relevance=sum(item.context_relevance for item in results) / n,
        no_answer_accuracy=no_answer_acc,
        total_unauthorized_citations=sum(
            item.unauthorized_citations for item in results
        ),
        avg_latency_ms=sum(item.latency_ms for item in results) / n,
        total_tokens=sum(item.total_tokens for item in results),
    )
