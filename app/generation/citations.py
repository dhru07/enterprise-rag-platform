import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.generation.prompts import NO_ANSWER_TEXT
from app.retrieval.context_builder import ContextCitation

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

_REFUSAL_PHRASES = (
    "cannot answer this question based on the authorized organizational documents",
    "do not have enough information",
    "insufficient evidence",
    "not mentioned in the provided",
)


@dataclass(frozen=True)
class CitationValidationResult:
    """Result of validating inline [n] citations against ContextCitations."""

    is_valid: bool
    is_no_answer: bool
    cited_indices: list[int]
    invalid_indices: list[int]
    used_citations: list[ContextCitation]
    error_reason: str | None = None


def extract_citation_indices(answer_text: str) -> list[int]:
    """Extract unique 1-based [n] citation numbers in order of first appearance."""
    seen: set[int] = set()
    ordered: list[int] = []

    for match in _CITATION_GROUP_RE.finditer(answer_text):
        for raw_num in match.group(1).split(","):
            idx = int(raw_num.strip())
            if idx not in seen:
                seen.add(idx)
                ordered.append(idx)

    return ordered


def is_no_answer_response(answer_text: str) -> bool:
    """Detect whether the LLM produced an explicit insufficient-evidence refusal."""
    normalized = " ".join(answer_text.lower().split())
    if not normalized:
        return True
    if NO_ANSWER_TEXT.lower() in normalized:
        return True
    return any(phrase in normalized for phrase in _REFUSAL_PHRASES)


def validate_citations(
    answer_text: str,
    available_citations: Sequence[ContextCitation],
    *,
    require_citations: bool = True,
) -> CitationValidationResult:
    """Verify that every inline [n] citation maps to a real ContextCitation."""
    citation_by_index = {
        citation.citation_index: citation for citation in available_citations
    }
    extracted = extract_citation_indices(answer_text)
    no_answer = is_no_answer_response(answer_text)

    valid_indices = [idx for idx in extracted if idx in citation_by_index]
    invalid_indices = [idx for idx in extracted if idx not in citation_by_index]
    used_citations = [citation_by_index[idx] for idx in valid_indices]

    if invalid_indices:
        return CitationValidationResult(
            is_valid=False,
            is_no_answer=no_answer,
            cited_indices=valid_indices,
            invalid_indices=invalid_indices,
            used_citations=used_citations,
            error_reason=(
                f"Answer referenced non-existent citations: {invalid_indices}"
            ),
        )

    if require_citations and not no_answer and not valid_indices:
        return CitationValidationResult(
            is_valid=False,
            is_no_answer=False,
            cited_indices=[],
            invalid_indices=[],
            used_citations=[],
            error_reason="Grounded answer is missing required [n] citations.",
        )

    return CitationValidationResult(
        is_valid=True,
        is_no_answer=no_answer,
        cited_indices=valid_indices,
        invalid_indices=[],
        used_citations=used_citations,
        error_reason=None,
    )
