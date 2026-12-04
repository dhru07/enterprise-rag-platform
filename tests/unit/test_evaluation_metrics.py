import uuid
from pathlib import Path

from app.generation.prompts import NO_ANSWER_TEXT, build_generation_messages
from app.ingestion.chunking.tokenizer import WhitespaceTokenCounter
from app.retrieval.context_builder import ContextBuilder, ContextCitation
from app.retrieval.schemas import RetrievedChunk
from evaluation.benchmarks.runner import DeterministicGroundedLLMClient
from evaluation.datasets import build_enterprise_dataset, load_dataset_json
from evaluation.generation.metrics import (
    answer_relevance_score,
    citation_correctness_score,
    context_relevance_score,
    faithfulness_score,
)


def _citation(index: int, doc_id: uuid.UUID, excerpt: str) -> ContextCitation:
    return ContextCitation(
        citation_index=index,
        organization_id=uuid.uuid4(),
        document_id=doc_id,
        document_version_id=uuid.uuid4(),
        version_number=1,
        chunk_id=uuid.uuid4(),
        chunk_index=0,
        content_hash="h",
        document_title="Doc",
        original_filename="doc.txt",
        file_type="txt",
        page_start=1,
        page_end=1,
        section_title="Section",
        publication_status="published",
        relevance_score=0.9,
        excerpt=excerpt,
    )


def test_enterprise_dataset_covers_all_required_categories_and_counts():
    dataset = build_enterprise_dataset()
    assert 30 <= len(dataset.documents) <= 50
    assert 60 <= len(dataset.questions) <= 100

    categories = {q.category for q in dataset.questions}
    assert categories == {
        "factual",
        "multi_document",
        "semantic",
        "exact_keyword",
        "version_sensitive",
        "unanswerable",
        "permission_restricted",
        "conflicting_or_outdated",
    }

    persisted = load_dataset_json(
        Path("evaluation/datasets/enterprise_benchmark_v1.json")
    )
    assert len(persisted.documents) == len(dataset.documents)
    assert len(persisted.questions) == len(dataset.questions)


def test_faithfulness_and_citation_metrics():
    doc_id = uuid.uuid4()
    cit = _citation(
        1,
        doc_id,
        "Full-time employees receive 25 paid annual leave days per year.",
    )

    grounded = "Full-time employees receive 25 paid annual leave days [1]."
    assert faithfulness_score(grounded, [cit]) == 1.0
    assert (
        answer_relevance_score(
            grounded,
            question="How many annual leave days?",
            expected_facts=["25 paid annual leave days"],
            should_answer=True,
        )
        == 1.0
    )
    assert (
        citation_correctness_score(
            grounded,
            used_citations=[cit],
            expected_doc_keys=["acme-leave-policy"],
            doc_id_to_key={str(doc_id): "acme-leave-policy"},
            should_answer=True,
        )
        == 1.0
    )

    hallucinated = "Employees receive 99 bonus helicopter rides [1]."
    assert faithfulness_score(hallucinated, [cit]) == 0.0

    assert faithfulness_score(NO_ANSWER_TEXT, []) == 1.0
    assert (
        answer_relevance_score(
            NO_ANSWER_TEXT,
            question="Pet insurance?",
            expected_facts=[],
            should_answer=False,
        )
        == 1.0
    )
    assert (
        context_relevance_score(
            retrieved_doc_keys=["acme-leave-policy", "acme-sick-leave"],
            expected_doc_keys=["acme-leave-policy"],
            should_answer=True,
        )
        == 0.5
    )


def test_deterministic_grounded_llm_quotes_without_prompt_bleed():
    chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_version_id=uuid.uuid4(),
        version_number=1,
        chunk_index=0,
        content="Full-time employees receive 25 annual leave days.",
        content_hash="h1",
        document_title="Leave Policy",
        original_filename="leave.txt",
        file_type="txt",
        page_start=1,
        page_end=1,
        section_title="Leave",
        publication_status="published",
        score=0.9,
        retrieval_source="hybrid",
    )
    assembled = ContextBuilder(
        min_top_score=0.1,
        min_chunk_score=0.1,
        tokenizer=WhitespaceTokenCounter(),
    ).build([chunk])
    sys_prompt, messages = build_generation_messages(
        question="How many annual leave days?",
        assembled_context=assembled,
    )
    resp = DeterministicGroundedLLMClient().generate(
        system_prompt=sys_prompt,
        messages=messages,
    )
    assert "Authorized Evidence" not in resp.text
    assert faithfulness_score(resp.text, assembled.citations) == 1.0
