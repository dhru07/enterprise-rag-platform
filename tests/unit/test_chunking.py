import uuid

import pytest

from app.ingestion.chunking import (
    FixedSizeChunker,
    SectionAwareChunker,
    SemanticChunker,
    TiktokenCounter,
    UnsupportedChunkingStrategyError,
    WhitespaceTokenCounter,
    build_deterministic_chunk_id,
    chunk_pages,
)
from app.ingestion.schemas import ExtractedPage


def test_deterministic_chunk_id_is_stable_and_unique():
    version_id = uuid.uuid4()
    other_version_id = uuid.uuid4()

    first = build_deterministic_chunk_id(version_id, 0, "abc")
    second = build_deterministic_chunk_id(version_id, 0, "abc")
    different_index = build_deterministic_chunk_id(version_id, 1, "abc")
    different_version = build_deterministic_chunk_id(other_version_id, 0, "abc")

    assert first == second
    assert first != different_index
    assert first != different_version


def test_tiktoken_counter_counts_and_splits():
    counter = TiktokenCounter(model="text-embedding-3-small")
    text = " ".join(f"token{i}" for i in range(40))

    assert counter.count_tokens("") == 0
    assert counter.count_tokens(text) > 0

    windows = counter.split_windows(text, max_tokens=20, overlap_tokens=5)
    assert len(windows) >= 2
    assert all(counter.count_tokens(window) <= 20 for window in windows)


def test_whitespace_token_counter_splits_with_overlap():
    counter = WhitespaceTokenCounter()
    text = " ".join(f"w{i}" for i in range(12))

    windows = counter.split_windows(text, max_tokens=5, overlap_tokens=2)

    assert windows == [
        "w0 w1 w2 w3 w4",
        "w3 w4 w5 w6 w7",
        "w6 w7 w8 w9 w10",
        "w9 w10 w11",
    ]


def test_fixed_size_chunker_tracks_pages_and_overlap():
    counter = WhitespaceTokenCounter()
    pages = [
        ExtractedPage(page_number=1, text="alpha beta gamma delta epsilon zeta"),
        ExtractedPage(page_number=2, text="eta theta iota kappa lambda mu"),
    ]

    chunker = FixedSizeChunker(
        chunk_size_tokens=8,
        chunk_overlap_tokens=2,
        tokenizer=counter,
    )
    chunks = chunker.chunk(
        pages,
        base_metadata={"organization_id": "org-1"},
    )

    assert len(chunks) == 2
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 1
    assert chunks[0].strategy == "fixed"
    assert chunks[0].metadata["organization_id"] == "org-1"

    assert chunks[1].chunk_index == 1
    assert chunks[1].page_start == 1
    assert chunks[1].page_end == 2
    # Last 2 tokens from chunk 0 overlap into chunk 1.
    assert chunks[1].content.startswith("epsilon zeta")
    assert all(chunk.token_count <= 8 for chunk in chunks)


def test_fixed_size_chunker_splits_single_oversized_paragraph():
    counter = WhitespaceTokenCounter()
    pages = [
        ExtractedPage(
            page_number=3,
            text=" ".join(f"word{i}" for i in range(15)),
        )
    ]

    chunker = FixedSizeChunker(
        chunk_size_tokens=6,
        chunk_overlap_tokens=2,
        tokenizer=counter,
    )
    chunks = chunker.chunk(pages)

    assert len(chunks) == 4
    assert all(chunk.page_start == 3 and chunk.page_end == 3 for chunk in chunks)
    assert all(chunk.token_count <= 6 for chunk in chunks)


def test_section_aware_chunker_splits_on_headings_and_preserves_tables():
    counter = WhitespaceTokenCounter()
    pages = [
        ExtractedPage(
            page_number=1,
            text=(
                "## Overview\n\n"
                "Company remote work guidelines apply globally.\n\n"
                "## Leave Policy\n\n"
                "[TABLE]\n"
                "Type | Days\n"
                "Annual | 20\n"
                "[/TABLE]\n\n"
                "Employees accrue leave monthly."
            ),
        )
    ]

    chunker = SectionAwareChunker(
        chunk_size_tokens=25,
        chunk_overlap_tokens=3,
        tokenizer=counter,
    )
    chunks = chunker.chunk(pages)

    assert len(chunks) == 2
    assert chunks[0].section_title == "Overview"
    assert "remote work guidelines" in chunks[0].content
    assert "Leave Policy" not in chunks[0].content

    assert chunks[1].section_title == "Leave Policy"
    assert "[TABLE]\nType | Days\nAnnual | 20\n[/TABLE]" in chunks[1].content
    assert "Employees accrue leave monthly." in chunks[1].content


def test_semantic_chunker_splits_on_topic_shift_and_respects_max_tokens():
    counter = WhitespaceTokenCounter()
    pages = [
        ExtractedPage(
            page_number=1,
            text=(
                "Kubernetes pods schedule containers across cluster nodes. "
                "Container probes monitor pod liveness and readiness. "
                "Annual leave requests require manager approval in advance. "
                "Unused vacation days roll over up to five days."
            ),
        )
    ]

    def fake_embed(texts):
        vectors = []
        for text in texts:
            if "pod" in text.lower() or "container" in text.lower():
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    chunker = SemanticChunker(
        embed_fn=fake_embed,
        max_tokens=30,
        min_tokens=5,
        similarity_threshold=0.8,
        tokenizer=counter,
    )
    chunks = chunker.chunk(pages)

    assert len(chunks) == 2
    assert "Kubernetes pods" in chunks[0].content
    assert "Container probes" in chunks[0].content
    assert "Annual leave" in chunks[1].content
    assert "Unused vacation" in chunks[1].content
    assert all(chunk.strategy == "semantic" for chunk in chunks)


def test_chunk_pages_dispatcher_and_empty_input():
    counter = WhitespaceTokenCounter()

    empty_chunks = chunk_pages(
        [ExtractedPage(page_number=1, text="   \n\n  ")],
        strategy="section_aware",
        tokenizer=counter,
    )
    assert empty_chunks == []

    with pytest.raises(UnsupportedChunkingStrategyError):
        chunk_pages([], strategy="unknown", tokenizer=counter)

    with pytest.raises(ValueError, match="embed_fn"):
        chunk_pages([], strategy="semantic", tokenizer=counter)
