from io import BytesIO

import pymupdf
import pytest

from app.ingestion.extractors.pdf import (
    CorruptPDFError,
    extract_pdf,
)


def create_pdf(pages: list[str]) -> BytesIO:
    """Create a real in-memory PDF with the supplied page text."""
    document = pymupdf.open()

    for page_text in pages:
        page = document.new_page()

        if page_text:
            page.insert_text((72, 72), page_text)

    buffer = BytesIO()
    document.save(buffer)
    document.close()
    buffer.seek(0)

    return buffer


def test_extracts_text_from_multiple_pages():
    pdf = create_pdf(["First page content", "Second page content"])

    result = extract_pdf(pdf, "sample.pdf")

    assert result.file_type == "pdf"
    assert len(result.pages) == 2
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2
    assert "First page content" in result.pages[0].text
    assert "Second page content" in result.pages[1].text


def test_preserves_blank_page_numbers():
    pdf = create_pdf(["First page", "", "Third page"])

    result = extract_pdf(pdf, "blank_page.pdf")

    assert len(result.pages) == 3
    assert result.pages[1].page_number == 2
    assert result.pages[1].text == ""
    assert result.pages[2].page_number == 3
    assert result.metadata["empty_page_count"] == 1


def test_extracts_pdf_metadata():
    document = pymupdf.open()
    document.new_page()
    document.set_metadata({
        "title": "Enterprise Knowledge Guide",
        "author": "Knowledge Team",
        "subject": "Internal documentation",
    })

    buffer = BytesIO()
    document.save(buffer)
    document.close()
    buffer.seek(0)

    result = extract_pdf(buffer, "guide.pdf")

    assert result.metadata["title"] == "Enterprise Knowledge Guide"
    assert result.metadata["author"] == "Knowledge Team"
    assert result.metadata["subject"] == "Internal documentation"
    assert result.metadata["page_count"] == 1


def test_identifies_pdf_without_extractable_text():
    pdf = create_pdf(["", ""])

    result = extract_pdf(pdf, "scanned.pdf")

    assert len(result.pages) == 2
    assert all(not page.text for page in result.pages)
    assert result.metadata["empty_page_count"] == 2


def test_rejects_corrupt_pdf():
    corrupt_pdf = BytesIO(b"This is not a valid PDF")

    with pytest.raises(CorruptPDFError):
        extract_pdf(corrupt_pdf, "corrupt.pdf")


def test_resets_input_stream_after_extraction():
    pdf = create_pdf(["Stream reset test"])

    extract_pdf(pdf, "stream.pdf")

    assert pdf.tell() == 0