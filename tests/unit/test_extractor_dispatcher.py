from io import BytesIO

import pymupdf
import pytest
from docx import Document

from app.ingestion.extractors import (
    UnsupportedDocumentTypeError,
    extract_document,
)
from app.ingestion.extractors.txt import InvalidTXTEncodingError


def create_pdf() -> BytesIO:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "PDF dispatcher test")

    buffer = BytesIO()
    document.save(buffer)
    document.close()
    buffer.seek(0)

    return buffer


def create_docx() -> BytesIO:
    document = Document()
    document.add_paragraph("DOCX dispatcher test")

    buffer = BytesIO()
    document.save(buffer)
    buffer.seek(0)

    return buffer


def test_dispatches_pdf():
    result = extract_document(create_pdf(), "document.pdf")

    assert result.file_type == "pdf"
    assert "PDF dispatcher test" in result.full_text


def test_dispatches_docx():
    result = extract_document(create_docx(), "document.docx")

    assert result.file_type == "docx"
    assert "DOCX dispatcher test" in result.full_text


def test_dispatches_txt():
    file = BytesIO(b"TXT dispatcher test")

    result = extract_document(file, "document.txt")

    assert result.file_type == "txt"
    assert result.full_text == "TXT dispatcher test"


def test_extension_matching_is_case_insensitive():
    file = BytesIO(b"Uppercase extension test")

    result = extract_document(file, "document.TXT")

    assert result.file_type == "txt"


def test_rejects_unsupported_extension():
    file = BytesIO(b"Unsupported file")

    with pytest.raises(UnsupportedDocumentTypeError):
        extract_document(file, "document.xlsx")


def test_rejects_filename_without_extension():
    file = BytesIO(b"No extension")

    with pytest.raises(UnsupportedDocumentTypeError):
        extract_document(file, "document")


def test_resets_stream_after_extraction():
    file = BytesIO(b"Stream reset test")

    extract_document(file, "document.txt")

    assert file.tell() == 0


def test_resets_stream_after_extraction_failure():
    file = BytesIO(b"\xff\xfe")

    with pytest.raises(InvalidTXTEncodingError):
        extract_document(file, "document.txt")

    assert file.tell() == 0
