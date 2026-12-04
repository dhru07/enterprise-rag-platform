
import io
import zipfile

import pytest

from app.ingestion.validation import (
    FileValidationError,
    validate_uploaded_file,
)


def test_valid_txt_file():
    content = b"Enterprise knowledge platform"
    file = io.BytesIO(content)

    result = validate_uploaded_file("policy.txt", file)

    assert result.extension == ".txt"
    assert result.mime_type == "text/plain"
    assert result.file_size_bytes == len(content)
    assert len(result.content_hash) == 64


def test_empty_file_is_rejected():
    with pytest.raises(FileValidationError, match="Empty files"):
        validate_uploaded_file("empty.txt", io.BytesIO(b""))


def test_unsupported_extension_is_rejected():
    with pytest.raises(
        FileValidationError,
        match="Unsupported file extension",
    ):
        validate_uploaded_file("malware.exe", io.BytesIO(b"content"))


def test_invalid_pdf_signature_is_rejected():
    with pytest.raises(
        FileValidationError,
        match="Invalid PDF file signature",
    ):
        validate_uploaded_file("report.pdf", io.BytesIO(b"not a pdf"))


def test_invalid_docx_archive_is_rejected():
    with pytest.raises(
        FileValidationError,
        match="Invalid DOCX archive",
    ):
        validate_uploaded_file("report.docx", io.BytesIO(b"not a zip"))


def test_invalid_txt_encoding_is_rejected():
    with pytest.raises(
        FileValidationError,
        match="valid UTF-8",
    ):
        validate_uploaded_file("report.txt", io.BytesIO(b"\xff\xfe"))


def test_valid_docx_file():
    file = io.BytesIO()

    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", "<document/>")

    file.seek(0)

    result = validate_uploaded_file("report.docx", file)

    assert result.extension == ".docx"
    assert result.file_size_bytes > 0


def test_content_hash_is_deterministic():
    first = validate_uploaded_file(
        "first.txt",
        io.BytesIO(b"same content"),
    )

    second = validate_uploaded_file(
        "second.txt",
        io.BytesIO(b"same content"),
    )

    assert first.content_hash == second.content_hash


def test_file_stream_is_reset_after_validation():
    file = io.BytesIO(b"sample text")

    validate_uploaded_file("sample.txt", file)

    assert file.tell() == 0
    assert file.read() == b"sample text"
