from io import BytesIO

import pytest

from app.ingestion.extractors.txt import (
    InvalidTXTEncodingError,
    extract_txt,
)


def test_extracts_plain_text():
    file = BytesIO(b"Enterprise knowledge platform")

    result = extract_txt(file, "notes.txt")

    assert result.file_type == "txt"
    assert result.full_text == "Enterprise knowledge platform"
    assert result.pages[0].page_number == 1


def test_preserves_paragraphs():
    content = b"First paragraph.\n\nSecond paragraph."
    file = BytesIO(content)

    result = extract_txt(file, "paragraphs.txt")

    assert result.full_text == "First paragraph.\n\nSecond paragraph."


def test_normalizes_windows_line_endings():
    file = BytesIO(b"First line.\r\nSecond line.\r\nThird line.")

    result = extract_txt(file, "windows.txt")

    assert result.full_text == "First line.\nSecond line.\nThird line."


def test_normalizes_legacy_mac_line_endings():
    file = BytesIO(b"First line.\rSecond line.")

    result = extract_txt(file, "legacy.txt")

    assert result.full_text == "First line.\nSecond line."


def test_supports_unicode_content():
    content = "Enterprise knowledge – नमस्ते – 日本語"
    file = BytesIO(content.encode("utf-8"))

    result = extract_txt(file, "unicode.txt")

    assert result.full_text == content


def test_handles_utf8_bom():
    file = BytesIO(b"\xef\xbb\xbfEnterprise document")

    result = extract_txt(file, "bom.txt")

    assert result.full_text == "Enterprise document"


def test_extracts_text_metadata():
    file = BytesIO(b"First paragraph.\n\nSecond paragraph.")

    result = extract_txt(file, "metadata.txt")

    assert result.metadata["character_count"] == len(result.full_text)
    assert result.metadata["word_count"] == 4
    assert result.metadata["line_count"] == 3


def test_handles_whitespace_only_file():
    file = BytesIO(b"   \n\n   ")

    result = extract_txt(file, "blank.txt")

    assert result.full_text == ""
    assert result.metadata["character_count"] == 0
    assert result.metadata["word_count"] == 0


def test_rejects_invalid_utf8():
    file = BytesIO(b"\xff\xfe\xfa")

    with pytest.raises(InvalidTXTEncodingError):
        extract_txt(file, "invalid.txt")


def test_resets_input_stream():
    file = BytesIO(b"Stream reset test")

    extract_txt(file, "stream.txt")

    assert file.tell() == 0