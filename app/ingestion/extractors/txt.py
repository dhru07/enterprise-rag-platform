from typing import BinaryIO

from app.ingestion.schemas import ExtractedPage, ExtractionResult


class TXTExtractionError(Exception):
    """Base exception for TXT extraction failures."""


class InvalidTXTEncodingError(TXTExtractionError):
    """Raised when a TXT file is not valid UTF-8."""


def extract_txt(file: BinaryIO, filename: str) -> ExtractionResult:
    """
    Extract UTF-8 text from a TXT file.

    Normalizes line endings while preserving paragraph structure.
    """
    try:
        file.seek(0)
        raw_content = file.read()

        text = raw_content.decode("utf-8-sig")

    except UnicodeDecodeError as exc:
        raise InvalidTXTEncodingError(
            f"TXT file '{filename}' is not valid UTF-8."
        ) from exc

    finally:
        file.seek(0)

    # Normalize Windows and legacy Mac line endings to Unix format.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.strip()

    metadata = {
        "character_count": len(text),
        "word_count": len(text.split()),
        "line_count": len(text.splitlines()),
    }

    return ExtractionResult(
        filename=filename,
        file_type="txt",
        pages=[
            ExtractedPage(
                page_number=1,
                text=text,
            )
        ],
        metadata=metadata,
    )