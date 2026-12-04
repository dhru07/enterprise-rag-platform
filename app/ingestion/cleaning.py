import re
import unicodedata
from collections.abc import Sequence

from app.ingestion.schemas import ExtractedPage

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Normalize extracted text while preserving paragraphs, headings, and tables."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\xa0", " ")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)

    lines = [line.rstrip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)

    return joined.strip()


def clean_pages(pages: Sequence[ExtractedPage]) -> list[ExtractedPage]:
    """Clean each extracted page unit while preserving page numbers."""
    return [
        ExtractedPage(
            page_number=page.page_number,
            text=clean_text(page.text),
        )
        for page in pages
    ]
