
from pathlib import Path
from typing import BinaryIO

from app.ingestion.extractors.base import DocumentExtractor
from app.ingestion.extractors.docx import extract_docx
from app.ingestion.extractors.pdf import extract_pdf
from app.ingestion.extractors.txt import extract_txt
from app.ingestion.schemas import ExtractionResult


class UnsupportedDocumentTypeError(Exception):
    """Raised when no extractor supports the supplied file type."""


EXTRACTORS: dict[str, DocumentExtractor] = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".txt": extract_txt,
}


def extract_document(
    file: BinaryIO,
    filename: str,
) -> ExtractionResult:
    """
    Select the appropriate extractor based on the file extension.
    """
    extension = Path(filename).suffix.lower()

    extractor = EXTRACTORS.get(extension)

    if extractor is None:
        raise UnsupportedDocumentTypeError(
            f"Unsupported document type: {extension or 'no extension'}"
        )

    file.seek(0)

    try:
        return extractor(file, filename)
    finally:
        file.seek(0)
