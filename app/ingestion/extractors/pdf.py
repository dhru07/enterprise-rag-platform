from typing import BinaryIO

import pymupdf

from app.ingestion.schemas import ExtractedPage, ExtractionResult


class PDFExtractionError(Exception):
    """Base exception for PDF extraction failures."""


class CorruptPDFError(PDFExtractionError):
    """Raised when a PDF cannot be opened or parsed."""


class EncryptedPDFError(PDFExtractionError):
    """Raised when a PDF requires a password."""


class EmptyPDFError(PDFExtractionError):
    """Raised when a PDF contains no pages or extractable text."""


def extract_pdf(file: BinaryIO, filename: str) -> ExtractionResult:
    """
    Extract text page by page from a PDF.

    Page numbers are 1-based so they match the pages users see
    in a PDF viewer.
    """
    try:
        file.seek(0)
        pdf_bytes = file.read()

        document = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf",
        )

    except Exception as exc:
        raise CorruptPDFError(
            f"Unable to open PDF '{filename}'."
        ) from exc

    finally:
        file.seek(0)

    try:
        if document.needs_pass:
            raise EncryptedPDFError(
                f"PDF '{filename}' is password-protected."
            )

        if document.page_count == 0:
            raise EmptyPDFError(
                f"PDF '{filename}' contains no pages."
            )

        pages: list[ExtractedPage] = []
        empty_page_count = 0

        for page_index, page in enumerate(document):
            text = page.get_text("text").strip()

            if not text:
                empty_page_count += 1

            pages.append(
                ExtractedPage(
                    page_number=page_index + 1,
                    text=text,
                )
            )

        if all(not page.text for page in pages):
            empty_page_count = len(pages)

        pdf_metadata = document.metadata or {}

        metadata = {
            "title": pdf_metadata.get("title") or None,
            "author": pdf_metadata.get("author") or None,
            "subject": pdf_metadata.get("subject") or None,
            "creator": pdf_metadata.get("creator") or None,
            "producer": pdf_metadata.get("producer") or None,
            "page_count": document.page_count,
            "empty_page_count": empty_page_count,
        }

        return ExtractionResult(
            filename=filename,
            file_type="pdf",
            pages=pages,
            metadata=metadata,
        )

    except PDFExtractionError:
        raise

    except Exception as exc:
        raise CorruptPDFError(
            f"Failed to extract text from PDF '{filename}'."
        ) from exc

    finally:
        document.close()