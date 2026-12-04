from io import BytesIO
from typing import BinaryIO

from docx import Document
from docx.document import Document as DocumentObject
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingestion.schemas import ExtractedPage, ExtractionResult


class DOCXExtractionError(Exception):
    """Base exception for DOCX extraction failures."""


class CorruptDOCXError(DOCXExtractionError):
    """Raised when a DOCX cannot be opened or parsed."""


def _iter_document_blocks(document: DocumentObject):
    """Yield paragraphs and tables in their original document order."""
    body = document.element.body

    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)

        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def extract_docx(file: BinaryIO, filename: str) -> ExtractionResult:
    """
    Extract paragraphs and tables from a DOCX document.

    DOCX pagination is not stable, so the extracted content is
    represented as one logical extraction unit.
    """
    try:
        file.seek(0)
        document = Document(BytesIO(file.read()))

    except Exception as exc:
        raise CorruptDOCXError(
            f"Unable to open DOCX '{filename}'."
        ) from exc

    finally:
        file.seek(0)

    try:
        content_blocks: list[str] = []
        paragraph_count = 0
        table_count = 0
        heading_count = 0

        for block in _iter_document_blocks(document):
            if isinstance(block, Paragraph):
                text = block.text.strip()

                if not text:
                    continue

                paragraph_count += 1

                if block.style and block.style.name.startswith("Heading"):
                    heading_count += 1
                    content_blocks.append(f"\n## {text}\n")
                else:
                    content_blocks.append(text)

            elif isinstance(block, Table):
                table_count += 1
                table_lines: list[str] = []

                for row in block.rows:
                    cells = [
                        " ".join(cell.text.split())
                        for cell in row.cells
                    ]
                    table_lines.append(" | ".join(cells))

                if table_lines:
                    content_blocks.append(
                        "\n[TABLE]\n"
                        + "\n".join(table_lines)
                        + "\n[/TABLE]\n"
                    )

        full_text = "\n\n".join(content_blocks).strip()

        properties = document.core_properties

        metadata = {
            "title": properties.title or None,
            "author": properties.author or None,
            "subject": properties.subject or None,
            "paragraph_count": paragraph_count,
            "table_count": table_count,
            "heading_count": heading_count,
        }

        return ExtractionResult(
            filename=filename,
            file_type="docx",
            pages=[
                ExtractedPage(
                    page_number=1,
                    text=full_text,
                )
            ],
            metadata=metadata,
        )

    except Exception as exc:
        raise CorruptDOCXError(
            f"Failed to extract content from DOCX '{filename}'."
        ) from exc