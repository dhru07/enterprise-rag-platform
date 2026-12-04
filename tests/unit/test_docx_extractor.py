from io import BytesIO

from docx import Document

from app.ingestion.extractors.docx import (
    CorruptDOCXError,
    extract_docx,
)


def create_docx() -> BytesIO:
    document = Document()

    document.add_heading("Employee Handbook", level=1)
    document.add_paragraph("This is the introduction.")
    document.add_heading("Leave Policy", level=2)
    document.add_paragraph("Employees receive annual leave.")

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Leave Type"
    table.cell(0, 1).text = "Days"
    table.cell(1, 0).text = "Annual Leave"
    table.cell(1, 1).text = "20"

    document.core_properties.title = "Employee Handbook"
    document.core_properties.author = "HR Team"

    buffer = BytesIO()
    document.save(buffer)
    buffer.seek(0)

    return buffer


def test_extracts_docx_paragraphs():
    docx_file = create_docx()

    result = extract_docx(docx_file, "handbook.docx")

    assert result.file_type == "docx"
    assert "This is the introduction." in result.full_text
    assert "Employees receive annual leave." in result.full_text


def test_extracts_headings():
    docx_file = create_docx()

    result = extract_docx(docx_file, "handbook.docx")

    assert "## Employee Handbook" in result.full_text
    assert "## Leave Policy" in result.full_text
    assert result.metadata["heading_count"] == 2


def test_extracts_tables():
    docx_file = create_docx()

    result = extract_docx(docx_file, "handbook.docx")

    assert "[TABLE]" in result.full_text
    assert "Leave Type | Days" in result.full_text
    assert "Annual Leave | 20" in result.full_text
    assert result.metadata["table_count"] == 1


def test_extracts_document_metadata():
    docx_file = create_docx()

    result = extract_docx(docx_file, "handbook.docx")

    assert result.metadata["title"] == "Employee Handbook"
    assert result.metadata["author"] == "HR Team"


def test_uses_one_logical_extraction_unit():
    docx_file = create_docx()

    result = extract_docx(docx_file, "handbook.docx")

    assert len(result.pages) == 1
    assert result.pages[0].page_number == 1


def test_resets_input_stream():
    docx_file = create_docx()

    extract_docx(docx_file, "handbook.docx")

    assert docx_file.tell() == 0


def test_rejects_corrupt_docx():
    corrupt_file = BytesIO(b"This is not a valid DOCX")

    try:
        extract_docx(corrupt_file, "corrupt.docx")
    except CorruptDOCXError:
        pass
    else:
        raise AssertionError("Expected CorruptDOCXError")