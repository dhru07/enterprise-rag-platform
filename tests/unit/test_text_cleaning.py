from app.ingestion.cleaning import clean_pages, clean_text
from app.ingestion.schemas import ExtractedPage


def test_clean_text_normalizes_whitespace_and_newlines():
    raw = "Line one   \r\n\r\n\r\n\r\nLine\xa0two\x00   \rLine three  "

    cleaned = clean_text(raw)

    assert cleaned == "Line one\n\nLine two\nLine three"


def test_clean_text_preserves_headings_and_tables():
    raw = "## Policy Title\n\n[TABLE]\nA | B\n1 | 2\n[/TABLE]\n\n\nSummary text."

    cleaned = clean_text(raw)

    assert "## Policy Title" in cleaned
    assert "[TABLE]\nA | B\n1 | 2\n[/TABLE]" in cleaned
    assert "\n\n\n" not in cleaned


def test_clean_pages_preserves_page_numbers():
    pages = [
        ExtractedPage(page_number=1, text="  First page \r\n\r\n\r\n"),
        ExtractedPage(page_number=2, text="   "),
        ExtractedPage(page_number=3, text="Third page\xa0text"),
    ]

    cleaned = clean_pages(pages)

    assert [p.page_number for p in cleaned] == [1, 2, 3]
    assert cleaned[0].text == "First page"
    assert cleaned[1].text == ""
    assert cleaned[2].text == "Third page text"
