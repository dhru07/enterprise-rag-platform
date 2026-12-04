
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ValidatedFile:
    original_filename: str
    safe_filename: str
    extension: str
    mime_type: str
    file_size_bytes: int
    content_hash: str


@dataclass
class ExtractedPage:
    page_number: int
    text: str


@dataclass
class ExtractionResult:
    filename: str
    file_type: str
    pages: list[ExtractedPage] = field(default_factory=list)
    metadata: dict[str, str | int | float | bool | None] = field(
        default_factory=dict
    )

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)
