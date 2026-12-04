
from collections.abc import Callable
from typing import BinaryIO

from app.ingestion.schemas import ExtractionResult

DocumentExtractor = Callable[
    [BinaryIO, str],
    ExtractionResult,
]
