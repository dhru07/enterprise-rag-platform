
import hashlib
import zipfile
from pathlib import Path
from typing import BinaryIO

from app.ingestion.schemas import ValidatedFile

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024

PDF_SIGNATURE = b"%PDF-"


class FileValidationError(Exception):
    """Raised when an uploaded file fails validation."""


def _calculate_sha256(file: BinaryIO) -> str:
    digest = hashlib.sha256()

    file.seek(0)

    while chunk := file.read(CHUNK_SIZE):
        digest.update(chunk)

    file.seek(0)
    return digest.hexdigest()


def _validate_pdf(file: BinaryIO) -> None:
    file.seek(0)
    signature = file.read(1024)
    file.seek(0)

    if PDF_SIGNATURE not in signature:
        raise FileValidationError("Invalid PDF file signature.")


def _validate_docx(file: BinaryIO) -> None:
    file.seek(0)

    try:
        with zipfile.ZipFile(file) as archive:
            names = set(archive.namelist())

            required_files = {
                "[Content_Types].xml",
                "word/document.xml",
            }

            if not required_files.issubset(names):
                raise FileValidationError(
                    "Invalid DOCX document structure."
                )

            if archive.testzip() is not None:
                raise FileValidationError(
                    "DOCX archive contains a corrupted file."
                )

    except zipfile.BadZipFile as exc:
        raise FileValidationError(
            "Invalid DOCX archive."
        ) from exc
    finally:
        file.seek(0)


def _validate_txt(file: BinaryIO) -> None:
    file.seek(0)

    try:
        while chunk := file.read(CHUNK_SIZE):
            chunk.decode("utf-8")

    except UnicodeDecodeError as exc:
        raise FileValidationError(
            "TXT file must contain valid UTF-8 text."
        ) from exc
    finally:
        file.seek(0)


def validate_uploaded_file(
    filename: str,
    file: BinaryIO,
) -> ValidatedFile:
    if not filename or not filename.strip():
        raise FileValidationError("Filename is required.")

    original_filename = Path(filename).name
    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise FileValidationError(
            f"Unsupported file extension: {extension or 'none'}."
        )

    file.seek(0, 2)
    file_size = file.tell()
    file.seek(0)

    if file_size == 0:
        raise FileValidationError("Empty files are not allowed.")

    if file_size > MAX_FILE_SIZE_BYTES:
        raise FileValidationError(
            "File exceeds the maximum allowed size of 25 MB."
        )

    if extension == ".pdf":
        _validate_pdf(file)
        mime_type = "application/pdf"

    elif extension == ".docx":
        _validate_docx(file)
        mime_type = (
            "application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document"
        )

    else:
        _validate_txt(file)
        mime_type = "text/plain"

    content_hash = _calculate_sha256(file)

    safe_filename = (
        "".join(
            character
            for character in original_filename
            if character.isalnum() or character in "._- "
        )
        .strip(" .")
    )

    if not safe_filename:
        raise FileValidationError("Invalid filename.")

    return ValidatedFile(
        original_filename=original_filename,
        safe_filename=safe_filename,
        extension=extension,
        mime_type=mime_type,
        file_size_bytes=file_size,
        content_hash=content_hash,
    )
