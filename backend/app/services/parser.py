"""Document text extraction for .txt, .md, and .pdf files."""

from dataclasses import dataclass
import io
from pathlib import Path

from pypdf import PdfReader

from app.errors import AppError, EmptyDocumentError, UnsupportedFileTypeError

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass(frozen=True)
class PageSegment:
    """Extracted text segment with optional 1-based PDF page number."""

    text: str
    page: int | None = None


def validate_extension(filename: str) -> str:
    """Return the normalized lowercase extension or raise UnsupportedFileTypeError."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(filename)
    return ext


def _decode_text_bytes(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_text_segments(filename: str, raw_bytes: bytes) -> tuple[str, list[PageSegment]]:
    """Extract normalized text segments from .txt, .md, or .pdf bytes.

    Returns (file_type, segments) where file_type is one of 'txt', 'md', 'pdf'.
    """
    ext = validate_extension(filename)
    file_type = ext.lstrip(".")

    if ext in {".txt", ".md"}:
        text = _decode_text_bytes(raw_bytes).strip()
        if not text:
            raise EmptyDocumentError(filename)
        return file_type, [PageSegment(text=text, page=None)]

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise AppError(
            f"Failed to parse PDF '{filename}': {exc}",
            status_code=400,
            code="INVALID_PDF",
        ) from exc

    segments: list[PageSegment] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            segments.append(PageSegment(text=extracted, page=idx))

    if not segments:
        raise EmptyDocumentError(filename)

    return file_type, segments
