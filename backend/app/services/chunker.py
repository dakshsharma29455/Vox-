"""Text chunking with configurable chunk size and overlap."""

from dataclasses import dataclass
import re

from app.services.parser import PageSegment


@dataclass(frozen=True)
class TextChunk:
    """A single chunk ready for embedding and indexing."""

    text: str
    chunk_index: int
    page: int | None = None


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Choose a clean boundary near max_end without splitting mid-word when possible."""
    if max_end >= len(text):
        return len(text)

    min_split = start + max(1, (max_end - start) // 2)
    window = text[min_split:max_end]

    for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
        pos = window.rfind(sep)
        if pos != -1:
            return min_split + pos + len(sep)

    return max_end


def chunk_segments(
    segments: list[PageSegment],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """Split extracted page segments into overlapping TextChunk objects."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    chunks: list[TextChunk] = []
    chunk_idx = 0

    for segment in segments:
        clean_text = _normalize_whitespace(segment.text)
        if not clean_text:
            continue

        start = 0
        text_len = len(clean_text)

        while start < text_len:
            max_end = min(start + chunk_size, text_len)
            end = _find_split_end(clean_text, start, max_end)
            piece = clean_text[start:end].strip()

            if piece:
                chunks.append(
                    TextChunk(
                        text=piece,
                        chunk_index=chunk_idx,
                        page=segment.page,
                    )
                )
                chunk_idx += 1

            if end >= text_len:
                break

            next_start = max(start + 1, end - chunk_overlap)
            # Snap next_start forward past leading whitespace
            while next_start < text_len and clean_text[next_start].isspace():
                next_start += 1
            start = next_start

    return chunks
