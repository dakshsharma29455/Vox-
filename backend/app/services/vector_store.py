"""Persistent JSON-backed vector store using pure-Python cosine similarity."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any

from app.errors import DocumentNotFoundError, EmbeddingMismatchError


@dataclass(frozen=True)
class StoredDocument:
    """Metadata for an indexed document."""

    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    uploaded_at: str


@dataclass(frozen=True)
class StoredChunk:
    """An indexed text chunk and its embedding vector."""

    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    chunk_index: int
    text: str
    embedding: list[float]


@dataclass(frozen=True)
class ScoredChunk:
    """A retrieved chunk paired with its cosine similarity score."""

    chunk: StoredChunk
    score: float


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class VectorStore:
    """Thread-safe local vector index persisted to a JSON file."""

    def __init__(self, storage_path: Path) -> None:
        self._storage_path = storage_path
        self._lock = threading.Lock()
        self._dimension: int | None = None
        self._documents: dict[str, StoredDocument] = {}
        self._chunks: list[StoredChunk] = []
        self._load()

    def _load(self) -> None:
        if not self._storage_path.exists():
            return
        try:
            raw: dict[str, Any] = json.loads(self._storage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return

        self._dimension = raw.get("dimension")
        self._documents = {
            doc["document_id"]: StoredDocument(**doc)
            for doc in raw.get("documents", [])
        }
        self._chunks = [StoredChunk(**chunk) for chunk in raw.get("chunks", [])]

    def _save(self) -> None:
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dimension": self._dimension,
            "documents": [asdict(doc) for doc in self._documents.values()],
            "chunks": [asdict(chunk) for chunk in self._chunks],
        }
        tmp_path = self._storage_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self._storage_path)

    def stats(self) -> tuple[int, int]:
        """Return (document_count, chunk_count)."""
        with self._lock:
            return len(self._documents), len(self._chunks)

    def list_documents(self) -> list[StoredDocument]:
        """Return all indexed documents ordered by upload time descending."""
        with self._lock:
            return sorted(
                self._documents.values(),
                key=lambda d: d.uploaded_at,
                reverse=True,
            )

    def add_document(self, document: StoredDocument, chunks: list[StoredChunk]) -> None:
        """Index a document and its chunks, replacing any prior document with the same filename."""
        if not chunks:
            raise ValueError("Cannot store a document with zero chunks.")

        incoming_dim = len(chunks[0].embedding)
        if any(len(c.embedding) != incoming_dim for c in chunks):
            raise ValueError("All chunk embeddings must have identical dimensions.")

        with self._lock:
            # Remove previous version of the same filename if re-uploaded
            existing_ids = [
                doc_id
                for doc_id, doc in self._documents.items()
                if doc.filename.lower() == document.filename.lower()
            ]
            for old_id in existing_ids:
                del self._documents[old_id]
            if existing_ids:
                existing_set = set(existing_ids)
                self._chunks = [c for c in self._chunks if c.document_id not in existing_set]
                if not self._chunks:
                    self._dimension = None

            if self._dimension is not None and self._dimension != incoming_dim:
                raise EmbeddingMismatchError(self._dimension, incoming_dim)

            self._dimension = incoming_dim
            self._documents[document.document_id] = document
            self._chunks.extend(chunks)
            self._save()

    def delete_document(self, document_id: str) -> tuple[int, int]:
        """Delete a document and its chunks, returning (remaining_docs, remaining_chunks)."""
        with self._lock:
            if document_id not in self._documents:
                raise DocumentNotFoundError(document_id)
            del self._documents[document_id]
            self._chunks = [c for c in self._chunks if c.document_id != document_id]
            if not self._chunks:
                self._dimension = None
            self._save()
            return len(self._documents), len(self._chunks)

    def clear(self) -> None:
        """Remove all indexed documents and chunks."""
        with self._lock:
            self._dimension = None
            self._documents.clear()
            self._chunks.clear()
            self._save()

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[ScoredChunk]:
        """Return top-k chunks ordered by descending cosine similarity."""
        with self._lock:
            if not self._chunks:
                return []
            if self._dimension is not None and len(query_embedding) != self._dimension:
                raise EmbeddingMismatchError(self._dimension, len(query_embedding))

            scored = [
                ScoredChunk(
                    chunk=chunk,
                    score=_cosine_similarity(query_embedding, chunk.embedding),
                )
                for chunk in self._chunks
            ]

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
