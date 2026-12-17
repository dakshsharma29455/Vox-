"""Application-specific exceptions with HTTP status codes and machine-readable error codes."""

from typing import Any


class AppError(Exception):
    """Base application error converted to a structured JSON response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        code: str = "BAD_REQUEST",
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details


class MissingAPIKeyError(AppError):
    """Raised when no valid LLM/embedding API key is configured."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503, code="MISSING_API_KEY")


class NoDocumentsIndexedError(AppError):
    """Raised when chat is requested before any documents have been indexed."""

    def __init__(
        self,
        message: str = (
            "No documents are indexed yet. Upload or ingest at least one .txt, .md, "
            "or .pdf file before querying /api/chat."
        ),
    ) -> None:
        super().__init__(message, status_code=400, code="NO_DOCUMENTS_INDEXED")


class UnsupportedFileTypeError(AppError):
    """Raised when an uploaded or ingested file does not have a supported extension."""

    def __init__(self, filename: str) -> None:
        super().__init__(
            f"Unsupported file type for '{filename}'. Supported formats: .txt, .md, .pdf.",
            status_code=400,
            code="UNSUPPORTED_FILE_TYPE",
        )


class EmptyDocumentError(AppError):
    """Raised when a document contains no extractable text."""

    def __init__(self, filename: str) -> None:
        super().__init__(
            f"No extractable text found in '{filename}'.",
            status_code=400,
            code="EMPTY_DOCUMENT",
        )


class DocumentNotFoundError(AppError):
    """Raised when a requested document ID does not exist in the index."""

    def __init__(self, document_id: str) -> None:
        super().__init__(
            f"Document '{document_id}' was not found.",
            status_code=404,
            code="DOCUMENT_NOT_FOUND",
        )


class EmbeddingMismatchError(AppError):
    """Raised when query or new document embeddings do not match indexed vector dimensions."""

    def __init__(self, expected_dim: int, actual_dim: int) -> None:
        super().__init__(
            f"Embedding dimension mismatch: indexed chunks use {expected_dim} dimensions, "
            f"but the active embedding model returned {actual_dim}. Clear existing documents "
            "or switch back to the original embedding model/provider.",
            status_code=409,
            code="EMBEDDING_DIMENSION_MISMATCH",
        )


class UpstreamAPIError(AppError):
    """Raised when the external LLM or embedding API request fails."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message, status_code=status_code, code="UPSTREAM_API_ERROR")
