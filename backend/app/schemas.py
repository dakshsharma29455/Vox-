"""Pydantic request and response schemas for the RAG backend API."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"]
    api_key_configured: bool
    auth_required: bool = False
    provider: str
    embedding_model: str
    chat_model: str
    indexed_documents: int
    indexed_chunks: int
    timestamp: str


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    uploaded_at: str


class DocumentUploadResult(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    status: Literal["indexed"]


class DocumentsUploadResponse(BaseModel):
    documents: list[DocumentUploadResult]
    total_indexed_documents: int
    total_indexed_chunks: int


class IngestRequest(BaseModel):
    filenames: list[str] | None = Field(
        default=None,
        description=(
            "Optional list of filenames inside DOCUMENTS_DIR to ingest. "
            "If omitted, all supported (.txt, .md, .pdf) files in DOCUMENTS_DIR are ingested."
        ),
    )


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total_documents: int
    total_chunks: int


class DeleteDocumentResponse(BaseModel):
    deleted: bool
    document_id: str
    remaining_documents: int
    remaining_chunks: int


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="User question")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Number of chunks to retrieve")
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class Citation(BaseModel):
    index: int
    document_id: str
    filename: str
    page: int | None = None
    chunk_index: int
    score: float
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    provider: str
    model: str
    retrieved_chunks: int
