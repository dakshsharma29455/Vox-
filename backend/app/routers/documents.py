"""Document upload, local ingestion, listing, and deletion endpoints."""

from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.errors import AppError
from app.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentsUploadResponse,
    IngestRequest,
)
from app.security import require_access_key
from app.services.rag import RAGService

router = APIRouter(
    prefix="/api/documents",
    tags=["documents"],
    dependencies=[Depends(require_access_key)],
)


@router.post("/upload", response_model=DocumentsUploadResponse)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(..., description="One or more .txt, .md, or .pdf files"),
) -> DocumentsUploadResponse:
    """Upload, parse, chunk, embed, and index .txt, .md, or .pdf files."""
    if not files:
        raise AppError("At least one file must be uploaded.", status_code=400, code="NO_FILES_PROVIDED")

    rag: RAGService = request.app.state.rag_service
    results = []
    for upload in files:
        filename = upload.filename or "unnamed"
        raw_bytes = await upload.read()
        results.append(await rag.ingest_file_bytes(filename, raw_bytes))

    doc_count, chunk_count = rag.stats()
    return DocumentsUploadResponse(
        documents=results,
        total_indexed_documents=doc_count,
        total_indexed_chunks=chunk_count,
    )


@router.post("/ingest", response_model=DocumentsUploadResponse)
async def ingest_local_documents(
    request: Request,
    body: IngestRequest | None = None,
) -> DocumentsUploadResponse:
    """Ingest .txt, .md, or .pdf files from the configured DOCUMENTS_DIR."""
    rag: RAGService = request.app.state.rag_service
    filenames = body.filenames if body else None
    results = await rag.ingest_from_directory(filenames=filenames)

    doc_count, chunk_count = rag.stats()
    return DocumentsUploadResponse(
        documents=results,
        total_indexed_documents=doc_count,
        total_indexed_chunks=chunk_count,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(request: Request) -> DocumentListResponse:
    """List all currently indexed documents."""
    rag: RAGService = request.app.state.rag_service
    docs = rag.list_documents()
    _, chunk_count = rag.stats()
    return DocumentListResponse(
        documents=docs,
        total_documents=len(docs),
        total_chunks=chunk_count,
    )


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(request: Request, document_id: str) -> DeleteDocumentResponse:
    """Remove a document and all of its chunks from the vector store."""
    rag: RAGService = request.app.state.rag_service
    remaining_docs, remaining_chunks = rag.delete_document(document_id)
    return DeleteDocumentResponse(
        deleted=True,
        document_id=document_id,
        remaining_documents=remaining_docs,
        remaining_chunks=remaining_chunks,
    )
