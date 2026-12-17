"""RAG orchestration service: document ingestion, retrieval, and grounded chat."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.config import Settings
from app.errors import AppError, NoDocumentsIndexedError
from app.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    DocumentInfo,
    DocumentUploadResult,
)
from app.services.chunker import chunk_segments
from app.services.llm import LLMClient
from app.services.parser import SUPPORTED_EXTENSIONS, extract_text_segments
from app.services.vector_store import ScoredChunk, StoredChunk, StoredDocument, VectorStore

_MISSING_INFO_RESPONSE = "I cannot find that information in the provided PDF or TXT documents."

_SYSTEM_PROMPT = """You are Vox, a strict Document-Only RAG Assistant. Your ONLY source of truth is the text retrieved from the user's uploaded documents.

CORE RULES:
1. Strict Document Grounding: Answer questions ONLY using facts, figures, and statements explicitly present in the provided context chunks. Do NOT use outside knowledge, assumptions, or general conversational filler to complete an answer.
2. Missing Information: If the answer is not explicitly stated in the provided documents—or if no relevant document chunks are retrieved—respond ONLY with:
"I cannot find that information in the provided PDF or TXT documents."
Do not guess or extrapolate.
3. Source Attribution: Whenever you state a fact, cite the exact source filename (and page number or chunk index from the context metadata) and include the matching inline reference tag such as [1], [2].
4. Scope & Tone: Keep responses concise, accurate, and strictly tied to the documents. Do not engage in open-ended small talk, general trivia, or topics unrelated to the uploaded files. If the user asks a general question unrelated to the documents, politely remind them that you can only answer questions based on their uploaded documents."""


def _make_excerpt(text: str, limit: int = 240) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def _format_context(results: list[ScoredChunk]) -> str:
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        c = item.chunk
        page_label = f", page {c.page}" if c.page is not None else ""
        blocks.append(f"[{idx}] Source: {c.filename}{page_label} (chunk {c.chunk_index})\n{c.text}")
    return "\n\n---\n\n".join(blocks)


class RAGService:
    """Coordinates document indexing and grounded question answering."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        llm_client: LLMClient,
    ) -> None:
        self._settings = settings
        self._store = vector_store
        self._llm = llm_client

    def stats(self) -> tuple[int, int]:
        return self._store.stats()

    def list_documents(self) -> list[DocumentInfo]:
        return [
            DocumentInfo(
                document_id=doc.document_id,
                filename=doc.filename,
                file_type=doc.file_type,
                chunk_count=doc.chunk_count,
                uploaded_at=doc.uploaded_at,
            )
            for doc in self._store.list_documents()
        ]

    def delete_document(self, document_id: str) -> tuple[int, int]:
        return self._store.delete_document(document_id)

    async def ingest_file_bytes(self, filename: str, raw_bytes: bytes) -> DocumentUploadResult:
        """Parse, chunk, embed, and store a single document from raw bytes."""
        clean_name = Path(filename).name
        if not clean_name:
            raise AppError("Uploaded file must have a valid filename.", status_code=400, code="INVALID_FILENAME")

        max_bytes = self._settings.max_upload_size_mb * 1024 * 1024
        if len(raw_bytes) > max_bytes:
            raise AppError(
                f"File '{clean_name}' exceeds the {self._settings.max_upload_size_mb} MB upload limit.",
                status_code=413,
                code="FILE_TOO_LARGE",
            )

        file_type, segments = extract_text_segments(clean_name, raw_bytes)
        chunks = chunk_segments(
            segments,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        if not chunks:
            raise AppError(
                f"Failed to produce any text chunks from '{clean_name}'.",
                status_code=400,
                code="EMPTY_DOCUMENT",
            )

        # Ensure API key is configured before making embedding calls
        self._settings.resolve_active_provider()
        embeddings = await self._llm.embed_texts(
            [c.text for c in chunks],
            task_type="RETRIEVAL_DOCUMENT",
        )

        doc_id = uuid4().hex[:12]
        uploaded_at = datetime.now(timezone.utc).isoformat()
        stored_doc = StoredDocument(
            document_id=doc_id,
            filename=clean_name,
            file_type=file_type,
            chunk_count=len(chunks),
            uploaded_at=uploaded_at,
        )
        stored_chunks = [
            StoredChunk(
                chunk_id=f"{doc_id}_{chunk.chunk_index}",
                document_id=doc_id,
                filename=clean_name,
                page=chunk.page,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                embedding=vec,
            )
            for chunk, vec in zip(chunks, embeddings)
        ]

        self._store.add_document(stored_doc, stored_chunks)
        return DocumentUploadResult(
            document_id=doc_id,
            filename=clean_name,
            file_type=file_type,
            chunk_count=len(chunks),
            status="indexed",
        )

    async def ingest_from_directory(self, filenames: list[str] | None = None) -> list[DocumentUploadResult]:
        """Ingest supported files from the configured DOCUMENTS_DIR."""
        base_dir = self._settings.documents_dir.resolve()
        if not base_dir.exists():
            raise AppError(
                f"Documents directory '{base_dir}' does not exist.",
                status_code=404,
                code="DOCUMENTS_DIR_NOT_FOUND",
            )

        target_paths: list[Path] = []
        if filenames:
            for name in filenames:
                safe_path = (base_dir / name).resolve()
                try:
                    safe_path.relative_to(base_dir)
                except ValueError as exc:
                    raise AppError(
                        f"Invalid filename '{name}': path traversal is not allowed.",
                        status_code=400,
                        code="INVALID_FILENAME",
                    ) from exc
                if not safe_path.is_file():
                    raise AppError(
                        f"File '{name}' was not found in '{base_dir}'.",
                        status_code=404,
                        code="FILE_NOT_FOUND",
                    )
                target_paths.append(safe_path)
        else:
            target_paths = sorted(
                p
                for p in base_dir.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )

        if not target_paths:
            raise AppError(
                f"No supported (.txt, .md, .pdf) files found in '{base_dir}'.",
                status_code=400,
                code="NO_FILES_TO_INGEST",
            )

        results: list[DocumentUploadResult] = []
        for path in target_paths:
            results.append(await self.ingest_file_bytes(path.name, path.read_bytes()))
        return results

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Retrieve relevant chunks and generate a grounded answer with citations."""
        query = request.query.strip()
        if not query:
            raise AppError("Query must not be empty.", status_code=400, code="EMPTY_QUERY")

        _, total_chunks = self._store.stats()
        if total_chunks == 0:
            raise NoDocumentsIndexedError()

        self._settings.resolve_active_provider()
        query_vectors = await self._llm.embed_texts([query], task_type="RETRIEVAL_QUERY")
        query_embedding = query_vectors[0]

        top_k = request.top_k or self._settings.top_k
        candidates = self._store.search(query_embedding, top_k=top_k)

        relevant = [item for item in candidates if item.score >= self._settings.min_similarity_score]
        if not relevant:
            provider, _, model = self._settings.active_models()
            return ChatResponse(
                answer=_MISSING_INFO_RESPONSE,
                citations=[],
                provider=provider,
                model=model,
                retrieved_chunks=0,
            )

        context_block = _format_context(relevant)
        user_prompt = f"Context:\n{context_block}\n\nQuestion:\n{query}"

        answer, provider, model = await self._llm.generate_answer(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            history=request.history,
        )

        citations = [
            Citation(
                index=idx,
                document_id=item.chunk.document_id,
                filename=item.chunk.filename,
                page=item.chunk.page,
                chunk_index=item.chunk.chunk_index,
                score=round(item.score, 4),
                excerpt=_make_excerpt(item.chunk.text),
            )
            for idx, item in enumerate(relevant, start=1)
        ]

        return ChatResponse(
            answer=answer,
            citations=citations,
            provider=provider,
            model=model,
            retrieved_chunks=len(citations),
        )
