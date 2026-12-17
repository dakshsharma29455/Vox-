"""Health check endpoint."""

from datetime import datetime, timezone

from fastapi import APIRouter, Request

from app.config import Settings
from app.schemas import HealthResponse
from app.services.rag import RAGService

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service health, API key readiness, and index statistics."""
    settings: Settings = request.app.state.settings
    rag: RAGService = request.app.state.rag_service

    doc_count, chunk_count = rag.stats()
    provider, embedding_model, chat_model = settings.active_models()

    return HealthResponse(
        status="ok",
        api_key_configured=settings.is_api_key_configured(),
        auth_required=bool(settings.app_access_key),
        provider=provider,
        embedding_model=embedding_model,
        chat_model=chat_model,
        indexed_documents=doc_count,
        indexed_chunks=chunk_count,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
