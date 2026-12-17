"""Grounded RAG chat endpoint."""

from fastapi import APIRouter, Depends, Request

from app.schemas import ChatRequest, ChatResponse
from app.security import require_access_key
from app.services.rag import RAGService

router = APIRouter(
    prefix="/api",
    tags=["chat"],
    dependencies=[Depends(require_access_key)],
)


@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    """Answer a question grounded in indexed documents and return source citations."""
    rag: RAGService = request.app.state.rag_service
    return await rag.chat(body)
