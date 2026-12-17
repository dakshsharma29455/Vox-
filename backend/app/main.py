"""FastAPI application factory, CORS setup, and global error handlers."""

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings
from app.errors import AppError
from app.routers import chat, documents, health
from app.services.llm import LLMClient
from app.services.rag import RAGService
from app.services.vector_store import VectorStore


def _mount_frontend(app: FastAPI, static_dir: Path) -> None:
    """Serve built frontend static files and SPA fallback when enabled."""
    resolved_dir = static_dir.resolve()
    index_file = resolved_dir / "index.html"
    if not index_file.is_file():
        return

    assets_dir = resolved_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")

        if full_path:
            candidate = (resolved_dir / full_path).resolve()
            try:
                candidate.relative_to(resolved_dir)
                if candidate.is_file():
                    return FileResponse(candidate)
            except ValueError:
                pass

        return FileResponse(index_file)


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    active_settings = settings or Settings.from_env()
    vector_store = VectorStore(active_settings.storage_path)
    active_llm = llm_client or LLMClient(active_settings)
    rag_service = RAGService(
        settings=active_settings,
        vector_store=vector_store,
        llm_client=active_llm,
    )

    app = FastAPI(
        title="Vox RAG Chatbot API",
        version="1.0.0",
        description="Vox Retrieval-Augmented Generation API supporting .txt, .md, and .pdf documents.",
    )

    app.state.settings = active_settings
    app.state.vector_store = vector_store
    app.state.rag_service = rag_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        payload = {
            "error": exc.message,
            "code": exc.code,
            "detail": exc.message,
        }
        if exc.details is not None:
            payload["details"] = exc.details
        return JSONResponse(status_code=exc.status_code, content=payload)

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(chat.router)

    if active_settings.serve_frontend:
        _mount_frontend(app, active_settings.static_dir)

    return app


app = create_app()
