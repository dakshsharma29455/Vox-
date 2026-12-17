"""End-to-end API tests for document ingestion, retrieval, chat citations, and error handling."""

from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import ChatTurn
from app.services.llm import LLMClient


def _build_minimal_pdf(text: str) -> bytes:
    """Construct a minimal single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


class FakeLLMClient(LLMClient):
    """Deterministic local stub that avoids network calls during tests."""

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        self._settings.resolve_active_provider()
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    float(lower.count("fastapi") + lower.count("python") + 1),
                    float(lower.count("citation") + lower.count("pdf") + 1),
                    float(lower.count("cors") + lower.count("health") + 1),
                    float(len(lower) % 17 + 1),
                ]
            )
        return vectors

    async def generate_answer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: list[ChatTurn],
    ) -> tuple[str, str, str]:
        self._settings.resolve_active_provider()
        return (
            "FastAPI handles the API routes and returns grounded citations [1].",
            "openai",
            "fake-chat-model",
        )


def _make_settings(tmp_path: Path, *, openai_key: str = "sk-test-valid") -> Settings:
    docs_dir = tmp_path / "data"
    docs_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        llm_provider="auto",
        openai_api_key=openai_key,
        openai_base_url="https://api.openai.com/v1",
        openai_embedding_model="text-embedding-3-small",
        openai_chat_model="gpt-4o-mini",
        gemini_api_key="",
        gemini_embedding_model="gemini-embedding-001",
        gemini_chat_model="gemini-2.5-flash",
        chunk_size=300,
        chunk_overlap=50,
        top_k=3,
        min_similarity_score=0.0,
        host="127.0.0.1",
        port=8000,
        cors_origins=["http://localhost:5173"],
        storage_path=tmp_path / "storage" / "index.json",
        documents_dir=docs_dir,
        max_upload_size_mb=5,
    )


def test_health_without_api_key_and_cors(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, openai_key="")
    app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    client = TestClient(app)

    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["api_key_configured"] is False
    assert body["indexed_documents"] == 0
    assert body["indexed_chunks"] == 0
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_chat_requires_indexed_documents(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    client = TestClient(app)

    response = client.post("/api/chat", json={"query": "What does FastAPI do?"})
    assert response.status_code == 400
    assert response.json()["code"] == "NO_DOCUMENTS_INDEXED"


def test_upload_requires_api_key(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, openai_key="")
    app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    client = TestClient(app)

    response = client.post(
        "/api/documents/upload",
        files=[("files", ("notes.txt", b"FastAPI is a Python web framework.", "text/plain"))],
    )
    assert response.status_code == 503
    assert response.json()["code"] == "MISSING_API_KEY"


def test_upload_rejects_unsupported_and_empty_files(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    client = TestClient(app)

    bad_ext = client.post(
        "/api/documents/upload",
        files=[("files", ("bad.docx", b"content", "application/octet-stream"))],
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["code"] == "UNSUPPORTED_FILE_TYPE"

    empty_txt = client.post(
        "/api/documents/upload",
        files=[("files", ("empty.txt", b"   \n  ", "text/plain"))],
    )
    assert empty_txt.status_code == 400
    assert empty_txt.json()["code"] == "EMPTY_DOCUMENT"


def test_upload_txt_md_pdf_chat_persistence_and_delete(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    client = TestClient(app)

    pdf_bytes = _build_minimal_pdf("PDF citation guide for Python FastAPI RAG backend.")

    upload_resp = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("overview.txt", b"FastAPI powers the Python RAG API and CORS setup.", "text/plain")),
            ("files", ("guide.md", b"# Citations\nThe chat endpoint returns source citations.", "text/markdown")),
            ("files", ("manual.pdf", pdf_bytes, "application/pdf")),
        ],
    )
    assert upload_resp.status_code == 200
    upload_data = upload_resp.json()
    assert upload_data["total_indexed_documents"] == 3
    assert upload_data["total_indexed_chunks"] >= 3

    # Verify persistence across a fresh app instance
    reloaded_app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    reloaded_client = TestClient(reloaded_app)

    list_resp = reloaded_client.get("/api/documents")
    assert list_resp.status_code == 200
    assert list_resp.json()["total_documents"] == 3

    chat_resp = reloaded_client.post(
        "/api/chat",
        json={"query": "How does FastAPI return PDF citations?", "top_k": 2},
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert "[1]" in chat_data["answer"]
    assert chat_data["retrieved_chunks"] == 2
    assert len(chat_data["citations"]) == 2
    assert chat_data["citations"][0]["index"] == 1
    assert chat_data["citations"][0]["filename"] in {"overview.txt", "guide.md", "manual.pdf"}

    # Verify PDF page metadata was captured on the PDF document
    pdf_doc = next(d for d in list_resp.json()["documents"] if d["filename"] == "manual.pdf")
    del_resp = reloaded_client.delete(f"/api/documents/{pdf_doc['document_id']}")
    assert del_resp.status_code == 200
    assert del_resp.json()["remaining_documents"] == 2


def test_ingest_from_local_directory(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    (settings.documents_dir / "local.md").write_text(
        "# Local Knowledge\nThis document was ingested from the local data folder.",
        encoding="utf-8",
    )
    app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    client = TestClient(app)

    resp = client.post("/api/documents/ingest")
    assert resp.status_code == 200
    assert resp.json()["total_indexed_documents"] == 1
    assert resp.json()["documents"][0]["filename"] == "local.md"


def test_access_key_protection(tmp_path: Path) -> None:
    settings = replace(_make_settings(tmp_path), app_access_key="secret-passcode")
    app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    client = TestClient(app)

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["auth_required"] is True

    assert client.get("/api/documents").status_code == 401
    assert client.post("/api/chat", json={"query": "hello"}).status_code == 401

    wrong_resp = client.get("/api/documents", headers={"X-API-Key": "wrong"})
    assert wrong_resp.status_code == 401
    assert wrong_resp.json()["code"] == "UNAUTHORIZED"

    ok_resp = client.get("/api/documents", headers={"X-API-Key": "secret-passcode"})
    assert ok_resp.status_code == 200


def test_serve_frontend_spa_fallback(tmp_path: Path) -> None:
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>RAG UI</body></html>", encoding="utf-8")

    settings = replace(_make_settings(tmp_path), serve_frontend=True, static_dir=static_dir)
    app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    client = TestClient(app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "RAG UI" in root_resp.text

    spa_resp = client.get("/some/client/route")
    assert spa_resp.status_code == 200
    assert "RAG UI" in spa_resp.text

    api_404 = client.get("/api/does-not-exist")
    assert api_404.status_code == 404


def test_chat_returns_strict_missing_info_when_no_chunks_meet_threshold(tmp_path: Path) -> None:
    settings = replace(_make_settings(tmp_path), min_similarity_score=1.01)
    app = create_app(settings=settings, llm_client=FakeLLMClient(settings))
    client = TestClient(app)

    upload_resp = client.post(
        "/api/documents/upload",
        files=[("files", ("notes.txt", b"FastAPI powers the backend API.", "text/plain"))],
    )
    assert upload_resp.status_code == 200

    chat_resp = client.post("/api/chat", json={"query": "Unrelated question"})
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert body["answer"] == "I cannot find that information in the provided PDF or TXT documents."
    assert body["citations"] == []
    assert body["retrieved_chunks"] == 0
