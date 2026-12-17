"""Environment-driven settings for the RAG backend."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

from app.errors import MissingAPIKeyError

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

_PLACEHOLDER_PREFIXES = ("your_", "your-", "replace_", "sk-your")


def _clean_secret(value: str | None) -> str:
    if not value:
        return ""
    stripped = value.strip()
    lower = stripped.lower()
    if any(lower.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return ""
    return stripped


def _parse_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    return max(minimum, value)


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}.") from exc


def _parse_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(raw: str, default: str) -> Path:
    candidate = Path((raw or default).strip())
    if candidate.is_absolute():
        return candidate
    return (BACKEND_DIR / candidate).resolve()


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    llm_provider: str
    openai_api_key: str
    openai_base_url: str
    openai_embedding_model: str
    openai_chat_model: str
    gemini_api_key: str
    gemini_embedding_model: str
    gemini_chat_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_similarity_score: float
    host: str
    port: int
    cors_origins: list[str]
    storage_path: Path
    documents_dir: Path
    max_upload_size_mb: int
    app_access_key: str = ""
    serve_frontend: bool = False
    static_dir: Path = BACKEND_DIR.parent / "frontend" / "dist"

    @classmethod
    def from_env(cls) -> "Settings":
        provider = os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto"
        cors_raw = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
        )
        cors_origins = [origin.strip() for origin in cors_raw.split(",") if origin.strip()]
        chunk_size = _parse_int("CHUNK_SIZE", 1000, minimum=100)
        chunk_overlap = min(_parse_int("CHUNK_OVERLAP", 200, minimum=0), chunk_size - 1)

        return cls(
            llm_provider=provider,
            openai_api_key=_clean_secret(os.getenv("OPENAI_API_KEY")),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip(),
            openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip(),
            gemini_api_key=_clean_secret(os.getenv("GEMINI_API_KEY")),
            gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip(),
            gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash").strip(),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=_parse_int("TOP_K", 5, minimum=1),
            min_similarity_score=_parse_float("MIN_SIMILARITY_SCORE", 0.20),
            host=os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=_parse_int("PORT", 8000, minimum=1),
            cors_origins=cors_origins,
            storage_path=_resolve_path(os.getenv("STORAGE_PATH", "storage/index.json"), "storage/index.json"),
            documents_dir=_resolve_path(os.getenv("DOCUMENTS_DIR", "data"), "data"),
            max_upload_size_mb=_parse_int("MAX_UPLOAD_SIZE_MB", 20, minimum=1),
            app_access_key=_clean_secret(os.getenv("APP_ACCESS_KEY")),
            serve_frontend=_parse_bool("SERVE_FRONTEND", False),
            static_dir=_resolve_path(os.getenv("STATIC_DIR", "../frontend/dist"), "../frontend/dist"),
        )

    def resolve_active_provider(self) -> str:
        """Return 'openai' or 'gemini', or raise MissingAPIKeyError if unconfigured."""
        if self.llm_provider == "openai":
            if not self.openai_api_key:
                raise MissingAPIKeyError(
                    "LLM_PROVIDER is set to 'openai', but OPENAI_API_KEY is missing. "
                    "Set OPENAI_API_KEY in backend/.env."
                )
            return "openai"

        if self.llm_provider == "gemini":
            if not self.gemini_api_key:
                raise MissingAPIKeyError(
                    "LLM_PROVIDER is set to 'gemini', but GEMINI_API_KEY is missing. "
                    "Set GEMINI_API_KEY in backend/.env."
                )
            return "gemini"

        if self.llm_provider == "auto":
            if self.openai_api_key:
                return "openai"
            if self.gemini_api_key:
                return "gemini"
            raise MissingAPIKeyError(
                "No LLM API key is configured. Set OPENAI_API_KEY or GEMINI_API_KEY "
                "in backend/.env (see backend/.env.example)."
            )

        raise MissingAPIKeyError(
            f"Unsupported LLM_PROVIDER '{self.llm_provider}'. Expected 'auto', 'openai', or 'gemini'."
        )

    def is_api_key_configured(self) -> bool:
        """Return True if the active provider has a non-empty API key."""
        try:
            self.resolve_active_provider()
            return True
        except MissingAPIKeyError:
            return False

    def active_models(self) -> tuple[str, str, str]:
        """Return (provider, embedding_model, chat_model) for health reporting."""
        try:
            provider = self.resolve_active_provider()
        except MissingAPIKeyError:
            provider = self.llm_provider if self.llm_provider in ("openai", "gemini") else "unconfigured"

        if provider == "gemini":
            return provider, self.gemini_embedding_model, self.gemini_chat_model
        if provider == "openai":
            return provider, self.openai_embedding_model, self.openai_chat_model
        return provider, "", ""
