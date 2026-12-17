"""Optional shared access-key authentication for deployed environments."""

import hmac

from fastapi import Request

from app.config import Settings
from app.errors import AppError


def require_access_key(request: Request) -> None:
    """Enforce APP_ACCESS_KEY via X-API-Key or Bearer token when configured."""
    settings: Settings = request.app.state.settings
    expected = settings.app_access_key
    if not expected:
        return

    provided = request.headers.get("x-api-key", "").strip()
    if not provided:
        auth_header = request.headers.get("authorization", "").strip()
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise AppError(
            "Valid access key required. Provide X-API-Key header.",
            status_code=401,
            code="UNAUTHORIZED",
        )
