"""Provider-agnostic async HTTP client for OpenAI(-compatible) and Gemini APIs."""

from typing import Any

import httpx

from app.config import Settings
from app.errors import UpstreamAPIError
from app.schemas import ChatTurn

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_EMBED_BATCH_SIZE = 64


def _extract_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        return text[:300] if text else f"HTTP {response.status_code}"

    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
        if payload.get("message"):
            return str(payload["message"])
    return f"HTTP {response.status_code}"


async def _post_json(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    provider_label: str,
) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise UpstreamAPIError(f"{provider_label} request timed out.", status_code=504) from exc
    except httpx.RequestError as exc:
        raise UpstreamAPIError(f"Failed to connect to {provider_label}: {exc}", status_code=502) from exc

    if response.status_code >= 400:
        detail = _extract_error_message(response)
        if response.status_code in (401, 403):
            raise UpstreamAPIError(
                f"{provider_label} authentication failed ({response.status_code}): {detail}",
                status_code=502,
            )
        if response.status_code == 429:
            raise UpstreamAPIError(
                f"{provider_label} rate limit exceeded (429): {detail}",
                status_code=429,
            )
        raise UpstreamAPIError(
            f"{provider_label} error ({response.status_code}): {detail}",
            status_code=502,
        )

    try:
        return response.json()
    except ValueError as exc:
        raise UpstreamAPIError(f"{provider_label} returned invalid JSON.") from exc


class LLMClient:
    """Async client supporting embeddings and grounded chat via OpenAI or Gemini."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        if not texts:
            return []

        provider = self._settings.resolve_active_provider()
        if provider == "openai":
            return await self._embed_openai(texts)
        return await self._embed_gemini(texts, task_type=task_type)

    async def generate_answer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: list[ChatTurn],
    ) -> tuple[str, str, str]:
        """Generate an answer and return (answer, provider, model)."""
        provider = self._settings.resolve_active_provider()
        if provider == "openai":
            model = self._settings.openai_chat_model
            answer = await self._chat_openai(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                history=history,
            )
            return answer, provider, model

        model = self._settings.gemini_chat_model
        answer = await self._chat_gemini(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=history,
        )
        return answer, provider, model

    async def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        url = f"{self._settings.openai_base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        vectors: list[list[float]] = []

        for idx in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[idx : idx + _EMBED_BATCH_SIZE]
            data = await _post_json(
                url,
                headers=headers,
                payload={
                    "model": self._settings.openai_embedding_model,
                    "input": batch,
                },
                provider_label="OpenAI Embeddings API",
            )
            items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
            if len(items) != len(batch):
                raise UpstreamAPIError("OpenAI Embeddings API returned an unexpected number of vectors.")
            vectors.extend(item["embedding"] for item in items)

        return vectors

    async def _embed_gemini(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        model = self._settings.gemini_embedding_model.removeprefix("models/")
        url = f"{_GEMINI_BASE_URL}/models/{model}:batchEmbedContents"
        headers = {
            "x-goog-api-key": self._settings.gemini_api_key,
            "Content-Type": "application/json",
        }
        vectors: list[list[float]] = []

        for idx in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[idx : idx + _EMBED_BATCH_SIZE]
            requests_payload = [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                }
                for text in batch
            ]
            data = await _post_json(
                url,
                headers=headers,
                payload={"requests": requests_payload},
                provider_label="Gemini Embeddings API",
            )
            embeddings = data.get("embeddings", [])
            if len(embeddings) != len(batch):
                raise UpstreamAPIError("Gemini Embeddings API returned an unexpected number of vectors.")
            vectors.extend(item["values"] for item in embeddings)

        return vectors

    async def _chat_openai(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        history: list[ChatTurn],
    ) -> str:
        url = f"{self._settings.openai_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend({"role": turn.role, "content": turn.content} for turn in history)
        messages.append({"role": "user", "content": user_prompt})

        data = await _post_json(
            url,
            headers=headers,
            payload={
                "model": model,
                "messages": messages,
                "temperature": 0.2,
            },
            provider_label="OpenAI Chat API",
        )
        choices = data.get("choices", [])
        if not choices:
            raise UpstreamAPIError("OpenAI Chat API returned no completion choices.")
        content = choices[0].get("message", {}).get("content", "").strip()
        if not content:
            raise UpstreamAPIError("OpenAI Chat API returned an empty response.")
        return content

    async def _chat_gemini(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        history: list[ChatTurn],
    ) -> str:
        clean_model = model.removeprefix("models/")
        url = f"{_GEMINI_BASE_URL}/models/{clean_model}:generateContent"
        headers = {
            "x-goog-api-key": self._settings.gemini_api_key,
            "Content-Type": "application/json",
        }
        contents = [
            {
                "role": "model" if turn.role == "assistant" else "user",
                "parts": [{"text": turn.content}],
            }
            for turn in history
        ]
        contents.append({"role": "user", "parts": [{"text": user_prompt}]})

        data = await _post_json(
            url,
            headers=headers,
            payload={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.2},
            },
            provider_label="Gemini Chat API",
        )
        candidates = data.get("candidates", [])
        if not candidates:
            raise UpstreamAPIError("Gemini Chat API returned no response candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise UpstreamAPIError("Gemini Chat API returned an empty response.")
        return text
