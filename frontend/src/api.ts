import type {
  ChatResponse,
  ChatTurn,
  DeleteDocumentResponse,
  DocumentListResponse,
  DocumentsUploadResponse,
  HealthResponse,
} from "./types";

const ENV_BASE_URL = import.meta.env.VITE_API_BASE_URL as string | undefined;
export const API_BASE_URL = (ENV_BASE_URL === undefined ? "http://127.0.0.1:8000" : ENV_BASE_URL).replace(
  /\/+$/,
  ""
);

const ACCESS_KEY_STORAGE = "rag_chatbot_access_key";

export function getStoredAccessKey(): string {
  try {
    return sessionStorage.getItem(ACCESS_KEY_STORAGE) ?? "";
  } catch {
    return "";
  }
}

export function setStoredAccessKey(key: string): void {
  try {
    const trimmed = key.trim();
    if (trimmed) {
      sessionStorage.setItem(ACCESS_KEY_STORAGE, trimmed);
    } else {
      sessionStorage.removeItem(ACCESS_KEY_STORAGE);
    }
  } catch {
    // Ignore storage unavailability
  }
}

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status: number, code = "REQUEST_FAILED") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  const accessKey = getStoredAccessKey();
  if (accessKey && !headers.has("X-API-Key")) {
    headers.set("X-API-Key", accessKey);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
    });
  } catch {
    const target = API_BASE_URL || window.location.origin;
    throw new ApiError(
      `Cannot reach backend at ${target}. Make sure the FastAPI server is running.`,
      0,
      "NETWORK_ERROR"
    );
  }

  let data: unknown = null;
  try {
    data = await response.json();
  } catch {
    // Non-JSON response
  }

  if (!response.ok) {
    const errObj = (data && typeof data === "object" ? data : {}) as Record<string, unknown>;
    const message =
      (typeof errObj.error === "string" && errObj.error) ||
      (typeof errObj.detail === "string" && errObj.detail) ||
      `Request failed with status ${response.status}`;
    const code = (typeof errObj.code === "string" && errObj.code) || "HTTP_ERROR";
    throw new ApiError(message, response.status, code);
  }

  return data as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchDocuments(): Promise<DocumentListResponse> {
  return requestJson<DocumentListResponse>("/api/documents");
}

export function uploadDocuments(files: File[]): Promise<DocumentsUploadResponse> {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  return requestJson<DocumentsUploadResponse>("/api/documents/upload", {
    method: "POST",
    body: formData,
  });
}

export function deleteDocument(documentId: string): Promise<DeleteDocumentResponse> {
  return requestJson<DeleteDocumentResponse>(`/api/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
}

export function sendChatQuery(
  query: string,
  history: ChatTurn[],
  topK: number
): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/api/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      query,
      top_k: topK,
      history,
    }),
  });
}
