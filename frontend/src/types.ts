export interface HealthResponse {
  status: "ok";
  api_key_configured: boolean;
  auth_required?: boolean;
  provider: string;
  embedding_model: string;
  chat_model: string;
  indexed_documents: number;
  indexed_chunks: number;
  timestamp: string;
}

export interface DocumentInfo {
  document_id: string;
  filename: string;
  file_type: string;
  chunk_count: number;
  uploaded_at: string;
}

export interface DocumentListResponse {
  documents: DocumentInfo[];
  total_documents: number;
  total_chunks: number;
}

export interface DocumentUploadResult {
  document_id: string;
  filename: string;
  file_type: string;
  chunk_count: number;
  status: "indexed";
}

export interface DocumentsUploadResponse {
  documents: DocumentUploadResult[];
  total_indexed_documents: number;
  total_indexed_chunks: number;
}

export interface DeleteDocumentResponse {
  deleted: boolean;
  document_id: string;
  remaining_documents: number;
  remaining_chunks: number;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface Citation {
  index: number;
  document_id: string;
  filename: string;
  page: number | null;
  chunk_index: number;
  score: number;
  excerpt: string;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  provider: string;
  model: string;
  retrieved_chunks: number;
}

export interface ChatMessage extends ChatTurn {
  id: string;
  citations?: Citation[];
  model?: string;
  provider?: string;
  isError?: boolean;
}
