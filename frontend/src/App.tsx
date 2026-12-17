import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import {
  ApiError,
  deleteDocument,
  fetchDocuments,
  fetchHealth,
  getStoredAccessKey,
  sendChatQuery,
  setStoredAccessKey,
  uploadDocuments,
} from "./api";
import { MessageBubble } from "./components/MessageBubble";
import { Sidebar } from "./components/Sidebar";
import type { ChatMessage, ChatTurn, DocumentInfo, HealthResponse } from "./types";

const STARTER_QUESTIONS = [
  "Summarize the key points across my uploaded documents.",
  "What are the most important details or rules mentioned?",
  "List any action items, dates, or requirements in these files.",
];

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [accessKey, setAccessKey] = useState<string>(() => getStoredAccessKey());
  const [authError, setAuthError] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [totalChunks, setTotalChunks] = useState(0);

  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [topK, setTopK] = useState(5);
  const [isSending, setIsSending] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const loadBackendState = useCallback(async () => {
    try {
      const healthData = await fetchHealth();
      setHealth(healthData);
      setHealthError(null);

      try {
        const docsData = await fetchDocuments();
        setDocuments(docsData.documents);
        setTotalChunks(docsData.total_chunks);
        setAuthError(null);
      } catch (docErr) {
        if (docErr instanceof ApiError && docErr.status === 401) {
          setDocuments([]);
          setTotalChunks(0);
          setAuthError("Enter the access key above to unlock documents & chat.");
        } else {
          const msg = docErr instanceof Error ? docErr.message : "Unable to load documents.";
          setHealthError(msg);
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Unable to reach backend.";
      setHealthError(msg);
    }
  }, []);

  const handleSaveAccessKey = (key: string) => {
    setStoredAccessKey(key);
    setAccessKey(key.trim());
    void loadBackendState();
  };

  useEffect(() => {
    void loadBackendState();
  }, [loadBackendState]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending]);

  const handleUploadFiles = async (files: File[]) => {
    setUploadError(null);
    setIsUploading(true);
    try {
      await uploadDocuments(files);
      await loadBackendState();
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Failed to upload documents.";
      setUploadError(msg);
    } finally {
      setIsUploading(false);
    }
  };

  const handleDeleteDocument = async (documentId: string) => {
    setUploadError(null);
    setDeletingId(documentId);
    try {
      await deleteDocument(documentId);
      await loadBackendState();
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Failed to delete document.";
      setUploadError(msg);
    } finally {
      setDeletingId(null);
    }
  };

  const submitQuery = async (queryText: string) => {
    const trimmed = queryText.trim();
    if (!trimmed || isSending) return;

    const userMsg: ChatMessage = {
      id: `${Date.now()}-user`,
      role: "user",
      content: trimmed,
    };

    const history: ChatTurn[] = messages
      .filter((m) => !m.isError)
      .slice(-10)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setIsSending(true);

    try {
      const response = await sendChatQuery(trimmed, history, topK);
      const assistantMsg: ChatMessage = {
        id: `${Date.now()}-assistant`,
        role: "assistant",
        content: response.answer,
        citations: response.citations,
        model: response.model,
        provider: response.provider,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      const errorText = err instanceof Error ? err.message : "Chat request failed.";
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-error`,
          role: "assistant",
          content: errorText,
          isError: true,
        },
      ]);
    } finally {
      setIsSending(false);
    }
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    void submitQuery(input);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submitQuery(input);
    }
  };

  const canChat = !healthError && Boolean(health?.api_key_configured) && documents.length > 0;

  return (
    <div className="app-shell">
      <Sidebar
        health={health}
        healthError={healthError}
        accessKey={accessKey}
        authError={authError}
        documents={documents}
        totalChunks={totalChunks}
        isUploading={isUploading}
        uploadError={uploadError}
        deletingId={deletingId}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        onRefresh={() => void loadBackendState()}
        onSaveAccessKey={handleSaveAccessKey}
        onUploadFiles={(files) => void handleUploadFiles(files)}
        onDeleteDocument={(id) => void handleDeleteDocument(id)}
      />

      {sidebarOpen && (
        <div
          className="sidebar-backdrop mobile-only"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <main className="chat-main">
        <header className="chat-header">
          <div className="chat-header-left">
            <button
              type="button"
              className="icon-button mobile-only"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open documents sidebar"
            >
              ☰
            </button>
            <div>
              <h2 className="chat-title">Vox Chat</h2>
              <p className="chat-subtitle">
                {documents.length > 0
                  ? `Answering from ${documents.length} document${documents.length === 1 ? "" : "s"} (${totalChunks} chunks)`
                  : "Upload .txt, .md, or .pdf files to begin"}
              </p>
            </div>
          </div>

          <div className="chat-controls">
            <label className="topk-label">
              <span>Top-K</span>
              <select
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                aria-label="Number of retrieved chunks"
              >
                <option value={3}>3</option>
                <option value={5}>5</option>
                <option value={8}>8</option>
              </select>
            </label>

            {messages.length > 0 && (
              <button
                type="button"
                className="secondary-button"
                onClick={() => setMessages([])}
              >
                Clear chat
              </button>
            )}
          </div>
        </header>

        <section className="chat-messages">
          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-badge">Vox · Retrieval-Augmented Generation</div>
              <h3>Ask Vox anything in your documents</h3>
              <p>
                Upload <code>.txt</code>, <code>.md</code>, or <code>.pdf</code> files in the
                sidebar. Answers cite exact filenames, PDF page numbers, and matched excerpts.
              </p>

              {documents.length > 0 ? (
                <div className="starter-grid">
                  {STARTER_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      className="starter-card"
                      onClick={() => void submitQuery(q)}
                      disabled={!canChat || isSending}
                    >
                      {q}
                    </button>
                  ))}
                </div>
              ) : (
                <div className="empty-hint">
                  ← Start by dropping a file into the Knowledge Base panel.
                </div>
              )}
            </div>
          ) : (
            <div className="messages-container">
              {messages.map((msg) => (
                <MessageBubble key={msg.id} message={msg} />
              ))}
              {isSending && (
                <div className="message-row message-assistant-row">
                  <div className="message-bubble bubble-assistant typing-bubble">
                    Retrieving relevant chunks and generating grounded answer...
                  </div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}
        </section>

        <footer className="chat-composer-wrapper">
          {!healthError && health && !health.api_key_configured && (
            <div className="composer-warning">
              Backend API key is not configured. Set <code>OPENAI_API_KEY</code> or{" "}
              <code>GEMINI_API_KEY</code> in <code>backend/.env</code>.
            </div>
          )}

          <form className="chat-composer" onSubmit={handleSubmit}>
            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                documents.length === 0
                  ? "Upload a document first, or ask to test error handling..."
                  : "Ask a question about your uploaded documents... (Enter to send)"
              }
              disabled={isSending}
            />
            <button
              type="submit"
              className="send-button"
              disabled={isSending || !input.trim()}
            >
              {isSending ? "Thinking..." : "Send"}
            </button>
          </form>
        </footer>
      </main>
    </div>
  );
}

export default App;
