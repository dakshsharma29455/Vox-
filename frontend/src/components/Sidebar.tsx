import { useRef, useState } from "react";
import type { DragEvent, ChangeEvent } from "react";
import type { DocumentInfo, HealthResponse } from "../types";

interface SidebarProps {
  health: HealthResponse | null;
  healthError: string | null;
  accessKey: string;
  authError: string | null;
  documents: DocumentInfo[];
  totalChunks: number;
  isUploading: boolean;
  uploadError: string | null;
  deletingId: string | null;
  isOpen: boolean;
  onClose: () => void;
  onRefresh: () => void;
  onSaveAccessKey: (key: string) => void;
  onUploadFiles: (files: File[]) => void;
  onDeleteDocument: (documentId: string) => void;
}

const ACCEPTED_EXTENSIONS = ".txt,.md,.pdf";

export function Sidebar({
  health,
  healthError,
  accessKey,
  authError,
  documents,
  totalChunks,
  isUploading,
  uploadError,
  deletingId,
  isOpen,
  onClose,
  onRefresh,
  onSaveAccessKey,
  onUploadFiles,
  onDeleteDocument,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [draftKey, setDraftKey] = useState(accessKey);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const selected = Array.from(event.target.files ?? []);
    if (selected.length > 0) {
      onUploadFiles(selected);
    }
    event.target.value = "";
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const dropped = Array.from(event.dataTransfer.files ?? []);
    if (dropped.length > 0) {
      onUploadFiles(dropped);
    }
  };

  const statusLabel = healthError
    ? "Backend Offline"
    : health?.api_key_configured
      ? "API Ready"
      : "Missing API Key";

  const statusClass = healthError
    ? "status-offline"
    : health?.api_key_configured
      ? "status-ready"
      : "status-warning";

  return (
    <aside className={`sidebar ${isOpen ? "sidebar-open" : ""}`}>
      <div className="sidebar-header">
        <div>
          <h1 className="brand-title">Vox</h1>
          <p className="brand-subtitle">Knowledge Base · Grounded Q&amp;A</p>
        </div>
        <button
          type="button"
          className="icon-button mobile-only"
          onClick={onClose}
          aria-label="Close sidebar"
        >
          ✕
        </button>
      </div>

      <div className="status-card">
        <div className="status-row">
          <span className={`status-pill ${statusClass}`}>
            <span className="status-dot" />
            {statusLabel}
          </span>
          <button
            type="button"
            className="text-button"
            onClick={onRefresh}
            title="Refresh backend status"
          >
            Refresh
          </button>
        </div>

        {healthError ? (
          <p className="status-note error-text">{healthError}</p>
        ) : health ? (
          <div className="status-meta">
            <span>
              Provider: <strong>{health.provider}</strong>
            </span>
            {health.chat_model && (
              <span>
                Chat: <strong>{health.chat_model}</strong>
              </span>
            )}
          </div>
        ) : (
          <p className="status-note">Checking backend...</p>
        )}

        {health?.auth_required && (
          <div className="access-key-box">
            <label className="access-key-label" htmlFor="access-key-input">
              Access Key
            </label>
            <div className="access-key-row">
              <input
                id="access-key-input"
                type="password"
                value={draftKey}
                onChange={(e) => setDraftKey(e.target.value)}
                placeholder="Enter deployment access key"
              />
              <button
                type="button"
                className="secondary-button"
                onClick={() => onSaveAccessKey(draftKey)}
              >
                Save
              </button>
            </div>
            {authError && <p className="status-note error-text">{authError}</p>}
          </div>
        )}
      </div>

      <div
        className={`upload-zone ${isDragging ? "upload-zone-active" : ""} ${
          isUploading ? "upload-zone-disabled" : ""
        }`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => !isUploading && fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !isUploading) {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept={ACCEPTED_EXTENSIONS}
          onChange={handleFileChange}
          hidden
        />
        <div className="upload-icon">{isUploading ? "⏳" : "📄"}</div>
        <p className="upload-title">
          {isUploading ? "Chunking & embedding files..." : "Drop files or click to upload"}
        </p>
        <p className="upload-hint">Supports .txt, .md, and .pdf</p>
      </div>

      {uploadError && <div className="inline-alert">{uploadError}</div>}

      <div className="docs-header">
        <span>Indexed Documents ({documents.length})</span>
        <span className="chunk-total">{totalChunks} chunks</span>
      </div>

      <div className="docs-list">
        {documents.length === 0 ? (
          <p className="docs-empty">
            No documents indexed yet. Upload a file above to start asking questions.
          </p>
        ) : (
          documents.map((doc) => (
            <div key={doc.document_id} className="doc-item">
              <div className="doc-info">
                <div className="doc-name-row">
                  <span className={`file-badge badge-${doc.file_type}`}>
                    {doc.file_type.toUpperCase()}
                  </span>
                  <span className="doc-name" title={doc.filename}>
                    {doc.filename}
                  </span>
                </div>
                <span className="doc-meta">{doc.chunk_count} chunks</span>
              </div>
              <button
                type="button"
                className="delete-button"
                onClick={() => onDeleteDocument(doc.document_id)}
                disabled={deletingId === doc.document_id}
                title={`Delete ${doc.filename}`}
                aria-label={`Delete ${doc.filename}`}
              >
                {deletingId === doc.document_id ? "..." : "🗑"}
              </button>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
