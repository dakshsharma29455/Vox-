import { Fragment, useState } from "react";
import type { ChatMessage, Citation } from "../types";

interface MessageBubbleProps {
  message: ChatMessage;
}

function renderFormattedAnswer(
  text: string,
  citations: Citation[],
  onSelectCitation: (index: number) => void
) {
  const citationSet = new Set(citations.map((c) => c.index));
  const parts = text.split(/(\[\d+\])/g);

  return parts.map((part, idx) => {
    const match = /^\[(\d+)\]$/.exec(part);
    if (match) {
      const citationIndex = Number(match[1]);
      if (citationSet.has(citationIndex)) {
        return (
          <button
            key={idx}
            type="button"
            className="inline-citation-pill"
            onClick={() => onSelectCitation(citationIndex)}
            title={`View source [${citationIndex}]`}
          >
            [{citationIndex}]
          </button>
        );
      }
    }
    return <Fragment key={idx}>{part}</Fragment>;
  });
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const [showCitations, setShowCitations] = useState(true);
  const [highlightedIndex, setHighlightedIndex] = useState<number | null>(null);

  const citations = message.citations ?? [];
  const isUser = message.role === "user";

  const handleSelectCitation = (index: number) => {
    setShowCitations(true);
    setHighlightedIndex((prev) => (prev === index ? null : index));
  };

  return (
    <div className={`message-row ${isUser ? "message-user-row" : "message-assistant-row"}`}>
      <div
        className={`message-bubble ${isUser ? "bubble-user" : "bubble-assistant"} ${
          message.isError ? "bubble-error" : ""
        }`}
      >
        <div className="message-role-label">
          <span>{isUser ? "You" : "Vox"}</span>
          {!isUser && message.model && (
            <span className="model-tag">
              {message.provider} · {message.model}
            </span>
          )}
        </div>

        <div className="message-content">
          {isUser
            ? message.content
            : renderFormattedAnswer(message.content, citations, handleSelectCitation)}
        </div>

        {!isUser && citations.length > 0 && (
          <div className="citations-section">
            <button
              type="button"
              className="citations-toggle"
              onClick={() => setShowCitations((v) => !v)}
            >
              <span>Sources ({citations.length})</span>
              <span>{showCitations ? "▾" : "▸"}</span>
            </button>

            {showCitations && (
              <div className="citations-list">
                {citations.map((c) => (
                  <div
                    key={`${c.document_id}-${c.chunk_index}-${c.index}`}
                    className={`citation-card ${
                      highlightedIndex === c.index ? "citation-card-active" : ""
                    }`}
                  >
                    <div className="citation-header">
                      <span className="citation-index">[{c.index}]</span>
                      <span className="citation-filename">{c.filename}</span>
                      {c.page !== null && <span className="citation-meta">p. {c.page}</span>}
                      <span className="citation-meta">chunk {c.chunk_index}</span>
                      <span className="citation-score">{Math.round(c.score * 100)}% match</span>
                    </div>
                    <p className="citation-excerpt">{c.excerpt}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
