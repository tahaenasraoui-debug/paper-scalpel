import React, { useState } from "react";
import { Loader2, Send, Brain } from "lucide-react";
import { api } from "../api";
import type {
  ChatMessage,
  ChatSource,
  HighlightTarget,
  LLMConfigPayload,
  PaperDetail,
  VerificationReport,
} from "../types";
import { MarkdownMath } from "./MarkdownMath";

interface PaperChatProps {
  paper: PaperDetail;
  llmConfig: LLMConfigPayload;
  onPaperUpdated: () => Promise<void>;
  onCitationClick: (target: HighlightTarget) => void;
}

export const PaperChat: React.FC<PaperChatProps> = ({
  paper,
  llmConfig,
  onPaperUpdated,
  onCitationClick,
}) => {
  const [question, setQuestion] = useState("");
  const [streamingAnswer, setStreamingAnswer] = useState<ChatMessage | null>(null);
  const [pendingUserMsg, setPendingUserMsg] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = question.trim();
    if (!q || sending) return;
    setQuestion("");
    setErrorMsg("");
    setSending(true);
    setPendingUserMsg(q);
    setStreamingAnswer({ role: "assistant", content: "", sources: [] });

    try {
      await api.streamChat(paper.paper_id, q, llmConfig, (event, data) => {
        if (event === "sources") {
          setStreamingAnswer((prev) =>
            prev ? { ...prev, sources: data.sources as ChatSource[] } : prev
          );
        } else if (event === "token") {
          const piece = String(data.text || "");
          setStreamingAnswer((prev) =>
            prev ? { ...prev, content: prev.content + piece } : prev
          );
        } else if (event === "reasoning") {
          setStreamingAnswer((prev) =>
            prev ? { ...prev, reasoning: String(data.text || "") } : prev
          );
        } else if (event === "verification") {
          setStreamingAnswer((prev) =>
            prev ? { ...prev, verification: data.verification as VerificationReport } : prev
          );
        } else if (event === "error") {
          setErrorMsg(String(data.message || "Chat error"));
        }
      });
      await onPaperUpdated();
      setPendingUserMsg(null);
      setStreamingAnswer(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSending(false);
    }
  };

  const renderSources = (sources?: ChatSource[]) => {
    if (!sources || sources.length === 0) return null;
    return (
      <div className="flex flex-wrap gap-1.5 mb-2">
        {sources.map((s) => (
          <button
            key={s.chunk_id}
            type="button"
            onClick={() =>
              onCitationClick(
                s.kind === "table"
                  ? { kind: "table", ref: "1" }
                  : s.kind === "equation"
                  ? { kind: "equation", ref: "1" }
                  : { kind: "section", ref: s.section }
              )
            }
            className="px-2 py-0.5 rounded border border-border bg-canvas hover:border-accent font-mono text-[10px] text-muted hover:text-accent cursor-pointer"
          >
            {s.section} · {s.kind}
            {s.page_number > 0 ? ` p.${s.page_number}` : ""}
          </button>
        ))}
      </div>
    );
  };

  return (
    <div className="flex flex-col h-full">
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {paper.chat_messages.length === 0 && !pendingUserMsg && (
          <div className="p-6 rounded-lg border border-dashed border-border text-center space-y-2 bg-canvas/30">
            <p className="text-xs font-medium text-ink">BM25 Chunk-Grounded Paper Chat</p>
            <p className="text-[11px] text-muted max-w-md mx-auto">
              Ask about exact equation derivations, ablation tables, hyperparameters, or memory complexity. Top BM25 chunks (paragraphs, equations, tables) are retrieved automatically.
            </p>
          </div>
        )}

        {paper.chat_messages.map((msg, idx) => (
          <div
            key={idx}
            className={`p-3.5 rounded-lg border ${
              msg.role === "user"
                ? "border-accent/40 bg-primary/10 ml-8"
                : "border-border bg-canvas/70 mr-4"
            }`}
          >
            <div className="font-mono text-[10px] uppercase text-muted mb-1">
              {msg.role === "user" ? "You" : "Paper Scalpel"}
            </div>
            {msg.role === "assistant" && renderSources(msg.sources)}
            <MarkdownMath
              content={msg.content}
              verification={msg.verification}
              onCitationClick={onCitationClick}
            />
          </div>
        ))}

        {pendingUserMsg && (
          <div className="p-3.5 rounded-lg border border-accent/40 bg-primary/10 ml-8">
            <div className="font-mono text-[10px] uppercase text-muted mb-1">You</div>
            <p className="text-sm text-ink">{pendingUserMsg}</p>
          </div>
        )}

        {streamingAnswer && (
          <div className="p-3.5 rounded-lg border border-border bg-canvas/70 mr-4">
            <div className="font-mono text-[10px] uppercase text-accent mb-1 flex items-center gap-1.5">
              {sending && <Loader2 className="w-3 h-3 animate-spin" />}
              <span>Paper Scalpel</span>
            </div>
            {renderSources(streamingAnswer.sources)}
            {streamingAnswer.reasoning && (
              <details className="mb-2 rounded border border-border bg-surface p-2">
                <summary className="text-[11px] text-muted cursor-pointer flex items-center gap-1">
                  <Brain className="w-3 h-3 text-accent" /> Reasoning Trace
                </summary>
                <pre className="mt-1 whitespace-pre-wrap font-mono text-[11px] text-muted">
                  {streamingAnswer.reasoning}
                </pre>
              </details>
            )}
            <MarkdownMath
              content={streamingAnswer.content || "..."}
              verification={streamingAnswer.verification}
              onCitationClick={onCitationClick}
            />
          </div>
        )}

        {errorMsg && (
          <div className="p-3 rounded border border-danger/50 bg-danger/10 text-xs text-danger">
            {errorMsg}
          </div>
        )}
      </div>

      <form onSubmit={handleAsk} className="p-3 border-t border-border bg-canvas flex gap-2">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about Eq. 4 complexity, Table 2 ablations, or training details..."
          className="flex-1 px-3 py-2 rounded-md border border-border bg-surface text-xs text-ink placeholder:text-muted/70"
        />
        <button
          type="submit"
          disabled={sending || !question.trim()}
          className="px-4 py-2 rounded-md bg-primary hover:bg-primary/90 disabled:opacity-50 text-on-primary text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
        >
          {sending ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Send className="w-3.5 h-3.5" />}
          <span>Ask</span>
        </button>
      </form>
    </div>
  );
};
