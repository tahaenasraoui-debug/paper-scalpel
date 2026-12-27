import React, { useEffect, useRef, useState } from "react";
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

const STARTERS = [
  "What problem does this paper solve?",
  "What are the main results, and what are they compared with?",
  "Which limitations do the authors admit?",
];

/** The passages an answer was written from, one link per page. */
const Sources: React.FC<{
  sources?: ChatSource[];
  hasPdf: boolean;
  onOpen: (target: HighlightTarget) => void;
}> = ({ sources = [], hasPdf, onOpen }) => {
  const places = new Map<string, HighlightTarget>();
  for (const s of sources) {
    if (hasPdf && s.page_number > 0) places.set(`p. ${s.page_number}`, { kind: "pdf", ref: "", page: s.page_number });
    else places.set(s.section, { kind: "section", ref: s.section });
  }
  if (places.size === 0) return null;
  return (
    <p className="mt-3 text-muted flex flex-wrap gap-x-3 gap-y-1">
      <span>Written from</span>
      {[...places].map(([label, target]) => (
        <button key={label} type="button" onClick={() => onOpen(target)} className="mark">
          {label}
        </button>
      ))}
    </p>
  );
};

function checkLine(report?: VerificationReport): { text: string; tone: string } | null {
  if (!report) return null;
  if (report.references_total === 0)
    return { text: "This answer cites nothing, so it couldn’t be checked.", tone: "text-muted" };
  if (report.references_missing > 0)
    return { text: "This answer cites something that isn’t in the paper.", tone: "text-danger" };
  if (report.numbers_found < report.numbers_total)
    return { text: "A number here isn’t in the source cited for it.", tone: "text-warn" };
  return { text: "Every citation in this answer exists in the paper.", tone: "text-muted" };
}

export const PaperChat: React.FC<PaperChatProps> = ({ paper, llmConfig, onPaperUpdated, onCitationClick }) => {
  const [question, setQuestion] = useState("");
  const [asked, setAsked] = useState<string | null>(null);
  const [answer, setAnswer] = useState<ChatMessage | null>(null);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const end = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [paper.chat_messages.length, asked]);

  const ask = async (text: string) => {
    const q = text.trim();
    if (!q || sending) return;
    setQuestion("");
    setError("");
    setSending(true);
    setAsked(q);
    setAnswer({ role: "assistant", content: "" });
    const update = (patch: (prev: ChatMessage) => Partial<ChatMessage>) =>
      setAnswer((prev) => (prev ? { ...prev, ...patch(prev) } : prev));
    let failed = false;
    try {
      await api.streamChat(paper.paper_id, q, llmConfig, (event, data) => {
        if (event === "sources") update(() => ({ sources: data.sources as ChatSource[] }));
        else if (event === "token") update((prev) => ({ content: prev.content + String(data.text || "") }));
        else if (event === "reasoning") update(() => ({ reasoning: String(data.text || "") }));
        else if (event === "verification") update(() => ({ verification: data.verification as VerificationReport }));
        else if (event === "error") {
          failed = true;
          setError(String(data.message || "The model stopped without answering."));
        }
      });
      if (failed) return;
      await onPaperUpdated();
      setAsked(null);
      setAnswer(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSending(false);
    }
  };

  const messages: ChatMessage[] = [
    ...paper.chat_messages,
    ...(asked ? [{ role: "user" as const, content: asked }] : []),
    ...(answer ? [answer] : []),
  ];

  return (
    <div className="flex flex-col h-full">
      <div className="flex-1 min-h-0 overflow-y-auto">
        <div className="max-w-[46rem] mx-auto px-5 sm:px-10 py-8">
          {messages.length === 0 && (
            <>
              <h2 className="text-2xl font-semibold">Ask about this paper</h2>
              <p className="mt-2 text-lg text-muted">
                The answer is written from the passages that match your question, and its citations are checked.
              </p>
              <ul className="mt-6 space-y-3">
                {STARTERS.map((starter) => (
                  <li key={starter}>
                    <button
                      type="button"
                      onClick={() => ask(starter)}
                      className="text-left text-primary hover:underline underline-offset-4"
                    >
                      {starter}
                    </button>
                  </li>
                ))}
              </ul>
            </>
          )}

          {messages.map((msg, i) => {
            if (msg.role === "user")
              return (
                <h2 key={i} className="mt-10 first:mt-0 text-xl font-semibold leading-snug">
                  {msg.content}
                </h2>
              );
            const writing = msg === answer && sending;
            const check = writing ? null : checkLine(msg.verification);
            return (
              <div key={i}>
                {msg.content ? (
                  <MarkdownMath
                    content={msg.content}
                    verification={msg.verification}
                    onCitationClick={onCitationClick}
                  />
                ) : (
                  writing && (
                    <p role="status" className="mt-3 text-muted">
                      {llmConfig.model_name} is reading the matching passages.
                    </p>
                  )
                )}
                {msg.content && <Sources sources={msg.sources} hasPdf={paper.has_pdf} onOpen={onCitationClick} />}
                {check && <p className={`mt-1 ${check.tone}`}>{check.text}</p>}
                {msg.reasoning && (
                  <details className="mt-3 text-muted">
                    <summary className="cursor-pointer">Show the model’s reasoning</summary>
                    <pre className="mt-3 whitespace-pre-wrap font-sans text-sm">{msg.reasoning}</pre>
                  </details>
                )}
              </div>
            );
          })}

          {error && (
            <p role="alert" className="mt-5 text-danger">
              {error}
            </p>
          )}
          <div ref={end} />
        </div>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(question);
        }}
        className="border-t border-border"
      >
        <div className="max-w-[46rem] mx-auto px-5 sm:px-10 py-4 flex gap-2">
          <input
            type="text"
            aria-label="Your question"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Your question"
            className="flex-1 min-w-0 h-11 px-4 rounded border border-muted/70 bg-surface text-base placeholder:text-muted"
          />
          <button
            type="submit"
            disabled={sending || !question.trim()}
            className="h-11 px-5 rounded bg-primary text-on-primary font-semibold disabled:opacity-50"
          >
            {sending ? "Writing…" : "Ask"}
          </button>
        </div>
      </form>
    </div>
  );
};
