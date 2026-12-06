import React, { useEffect, useState } from "react";
import katex from "katex";
import {
  BookOpen,
  Copy,
  Check,
  FileText,
  Image as ImageIcon,
  Sigma,
  Table as TableIcon,
} from "lucide-react";
import type { HighlightTarget, PaperDetail } from "../types";

interface SourceInspectorProps {
  paper: PaperDetail;
  highlightTarget: HighlightTarget | null;
}

type InspectorTab = "pdf" | "sections" | "equations" | "tables" | "figures";

export const SourceInspector: React.FC<SourceInspectorProps> = ({
  paper,
  highlightTarget,
}) => {
  const [tab, setTab] = useState<InspectorTab>(paper.has_pdf ? "pdf" : "sections");
  const [pdfPage, setPdfPage] = useState<number>(1);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    setTab(paper.has_pdf ? "pdf" : "sections");
    setPdfPage(1);
  }, [paper.paper_id, paper.has_pdf]);

  useEffect(() => {
    if (!highlightTarget) return;
    if (highlightTarget.kind === "pdf") {
      setTab("pdf");
      if (highlightTarget.page && highlightTarget.page > 0) {
        setPdfPage(highlightTarget.page);
      }
    } else if (highlightTarget.kind === "section") {
      setTab("sections");
    } else if (highlightTarget.kind === "equation") {
      setTab("equations");
    } else if (highlightTarget.kind === "table") {
      setTab("tables");
    } else if (highlightTarget.kind === "figure") {
      setTab("figures");
    }
  }, [highlightTarget]);

  const copyLatex = (id: string, latex: string) => {
    navigator.clipboard?.writeText(latex);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const tabs: Array<{ id: InspectorTab; label: string; count?: number; icon: React.ReactNode }> = [
    ...(paper.has_pdf
      ? [{ id: "pdf" as const, label: "PDF", icon: <FileText className="w-3.5 h-3.5" /> }]
      : []),
    {
      id: "sections",
      label: "Sections",
      count: paper.sections.length,
      icon: <BookOpen className="w-3.5 h-3.5" />,
    },
    {
      id: "equations",
      label: "Equations",
      count: paper.equations.length,
      icon: <Sigma className="w-3.5 h-3.5" />,
    },
    {
      id: "tables",
      label: "Tables",
      count: paper.tables.length,
      icon: <TableIcon className="w-3.5 h-3.5" />,
    },
    {
      id: "figures",
      label: "Figures",
      count: paper.figures.length,
      icon: <ImageIcon className="w-3.5 h-3.5" />,
    },
  ];

  const isMatchedRef = (candidate: string, ref: string | undefined) => {
    if (!ref) return false;
    const c = candidate.toLowerCase();
    const r = ref.toLowerCase();
    return c.includes(r) || r.includes(c);
  };

  return (
    <section className="flex flex-col h-full bg-surface border border-border rounded-lg overflow-hidden">
      {/* Header Metadata */}
      <div className="px-4 py-3 border-b border-border bg-canvas/60">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <h2 className="text-sm font-semibold text-ink truncate" title={paper.title}>
              {paper.title}
            </h2>
            {paper.authors_or_header && (
              <p className="text-[11px] text-muted truncate mt-0.5">{paper.authors_or_header}</p>
            )}
          </div>
          <span className="shrink-0 font-mono text-[10px] px-2 py-0.5 rounded border border-border bg-surface text-accent">
            {paper.source_type === "arxiv_latex"
              ? "arXiv LaTeX"
              : paper.arxiv_id
              ? `arXiv:${paper.arxiv_id}`
              : "PDF"}
          </span>
        </div>

        <div className="mt-2 flex flex-wrap items-center gap-3 font-mono text-[11px] text-muted">
          <span>{paper.page_count} pages</span>
          <span>·</span>
          <span>~{paper.total_tokens_cleaned.toLocaleString()} tokens</span>
          {paper.reference_tokens_saved > 0 && (
            <>
              <span>·</span>
              <span className="text-accent">-{paper.reference_tokens_saved.toLocaleString()} refs stripped</span>
            </>
          )}
        </div>
      </div>

      {/* Sub-navigation Tabs */}
      <div className="px-3 pt-2 border-b border-border flex items-center gap-1 overflow-x-auto bg-canvas/30">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-2 text-xs font-medium border-b-2 whitespace-nowrap transition-colors cursor-pointer ${
              tab === t.id
                ? "border-accent text-accent"
                : "border-transparent text-muted hover:text-ink"
            }`}
          >
            {t.icon}
            <span>{t.label}</span>
            {typeof t.count === "number" && (
              <span className="font-mono text-[10px] px-1 rounded bg-surface-2 text-muted">
                {t.count}
              </span>
            )}
          </button>
        ))}
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-3">
        {tab === "pdf" && paper.has_pdf && (
          <div className="h-full flex flex-col gap-2">
            <iframe
              key={`${paper.paper_id}-${pdfPage}`}
              src={`/api/papers/${paper.paper_id}/pdf#page=${pdfPage}`}
              title="Paper PDF viewer"
              className="w-full h-full min-h-[420px] rounded border border-border bg-canvas"
            />
          </div>
        )}

        {tab === "sections" && (
          <div className="space-y-3">
            {paper.sections.map((sec) => {
              const highlighted =
                highlightTarget?.kind === "section" &&
                (isMatchedRef(sec.name, highlightTarget.ref) ||
                  isMatchedRef(sec.content.slice(0, 240), highlightTarget.ref));
              return (
                <div
                  key={sec.name}
                  className={`p-3 rounded-md border transition-colors ${
                    highlighted
                      ? "border-accent bg-primary/10"
                      : "border-border bg-canvas/60"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <span className="text-xs font-semibold text-accent">{sec.name}</span>
                    <span className="font-mono text-[10px] text-muted">
                      ~{sec.tokens.toLocaleString()} tok
                    </span>
                  </div>
                  <pre className="whitespace-pre-wrap font-sans text-xs text-ink/90 leading-relaxed max-h-60 overflow-y-auto">
                    {sec.content}
                  </pre>
                </div>
              );
            })}
          </div>
        )}

        {tab === "equations" && (
          <div className="space-y-2.5">
            {paper.equations.length === 0 && (
              <p className="text-xs text-muted p-4 text-center">
                No display equations isolated automatically. Try ingesting via arXiv ID for lossless LaTeX source.
              </p>
            )}
            {paper.equations.map((eq) => {
              const highlighted =
                highlightTarget?.kind === "equation" &&
                (isMatchedRef(eq.label, highlightTarget.ref) ||
                  isMatchedRef(eq.eq_id, highlightTarget.ref));
              let html = eq.latex;
              try {
                html = katex.renderToString(eq.latex, {
                  displayMode: true,
                  throwOnError: false,
                  strict: false,
                });
              } catch {
                // fallback raw
              }
              return (
                <div
                  key={eq.eq_id}
                  className={`p-3 rounded-md border ${
                    highlighted ? "border-accent bg-primary/10" : "border-border bg-canvas/70"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <div className="flex items-center gap-2 font-mono text-[11px]">
                      <span className="text-accent font-semibold">Eq. ({eq.label})</span>
                      {eq.section && <span className="text-muted">· {eq.section}</span>}
                      {eq.page_number > 0 && (
                        <button
                          type="button"
                          onClick={() => {
                            if (paper.has_pdf) {
                              setPdfPage(eq.page_number);
                              setTab("pdf");
                            }
                          }}
                          className="text-muted hover:text-accent cursor-pointer"
                        >
                          p.{eq.page_number}
                        </button>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => copyLatex(eq.eq_id, eq.latex)}
                      className="inline-flex items-center gap-1 text-[11px] text-muted hover:text-ink cursor-pointer"
                    >
                      {copiedId === eq.eq_id ? (
                        <Check className="w-3 h-3 text-accent" />
                      ) : (
                        <Copy className="w-3 h-3" />
                      )}
                      <span>LaTeX</span>
                    </button>
                  </div>
                  <div
                    className="overflow-x-auto py-1 text-sm"
                    dangerouslySetInnerHTML={{ __html: html }}
                  />
                </div>
              );
            })}
          </div>
        )}

        {tab === "tables" && (
          <div className="space-y-3">
            {paper.tables.length === 0 && (
              <p className="text-xs text-muted p-4 text-center">
                No structured benchmark tables detected in this PDF.
              </p>
            )}
            {paper.tables.map((tbl) => {
              const highlighted =
                highlightTarget?.kind === "table" &&
                (isMatchedRef(tbl.table_id, highlightTarget.ref) ||
                  isMatchedRef(tbl.caption, highlightTarget.ref));
              return (
                <div
                  key={tbl.table_id}
                  className={`p-3 rounded-md border ${
                    highlighted ? "border-accent bg-primary/10" : "border-border bg-canvas/70"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <span className="text-xs font-semibold text-accent">
                      {tbl.table_id} · {tbl.caption}
                    </span>
                    {tbl.page_number > 0 && (
                      <button
                        type="button"
                        onClick={() => {
                          if (paper.has_pdf) {
                            setPdfPage(tbl.page_number);
                            setTab("pdf");
                          }
                        }}
                        className="font-mono text-[10px] px-1.5 py-0.5 rounded border border-border text-muted hover:text-accent cursor-pointer"
                      >
                        Page {tbl.page_number}
                      </button>
                    )}
                  </div>
                  <pre className="whitespace-pre-wrap font-mono text-[11px] text-ink/90 overflow-x-auto">
                    {tbl.markdown}
                  </pre>
                </div>
              );
            })}
          </div>
        )}

        {tab === "figures" && (
          <div className="space-y-3">
            {paper.figures.length === 0 && (
              <p className="text-xs text-muted p-4 text-center">
                No raster figures extracted (vector-only diagrams appear directly in the PDF tab).
              </p>
            )}
            {paper.figures.map((fig) => {
              const highlighted =
                highlightTarget?.kind === "figure" &&
                (isMatchedRef(fig.figure_id, highlightTarget.ref) ||
                  isMatchedRef(fig.caption, highlightTarget.ref));
              return (
                <div
                  key={fig.figure_id}
                  className={`p-3 rounded-md border ${
                    highlighted ? "border-accent bg-primary/10" : "border-border bg-canvas/70"
                  }`}
                >
                  <div className="flex items-center justify-between text-xs mb-2">
                    <span className="font-semibold text-accent">{fig.figure_id}</span>
                    <span className="font-mono text-[10px] text-muted">
                      Page {fig.page_number} · {fig.width}x{fig.height}
                    </span>
                  </div>
                  {fig.image_b64 && (
                    <img
                      src={fig.image_b64}
                      alt={fig.caption}
                      className="max-h-64 w-auto mx-auto rounded border border-border bg-white"
                    />
                  )}
                  <p className="text-[11px] text-muted mt-2">{fig.caption}</p>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
};
