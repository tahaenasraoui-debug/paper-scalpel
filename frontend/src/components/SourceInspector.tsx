import React, { useEffect, useState } from "react";
import { latexHtml } from "../latex";
import { MarkdownMath } from "./MarkdownMath";
import { PageStack } from "./PageStack";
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
  const [pageTarget, setPageTarget] = useState<HighlightTarget | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    setTab(paper.has_pdf ? "pdf" : "sections");
    setPageTarget(null);
  }, [paper.paper_id, paper.has_pdf]);

  useEffect(() => {
    if (!highlightTarget) return;
    if (paper.has_pdf) {
      setPageTarget(highlightTarget);
      setTab("pdf");
    } else if (highlightTarget.kind === "section") {
      setTab("sections");
    } else if (highlightTarget.kind === "equation") {
      setTab("equations");
    } else if (highlightTarget.kind === "table") {
      setTab("tables");
    } else if (highlightTarget.kind === "figure") {
      setTab("figures");
    }
  }, [highlightTarget, paper.has_pdf]);

  const copyLatex = (id: string, latex: string) => {
    navigator.clipboard?.writeText(latex);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const tabs: Array<{ id: InspectorTab; label: string; count?: number; }> = [
    ...(paper.has_pdf
      ? [{ id: "pdf" as const, label: "Pages" }]
      : []),
    {
      id: "sections",
      label: "Text",
      count: paper.sections.length,
    },
    {
      id: "equations",
      label: "Equations",
      count: paper.equations.length,
    },
    {
      id: "tables",
      label: "Tables",
      count: paper.tables.length,
    },
    ...(paper.figures.length > 0
      ? [{ id: "figures" as const, label: "Figures", count: paper.figures.length }]
      : []),
  ];

  const sheet = "bg-surface px-6 py-5 shadow-[0_1px_2px_rgb(0_0_0/.18)]";
  const pageLink = (page: number) =>
    page > 0 &&
    paper.has_pdf && (
      <button
        type="button"
        onClick={() => {
          setPageTarget({ kind: "pdf", ref: "", page });
          setTab("pdf");
        }}
        className="mark whitespace-nowrap"
      >
        Page {page}
      </button>
    );
  const withoutOwnTitle = (sec: { name: string; content: string }) => {
    const [first, ...rest] = sec.content.trimStart().split("\n");
    return first.replace(/^#+\s*/, "").trim() === sec.name ? rest.join("\n") : sec.content;
  };
  // Without a PDF there are no pages to jump to, so a cited section is opened here instead.
  const sectionIsOpen = (sec: { name: string; content: string }) => {
    if (highlightTarget?.kind !== "section") return sec.name === "Abstract";
    const ref = highlightTarget.ref.toLowerCase();
    const numbered = new RegExp(`^#+\\s*${ref.replace(/[^a-z0-9.]/g, "").replace(/\./g, "\\.")}[.\\s]`, "im");
    return sec.name.toLowerCase().includes(ref) || numbered.test(sec.content);
  };

  return (
    <section className="flex flex-col h-full overflow-hidden">
      {/* Sub-navigation Tabs */}
      <div className="px-3 pt-2 border-b border-border flex items-center gap-1 overflow-x-auto bg-canvas/30">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-2 text-sm font-medium border-b-2 whitespace-nowrap transition-colors cursor-pointer ${
              tab === t.id
                ? "border-accent text-accent"
                : "border-transparent text-muted hover:text-ink"
            }`}
          >
            <span>{t.label}</span>
            {typeof t.count === "number" && (
              <span className="text-sm tabular-nums text-muted">
                {t.count}
              </span>
            )}
          </button>
        ))}
      </div>

      {/* Content */}
      <div className={`flex-1 min-h-0 ${tab === "pdf" ? "" : "overflow-y-auto p-5 space-y-4"}`}>
        {tab === "pdf" && paper.has_pdf && (
          <PageStack paperId={paper.paper_id} target={pageTarget} />
        )}

        {tab === "sections" &&
          paper.sections.map((sec) => (
            <details key={sec.name} open={sectionIsOpen(sec)} className={sheet}>
              <summary className="cursor-pointer text-lg font-semibold">{sec.name}</summary>
              <MarkdownMath content={withoutOwnTitle(sec)} />
            </details>
          ))}

        {tab === "equations" && (
          <>
            {paper.equations.length === 0 && (
              <p className="text-muted">
                No equations could be read from this PDF. Adding the paper by its arXiv ID usually finds them.
              </p>
            )}
            {paper.equations.map((eq) => (
              <div key={eq.eq_id} className={sheet}>
                <div className="flex items-baseline gap-4">
                  <h3 className="font-semibold">{eq.label ? `Equation ${eq.label}` : "Unnumbered equation"}</h3>
                  {pageLink(eq.page_number)}
                  <button
                    type="button"
                    onClick={() => copyLatex(eq.eq_id, eq.latex)}
                    className="ml-auto text-primary hover:underline underline-offset-4"
                  >
                    {copiedId === eq.eq_id ? "Copied" : "Copy LaTeX"}
                  </button>
                </div>
                <div
                  className="mt-2 overflow-x-auto text-lg"
                  dangerouslySetInnerHTML={{ __html: latexHtml(eq.latex) }}
                />
              </div>
            ))}
          </>
        )}

        {tab === "tables" && (
          <>
            {paper.tables.length === 0 && <p className="text-muted">No tables could be read from this PDF.</p>}
            {paper.tables.length > 0 && (
              <p className="text-muted">As read from the PDF. Columns can come out mixed up, so trust the page.</p>
            )}
            {paper.tables.map((tbl) => (
              <div key={tbl.table_id} className={sheet}>
                <p>
                  {tbl.caption} {pageLink(tbl.page_number)}
                </p>
                <MarkdownMath content={tbl.markdown.replace(/<br\s*\/?>/gi, " ")} />
              </div>
            ))}
          </>
        )}

        {tab === "figures" &&
          paper.figures.map((fig) => (
            <figure key={fig.figure_id} className={sheet}>
              {fig.image_b64 && <img src={fig.image_b64} alt="" className="max-w-full max-h-[28rem] mx-auto bg-white" />}
              <figcaption className="mt-3">
                {fig.caption} {pageLink(fig.page_number)}
              </figcaption>
            </figure>
          ))}
      </div>
    </section>
  );
};
