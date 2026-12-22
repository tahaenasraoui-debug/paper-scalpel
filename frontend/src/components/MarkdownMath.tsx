import React from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { CheckStatus, HighlightTarget, VerificationReport } from "../types";

interface MarkdownMathProps {
  content: string;
  verification?: VerificationReport;
  onCitationClick?: (target: HighlightTarget) => void;
}

function renderLatexHtml(expr: string, displayMode: boolean): string {
  try {
    return katex.renderToString(expr.trim(), {
      displayMode,
      throwOnError: false,
      strict: false,
    });
  } catch {
    return expr;
  }
}

function parseCitationTarget(rawCitation: string): HighlightTarget | null {
  const txt = rawCitation.trim();
  const secM = txt.match(/Sec(?:tion)?\.?\s*([A-Za-z0-9.]+)/i);
  if (secM) return { kind: "section", ref: secM[1] };

  const eqM = txt.match(/Eq(?:uation)?\.?\s*\(?([A-Za-z0-9.]+)\)?/i);
  if (eqM) return { kind: "equation", ref: eqM[1] };

  const tblM = txt.match(/(?:Table|Tbl)\.?\s*([A-Za-z0-9.]+)/i);
  if (tblM) return { kind: "table", ref: tblM[1] };

  const figM = txt.match(/(?:Figure|Fig)\.?\s*([A-Za-z0-9.]+)/i);
  if (figM) return { kind: "figure", ref: figM[1] };

  const canon = txt.toLowerCase();
  if (
    ["abstract", "introduction", "methodology", "experiments", "limitations", "conclusion"].some(
      (s) => canon.includes(s)
    )
  ) {
    return { kind: "section", ref: txt };
  }
  return null;
}

export const MarkdownMath: React.FC<MarkdownMathProps> = ({
  content,
  verification,
  onCitationClick,
}) => {
  const statusMap = React.useMemo(() => {
    // Worst result per citation bracket, with the reasons to show on hover.
    const rank: Record<CheckStatus, number> = { found: 0, check: 1, missing: 2 };
    const m = new Map<string, { status: CheckStatus; reasons: string[] }>();
    const itemStatus = new Map<string, { status: CheckStatus; reason: string }>();
    for (const item of verification?.items ?? []) {
      if (item.kind !== "number") {
        itemStatus.set(item.citation.toLowerCase(), item);
      }
      const entry = m.get(item.group) ?? { status: "found" as CheckStatus, reasons: [] };
      if (rank[item.status] > rank[entry.status]) entry.status = item.status;
      if (item.status !== "found") entry.reasons.push(item.reason);
      m.set(item.group, entry);
    }
    return { groups: m, items: itemStatus };
  }, [verification]);

  const renderInline = (text: string, keyPrefix: string): React.ReactNode[] => {
    // Tokenize display/inline math ($...$), bold (**...**), code (`...`), and bracket citations ([...])
    const tokenRe =
      /(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$|`[^`\n]+`|\*\*[^*\n]+?\*\*|\[[^\]\n]{2,70}\])/g;
    const out: React.ReactNode[] = [];
    let last = 0;
    let idx = 0;

    for (const m of text.matchAll(tokenRe)) {
      const mIdx = m.index ?? 0;
      if (mIdx > last) {
        out.push(text.slice(last, mIdx));
      }
      const tok = m[0];
      if (tok.startsWith("$$") && tok.endsWith("$$")) {
        const html = renderLatexHtml(tok.slice(2, -2), true);
        out.push(
          <span
            key={`${keyPrefix}-dm-${idx}`}
            className="block my-2 overflow-x-auto py-1"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      } else if (tok.startsWith("$") && tok.endsWith("$")) {
        const html = renderLatexHtml(tok.slice(1, -1), false);
        out.push(
          <span
            key={`${keyPrefix}-im-${idx}`}
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      } else if (tok.startsWith("`") && tok.endsWith("`")) {
        out.push(
          <code
            key={`${keyPrefix}-cd-${idx}`}
            className="px-1.5 py-0.5 rounded bg-surface-2 border border-border font-mono text-[0.85em] text-accent"
          >
            {tok.slice(1, -1)}
          </code>
        );
      } else if (tok.startsWith("**") && tok.endsWith("**")) {
        out.push(
          <strong key={`${keyPrefix}-bd-${idx}`} className="font-semibold text-ink">
            {tok.slice(2, -2)}
          </strong>
        );
      } else if (tok.startsWith("[") && tok.endsWith("]")) {
        const inner = tok.slice(1, -1);
        const target = parseCitationTarget(inner);
        if (target) {
          // A reference repeated in a different bracket is only listed once, under the first.
          const single = statusMap.items.get(inner.toLowerCase());
          const result =
            statusMap.groups.get(inner) ??
            (single && { status: single.status, reasons: [single.reason] });
          const status = result?.status;
          const pillTone =
            status === "missing"
              ? "border-danger/60 bg-danger/10 text-danger hover:bg-danger/20"
              : status === "check"
                ? "border-warn/60 bg-warn/10 text-warn hover:bg-warn/20"
                : "border-accent/45 bg-primary/15 text-accent hover:bg-primary/25";
          out.push(
            <button
              key={`${keyPrefix}-cit-${idx}`}
              type="button"
              onClick={() => onCitationClick?.(target)}
              title={
                status === "missing" || status === "check"
                  ? result?.reasons.join("\n")
                  : "Jump to source"
              }
              className={`inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded border font-mono text-[11px] leading-tight transition-colors cursor-pointer ${pillTone}`}
            >
              {inner}
            </button>
          );
        } else {
          out.push(tok);
        }
      } else {
        out.push(tok);
      }
      last = mIdx + tok.length;
      idx += 1;
    }

    if (last < text.length) {
      out.push(text.slice(last));
    }
    return out;
  };

  // Block-level parser: code fences, display math $$...$$, tables, headings, lists, paragraphs
  const lines = (content || "").replace(/\r\n/g, "\n").split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim();
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      i += 1;
      blocks.push(
        <pre
          key={`pre-${i}`}
          className="my-3 p-3 rounded-md bg-canvas border border-border overflow-x-auto font-mono text-xs text-ink"
        >
          {lang && <div className="text-[10px] uppercase text-muted mb-1">{lang}</div>}
          <code>{codeLines.join("\n")}</code>
        </pre>
      );
      continue;
    }

    // Multi-line display math $$ ... $$
    if (trimmed.startsWith("$$")) {
      let mathBody = "";
      if (trimmed.endsWith("$$") && trimmed.length > 4) {
        mathBody = trimmed.slice(2, -2);
        i += 1;
      } else {
        const mLines: string[] = [trimmed.slice(2)];
        i += 1;
        while (i < lines.length && !lines[i].includes("$$")) {
          mLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) {
          const endLine = lines[i];
          const closeIdx = endLine.indexOf("$$");
          mLines.push(endLine.slice(0, closeIdx));
          i += 1;
        }
        mathBody = mLines.join("\n");
      }
      blocks.push(
        <div
          key={`math-${i}`}
          className="my-3 px-4 py-2.5 rounded-md bg-surface-2/80 border border-border overflow-x-auto"
          dangerouslySetInnerHTML={{ __html: renderLatexHtml(mathBody, true) }}
        />
      );
      continue;
    }

    // Markdown pipe table
    if (trimmed.startsWith("|") && i + 1 < lines.length && lines[i + 1].trim().startsWith("|")) {
      const tblLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        tblLines.push(lines[i].trim());
        i += 1;
      }
      const parseRow = (row: string) =>
        row
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => c.trim());
      const headers = parseRow(tblLines[0]);
      const dataRows = tblLines.slice(2).map(parseRow);
      blocks.push(
        <div key={`tbl-${i}`} className="my-3 overflow-x-auto rounded-md border border-border">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-surface-2 border-b border-border">
                {headers.map((h, hIdx) => (
                  <th key={hIdx} className="px-3 py-2 font-semibold text-ink whitespace-nowrap">
                    {renderInline(h, `th-${i}-${hIdx}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-border/70">
              {dataRows.map((row, rIdx) => (
                <tr key={rIdx} className="hover:bg-surface-2/40">
                  {row.map((cell, cIdx) => (
                    <td key={cIdx} className="px-3 py-2 text-ink/90 align-top">
                      {renderInline(cell, `td-${i}-${rIdx}-${cIdx}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Headings
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (headingMatch) {
      const lvl = headingMatch[1].length;
      const cls =
        lvl === 1
          ? "text-lg font-bold mt-4 mb-2 text-ink"
          : lvl === 2
          ? "text-base font-bold mt-4 mb-2 text-ink border-b border-border pb-1"
          : "text-sm font-semibold mt-3 mb-1.5 text-accent";
      blocks.push(
        <div key={`hd-${i}`} className={cls}>
          {renderInline(headingMatch[2], `h-${i}`)}
        </div>
      );
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^---+$/.test(trimmed)) {
      blocks.push(<hr key={`hr-${i}`} className="my-4 border-border" />);
      i += 1;
      continue;
    }

    // Bullet / ordered lists
    if (/^(?:[-*+]|\d+\.)\s+/.test(trimmed)) {
      const listItems: string[] = [];
      const isOrdered = /^\d+\.\s+/.test(trimmed);
      while (i < lines.length && /^(?:[-*+]|\d+\.)\s+/.test(lines[i].trim())) {
        listItems.push(lines[i].trim().replace(/^(?:[-*+]|\d+\.)\s+/, ""));
        i += 1;
      }
      const Tag = isOrdered ? "ol" : "ul";
      blocks.push(
        <Tag
          key={`list-${i}`}
          className={`my-2 pl-5 space-y-1.5 text-sm leading-relaxed ${
            isOrdered ? "list-decimal" : "list-disc"
          }`}
        >
          {listItems.map((item, liIdx) => (
            <li key={liIdx} className="text-ink/95">
              {renderInline(item, `li-${i}-${liIdx}`)}
            </li>
          ))}
        </Tag>
      );
      continue;
    }

    // Paragraph
    const paraLines: string[] = [line];
    i += 1;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith("#") &&
      !lines[i].trim().startsWith("|") &&
      !lines[i].trim().startsWith("```") &&
      !lines[i].trim().startsWith("$$") &&
      !/^(?:[-*+]|\d+\.)\s+/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    blocks.push(
      <p key={`p-${i}`} className="my-2 text-sm leading-relaxed text-ink/95">
        {renderInline(paraLines.join(" "), `p-${i}`)}
      </p>
    );
  }

  return <div className="space-y-1">{blocks}</div>;
};
