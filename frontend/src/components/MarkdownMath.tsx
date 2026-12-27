import React from "react";
import { latexHtml } from "../latex";
import type { HighlightTarget, VerificationReport } from "../types";

interface MarkdownMathProps {
  content: string;
  verification?: VerificationReport;
  onCitationClick?: (target: HighlightTarget) => void;
}

export function citationTarget(rawCitation: string): HighlightTarget | null {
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
  const problems = (verification?.items ?? []).filter((item) => item.status !== "found");

  /** What is wrong with the citation at `at`, judged only by its own sentence or table row. */
  const problemsAt = (citation: string, context: string, at: number | null) =>
    problems.filter((item) => {
      if (item.kind !== "number") {
        const ref = item.citation.toLowerCase();
        return item.group === citation || citation.toLowerCase().split(/\s*[,;]\s*/).includes(ref);
      }
      if (item.group !== citation) return false;
      if (!item.claim) return true;
      const start = context.indexOf(item.claim);
      return start >= 0 && (at === null || (at >= start && at < start + item.claim.length));
    });

  const unsourced = verification?.unsourced ?? [];

  /** Plain text, with a dotted line under numbers whose sentence or row has no citation. */
  const plainText = (text: string, at: number, context: string, isRow: boolean, key: string): React.ReactNode => {
    const here = unsourced.filter((item) => {
      const start = context.indexOf(item.claim ?? "\0");
      return start >= 0 && (isRow || (at + text.length > start && at < start + item.claim!.length));
    });
    if (here.length === 0) return text;
    const numbers = [...new Set(here.map((i) => i.citation))].sort((a, b) => b.length - a.length);
    const re = new RegExp(`(?<![\\w.,-])(${numbers.map((n) => n.replace(/\./g, "\\.")).join("|")})(?![\\d]|[.,]\\d)`);
    return text.split(re).map((part, i) =>
      i % 2 ? (
        <span key={`${key}-${i}`} className="mark-unsourced" title="No citation given, so this was not checked">
          {part}
        </span>
      ) : (
        part
      )
    );
  };

  const renderInline = (text: string, keyPrefix: string, tableRow?: string): React.ReactNode[] => {
    const plain = (part: string, at: number) =>
      plainText(part, at, tableRow ?? text, tableRow !== undefined, `${keyPrefix}-pt-${at}`);
    // Tokenize display/inline math ($...$), bold (**...**), code (`...`), and bracket citations ([...])
    const tokenRe =
      /(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$|`[^`\n]+`|\*\*[^*\n]+?\*\*|\[[^\]\n]{2,70}\])/g;
    const out: React.ReactNode[] = [];
    let last = 0;
    let idx = 0;

    for (const m of text.matchAll(tokenRe)) {
      const mIdx = m.index ?? 0;
      if (mIdx > last) {
        out.push(plain(text.slice(last, mIdx), last));
      }
      const tok = m[0];
      if (tok.startsWith("$$") && tok.endsWith("$$")) {
        const html = latexHtml(tok.slice(2, -2), true);
        out.push(
          <span
            key={`${keyPrefix}-dm-${idx}`}
            className="block my-2 overflow-x-auto py-1"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      } else if (tok.startsWith("$") && tok.endsWith("$")) {
        const html = latexHtml(tok.slice(1, -1), false);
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
            className="px-1 rounded bg-surface-2 font-mono text-[0.85em]"
          >
            {tok.slice(1, -1)}
          </code>
        );
      } else if (tok.startsWith("**") && tok.endsWith("**")) {
        out.push(
          <strong key={`${keyPrefix}-bd-${idx}`} className="font-semibold text-ink">
            {plain(tok.slice(2, -2), mIdx + 2)}
          </strong>
        );
      } else if (tok.startsWith("[") && tok.endsWith("]")) {
        const inner = tok.slice(1, -1);
        const target = citationTarget(inner);
        if (target && !onCitationClick) {
          out.push(<span key={`${keyPrefix}-cit-${idx}`}>{tok}</span>);
        } else if (target) {
          const wrong = problemsAt(inner, tableRow ?? text, tableRow === undefined ? mIdx : null);
          const mark = wrong.some((i) => i.status === "missing") ? "mark-missing" : wrong.length ? "mark-check" : "";
          out.push(
            <button
              key={`${keyPrefix}-cit-${idx}`}
              type="button"
              onClick={() => onCitationClick?.(target)}
              title={wrong.length ? wrong.map((i) => i.reason).join("\n") : "Show in the paper"}
              className={`mark ${mark}`}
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
      out.push(plain(text.slice(last), last));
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
          {lang && <div className="text-sm text-muted mb-1">{lang}</div>}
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
          className="my-4 overflow-x-auto"
          dangerouslySetInnerHTML={{ __html: latexHtml(mathBody, true) }}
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
      const rawRows = tblLines.slice(2);
      const dataRows = rawRows.map(parseRow);
      blocks.push(
        <div key={`tbl-${i}`} className="my-5 overflow-x-auto">
          <table className="w-full text-left border-collapse font-sans text-[15px]">
            <thead>
              <tr className="border-b-2 border-ink/70">
                {headers.map((h, hIdx) => (
                  <th key={hIdx} className="px-2.5 first:pl-0 py-2 font-semibold text-ink align-bottom">
                    {renderInline(h, `th-${i}-${hIdx}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-border/70">
              {dataRows.map((row, rIdx) => (
                <tr key={rIdx} >
                  {row.map((cell, cIdx) => (
                    <td key={cIdx} className="px-2.5 first:pl-0 py-2 text-ink/90 align-top">
                      {renderInline(cell, `td-${i}-${rIdx}-${cIdx}`, rawRows[rIdx])}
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
          ? "font-sans text-2xl font-semibold mt-8 mb-3"
          : lvl === 2
          ? "font-sans text-xl font-semibold mt-8 mb-2"
          : "font-sans text-[17px] font-semibold mt-7 mb-1.5";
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
          className={`my-3.5 pl-6 space-y-2 ${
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
      <p key={`p-${i}`} className="my-3.5">
        {renderInline(paraLines.join(" "), `p-${i}`)}
      </p>
    );
  }

  return <div className="font-serif text-[18px] leading-[1.6]">{blocks}</div>;
};
