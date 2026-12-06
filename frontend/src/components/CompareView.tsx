import React, { useState } from "react";
import { GitCompare, Loader2 } from "lucide-react";
import { api } from "../api";
import type { LLMConfigPayload, PaperSummary } from "../types";
import { MarkdownMath } from "./MarkdownMath";

interface CompareViewProps {
  papers: PaperSummary[];
  activePaperId: string;
  llmConfig: LLMConfigPayload;
}

export const CompareView: React.FC<CompareViewProps> = ({
  papers,
  activePaperId,
  llmConfig,
}) => {
  const [selectedIds, setSelectedIds] = useState<string[]>([activePaperId]);
  const [output, setOutput] = useState("");
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const toggleId = (id: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 4) return prev;
      return [...prev, id];
    });
  };

  const runCompare = async () => {
    if (selectedIds.length < 2) return;
    setRunning(true);
    setOutput("");
    setErrorMsg("");
    try {
      await api.streamCompare(selectedIds, llmConfig, (ev, data) => {
        if (ev === "token") {
          setOutput((prev) => prev + String(data.text || ""));
        } else if (ev === "error") {
          setErrorMsg(String(data.message || "Comparison error"));
        }
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="flex flex-col h-full p-4 space-y-4 overflow-y-auto">
      <div className="p-3.5 rounded-lg border border-border bg-canvas/60 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-semibold text-ink">Multi-Paper Diff Mode (2-4 Papers)</h3>
            <p className="text-[11px] text-muted">
              Select 2 to 4 ingested papers to compare mechanism deltas, complexity bounds, and shared benchmarks.
            </p>
          </div>
          <button
            type="button"
            disabled={running || selectedIds.length < 2}
            onClick={runCompare}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-primary hover:bg-primary/90 disabled:opacity-50 text-on-primary text-xs font-medium cursor-pointer"
          >
            {running ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <GitCompare className="w-3.5 h-3.5" />
            )}
            <span>Compare ({selectedIds.length})</span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-h-40 overflow-y-auto">
          {papers.map((p) => {
            const checked = selectedIds.includes(p.paper_id);
            return (
              <label
                key={p.paper_id}
                className={`flex items-center gap-2 p-2 rounded border text-xs cursor-pointer ${
                  checked
                    ? "border-accent bg-primary/10 text-ink"
                    : "border-border bg-surface text-muted hover:text-ink"
                }`}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => toggleId(p.paper_id)}
                  className="accent-primary"
                />
                <span className="truncate">{p.title}</span>
              </label>
            );
          })}
        </div>
      </div>

      {errorMsg && (
        <div className="p-3 rounded border border-danger/50 bg-danger/10 text-xs text-danger">
          {errorMsg}
        </div>
      )}

      {output ? (
        <MarkdownMath content={output} />
      ) : (
        <div className="p-6 text-center text-xs text-muted border border-dashed border-border rounded-lg">
          {papers.length < 2
            ? "Ingest at least 2 papers to run a side-by-side comparative diff."
            : "Select 2-4 papers above and click Compare."}
        </div>
      )}
    </div>
  );
};
