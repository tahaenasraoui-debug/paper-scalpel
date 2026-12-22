import React, { useState } from "react";
import {
  BarChart3,
  Brain,
  CheckCircle2,
  CircleDashed,
  Download,
  Loader2,
  Play,
  Rocket,
  ShieldAlert,
} from "lucide-react";
import { api } from "../api";
import type {
  AnalysisModuleId,
  HighlightTarget,
  LLMConfigPayload,
  ModuleAnalysisRecord,
  PaperDetail,
  VerificationReport,
} from "../types";
import { BenchmarkCharts } from "./BenchmarkCharts";
import { MarkdownMath } from "./MarkdownMath";

const VERDICT_TEXT: Record<VerificationReport["verdict"], string> = {
  nothing_to_check: "No citations to check",
  missing_references: "Some cited sources do not exist in this paper",
  needs_review: "Some items were not found and need checking",
  all_found: "All references and numbers found",
};

const VerdictIcon: React.FC<{ verdict: VerificationReport["verdict"]; className: string }> = ({
  verdict,
  className,
}) => {
  const label = VERDICT_TEXT[verdict];
  if (verdict === "all_found")
    return <CheckCircle2 aria-label={label} className={`${className} text-accent`} />;
  if (verdict === "nothing_to_check")
    return <CircleDashed aria-label={label} className={`${className} text-muted`} />;
  return (
    <ShieldAlert
      aria-label={label}
      className={`${className} ${verdict === "missing_references" ? "text-danger" : "text-warn"}`}
    />
  );
};

interface TeardownWorkspaceProps {
  paper: PaperDetail;
  llmConfig: LLMConfigPayload;
  onPaperUpdated: () => Promise<void>;
  onCitationClick: (target: HighlightTarget) => void;
}

const MODULES: Array<{ id: AnalysisModuleId; short: string; title: string }> = [
  { id: "executive_summary", short: "1. Executive Delta", title: "Executive Summary & Core Delta" },
  { id: "topics_and_math", short: "2. Taxonomy & Math", title: "Important Topics, Taxonomy & Math Formulation" },
  { id: "benchmarks_and_ablations", short: "3. Benchmarks", title: "Benchmarks, Ablations & Quantitative Teardown" },
  { id: "bottlenecks_and_critique", short: "4. Critique", title: "Bottlenecks, Failure Modes & Architectural Critique" },
];

export const TeardownWorkspace: React.FC<TeardownWorkspaceProps> = ({
  paper,
  llmConfig,
  onPaperUpdated,
  onCitationClick,
}) => {
  const [activeMod, setActiveMod] = useState<AnalysisModuleId>("executive_summary");
  const [showCharts, setShowCharts] = useState(false);
  const [hierarchicalMap, setHierarchicalMap] = useState(false);
  const [streamingState, setStreamingState] = useState<
    Partial<Record<AnalysisModuleId, ModuleAnalysisRecord>>
  >({});
  const [runningMods, setRunningMods] = useState<Set<AnalysisModuleId>>(new Set());
  const [errorMsg, setErrorMsg] = useState("");

  const getModuleData = (mod: AnalysisModuleId): ModuleAnalysisRecord | undefined =>
    streamingState[mod] ?? paper.analyses[mod];

  const handleRunSingle = async (mod: AnalysisModuleId) => {
    setErrorMsg("");
    setRunningMods((prev) => new Set(prev).add(mod));
    setStreamingState((prev) => ({
      ...prev,
      [mod]: { content: "", reasoning: "", telemetry: {} },
    }));

    try {
      await api.streamModule(paper.paper_id, mod, llmConfig, hierarchicalMap, (event, data) => {
        if (event === "telemetry") {
          setStreamingState((prev) => ({
            ...prev,
            [mod]: { ...(prev[mod] || { content: "" }), telemetry: data },
          }));
        } else if (event === "token") {
          const piece = String(data.text || "");
          setStreamingState((prev) => {
            const cur = prev[mod] || { content: "" };
            return { ...prev, [mod]: { ...cur, content: cur.content + piece } };
          });
        } else if (event === "reasoning") {
          setStreamingState((prev) => {
            const cur = prev[mod] || { content: "" };
            return { ...prev, [mod]: { ...cur, reasoning: String(data.text || "") } };
          });
        } else if (event === "verification") {
          setStreamingState((prev) => {
            const cur = prev[mod] || { content: "" };
            return {
              ...prev,
              [mod]: { ...cur, verification: data.verification as VerificationReport },
            };
          });
        } else if (event === "error") {
          setErrorMsg(String(data.message || "Analysis error"));
        }
      });
      await onPaperUpdated();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningMods((prev) => {
        const next = new Set(prev);
        next.delete(mod);
        return next;
      });
    }
  };

  const handleRunAllParallel = async () => {
    setErrorMsg("");
    const allIds = MODULES.map((m) => m.id);
    setRunningMods(new Set(allIds));
    const init: Partial<Record<AnalysisModuleId, ModuleAnalysisRecord>> = {};
    for (const m of allIds) {
      init[m] = { content: "", reasoning: "", telemetry: {} };
    }
    setStreamingState(init);

    try {
      await api.streamAllModules(paper.paper_id, llmConfig, hierarchicalMap, (event, data) => {
        const mod = data.module as AnalysisModuleId | undefined;
        if (!mod) return;
        if (event === "telemetry") {
          setStreamingState((prev) => ({
            ...prev,
            [mod]: { ...(prev[mod] || { content: "" }), telemetry: data },
          }));
        } else if (event === "token") {
          const piece = String(data.text || "");
          setStreamingState((prev) => {
            const cur = prev[mod] || { content: "" };
            return { ...prev, [mod]: { ...cur, content: cur.content + piece } };
          });
        } else if (event === "reasoning") {
          setStreamingState((prev) => {
            const cur = prev[mod] || { content: "" };
            return { ...prev, [mod]: { ...cur, reasoning: String(data.text || "") } };
          });
        } else if (event === "verification") {
          setStreamingState((prev) => {
            const cur = prev[mod] || { content: "" };
            return {
              ...prev,
              [mod]: { ...cur, verification: data.verification as VerificationReport },
            };
          });
        } else if (event === "module_done") {
          setRunningMods((prev) => {
            const next = new Set(prev);
            next.delete(mod);
            return next;
          });
        } else if (event === "error") {
          setErrorMsg((prev) => (prev ? `${prev} | ${data.message}` : String(data.message)));
        }
      });
      await onPaperUpdated();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningMods(new Set());
    }
  };

  const currentRecord = getModuleData(activeMod);
  const hasAnyResult = MODULES.some((m) => Boolean(getModuleData(m.id)?.content));
  const isRunningAny = runningMods.size > 0;
  const activeMeta = MODULES.find((m) => m.id === activeMod)!;

  return (
    <div className="flex flex-col h-full">
      {/* Top Action Strip */}
      <div className="px-4 py-2.5 border-b border-border bg-canvas/50 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={isRunningAny}
            onClick={handleRunAllParallel}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-primary hover:bg-primary/90 disabled:opacity-50 text-on-primary text-xs font-medium cursor-pointer"
          >
            {isRunningAny ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Rocket className="w-3.5 h-3.5" />
            )}
            <span>Run All 4 Modules (Parallel)</span>
          </button>

          <button
            type="button"
            onClick={() => setShowCharts((s) => !s)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border text-xs transition-colors cursor-pointer ${
              showCharts
                ? "border-accent bg-primary/15 text-accent"
                : "border-border bg-surface text-muted hover:text-ink"
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span>Charts ({paper.benchmarks.length})</span>
          </button>

          <label className="hidden xl:inline-flex items-center gap-1.5 text-[11px] text-muted cursor-pointer ml-1">
            <input
              type="checkbox"
              checked={hierarchicalMap}
              onChange={(e) => setHierarchicalMap(e.target.checked)}
              className="accent-primary"
            />
            <span>Map-Reduce Condense</span>
          </label>
        </div>

        <div className="flex items-center gap-1.5">
          <a
            href={`/api/papers/${paper.paper_id}/export/md`}
            className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-border bg-surface text-xs text-ink hover:border-accent/60 ${
              !hasAnyResult ? "opacity-50 pointer-events-none" : ""
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            <span>.md</span>
          </a>
          <a
            href={`/api/papers/${paper.paper_id}/export/json`}
            className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-border bg-surface text-xs text-ink hover:border-accent/60 ${
              !hasAnyResult ? "opacity-50 pointer-events-none" : ""
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            <span>.json</span>
          </a>
        </div>
      </div>

      {/* Module Selector Tabs */}
      <div className="px-4 pt-2 border-b border-border flex items-center gap-1 overflow-x-auto bg-canvas/20">
        {MODULES.map((mod) => {
          const rec = getModuleData(mod.id);
          const running = runningMods.has(mod.id);
          const active = activeMod === mod.id && !showCharts;
          return (
            <button
              key={mod.id}
              type="button"
              onClick={() => {
                setActiveMod(mod.id);
                setShowCharts(false);
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium border-b-2 whitespace-nowrap transition-colors cursor-pointer ${
                active
                  ? "border-accent text-accent"
                  : "border-transparent text-muted hover:text-ink"
              }`}
            >
              {running && <Loader2 className="w-3 h-3 animate-spin text-accent" />}
              <span>{mod.short}</span>
              {rec?.verification && (
                <VerdictIcon verdict={rec.verification.verdict} className="w-3 h-3" />
              )}
            </button>
          );
        })}
      </div>

      {/* Main Content */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {errorMsg && (
          <div className="p-3 rounded-md border border-danger/50 bg-danger/10 text-xs text-danger">
            {errorMsg}
          </div>
        )}

        {showCharts ? (
          <BenchmarkCharts charts={paper.benchmarks} />
        ) : (
          <>
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-ink">{activeMeta.title}</h3>
              <button
                type="button"
                disabled={runningMods.has(activeMod)}
                onClick={() => handleRunSingle(activeMod)}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-md border border-border bg-canvas hover:border-accent text-xs text-ink disabled:opacity-50 cursor-pointer"
              >
                {runningMods.has(activeMod) ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-accent" />
                ) : (
                  <Play className="w-3.5 h-3.5 text-accent" />
                )}
                <span>Run Module</span>
              </button>
            </div>

            {currentRecord?.telemetry && Object.keys(currentRecord.telemetry).length > 0 && (
              <div className="px-3 py-1.5 rounded bg-canvas border border-border font-mono text-[11px] text-muted flex flex-wrap gap-3">
                <span>Model: {String(currentRecord.telemetry.model || llmConfig.model_name)}</span>
                <span>·</span>
                <span>Strategy: {String(currentRecord.telemetry.strategy || "Auto")}</span>
                {typeof currentRecord.telemetry.context_tokens === "number" && (
                  <>
                    <span>·</span>
                    <span>~{currentRecord.telemetry.context_tokens.toLocaleString()} input tok</span>
                  </>
                )}
              </div>
            )}

            {currentRecord?.verification && (
              <div className="px-3 py-2 rounded-md border border-border bg-canvas/80 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <VerdictIcon
                    verdict={currentRecord.verification.verdict}
                    className="w-4 h-4 shrink-0"
                  />
                  <span className="font-medium text-ink">
                    {VERDICT_TEXT[currentRecord.verification.verdict]}
                  </span>
                  {currentRecord.verification.references_total > 0 && (
                    <span className="font-mono text-[11px] text-muted">
                      {currentRecord.verification.references_found}/
                      {currentRecord.verification.references_total} references exist
                      {currentRecord.verification.numbers_total > 0 &&
                        ` · ${currentRecord.verification.numbers_found}/${currentRecord.verification.numbers_total} numbers found in the cited source`}
                    </span>
                  )}
                </div>
                <span className="font-mono text-[11px] text-muted">
                  Missing-data flags: {currentRecord.verification.missing_data_disclosures}
                </span>
              </div>
            )}

            {currentRecord?.reasoning && (
              <details className="rounded-md border border-border bg-canvas/50 p-3">
                <summary className="text-xs font-medium text-muted cursor-pointer flex items-center gap-1.5">
                  <Brain className="w-3.5 h-3.5 text-accent" />
                  <span>Model Reasoning Trace</span>
                </summary>
                <pre className="mt-2 whitespace-pre-wrap font-mono text-[11px] text-muted max-h-60 overflow-y-auto">
                  {currentRecord.reasoning}
                </pre>
              </details>
            )}

            {currentRecord?.content ? (
              <MarkdownMath
                content={currentRecord.content}
                verification={currentRecord.verification}
                onCitationClick={onCitationClick}
              />
            ) : (
              <div className="p-8 rounded-lg border border-dashed border-border text-center space-y-2 bg-canvas/30">
                <p className="text-xs text-muted">
                  Click <strong className="text-ink">Run Module</strong> or{" "}
                  <strong className="text-ink">Run All 4 Modules</strong> above to stream a
                  citation-audited technical teardown.
                </p>
                <p className="text-[11px] text-muted">
                  Click any bracketed citation badge like{" "}
                  <span className="font-mono text-accent">[Sec. 3.2]</span> or{" "}
                  <span className="font-mono text-accent">[Table 1]</span> to highlight the
                  source artifact on the left.
                </p>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
};
