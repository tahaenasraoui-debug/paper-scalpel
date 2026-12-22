import React, { useState } from "react";
import { Loader2 } from "lucide-react";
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
import { MarkdownMath, citationTarget } from "./MarkdownMath";

const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

const problemCount = (v?: VerificationReport) => v?.items.filter((i) => i.status !== "found").length ?? 0;


const CitationCheck: React.FC<{ report: VerificationReport; onOpen: (t: HighlightTarget) => void }> = ({
  report,
  onOpen,
}) => {
  const unsourced = report.unsourced?.length ?? 0;
  const unsourcedLine = unsourced > 0 && (
    <p className="mt-1 text-muted">
      {plural(unsourced, "number has", "numbers have")} <span className="mark-unsourced">no citation</span>, so{" "}
      {unsourced === 1 ? "it wasn’t" : "they weren’t"} checked.
    </p>
  );
  if (report.references_total === 0)
    return (
      <div className="py-4">
        <p className="text-muted">
          The model cited no sections, tables or figures here, so nothing could be checked.
        </p>
        {unsourcedLine}
      </div>
    );
  const missing = report.items.filter((i) => i.status === "missing");
  const check = report.items.filter((i) => i.status === "check");
  return (
    <section aria-label="Citation check" className="py-5">
      <p className="text-lg font-semibold">
        {missing.length > 0
          ? `${plural(missing.length, "citation points", "citations point")} to something that isn’t in the paper`
          : check.length > 0
            ? `${plural(check.length, "item needs", "items need")} checking`
            : "Every citation checks out"}
      </p>
      <p className="mt-1 text-muted">
        {report.references_found} of {plural(report.references_total, "cited source")} exist
        {report.numbers_total > 0 &&
          `, and ${report.numbers_found} of ${plural(report.numbers_total, "number")} appear in the source cited for them`}
        .
      </p>
      {unsourcedLine}
      {missing.length + check.length > 0 && (
        <ul className="mt-4 space-y-2.5">
          {[...missing, ...check].map((item, i) => {
            const target = citationTarget(item.kind === "number" ? item.group : item.citation);
            return (
              <li key={i} className="flex gap-3 items-baseline">
                <button
                  type="button"
                  disabled={!target}
                  onClick={() => target && onOpen(target)}
                  className={`font-serif text-[17px] shrink-0 mark ${
                    item.status === "missing" ? "mark-missing" : "mark-check"
                  }`}
                >
                  {item.citation}
                </button>
                <span className="text-muted">{item.reason}</span>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
};

interface TeardownWorkspaceProps {
  paper: PaperDetail;
  llmConfig: LLMConfigPayload;
  onPaperUpdated: () => Promise<void>;
  onCitationClick: (target: HighlightTarget) => void;
}

const MODULES: Array<{ id: AnalysisModuleId; title: string; about: string }> = [
  { id: "executive_summary", title: "Summary", about: "What the paper claims, and what is new in it." },
  { id: "topics_and_math", title: "Method", about: "How it works, with the key equations explained." },
  { id: "benchmarks_and_ablations", title: "Results", about: "What was measured, and how it compares." },
  { id: "bottlenecks_and_critique", title: "Weaknesses", about: "Limits, missing evidence and open questions." },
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

  const running = runningMods.has(activeMod);
  const link = "text-primary hover:underline underline-offset-4";

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[46rem] mx-auto px-5 sm:px-10 py-7">
        <div className="flex flex-wrap items-center gap-x-1 gap-y-2 -ml-3">
          {MODULES.map((mod) => {
            const problems = problemCount(getModuleData(mod.id)?.verification);
            const active = activeMod === mod.id && !showCharts;
            return (
              <button
                key={mod.id}
                type="button"
                aria-pressed={active}
                onClick={() => {
                  setActiveMod(mod.id);
                  setShowCharts(false);
                }}
                className={`h-9 px-3 rounded inline-flex items-center gap-2 font-medium ${
                  active ? "bg-surface-2 text-ink" : "text-muted hover:text-ink"
                }`}
              >
                {mod.title}
                {runningMods.has(mod.id) && <Loader2 aria-label="Writing" className="w-3.5 h-3.5 animate-spin" />}
                {problems > 0 && (
                  <span className="text-sm text-danger" title={`${plural(problems, "citation")} to check`}>
                    {problems}
                  </span>
                )}
              </button>
            );
          })}
          {paper.benchmarks.length > 0 && (
            <button
              type="button"
              aria-pressed={showCharts}
              onClick={() => setShowCharts(true)}
              className={`h-9 px-3 rounded font-medium ${
                showCharts ? "bg-surface-2 text-ink" : "text-muted hover:text-ink"
              }`}
            >
              Charts
            </button>
          )}
        </div>

        {errorMsg && (
          <p role="alert" className="mt-5 text-danger">
            {errorMsg}
          </p>
        )}

        {showCharts ? (
          <div className="mt-6">
            <BenchmarkCharts charts={paper.benchmarks} onOpen={onCitationClick} />
          </div>
        ) : currentRecord?.content || running ? (
          <>
            {currentRecord?.verification && !running && (
              <div className="mt-5 border-y border-border">
                <CitationCheck report={currentRecord.verification} onOpen={onCitationClick} />
              </div>
            )}
            {running && (
              <p role="status" className="mt-6 text-muted">
                {currentRecord?.content
                  ? "Writing. Citations are checked when it finishes."
                  : `${llmConfig.model_name} is reading the paper. A local model can take a few minutes.`}
              </p>
            )}
            <article className="mt-6">
              <MarkdownMath
                content={currentRecord?.content ?? ""}
                verification={currentRecord?.verification}
                onCitationClick={onCitationClick}
              />
            </article>
            {!running && (
              <footer className="mt-10 pt-5 border-t border-border text-muted space-y-3">
                <p>
                  Written by {String(currentRecord?.telemetry?.model || llmConfig.model_name)}. The check
                  covers citations and numbers, not whether the reasoning is right.
                </p>
                <p className="flex flex-wrap gap-x-5 gap-y-2">
                  <button type="button" onClick={() => handleRunSingle(activeMod)} className={link}>
                    Write it again
                  </button>
                  {hasAnyResult && (
                    <>
                      <a href={`/api/papers/${paper.paper_id}/export/md`} className={link}>
                        Download as Markdown
                      </a>
                      <a href={`/api/papers/${paper.paper_id}/export/json`} className={link}>
                        Download as JSON
                      </a>
                    </>
                  )}
                </p>
                {currentRecord?.reasoning && (
                  <details>
                    <summary className="cursor-pointer">Show the model’s reasoning</summary>
                    <pre className="mt-3 whitespace-pre-wrap font-sans text-sm max-h-72 overflow-y-auto">
                      {currentRecord.reasoning}
                    </pre>
                  </details>
                )}
              </footer>
            )}
          </>
        ) : (
          <div className="mt-10">
            <h2 className="text-2xl font-semibold">{activeMeta.title}</h2>
            <p className="mt-2 text-lg text-muted">{activeMeta.about}</p>
            <div className="mt-7 flex flex-wrap gap-3">
              <button
                type="button"
                disabled={isRunningAny}
                onClick={() => handleRunSingle(activeMod)}
                className="h-11 px-5 rounded bg-primary text-on-primary font-semibold disabled:opacity-50"
              >
                Write this part
              </button>
              <button
                type="button"
                disabled={isRunningAny}
                onClick={handleRunAllParallel}
                className="h-11 px-5 rounded border border-muted/60 font-semibold disabled:opacity-50 hover:border-ink"
              >
                Write all four
              </button>
            </div>
            <label className="mt-5 flex items-center gap-2.5 text-muted cursor-pointer w-fit">
              <input
                type="checkbox"
                checked={hierarchicalMap}
                onChange={(e) => setHierarchicalMap(e.target.checked)}
                className="w-4 h-4 accent-primary"
              />
              Shorten the paper first, for models with a small context
            </label>
          </div>
        )}
      </div>
    </div>
  );
};
