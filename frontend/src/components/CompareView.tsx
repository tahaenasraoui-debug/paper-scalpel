import React, { useState } from "react";
import { api } from "../api";
import type { LLMConfigPayload, PaperSummary } from "../types";
import { MarkdownMath } from "./MarkdownMath";

interface CompareViewProps {
  papers: PaperSummary[];
  activePaperId: string;
  llmConfig: LLMConfigPayload;
}

const MAX_PAPERS = 4;

export const CompareView: React.FC<CompareViewProps> = ({ papers, activePaperId, llmConfig }) => {
  const [chosen, setChosen] = useState<string[]>([activePaperId]);
  const [output, setOutput] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  const toggle = (id: string) =>
    setChosen((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : prev.length < MAX_PAPERS ? [...prev, id] : prev
    );

  const compare = async () => {
    setRunning(true);
    setOutput("");
    setError("");
    try {
      await api.streamCompare(chosen, llmConfig, (event, data) => {
        if (event === "token") setOutput((prev) => prev + String(data.text || ""));
        else if (event === "error") setError(String(data.message || "The comparison stopped early."));
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-5xl mx-auto px-5 sm:px-8 py-10">
        <h2 className="text-2xl font-semibold">Compare papers</h2>
        <p className="mt-2 text-lg text-muted">
          {papers.length < 2
            ? "You have one paper so far. Add another with the plus button above, then compare them here."
            : "Choose two, three or four papers. The model writes how their methods and results differ."}
        </p>

        {papers.length > 1 && (
          <>
            <ul className="mt-8 grid gap-x-6 gap-y-7 grid-cols-2 sm:grid-cols-4 lg:grid-cols-6">
              {papers.map((p) => {
                const on = chosen.includes(p.paper_id);
                return (
                  <li key={p.paper_id}>
                    <label
                      className={`block ${!on && chosen.length === MAX_PAPERS ? "opacity-50" : "cursor-pointer"}`}
                    >
                      <span className="relative block">
                        <img
                          src={`/api/papers/${p.paper_id}/pages/1?width=420`}
                          alt=""
                          loading="lazy"
                          className={`w-full aspect-[17/22] object-cover object-top bg-white ${
                            on ? "outline outline-[3px] outline-primary" : "shadow-[0_1px_3px_rgb(0_0_0/.3)]"
                          }`}
                        />
                        <input
                          type="checkbox"
                          checked={on}
                          disabled={!on && chosen.length === MAX_PAPERS}
                          onChange={() => toggle(p.paper_id)}
                          className="absolute top-2.5 left-2.5 w-5 h-5 accent-primary"
                        />
                      </span>
                      <span className="mt-2.5 block font-medium leading-snug line-clamp-3">{p.title}</span>
                    </label>
                  </li>
                );
              })}
            </ul>
            <button
              type="button"
              disabled={running || chosen.length < 2}
              onClick={compare}
              className="mt-8 h-11 px-5 rounded bg-primary text-on-primary font-semibold disabled:opacity-50"
            >
              {running ? "Writing…" : chosen.length < 2 ? "Choose another paper" : `Compare ${chosen.length} papers`}
            </button>
          </>
        )}

        {error && (
          <p role="alert" className="mt-6 text-danger">
            {error}
          </p>
        )}
        {running && !output && (
          <p role="status" className="mt-6 text-muted">
            {llmConfig.model_name} is reading the papers. A local model can take a few minutes.
          </p>
        )}
        {output && (
          <article className="mt-10 bg-surface px-6 sm:px-12 py-8 shadow-[0_1px_2px_rgb(0_0_0/.18)]">
            <MarkdownMath content={output} />
            {!running && (
              <p className="mt-8 pt-5 border-t border-border text-muted">
                Written by {llmConfig.model_name}. Citations are not checked in comparisons.
              </p>
            )}
          </article>
        )}
      </div>
    </div>
  );
};
