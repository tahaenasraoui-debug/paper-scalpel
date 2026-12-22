import React, { useEffect, useRef, useState } from "react";
import katex from "katex";
import {
  Clapperboard,
  Film,
  Loader2,
  Sparkles,
  BookOpen,
} from "lucide-react";
import { api } from "../api";
import type {
  HighlightTarget,
  PaperDetail,
  RenderEvent,
  TaskSettings,
  VideoStoryboard,
} from "../types";
import { WebManimCanvas } from "./WebManimCanvas";

interface ScrollytellingViewProps {
  paper: PaperDetail;
  settings: TaskSettings;
  manimReady: boolean;
  onPaperUpdated: () => Promise<void>;
  onJumpToCitation: (target: HighlightTarget) => void;
  onOpenVideoStudio: () => void;
}

export const ScrollytellingView: React.FC<ScrollytellingViewProps> = ({
  paper,
  settings,
  manimReady,
  onPaperUpdated,
  onJumpToCitation,
  onOpenVideoStudio,
}) => {
  const [storyboard, setStoryboard] = useState<VideoStoryboard | null>(paper.storyboard);
  const [activeSceneIdx, setActiveSceneIdx] = useState(0);
  const [drafting, setDrafting] = useState(false);
  const [renderingMp4, setRenderingMp4] = useState(false);
  const [renderLogs, setRenderLogs] = useState<RenderEvent[]>([]);
  const [completedJobId, setCompletedJobId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState("");
  const chapterRefs = useRef<Array<HTMLElement | null>>([]);

  useEffect(() => {
    setStoryboard(paper.storyboard);
    setActiveSceneIdx(0);
    setCompletedJobId(null);
    setRenderLogs([]);
  }, [paper.paper_id, paper.storyboard]);

  // Auto-draft heuristic storyboard on arrival if missing so Scrollytelling is never empty
  useEffect(() => {
    if (paper.storyboard || drafting) return;
    let cancelled = false;
    setDrafting(true);
    api
      .generateStoryboard(paper.paper_id, settings.analysis, {
        target_duration_sec: 120,
        style_preset: "arxiv_obsidian",
        use_llm: false,
      })
      .then((sb) => {
        if (!cancelled) {
          setStoryboard(sb);
          onPaperUpdated().catch(() => undefined);
        }
      })
      .catch(() => undefined)
      .finally(() => {
        if (!cancelled) setDrafting(false);
      });
    return () => {
      cancelled = true;
    };
  }, [paper.paper_id, paper.storyboard]);

  // IntersectionObserver syncs scroll chapter -> pinned right cinema stage
  useEffect(() => {
    if (!storyboard?.scenes.length) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            const idx = Number(entry.target.getAttribute("data-scene-idx"));
            if (!Number.isNaN(idx)) {
              setActiveSceneIdx(idx);
            }
          }
        }
      },
      { rootMargin: "-32% 0px -48% 0px", threshold: 0.1 }
    );

    chapterRefs.current.forEach((el) => {
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, [storyboard]);

  const directorLlm = settings.useSeparateVideoModel ? settings.videoCoder : settings.analysis;

  const handleGenerateAiStoryboard = async () => {
    setDrafting(true);
    setErrorMsg("");
    try {
      const sb = await api.generateStoryboard(paper.paper_id, directorLlm, {
        target_duration_sec: 120,
        style_preset: "arxiv_obsidian",
        use_llm: true,
      });
      setStoryboard(sb);
      setActiveSceneIdx(0);
      await onPaperUpdated();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDrafting(false);
    }
  };

  const handleQuickRenderMp4 = async () => {
    if (!storyboard || renderingMp4) return;
    setRenderingMp4(true);
    setErrorMsg("");
    setRenderLogs([]);
    setCompletedJobId(null);
    try {
      let activeSb = storyboard;
      if ((activeSb.generation_mode ?? "heuristic") === "heuristic") {
        setRenderLogs([
          {
            step: "director",
            status: "info",
            progress: 0.02,
            message: `Upgrading offline draft via AI Director (${directorLlm.model_name})...`,
          },
        ]);
        try {
          activeSb = await api.generateStoryboard(paper.paper_id, directorLlm, {
            target_duration_sec: activeSb.target_duration_sec || 120,
            style_preset: activeSb.style_preset || "arxiv_obsidian",
            use_llm: true,
          });
          setStoryboard(activeSb);
          await onPaperUpdated();
        } catch (dirErr) {
          const msg = dirErr instanceof Error ? dirErr.message : String(dirErr);
          setRenderLogs((prev) => [
            ...prev,
            {
              step: "director",
              status: "warning",
              progress: 0.04,
              message: `AI Director unavailable (${msg}); rendering cleaned offline visual storyboard.`,
            },
          ]);
        }
      }
      await api.saveStoryboard(paper.paper_id, activeSb);
      const { job_id } = await api.startVideoRender(paper.paper_id, {
        coder_llm: directorLlm,
        vision_llm: settings.useVisionQaModel ? settings.visionQa : null,
        render_config: {
          quality: "low",
          tts_mode: settings.ttsMode,
          tts_voice: settings.ttsVoice,
          max_retries: 2,
          enable_vision_qa: settings.useVisionQaModel,
          burn_subtitles: false,
          use_llm_coder: true,
          tts_base_url: settings.ttsBaseUrl,
          tts_api_key: settings.ttsApiKey,
          tts_model: settings.ttsModel,
        },
      });
      await api.streamJobEvents(
        job_id,
        (ev) => setRenderLogs((prev) => [...prev, ev]),
        (status, err) => {
          if (status === "completed") setCompletedJobId(job_id);
          if (err) setErrorMsg(err);
        }
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRenderingMp4(false);
    }
  };

  const parseJumpTarget = (cit: string): HighlightTarget => {
    const low = cit.toLowerCase();
    if (low.includes("eq")) return { kind: "equation", ref: cit };
    if (low.includes("table") || low.includes("tbl")) return { kind: "table", ref: cit };
    if (low.includes("fig")) return { kind: "figure", ref: cit };
    return { kind: "section", ref: cit };
  };

  return (
    <div className="h-full overflow-y-auto bg-canvas">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-8">
        {/* Paper Narrative Header */}
        <div className="max-w-3xl mb-10 space-y-3">
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-muted">
            <span className="px-2 py-0.5 rounded border border-border bg-surface text-accent">
              {paper.arxiv_id ? `arXiv:${paper.arxiv_id}` : paper.source_type.toUpperCase()}
            </span>
            <span>{paper.page_count} pages</span>
            <span>·</span>
            <span>{paper.equations.length} equations</span>
            <span>·</span>
            <span>{paper.tables.length} benchmark tables</span>
          </div>

          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-ink leading-tight">
            {paper.title}
          </h1>
          {paper.authors_or_header && (
            <p className="text-xs sm:text-sm text-muted">{paper.authors_or_header}</p>
          )}

          <div className="flex flex-wrap items-center gap-2 pt-2">
            <button
              type="button"
              disabled={drafting}
              onClick={handleGenerateAiStoryboard}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-primary hover:bg-primary/90 disabled:opacity-50 text-on-primary text-xs font-medium cursor-pointer"
            >
              {drafting ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" />
              )}
              <span>Enhance Visual Story ({directorLlm.model_name})</span>
            </button>

            {storyboard && (
              <span
                className={`px-2 py-1 rounded border font-mono text-[10px] ${
                  storyboard.generation_mode === "ai"
                    ? "border-accent/60 bg-accent/10 text-accent"
                    : "border-border bg-surface text-muted"
                }`}
              >
                {storyboard.generation_mode === "ai"
                  ? "AI-Directed Storyboard"
                  : storyboard.generation_mode === "demo"
                  ? "Canonical Demo"
                  : "Offline Draft"}
              </span>
            )}

            <button
              type="button"
              disabled={!storyboard || renderingMp4 || !manimReady}
              onClick={handleQuickRenderMp4}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-border bg-surface hover:border-white/30 text-xs text-ink disabled:opacity-50 cursor-pointer"
            >
              {renderingMp4 ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-accent" />
              ) : (
                <Film className="w-3.5 h-3.5 text-accent" />
              )}
              <span>{renderingMp4 ? "Rendering MP4..." : "Render ManimCE Video"}</span>
            </button>

            <button
              type="button"
              onClick={onOpenVideoStudio}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-border bg-surface hover:border-white/30 text-xs text-muted hover:text-ink cursor-pointer"
            >
              <Clapperboard className="w-3.5 h-3.5" />
              <span>Full Video Editor</span>
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="mb-6 p-3 rounded-lg border border-danger/50 bg-danger/10 text-xs text-danger">
            {errorMsg}
          </div>
        )}

        {/* Two-Column Scrollytelling Grid */}
        {!storyboard ? (
          <div className="p-10 rounded-xl border border-border bg-surface text-center text-xs text-muted">
            <Loader2 className="w-5 h-5 animate-spin text-accent mx-auto mb-2" />
            Building interactive visual narrative...
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Left Scrollable Narrative Column */}
            <div className="lg:col-span-5 space-y-6 pb-24">
              {storyboard.scenes.map((sc, idx) => {
                const isActive = idx === activeSceneIdx;
                return (
                  <article
                    key={sc.scene_id}
                    ref={(el) => {
                      chapterRefs.current[idx] = el;
                    }}
                    data-scene-idx={idx}
                    onClick={() => setActiveSceneIdx(idx)}
                    className={`relative pl-5 py-5 pr-5 rounded-xl border transition-all cursor-pointer ${
                      isActive
                        ? "border-accent/60 bg-surface shadow-lg"
                        : "border-border bg-surface/40 opacity-75 hover:opacity-100"
                    }`}
                  >
                    {/* Left reading progress bar */}
                    <span
                      className={`absolute left-0 top-4 bottom-4 w-1 rounded-r ${
                        isActive ? "bg-accent" : "bg-transparent"
                      }`}
                    />

                    <div className="flex items-center justify-between gap-2 mb-2">
                      <span className="font-mono text-[10px] uppercase tracking-wider text-accent">
                        0{idx + 1} · {sc.beat_type}
                      </span>
                      <span className="font-mono text-[10px] text-muted">
                        ~{Math.round(sc.duration_sec)}s
                      </span>
                    </div>

                    <h2 className="text-base font-semibold text-ink mb-1">{sc.title}</h2>
                    {sc.subtitle && (
                      <p className="text-xs text-muted mb-3">{sc.subtitle}</p>
                    )}

                    {sc.beats && sc.beats.length > 0 ? (
                      <div className="space-y-2 mb-3">
                        {sc.beats.map((bt, bIdx) => (
                          <div key={bIdx} className="text-sm text-ink/90 leading-relaxed">
                            <span className="font-mono text-[10px] text-accent mr-1.5">
                              B{bIdx + 1}
                            </span>
                            <span>{bt.narration}</span>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <p className="text-sm text-ink/90 leading-relaxed mb-3">
                        {sc.narration}
                      </p>
                    )}

                    {sc.visual.equations.length > 0 && (
                      <div className="my-3 p-3 rounded-lg border border-border bg-canvas/80 overflow-x-auto">
                        {sc.visual.equations.map((eq, eqIdx) => {
                          let html = eq;
                          try {
                            html = katex.renderToString(eq.replace(/^\$+|\$+$/g, ""), {
                              displayMode: true,
                              throwOnError: false,
                              strict: false,
                            });
                          } catch {
                            // fallback raw
                          }
                          return (
                            <div
                              key={eqIdx}
                              className="text-xs"
                              dangerouslySetInnerHTML={{ __html: html }}
                            />
                          );
                        })}
                      </div>
                    )}

                    {sc.visual.bullet_points.length > 0 && (
                      <ul className="space-y-1.5 mb-3 text-xs text-ink/85">
                        {sc.visual.bullet_points.map((bp, bIdx) => (
                          <li key={bIdx} className="flex items-start gap-2">
                            <span className="text-accent font-mono">›</span>
                            <span>{bp}</span>
                          </li>
                        ))}
                      </ul>
                    )}

                    {sc.citations.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 pt-2 border-t border-border/70">
                        <BookOpen className="w-3 h-3 text-muted mr-0.5" />
                        {sc.citations.map((cit, cIdx) => (
                          <button
                            key={cIdx}
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onJumpToCitation(parseJumpTarget(cit));
                            }}
                            className="px-1.5 py-0.5 rounded border border-border bg-canvas hover:border-accent font-mono text-[10px] text-muted hover:text-accent cursor-pointer"
                          >
                            {cit}
                          </button>
                        ))}
                      </div>
                    )}
                  </article>
                );
              })}
            </div>

            {/* Right Sticky Cinema Stage */}
            <div className="lg:col-span-7 lg:sticky lg:top-6 space-y-4">
              {completedJobId ? (
                <div className="space-y-2.5 p-3 rounded-xl border border-accent/50 bg-surface">
                  <div className="flex items-center justify-between text-xs px-1">
                    <span className="font-mono text-accent">ManimCE Master MP4 Ready</span>
                    <button
                      type="button"
                      onClick={() => setCompletedJobId(null)}
                      className="text-muted hover:text-ink underline cursor-pointer"
                    >
                      Switch back to Interactive Canvas
                    </button>
                  </div>
                  <video
                    controls
                    autoPlay
                    src={`/api/jobs/${completedJobId}/artifact/mp4`}
                    className="w-full rounded-lg border border-border bg-black aspect-video"
                  />
                </div>
              ) : (
                <div className="p-3 rounded-xl border border-border bg-surface shadow-2xl">
                  <WebManimCanvas
                    storyboard={storyboard}
                    activeSceneIndex={activeSceneIdx}
                    onSceneIndexChange={(idx) => {
                      setActiveSceneIdx(idx);
                      chapterRefs.current[idx]?.scrollIntoView({
                        behavior: "smooth",
                        block: "center",
                      });
                    }}
                  />
                </div>
              )}

              {renderLogs.length > 0 && (
                <div className="p-3 rounded-lg border border-border bg-surface font-mono text-[11px] max-h-36 overflow-y-auto space-y-1">
                  {renderLogs.map((ev, i) => (
                    <div
                      key={i}
                      className={
                        ev.status === "error"
                          ? "text-danger"
                          : ev.status === "warning"
                          ? "text-warn"
                          : ev.status === "success"
                          ? "text-accent"
                          : "text-muted"
                      }
                    >
                      [{Math.round(ev.progress * 100)}%] {ev.message}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
