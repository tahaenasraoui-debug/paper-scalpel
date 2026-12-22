import React, { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { HighlightTarget, PaperDetail, TaskSettings, VideoStoryboard } from "../types";
import { citationTarget } from "./MarkdownMath";
import { SlidePlayer } from "./SlidePlayer";

interface ScrollytellingViewProps {
  paper: PaperDetail;
  settings: TaskSettings;
  onPaperUpdated: () => Promise<void>;
  onJumpToCitation: (target: HighlightTarget) => void;
  onOpenVideoStudio: () => void;
}

/** The paper told in a few scenes: text to read on the left, its slide pinned on the right. */
export const ScrollytellingView: React.FC<ScrollytellingViewProps> = ({
  paper,
  settings,
  onPaperUpdated,
  onJumpToCitation,
  onOpenVideoStudio,
}) => {
  const [storyboard, setStoryboard] = useState<VideoStoryboard | null>(paper.storyboard);
  const [active, setActive] = useState(0);
  const [writing, setWriting] = useState(false);
  const [error, setError] = useState("");
  const scroller = useRef<HTMLDivElement | null>(null);
  const model = settings.useSeparateVideoModel ? settings.videoCoder : settings.analysis;

  useEffect(() => {
    setStoryboard(paper.storyboard);
    setActive(0);
    if (paper.storyboard) return;
    let live = true;
    api
      .generateStoryboard(paper.paper_id, settings.analysis, {
        target_duration_sec: 120,
        style_preset: "light",
        use_llm: false,
      })
      .then(() => (live ? onPaperUpdated() : undefined))
      .catch((err) => live && setError(err instanceof Error ? err.message : String(err)));
    return () => {
      live = false;
    };
    // Only a different paper or storyboard needs a new draft, not a settings change.
  }, [paper.paper_id, paper.storyboard]);

  useEffect(() => {
    if (!storyboard || !scroller.current) return;
    const observer = new IntersectionObserver(
      (entries) => {
        const seen = entries.find((e) => e.isIntersecting);
        if (seen) setActive(Number((seen.target as HTMLElement).dataset.scene));
      },
      { root: scroller.current, rootMargin: "-45% 0px -50% 0px" }
    );
    scroller.current.querySelectorAll("[data-scene]").forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [storyboard]);

  const goTo = (idx: number) => {
    setActive(idx);
    scroller.current?.querySelector(`[data-scene="${idx}"]`)?.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  const rewrite = async () => {
    setWriting(true);
    setError("");
    try {
      const sb = await api.generateStoryboard(paper.paper_id, model, {
        target_duration_sec: 120,
        style_preset: storyboard?.style_preset ?? "light",
        use_llm: true,
      });
      setStoryboard(sb);
      setActive(0);
      await onPaperUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setWriting(false);
    }
  };

  const link = "text-primary hover:underline underline-offset-4 disabled:opacity-50";

  return (
    <div ref={scroller} className="h-full overflow-y-auto">
      <div className="max-w-[84rem] mx-auto px-5 sm:px-8 pt-8 lg:pt-12 pb-[30vh]">
        <header className="max-w-[46rem]">
          <h1 className="text-3xl font-bold tracking-tight leading-tight text-balance">{paper.title}</h1>
          {storyboard && (
            <p className="mt-3 text-muted">
              {storyboard.generation_mode === "ai"
                ? "Written by a model. Its citations have not been checked."
                : "Put together from the paper’s own sentences. No model wrote any of it."}
            </p>
          )}
          <p className="mt-3 flex flex-wrap gap-x-6 gap-y-2">
            <button type="button" disabled={writing} onClick={rewrite} className={link}>
              {writing ? `${model.model_name} is writing…` : `Rewrite with ${model.model_name}`}
            </button>
            <button type="button" onClick={onOpenVideoStudio} className={link}>
              Edit it or make a video
            </button>
          </p>
          {error && (
            <p role="alert" className="mt-4 text-danger">
              {error}
            </p>
          )}
        </header>

        {storyboard && (
          <div className="mt-8 lg:mt-12 flex flex-col lg:grid lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] gap-x-14">
            <div className="lg:order-2 sticky top-0 lg:top-10 self-start w-full z-10 bg-canvas pt-3 pb-2 lg:p-0">
              <SlidePlayer storyboard={storyboard} sceneIndex={active} onSceneIndexChange={goTo} />
            </div>
            <div className="lg:order-1">
              {storyboard.scenes.map((sc, i) => (
                <section
                  key={sc.scene_id}
                  data-scene={i}
                  className={`py-10 lg:py-14 transition-opacity ${i === active ? "" : "opacity-60"}`}
                >
                  <h2 className="text-2xl font-semibold leading-snug">
                    <button type="button" onClick={() => goTo(i)} className="text-left">
                      {sc.title}
                    </button>
                  </h2>
                  <p className="mt-3 font-serif text-[19px] leading-[1.6]">{sc.narration}</p>
                  {sc.citations.length > 0 && (
                    <p className="mt-3 flex flex-wrap gap-x-4 font-serif text-[17px]">
                      {sc.citations.map((cit) => (
                        <button
                          key={cit}
                          type="button"
                          title="Show in the paper"
                          onClick={() => onJumpToCitation(citationTarget(cit) ?? { kind: "section", ref: cit })}
                          className="mark"
                        >
                          {cit}
                        </button>
                      ))}
                    </p>
                  )}
                </section>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
