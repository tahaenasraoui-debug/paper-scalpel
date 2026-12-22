import React, { useEffect, useState } from "react";
import {
  Clapperboard,
  Download,
  Film,
  Loader2,
  Save,
  Sparkles,
  Terminal,
  Wand2,
} from "lucide-react";
import { api } from "../api";
import type {
  BeatType,
  PaperDetail,
  RenderConfigPayload,
  RenderEvent,
  StylePreset,
  TaskSettings,
  VideoStoryboard,
} from "../types";
import { WebManimCanvas } from "./WebManimCanvas";

interface VideoStudioProps {
  paper: PaperDetail;
  settings: TaskSettings;
  manimReady: boolean;
  onPaperUpdated: () => Promise<void>;
}

export const VideoStudio: React.FC<VideoStudioProps> = ({
  paper,
  settings,
  manimReady,
  onPaperUpdated,
}) => {
  const [storyboard, setStoryboard] = useState<VideoStoryboard | null>(paper.storyboard);
  const [activeSceneIdx, setActiveSceneIdx] = useState(0);
  const [stylePreset, setStylePreset] = useState<StylePreset>(
    paper.storyboard?.style_preset ?? "arxiv_obsidian"
  );
  const [targetDuration, setTargetDuration] = useState(120);
  const [draftLoading, setDraftLoading] = useState(false);
  const [savingSb, setSavingSb] = useState(false);

  const [quality, setQuality] = useState<"low" | "medium" | "high">("low");
  const [useLlmCoder, setUseLlmCoder] = useState(true);
  const [burnSubtitles, setBurnSubtitles] = useState(false);
  const [rendering, setRendering] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<string>("");
  const [renderLogs, setRenderLogs] = useState<RenderEvent[]>([]);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    setStoryboard(paper.storyboard);
    setActiveSceneIdx(0);
  }, [paper.paper_id, paper.storyboard]);

  const handleDraftStoryboard = async (useLlm: boolean) => {
    setDraftLoading(true);
    setErrorMsg("");
    try {
      const llm = settings.useSeparateVideoModel ? settings.videoCoder : settings.analysis;
      const sb = await api.generateStoryboard(paper.paper_id, llm, {
        target_duration_sec: targetDuration,
        style_preset: stylePreset,
        use_llm: useLlm,
      });
      setStoryboard(sb);
      setActiveSceneIdx(0);
      await onPaperUpdated();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDraftLoading(false);
    }
  };

  const handleSaveStoryboard = async (nextSb: VideoStoryboard) => {
    setSavingSb(true);
    try {
      const saved = await api.saveStoryboard(paper.paper_id, nextSb);
      setStoryboard(saved);
    } finally {
      setSavingSb(false);
    }
  };

  const handleRenderManim = async () => {
    if (!storyboard || rendering) return;
    setErrorMsg("");
    setRendering(true);
    setRenderLogs([]);
    setJobStatus("starting");

    try {
      let activeSb = storyboard;
      const coderCfg = settings.useSeparateVideoModel ? settings.videoCoder : settings.analysis;
      if (useLlmCoder && (activeSb.generation_mode ?? "heuristic") === "heuristic") {
        setRenderLogs([
          {
            step: "director",
            status: "info",
            progress: 0.02,
            message: `Upgrading offline draft via AI Director (${coderCfg.model_name})...`,
          },
        ]);
        try {
          activeSb = await api.generateStoryboard(paper.paper_id, coderCfg, {
            target_duration_sec: targetDuration,
            style_preset: stylePreset,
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
              message: `AI Director unavailable (${msg}); rendering cleaned offline storyboard.`,
            },
          ]);
        }
      }

      await api.saveStoryboard(paper.paper_id, activeSb);
      const visionCfg = settings.useVisionQaModel ? settings.visionQa : null;

      const renderConfig: RenderConfigPayload = {
        quality,
        tts_mode: settings.ttsMode,
        tts_voice: settings.ttsVoice,
        max_retries: 3,
        enable_vision_qa: settings.useVisionQaModel,
        burn_subtitles: burnSubtitles,
        use_llm_coder: useLlmCoder,
        tts_base_url: settings.ttsBaseUrl,
        tts_api_key: settings.ttsApiKey,
        tts_model: settings.ttsModel,
      };

      const { job_id } = await api.startVideoRender(paper.paper_id, {
        coder_llm: useLlmCoder ? coderCfg : null,
        vision_llm: visionCfg,
        render_config: renderConfig,
      });
      setJobId(job_id);
      setJobStatus("running");

      await api.streamJobEvents(
        job_id,
        (ev) => setRenderLogs((prev) => [...prev, ev]),
        (status, err) => {
          setJobStatus(status);
          if (err) setErrorMsg(err);
        }
      );
    } catch (err) {
      setJobStatus("failed");
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRendering(false);
    }
  };

  const currentScene = storyboard?.scenes[activeSceneIdx];

  const updateCurrentScene = (patch: Partial<typeof currentScene>) => {
    if (!storyboard || !currentScene) return;
    const nextScenes = storyboard.scenes.map((s, idx) =>
      idx === activeSceneIdx ? { ...s, ...patch } : s
    );
    setStoryboard({ ...storyboard, scenes: nextScenes });
  };

  return (
    <div className="flex flex-col h-full overflow-y-auto p-4 space-y-4">
      {/* Director Action Bar */}
      <div className="p-3.5 rounded-lg border border-border bg-canvas/70 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={draftLoading}
            onClick={() => handleDraftStoryboard(true)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-primary hover:bg-primary/90 disabled:opacity-50 text-on-primary text-xs font-medium cursor-pointer"
          >
            {draftLoading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Sparkles className="w-3.5 h-3.5" />
            )}
            <span>Generate Storyboard (BYO AI)</span>
          </button>

          <button
            type="button"
            disabled={draftLoading}
            onClick={() => handleDraftStoryboard(false)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-border bg-surface hover:border-accent text-xs text-ink cursor-pointer"
          >
            <Wand2 className="w-3.5 h-3.5 text-accent" />
            <span>Instant Offline Draft</span>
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
        </div>

        <div className="flex items-center gap-2 text-xs">
          <select
            aria-label="Video visual preset"
            value={stylePreset}
            onChange={(e) => {
              const p = e.target.value as StylePreset;
              setStylePreset(p);
              if (storyboard) setStoryboard({ ...storyboard, style_preset: p });
            }}
            className="px-2 py-1 rounded border border-border bg-surface text-xs text-ink"
          >
            <option value="arxiv_obsidian">arXiv Obsidian</option>
            <option value="3b1b_dark">3Blue1Brown Dark</option>
            <option value="chalkboard">Chalkboard</option>
            <option value="paper_light">Paper Light</option>
          </select>

          <select
            aria-label="Target video duration"
            value={targetDuration}
            onChange={(e) => setTargetDuration(Number(e.target.value))}
            className="px-2 py-1 rounded border border-border bg-surface text-xs text-ink font-mono"
          >
            <option value={60}>~60s Short</option>
            <option value={120}>~2m Explainer</option>
            <option value={240}>~4m Deep Dive</option>
          </select>
        </div>
      </div>

      {errorMsg && (
        <div className="p-3 rounded-md border border-danger/50 bg-danger/10 text-xs text-danger">
          {errorMsg}
        </div>
      )}

      {!storyboard ? (
        <div className="p-8 rounded-lg border border-dashed border-border text-center space-y-2 bg-canvas/30">
          <Clapperboard className="w-7 h-7 text-accent mx-auto" />
          <p className="text-xs font-medium text-ink">
            BYO-API Manim Explainer Video Studio
          </p>
          <p className="text-[11px] text-muted max-w-lg mx-auto">
            Click <strong className="text-ink">Generate Storyboard (BYO AI)</strong> or{" "}
            <strong className="text-ink">Instant Offline Draft</strong> above to build a
            citation-grounded storyboard. Preview instantly on the zero-install Web Canvas or
            render a synced 1080p ManimCE MP4 with TTS narration.
          </p>
        </div>
      ) : (
        <>
          {/* Live Dual-Backend Web Canvas Preview */}
          <WebManimCanvas
            storyboard={storyboard}
            activeSceneIndex={activeSceneIdx}
            onSceneIndexChange={setActiveSceneIdx}
          />

          {/* Scene Editor */}
          {currentScene && (
            <div className="p-3.5 rounded-lg border border-border bg-canvas/60 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-ink">
                  Scene {activeSceneIdx + 1} / {storyboard.scenes.length} Editor
                </span>
                <button
                  type="button"
                  disabled={savingSb}
                  onClick={() => handleSaveStoryboard(storyboard)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-border bg-surface hover:border-accent text-[11px] text-ink cursor-pointer"
                >
                  <Save className="w-3 h-3 text-accent" />
                  <span>{savingSb ? "Saving..." : "Save Edits"}</span>
                </button>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                <div className="sm:col-span-2">
                  <label className="block text-[10px] font-medium text-muted mb-1">Title</label>
                  <input
                    type="text"
                    value={currentScene.title}
                    onChange={(e) => updateCurrentScene({ title: e.target.value })}
                    className="w-full px-2.5 py-1.5 rounded border border-border bg-surface text-xs text-ink"
                  />
                </div>
                <div>
                  <label className="block text-[10px] font-medium text-muted mb-1">Beat</label>
                  <select
                    value={currentScene.beat_type}
                    onChange={(e) => updateCurrentScene({ beat_type: e.target.value as BeatType })}
                    className="w-full px-2.5 py-1.5 rounded border border-border bg-surface text-xs text-ink"
                  >
                    <option value="hook">hook</option>
                    <option value="architecture">architecture</option>
                    <option value="equation">equation</option>
                    <option value="benchmark">benchmark</option>
                    <option value="ablation">ablation</option>
                    <option value="verdict">verdict</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="block text-[10px] font-medium text-muted mb-1">
                  Spoken Narration Script
                </label>
                <textarea
                  rows={2}
                  value={currentScene.narration}
                  onChange={(e) => updateCurrentScene({ narration: e.target.value })}
                  className="w-full px-2.5 py-1.5 rounded border border-border bg-surface text-xs text-ink"
                />
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[10px] font-medium text-muted mb-1">
                    LaTeX Equations (one per line)
                  </label>
                  <textarea
                    rows={2}
                    value={currentScene.visual.equations.join("\n")}
                    onChange={(e) =>
                      updateCurrentScene({
                        visual: {
                          ...currentScene.visual,
                          equations: e.target.value
                            .split("\n")
                            .map((s) => s.trim())
                            .filter(Boolean),
                        },
                      })
                    }
                    className="w-full px-2.5 py-1.5 rounded border border-border bg-surface font-mono text-[11px] text-ink"
                  />
                </div>
                <div>
                  <label className="block text-[10px] font-medium text-muted mb-1">
                    Bullet Points (one per line)
                  </label>
                  <textarea
                    rows={2}
                    value={currentScene.visual.bullet_points.join("\n")}
                    onChange={(e) =>
                      updateCurrentScene({
                        visual: {
                          ...currentScene.visual,
                          bullet_points: e.target.value
                            .split("\n")
                            .map((s) => s.trim())
                            .filter(Boolean),
                        },
                      })
                    }
                    className="w-full px-2.5 py-1.5 rounded border border-border bg-surface text-xs text-ink"
                  />
                </div>
              </div>
            </div>
          )}

          {/* True ManimCE MP4 Render Studio */}
          <div className="p-3.5 rounded-lg border border-border bg-canvas/80 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Film className="w-4 h-4 text-accent" />
                <div>
                  <h4 className="text-xs font-semibold text-ink">
                    True ManimCE + FFmpeg Video Renderer
                  </h4>
                  <p className="text-[10px] text-muted">
                    AST-sandboxed execution · Self-healing traceback repair · Audio-first TTS sync
                  </p>
                </div>
              </div>

              <button
                type="button"
                disabled={rendering || !manimReady}
                onClick={handleRenderManim}
                title={manimReady ? "Render MP4 via ManimCE" : "ManimCE or FFmpeg not installed on server"}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-primary hover:bg-primary/90 disabled:opacity-50 text-on-primary text-xs font-medium cursor-pointer"
              >
                {rendering ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Film className="w-3.5 h-3.5" />
                )}
                <span>{rendering ? "Rendering..." : "Render MP4 Video"}</span>
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs">
              <label className="flex items-center gap-1.5 text-muted">
                <span>Quality:</span>
                <select
                  value={quality}
                  onChange={(e) => setQuality(e.target.value as "low" | "medium" | "high")}
                  className="px-2 py-1 rounded border border-border bg-surface text-xs text-ink"
                >
                  <option value="low">480p Fast Draft</option>
                  <option value="medium">720p HD</option>
                  <option value="high">1080p Production</option>
                </select>
              </label>

              <label className="flex items-center gap-1.5 text-muted cursor-pointer">
                <input
                  type="checkbox"
                  checked={useLlmCoder}
                  onChange={(e) => setUseLlmCoder(e.target.checked)}
                  className="accent-primary"
                />
                <span>BYO AI Custom Manim Code + Self-Heal</span>
              </label>

              <label className="flex items-center gap-1.5 text-muted cursor-pointer">
                <input
                  type="checkbox"
                  checked={burnSubtitles}
                  onChange={(e) => setBurnSubtitles(e.target.checked)}
                  className="accent-primary"
                />
                <span>Burn Subtitles</span>
              </label>
            </div>

            {/* Live Render Log Console */}
            {renderLogs.length > 0 && (
              <div className="rounded-md border border-border bg-surface p-2.5 space-y-1 max-h-40 overflow-y-auto font-mono text-[11px]">
                <div className="flex items-center gap-1.5 text-muted mb-1">
                  <Terminal className="w-3 h-3 text-accent" />
                  <span>Render Pipeline Log</span>
                </div>
                {renderLogs.map((ev, idx) => (
                  <div
                    key={idx}
                    className={
                      ev.status === "error"
                        ? "text-danger"
                        : ev.status === "warning"
                        ? "text-warn"
                        : ev.status === "success"
                        ? "text-accent"
                        : "text-ink/85"
                    }
                  >
                    [{Math.round(ev.progress * 100)}%] {ev.message}
                  </div>
                ))}
              </div>
            )}

            {/* Completed MP4 Player & Artifacts */}
            {jobId && jobStatus === "completed" && (
              <div className="space-y-2.5 pt-1">
                <video
                  controls
                  src={`/api/jobs/${jobId}/artifact/mp4`}
                  className="w-full rounded-lg border border-border bg-black aspect-video"
                />
                <div className="flex flex-wrap gap-2">
                  <a
                    href={`/api/jobs/${jobId}/artifact/mp4`}
                    download
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-border bg-surface hover:border-accent text-xs text-ink"
                  >
                    <Download className="w-3.5 h-3.5 text-accent" />
                    <span>Download MP4</span>
                  </a>
                  <a
                    href={`/api/jobs/${jobId}/artifact/srt`}
                    download
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-border bg-surface hover:border-accent text-xs text-ink"
                  >
                    <Download className="w-3.5 h-3.5 text-accent" />
                    <span>Subtitles (.srt)</span>
                  </a>
                  <a
                    href={`/api/jobs/${jobId}/artifact/bundle`}
                    download
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-border bg-surface hover:border-accent text-xs text-ink"
                  >
                    <Download className="w-3.5 h-3.5 text-accent" />
                    <span>Manim Python Bundle (.zip)</span>
                  </a>
                </div>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
