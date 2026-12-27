import React, { useEffect, useState } from "react";
import { api } from "../api";
import type {
  PaperDetail,
  RenderConfigPayload,
  RenderEvent,
  SceneVisualSpec,
  StoryboardScene,
  StylePreset,
  TaskSettings,
  VideoStoryboard,
} from "../types";
import { SlidePlayer } from "./SlidePlayer";

interface VideoStudioProps {
  paper: PaperDetail;
  settings: TaskSettings;
  manimReady: boolean;
  onPaperUpdated: () => Promise<void>;
}

const field = "mt-1 block w-full px-3 py-2 rounded border border-muted/70 bg-surface text-ink";
const link = "text-primary hover:underline underline-offset-4 disabled:opacity-50";
const TONE = { error: "text-danger", warning: "text-warn", success: "text-ink", info: "text-muted" };

/** A list edited as text, one entry per line. Kept as typed, so Enter and spaces are not swallowed. */
const Lines: React.FC<{ label: string; value: string[]; onChange: (next: string[]) => void }> = ({
  label,
  value,
  onChange,
}) => {
  const [text, setText] = useState(value.join("\n"));
  return (
    <label className="block text-muted">
      {label}
      <textarea
        rows={Math.max(3, value.length * 2)}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          onChange(e.target.value.split("\n").map((s) => s.trim()).filter(Boolean));
        }}
        className={field}
      />
    </label>
  );
};

export const VideoStudio: React.FC<VideoStudioProps> = ({ paper, settings, manimReady, onPaperUpdated }) => {
  const [storyboard, setStoryboard] = useState<VideoStoryboard | null>(paper.storyboard);
  const [current, setCurrent] = useState(0);
  const [edited, setEdited] = useState(false);
  const [minutes, setMinutes] = useState(2);
  const [writing, setWriting] = useState(false);
  const [saving, setSaving] = useState(false);

  const [quality, setQuality] = useState<RenderConfigPayload["quality"]>("low");
  const [modelAnimations, setModelAnimations] = useState(false);
  const [burnSubtitles, setBurnSubtitles] = useState(false);
  const [making, setMaking] = useState(false);
  const [finishedJob, setFinishedJob] = useState<string | null>(null);
  const [events, setEvents] = useState<RenderEvent[]>([]);
  const [error, setError] = useState("");

  const model = settings.useSeparateVideoModel ? settings.videoCoder : settings.analysis;

  useEffect(() => {
    setStoryboard(paper.storyboard);
    setCurrent(0);
    setEdited(false);
  }, [paper.paper_id, paper.storyboard]);

  const explain = (err: unknown) => setError(err instanceof Error ? err.message : String(err));

  const writeScript = async (useLlm: boolean) => {
    if (storyboard && !window.confirm("Replace the current script? Any edits you made to it are lost.")) return;
    setWriting(true);
    setError("");
    try {
      const sb = await api.generateStoryboard(paper.paper_id, model, {
        target_duration_sec: minutes * 60,
        style_preset: storyboard?.style_preset ?? "light",
        use_llm: useLlm,
      });
      setStoryboard(sb);
      setCurrent(0);
      setEdited(false);
      await onPaperUpdated();
    } catch (err) {
      explain(err);
    } finally {
      setWriting(false);
    }
  };

  const save = async () => {
    if (!storyboard) return;
    setSaving(true);
    setError("");
    try {
      setStoryboard(await api.saveStoryboard(paper.paper_id, storyboard));
      setEdited(false);
    } catch (err) {
      explain(err);
    } finally {
      setSaving(false);
    }
  };

  const makeVideo = async () => {
    if (!storyboard || making) return;
    setError("");
    setMaking(true);
    setEvents([]);
    setFinishedJob(null);
    try {
      await api.saveStoryboard(paper.paper_id, storyboard);
      setEdited(false);
      const { job_id } = await api.startVideoRender(paper.paper_id, {
        coder_llm: modelAnimations ? model : null,
        vision_llm: settings.useVisionQaModel ? settings.visionQa : null,
        render_config: {
          quality,
          tts_mode: settings.ttsMode,
          tts_voice: settings.ttsVoice,
          max_retries: 3,
          enable_vision_qa: settings.useVisionQaModel,
          burn_subtitles: burnSubtitles,
          use_llm_coder: modelAnimations,
          tts_base_url: settings.ttsBaseUrl,
          tts_api_key: settings.ttsApiKey,
          tts_model: settings.ttsModel,
        },
      });
      await api.streamJobEvents(
        job_id,
        (ev) => setEvents((prev) => [...prev, ev]),
        (status, message) => {
          if (status === "completed") setFinishedJob(job_id);
          if (message) setError(message);
        }
      );
    } catch (err) {
      explain(err);
    } finally {
      setMaking(false);
    }
  };

  const change = (next: VideoStoryboard) => {
    setStoryboard(next);
    setEdited(true);
  };

  const scene = storyboard?.scenes[current];
  const changeScene = (patch: Partial<StoryboardScene>) =>
    storyboard &&
    change({ ...storyboard, scenes: storyboard.scenes.map((s, i) => (i === current ? { ...s, ...patch } : s)) });
  const changeVisual = (patch: Partial<SceneVisualSpec>) =>
    scene && changeScene({ visual: { ...scene.visual, ...patch } });

  // The video speaks the beats when a scene has them, so those are what gets edited.
  const spoken = scene?.beats?.length ? scene.beats.map((b) => b.narration) : [scene?.narration ?? ""];
  const changeSpoken = (idx: number, text: string) => {
    if (!scene) return;
    const parts = spoken.map((t, i) => (i === idx ? text : t));
    changeScene({
      narration: parts.join(" "),
      ...(scene.beats?.length ? { beats: scene.beats.map((b, i) => ({ ...b, narration: parts[i] })) } : {}),
    });
  };
  const emptyLine = storyboard?.scenes.findIndex((s) =>
    s.beats?.length ? s.beats.some((b) => !b.narration.trim()) : !s.narration.trim()
  );
  const incomplete = emptyLine !== undefined && emptyLine >= 0;

  const lengthPicker = (
    <label className="text-muted">
      Length{" "}
      <select
        value={minutes}
        onChange={(e) => setMinutes(Number(e.target.value))}
        className="ml-1 h-9 px-2 rounded border border-muted/70 bg-surface text-ink"
      >
        <option value={1}>About 1 minute</option>
        <option value={2}>About 2 minutes</option>
        <option value={4}>About 4 minutes</option>
      </select>
    </label>
  );

  if (!storyboard || !scene)
    return (
      <div className="h-full overflow-y-auto">
        <div className="max-w-[46rem] mx-auto px-5 sm:px-10 py-12">
          <h2 className="text-2xl font-semibold">Make a video</h2>
          <p className="mt-2 text-lg text-muted">
            First you need a script. Take it from the paper’s own sentences, which is instant, or let your model write
            one. You can edit every scene before making the video.
          </p>
          <div className="mt-6">{lengthPicker}</div>
          <div className="mt-6 flex flex-wrap gap-3">
            <button
              type="button"
              disabled={writing}
              onClick={() => writeScript(false)}
              className="h-11 px-5 rounded bg-primary text-on-primary font-semibold disabled:opacity-50"
            >
              Use the paper’s sentences
            </button>
            <button
              type="button"
              disabled={writing}
              onClick={() => writeScript(true)}
              className="h-11 px-5 rounded border border-muted/60 font-semibold disabled:opacity-50 hover:border-ink"
            >
              {writing ? "Writing…" : `Write it with ${model.model_name}`}
            </button>
          </div>
          {error && (
            <p role="alert" className="mt-5 text-danger">
              {error}
            </p>
          )}
        </div>
      </div>
    );

  const latest = events[events.length - 1];

  return (
    <div className="h-full overflow-y-auto lg:overflow-hidden lg:grid lg:grid-cols-[minmax(0,1fr)_27rem]">
      <div className="lg:h-full lg:overflow-y-auto px-5 sm:px-8 py-7">
        <div className="max-w-[60rem] mx-auto">
          <SlidePlayer storyboard={storyboard} sceneIndex={current} onSceneIndexChange={setCurrent} />

          <section className="mt-10 pb-10">
            <h2 className="text-xl font-semibold">Make the video</h2>
            {!manimReady && (
              <p className="mt-2 text-warn">
                Manim and FFmpeg are needed to make videos, and at least one is missing here. Run{" "}
                <code className="font-mono text-[0.9em]">scalpel doctor</code> to see which.
              </p>
            )}
            <div className="mt-4 flex flex-wrap items-center gap-x-7 gap-y-3 text-muted">
              <label>
                Quality{" "}
                <select
                  value={quality}
                  onChange={(e) => setQuality(e.target.value as RenderConfigPayload["quality"])}
                  className="ml-1 h-9 px-2 rounded border border-muted/70 bg-surface text-ink"
                >
                  <option value="low">480p, fastest</option>
                  <option value="medium">720p</option>
                  <option value="high">1080p, slowest</option>
                </select>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={burnSubtitles}
                  onChange={(e) => setBurnSubtitles(e.target.checked)}
                  className="w-4 h-4 accent-primary"
                />
                Subtitles in the picture
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={modelAnimations}
                  onChange={(e) => setModelAnimations(e.target.checked)}
                  className="w-4 h-4 accent-primary"
                />
                Let {model.model_name} write the animations
              </label>
            </div>
            {modelAnimations && (
              <p className="mt-3 text-muted">
                Slower, and the result can look different from the preview. A scene that fails uses the preview’s design.
              </p>
            )}
            <button
              type="button"
              disabled={making || !manimReady || incomplete}
              onClick={makeVideo}
              className="mt-5 h-11 px-5 rounded bg-primary text-on-primary font-semibold disabled:opacity-50"
            >
              {making ? "Making the video…" : "Make video"}
            </button>
            {incomplete && (
              <p className="mt-3 text-muted">Scene {emptyLine + 1} has an empty line of narration. Fill it in first.</p>
            )}

            {error && (
              <p role="alert" className="mt-5 text-danger">
                {error}
              </p>
            )}
            {latest && !finishedJob && (
              <div className="mt-6">
                {making && (
                  <div
                    role="progressbar"
                    aria-valuenow={Math.round(latest.progress * 100)}
                    aria-label="Video progress"
                    className="h-1.5 bg-muted/30"
                  >
                    <div className="h-full bg-primary" style={{ width: `${latest.progress * 100}%` }} />
                  </div>
                )}
                <p role="status" className={`mt-2 ${TONE[latest.status]}`}>
                  {latest.message}
                </p>
              </div>
            )}
            {finishedJob && (
              <div className="mt-7">
                <video
                  controls
                  src={`/api/jobs/${finishedJob}/artifact/mp4`}
                  className="w-full aspect-video bg-white shadow-[0_1px_3px_rgb(0_0_0/.3)]"
                />
                <p className="mt-4 flex flex-wrap gap-x-6 gap-y-2">
                  <a href={`/api/jobs/${finishedJob}/artifact/mp4`} download className={link}>
                    Download video
                  </a>
                  <a href={`/api/jobs/${finishedJob}/artifact/srt`} download className={link}>
                    Download subtitles
                  </a>
                  <a href={`/api/jobs/${finishedJob}/artifact/bundle`} download className={link}>
                    Download the animation code
                  </a>
                </p>
              </div>
            )}
            {events.length > 1 && (
              <details className="mt-5 text-muted">
                <summary className="cursor-pointer">Show every step</summary>
                <ul className="mt-3 space-y-1 text-sm">
                  {events.map((ev, i) => (
                    <li key={i} className={TONE[ev.status]}>
                      {ev.message}
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </section>
        </div>
      </div>

      <section aria-label="Script" className="bg-surface lg:h-full lg:overflow-y-auto px-5 sm:px-8 lg:px-7 py-7">
        <div className="flex items-center justify-between gap-3">
          <h2 className="text-xl font-semibold">Script</h2>
          <button
            type="button"
            disabled={!edited || saving || incomplete}
            onClick={save}
            className="h-9 px-4 rounded border border-muted/60 font-medium disabled:opacity-50 hover:border-ink"
          >
            {saving ? "Saving…" : edited ? "Save changes" : "Saved"}
          </button>
        </div>
        <p className="mt-1 text-muted">
          {storyboard.generation_mode === "ai"
            ? "Written by a model and not checked."
            : "Put together from the paper’s own sentences."}
        </p>

        <ol className="mt-5 -mx-3">
          {storyboard.scenes.map((s, i) => (
            <li key={s.scene_id}>
              <button
                type="button"
                aria-current={i === current}
                onClick={() => setCurrent(i)}
                className={`w-full flex gap-3 px-3 py-2 rounded text-left ${
                  i === current ? "bg-surface-2 font-medium" : "text-muted hover:text-ink"
                }`}
              >
                <span className="w-4 shrink-0 tabular-nums">{i + 1}</span>
                <span className="flex-1 min-w-0 truncate">{s.title}</span>
              </button>
            </li>
          ))}
        </ol>

        <div key={`${paper.paper_id}-${scene.scene_id}-${storyboard.generation_mode}`} className="mt-6 pt-6 border-t border-border space-y-5">
          <label className="block text-muted">
            Title
            <input
              type="text"
              value={scene.title}
              onChange={(e) => changeScene({ title: e.target.value })}
              className={field}
            />
          </label>
          <div className="text-muted">
            Narration
            {spoken.map((text, i) => (
              <textarea
                key={i}
                aria-label={spoken.length > 1 ? `Narration, part ${i + 1}` : "Narration"}
                rows={5}
                value={text}
                onChange={(e) => changeSpoken(i, e.target.value)}
                className={`${field} ${i > 0 ? "!mt-2" : ""}`}
              />
            ))}
          </div>
          {scene.visual.equations.length > 0 && (
            <Lines
              label="Equations in LaTeX, one per line"
              value={scene.visual.equations}
              onChange={(equations) => changeVisual({ equations })}
            />
          )}
          {scene.visual.concept_split &&
            (["left", "right"] as const).map((side) => (
              <Lines
                key={side}
                label={`“${scene.visual.concept_split![side].heading}” on the slide, one point per line`}
                value={scene.visual.concept_split![side].items}
                onChange={(items) =>
                  changeVisual({
                    concept_split: {
                      ...scene.visual.concept_split!,
                      [side]: { ...scene.visual.concept_split![side], items },
                    },
                  })
                }
              />
            ))}
          {scene.visual.bullet_points.length > 0 && (
            <Lines
              label="Points on the slide, one per line"
              value={scene.visual.bullet_points}
              onChange={(bullet_points) => changeVisual({ bullet_points })}
            />
          )}
        </div>

        <div className="mt-8 pt-6 border-t border-border space-y-4">
          <label className="text-muted block">
            Slides{" "}
            <select
              value={storyboard.style_preset}
              onChange={(e) => change({ ...storyboard, style_preset: e.target.value as StylePreset })}
              className="ml-1 h-9 px-2 rounded border border-muted/70 bg-surface text-ink"
            >
              <option value="light">Light</option>
              <option value="dark">Dark</option>
            </select>
          </label>
          <p className="font-medium">Start the script again</p>
          {lengthPicker}
          <p className="flex flex-col items-start gap-2">
            <button type="button" disabled={writing} onClick={() => writeScript(false)} className={link}>
              From the paper’s sentences
            </button>
            <button type="button" disabled={writing} onClick={() => writeScript(true)} className={link}>
              {writing ? "Writing…" : `With ${model.model_name}`}
            </button>
          </p>
        </div>
      </section>
    </div>
  );
};
