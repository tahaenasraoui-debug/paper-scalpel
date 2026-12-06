import React, { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import {
  Download,
  Pause,
  Play,
  RotateCcw,
  Volume2,
  VolumeX,
  Loader2,
} from "lucide-react";
import type { StoryboardScene, StylePreset, VideoStoryboard } from "../types";

interface WebManimCanvasProps {
  storyboard: VideoStoryboard;
  activeSceneIndex: number;
  onSceneIndexChange: (idx: number) => void;
}

const CANVAS_THEMES: Record<
  StylePreset,
  {
    bg: string;
    surface: string;
    border: string;
    text: string;
    muted: string;
    accent: string;
    barMuted: string;
  }
> = {
  "arxiv_obsidian": {
    bg: "#050506",
    surface: "#111114",
    border: "#26262C",
    text: "#F2F2F5",
    muted: "#8E8E98",
    accent: "#EF4444",
    barMuted: "#3F3F46",
  },
  "3b1b_dark": {
    bg: "#0E1512",
    surface: "#19211D",
    border: "#2A3A33",
    text: "#E7F6EF",
    muted: "#90A69B",
    accent: "#30B88B",
    barMuted: "#4B6358",
  },
  chalkboard: {
    bg: "#15201B",
    surface: "#1F2D27",
    border: "#33473E",
    text: "#F2F7F4",
    muted: "#A3B8AE",
    accent: "#5EEAD4",
    barMuted: "#52695F",
  },
  paper_light: {
    bg: "#F4FEFA",
    surface: "#E6F4EE",
    border: "#C0D8CD",
    text: "#131D19",
    muted: "#496157",
    accent: "#00835F",
    barMuted: "#7C9B8E",
  },
};

function easeOutCubic(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return 1 - Math.pow(1 - c, 3);
}

function drawCanvasSceneFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  scene: StoryboardScene,
  progress: number,
  preset: StylePreset
) {
  const th = CANVAS_THEMES[preset] || CANVAS_THEMES["3b1b_dark"];
  ctx.fillStyle = th.bg;
  ctx.fillRect(0, 0, w, h);

  // Subtle coordinate grid lines
  ctx.strokeStyle = th.border;
  ctx.globalAlpha = 0.22;
  ctx.lineWidth = 1;
  for (let gx = 80; gx < w; gx += 80) {
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, h);
    ctx.stroke();
  }
  for (let gy = 80; gy < h; gy += 80) {
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(w, gy);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // Header
  ctx.fillStyle = th.text;
  ctx.font = 'bold 34px "IBM Plex Sans", sans-serif';
  ctx.fillText(scene.title.slice(0, 52), 54, 68);

  if (scene.subtitle) {
    ctx.fillStyle = th.muted;
    ctx.font = '20px "IBM Plex Sans", sans-serif';
    ctx.fillText(scene.subtitle.slice(0, 76), 54, 100);
  }

  // Beat badge
  const badge = scene.beat_type.toUpperCase();
  ctx.font = 'bold 16px "JetBrains Mono", monospace';
  const bw = ctx.measureText(badge).width + 32;
  ctx.fillStyle = th.surface;
  ctx.strokeStyle = th.accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(w - 54 - bw, 34, bw, 36, 8);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = th.accent;
  ctx.fillText(badge, w - 54 - bw + 16, 58);

  // Header divider
  ctx.strokeStyle = th.border;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(54, 124);
  ctx.lineTo(w - 54, 124);
  ctx.stroke();

  let cursorY = 175;
  const vis = scene.visual;

  // Equations
  if (vis.equations.length > 0) {
    const eqAlpha = easeOutCubic(progress * 2.5);
    ctx.globalAlpha = eqAlpha;
    ctx.fillStyle = th.surface;
    ctx.strokeStyle = th.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(120, cursorY - 25, w - 240, 120, 12);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = th.text;
    ctx.font = '26px "JetBrains Mono", monospace';
    const eqText = vis.equations[0].replace(/\\(?:mathrm|text)\{([^}]*)\}/g, "$1");
    ctx.fillText(eqText.slice(0, 62), 160, cursorY + 42);
    ctx.globalAlpha = 1;
    cursorY += 130;
  }

  // Flow diagram
  if (vis.flow_nodes.length > 0) {
    const nodes = vis.flow_nodes.slice(0, 4);
    const gap = 46;
    const totalW = w - 120;
    const boxW = (totalW - gap * (nodes.length - 1)) / nodes.length;
    const boxH = 104;
    nodes.forEach((nd, i) => {
      const appear = easeOutCubic((progress - i * 0.1) * 3.0);
      if (appear <= 0) return;
      ctx.globalAlpha = appear;
      const x = 60 + i * (boxW + gap);
      ctx.fillStyle = th.surface;
      ctx.strokeStyle = i === Math.floor(nodes.length / 2) ? th.accent : th.border;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(x, cursorY, boxW, boxH, 10);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = th.text;
      ctx.font = 'bold 20px "IBM Plex Sans", sans-serif';
      ctx.fillText(nd.label.slice(0, 18), x + 16, cursorY + 42);
      if (nd.sublabel) {
        ctx.fillStyle = th.muted;
        ctx.font = '15px "JetBrains Mono", monospace';
        ctx.fillText(nd.sublabel.slice(0, 22), x + 16, cursorY + 72);
      }
      if (i < nodes.length - 1) {
        ctx.strokeStyle = th.accent;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(x + boxW + 6, cursorY + boxH / 2);
        ctx.lineTo(x + boxW + gap - 6, cursorY + boxH / 2);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    });
    cursorY += 145;
  }

  // Bar chart
  if (vis.chart_items.length > 0) {
    const items = vis.chart_items.slice(0, 6);
    const maxVal = Math.max(...items.map((it) => Math.abs(it.value)), 1);
    if (vis.chart_title) {
      ctx.fillStyle = th.muted;
      ctx.font = '20px "IBM Plex Sans", sans-serif';
      ctx.fillText(vis.chart_title, 70, cursorY);
      cursorY += 34;
    }
    items.forEach((it, idx) => {
      const grow = easeOutCubic((progress - idx * 0.08) * 2.4);
      const y = cursorY + idx * 54;
      ctx.fillStyle = it.highlight ? th.text : th.muted;
      ctx.font = `${it.highlight ? "bold " : ""}20px "IBM Plex Sans", sans-serif`;
      ctx.fillText(it.label.slice(0, 20), 70, y + 24);
      const barMaxW = w - 480;
      const bwItem = Math.max(12, (Math.abs(it.value) / maxVal) * barMaxW * grow);
      ctx.fillStyle = it.highlight ? th.accent : th.barMuted;
      ctx.fillRect(310, y + 4, bwItem, 28);
      ctx.fillStyle = th.text;
      ctx.font = '18px "JetBrains Mono", monospace';
      ctx.fillText(`${it.value}${it.unit ? " " + it.unit : ""}`, 326 + bwItem, y + 24);
    });
    cursorY += items.length * 54 + 16;
  }

  // Bullet points
  vis.bullet_points.slice(0, 4).forEach((bp, idx) => {
    const pAlpha = easeOutCubic((progress - idx * 0.14) * 3.0);
    if (pAlpha <= 0) return;
    ctx.globalAlpha = pAlpha;
    ctx.fillStyle = th.accent;
    ctx.font = 'bold 20px "JetBrains Mono", monospace';
    ctx.fillText(`0${idx + 1}`, 70, cursorY);
    ctx.fillStyle = th.text;
    ctx.font = '23px "IBM Plex Sans", sans-serif';
    ctx.fillText(bp.slice(0, 74), 120, cursorY);
    ctx.globalAlpha = 1;
    cursorY += 54;
  });

  // Callout
  if (vis.callout) {
    const cAlpha = easeOutCubic((progress - 0.35) * 2.5);
    ctx.globalAlpha = Math.max(0.1, cAlpha);
    ctx.fillStyle = th.surface;
    ctx.strokeStyle = th.accent;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.roundRect(70, h - 135, w - 140, 56, 10);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = th.text;
    ctx.font = '20px "IBM Plex Sans", sans-serif';
    ctx.fillText(vis.callout.slice(0, 86), 96, h - 101);
    ctx.globalAlpha = 1;
  }

  // Citation footer
  if (scene.citations.length > 0) {
    const label = `Grounded: ${scene.citations.slice(0, 4).join(" | ")}`;
    ctx.font = '15px "JetBrains Mono", monospace';
    const lw = ctx.measureText(label).width + 28;
    ctx.fillStyle = th.surface;
    ctx.strokeStyle = th.border;
    ctx.beginPath();
    ctx.roundRect(w - 54 - lw, h - 54, lw, 32, 6);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = th.muted;
    ctx.fillText(label, w - 54 - lw + 14, h - 33);
  }
}

export const WebManimCanvas: React.FC<WebManimCanvasProps> = ({
  storyboard,
  activeSceneIndex,
  onSceneIndexChange,
}) => {
  const [playing, setPlaying] = useState(false);
  const [sceneProgress, setSceneProgress] = useState(0.85);
  const [speakPreview, setSpeakPreview] = useState(false);
  const [exportingWebm, setExportingWebm] = useState(false);
  const rafRef = useRef<number | null>(null);
  const lastTickRef = useRef<number | null>(null);

  const scenes = storyboard.scenes;
  const safeIdx = Math.min(Math.max(0, activeSceneIndex), Math.max(0, scenes.length - 1));
  const scene = scenes[safeIdx];
  const th = CANVAS_THEMES[storyboard.style_preset] || CANVAS_THEMES["3b1b_dark"];

  // Optional Web Speech narration when playing
  useEffect(() => {
    if (!playing || !speakPreview || !scene || typeof window === "undefined" || !("speechSynthesis" in window)) {
      return;
    }
    window.speechSynthesis.cancel();
    const utt = new SpeechSynthesisUtterance(scene.narration);
    utt.rate = 1.05;
    window.speechSynthesis.speak(utt);
    return () => {
      window.speechSynthesis.cancel();
    };
  }, [playing, speakPreview, safeIdx, scene]);

  useEffect(() => {
    if (!playing || !scene) {
      lastTickRef.current = null;
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      return;
    }

    const step = (ts: number) => {
      if (lastTickRef.current === null) lastTickRef.current = ts;
      const dt = (ts - lastTickRef.current) / 1000;
      lastTickRef.current = ts;

      setSceneProgress((prev) => {
        const next = prev + dt / Math.max(3, scene.duration_sec);
        if (next >= 1) {
          if (safeIdx + 1 < scenes.length) {
            onSceneIndexChange(safeIdx + 1);
            return 0;
          }
          setPlaying(false);
          return 1;
        }
        return next;
      });
      rafRef.current = requestAnimationFrame(step);
    };

    rafRef.current = requestAnimationFrame(step);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [playing, safeIdx, scene, scenes.length, onSceneIndexChange]);

  const renderedEquations = useMemo(() => {
    if (!scene) return [];
    return scene.visual.equations.map((eq) => {
      try {
        return katex.renderToString(eq.replace(/^\$+|\$+$/g, ""), {
          displayMode: true,
          throwOnError: false,
          strict: false,
        });
      } catch {
        return eq;
      }
    });
  }, [scene]);

  const exportBrowserWebm = async () => {
    if (exportingWebm || scenes.length === 0) return;
    setExportingWebm(true);
    try {
      const canvas = document.createElement("canvas");
      canvas.width = 1280;
      canvas.height = 720;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("2D canvas context unavailable");

      const stream = canvas.captureStream(30);
      const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
        ? "video/webm;codecs=vp9"
        : "video/webm";
      const recorder = new MediaRecorder(stream, { mimeType: mime });
      const chunks: BlobPart[] = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunks.push(e.data);
      };

      const donePromise = new Promise<Blob>((resolve) => {
        recorder.onstop = () => resolve(new Blob(chunks, { type: "video/webm" }));
      });
      recorder.start();

      for (const sc of scenes) {
        const frames = Math.max(30, Math.round(Math.min(sc.duration_sec, 6) * 20));
        for (let f = 0; f <= frames; f++) {
          drawCanvasSceneFrame(
            ctx,
            1280,
            720,
            sc,
            f / frames,
            storyboard.style_preset
          );
          await new Promise((r) => setTimeout(r, 33));
        }
      }
      recorder.stop();
      const blob = await donePromise;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "paper_scalpel_browser_preview.webm";
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setExportingWebm(false);
    }
  };

  if (!scene) return null;

  const vis = scene.visual;
  const maxBar = Math.max(...vis.chart_items.map((c) => Math.abs(c.value)), 1);

  return (
    <div className="space-y-2.5">
      {/* Interactive 16:9 Stage */}
      <div
        className="relative w-full aspect-video rounded-lg border overflow-hidden flex flex-col justify-between p-5 select-none shadow-lg"
        style={{
          backgroundColor: th.bg,
          borderColor: th.border,
          color: th.text,
        }}
      >
        {/* Top Header */}
        <div
          className="pb-2.5 border-b flex items-start justify-between gap-3"
          style={{ borderColor: th.border }}
        >
          <div className="min-w-0">
            <h4 className="text-base sm:text-lg font-bold truncate" style={{ color: th.text }}>
              {scene.title}
            </h4>
            {scene.subtitle && (
              <p className="text-xs truncate" style={{ color: th.muted }}>
                {scene.subtitle}
              </p>
            )}
          </div>
          <span
            className="shrink-0 px-2 py-0.5 rounded border font-mono text-[10px] font-semibold uppercase"
            style={{
              backgroundColor: th.surface,
              borderColor: th.accent,
              color: th.accent,
            }}
          >
            {scene.beat_type}
          </span>
        </div>

        {/* Center Visual Stage */}
        <div className="flex-1 flex flex-col justify-center gap-3 py-2 overflow-hidden">
          {/* Equations */}
          {renderedEquations.length > 0 && (
            <div
              className="mx-auto w-full max-w-2xl px-4 py-2.5 rounded-lg border transition-all duration-500 overflow-x-auto"
              style={{
                backgroundColor: th.surface,
                borderColor: th.accent,
                opacity: easeOutCubic(sceneProgress * 2.5),
                transform: `translateY(${(1 - easeOutCubic(sceneProgress * 2.5)) * 10}px)`,
              }}
            >
              {renderedEquations.map((html, idx) => (
                <div
                  key={idx}
                  className="text-center text-sm sm:text-base"
                  dangerouslySetInnerHTML={{ __html: html }}
                />
              ))}
            </div>
          )}

          {/* Flow Diagram */}
          {vis.flow_nodes.length > 0 && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 items-center">
              {vis.flow_nodes.slice(0, 4).map((nd, idx) => {
                const reveal = easeOutCubic((sceneProgress - idx * 0.12) * 3.0);
                return (
                  <div
                    key={nd.id}
                    className="p-2.5 rounded-md border text-center transition-all"
                    style={{
                      backgroundColor: th.surface,
                      borderColor:
                        idx === Math.floor(vis.flow_nodes.length / 2) ? th.accent : th.border,
                      opacity: reveal,
                      transform: `translateY(${(1 - reveal) * 12}px)`,
                    }}
                  >
                    <div className="text-xs font-semibold truncate">{nd.label}</div>
                    {nd.sublabel && (
                      <div
                        className="font-mono text-[10px] truncate mt-0.5"
                        style={{ color: th.muted }}
                      >
                        {nd.sublabel}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {/* Benchmark Bars */}
          {vis.chart_items.length > 0 && (
            <div className="space-y-1.5 max-w-2xl mx-auto w-full">
              {vis.chart_title && (
                <div className="text-[11px] font-medium text-center" style={{ color: th.muted }}>
                  {vis.chart_title}
                </div>
              )}
              {vis.chart_items.slice(0, 5).map((it, idx) => {
                const grow = easeOutCubic((sceneProgress - idx * 0.08) * 2.6);
                const pct = Math.max(4, (Math.abs(it.value) / maxBar) * 100 * grow);
                return (
                  <div key={idx} className="flex items-center gap-2 text-xs">
                    <span
                      className="w-32 text-right truncate font-medium"
                      style={{ color: it.highlight ? th.text : th.muted }}
                    >
                      {it.label}
                    </span>
                    <div className="flex-1 h-4 rounded-sm overflow-hidden bg-black/15">
                      <div
                        className="h-full rounded-sm transition-all"
                        style={{
                          width: `${pct}%`,
                          backgroundColor: it.highlight ? th.accent : th.barMuted,
                        }}
                      />
                    </div>
                    <span className="w-20 font-mono text-[11px]">
                      {it.value}
                      {it.unit ? ` ${it.unit}` : ""}
                    </span>
                  </div>
                );
              })}
            </div>
          )}

          {/* Bullet Points */}
          {vis.bullet_points.length > 0 && (
            <ul className="space-y-1.5 max-w-2xl mx-auto w-full">
              {vis.bullet_points.slice(0, 4).map((bp, idx) => {
                const reveal = easeOutCubic((sceneProgress - idx * 0.15) * 3.0);
                return (
                  <li
                    key={idx}
                    className="flex items-start gap-2.5 text-xs sm:text-sm"
                    style={{
                      opacity: reveal,
                      transform: `translateX(${(1 - reveal) * 14}px)`,
                    }}
                  >
                    <span className="font-mono text-xs font-bold mt-0.5" style={{ color: th.accent }}>
                      0{idx + 1}
                    </span>
                    <span>{bp}</span>
                  </li>
                );
              })}
            </ul>
          )}

          {/* Callout */}
          {vis.callout && (
            <div
              className="mx-auto max-w-xl px-3.5 py-2 rounded-md border text-xs text-center"
              style={{
                backgroundColor: th.surface,
                borderColor: th.accent,
                opacity: easeOutCubic((sceneProgress - 0.3) * 2.5),
              }}
            >
              {vis.callout}
            </div>
          )}
        </div>

        {/* Bottom Caption + Citation Watermark */}
        <div className="pt-2 flex items-end justify-between gap-3">
          <p className="text-[11px] line-clamp-2 max-w-[70%]" style={{ color: th.muted }}>
            {scene.narration}
          </p>
          {scene.citations.length > 0 && (
            <span
              className="shrink-0 px-2 py-0.5 rounded border font-mono text-[10px]"
              style={{
                backgroundColor: th.surface,
                borderColor: th.border,
                color: th.muted,
              }}
            >
              Grounded: {scene.citations.slice(0, 3).join(" | ")}
            </span>
          )}
        </div>
      </div>

      {/* Player Controls + Timeline */}
      <div className="p-2.5 rounded-md border border-border bg-canvas flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              if (!playing && sceneProgress >= 0.99) setSceneProgress(0);
              setPlaying((p) => !p);
            }}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-primary text-on-primary text-xs font-medium cursor-pointer"
          >
            {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{playing ? "Pause" : "Preview"}</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              onSceneIndexChange(0);
              setSceneProgress(0);
            }}
            aria-label="Restart preview"
            className="p-1.5 rounded border border-border text-muted hover:text-ink cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setSpeakPreview((s) => !s)}
            title="Toggle browser voice preview"
            className={`p-1.5 rounded border cursor-pointer ${
              speakPreview
                ? "border-accent text-accent bg-primary/10"
                : "border-border text-muted hover:text-ink"
            }`}
          >
            {speakPreview ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
          </button>
        </div>

        {/* Scene Chapter Selector */}
        <div className="flex items-center gap-1 overflow-x-auto">
          {scenes.map((sc, idx) => (
            <button
              key={sc.scene_id}
              type="button"
              onClick={() => {
                onSceneIndexChange(idx);
                setSceneProgress(0.85);
              }}
              className={`px-2 py-1 rounded font-mono text-[10px] border cursor-pointer ${
                idx === safeIdx
                  ? "border-accent bg-primary/20 text-accent"
                  : "border-border text-muted hover:text-ink"
              }`}
            >
              S{idx + 1}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <input
            type="range"
            aria-label="Scene progress scrubber"
            min={0}
            max={1}
            step={0.02}
            value={sceneProgress}
            onChange={(e) => {
              setPlaying(false);
              setSceneProgress(Number(e.target.value));
            }}
            className="w-24 accent-primary"
          />
          <button
            type="button"
            disabled={exportingWebm}
            onClick={exportBrowserWebm}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-border bg-surface hover:border-accent text-[11px] text-ink cursor-pointer disabled:opacity-50"
          >
            {exportingWebm ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Download className="w-3 h-3" />
            )}
            <span>WebM</span>
          </button>
        </div>
      </div>
    </div>
  );
};
