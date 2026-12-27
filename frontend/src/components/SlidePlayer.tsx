import React, { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, RotateCcw, Volume2, VolumeX } from "lucide-react";
import { latexHtml } from "../latex";
import type { CurveSeries, StoryboardScene, StylePreset, VideoStoryboard } from "../types";

interface SlidePlayerProps {
  storyboard: VideoStoryboard;
  sceneIndex: number;
  onSceneIndexChange: (idx: number) => void;
}

interface SlideColors {
  page: string;
  ink: string;
  muted: string;
  line: string;
  blue: string;
  soft: string;
  block: string;
}

/* The same colours as PALETTES in paper_scalpel/video/scene_kit.py, so the preview matches the video. */
const COLORS: Record<StylePreset, SlideColors> = {
  light: { page: "#ffffff", ink: "#161b22", muted: "#545f6b", line: "#c4ccd4", blue: "#1854b0", soft: "#a9b4bf", block: "#eef1f4" },
  dark: { page: "#1b2026", ink: "#e9edf1", muted: "#a4afbb", line: "#48525e", blue: "#8ab8ff", soft: "#66727f", block: "#262c34" },
};

const SANS = '"Schibsted Grotesk Variable", sans-serif';

const ease = (t: number) => 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3);

const plain = (raw: string) =>
  (raw || "")
    .replace(/\\[a-zA-Z]+\*?\{([^{}]*)\}/g, "$1")
    .replace(/\\[a-zA-Z]+\*?/g, " ")
    .replace(/[{}\\$~`#*]/g, " ")
    .replace(/\s+/g, " ")
    .trim();

function captionAt(scene: StoryboardScene, progress: number): string {
  const beats = scene.beats ?? [];
  if (beats.length === 0) return plain(scene.narration);
  return plain(beats[Math.min(beats.length - 1, Math.floor(Math.max(0, progress) * beats.length))].narration);
}

function visualKind(scene: StoryboardScene): string {
  const v = scene.visual;
  if (v.visual_kind && v.visual_kind !== "auto") return v.visual_kind;
  if (v.concept_split) return "concept_split";
  if (v.matrix_grid) return "matrix_grid";
  if (v.scaling_curve) return "scaling_curve";
  if (v.equations.length > 0) return "equation_walkthrough";
  if (v.flow_nodes.length > 0) return "dataflow_packets";
  if (v.chart_items.length > 0) return "benchmark_bars";
  return "key_takeaways";
}

function curveY(kind: string, x: number): number {
  if (kind === "quadratic") return Math.min(9.8, 0.098 * x * x);
  if (kind === "log") return Math.min(9.8, 1.85 * Math.log1p(x));
  if (kind === "sqrt") return Math.min(9.8, 2.2 * Math.sqrt(x));
  if (kind === "sublinear") return Math.min(9.8, 1.15 * Math.pow(x, 0.65));
  return Math.min(9.8, 0.45 * x + 0.35);
}

const curvePoints = (kind: string, shown: number) =>
  Array.from({ length: Math.max(2, Math.floor(40 * shown)) + 1 }, (_, i) => {
    const x = 0.2 + (9.4 * i) / 40;
    return [x / 10, curveY(kind, x) / 10] as const;
  });

const gridSize = (scene: StoryboardScene) => ({
  rows: Math.min(6, Math.max(3, scene.visual.matrix_grid?.rows ?? 4)),
  cols: Math.min(8, Math.max(4, scene.visual.matrix_grid?.cols ?? 6)),
});

/** The slide as drawn into the downloadable preview, at 1280 by 720. */
function drawSlide(ctx: CanvasRenderingContext2D, scene: StoryboardScene, progress: number, c: SlideColors) {
  const left = 48;
  const v = scene.visual;
  const kind = visualKind(scene);
  const write = (text: string, x: number, y: number, size: number, color: string, weight = 400) => {
    ctx.fillStyle = color;
    ctx.font = `${weight} ${size}px ${SANS}`;
    ctx.fillText(text, x, y);
  };
  const wrap = (text: string, x: number, y: number, width: number, size: number, color: string, weight = 400) => {
    ctx.font = `${weight} ${size}px ${SANS}`;
    let line = "";
    for (const word of text.split(" ")) {
      if (line && ctx.measureText(`${line} ${word}`).width > width) {
        write(line, x, y, size, color, weight);
        y += size * 1.35;
        line = word;
      } else line = line ? `${line} ${word}` : word;
    }
    write(line, x, y, size, color, weight);
    return y + size * 1.35;
  };

  ctx.globalAlpha = 1;
  ctx.fillStyle = c.page;
  ctx.fillRect(0, 0, 1280, 720);
  write(scene.title.slice(0, 60), left, 78, 38, c.ink, 700);
  if (scene.subtitle) write(scene.subtitle.slice(0, 90), left, 114, 22, c.muted);

  if (kind === "concept_split" && v.concept_split) {
    [v.concept_split.left, v.concept_split.right].forEach((side, i) => {
      ctx.globalAlpha = ease((progress - i * 0.33) * 3);
      const x = i === 0 ? left : 690;
      let y = wrap(side.heading, x, 220, 520, 28, i === 0 ? c.muted : c.blue, 700) + 20;
      side.items.slice(0, 3).forEach((item) => {
        y = wrap(item, x, y, 520, 24, c.ink) + 14;
      });
    });
  } else if (kind === "matrix_grid" && v.matrix_grid) {
    const { rows, cols } = gridSize(scene);
    const done = progress >= 0.45;
    for (let r = 0; r < rows; r++)
      for (let k = 0; k < cols; k++) {
        ctx.fillStyle = done ? c.blue : (r + k * 2) % 5 === 1 ? c.ink : c.soft;
        ctx.fillRect(left + k * 58, 190 + r * 58, 50, 50);
      }
    wrap((done ? v.matrix_grid.after_caption : v.matrix_grid.before_caption) ?? "", 600, 230, 600, 26, c.ink);
  } else if (kind === "scaling_curve" && v.scaling_curve) {
    ctx.strokeStyle = c.muted;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(100, 190);
    ctx.lineTo(100, 560);
    ctx.lineTo(1000, 560);
    ctx.stroke();
    v.scaling_curve.series.slice(0, 3).forEach((s, i) => {
      const shown = ease((progress - i * 0.25) * 2.2);
      if (shown <= 0) return;
      ctx.strokeStyle = s.highlight ? c.blue : c.soft;
      ctx.lineWidth = 4;
      ctx.beginPath();
      curvePoints(s.kind, shown).forEach(([x, y], n) => ctx[n ? "lineTo" : "moveTo"](100 + x * 900, 560 - y * 370));
      ctx.stroke();
      write(s.label, 1010, 220 + i * 34, 22, s.highlight ? c.blue : c.muted, 600);
    });
  } else if (kind === "equation_walkthrough") {
    ctx.globalAlpha = ease(progress * 2.5);
    let y = wrap(v.equations[0] ?? "", left, 260, 1180, 28, c.ink) + 50;
    ctx.globalAlpha = 1;
    (v.equation_steps ?? []).slice(0, 3).forEach((st) => {
      write(plain(st.symbol), left, y, 26, c.blue, 700);
      y = wrap(st.meaning, left + 170, y, 960, 24, c.ink) + 12;
    });
  } else if (kind === "dataflow_packets") {
    v.flow_nodes.slice(0, 4).forEach((node, i) => {
      ctx.globalAlpha = ease((progress - i * 0.12) * 3);
      const x = left + i * 305;
      ctx.fillStyle = c.block;
      ctx.fillRect(x, 270, 255, 170);
      if (i > 0) write("→", x - 39, 364, 28, c.blue);
      wrap(node.label, x + 18, 312, 220, 24, c.ink, 600);
    });
  } else if (kind === "benchmark_bars") {
    const items = v.chart_items.slice(0, 6);
    const max = Math.max(...items.map((it) => Math.abs(it.value))) || 1;
    const singled = items.some((it) => it.highlight);
    items.forEach((it, i) => {
      const y = 200 + i * 62;
      const width = Math.max(4, (Math.abs(it.value) / max) * 700 * ease((progress - i * 0.08) * 2.5));
      write(it.label.slice(0, 26), left, y + 24, 23, c.ink);
      ctx.fillStyle = it.highlight || !singled ? c.blue : c.soft;
      ctx.fillRect(360, y, width, 34);
      write(`${it.value}${it.unit ? ` ${it.unit}` : ""}`, 374 + width, y + 25, 23, c.ink, 600);
    });
  } else {
    let y = 210;
    v.bullet_points.slice(0, 4).forEach((point, i) => {
      ctx.globalAlpha = ease((progress - i * 0.15) * 3);
      y = wrap(point, left, y, 1150, 30, c.ink) + 26;
    });
  }
  ctx.globalAlpha = 1;
  write(captionAt(scene, progress).slice(0, 96), left, 684, 20, c.muted);
}

const Tex: React.FC<{ latex: string }> = ({ latex }) => {
  const html = useMemo(() => latexHtml(latex), [latex]);
  return <div dangerouslySetInnerHTML={{ __html: html }} />;
};

const Visual: React.FC<{ scene: StoryboardScene; at: number; c: SlideColors }> = ({ scene, at, c }) => {
  const v = scene.visual;
  const show = (order: number, gap = 0.14) => ({ opacity: ease((at - order * gap) * 3) });

  switch (visualKind(scene)) {
    case "concept_split":
      return (
        <div className="grid grid-cols-2 gap-[3em]">
          {[v.concept_split!.left, v.concept_split!.right].map((side, i) => (
            <div key={i} style={show(i, 0.33)}>
              <p className="text-[1.35em] font-bold leading-tight" style={{ color: i === 0 ? c.muted : c.blue }}>
                {side.heading}
              </p>
              {side.items.slice(0, 3).map((item) => (
                <p key={item} className="mt-[0.8em] text-[1.12em] leading-snug">
                  {item}
                </p>
              ))}
            </div>
          ))}
        </div>
      );
    case "matrix_grid": {
      const { rows, cols } = gridSize(scene);
      const done = at >= 0.45;
      return (
        <div className="flex items-center gap-[3em]">
          <div className="grid gap-[0.3em]" style={{ gridTemplateColumns: `repeat(${cols}, 2.2em)` }}>
            {Array.from({ length: rows * cols }, (_, i) => (
              <span
                key={i}
                className="h-[2.2em] transition-colors duration-300"
                style={{
                  backgroundColor: done ? c.blue : (Math.floor(i / cols) + (i % cols) * 2) % 5 === 1 ? c.ink : c.soft,
                }}
              />
            ))}
          </div>
          <p className="text-[1.2em] leading-snug">
            {done ? v.matrix_grid?.after_caption : v.matrix_grid?.before_caption}
          </p>
        </div>
      );
    }
    case "scaling_curve":
      return (
        <svg viewBox="0 0 480 170" className="w-full h-full" fontSize="9" fontFamily="inherit">
          <path d="M30 8V145H390" fill="none" stroke={c.muted} />
          <text x="210" y="160" textAnchor="middle" fill={c.muted}>
            {v.scaling_curve?.x_label}
          </text>
          {(v.scaling_curve?.series ?? []).slice(0, 3).map((s: CurveSeries, i) => {
            const color = s.highlight ? c.blue : c.soft;
            return (
              <g key={s.label}>
                <polyline
                  fill="none"
                  stroke={color}
                  strokeWidth="2"
                  points={curvePoints(s.kind, ease((at - i * 0.2) * 2.5))
                    .map(([x, y]) => `${30 + x * 360},${145 - y * 135}`)
                    .join(" ")}
                />
                <rect x="398" y={14 + i * 15} width="7" height="7" fill={color} />
                <text x="409" y={21 + i * 15} fill={c.ink}>
                  {s.label}
                </text>
              </g>
            );
          })}
        </svg>
      );
    case "equation_walkthrough":
      return (
        <div>
          <div className="text-[1.45em] overflow-hidden" style={show(0)}>
            {v.equations.slice(0, 2).map((eq) => (
              <Tex key={eq} latex={eq} />
            ))}
          </div>
          <dl className="mt-[1.4em] grid grid-cols-3 gap-[1.6em]">
            {(v.equation_steps ?? []).slice(0, 3).map((st, i) => (
              <div key={st.symbol} style={show(i + 2)}>
                <dt className="font-bold text-[1.15em]" style={{ color: c.blue }}>
                  {plain(st.symbol) || st.symbol}
                </dt>
                <dd className="mt-[0.2em] leading-snug">{st.meaning}</dd>
              </div>
            ))}
          </dl>
        </div>
      );
    case "dataflow_packets":
      return (
        <ol className="flex items-stretch">
          {v.flow_nodes.slice(0, 4).map((node, i) => (
            <li key={node.id} className="flex-1 min-w-0 flex items-center" style={show(i)}>
              {i > 0 && (
                <svg viewBox="0 0 40 12" className="w-[2em] shrink-0 mx-[0.35em]" aria-hidden="true">
                  <path d="M0 6H31" stroke={c.blue} strokeWidth="2" />
                  <path d="M30 1L40 6L30 11Z" fill={c.blue} />
                </svg>
              )}
              <span
                className="flex-1 min-w-0 self-stretch flex flex-col justify-center p-[0.8em] min-h-[6.5em] text-[0.95em]"
                style={{ backgroundColor: c.block }}
              >
                <span className="font-semibold leading-snug">{node.label}</span>
                {node.sublabel && <span style={{ color: c.muted }}>{node.sublabel}</span>}
              </span>
            </li>
          ))}
        </ol>
      );
    case "benchmark_bars": {
      const items = v.chart_items.slice(0, 6);
      const max = Math.max(...items.map((it) => Math.abs(it.value))) || 1;
      const singled = items.some((it) => it.highlight);
      return (
        <div className="grid gap-y-[0.55em] gap-x-[1em] items-center" style={{ gridTemplateColumns: "auto 1fr" }}>
          {items.map((it, i) => (
            <React.Fragment key={i}>
              <span className="max-w-[16em] truncate">{it.label}</span>
              <span className="flex items-center gap-[0.6em]">
                <span
                  className="h-[1.3em] rounded-r-[0.2em]"
                  style={{
                    width: `${(Math.abs(it.value) / max) * 82 * ease((at - i * 0.08) * 2.6)}%`,
                    backgroundColor: it.highlight || !singled ? c.blue : c.soft,
                  }}
                />
                <span className="font-semibold whitespace-nowrap">
                  {it.value}
                  {it.unit ? ` ${it.unit}` : ""}
                </span>
              </span>
            </React.Fragment>
          ))}
        </div>
      );
    }
    default:
      return (
        <div className="space-y-[1em]">
          {v.bullet_points.slice(0, 4).map((point, i) => (
            <p key={point} className="text-[1.35em] leading-snug" style={show(i, 0.15)}>
              {point}
            </p>
          ))}
          {v.callout && (
            <p className="border-l-[0.25em] pl-[0.8em] leading-snug" style={{ borderColor: c.blue }}>
              {v.callout}
            </p>
          )}
        </div>
      );
  }
};

export const SlidePlayer: React.FC<SlidePlayerProps> = ({ storyboard, sceneIndex, onSceneIndexChange }) => {
  const [playing, setPlaying] = useState(false);
  const [at, setAt] = useState(1);
  const [voice, setVoice] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const stepping = useRef(false);

  const { scenes } = storyboard;
  const idx = Math.max(0, Math.min(sceneIndex, scenes.length - 1));
  const scene = scenes[idx] as StoryboardScene | undefined;
  const colors = COLORS[storyboard.style_preset] ?? COLORS.light;

  // A scene picked by hand is shown complete; one reached by playing starts empty.
  useEffect(() => {
    setAt(stepping.current ? 0 : 1);
    stepping.current = false;
  }, [idx]);

  useEffect(() => {
    if (!playing || !voice || !scene || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(plain(scene.narration)));
    return () => window.speechSynthesis.cancel();
  }, [playing, voice, scene]);

  useEffect(() => {
    if (!playing || !scene) return;
    let frame = 0;
    let last: number | null = null;
    const tick = (now: number) => {
      const passed = last === null ? 0 : (now - last) / 1000;
      last = now;
      setAt((prev) => Math.min(1, prev + passed / Math.max(3, scene.duration_sec)));
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, scene]);

  useEffect(() => {
    if (!playing || at < 1) return;
    if (idx + 1 < scenes.length) {
      stepping.current = true;
      onSceneIndexChange(idx + 1);
    } else setPlaying(false);
  }, [playing, at, idx, scenes.length, onSceneIndexChange]);

  const savePreview = async () => {
    setSaving(true);
    setError("");
    try {
      const canvas = document.createElement("canvas");
      canvas.width = 1280;
      canvas.height = 720;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("This browser can’t draw the preview.");
      const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: "video/webm" });
      const chunks: BlobPart[] = [];
      recorder.ondataavailable = (e) => chunks.push(e.data);
      const stopped = new Promise((resolve) => (recorder.onstop = resolve));
      recorder.start();
      for (const sc of scenes) {
        const frames = Math.round(Math.min(sc.duration_sec, 6) * 30);
        for (let f = 0; f <= frames; f++) {
          drawSlide(ctx, sc, f / frames, colors);
          await new Promise((r) => setTimeout(r, 33));
        }
      }
      recorder.stop();
      await stopped;
      const url = URL.createObjectURL(new Blob(chunks, { type: "video/webm" }));
      const a = document.createElement("a");
      a.href = url;
      a.download = "paper-scalpel-preview.webm";
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  if (!scene) return null;
  const icon = "p-2 text-muted hover:text-ink";

  return (
    <div>
      <div className="shadow-[0_1px_3px_rgb(0_0_0/.3)]" style={{ containerType: "inline-size" }}>
        <div
          className="aspect-video overflow-hidden flex flex-col p-[2em]"
          style={{ fontSize: "2cqw", backgroundColor: colors.page, color: colors.ink }}
        >
          <h3 className="text-[1.7em] font-bold leading-tight tracking-tight truncate">{scene.title}</h3>
          {scene.subtitle && (
            <p className="mt-[0.2em] text-[1.05em] truncate" style={{ color: colors.muted }}>
              {scene.subtitle}
            </p>
          )}
          <div className="flex-1 min-h-0 flex flex-col justify-center py-[1em]">
            <Visual scene={scene} at={at} c={colors} />
          </div>
          <div className="flex items-end justify-between gap-[2em]">
            <p className="line-clamp-2 leading-snug" style={{ color: colors.muted }}>
              {captionAt(scene, at)}
            </p>
            {scene.citations.length > 0 && (
              <p className="shrink-0 underline underline-offset-4" style={{ color: colors.blue }}>
                {scene.citations.slice(0, 3).join(", ")}
              </p>
            )}
          </div>
        </div>
      </div>

      <div className="mt-3 flex items-center gap-1">
        <button
          type="button"
          onClick={() => {
            if (!playing && at >= 1) setAt(0);
            setPlaying((p) => !p);
          }}
          aria-label={playing ? "Pause" : "Play"}
          title={playing ? "Pause" : "Play"}
          className="p-2 text-primary"
        >
          {playing ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5" />}
        </button>
        <button
          type="button"
          onClick={() => {
            setPlaying(false);
            onSceneIndexChange(0);
          }}
          aria-label="Back to the first scene"
          title="Back to the first scene"
          className={icon}
        >
          <RotateCcw className="w-[18px] h-[18px]" />
        </button>
        <button
          type="button"
          aria-pressed={voice}
          onClick={() => setVoice((on) => !on)}
          aria-label="Read the narration aloud"
          title="Read the narration aloud"
          className={voice ? "p-2 text-primary" : icon}
        >
          {voice ? <Volume2 className="w-[18px] h-[18px]" /> : <VolumeX className="w-[18px] h-[18px]" />}
        </button>
        <input
          type="range"
          aria-label="Position in this scene"
          min={0}
          max={1}
          step={0.01}
          value={at}
          onChange={(e) => {
            setPlaying(false);
            setAt(Number(e.target.value));
          }}
          className="flex-1 min-w-0 mx-2 accent-primary"
        />
        <span className="text-sm text-muted whitespace-nowrap">
          {idx + 1} of {scenes.length}
        </span>
        <button
          type="button"
          disabled={saving}
          onClick={savePreview}
          title="Saves a silent WebM of these slides, made in the browser"
          className="hidden sm:block ml-3 text-sm text-primary hover:underline underline-offset-4 disabled:opacity-50"
        >
          {saving ? "Saving…" : "Save preview"}
        </button>
      </div>
      {error && (
        <p role="alert" className="mt-2 text-danger">
          {error}
        </p>
      )}
    </div>
  );
};
