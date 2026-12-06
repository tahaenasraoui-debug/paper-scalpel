import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  ChevronRight,
  FileUp,
  Loader2,
  Moon,
  Settings,
  Sun,
  ArrowUpRight,
} from "lucide-react";
import type { PaperSummary, TaskSettings } from "../types";

interface ObsidianMeshLandingProps {
  papers: PaperSummary[];
  settings: TaskSettings;
  theme: "dark" | "light";
  doctorReady: { manim: boolean; ffmpeg: boolean; latex: boolean };
  onToggleTheme: () => void;
  onOpenSettings: () => void;
  onIngestArxiv: (arxivIdOrUrl: string, stripRefs: boolean) => Promise<void>;
  onUploadPdf: (file: File, stripRefs: boolean) => Promise<void>;
  onSelectPaper: (paperId: string) => void;
}

const SUGGESTED_PAPERS = [
  { id: "1706.03762", label: "Transformers" },
  { id: "2305.14314", label: "QLoRA" },
  { id: "2205.14135", label: "FlashAttention" },
];

function seededRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const CrystallineWordmark: React.FC<{ theme: "dark" | "light" }> = ({ theme }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = 960;
    const h = 210;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Offscreen mask of "scalpel"
    const mask = document.createElement("canvas");
    mask.width = w;
    mask.height = h;
    const mctx = mask.getContext("2d");
    if (!mctx) return;
    mctx.fillStyle = "#000";
    mctx.fillRect(0, 0, w, h);
    mctx.fillStyle = "#fff";
    mctx.font = '700 172px "Geist", Georgia, serif';
    mctx.textAlign = "center";
    mctx.textBaseline = "middle";
    mctx.fillText(".scalpel", w / 2 - 6, h / 2 + 6);

    const imgData = mctx.getImageData(0, 0, w, h).data;
    const isInside = (x: number, y: number): boolean => {
      const ix = Math.max(0, Math.min(w - 1, Math.round(x)));
      const iy = Math.max(0, Math.min(h - 1, Math.round(y)));
      return imgData[(iy * w + ix) * 4] > 110;
    };

    const rand = seededRand(4242);
    const cell = 13;
    const cols = Math.ceil(w / cell) + 1;
    const rows = Math.ceil(h / cell) + 1;
    const pts: Array<{ x: number; y: number }> = [];

    for (let r = 0; r <= rows; r++) {
      for (let c = 0; c <= cols; c++) {
        pts.push({
          x: c * cell + (rand() - 0.5) * cell * 0.78,
          y: r * cell + (rand() - 0.5) * cell * 0.78,
        });
      }
    }

    const darkStones = ["#1e1c1a", "#262321", "#2f2a27", "#38322e", "#22201e"];
    const lightStones = ["#2c2a29", "#3b3735", "#4a4441", "#232120", "#554f4b"];
    const crimsons = ["#6b1414", "#841919", "#9e1c1c", "#b31b1b", "#571010"];

    const drawTri = (
      p1: { x: number; y: number },
      p2: { x: number; y: number },
      p3: { x: number; y: number }
    ) => {
      const cx = (p1.x + p2.x + p3.x) / 3;
      const cy = (p1.y + p2.y + p3.y) / 3;
      if (!isInside(cx, cy)) return;

      // Diagonal scalpel blade cut across the center-right ("l"/"p")
      const sliceDist = Math.abs((cx - 525) * 0.72 + (cy - 105) * 0.69);
      const isCrimsonSlice = sliceDist < 25;

      const palette = isCrimsonSlice
        ? crimsons
        : theme === "dark"
        ? darkStones
        : lightStones;
      const shade = palette[Math.floor(rand() * palette.length)];

      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.lineTo(p3.x, p3.y);
      ctx.closePath();
      ctx.fillStyle = shade;
      ctx.fill();
      ctx.strokeStyle = isCrimsonSlice
        ? "rgba(239, 68, 68, 0.25)"
        : theme === "dark"
        ? "rgba(255, 255, 255, 0.08)"
        : "rgba(0, 0, 0, 0.14)";
      ctx.lineWidth = 0.7;
      ctx.stroke();
    };

    const stride = cols + 1;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const a = pts[r * stride + c];
        const b = pts[r * stride + c + 1];
        const d = pts[(r + 1) * stride + c];
        const e = pts[(r + 1) * stride + c + 1];
        if (rand() > 0.5) {
          drawTri(a, b, e);
          drawTri(a, e, d);
        } else {
          drawTri(a, b, d);
          drawTri(b, e, d);
        }
      }
    }
  }, [theme]);

  return (
    <canvas
      ref={canvasRef}
      aria-label="Paper Scalpel crystalline wordmark"
      className="w-full max-w-[820px] h-auto mx-auto select-none pointer-events-none"
      style={{ aspectRatio: "960 / 210" }}
    />
  );
};

export const ObsidianMeshLanding: React.FC<ObsidianMeshLandingProps> = ({
  papers,
  settings,
  theme,
  doctorReady,
  onToggleTheme,
  onOpenSettings,
  onIngestArxiv,
  onUploadPdf,
  onSelectPaper,
}) => {
  const bgCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const pointerRef = useRef<{ x: number; y: number } | null>(null);

  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Full-viewport interactive wireframe mesh background
  useEffect(() => {
    const canvas = bgCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let raf = 0;
    let width = window.innerWidth;
    let height = window.innerHeight;
    let vertices: Array<{ x: number; y: number }> = [];
    let cols = 0;
    let rows = 0;

    const rebuildGrid = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const spacing = 58;
      cols = Math.ceil(width / spacing) + 2;
      rows = Math.ceil(height / spacing) + 2;
      const rand = seededRand(1337);
      vertices = [];
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          vertices.push({
            x: (c - 0.5) * spacing + (rand() - 0.5) * spacing * 0.65,
            y: (r - 0.5) * spacing + (rand() - 0.5) * spacing * 0.65,
          });
        }
      }
    };

    const draw = () => {
      ctx.clearRect(0, 0, width, height);
      const ptr = pointerRef.current;
      const baseStroke =
        theme === "dark" ? "rgba(255, 255, 255, 0.045)" : "rgba(17, 17, 19, 0.055)";

      const edge = (p1: { x: number; y: number }, p2: { x: number; y: number }) => {
        const mx = (p1.x + p2.x) * 0.5;
        const my = (p1.y + p2.y) * 0.5;
        if (ptr) {
          const dist = Math.hypot(mx - ptr.x, my - ptr.y);
          if (dist < 170) {
            const alpha = (1 - dist / 170) * 0.22;
            ctx.strokeStyle = `rgba(239, 68, 68, ${alpha.toFixed(3)})`;
          } else {
            ctx.strokeStyle = baseStroke;
          }
        } else {
          ctx.strokeStyle = baseStroke;
        }
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      };

      ctx.lineWidth = 0.7;
      for (let r = 0; r < rows - 1; r++) {
        for (let c = 0; c < cols - 1; c++) {
          const a = vertices[r * cols + c];
          const b = vertices[r * cols + c + 1];
          const d = vertices[(r + 1) * cols + c];
          const e = vertices[(r + 1) * cols + c + 1];
          edge(a, b);
          edge(a, d);
          edge(a, e);
        }
      }
    };

    rebuildGrid();
    draw();

    const onResize = () => {
      rebuildGrid();
      draw();
    };
    const onMove = (e: MouseEvent) => {
      pointerRef.current = { x: e.clientX, y: e.clientY };
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(draw);
    };

    window.addEventListener("resize", onResize);
    window.addEventListener("mousemove", onMove, { passive: true });
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("mousemove", onMove);
    };
  }, [theme]);

  const submitQuery = async (target: string) => {
    const val = target.trim();
    if (!val || loading) return;
    setLoading(true);
    setError("");
    try {
      await onIngestArxiv(val, settings.analysis.strip_references);
      setQuery("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleFileChange = async (file: File | undefined) => {
    if (!file || loading) return;
    setLoading(true);
    setError("");
    try {
      await onUploadPdf(file, settings.analysis.strip_references);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="relative min-h-screen w-full bg-canvas text-ink overflow-x-hidden flex flex-col">
      {/* Subtle Delaunay wireframe mesh */}
      <canvas
        ref={bgCanvasRef}
        aria-hidden="true"
        className="fixed inset-0 w-full h-full pointer-events-none"
      />

      {/* Floating translucent crystalline glass shards */}
      <div className="fixed inset-0 pointer-events-none overflow-hidden" aria-hidden="true">
        <svg
          viewBox="0 0 120 260"
          className="shard-float absolute left-[3%] top-[14%] w-24 sm:w-32 opacity-75"
        >
          <defs>
            <linearGradient id="sh-l" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="rgba(255,255,255,0.09)" />
              <stop offset="100%" stopColor="rgba(255,255,255,0.02)" />
            </linearGradient>
          </defs>
          <polygon
            points="12,18 96,4 110,235 4,248"
            fill="url(#sh-l)"
            stroke="rgba(255,255,255,0.16)"
            strokeWidth="1"
          />
          <line x1="12" y1="18" x2="96" y2="4" stroke="rgba(255,255,255,0.55)" strokeWidth="1.5" />
          <line x1="4" y1="248" x2="110" y2="235" stroke="rgba(255,255,255,0.45)" strokeWidth="1.5" />
        </svg>

        <svg
          viewBox="0 0 220 200"
          className="shard-float-slow absolute right-[4%] top-[22%] w-36 sm:w-52 opacity-75"
        >
          <defs>
            <linearGradient id="sh-r" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="rgba(255,255,255,0.09)" />
              <stop offset="100%" stopColor="rgba(255,255,255,0.02)" />
            </linearGradient>
          </defs>
          <polygon
            points="24,18 170,4 212,96 146,188 8,154"
            fill="url(#sh-r)"
            stroke="rgba(255,255,255,0.16)"
            strokeWidth="1"
          />
          <line x1="24" y1="18" x2="170" y2="4" stroke="rgba(255,255,255,0.5)" strokeWidth="1.5" />
          <line x1="8" y1="154" x2="146" y2="188" stroke="rgba(255,255,255,0.45)" strokeWidth="1.5" />
        </svg>

        <svg
          viewBox="0 0 180 120"
          className="shard-float hidden md:block absolute left-[48%] top-[52%] w-36 opacity-65"
        >
          <polygon
            points="10,20 155,8 172,76 34,108"
            fill="rgba(255,255,255,0.035)"
            stroke="rgba(255,255,255,0.14)"
            strokeWidth="1"
          />
          <line x1="10" y1="20" x2="155" y2="8" stroke="rgba(255,255,255,0.45)" strokeWidth="1.4" />
        </svg>
      </div>

      {/* Minimal Top Bar */}
      <header className="relative z-10 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-2 font-mono text-xs text-muted">
          <span className="inline-block w-2 h-2 rounded-full bg-primary" />
          <span className="text-ink font-medium">paper scalpel</span>
          <span className="text-muted/70">v2.0</span>
        </div>

        <div className="flex items-center gap-2">
          <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-border bg-surface/80 backdrop-blur font-mono text-[11px] text-muted">
            <Activity
              className={`w-3 h-3 ${
                doctorReady.manim && doctorReady.ffmpeg ? "text-accent" : "text-warn"
              }`}
            />
            <span>{doctorReady.manim && doctorReady.ffmpeg ? "ManimCE Ready" : "Canvas Mode"}</span>
          </div>

          <button
            type="button"
            onClick={onOpenSettings}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-border bg-surface/80 backdrop-blur hover:border-white/25 text-xs text-ink transition-colors cursor-pointer"
          >
            <Settings className="w-3.5 h-3.5 text-accent" />
            <span className="font-mono max-w-[140px] truncate">
              {settings.analysis.model_name}
            </span>
          </button>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label="Toggle color theme"
            className="p-1.5 rounded-md border border-border bg-surface/80 backdrop-blur text-muted hover:text-ink transition-colors cursor-pointer"
          >
            {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* Main Centered Hero */}
      <main className="relative z-10 flex-1 flex flex-col items-center justify-center px-4 pb-16 pt-4">
        <div className="w-full max-w-4xl text-center space-y-6">
          <CrystallineWordmark theme={theme} />

          <p className="max-w-xl mx-auto text-sm sm:text-base text-muted leading-relaxed">
            Paste any arXiv paper or PDF. Watch Paper Scalpel dissect its math into{" "}
            <span className="text-ink font-medium">citation-audited teardowns</span> and{" "}
            <span className="text-ink font-medium">Manim-powered</span> visual stories.
          </p>

          {/* Architectural Bracketed Input Bar */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              submitQuery(query);
            }}
            className="max-w-xl mx-auto flex items-center gap-2.5"
          >
            <span className="hidden sm:inline font-mono text-2xl font-light text-muted/40 select-none">
              [
            </span>

            <div className="flex-1 flex items-center gap-1.5 p-1.5 rounded-xl border border-border bg-surface/90 backdrop-blur-md shadow-2xl focus-within:border-white/30 transition-colors">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="1706.03762 (Attention Is All You Need)"
                aria-label="arXiv ID or URL"
                className="flex-1 bg-transparent px-3 py-2 text-xs sm:text-sm font-mono text-ink placeholder:text-muted/60 focus:outline-none"
              />

              <input
                ref={fileInputRef}
                type="file"
                accept="application/pdf,.pdf"
                className="hidden"
                onChange={(e) => handleFileChange(e.target.files?.[0])}
              />
              <button
                type="button"
                disabled={loading}
                onClick={() => fileInputRef.current?.click()}
                title="Upload local PDF"
                className="inline-flex items-center gap-1 px-2.5 py-2 rounded-lg border border-border bg-surface-2 hover:border-white/25 text-[11px] font-mono text-muted hover:text-ink transition-colors cursor-pointer"
              >
                <FileUp className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">PDF</span>
              </button>

              <button
                type="submit"
                disabled={loading || !query.trim()}
                aria-label="Visualize paper"
                className="p-2 rounded-lg border border-border bg-surface-2 hover:bg-primary hover:border-primary hover:text-on-primary disabled:opacity-45 text-ink transition-colors cursor-pointer"
              >
                {loading ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <ChevronRight className="w-4 h-4" />
                )}
              </button>
            </div>

            <span className="hidden sm:inline font-mono text-2xl font-light text-muted/40 select-none">
              ]
            </span>
          </form>

          {error && (
            <div className="max-w-xl mx-auto p-3 rounded-lg border border-danger/50 bg-danger/10 text-xs text-danger">
              {error}
            </div>
          )}

          {/* Try these pills */}
          <div className="flex flex-wrap items-center justify-center gap-2 pt-1 text-xs">
            <span className="text-muted mr-1">Try these:</span>
            {SUGGESTED_PAPERS.map((item) => (
              <button
                key={item.id}
                type="button"
                disabled={loading}
                onClick={() => submitQuery(item.id)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-border bg-surface/85 backdrop-blur hover:border-white/30 text-xs font-mono text-ink/90 transition-colors cursor-pointer disabled:opacity-50"
              >
                <span className="text-muted text-[10px]">◇</span>
                <span>{item.id}</span>
                <span className="text-muted">({item.label})</span>
              </button>
            ))}
          </div>

          {/* Existing Workspace Library Shelf */}
          {papers.length > 0 && (
            <div className="pt-8 max-w-3xl mx-auto text-left">
              <div className="flex items-center justify-between mb-2.5 px-1">
                <span className="font-mono text-[11px] uppercase tracking-wider text-muted">
                  Recent Dissections ({papers.length})
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2.5">
                {papers.slice(0, 6).map((p) => (
                  <button
                    key={p.paper_id}
                    type="button"
                    onClick={() => onSelectPaper(p.paper_id)}
                    className="group text-left p-3 rounded-lg border border-border bg-surface/80 backdrop-blur hover:border-white/25 transition-all cursor-pointer"
                  >
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <span className="font-mono text-[10px] text-accent">
                        {p.arxiv_id ? `arXiv:${p.arxiv_id}` : "PDF"}
                      </span>
                      <ArrowUpRight className="w-3.5 h-3.5 text-muted group-hover:text-ink transition-colors" />
                    </div>
                    <div className="text-xs font-medium text-ink line-clamp-2 leading-snug">
                      {p.title}
                    </div>
                    <div className="mt-2 font-mono text-[10px] text-muted">
                      {p.page_count}p · ~{p.tokens_cleaned.toLocaleString()} tok
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
};
