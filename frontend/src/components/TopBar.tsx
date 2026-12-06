import React from "react";
import {
  FilePlus2,
  Moon,
  Settings,
  Sun,
  Trash2,
  Activity,
  ChevronDown,
} from "lucide-react";
import type { PaperSummary, TaskSettings } from "../types";

interface TopBarProps {
  papers: PaperSummary[];
  activePaperId: string | null;
  onSelectPaper: (paperId: string) => void;
  onDeletePaper: (paperId: string) => void;
  onOpenIngest: () => void;
  onOpenSettings: () => void;
  settings: TaskSettings;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  doctorReady: { manim: boolean; ffmpeg: boolean; latex: boolean };
}

export const TopBar: React.FC<TopBarProps> = ({
  papers,
  activePaperId,
  onSelectPaper,
  onDeletePaper,
  onOpenIngest,
  onOpenSettings,
  settings,
  theme,
  onToggleTheme,
  doctorReady,
}) => {
  const activePaper = papers.find((p) => p.paper_id === activePaperId);

  return (
    <header className="h-14 shrink-0 border-b border-border bg-surface px-4 flex items-center justify-between gap-3">
      <div className="flex items-center gap-3 min-w-0">
        {/* Custom Geometric Scalpel SVG Logo */}
        <div className="flex items-center gap-2.5 shrink-0">
          <svg
            width="28"
            height="28"
            viewBox="0 0 28 28"
            fill="none"
            aria-hidden="true"
            className="shrink-0"
          >
            <rect
              x="1"
              y="1"
              width="26"
              height="26"
              rx="6"
              fill="var(--surface-2)"
              stroke="var(--accent)"
              strokeWidth="1.5"
            />
            <path
              d="M7 20L14 13M14 13L19.5 7.5C20.3 6.7 21.5 7.3 21.2 8.4L19.4 14.5C19.1 15.4 18.4 16.1 17.5 16.4L14 13Z"
              stroke="var(--accent)"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <line
              x1="6.5"
              y1="21.5"
              x2="10.5"
              y2="21.5"
              stroke="var(--text)"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
          <div>
            <div className="flex items-center gap-1.5">
              <span className="font-semibold text-sm tracking-tight text-ink">
                Paper Scalpel
              </span>
              <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-primary/20 text-accent border border-accent/30">
                v2.0
              </span>
            </div>
          </div>
        </div>

        {/* Paper Library Selector */}
        <div className="hidden md:flex items-center gap-1.5 ml-2 min-w-0">
          <div className="relative">
            <select
              aria-label="Select paper from library"
              value={activePaperId || ""}
              onChange={(e) => e.target.value && onSelectPaper(e.target.value)}
              className="appearance-none bg-canvas border border-border rounded-md pl-3 pr-8 py-1.5 text-xs text-ink max-w-[320px] truncate cursor-pointer hover:border-accent/60 transition-colors"
            >
              {papers.length === 0 && <option value="">No papers loaded</option>}
              {papers.map((p) => (
                <option key={p.paper_id} value={p.paper_id}>
                  {p.arxiv_id ? `[${p.arxiv_id}] ` : ""}
                  {p.title}
                </option>
              ))}
            </select>
            <ChevronDown className="w-3.5 h-3.5 text-muted pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2" />
          </div>
          {activePaper && (
            <button
              type="button"
              onClick={() => onDeletePaper(activePaper.paper_id)}
              title="Remove paper from workspace"
              className="p-1.5 rounded-md border border-border bg-canvas text-muted hover:text-danger hover:border-danger/50 transition-colors cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        {/* Toolchain Readiness Pill */}
        <div
          className="hidden lg:flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-border bg-canvas font-mono text-[11px] text-muted"
          title={`Manim: ${doctorReady.manim ? "ready" : "missing"} | LaTeX: ${
            doctorReady.latex ? "ready" : "missing"
          } | FFmpeg: ${doctorReady.ffmpeg ? "ready" : "missing"}`}
        >
          <Activity
            className={`w-3.5 h-3.5 ${
              doctorReady.manim && doctorReady.ffmpeg ? "text-accent" : "text-warn"
            }`}
          />
          <span>
            {doctorReady.manim && doctorReady.ffmpeg ? "ManimCE Ready" : "Canvas Mode"}
          </span>
        </div>

        {/* Active BYO AI Model Pill */}
        <button
          type="button"
          onClick={onOpenSettings}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-border bg-canvas hover:border-accent/60 text-xs text-ink transition-colors cursor-pointer"
        >
          <Settings className="w-3.5 h-3.5 text-accent" />
          <span className="font-mono max-w-[140px] truncate">
            {settings.analysis.model_name}
          </span>
        </button>

        {/* Ingest Paper CTA */}
        <button
          type="button"
          onClick={onOpenIngest}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-primary hover:bg-primary/90 text-on-primary text-xs font-medium transition-colors cursor-pointer"
        >
          <FilePlus2 className="w-3.5 h-3.5" />
          <span>Ingest Paper</span>
        </button>

        {/* Theme Switcher */}
        <button
          type="button"
          onClick={onToggleTheme}
          aria-label="Toggle color theme"
          className="p-1.5 rounded-md border border-border bg-canvas text-muted hover:text-ink hover:border-accent/60 transition-colors cursor-pointer"
        >
          {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
        </button>
      </div>
    </header>
  );
};
