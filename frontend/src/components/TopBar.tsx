import React from "react";
import {
  Activity,
  BookOpenText,
  ChevronDown,
  FilePlus2,
  GitCompare,
  MessageSquare,
  Microscope,
  Moon,
  Settings,
  Sun,
  Trash2,
  Video,
} from "lucide-react";
import type { PaperSummary, TaskSettings } from "../types";

export type WorkspaceViewMode = "story" | "teardown" | "video" | "chat" | "compare";

interface TopBarProps {
  papers: PaperSummary[];
  activePaperId: string | null;
  activeMode: WorkspaceViewMode;
  onModeChange: (mode: WorkspaceViewMode) => void;
  onGoHome: () => void;
  onSelectPaper: (paperId: string) => void;
  onDeletePaper: (paperId: string) => void;
  onOpenIngest: () => void;
  onOpenSettings: () => void;
  settings: TaskSettings;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  doctorReady: { manim: boolean; ffmpeg: boolean; latex: boolean };
}

const MODE_TABS: Array<{ id: WorkspaceViewMode; label: string; icon: React.ReactNode }> = [
  { id: "story", label: "Story", icon: <BookOpenText className="w-3.5 h-3.5" /> },
  { id: "teardown", label: "Teardown", icon: <Microscope className="w-3.5 h-3.5" /> },
  { id: "video", label: "Video Studio", icon: <Video className="w-3.5 h-3.5" /> },
  { id: "chat", label: "Q&A", icon: <MessageSquare className="w-3.5 h-3.5" /> },
  { id: "compare", label: "Compare", icon: <GitCompare className="w-3.5 h-3.5" /> },
];

export const TopBar: React.FC<TopBarProps> = ({
  papers,
  activePaperId,
  activeMode,
  onModeChange,
  onGoHome,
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
    <header className="h-14 shrink-0 border-b border-border bg-canvas/85 backdrop-blur-md px-4 flex items-center justify-between gap-3 sticky top-0 z-30">
      <div className="flex items-center gap-3 min-w-0">
        {/* Clickable Obsidian + Crimson Scalpel Home Mark */}
        <button
          type="button"
          onClick={onGoHome}
          title="Back to Landing Hero"
          className="flex items-center gap-2 shrink-0 hover:opacity-85 transition-opacity cursor-pointer"
        >
          <svg
            width="26"
            height="26"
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
              fill="var(--surface)"
              stroke="var(--border)"
              strokeWidth="1.5"
            />
            <polygon points="7,21 12,16 14,18" fill="var(--text)" />
            <path
              d="M12.5 16.5L19.5 7.5C20.2 6.6 21.6 7.3 21.1 8.5L17.5 15.8L12.5 16.5Z"
              fill="var(--primary)"
              stroke="var(--accent)"
              strokeWidth="1.1"
            />
          </svg>
          <span className="font-mono text-xs font-semibold tracking-tight text-ink hidden sm:inline">
            .scalpel
          </span>
        </button>

        {/* Inline Mode Switcher */}
        <nav
          aria-label="Workspace navigation"
          className="flex items-center gap-1 rounded-lg border border-border bg-surface p-0.5 overflow-x-auto"
        >
          {MODE_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => onModeChange(t.id)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                activeMode === t.id
                  ? "bg-primary text-on-primary shadow-sm"
                  : "text-muted hover:text-ink"
              }`}
            >
              {t.icon}
              <span>{t.label}</span>
            </button>
          ))}
        </nav>

        {/* Compact Paper Switcher */}
        <div className="hidden xl:flex items-center gap-1.5 ml-1 min-w-0">
          <div className="relative">
            <select
              aria-label="Select paper from library"
              value={activePaperId || ""}
              onChange={(e) => e.target.value && onSelectPaper(e.target.value)}
              className="appearance-none bg-surface border border-border rounded-md pl-2.5 pr-7 py-1 text-xs text-ink max-w-[230px] truncate cursor-pointer hover:border-white/25 transition-colors"
            >
              {papers.length === 0 && <option value="">No papers loaded</option>}
              {papers.map((p) => (
                <option key={p.paper_id} value={p.paper_id}>
                  {p.arxiv_id ? `[${p.arxiv_id}] ` : ""}
                  {p.title}
                </option>
              ))}
            </select>
            <ChevronDown className="w-3.5 h-3.5 text-muted pointer-events-none absolute right-2 top-1/2 -translate-y-1/2" />
          </div>
          {activePaper && (
            <button
              type="button"
              onClick={() => onDeletePaper(activePaper.paper_id)}
              title="Remove paper from workspace"
              className="p-1.5 rounded-md border border-border bg-surface text-muted hover:text-danger transition-colors cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <div
          className="hidden 2xl:flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-border bg-surface font-mono text-[11px] text-muted"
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

        <button
          type="button"
          onClick={onOpenSettings}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-border bg-surface hover:border-white/25 text-xs text-ink transition-colors cursor-pointer"
        >
          <Settings className="w-3.5 h-3.5 text-accent" />
          <span className="font-mono max-w-[130px] truncate">
            {settings.analysis.model_name}
          </span>
        </button>

        <button
          type="button"
          onClick={onOpenIngest}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-primary hover:bg-primary/90 text-on-primary text-xs font-medium transition-colors cursor-pointer"
        >
          <FilePlus2 className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">Ingest</span>
        </button>

        <button
          type="button"
          onClick={onToggleTheme}
          aria-label="Toggle color theme"
          className="p-1.5 rounded-md border border-border bg-surface text-muted hover:text-ink transition-colors cursor-pointer"
        >
          {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
        </button>
      </div>
    </header>
  );
};
