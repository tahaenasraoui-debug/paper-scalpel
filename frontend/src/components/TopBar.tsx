import React from "react";
import { Moon, Plus, Sun, Trash2 } from "lucide-react";
import type { PaperSummary, TaskSettings } from "../types";

export type WorkspaceViewMode = "teardown" | "chat" | "story" | "video" | "compare";

interface TopBarProps {
  papers: PaperSummary[];
  /** null on the home screen */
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
}

const MODES: Array<{ id: WorkspaceViewMode; label: string }> = [
  { id: "teardown", label: "Analysis" },
  { id: "chat", label: "Ask" },
  { id: "story", label: "Walkthrough" },
  { id: "video", label: "Video" },
  { id: "compare", label: "Compare" },
];

const iconButton = "p-2 rounded text-muted hover:text-ink hover:bg-surface-2";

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
}) => {
  const active = papers.find((p) => p.paper_id === activePaperId);

  return (
    <header className="shrink-0 bg-surface border-b border-border">
      <div className={`px-4 ${active ? "pt-2" : "h-14"} sm:pt-0 sm:h-14 flex flex-wrap sm:flex-nowrap items-center gap-x-3 sm:gap-x-5`}>
        <button type="button" onClick={onGoHome} className="font-bold text-lg tracking-tight whitespace-nowrap shrink-0">
          Paper Scalpel
        </button>

        {active && (
          <div className="flex items-center min-w-0 w-full order-last -mx-2 sm:mx-0 sm:w-auto sm:order-none sm:flex-1">
            <select
              aria-label="Open paper"
              value={active.paper_id}
              onChange={(e) => onSelectPaper(e.target.value)}
              className="min-w-0 flex-1 sm:flex-none max-w-[34rem] truncate bg-transparent h-9 px-2 rounded hover:bg-surface-2 cursor-pointer"
            >
              {papers.map((p) => (
                <option key={p.paper_id} value={p.paper_id}>
                  {p.title}
                </option>
              ))}
            </select>
            <button type="button" onClick={onOpenIngest} aria-label="Add a paper" title="Add a paper" className={iconButton}>
              <Plus className="w-5 h-5" />
            </button>
            <button
              type="button"
              onClick={() =>
                window.confirm(`Remove “${active.title}” and its analysis?`) && onDeletePaper(active.paper_id)
              }
              aria-label="Remove this paper"
              title="Remove this paper"
              className={iconButton}
            >
              <Trash2 className="w-[18px] h-[18px]" />
            </button>
          </div>
        )}

        <div className="ml-auto flex items-center gap-1">
          <button
            type="button"
            onClick={onOpenSettings}
            className="h-9 px-3 rounded hover:bg-surface-2 text-muted hover:text-ink whitespace-nowrap"
          >
            Model<span className="hidden md:inline">: </span>
            <span className="hidden md:inline-block text-ink max-w-[9rem] truncate align-bottom">
              {settings.analysis.model_name}
            </span>
          </button>
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={theme === "dark" ? "Use light theme" : "Use dark theme"}
            className={iconButton}
          >
            {theme === "dark" ? <Sun className="w-5 h-5" /> : <Moon className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {active && (
        <nav aria-label="Views" className="px-2 flex overflow-x-auto [scrollbar-width:none]">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              aria-current={activeMode === m.id ? "page" : undefined}
              onClick={() => onModeChange(m.id)}
              className={`px-2.5 sm:px-3 pb-2.5 pt-1 border-b-[3px] whitespace-nowrap font-medium ${
                activeMode === m.id ? "border-primary text-ink" : "border-transparent text-muted hover:text-ink"
              }`}
            >
              {m.label}
            </button>
          ))}
        </nav>
      )}
    </header>
  );
};
