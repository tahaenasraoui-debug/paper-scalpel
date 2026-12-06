import React, { useCallback, useEffect, useState } from "react";
import {
  FileText,
  GitCompare,
  MessageSquare,
  Microscope,
  Video,
  FilePlus2,
  Settings,
} from "lucide-react";
import { api } from "./api";
import { CompareView } from "./components/CompareView";
import { IngestModal } from "./components/IngestModal";
import { PaperChat } from "./components/PaperChat";
import { SettingsModal } from "./components/SettingsModal";
import { SourceInspector } from "./components/SourceInspector";
import { TeardownWorkspace } from "./components/TeardownWorkspace";
import { TopBar } from "./components/TopBar";
import { VideoStudio } from "./components/VideoStudio";
import type {
  HighlightTarget,
  PaperDetail,
  PaperSummary,
  ProviderPreset,
  TaskSettings,
} from "./types";

const SETTINGS_KEY = "scalpel_v2_settings";

export function isLocalEndpoint(baseUrl: string): boolean {
  const lower = baseUrl.toLowerCase();
  return lower.includes("localhost") || lower.includes("127.0.0.1") || lower.includes("0.0.0.0");
}

export function pickBestInstalledModel(current: string, installed: string[]): string {
  if (installed.length === 0) return current;
  if (installed.includes(current)) return current;
  const family = current.split(":")[0].toLowerCase();
  const familyMatch = installed.find(
    (m) => m.toLowerCase().startsWith(family) && !m.toLowerCase().includes("moondream")
  );
  if (familyMatch) return familyMatch;
  const nonVision = installed.find(
    (m) => !/(moondream|llava|vision)/i.test(m)
  );
  return nonVision || installed[0];
}

const DEFAULT_SETTINGS: TaskSettings = {
  analysis: {
    provider_mode: "Local AI — Ollama (http://localhost:11434/v1)",
    base_url: "http://localhost:11434/v1",
    model_name: "qwen2.5:7b-instruct",
    api_key: "local-no-key-required",
    temperature: 0.15,
    num_ctx: 16384,
    max_output_tokens: 3072,
    execution_strategy: "Auto (Smart Context Routing)",
    strip_references: true,
  },
  useSeparateVideoModel: false,
  videoCoder: {
    provider_mode: "Cloud API — OpenAI (https://api.openai.com/v1)",
    base_url: "https://api.openai.com/v1",
    model_name: "gpt-4o",
    api_key: "",
    temperature: 0.15,
    num_ctx: 128000,
    max_output_tokens: 3072,
    execution_strategy: "Auto (Smart Context Routing)",
    strip_references: true,
  },
  useVisionQaModel: false,
  visionQa: {
    provider_mode: "Cloud API — OpenAI (https://api.openai.com/v1)",
    base_url: "https://api.openai.com/v1",
    model_name: "gpt-4o",
    api_key: "",
    temperature: 0.1,
    num_ctx: 128000,
    max_output_tokens: 1024,
    execution_strategy: "Auto (Smart Context Routing)",
    strip_references: true,
  },
  ttsMode: "edge",
  ttsVoice: "en-US-AndrewNeural",
  ttsBaseUrl: "https://api.openai.com/v1",
  ttsApiKey: "",
  ttsModel: "tts-1",
};

type RightTab = "teardown" | "chat" | "compare" | "video";

export function App() {
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    return (localStorage.getItem("scalpel_theme") as "dark" | "light") || "dark";
  });
  const [settings, setSettings] = useState<TaskSettings>(() => {
    try {
      const raw = localStorage.getItem(SETTINGS_KEY);
      if (raw) return { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
    } catch {
      // ignore
    }
    return DEFAULT_SETTINGS;
  });

  const [providers, setProviders] = useState<ProviderPreset[]>([]);
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [activePaper, setActivePaper] = useState<PaperDetail | null>(null);
  const [rightTab, setRightTab] = useState<RightTab>("teardown");
  const [highlightTarget, setHighlightTarget] = useState<HighlightTarget | null>(null);
  const [ingestOpen, setIngestOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [doctorReady, setDoctorReady] = useState({ manim: true, ffmpeg: true, latex: true });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("scalpel_theme", theme);
  }, [theme]);

  const refreshLibrary = useCallback(async (selectId?: string) => {
    const list = await api.listPapers();
    setPapers(list);
    const targetId = selectId || list[0]?.paper_id;
    if (targetId) {
      const detail = await api.getPaper(targetId);
      setActivePaper(detail);
    } else {
      setActivePaper(null);
    }
  }, []);

  useEffect(() => {
    api.getProviders().then(setProviders).catch(() => undefined);
    api
      .getDoctor()
      .then((doc) => {
        setDoctorReady({
          manim: Boolean(doc.manim?.ok),
          ffmpeg: Boolean(doc.ffmpeg?.ok),
          latex: Boolean(doc.pdflatex?.ok),
        });
      })
      .catch(() => undefined);
    refreshLibrary().catch(() => undefined);

    if (isLocalEndpoint(settings.analysis.base_url)) {
      api
        .detectModels(settings.analysis.base_url, settings.analysis.api_key)
        .then((res) => {
          if (res.ok && res.models.length > 0 && !res.models.includes(settings.analysis.model_name)) {
            const best = pickBestInstalledModel(settings.analysis.model_name, res.models);
            setSettings((prev) => {
              const updated: TaskSettings = {
                ...prev,
                analysis: { ...prev.analysis, model_name: best },
              };
              localStorage.setItem(SETTINGS_KEY, JSON.stringify(updated));
              return updated;
            });
          }
        })
        .catch(() => undefined);
    }
  }, [refreshLibrary]);

  const refreshActivePaper = useCallback(async () => {
    if (!activePaper) return;
    const detail = await api.getPaper(activePaper.paper_id);
    setActivePaper(detail);
  }, [activePaper]);

  const handleSaveSettings = (next: TaskSettings) => {
    setSettings(next);
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
  };

  const handleUploadPdf = async (file: File, stripRefs: boolean) => {
    const detail = await api.uploadPdf(file, stripRefs);
    await refreshLibrary(detail.paper_id);
  };

  const handleIngestArxiv = async (arxivIdOrUrl: string, stripRefs: boolean) => {
    const detail = await api.ingestArxiv(arxivIdOrUrl, stripRefs);
    await refreshLibrary(detail.paper_id);
  };

  const handleDeletePaper = async (paperId: string) => {
    await api.deletePaper(paperId);
    await refreshLibrary();
  };

  const handleSelectPaper = async (paperId: string) => {
    const detail = await api.getPaper(paperId);
    setActivePaper(detail);
    setHighlightTarget(null);
  };

  const rightTabs: Array<{ id: RightTab; label: string; icon: React.ReactNode }> = [
    { id: "teardown", label: "Technical Teardown", icon: <Microscope className="w-3.5 h-3.5" /> },
    { id: "chat", label: "Paper Q&A", icon: <MessageSquare className="w-3.5 h-3.5" /> },
    { id: "compare", label: "Compare", icon: <GitCompare className="w-3.5 h-3.5" /> },
    { id: "video", label: "Manim Video Studio", icon: <Video className="w-3.5 h-3.5" /> },
  ];

  return (
    <div className="h-screen flex flex-col bg-canvas text-ink overflow-hidden">
      <TopBar
        papers={papers}
        activePaperId={activePaper?.paper_id ?? null}
        onSelectPaper={handleSelectPaper}
        onDeletePaper={handleDeletePaper}
        onOpenIngest={() => setIngestOpen(true)}
        onOpenSettings={() => setSettingsOpen(true)}
        settings={settings}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        doctorReady={doctorReady}
      />

      <main className="flex-1 min-h-0 p-3">
        {!activePaper ? (
          <div className="h-full rounded-lg border border-border bg-surface flex items-center justify-center p-6">
            <div className="max-w-xl text-center space-y-4">
              <div className="w-12 h-12 mx-auto rounded-lg border border-accent/40 bg-primary/15 flex items-center justify-center">
                <FileText className="w-6 h-6 text-accent" />
              </div>
              <h1 className="text-xl font-bold tracking-tight text-ink">
                Surgical Academic Teardown & Video Studio
              </h1>
              <p className="text-sm text-muted leading-relaxed">
                Ingest any arXiv ID or multi-column research PDF to extract lossless LaTeX equations,
                spatial benchmark tables, citation-audited systems critiques, and narrated Manim explainer videos using your own AI API.
              </p>
              <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
                <button
                  type="button"
                  onClick={() => setIngestOpen(true)}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-primary hover:bg-primary/90 text-on-primary text-xs font-semibold cursor-pointer"
                >
                  <FilePlus2 className="w-4 h-4" />
                  <span>Ingest PDF or arXiv Paper</span>
                </button>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(true)}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-md border border-border bg-canvas hover:border-accent text-xs font-medium text-ink cursor-pointer"
                >
                  <Settings className="w-4 h-4 text-accent" />
                  <span>Configure BYO AI API</span>
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div className="h-full grid grid-cols-1 lg:grid-cols-12 gap-3 min-h-0">
            {/* Left Split Pane: PDF / Sections / Equations / Tables / Figures */}
            <div className="lg:col-span-5 h-full min-h-[360px] overflow-hidden">
              <SourceInspector paper={activePaper} highlightTarget={highlightTarget} />
            </div>

            {/* Right Split Pane: Teardown / Chat / Compare / Video Studio */}
            <section className="lg:col-span-7 h-full min-h-[420px] flex flex-col bg-surface border border-border rounded-lg overflow-hidden">
              <nav
                aria-label="Workspace mode"
                className="px-3 pt-2 border-b border-border bg-canvas/40 flex items-center gap-1 overflow-x-auto"
              >
                {rightTabs.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setRightTab(t.id)}
                    className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium border-b-2 whitespace-nowrap transition-colors cursor-pointer ${
                      rightTab === t.id
                        ? "border-accent text-accent"
                        : "border-transparent text-muted hover:text-ink"
                    }`}
                  >
                    {t.icon}
                    <span>{t.label}</span>
                  </button>
                ))}
              </nav>

              <div className="flex-1 min-h-0 overflow-hidden">
                {rightTab === "teardown" && (
                  <TeardownWorkspace
                    paper={activePaper}
                    llmConfig={settings.analysis}
                    onPaperUpdated={refreshActivePaper}
                    onCitationClick={setHighlightTarget}
                  />
                )}
                {rightTab === "chat" && (
                  <PaperChat
                    paper={activePaper}
                    llmConfig={settings.analysis}
                    onPaperUpdated={refreshActivePaper}
                    onCitationClick={setHighlightTarget}
                  />
                )}
                {rightTab === "compare" && (
                  <CompareView
                    papers={papers}
                    activePaperId={activePaper.paper_id}
                    llmConfig={settings.analysis}
                  />
                )}
                {rightTab === "video" && (
                  <VideoStudio
                    paper={activePaper}
                    settings={settings}
                    manimReady={doctorReady.manim && doctorReady.ffmpeg}
                    onPaperUpdated={refreshActivePaper}
                  />
                )}
              </div>
            </section>
          </div>
        )}
      </main>

      <IngestModal
        open={ingestOpen}
        onClose={() => setIngestOpen(false)}
        onUploadPdf={handleUploadPdf}
        onIngestArxiv={handleIngestArxiv}
      />

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        providers={providers}
        settings={settings}
        onSave={handleSaveSettings}
      />
    </div>
  );
}

export default App;
