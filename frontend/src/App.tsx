import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { CompareView } from "./components/CompareView";
import { IngestModal } from "./components/IngestModal";
import { ObsidianMeshLanding } from "./components/ObsidianMeshLanding";
import { PaperChat } from "./components/PaperChat";
import { ScrollytellingView } from "./components/ScrollytellingView";
import { SettingsModal } from "./components/SettingsModal";
import { SourceInspector } from "./components/SourceInspector";
import { TeardownWorkspace } from "./components/TeardownWorkspace";
import { TopBar, type WorkspaceViewMode } from "./components/TopBar";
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
  const nonVision = installed.find((m) => !/(moondream|llava|vision)/i.test(m));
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
  const [showLanding, setShowLanding] = useState(true);
  const [viewMode, setViewMode] = useState<WorkspaceViewMode>("story");
  const [highlightTarget, setHighlightTarget] = useState<HighlightTarget | null>(null);
  const [ingestOpen, setIngestOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [doctorReady, setDoctorReady] = useState({ manim: true, ffmpeg: true, latex: true });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("scalpel_theme", theme);
  }, [theme]);

  const refreshLibrary = useCallback(async (selectId?: string, enterWorkspace = false) => {
    const list = await api.listPapers();
    setPapers(list);
    if (selectId) {
      const detail = await api.getPaper(selectId);
      setActivePaper(detail);
      if (enterWorkspace) {
        setShowLanding(false);
        setViewMode("story");
      }
    } else if (list.length > 0 && !enterWorkspace) {
      // Populate library silently while keeping hero landing clean
      const detail = await api.getPaper(list[0].paper_id);
      setActivePaper(detail);
    } else if (list.length === 0) {
      setActivePaper(null);
      setShowLanding(true);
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
    await refreshLibrary(detail.paper_id, true);
  };

  const handleIngestArxiv = async (arxivIdOrUrl: string, stripRefs: boolean) => {
    const detail = await api.ingestArxiv(arxivIdOrUrl, stripRefs);
    await refreshLibrary(detail.paper_id, true);
  };

  const handleDeletePaper = async (paperId: string) => {
    await api.deletePaper(paperId);
    const list = await api.listPapers();
    setPapers(list);
    if (list.length === 0) {
      setActivePaper(null);
      setShowLanding(true);
    } else {
      const detail = await api.getPaper(list[0].paper_id);
      setActivePaper(detail);
    }
  };

  const handleSelectPaper = async (paperId: string) => {
    const detail = await api.getPaper(paperId);
    setActivePaper(detail);
    setHighlightTarget(null);
    setShowLanding(false);
    setViewMode("story");
  };

  const handleCitationFromStory = (target: HighlightTarget) => {
    setHighlightTarget(target);
    setViewMode("teardown");
  };

  return (
    <>
      {showLanding || !activePaper ? (
        <ObsidianMeshLanding
          papers={papers}
          settings={settings}
          theme={theme}
          doctorReady={doctorReady}
          onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          onOpenSettings={() => setSettingsOpen(true)}
          onIngestArxiv={handleIngestArxiv}
          onUploadPdf={handleUploadPdf}
          onSelectPaper={handleSelectPaper}
        />
      ) : (
        <div className="h-screen flex flex-col bg-canvas text-ink overflow-hidden">
          <TopBar
            papers={papers}
            activePaperId={activePaper.paper_id}
            activeMode={viewMode}
            onModeChange={setViewMode}
            onGoHome={() => setShowLanding(true)}
            onSelectPaper={handleSelectPaper}
            onDeletePaper={handleDeletePaper}
            onOpenIngest={() => setIngestOpen(true)}
            onOpenSettings={() => setSettingsOpen(true)}
            settings={settings}
            theme={theme}
            onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            doctorReady={doctorReady}
          />

          <main className="flex-1 min-h-0">
            {viewMode === "story" && (
              <ScrollytellingView
                paper={activePaper}
                settings={settings}
                manimReady={doctorReady.manim && doctorReady.ffmpeg}
                onPaperUpdated={refreshActivePaper}
                onJumpToCitation={handleCitationFromStory}
                onOpenVideoStudio={() => setViewMode("video")}
              />
            )}

            {viewMode === "teardown" && (
              <div className="h-full p-3 grid grid-cols-1 lg:grid-cols-12 gap-3 min-h-0">
                <div className="lg:col-span-5 h-full min-h-[360px] overflow-hidden">
                  <SourceInspector paper={activePaper} highlightTarget={highlightTarget} />
                </div>
                <section className="lg:col-span-7 h-full min-h-[420px] flex flex-col bg-surface border border-border rounded-lg overflow-hidden">
                  <TeardownWorkspace
                    paper={activePaper}
                    llmConfig={settings.analysis}
                    onPaperUpdated={refreshActivePaper}
                    onCitationClick={setHighlightTarget}
                  />
                </section>
              </div>
            )}

            {viewMode === "chat" && (
              <div className="h-full p-3 grid grid-cols-1 lg:grid-cols-12 gap-3 min-h-0">
                <div className="lg:col-span-5 h-full min-h-[360px] overflow-hidden">
                  <SourceInspector paper={activePaper} highlightTarget={highlightTarget} />
                </div>
                <section className="lg:col-span-7 h-full min-h-[420px] flex flex-col bg-surface border border-border rounded-lg overflow-hidden">
                  <PaperChat
                    paper={activePaper}
                    llmConfig={settings.analysis}
                    onPaperUpdated={refreshActivePaper}
                    onCitationClick={setHighlightTarget}
                  />
                </section>
              </div>
            )}

            {viewMode === "video" && (
              <div className="h-full p-3 max-w-6xl mx-auto">
                <section className="h-full flex flex-col bg-surface border border-border rounded-lg overflow-hidden">
                  <VideoStudio
                    paper={activePaper}
                    settings={settings}
                    manimReady={doctorReady.manim && doctorReady.ffmpeg}
                    onPaperUpdated={refreshActivePaper}
                  />
                </section>
              </div>
            )}

            {viewMode === "compare" && (
              <div className="h-full p-3 max-w-6xl mx-auto">
                <section className="h-full flex flex-col bg-surface border border-border rounded-lg overflow-hidden">
                  <CompareView
                    papers={papers}
                    activePaperId={activePaper.paper_id}
                    llmConfig={settings.analysis}
                  />
                </section>
              </div>
            )}
          </main>
        </div>
      )}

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
    </>
  );
}

export default App;
