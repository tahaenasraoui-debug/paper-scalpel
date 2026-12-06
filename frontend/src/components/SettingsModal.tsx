import React, { useState } from "react";
import { CheckCircle2, Loader2, Search, X, AlertCircle } from "lucide-react";
import { api } from "../api";
import { pickBestInstalledModel } from "../App";
import type { LLMConfigPayload, ProviderPreset, TaskSettings } from "../types";

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  providers: ProviderPreset[];
  settings: TaskSettings;
  onSave: (next: TaskSettings) => void;
}

const CTX_OPTIONS = [8192, 16384, 32768, 65536, 128000, 131072, 200000];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  onClose,
  providers,
  settings,
  onSave,
}) => {
  const [draft, setDraft] = useState<TaskSettings>(settings);
  const [activeSection, setActiveSection] = useState<"analysis" | "video" | "vision" | "tts">(
    "analysis"
  );
  const [detectStatus, setDetectStatus] = useState<{
    ok?: boolean;
    message: string;
    models: string[];
    loading: boolean;
  }>({ message: "", models: [], loading: false });

  React.useEffect(() => {
    if (open) {
      setDraft(settings);
      setDetectStatus({ message: "", models: [], loading: false });
    }
  }, [open, settings]);

  if (!open) return null;

  const updateSlot = (
    slot: "analysis" | "videoCoder" | "visionQa",
    patch: Partial<LLMConfigPayload>
  ) => {
    setDraft((prev) => ({
      ...prev,
      [slot]: { ...prev[slot], ...patch },
    }));
  };

  const applyPreset = (slot: "analysis" | "videoCoder" | "visionQa", presetLabel: string) => {
    const preset = providers.find((p) => p.label === presetLabel);
    if (!preset) return;
    updateSlot(slot, {
      provider_mode: preset.label,
      base_url: preset.base_url,
      model_name: preset.default_model,
      num_ctx: preset.default_ctx,
      api_key: preset.is_local ? "local-no-key-required" : "",
    });
    setDetectStatus({ message: "", models: [], loading: false });
  };

  const runDetect = async (slot: "analysis" | "videoCoder" | "visionQa", cfg: LLMConfigPayload) => {
    setDetectStatus({ message: "Querying /v1/models...", models: [], loading: true });
    try {
      const res = await api.detectModels(cfg.base_url, cfg.api_key);
      let msg = res.message;
      if (res.ok && res.models.length > 0 && !res.models.includes(cfg.model_name)) {
        const best = pickBestInstalledModel(cfg.model_name, res.models);
        updateSlot(slot, { model_name: best });
        msg = `${res.message} — auto-selected '${best}'`;
      }
      setDetectStatus({
        ok: res.ok,
        message: msg,
        models: res.models,
        loading: false,
      });
    } catch (err) {
      setDetectStatus({
        ok: false,
        message: err instanceof Error ? err.message : String(err),
        models: [],
        loading: false,
      });
    }
  };

  const renderLLMSlot = (slot: "analysis" | "videoCoder" | "visionQa") => {
    const cfg = draft[slot];
    const preset = providers.find((p) => p.label === cfg.provider_mode);
    const suggestions = preset?.suggestions ?? [cfg.model_name];
    const isLocal = Boolean(preset?.is_local);

    return (
      <div className="space-y-3.5">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div>
            <label className="block text-[11px] font-medium text-muted mb-1">
              Provider Preset
            </label>
            <select
              value={cfg.provider_mode}
              onChange={(e) => applyPreset(slot, e.target.value)}
              className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink"
            >
              {providers.map((p) => (
                <option key={p.id} value={p.label}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-[11px] font-medium text-muted mb-1">
              Base URL (OpenAI-Compatible)
            </label>
            <input
              type="text"
              value={cfg.base_url}
              onChange={(e) => updateSlot(slot, { base_url: e.target.value })}
              className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink font-mono"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div>
            <label className="block text-[11px] font-medium text-muted mb-1">
              API Key {isLocal ? "(optional for local)" : "(stored only in browser localStorage)"}
            </label>
            <input
              type="password"
              value={cfg.api_key}
              onChange={(e) => updateSlot(slot, { api_key: e.target.value })}
              placeholder={isLocal ? "local-no-key-required" : "sk-... (or rely on server .env)"}
              className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink font-mono"
            />
          </div>
          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-[11px] font-medium text-muted">Model ID</label>
              <button
                type="button"
                onClick={() => runDetect(slot, cfg)}
                disabled={detectStatus.loading}
                className="inline-flex items-center gap-1 text-[11px] text-accent hover:underline cursor-pointer"
              >
                {detectStatus.loading ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Search className="w-3 h-3" />
                )}
                Detect Models
              </button>
            </div>
            <input
              type="text"
              list={`models-${slot}`}
              value={cfg.model_name}
              onChange={(e) => updateSlot(slot, { model_name: e.target.value })}
              className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink font-mono"
            />
            <datalist id={`models-${slot}`}>
              {(detectStatus.models.length > 0 ? detectStatus.models : suggestions).map((m) => (
                <option key={m} value={m} />
              ))}
            </datalist>
            {detectStatus.models.length > 0 && (
              <div className="flex flex-wrap gap-1 mt-1.5">
                {detectStatus.models.slice(0, 8).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => updateSlot(slot, { model_name: m })}
                    className={`px-1.5 py-0.5 rounded border font-mono text-[10px] cursor-pointer ${
                      cfg.model_name === m
                        ? "border-accent bg-primary/20 text-accent"
                        : "border-border bg-canvas text-muted hover:text-ink"
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {detectStatus.message && (
          <div
            className={`flex items-center gap-1.5 text-[11px] px-2.5 py-1.5 rounded border ${
              detectStatus.ok
                ? "border-accent/40 bg-primary/10 text-accent"
                : "border-warn/40 bg-warn/10 text-warn"
            }`}
          >
            {detectStatus.ok ? (
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
            ) : (
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
            )}
            <span>{detectStatus.message}</span>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <div>
            <label className="block text-[11px] font-medium text-muted mb-1">
              Execution Strategy
            </label>
            <select
              value={cfg.execution_strategy}
              onChange={(e) => updateSlot(slot, { execution_strategy: e.target.value })}
              className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink"
            >
              <option value="Auto (Smart Context Routing)">Auto (Smart Routing)</option>
              <option value="Full-Context Pass (Single Whole-Paper Prompt)">Full-Context Pass</option>
              <option value="Section-Routed Map-Reduce (VRAM-Safe Local Mode)">
                Section-Routed Map-Reduce
              </option>
            </select>
          </div>
          <div>
            <label className="block text-[11px] font-medium text-muted mb-1">
              Context Window ({cfg.num_ctx.toLocaleString()})
            </label>
            <select
              value={cfg.num_ctx}
              onChange={(e) => updateSlot(slot, { num_ctx: Number(e.target.value) })}
              className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink font-mono"
            >
              {CTX_OPTIONS.map((c) => (
                <option key={c} value={c}>
                  {c.toLocaleString()} tokens
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-[11px] font-medium text-muted mb-1">
              Temperature ({cfg.temperature.toFixed(2)})
            </label>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={cfg.temperature}
              onChange={(e) => updateSlot(slot, { temperature: Number(e.target.value) })}
              className="w-full accent-primary mt-2"
            />
          </div>
        </div>
      </div>
    );
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label="BYO AI API settings"
    >
      <div className="w-full max-w-2xl rounded-lg border border-border bg-surface shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        <div className="px-5 py-3.5 border-b border-border flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-ink">BYO AI API & Task Model Routing</h2>
            <p className="text-[11px] text-muted">
              Bring your own local Ollama/llama.cpp server or Cloud API keys. Keys remain in browser storage.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close settings"
            className="p-1 rounded text-muted hover:text-ink cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Sub-navigation */}
        <div className="px-5 pt-3 border-b border-border flex gap-4 text-xs">
          {(
            [
              ["analysis", "1. Analysis & Chat"],
              ["video", "2. Manim Video Coder"],
              ["vision", "3. Vision Frame QA"],
              ["tts", "4. Voice Narration (TTS)"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => {
                setActiveSection(id);
                setDetectStatus({ message: "", models: [], loading: false });
              }}
              className={`pb-2.5 border-b-2 font-medium transition-colors cursor-pointer ${
                activeSection === id
                  ? "border-accent text-accent"
                  : "border-transparent text-muted hover:text-ink"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="p-5 overflow-y-auto space-y-4">
          {activeSection === "analysis" && renderLLMSlot("analysis")}

          {activeSection === "video" && (
            <div className="space-y-3">
              <label className="flex items-center gap-2 text-xs text-ink cursor-pointer">
                <input
                  type="checkbox"
                  checked={draft.useSeparateVideoModel}
                  onChange={(e) =>
                    setDraft((p) => ({ ...p, useSeparateVideoModel: e.target.checked }))
                  }
                  className="accent-primary"
                />
                <span>Use a dedicated model for Manim code generation & traceback repair</span>
              </label>
              {draft.useSeparateVideoModel ? (
                renderLLMSlot("videoCoder")
              ) : (
                <p className="text-xs text-muted bg-canvas p-3 rounded border border-border">
                  Currently reusing your primary Analysis model ({draft.analysis.model_name}) for Manim storyboard and code generation.
                </p>
              )}
            </div>
          )}

          {activeSection === "vision" && (
            <div className="space-y-3">
              <label className="flex items-center gap-2 text-xs text-ink cursor-pointer">
                <input
                  type="checkbox"
                  checked={draft.useVisionQaModel}
                  onChange={(e) =>
                    setDraft((p) => ({ ...p, useVisionQaModel: e.target.checked }))
                  }
                  className="accent-primary"
                />
                <span>Enable multimodal Vision-LLM QA (inspects rendered Manim keyframes for overlaps)</span>
              </label>
              {draft.useVisionQaModel ? (
                renderLLMSlot("visionQa")
              ) : (
                <p className="text-xs text-muted bg-canvas p-3 rounded border border-border">
                  Disabled by default. Enable and select a vision-capable model (e.g. gpt-4o, gemini-2.5-pro, claude-sonnet-4) to automatically inspect video frames.
                </p>
              )}
            </div>
          )}

          {activeSection === "tts" && (
            <div className="space-y-3">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div>
                  <label className="block text-[11px] font-medium text-muted mb-1">
                    TTS Narration Backend
                  </label>
                  <select
                    value={draft.ttsMode}
                    onChange={(e) =>
                      setDraft((p) => ({
                        ...p,
                        ttsMode: e.target.value as "edge" | "openai" | "silent",
                      }))
                    }
                    className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink"
                  >
                    <option value="edge">Free Neural TTS (Microsoft Edge TTS)</option>
                    <option value="openai">BYO OpenAI-Compatible /v1/audio/speech</option>
                    <option value="silent">Silent Pacing + Subtitles (.srt)</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-muted mb-1">
                    Voice Name
                  </label>
                  <input
                    type="text"
                    value={draft.ttsVoice}
                    onChange={(e) => setDraft((p) => ({ ...p, ttsVoice: e.target.value }))}
                    placeholder="en-US-AndrewNeural or alloy"
                    className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink font-mono"
                  />
                </div>
              </div>
              {draft.ttsMode === "openai" && (
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  <div>
                    <label className="block text-[11px] font-medium text-muted mb-1">
                      TTS Base URL
                    </label>
                    <input
                      type="text"
                      value={draft.ttsBaseUrl}
                      onChange={(e) => setDraft((p) => ({ ...p, ttsBaseUrl: e.target.value }))}
                      className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink font-mono"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-muted mb-1">
                      TTS Model
                    </label>
                    <input
                      type="text"
                      value={draft.ttsModel}
                      onChange={(e) => setDraft((p) => ({ ...p, ttsModel: e.target.value }))}
                      className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink font-mono"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-muted mb-1">
                      TTS API Key
                    </label>
                    <input
                      type="password"
                      value={draft.ttsApiKey}
                      onChange={(e) => setDraft((p) => ({ ...p, ttsApiKey: e.target.value }))}
                      className="w-full px-2.5 py-2 rounded-md border border-border bg-canvas text-xs text-ink font-mono"
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="px-5 py-3 border-t border-border flex justify-end gap-2 bg-canvas">
          <button
            type="button"
            onClick={onClose}
            className="px-3.5 py-1.5 rounded-md border border-border text-xs text-muted hover:text-ink cursor-pointer"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={() => {
              onSave(draft);
              onClose();
            }}
            className="px-4 py-1.5 rounded-md bg-primary hover:bg-primary/90 text-on-primary text-xs font-medium cursor-pointer"
          >
            Save Configuration
          </button>
        </div>
      </div>
    </div>
  );
};
