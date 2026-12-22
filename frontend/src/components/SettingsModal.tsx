import React, { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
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

type Slot = "analysis" | "videoCoder" | "visionQa";
type Tab = "analysis" | "video" | "voice";

const TABS: Array<{ id: Tab; label: string }> = [
  { id: "analysis", label: "Reading papers" },
  { id: "video", label: "Making videos" },
  { id: "voice", label: "Voice" },
];
const CONTEXT_SIZES = [8192, 16384, 32768, 65536, 128000, 131072, 200000];
const field = "mt-1 block w-full h-10 px-3 rounded border border-muted/70 bg-surface text-ink";

/** "Local AI — Ollama (http://localhost:11434/v1)" is the stored id; people only need "Ollama, on this computer". */
const providerName = (p: ProviderPreset) => {
  const name = p.label.replace(/\s*\(http[^)]*\)/, "").replace(/^.*?\s—\s/, "");
  return p.is_local ? `${name}, on this computer` : name;
};

const ModelFields: React.FC<{
  config: LLMConfigPayload;
  providers: ProviderPreset[];
  onChange: (patch: Partial<LLMConfigPayload>) => void;
}> = ({ config, providers, onChange }) => {
  const [found, setFound] = useState<string[]>([]);
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null);
  const [looking, setLooking] = useState(false);
  const preset = providers.find((p) => p.label === config.provider_mode);
  const listId = React.useId();

  const findModels = async () => {
    setLooking(true);
    setStatus(null);
    try {
      const res = await api.detectModels(config.base_url, config.api_key);
      setFound(res.models);
      if (!res.ok || res.models.length === 0) {
        setStatus({ ok: false, text: res.message || "No models found at this address." });
        return;
      }
      const best = pickBestInstalledModel(config.model_name, res.models);
      const count = `Found ${res.models.length} ${res.models.length === 1 ? "model" : "models"}.`;
      if (best !== config.model_name) {
        setStatus({ ok: true, text: `${count} ${config.model_name} isn’t one of them, so ${best} is selected.` });
        onChange({ model_name: best });
      } else setStatus({ ok: true, text: count });
    } catch (err) {
      setStatus({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setLooking(false);
    }
  };

  return (
    <div className="space-y-5">
      <label className="block text-muted">
        Where the model runs
        <select
          value={config.provider_mode}
          onChange={(e) => {
            const next = providers.find((p) => p.label === e.target.value);
            if (!next) return;
            setFound([]);
            setStatus(null);
            onChange({
              provider_mode: next.label,
              base_url: next.base_url,
              model_name: next.default_model,
              num_ctx: next.default_ctx,
              api_key: next.is_local ? "local-no-key-required" : "",
            });
          }}
          className={field}
        >
          {providers.map((p) => (
            <option key={p.id} value={p.label}>
              {providerName(p)}
            </option>
          ))}
        </select>
      </label>

      {!preset?.is_local && (
        <label className="block text-muted">
          API key
          <input
            type="password"
            value={config.api_key}
            onChange={(e) => onChange({ api_key: e.target.value })}
            className={field}
          />
          <span className="block mt-1.5 text-sm">
            Kept in this browser and sent with each request, never saved on the server. Leave it empty to use the key in
            your .env file.
          </span>
        </label>
      )}

      <div>
        <label className="block text-muted">
          Model
          <input
            type="text"
            list={listId}
            value={config.model_name}
            onChange={(e) => onChange({ model_name: e.target.value })}
            className={field}
          />
        </label>
        <datalist id={listId}>
          {(found.length > 0 ? found : (preset?.suggestions ?? [])).map((m) => (
            <option key={m} value={m} />
          ))}
        </datalist>
        <button
          type="button"
          onClick={findModels}
          disabled={looking}
          className="mt-2 text-primary hover:underline underline-offset-4 disabled:opacity-50"
        >
          {looking ? "Looking…" : "Find available models"}
        </button>
        {status && (
          <p role="status" className={`mt-1 ${status.ok ? "text-muted" : "text-danger"}`}>
            {status.text}
          </p>
        )}
      </div>

      <details>
        <summary className="cursor-pointer text-muted hover:text-ink">Advanced</summary>
        <div className="mt-4 space-y-5">
          <label className="block text-muted">
            Server address
            <input
              type="text"
              value={config.base_url}
              onChange={(e) => onChange({ base_url: e.target.value })}
              className={field}
            />
          </label>
          <div className="grid sm:grid-cols-2 gap-5">
            <label className="block text-muted">
              Context size
              <select
                value={config.num_ctx}
                onChange={(e) => onChange({ num_ctx: Number(e.target.value) })}
                className={field}
              >
                {CONTEXT_SIZES.map((c) => (
                  <option key={c} value={c}>
                    {c.toLocaleString()} tokens
                  </option>
                ))}
              </select>
            </label>
            <label className="block text-muted">
              How much of the paper it reads
              <select
                value={config.execution_strategy}
                onChange={(e) => onChange({ execution_strategy: e.target.value })}
                className={field}
              >
                <option value="Auto (Smart Context Routing)">Whatever fits</option>
                <option value="Full-Context Pass (Single Whole-Paper Prompt)">The whole paper</option>
                <option value="Section-Routed Map-Reduce (VRAM-Safe Local Mode)">Only the relevant sections</option>
              </select>
            </label>
          </div>
          <label className="block text-muted">
            Temperature: {config.temperature.toFixed(2)}
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={config.temperature}
              onChange={(e) => onChange({ temperature: Number(e.target.value) })}
              className="mt-2 block w-full accent-primary"
            />
            <span className="block text-sm">Lower stays closer to the paper.</span>
          </label>
        </div>
      </details>
    </div>
  );
};

export const SettingsModal: React.FC<SettingsModalProps> = ({ open, onClose, providers, settings, onSave }) => {
  const [draft, setDraft] = useState<TaskSettings>(settings);
  const [tab, setTab] = useState<Tab>("analysis");
  const dialog = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    if (open) {
      setDraft(settings);
      dialog.current?.showModal();
    } else dialog.current?.close();
  }, [open, settings]);

  const set = (patch: Partial<TaskSettings>) => setDraft((prev) => ({ ...prev, ...patch }));
  const modelFields = (slot: Slot) => (
    <ModelFields
      key={slot}
      config={draft[slot]}
      providers={providers}
      onChange={(patch) => setDraft((prev) => ({ ...prev, [slot]: { ...prev[slot], ...patch } }))}
    />
  );
  const check = (label: string, on: boolean, change: (on: boolean) => void) => (
    <label className="flex items-start gap-2.5 cursor-pointer">
      <input
        type="checkbox"
        checked={on}
        onChange={(e) => change(e.target.checked)}
        className="mt-1 w-4 h-4 shrink-0 accent-primary"
      />
      {label}
    </label>
  );

  return (
    <dialog
      ref={dialog}
      onClose={onClose}
      aria-labelledby="settings-title"
      className="w-[min(38rem,calc(100vw-2rem))] max-h-[calc(100dvh-2rem)] rounded-md bg-surface text-ink p-0 shadow-2xl backdrop:bg-black/50"
    >
      {open && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            onSave(draft);
            onClose();
          }}
          className="flex flex-col max-h-[calc(100dvh-2rem)]"
        >
          <div className="px-7 pt-6 flex items-center justify-between">
            <h2 id="settings-title" className="text-xl font-semibold">
              Settings
            </h2>
            <button type="button" onClick={onClose} aria-label="Close" className="p-2 -m-2 text-muted hover:text-ink">
              <X className="w-5 h-5" />
            </button>
          </div>
          <div className="px-7 mt-4 border-b border-border flex gap-4 sm:gap-6 overflow-x-auto [scrollbar-width:none]">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                aria-pressed={tab === t.id}
                onClick={() => setTab(t.id)}
                className={`pb-2.5 border-b-2 font-medium whitespace-nowrap ${
                  tab === t.id ? "border-primary" : "border-transparent text-muted hover:text-ink"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div className="px-7 py-6 overflow-y-auto min-h-[21rem] space-y-5">
            {tab === "analysis" && modelFields("analysis")}

            {tab === "video" && (
              <>
                {check(
                  `Use a different model than ${draft.analysis.model_name} for video scripts and animations`,
                  draft.useSeparateVideoModel,
                  (on) => set({ useSeparateVideoModel: on })
                )}
                {draft.useSeparateVideoModel && modelFields("videoCoder")}
                {check(
                  "Have a model that can see images check each scene for overlapping text",
                  draft.useVisionQaModel,
                  (on) => set({ useVisionQaModel: on })
                )}
                {draft.useVisionQaModel && modelFields("visionQa")}
              </>
            )}

            {tab === "voice" && (
              <>
                <label className="block text-muted">
                  Narration
                  <select
                    value={draft.ttsMode}
                    onChange={(e) => set({ ttsMode: e.target.value as TaskSettings["ttsMode"] })}
                    className={field}
                  >
                    <option value="edge">Microsoft Edge voices, free</option>
                    <option value="openai">An OpenAI-compatible speech service</option>
                    <option value="silent">No voice, subtitles only</option>
                  </select>
                  {draft.ttsMode === "edge" && (
                    <span className="block mt-1.5 text-sm">The narration text is sent to Microsoft to be spoken.</span>
                  )}
                </label>
                {draft.ttsMode !== "silent" && (
                  <label className="block text-muted">
                    Voice
                    <input
                      type="text"
                      value={draft.ttsVoice}
                      onChange={(e) => set({ ttsVoice: e.target.value })}
                      placeholder={draft.ttsMode === "edge" ? "en-US-AndrewNeural" : "alloy"}
                      className={field}
                    />
                  </label>
                )}
                {draft.ttsMode === "openai" && (
                  <>
                    <label className="block text-muted">
                      Server address
                      <input
                        type="text"
                        value={draft.ttsBaseUrl}
                        onChange={(e) => set({ ttsBaseUrl: e.target.value })}
                        className={field}
                      />
                    </label>
                    <label className="block text-muted">
                      Model
                      <input
                        type="text"
                        value={draft.ttsModel}
                        onChange={(e) => set({ ttsModel: e.target.value })}
                        className={field}
                      />
                    </label>
                    <label className="block text-muted">
                      API key
                      <input
                        type="password"
                        value={draft.ttsApiKey}
                        onChange={(e) => set({ ttsApiKey: e.target.value })}
                        className={field}
                      />
                    </label>
                  </>
                )}
              </>
            )}
          </div>

          <div className="px-7 py-4 border-t border-border flex justify-end gap-3">
            <button type="button" onClick={onClose} className="h-10 px-4 rounded text-muted hover:text-ink">
              Cancel
            </button>
            <button type="submit" className="h-10 px-5 rounded bg-primary text-on-primary font-semibold">
              Save
            </button>
          </div>
        </form>
      )}
    </dialog>
  );
};
