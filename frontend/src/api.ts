import type {
  AnalysisModuleId,
  LLMConfigPayload,
  PaperDetail,
  PaperSummary,
  ProviderPreset,
  RenderConfigPayload,
  RenderEvent,
  StylePreset,
  VideoStoryboard,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || err.message || msg;
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export async function consumeSse(
  url: string,
  init: RequestInit,
  onEvent: (event: string, data: Record<string, unknown>) => void
): Promise<void> {
  const res = await fetch(url, init);
  if (!res.ok || !res.body) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIdx = buffer.indexOf("\n\n");
    while (sepIdx !== -1) {
      const rawBlock = buffer.slice(0, sepIdx);
      buffer = buffer.slice(sepIdx + 2);
      sepIdx = buffer.indexOf("\n\n");

      let evName = "message";
      const dataLines: string[] = [];
      for (const line of rawBlock.split("\n")) {
        if (line.startsWith("event:")) {
          evName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length > 0) {
        try {
          const parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
          onEvent(evName, parsed);
        } catch {
          // ignore non-json heartbeat
        }
      }
    }
  }
}

export const api = {
  getPageSizes: (paperId: string) =>
    jsonFetch<Array<{ width: number; height: number }>>(`/api/papers/${paperId}/pages`),

  locate: (paperId: string, kind: string, ref: string) =>
    jsonFetch<{ page: number | null; box?: number[] }>(
      `/api/papers/${paperId}/locate?${new URLSearchParams({ kind, ref })}`
    ),

  getDoctor: () => jsonFetch<Record<string, { ok: boolean; detail: string }>>("/api/doctor"),
  getProviders: () => jsonFetch<ProviderPreset[]>("/api/providers"),
  detectModels: (base_url: string, api_key: string) =>
    jsonFetch<{ ok: boolean; models: string[]; message: string }>("/api/providers/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ base_url, api_key }),
    }),
  listPapers: () => jsonFetch<PaperSummary[]>("/api/papers"),
  getPaper: (id: string) => jsonFetch<PaperDetail>(`/api/papers/${id}`),
  deletePaper: (id: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/papers/${id}`, { method: "DELETE" }),
  uploadPdf: async (file: File, stripReferences: boolean): Promise<PaperDetail> => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("strip_references", String(stripReferences));
    return jsonFetch<PaperDetail>("/api/papers/upload", { method: "POST", body: fd });
  },
  ingestArxiv: (arxiv_id_or_url: string, strip_references: boolean) =>
    jsonFetch<PaperDetail>("/api/papers/arxiv", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ arxiv_id_or_url, strip_references }),
    }),
  streamModule: (
    paperId: string,
    module: AnalysisModuleId,
    llm: LLMConfigPayload,
    hierarchical_map: boolean,
    onEvent: (event: string, data: Record<string, unknown>) => void
  ) =>
    consumeSse(
      `/api/papers/${paperId}/analyze/${module}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ llm, hierarchical_map }),
      },
      onEvent
    ),
  streamAllModules: (
    paperId: string,
    llm: LLMConfigPayload,
    hierarchical_map: boolean,
    onEvent: (event: string, data: Record<string, unknown>) => void
  ) =>
    consumeSse(
      `/api/papers/${paperId}/analyze-all`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ llm, hierarchical_map }),
      },
      onEvent
    ),
  streamChat: (
    paperId: string,
    question: string,
    llm: LLMConfigPayload,
    onEvent: (event: string, data: Record<string, unknown>) => void
  ) =>
    consumeSse(
      `/api/papers/${paperId}/chat`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, llm }),
      },
      onEvent
    ),
  streamCompare: (
    paper_ids: string[],
    llm: LLMConfigPayload,
    onEvent: (event: string, data: Record<string, unknown>) => void
  ) =>
    consumeSse(
      "/api/compare",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paper_ids, llm }),
      },
      onEvent
    ),
  generateStoryboard: (
    paperId: string,
    llm: LLMConfigPayload,
    opts: { target_duration_sec: number; style_preset: StylePreset; use_llm: boolean }
  ) =>
    jsonFetch<VideoStoryboard>(`/api/papers/${paperId}/video/storyboard`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ llm, ...opts }),
    }),
  saveStoryboard: (paperId: string, storyboard: VideoStoryboard) =>
    jsonFetch<VideoStoryboard>(`/api/papers/${paperId}/video/storyboard`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(storyboard),
    }),
  startVideoRender: (
    paperId: string,
    payload: {
      coder_llm: LLMConfigPayload | null;
      vision_llm: LLMConfigPayload | null;
      render_config: RenderConfigPayload;
    }
  ) =>
    jsonFetch<{ job_id: string }>(`/api/papers/${paperId}/video/render`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  streamJobEvents: (
    jobId: string,
    onRenderEvent: (ev: RenderEvent) => void,
    onDone: (status: string, error: string) => void
  ) =>
    consumeSse(`/api/jobs/${jobId}/events`, { method: "GET" }, (event, data) => {
      if (event === "render") {
        onRenderEvent(data as unknown as RenderEvent);
      } else if (event === "done") {
        onDone(String(data.status || "unknown"), String(data.error || ""));
      }
    }),
};
