"""
paper_scalpel/server.py
FastAPI SSE backend for Paper Scalpel Studio 2.0.
Handles PDF/arXiv ingestion, parallel & single-module streaming teardowns,
BM25-grounded chat, multi-paper comparison, storyboard editing, and background
ManimCE video render jobs.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import queue
import threading
import uuid
from collections.abc import Generator
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from paper_scalpel.analyzer import AnalysisModule, PaperAnalyzer
from paper_scalpel.cli import resolve_api_key, run_doctor
from paper_scalpel.compare import PaperComparator
from paper_scalpel.ingest import fetch_arxiv_paper
from paper_scalpel.llm_engine import (
    PROVIDER_DEFAULTS,
    PROVIDER_MODEL_SUGGESTIONS,
    ExecutionStrategy,
    HybridLLMEngine,
    LLMConfig,
    ProviderMode,
)
from paper_scalpel.models import ParsedPaper
from paper_scalpel.page_view import locate_source, page_sizes, render_page
from paper_scalpel.parser import AcademicPaperParser, estimate_tokens
from paper_scalpel.storage import WorkspaceStore
from paper_scalpel.verifier import CitationVerifier
from paper_scalpel.video.director import StoryboardDirector
from paper_scalpel.video.pipeline import VideoPipeline
from paper_scalpel.video.schema import RenderConfig, RenderEvent, StylePreset, VideoStoryboard

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_STATIC_DIR = Path(__file__).resolve().parent / "static"


class LLMConfigPayload(BaseModel):
    provider_mode: str = ProviderMode.LOCAL_OLLAMA.value
    base_url: str = "http://localhost:11434/v1"
    model_name: str = "qwen2.5:7b-instruct"
    api_key: str = ""
    temperature: float = 0.15
    num_ctx: int = 16384
    max_output_tokens: int = 3072
    execution_strategy: str = ExecutionStrategy.AUTO.value
    strip_references: bool = True


class ArxivIngestRequest(BaseModel):
    arxiv_id_or_url: str = Field(..., min_length=3, max_length=200)
    strip_references: bool = True


class DetectModelsRequest(BaseModel):
    base_url: str
    api_key: str = ""


class AnalyzeRequest(BaseModel):
    llm: LLMConfigPayload = Field(default_factory=LLMConfigPayload)
    hierarchical_map: bool = False


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    llm: LLMConfigPayload = Field(default_factory=LLMConfigPayload)


class CompareRequest(BaseModel):
    paper_ids: list[str] = Field(..., min_length=2, max_length=4)
    llm: LLMConfigPayload = Field(default_factory=LLMConfigPayload)


class StoryboardGenerateRequest(BaseModel):
    llm: LLMConfigPayload = Field(default_factory=LLMConfigPayload)
    target_duration_sec: int = Field(default=120, ge=30, le=600)
    style_preset: StylePreset = "3b1b_dark"
    use_llm: bool = True


class VideoRenderRequest(BaseModel):
    coder_llm: LLMConfigPayload | None = None
    vision_llm: LLMConfigPayload | None = None
    render_config: RenderConfig = Field(default_factory=RenderConfig)


def _to_llm_config(payload: LLMConfigPayload) -> LLMConfig:
    provider = ProviderMode.CUSTOM_ENDPOINT
    for pm in ProviderMode:
        if payload.provider_mode in (pm.value, pm.name):
            provider = pm
            break

    strategy = ExecutionStrategy.AUTO
    for es in ExecutionStrategy:
        if payload.execution_strategy in (es.value, es.name):
            strategy = es
            break

    api_key = resolve_api_key(provider, payload.api_key, payload.base_url)
    return LLMConfig(
        provider_mode=provider,
        base_url=payload.base_url,
        model_name=payload.model_name,
        api_key=api_key,
        temperature=payload.temperature,
        num_ctx=payload.num_ctx,
        max_output_tokens=payload.max_output_tokens,
        execution_strategy=strategy,
        strip_references=payload.strip_references,
    )


def _sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _serialize_paper_detail(
    paper_id: str,
    paper: ParsedPaper,
    meta: dict[str, object],
    analyses: dict[str, dict[str, object]],
    chat_messages: list[dict[str, object]],
    storyboard: dict[str, object] | None,
) -> dict[str, object]:
    return {
        "paper_id": paper_id,
        "title": paper.title,
        "authors_or_header": paper.authors_or_header,
        "arxiv_id": paper.arxiv_id,
        "source_type": paper.source_type,
        "has_pdf": bool(meta.get("pdf_path")) and Path(str(meta["pdf_path"])).exists(),
        "page_count": paper.page_count,
        "total_tokens_raw": paper.total_tokens_raw,
        "total_tokens_cleaned": paper.total_tokens_cleaned,
        "reference_tokens_saved": paper.reference_tokens_saved,
        "sections": [
            {
                "name": name,
                "content": txt,
                "tokens": estimate_tokens(txt),
            }
            for name, txt in paper.sections.items()
        ],
        "tables": [asdict(t) for t in paper.tables],
        "equations": [asdict(e) for e in paper.equations],
        "figures": [asdict(f) for f in paper.figures],
        "benchmarks": PaperAnalyzer.extract_structured_benchmarks(paper),
        "analyses": analyses,
        "chat_messages": chat_messages,
        "storyboard": storyboard,
    }


class JobManager:
    """Thread-safe background video render job coordinator with live SSE subscribers."""

    def __init__(self, store: WorkspaceStore) -> None:
        self.store = store
        store.fail_interrupted_render_jobs()
        self._lock = threading.Lock()
        self._queues: dict[str, list[queue.Queue[dict[str, object] | None]]] = {}
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    def start_job(
        self,
        paper_id: str,
        storyboard: VideoStoryboard,
        render_cfg: RenderConfig,
        coder_cfg: LLMConfig | None,
        vision_cfg: LLMConfig | None,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        self.store.create_render_job(job_id, paper_id)
        with self._lock:
            self._queues[job_id] = []
        self._executor.submit(
            self._run_job,
            job_id,
            paper_id,
            storyboard,
            render_cfg,
            coder_cfg,
            vision_cfg,
        )
        return job_id

    def _publish(self, job_id: str, payload: dict[str, object] | None) -> None:
        with self._lock:
            for q in self._queues.get(job_id, []):
                q.put(payload)

    def _record(
        self, job_id: str, events: list[dict[str, object]], event: dict[str, object]
    ) -> None:
        """Saves and publishes an event in one step, so a new subscriber gets it exactly once."""
        with self._lock:
            events.append(event)
            self.store.update_render_job(job_id, events=events)
            for q in self._queues.get(job_id, []):
                q.put(event)

    def subscribe(self, job_id: str) -> queue.Queue[dict[str, object] | None]:
        """Replays past events, then follows live ones. `None` marks the end of the job."""
        q: queue.Queue[dict[str, object] | None] = queue.Queue()
        # Reading and registering under one lock stops the job from finishing in between.
        with self._lock:
            job = self.store.get_render_job(job_id)
            if job is not None:
                for ev in job.get("events", []):  # type: ignore[union-attr]
                    q.put(ev)
            if job is None or job["status"] in ("completed", "failed"):
                q.put(None)
            else:
                self._queues.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: queue.Queue[dict[str, object] | None]) -> None:
        with self._lock:
            subs = self._queues.get(job_id)
            if subs and q in subs:
                subs.remove(q)

    def _run_job(
        self,
        job_id: str,
        paper_id: str,
        storyboard: VideoStoryboard,
        render_cfg: RenderConfig,
        coder_cfg: LLMConfig | None,
        vision_cfg: LLMConfig | None,
    ) -> None:
        events: list[dict[str, object]] = []
        self.store.update_render_job(job_id, status="running")

        def _on_event(ev: RenderEvent) -> None:
            self._record(job_id, events, ev.model_dump())

        try:
            coder_engine = HybridLLMEngine(coder_cfg) if coder_cfg is not None else None
            vision_engine = HybridLLMEngine(vision_cfg) if vision_cfg is not None else None
            out_dir = self.store.videos_dir / paper_id / job_id
            res = VideoPipeline.render_storyboard(
                storyboard=storyboard,
                output_dir=out_dir,
                render_config=render_cfg,
                coder_engine=coder_engine,
                vision_engine=vision_engine,
                on_event=_on_event,
            )
            if res.ok:
                self.store.update_render_job(
                    job_id,
                    status="completed",
                    mp4_path=res.mp4_path,
                    srt_path=res.srt_path,
                    bundle_path=res.bundle_path,
                    events=events,
                )
            else:
                self.store.update_render_job(
                    job_id,
                    status="failed",
                    error=res.error,
                    events=events,
                )
        except Exception as exc:
            err_ev = RenderEvent(
                step="error",
                status="error",
                progress=1.0,
                message=str(exc),
            ).model_dump()
            self._record(job_id, events, err_ev)
            self.store.update_render_job(job_id, status="failed", error=str(exc))
        finally:
            self._publish(job_id, None)


def create_app(data_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Paper Scalpel Studio 2.0", version="2.0.0")
    store = WorkspaceStore(data_dir=data_dir)
    jobs = JobManager(store)
    app.state.store = store
    app.state.jobs = jobs

    cors_raw = os.environ.get(
        "SCALPEL_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
    )
    origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": "2.0.0"}

    @app.get("/api/doctor")
    def doctor() -> dict[str, dict[str, object]]:
        return run_doctor()

    @app.get("/api/providers")
    def list_providers() -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for pm in ProviderMode:
            defs = PROVIDER_DEFAULTS[pm]
            out.append(
                {
                    "id": pm.name,
                    "label": pm.value,
                    "base_url": defs["base_url"],
                    "default_model": defs["default_model"],
                    "is_local": defs["is_local"],
                    "default_ctx": defs["default_ctx"],
                    "suggestions": PROVIDER_MODEL_SUGGESTIONS.get(pm, [defs["default_model"]]),
                }
            )
        return out

    @app.post("/api/providers/detect")
    def detect_models(req: DetectModelsRequest) -> dict[str, object]:
        ok, models, msg = HybridLLMEngine.check_endpoint_and_list_models(
            base_url=req.base_url,
            api_key=req.api_key or "local-no-key-required",
        )
        return {"ok": ok, "models": models, "message": msg}

    @app.get("/api/papers")
    def list_papers() -> list[dict[str, object]]:
        return store.list_papers()

    @app.post("/api/papers/upload")
    async def upload_pdf(
        file: Annotated[UploadFile, File(...)],
        strip_references: Annotated[bool, Form()] = True,
    ) -> dict[str, object]:
        pdf_bytes = await file.read()
        if len(pdf_bytes) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="PDF exceeds 50 MB upload limit.")
        if not pdf_bytes.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

        parser = AcademicPaperParser()
        parsed = parser.parse_pdf(pdf_bytes, strip_references=strip_references)
        paper_id = store.save_paper(parsed, pdf_bytes=pdf_bytes)
        record = store.get_paper(paper_id)
        assert record is not None
        p_obj, meta = record
        return _serialize_paper_detail(paper_id, p_obj, meta, {}, [], None)

    @app.post("/api/papers/arxiv")
    def ingest_arxiv(req: ArxivIngestRequest) -> dict[str, object]:
        try:
            parsed, pdf_bytes = fetch_arxiv_paper(
                req.arxiv_id_or_url,
                strip_references=req.strip_references,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"arXiv fetch failed: {exc}") from exc

        paper_id = store.save_paper(parsed, pdf_bytes=pdf_bytes)
        record = store.get_paper(paper_id)
        assert record is not None
        p_obj, meta = record
        return _serialize_paper_detail(
            paper_id,
            p_obj,
            meta,
            store.get_analyses(paper_id),
            store.get_chat_messages(paper_id),
            store.get_storyboard(paper_id),
        )

    @app.get("/api/papers/{paper_id}")
    def get_paper(paper_id: str) -> dict[str, object]:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        p_obj, meta = record
        return _serialize_paper_detail(
            paper_id,
            p_obj,
            meta,
            store.get_analyses(paper_id),
            store.get_chat_messages(paper_id),
            store.get_storyboard(paper_id),
        )

    @app.delete("/api/papers/{paper_id}")
    def delete_paper(paper_id: str) -> dict[str, bool]:
        if not store.delete_paper(paper_id):
            raise HTTPException(status_code=404, detail="Paper not found.")
        return {"deleted": True}

    def _pdf_path(paper_id: str) -> Path:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        pdf_path = Path(str(record[1].get("pdf_path") or ""))
        if not pdf_path.is_file():
            raise HTTPException(status_code=404, detail="Original PDF not cached for this paper.")
        return pdf_path

    @app.get("/api/papers/{paper_id}/pdf")
    def get_paper_pdf(paper_id: str) -> FileResponse:
        return FileResponse(
            _pdf_path(paper_id),
            media_type="application/pdf",
            filename=f"{paper_id}.pdf",
            content_disposition_type="inline",
        )

    @app.get("/api/papers/{paper_id}/pages")
    def get_page_sizes(paper_id: str) -> list[dict[str, float]]:
        return page_sizes(_pdf_path(paper_id))

    @app.get("/api/papers/{paper_id}/pages/{page_number}")
    def get_page_image(
        paper_id: str, page_number: int, width: Annotated[int, Query(ge=100, le=2000)] = 1200
    ) -> Response:
        image = render_page(_pdf_path(paper_id), page_number, width)
        if image is None:
            raise HTTPException(status_code=404, detail="No such page.")
        return Response(image, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/papers/{paper_id}/locate")
    def locate_in_pdf(paper_id: str, kind: str, ref: str) -> dict[str, object]:
        found = locate_source(_pdf_path(paper_id), kind, ref[:80])
        return found or {"page": None}

    @app.get("/api/papers/{paper_id}/benchmarks")
    def get_benchmarks(paper_id: str) -> list[dict[str, object]]:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        return PaperAnalyzer.extract_structured_benchmarks(record[0])

    @app.post("/api/papers/{paper_id}/analyze/{module_name}")
    def analyze_module(
        paper_id: str, module_name: str, req: AnalyzeRequest
    ) -> StreamingResponse:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        try:
            module = AnalysisModule(module_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Unknown module '{module_name}'.") from exc

        paper, _ = record
        engine = HybridLLMEngine(_to_llm_config(req.llm))
        analyzer = PaperAnalyzer(engine=engine, paper=paper)

        def _event_stream() -> Generator[str, None, None]:
            try:
                stream_gen, telemetry = analyzer.stream_module_analysis(
                    module, hierarchical_map=req.hierarchical_map
                )
                yield _sse("telemetry", {"module": module.value, **telemetry})
                parts: list[str] = []
                for tok in stream_gen:
                    parts.append(tok)
                    yield _sse("token", {"module": module.value, "text": tok})
                full_text = "".join(parts)
                reasoning = engine.last_reasoning_content.strip()
                if reasoning:
                    yield _sse("reasoning", {"module": module.value, "text": reasoning})
                verif = CitationVerifier.verify(full_text, paper).to_dict()
                store.save_analysis(
                    paper_id,
                    module.value,
                    full_text,
                    telemetry,
                    reasoning=reasoning,
                    verification=verif,
                )
                yield _sse("verification", {"module": module.value, "verification": verif})
                yield _sse("done", {"module": module.value})
            except Exception as exc:
                yield _sse("error", {"module": module.value, "message": str(exc)})

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    @app.post("/api/papers/{paper_id}/analyze-all")
    def analyze_all(paper_id: str, req: AnalyzeRequest) -> StreamingResponse:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        paper, _ = record
        llm_cfg = _to_llm_config(req.llm)

        def _parallel_stream() -> Generator[str, None, None]:
            q: queue.Queue[str | None] = queue.Queue()
            modules = list(AnalysisModule)

            def _worker(mod: AnalysisModule) -> None:
                try:
                    eng = HybridLLMEngine(llm_cfg)
                    ana = PaperAnalyzer(engine=eng, paper=paper)
                    gen, telemetry = ana.stream_module_analysis(
                        mod, hierarchical_map=req.hierarchical_map
                    )
                    q.put(_sse("telemetry", {"module": mod.value, **telemetry}))
                    chunks: list[str] = []
                    for tok in gen:
                        chunks.append(tok)
                        q.put(_sse("token", {"module": mod.value, "text": tok}))
                    full_text = "".join(chunks)
                    reasoning = eng.last_reasoning_content.strip()
                    if reasoning:
                        q.put(_sse("reasoning", {"module": mod.value, "text": reasoning}))
                    verif = CitationVerifier.verify(full_text, paper).to_dict()
                    store.save_analysis(
                        paper_id,
                        mod.value,
                        full_text,
                        telemetry,
                        reasoning=reasoning,
                        verification=verif,
                    )
                    q.put(_sse("verification", {"module": mod.value, "verification": verif}))
                    q.put(_sse("module_done", {"module": mod.value}))
                except Exception as exc:
                    q.put(_sse("error", {"module": mod.value, "message": str(exc)}))

            def _coordinator() -> None:
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [pool.submit(_worker, m) for m in modules]
                    for fut in futures:
                        fut.result()
                q.put(_sse("done", {"status": "all_complete"}))
                q.put(None)

            threading.Thread(target=_coordinator, daemon=True).start()
            while True:
                item = q.get()
                if item is None:
                    break
                yield item

        return StreamingResponse(_parallel_stream(), media_type="text/event-stream")

    @app.post("/api/papers/{paper_id}/chat")
    def chat_with_paper(paper_id: str, req: ChatRequest) -> StreamingResponse:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        paper, _ = record
        history = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in store.get_chat_messages(paper_id)
        ]
        engine = HybridLLMEngine(_to_llm_config(req.llm))
        analyzer = PaperAnalyzer(engine=engine, paper=paper)

        def _chat_stream() -> Generator[str, None, None]:
            try:
                stream_gen, chunks = analyzer.stream_chunk_grounded_chat(
                    question=req.question,
                    chat_history=history,
                )
                src_payload = [
                    {
                        "chunk_id": ch.chunk_id,
                        "section": ch.section,
                        "kind": ch.kind,
                        "page_number": ch.page_number,
                    }
                    for ch in chunks
                ]
                yield _sse("sources", {"sources": src_payload})
                parts: list[str] = []
                for tok in stream_gen:
                    parts.append(tok)
                    yield _sse("token", {"text": tok})
                answer = "".join(parts)
                reasoning = engine.last_reasoning_content.strip()
                if reasoning:
                    yield _sse("reasoning", {"text": reasoning})
                verif = CitationVerifier.verify(answer, paper).to_dict()
                store.append_chat_message(paper_id, "user", req.question)
                store.append_chat_message(paper_id, "assistant", answer, sources=src_payload)
                yield _sse("verification", {"verification": verif})
                yield _sse("done", {"status": "complete"})
            except Exception as exc:
                yield _sse("error", {"message": str(exc)})

        return StreamingResponse(_chat_stream(), media_type="text/event-stream")

    @app.get("/api/papers/{paper_id}/export/{fmt}")
    def export_paper_report(paper_id: str, fmt: str) -> Response:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        paper, _ = record
        analyses = store.get_analyses(paper_id)
        results = {mod: str(data["content"]) for mod, data in analyses.items()}
        model_name = "unknown"
        strategy_name = ExecutionStrategy.AUTO.value
        for data in analyses.values():
            tel = data.get("telemetry")
            if isinstance(tel, dict):
                model_name = str(tel.get("model", model_name))
                strategy_name = str(tel.get("strategy", strategy_name))
                break

        if fmt == "md":
            content = PaperAnalyzer.export_to_markdown(paper, results, model_name, strategy_name)
            return Response(
                content=content,
                media_type="text/markdown",
                headers={"Content-Disposition": f'attachment; filename="{paper_id}_teardown.md"'},
            )
        if fmt == "json":
            content = PaperAnalyzer.export_to_json(paper, results, model_name, strategy_name)
            return Response(
                content=content,
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{paper_id}_teardown.json"'},
            )
        raise HTTPException(status_code=400, detail="Format must be 'md' or 'json'.")

    @app.post("/api/compare")
    def compare_papers(req: CompareRequest) -> StreamingResponse:
        papers: list[ParsedPaper] = []
        for pid in req.paper_ids:
            rec = store.get_paper(pid)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Paper '{pid}' not found.")
            papers.append(rec[0])
        engine = HybridLLMEngine(_to_llm_config(req.llm))
        comparator = PaperComparator(engine)

        def _cmp_stream() -> Generator[str, None, None]:
            try:
                for tok in comparator.stream_comparison(papers):
                    yield _sse("token", {"text": tok})
                yield _sse("done", {"status": "complete"})
            except Exception as exc:
                yield _sse("error", {"message": str(exc)})

        return StreamingResponse(_cmp_stream(), media_type="text/event-stream")

    @app.post("/api/papers/{paper_id}/video/storyboard")
    def create_storyboard(paper_id: str, req: StoryboardGenerateRequest) -> JSONResponse:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        paper, _ = record
        analyses = {k: str(v["content"]) for k, v in store.get_analyses(paper_id).items()}

        if req.use_llm:
            cfg = _to_llm_config(req.llm)
            engine = HybridLLMEngine(cfg)
            try:
                sb = StoryboardDirector.generate_storyboard(
                    paper=paper,
                    engine=engine,
                    analysis_results=analyses,
                    target_duration_sec=req.target_duration_sec,
                    style_preset=req.style_preset,
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=(
                        f"AI Storyboard Director failed: {exc}. "
                        "Check your model in Settings or use 'Instant Offline Draft'."
                    ),
                ) from exc
        else:
            sb = StoryboardDirector.build_heuristic_storyboard(
                paper=paper,
                target_duration_sec=req.target_duration_sec,
                style_preset=req.style_preset,
            )

        sb_dict = sb.model_dump()
        store.save_storyboard(paper_id, sb_dict)
        return JSONResponse(sb_dict)

    @app.get("/api/papers/{paper_id}/video/storyboard")
    def get_storyboard(paper_id: str) -> JSONResponse:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        sb = store.get_storyboard(paper_id)
        if sb is None:
            sb = StoryboardDirector.build_heuristic_storyboard(record[0]).model_dump()
            store.save_storyboard(paper_id, sb)
        return JSONResponse(sb)

    @app.put("/api/papers/{paper_id}/video/storyboard")
    def update_storyboard(paper_id: str, storyboard: VideoStoryboard) -> JSONResponse:
        if store.get_paper(paper_id) is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        sb_dict = storyboard.model_dump()
        store.save_storyboard(paper_id, sb_dict)
        return JSONResponse(sb_dict)

    @app.post("/api/papers/{paper_id}/video/render")
    def start_video_render(paper_id: str, req: VideoRenderRequest) -> dict[str, str]:
        record = store.get_paper(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        sb_dict = store.get_storyboard(paper_id)
        if sb_dict is None:
            storyboard = StoryboardDirector.build_heuristic_storyboard(record[0])
            store.save_storyboard(paper_id, storyboard.model_dump())
        else:
            storyboard = VideoStoryboard.model_validate(sb_dict)

        coder_cfg = _to_llm_config(req.coder_llm) if req.coder_llm is not None else None
        vision_cfg = _to_llm_config(req.vision_llm) if req.vision_llm is not None else None
        job_id = jobs.start_job(
            paper_id=paper_id,
            storyboard=storyboard,
            render_cfg=req.render_config,
            coder_cfg=coder_cfg,
            vision_cfg=vision_cfg,
        )
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, object]:
        job = store.get_render_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job

    @app.get("/api/jobs/{job_id}/events")
    def stream_job_events(job_id: str) -> StreamingResponse:
        if store.get_render_job(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found.")

        def _job_stream() -> Generator[str, None, None]:
            q = jobs.subscribe(job_id)
            try:
                while True:
                    item = q.get()
                    if item is None:
                        job = store.get_render_job(job_id) or {}
                        yield _sse(
                            "done",
                            {
                                "job_id": job_id,
                                "status": job.get("status", "unknown"),
                                "error": job.get("error", ""),
                            },
                        )
                        break
                    yield _sse("render", item)
            finally:
                jobs.unsubscribe(job_id, q)

        return StreamingResponse(_job_stream(), media_type="text/event-stream")

    @app.get("/api/jobs/{job_id}/artifact/{kind}")
    def download_job_artifact(job_id: str, kind: str) -> FileResponse:
        job = store.get_render_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        path_map = {
            "mp4": (str(job.get("mp4_path") or ""), "video/mp4", f"scalpel_{job_id}.mp4"),
            "srt": (str(job.get("srt_path") or ""), "text/plain", f"scalpel_{job_id}.srt"),
            "bundle": (str(job.get("bundle_path") or ""), "application/zip", f"scalpel_manim_{job_id}.zip"),
        }
        if kind not in path_map:
            raise HTTPException(status_code=400, detail="Artifact kind must be mp4, srt, or bundle.")
        raw_path, mime, fname = path_map[kind]
        if not raw_path or not Path(raw_path).exists():
            raise HTTPException(status_code=404, detail=f"Artifact '{kind}' not ready.")
        return FileResponse(raw_path, media_type=mime, filename=fname)

    # Serve production React/Vite bundle when built into paper_scalpel/static/
    if _STATIC_DIR.exists() and (_STATIC_DIR / "index.html").exists():
        assets_dir = _STATIC_DIR / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (_STATIC_DIR / full_path).resolve()
            if full_path and str(candidate).startswith(str(_STATIC_DIR.resolve())) and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(_STATIC_DIR / "index.html")

    return app


app = create_app()
