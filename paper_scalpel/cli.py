"""
paper_scalpel/cli.py
Unified CLI entrypoint (`scalpel`) for Paper Scalpel 2.0:
- `scalpel serve`: Launches Studio 2.0 FastAPI + React workbench
- `scalpel analyze`: Runs verified 4-module teardown from PDF or arXiv ID
- `scalpel video`: Generates narrated ManimCE explainer video from paper/demo
- `scalpel compare`: Side-by-side diff across 2-4 papers
- `scalpel doctor`: Audits system toolchain & dependencies
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from paper_scalpel.analyzer import MODULE_TITLES, AnalysisModule, PaperAnalyzer
from paper_scalpel.compare import PaperComparator
from paper_scalpel.ingest import fetch_arxiv_paper, parse_arxiv_id
from paper_scalpel.llm_engine import (
    PROVIDER_DEFAULTS,
    ExecutionStrategy,
    HybridLLMEngine,
    LLMConfig,
    ProviderMode,
)
from paper_scalpel.models import ParsedPaper
from paper_scalpel.parser import AcademicPaperParser
from paper_scalpel.verifier import CitationVerifier
from paper_scalpel.video.director import StoryboardDirector
from paper_scalpel.video.pipeline import VideoPipeline
from paper_scalpel.video.sandbox import isolation_available
from paper_scalpel.video.schema import RenderConfig, RenderEvent, VideoStoryboard

load_dotenv()

_PROVIDER_ALIAS: dict[str, ProviderMode] = {
    "ollama": ProviderMode.LOCAL_OLLAMA,
    "llamacpp": ProviderMode.LOCAL_LLAMACPP,
    "moonshot": ProviderMode.CLOUD_MOONSHOT,
    "openai": ProviderMode.CLOUD_OPENAI,
    "gemini": ProviderMode.CLOUD_GEMINI,
    "anthropic": ProviderMode.CLOUD_ANTHROPIC,
    "deepseek": ProviderMode.CLOUD_DEEPSEEK,
    "openrouter": ProviderMode.CLOUD_OPENROUTER,
    "groq": ProviderMode.CLOUD_GROQ,
    "xai": ProviderMode.CLOUD_XAI,
    "custom": ProviderMode.CUSTOM_ENDPOINT,
}

_PROVIDER_ENV_KEYS: dict[ProviderMode, tuple[str, ...]] = {
    ProviderMode.CLOUD_MOONSHOT: ("MOONSHOT_API_KEY", "LLM_API_KEY"),
    ProviderMode.CLOUD_OPENAI: ("OPENAI_API_KEY", "LLM_API_KEY"),
    ProviderMode.CLOUD_GEMINI: ("GEMINI_API_KEY", "LLM_API_KEY"),
    ProviderMode.CLOUD_ANTHROPIC: ("ANTHROPIC_API_KEY", "LLM_API_KEY"),
    ProviderMode.CLOUD_DEEPSEEK: ("DEEPSEEK_API_KEY", "LLM_API_KEY"),
    ProviderMode.CLOUD_OPENROUTER: ("OPENROUTER_API_KEY", "LLM_API_KEY"),
    ProviderMode.CLOUD_GROQ: ("GROQ_API_KEY", "LLM_API_KEY"),
    ProviderMode.CLOUD_XAI: ("XAI_API_KEY", "LLM_API_KEY"),
}


def _is_official_address(provider: ProviderMode, base_url: str) -> bool:
    official = urlsplit(str(PROVIDER_DEFAULTS[provider]["base_url"]))
    given = urlsplit(base_url.strip())
    return (given.scheme, given.netloc.lower()) == (official.scheme, official.netloc)


def resolve_api_key(provider: ProviderMode, explicit_key: str | None, base_url: str) -> str:
    """
    Uses the typed key, or the matching environment key. Environment keys are only sent to
    the provider's own address, so a request cannot redirect them somewhere else.
    """
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if provider in (ProviderMode.LOCAL_OLLAMA, ProviderMode.LOCAL_LLAMACPP):
        return "local-no-key-required"
    if provider not in _PROVIDER_ENV_KEYS or not _is_official_address(provider, base_url):
        return ""
    for env_name in _PROVIDER_ENV_KEYS[provider]:
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return ""


def _build_llm_config_from_args(args: argparse.Namespace) -> LLMConfig:
    provider = _PROVIDER_ALIAS.get(
        getattr(args, "provider", "ollama").lower(),
        ProviderMode.LOCAL_OLLAMA,
    )
    defaults = PROVIDER_DEFAULTS[provider]
    base_url = getattr(args, "base_url", None) or str(defaults["base_url"])
    model_name = getattr(args, "model", None) or str(defaults["default_model"])
    num_ctx = getattr(args, "num_ctx", None) or int(defaults["default_ctx"])
    api_key = resolve_api_key(provider, getattr(args, "api_key", None), base_url)
    return LLMConfig(
        provider_mode=provider,
        base_url=base_url,
        model_name=model_name,
        api_key=api_key,
        num_ctx=int(num_ctx),
        execution_strategy=ExecutionStrategy.AUTO,
    )


def _ingest_source(source: str, strip_references: bool = True) -> ParsedPaper:
    p = Path(source)
    if p.exists() and p.is_file():
        parser = AcademicPaperParser()
        return parser.parse_pdf(p.read_bytes(), strip_references=strip_references)
    if parse_arxiv_id(source):
        paper, _ = fetch_arxiv_paper(source, strip_references=strip_references)
        return paper
    raise FileNotFoundError(
        f"Source '{source}' is neither an existing PDF file nor a valid arXiv ID/URL."
    )


def run_doctor() -> dict[str, dict[str, object]]:
    """Checks local Python, Manim, LaTeX, FFmpeg, Edge-TTS, FastAPI, and UI build status."""
    checks: dict[str, dict[str, object]] = {}
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks["python"] = {"ok": sys.version_info >= (3, 10), "detail": py_ver}

    for binary in ("ffmpeg", "ffprobe", "pdflatex", "latex", "dvisvgm"):
        loc = shutil.which(binary)
        checks[binary] = {"ok": loc is not None, "detail": loc or "not found in PATH"}

    for mod_name in ("manim", "edge_tts", "fastapi", "uvicorn", "fitz", "rank_bm25"):
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", "installed")
            checks[mod_name] = {"ok": True, "detail": str(ver)}
        except Exception as exc:
            checks[mod_name] = {"ok": False, "detail": f"missing ({exc})"}

    isolated = isolation_available()
    checks["ai_scene_isolation"] = {
        "ok": isolated,
        "detail": "bwrap" if isolated else "bwrap not usable: videos use built-in templates only",
    }

    static_index = Path(__file__).resolve().parent / "static" / "index.html"
    checks["studio_ui_build"] = {
        "ok": static_index.exists(),
        "detail": str(static_index) if static_index.exists() else "not built (run npm run build in frontend/)",
    }
    return checks


def _cmd_doctor(_args: argparse.Namespace) -> int:
    checks = run_doctor()
    print("Paper Scalpel 2.0 — System Diagnostics")
    print("-" * 64)
    for name, info in checks.items():
        badge = "[OK]  " if info["ok"] else "[MISS]"
        print(f"{badge} {name:<18} {info['detail']}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "paper_scalpel.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    paper = _ingest_source(args.source, strip_references=not args.keep_references)
    cfg = _build_llm_config_from_args(args)
    engine = HybridLLMEngine(cfg)
    analyzer = PaperAnalyzer(engine=engine, paper=paper)

    print(f"Paper: {paper.title} ({paper.page_count}p, ~{paper.total_tokens_cleaned:,} tokens)")
    print(f"Strategy: {analyzer.effective_strategy.value} | Model: {cfg.model_name}")

    results: dict[str, str] = {}
    for mod in AnalysisModule:
        print(f"\n=== {MODULE_TITLES[mod]} ===")
        stream_gen, _ = analyzer.stream_module_analysis(mod)
        chunks: list[str] = []
        for tok in stream_gen:
            chunks.append(tok)
            if not args.quiet:
                print(tok, end="", flush=True)
        full_txt = "".join(chunks)
        results[mod.value] = full_txt
        report = CitationVerifier.verify(full_txt, paper)
        print(f"\n[Audit] {report.summary()}")
        for item in report.items:
            if item.status != "found":
                print(f"  - {item.status}: {item.reason}")

    if args.out:
        md_out = PaperAnalyzer.export_to_markdown(
            paper, results, cfg.model_name, analyzer.effective_strategy.value
        )
        Path(args.out).write_text(md_out, encoding="utf-8")
        print(f"\nSaved Markdown report -> {args.out}")

    if args.json:
        json_out = PaperAnalyzer.export_to_json(
            paper, results, cfg.model_name, analyzer.effective_strategy.value
        )
        Path(args.json).write_text(json_out, encoding="utf-8")
        print(f"Saved JSON report -> {args.json}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    papers = [_ingest_source(src) for src in args.sources]
    cfg = _build_llm_config_from_args(args)
    comparator = PaperComparator(HybridLLMEngine(cfg))
    out_chunks: list[str] = []
    for tok in comparator.stream_comparison(papers):
        out_chunks.append(tok)
        print(tok, end="", flush=True)
    print()
    if args.out:
        Path(args.out).write_text("".join(out_chunks), encoding="utf-8")
        print(f"Saved comparison -> {args.out}")
    return 0


def _cmd_video(args: argparse.Namespace) -> int:
    cfg = _build_llm_config_from_args(args)
    use_llm = not args.no_llm and (cfg.is_local or bool(cfg.api_key))
    coder_engine = HybridLLMEngine(cfg) if use_llm else None

    if args.storyboard:
        storyboard = VideoStoryboard.model_validate_json(
            Path(args.storyboard).read_text(encoding="utf-8")
        )
    elif args.demo_attention:
        storyboard = StoryboardDirector.build_attention_demo_storyboard(style_preset=args.style)
        use_llm = False
        coder_engine = None
    elif args.source:
        paper = _ingest_source(args.source)
        if use_llm and coder_engine is not None:
            print(f"Generating grounded storyboard via {cfg.model_name}...")
            storyboard = StoryboardDirector.generate_storyboard(
                paper=paper,
                engine=coder_engine,
                target_duration_sec=args.duration,
                style_preset=args.style,
            )
        else:
            storyboard = StoryboardDirector.build_heuristic_storyboard(
                paper=paper,
                target_duration_sec=args.duration,
                style_preset=args.style,
            )
    else:
        raise ValueError("Specify a PDF/arXiv source, `--storyboard <file>`, or `--demo-attention`.")

    out_path = Path(args.out).resolve()
    render_cfg = RenderConfig(
        quality=args.quality,
        tts_mode=args.tts,
        tts_voice=args.voice,
        use_llm_coder=use_llm and not args.template_only,
        burn_subtitles=args.burn_subtitles,
    )

    def _log_event(ev: RenderEvent) -> None:
        print(f"[{ev.step}:{ev.status}] ({int(ev.progress * 100)}%) {ev.message}")

    res = VideoPipeline.render_storyboard(
        storyboard=storyboard,
        output_dir=out_path.parent,
        render_config=render_cfg,
        coder_engine=coder_engine if render_cfg.use_llm_coder else None,
        on_event=_log_event,
        output_filename=out_path.name,
    )
    if not res.ok:
        print(f"Render failed: {res.error}", file=sys.stderr)
        return 1
    print(f"\nVideo ready ({res.total_duration_sec:.1f}s): {res.mp4_path}")
    print(f"Subtitles: {res.srt_path}")
    print(f"Editable Manim Bundle: {res.bundle_path}")
    return 0


def _add_llm_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--provider", default="ollama", choices=sorted(_PROVIDER_ALIAS.keys()))
    p.add_argument("--base-url", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--num-ctx", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="scalpel",
        description="Paper Scalpel 2.0 — Academic Paper Teardown & Manim Video Studio",
    )
    sub = root.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check Manim, LaTeX, FFmpeg, and UI build status.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_srv = sub.add_parser("serve", help="Launch Paper Scalpel Studio 2.0 web server.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    p_ana = sub.add_parser("analyze", help="Run citation-verified 4-module technical teardown.")
    p_ana.add_argument("source", help="Local PDF file path or arXiv ID/URL")
    _add_llm_flags(p_ana)
    p_ana.add_argument("--keep-references", action="store_true")
    p_ana.add_argument("--out", default=None, help="Output Markdown path")
    p_ana.add_argument("--json", default=None, help="Output JSON path")
    p_ana.add_argument("--quiet", action="store_true")
    p_ana.set_defaults(func=_cmd_analyze)

    p_cmp = sub.add_parser("compare", help="Compare 2 to 4 papers side-by-side.")
    p_cmp.add_argument("sources", nargs="+", help="2-4 PDF paths or arXiv IDs/URLs")
    _add_llm_flags(p_cmp)
    p_cmp.add_argument("--out", default=None)
    p_cmp.set_defaults(func=_cmd_compare)

    p_vid = sub.add_parser("video", help="Generate a narrated ManimCE explainer MP4.")
    p_vid.add_argument("source", nargs="?", default=None, help="PDF path or arXiv ID/URL")
    p_vid.add_argument("--demo-attention", action="store_true", help="Render Attention demo storyboard")
    p_vid.add_argument("--storyboard", default=None, help="Existing VideoStoryboard JSON file")
    p_vid.add_argument("--quality", default="low", choices=["low", "medium", "high"])
    p_vid.add_argument("--tts", default="edge", choices=["edge", "openai", "silent"])
    p_vid.add_argument("--voice", default="en-US-AndrewNeural")
    p_vid.add_argument(
        "--style",
        default="arxiv_obsidian",
        choices=["arxiv_obsidian", "3b1b_dark", "chalkboard", "paper_light"],
    )
    p_vid.add_argument("--duration", type=int, default=120)
    p_vid.add_argument("--burn-subtitles", action="store_true")
    p_vid.add_argument("--no-llm", action="store_true", help="Use deterministic storyboard + template scenes")
    p_vid.add_argument("--template-only", action="store_true", help="Skip LLM Manim coding and use ScalpelScene templates")
    p_vid.add_argument("--out", default="explainer.mp4")
    _add_llm_flags(p_vid)
    p_vid.set_defaults(func=_cmd_video)

    return root


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
