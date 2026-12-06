# Paper Scalpel 2.0

[![CI](https://github.com/tahaenasraoui-debug/paper-scalpel/actions/workflows/ci.yml/badge.svg)](https://github.com/tahaenasraoui-debug/paper-scalpel/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![FastAPI + React](https://img.shields.io/badge/Studio-FastAPI%20%2B%20React-0A8662.svg)
![ManimCE 0.19](https://img.shields.io/badge/Video-ManimCE%20%2B%20Web%20Canvas-30B88B.svg)
![Local AI](https://img.shields.io/badge/Local%20AI-Ollama%20%7C%20llama.cpp-orange.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Local-first academic paper dissection and BYO-API animated explainer studio. Ingest any PDF or arXiv ID (with lossless `.tar.gz` LaTeX source extraction), run a citation-verified 4-module systems teardown + BM25 Q&A + multi-paper comparison, and generate narrated 3Blue1Brown-style **ManimCE** explainer videos (plus zero-install browser canvas previews) using your own local or cloud AI API.

## What's New in 2.0

### 1. Lossless Ingestion & Extraction (`paper_scalpel/ingest.py`, `paper_scalpel/parser.py`)
- **arXiv ID / URL Fetcher:** Fetches Atom metadata, downloads the PDF for split-pane reading, and extracts `.tar.gz`/`.gz` e-print LaTeX sources (with path-traversal, symlink, and SSRF protections) to recover exact equations and section trees losslessly.
- **Spatial Table & Figure Extraction:** Matches `page.find_tables()` bounding boxes to the closest `Table \d+` caption block, resolves Pass-2 Markdown table page numbers, falls back cleanly for borderless `booktabs` layouts, and extracts embedded figures + display equations.

### 2. Verified Analysis, BM25 RAG & Multi-Paper Diff (`analyzer.py`, `verifier.py`, `retrieval.py`, `compare.py`)
- **Deterministic Citation Verifier (`CitationVerifier`):** Audits `[Sec. X]`, `[Eq. Y]`, `[Table Z]`, and `[Fig. N]` tags against parsed artifacts and counts explicit `"Not reported in paper"` disclosures to compute a faithfulness audit score.
- **Chunk-Level BM25 Retrieval:** Indexes paragraph, equation, and table chunks via `rank-bm25` for grounded paper Q&A with page/section source chips.
- **Hierarchical Map-Reduce & Multi-Paper Diff:** Optional section condenser for constrained local contexts, plus side-by-side comparison across 2–4 ingested papers.
- **Per-Task BYO AI Routing (`llm_engine.py`):** Supports Ollama, `llama.cpp`, OpenAI, Anthropic, Google Gemini, Moonshot/Kimi, DeepSeek, OpenRouter, Groq, xAI, and custom OpenAI-compatible endpoints with separate model overrides for Analysis, Manim Coding, Vision QA, and TTS.

### 3. Dual-Backend Manim Explainer Video Studio (`paper_scalpel/video/`)
One grounded JSON **`VideoStoryboard` IR** drives both renderers:
- **Zero-Install Web Canvas Player (`WebManimCanvas`):** Instant interactive 16:9 stage in the browser (KaTeX equations, animated architecture flows, benchmark bars, timeline scrubber, optional Web Speech preview, and client-side WebM export).
- **Sandboxed ManimCE + FFmpeg Pipeline (`ManimSceneCoder` + `VideoPipeline`):**
  1. **Storyboard Director:** Drafts 4–7 grounded scenes from paper equations, tables, and sections (BYO LLM or instant heuristic fallback).
  2. **Audio-First TTS (`narrator.py`):** Generates narration clips via free `edge-tts`, BYO OpenAI `/v1/audio/speech`, or silent pacing before rendering, probing exact clip durations via `ffprobe` and generating `.srt` subtitles.
  3. **`ScalpelScene` Component Kit (`scene_kit.py`):** Layout-safe ManimCE base class preventing overlapping boxes, clipped 16:9 text, and fragile `MathTex` crashes.
  4. **AST Security Gate & Stripped Subprocess (`sandbox.py`):** Rejects forbidden imports/builtins/dunder escapes via `ast.walk` and runs Manim in a stripped environment that never inherits API keys or user `$HOME` secrets.
  5. **Self-Healing Repair Loop & Optional Vision QA (`coder.py`):** Automatically patches Manim/LaTeX traceback errors (up to 3 retries) and optionally inspects 3 keyframes via a vision-capable BYO model before falling back to verified `ScalpelScene` templates.
  6. **FFmpeg Mastering (`composer.py`):** Muxes video + audio (`tpad` cloning when needed), normalizes H.264/AAC, burns optional subtitles, and exports an editable Manim Python project `.zip`.

## System Architecture

```text
   PDF Upload / arXiv ID ──▶ [ingest.py + parser.py] (LaTeX e-print + PDF layout/tables/figures)
                                       │
                                       ▼
                        [WorkspaceStore (SQLite + PDFs)]
                          │            │              │
                          ▼            ▼              ▼
                  [PaperAnalyzer] [BM25Retriever] [StoryboardDirector]
                  (4 Modules SSE) (Chunk Q&A)     (Grounded JSON IR)
                          │                           │
                          ▼                ┌──────────┴──────────┐
                  [CitationVerifier]       ▼                     ▼
                  (Audit Badges)    [WebManimCanvas]    [ManimCE AST Sandbox]
                                    (Instant Preview     ├─ Audio-First TTS
                                     + Browser WebM)     ├─ Self-Heal + Vision QA
                                                         └─ FFmpeg 1080p MP4 + ZIP
                                       │
                                       ▼
                 [FastAPI Server + Studio 2.0 React Workbench (`scalpel serve`)]
```

## Quickstart

### Option A: Local Setup with `uv` (Recommended)

> **Python Version Note:** Manim Community (`pycairo` / `manimpango`) wheels target Python `3.10–3.13`. If your system default is Python 3.14, create an isolated Python 3.12 virtualenv with `uv`. System dependencies for local Manim rendering: `ffmpeg`, `pdflatex`, `dvisvgm`, `cairo`, and `pango`.

```bash
git clone https://github.com/tahaenasraoui-debug/paper-scalpel.git
cd paper-scalpel

# 1. Create isolated Python 3.12 environment and install all extras
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[all,dev]"

# 2. Build the Studio 2.0 React/Vite frontend (outputs into paper_scalpel/static/)
cd frontend && npm ci && npm run build && cd ..

# 3. Verify toolchain and launch Studio 2.0
.venv/bin/scalpel doctor
.venv/bin/scalpel serve
```

Open `http://127.0.0.1:8000` in your browser. Configure your local Ollama/llama.cpp server or Cloud API keys inside the **Settings** modal (API keys stay in browser `localStorage` and are never stored in SQLite).

### Option B: One-Command Docker (Includes TeXLive, Cairo, Pango, FFmpeg & ManimCE)

```bash
docker compose up --build
```

Studio 2.0 launches on `http://localhost:8000` with persistent storage mounted at `scalpel_data`.

## CLI Reference (`scalpel`)

```bash
# Inspect Python, Manim, LaTeX, FFmpeg, Edge-TTS, and frontend build status
scalpel doctor

# Launch Studio 2.0 FastAPI + React workbench
scalpel serve --host 127.0.0.1 --port 8000

# Run verified 4-module teardown from arXiv ID or PDF
scalpel analyze 1706.03762 --provider openai --model gpt-4o --out attention.md --json attention.json

# Generate a narrated Manim explainer MP4 from a paper or built-in Attention demo
scalpel video 1706.03762 --quality medium --tts edge --out attention_explainer.mp4
scalpel video --demo-attention --quality low --tts silent --out demo.mp4

# Compare 2-4 papers side-by-side
scalpel compare 1706.03762 2205.14135 --provider ollama --out diff.md
```

### Legacy Streamlit UI

The original Streamlit app remains functional via backwards-compatible root shims:

```bash
streamlit run app.py
```

## Contributing & Verification

Run all automated checks before opening a pull request:

```bash
.venv/bin/ruff check .
.venv/bin/pytest
cd frontend && npx tsc --noEmit && npm run build
```

Never commit `.env` files, API keys, or copyrighted PDFs.

## License

Released under the **MIT License**.
