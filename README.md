# Paper Scalpel

[![CI](https://github.com/tahaenasraoui-debug/paper-scalpel/actions/workflows/ci.yml/badge.svg)](https://github.com/tahaenasraoui-debug/paper-scalpel/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Paper Scalpel uses a language model to analyse research papers, then checks the model's citations against the paper itself. It works with local models (Ollama, llama.cpp) or your own cloud API key.

![Paper Scalpel analysing the Mamba paper](docs/assets/analysis.png)

*A real run on [Mamba](https://arxiv.org/abs/2312.00752) with `qwen2.5:7b` on a 3 GB GPU, with the model's text unedited. It wrote a score of 1.00 for five different tasks. None of them is in the tables or figures it cites, so all five are marked. Paper by Gu and Dao, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## Why check citations?

Models asked to cite a paper will also cite sections and tables that do not exist. Paper Scalpel reads the real section, table, figure and equation numbers from the PDF, then checks three things:

1. **Does the cited source exist?** `[Sec. 3.7]` in a paper that stops at 3.6 turns red.
2. **Is the number there?** If a sentence says "78.5% [Table 2]", 78.5 should appear with Table 2. If not, it turns amber: check it yourself, because rounded or calculated numbers can still be right.
3. **Is there a source at all?** Numbers with no citation get a dotted underline, because there was nothing to check them against.

### How well does it work?

Measured on eight arXiv papers with planted errors:

| Papers | Fake references caught | Real references wrongly flagged | Altered numbers caught | True numbers wrongly flagged |
| :-- | :-- | :-- | :-- | :-- |
| 5 used while building it | 100% (388/388) | 0% (0/320) | 92.7% (76/82) | 0% (0/42) |
| 3 it had never seen | 100% (176/176) | 1.8% (2/113) | 100% (32/32) | 12.5% (2/16) |

Run it yourself with `python eval/citation_eval.py`. The papers, labels and planted errors are in [`eval/`](eval/).

**What it does not do:**

- It does not judge whether the cited text supports the claim, only that the source and the number are there.
- Numbers without a citation are marked but not checked. Single digits are skipped.
- Table and figure numbers are matched against the whole page, so a wrong number can match something nearby.
- Many PDF tables are read with several rows merged into one. Those rows are left out of charts and videos, so most papers get no charts.
- It needs a PDF with a text layer. If it cannot read a paper's section numbers, it says so.

## Quickstart

You need Python 3.10 to 3.13, Node 22 and [uv](https://docs.astral.sh/uv/). Rendering videos also needs `ffmpeg`, LaTeX with `dvisvgm`, Cairo and Pango.

```bash
git clone https://github.com/tahaenasraoui-debug/paper-scalpel.git
cd paper-scalpel
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[all,dev]"
(cd frontend && npm ci && npm run build)
.venv/bin/scalpel doctor   # shows what is installed and what is missing
.venv/bin/scalpel serve    # http://127.0.0.1:8000
```

Choose a model in **Settings**, then add a PDF or an arXiv ID.

Or use Docker, which includes the video tools:

```bash
docker compose up --build
```

### Command line

```bash
scalpel analyze 2312.00752 --model qwen2.5:7b --out mamba.md
scalpel analyze paper.pdf --provider openai --model gpt-4o
scalpel compare 1706.03762 2312.00752 --out diff.md
scalpel video 2312.00752 --no-llm --tts silent --out mamba.mp4
```

## What else it does

- **Four-part analysis:** summary, method and maths, benchmarks, and weaknesses.
- **A walkthrough** of the paper in five short scenes, next to its slides.
- **Questions about a paper**, answered from the most relevant passages with links to the source.
- **Side-by-side comparison** of two to four papers.
- **Explainer videos** made with [Manim](https://www.manim.community/), with narration and subtitles. Without a model, a video uses only the paper's own text, equations and table values.

![Three scenes from the generated Mamba video](docs/assets/video.gif)

*Three scenes from a video of the Mamba paper made without a model, shortened and sped up.*

## Security

- **AI-written video code runs in isolation.** It uses [bubblewrap](https://github.com/containers/bubblewrap): no network, no access to your files, and only a temporary folder to write to. Without bubblewrap (macOS, Windows, Docker), videos use the built-in templates instead.
- **Keys in `.env` only go to that provider's official address.** For a custom address, type the key in. Keys typed in Settings stay in your browser and are sent with each request; they are never saved on the server.
- **The server has no login.** It listens on your computer only, and so does the Docker setup. Do not expose it to a network.

## How it fits together

```text
PDF or arXiv ID
      │
      ▼
ingest.py, parser.py ──▶ storage.py (SQLite)
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
   analyzer.py           retrieval.py          video/ (storyboard,
   (four modules)        (BM25 search)         narration, Manim)
        │                     │
        └──────────┬──────────┘
                   ▼
   verifier.py + paper_index.py
   (do the citations hold up?)
```

`server.py` (FastAPI) and `cli.py` sit on top. The web app is in `frontend/` (React).

## Development

```bash
.venv/bin/ruff check .
.venv/bin/pytest
(cd frontend && npx tsc --noEmit && npm run build)
```

Please do not commit API keys or copyrighted PDFs.

## License

[MIT](LICENSE)
