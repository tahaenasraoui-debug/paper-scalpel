# Paper Scalpel — Repository Napkin

## Environment & Tooling
- **Python runtime:** System Python is `3.14.10`, which breaks `manim`/`pycairo`/`manimpango` binary wheels. Always use the isolated Python 3.12 virtualenv at `.venv` created via `uv venv --python 3.12 .venv`.
- **Test & Lint commands:**
  - `.venv/bin/ruff check .`
  - `.venv/bin/pytest`
  - `cd frontend && npx tsc --noEmit && npm run build` (outputs to `paper_scalpel/static/`)
- **Verification commands:**
  - `.venv/bin/scalpel doctor`
  - `.venv/bin/scalpel video --demo-attention --quality low --tts silent --out /tmp/scalpel_demo_verify.mp4`

## Architecture & Compatibility Invariants
- **No root modules:** the Streamlit app and root shims were removed in 2.0. Import from `paper_scalpel.*`.
- **Manim Sandbox Security:** Never pass `os.environ` into Manim render subprocesses. Always pass a stripped allowlist env (`PATH`, `HOME`, `TMPDIR`, `PYTHONPATH`, `MPLCONFIGDIR`) after running `validate_manim_ast()`. Never persist user API keys to SQLite or server logs.
- **arXiv Ingest Security:** Allow only `arxiv.org` and `export.arxiv.org` hosts. Guard `/e-print/` tar extraction against path traversal (`..`, absolute paths, symlinks/hardlinks) and unpacked byte/file-count limits.
