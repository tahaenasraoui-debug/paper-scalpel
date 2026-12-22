"""
paper_scalpel/storage.py
SQLite persistence store + local blob management for Paper Scalpel 2.0.
Never stores user API keys.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from paper_scalpel.models import (
    ExtractedEquation,
    ExtractedFigure,
    ExtractedTable,
    ParsedPaper,
)


def default_data_dir() -> Path:
    env_dir = os.environ.get("SCALPEL_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".paper-scalpel").resolve()


def parsed_paper_to_dict(paper: ParsedPaper) -> dict[str, object]:
    return {
        "title": paper.title,
        "authors_or_header": paper.authors_or_header,
        "page_count": paper.page_count,
        "raw_markdown": paper.raw_markdown,
        "cleaned_markdown": paper.cleaned_markdown,
        "sections": paper.sections,
        "references_text": paper.references_text,
        "tables": [asdict(t) for t in paper.tables],
        "total_tokens_raw": paper.total_tokens_raw,
        "total_tokens_cleaned": paper.total_tokens_cleaned,
        "reference_tokens_saved": paper.reference_tokens_saved,
        "source_type": paper.source_type,
        "arxiv_id": paper.arxiv_id,
        "figures": [asdict(f) for f in paper.figures],
        "equations": [asdict(e) for e in paper.equations],
        "page_texts": paper.page_texts,
    }


def dict_to_parsed_paper(data: dict[str, object]) -> ParsedPaper:
    tables = [
        ExtractedTable(
            table_id=str(t["table_id"]),
            page_number=int(t["page_number"]),
            caption=str(t["caption"]),
            markdown=str(t["markdown"]),
            row_count=int(t["row_count"]),
            col_count=int(t["col_count"]),
            bbox=tuple(t["bbox"]) if t.get("bbox") else None,  # type: ignore[arg-type]
        )
        for t in data.get("tables", [])  # type: ignore[union-attr]
    ]
    figures = [
        ExtractedFigure(
            figure_id=str(f["figure_id"]),
            page_number=int(f["page_number"]),
            caption=str(f["caption"]),
            width=int(f["width"]),
            height=int(f["height"]),
            image_b64=str(f.get("image_b64", "")),
            bbox=tuple(f["bbox"]) if f.get("bbox") else None,  # type: ignore[arg-type]
        )
        for f in data.get("figures", [])  # type: ignore[union-attr]
    ]
    equations = [
        ExtractedEquation(
            eq_id=str(e["eq_id"]),
            label=str(e["label"]),
            latex=str(e["latex"]),
            page_number=int(e.get("page_number", 0)),
            section=str(e.get("section", "")),
        )
        for e in data.get("equations", [])  # type: ignore[union-attr]
    ]
    return ParsedPaper(
        title=str(data["title"]),
        authors_or_header=str(data.get("authors_or_header", "")),
        page_count=int(data.get("page_count", 1)),
        raw_markdown=str(data.get("raw_markdown", "")),
        cleaned_markdown=str(data.get("cleaned_markdown", "")),
        sections={str(k): str(v) for k, v in dict(data.get("sections", {})).items()},  # type: ignore[arg-type]
        references_text=str(data.get("references_text", "")),
        tables=tables,
        total_tokens_raw=int(data.get("total_tokens_raw", 0)),
        total_tokens_cleaned=int(data.get("total_tokens_cleaned", 0)),
        reference_tokens_saved=int(data.get("reference_tokens_saved", 0)),
        source_type=str(data.get("source_type", "pdf")),
        arxiv_id=str(data["arxiv_id"]) if data.get("arxiv_id") else None,
        figures=figures,
        equations=equations,
        page_texts=[str(p) for p in list(data.get("page_texts", []))],  # type: ignore[arg-type]
    )


class WorkspaceStore:
    """Thread-safe SQLite workspace store with WAL mode and isolated blob paths."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = (data_dir or default_data_dir()).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.pdfs_dir = self.data_dir / "pdfs"
        self.videos_dir = self.data_dir / "videos"
        self.pdfs_dir.mkdir(parents=True, exist_ok=True)
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "workspace.db"
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    paper_id TEXT PRIMARY KEY,
                    content_hash TEXT UNIQUE,
                    title TEXT NOT NULL,
                    arxiv_id TEXT,
                    source_type TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    tokens_cleaned INTEGER NOT NULL,
                    pdf_path TEXT,
                    parsed_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS analyses (
                    paper_id TEXT NOT NULL,
                    module TEXT NOT NULL,
                    content TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    reasoning TEXT NOT NULL DEFAULT '',
                    verification_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (paper_id, module),
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS storyboards (
                    paper_id TEXT PRIMARY KEY,
                    storyboard_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS render_jobs (
                    job_id TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    mp4_path TEXT DEFAULT '',
                    srt_path TEXT DEFAULT '',
                    bundle_path TEXT DEFAULT '',
                    error TEXT DEFAULT '',
                    events_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def save_paper(
        self,
        paper: ParsedPaper,
        pdf_bytes: bytes | None = None,
        content_hash: str | None = None,
    ) -> str:
        if not content_hash:
            seed = pdf_bytes if pdf_bytes is not None else paper.cleaned_markdown.encode("utf-8")
            content_hash = hashlib.sha256(seed).hexdigest()

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT paper_id, pdf_path FROM papers WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
            if existing is not None:
                paper_id = str(existing["paper_id"])
                pdf_path = str(existing["pdf_path"] or "")
                if pdf_bytes is not None and (not pdf_path or not Path(pdf_path).exists()):
                    target_pdf = self.pdfs_dir / f"{paper_id}.pdf"
                    target_pdf.write_bytes(pdf_bytes)
                    pdf_path = str(target_pdf)
                conn.execute(
                    """
                    UPDATE papers
                    SET title=?, arxiv_id=?, source_type=?, page_count=?, tokens_cleaned=?,
                        pdf_path=?, parsed_json=?
                    WHERE paper_id=?
                    """,
                    (
                        paper.title,
                        paper.arxiv_id,
                        paper.source_type,
                        paper.page_count,
                        paper.total_tokens_cleaned,
                        pdf_path,
                        json.dumps(parsed_paper_to_dict(paper), ensure_ascii=False),
                        paper_id,
                    ),
                )
                return paper_id

            paper_id = uuid.uuid4().hex[:12]
            pdf_path = ""
            if pdf_bytes is not None:
                target_pdf = self.pdfs_dir / f"{paper_id}.pdf"
                target_pdf.write_bytes(pdf_bytes)
                pdf_path = str(target_pdf)

            conn.execute(
                """
                INSERT INTO papers (
                    paper_id, content_hash, title, arxiv_id, source_type,
                    page_count, tokens_cleaned, pdf_path, parsed_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    paper_id,
                    content_hash,
                    paper.title,
                    paper.arxiv_id,
                    paper.source_type,
                    paper.page_count,
                    paper.total_tokens_cleaned,
                    pdf_path,
                    json.dumps(parsed_paper_to_dict(paper), ensure_ascii=False),
                    self._now_iso(),
                ),
            )
            return paper_id

    def list_papers(self) -> list[dict[str, object]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT paper_id, title, arxiv_id, source_type, page_count, tokens_cleaned, created_at
                FROM papers
                ORDER BY created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_paper(self, paper_id: str) -> tuple[ParsedPaper, dict[str, object]] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            if row is None:
                return None
            paper = dict_to_parsed_paper(json.loads(str(row["parsed_json"])))
            meta = {
                "paper_id": str(row["paper_id"]),
                "title": str(row["title"]),
                "arxiv_id": row["arxiv_id"],
                "source_type": str(row["source_type"]),
                "pdf_path": str(row["pdf_path"] or ""),
                "created_at": str(row["created_at"]),
            }
            return paper, meta

    def delete_paper(self, paper_id: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT pdf_path FROM papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            if row is None:
                return False
            pdf_path = str(row["pdf_path"] or "")
            conn.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
        if pdf_path:
            try:
                Path(pdf_path).unlink(missing_ok=True)
            except OSError:
                pass
        return True

    def save_analysis(
        self,
        paper_id: str,
        module: str,
        content: str,
        telemetry: dict[str, object],
        reasoning: str = "",
        verification: dict[str, object] | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analyses (paper_id, module, content, telemetry_json, reasoning, verification_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(paper_id, module) DO UPDATE SET
                    content=excluded.content,
                    telemetry_json=excluded.telemetry_json,
                    reasoning=excluded.reasoning,
                    verification_json=excluded.verification_json,
                    updated_at=excluded.updated_at
                """,
                (
                    paper_id,
                    module,
                    content,
                    json.dumps(telemetry, ensure_ascii=False),
                    reasoning,
                    json.dumps(verification or {}, ensure_ascii=False),
                    self._now_iso(),
                ),
            )

    def get_analyses(self, paper_id: str) -> dict[str, dict[str, object]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM analyses WHERE paper_id = ?", (paper_id,)
            ).fetchall()
            out: dict[str, dict[str, object]] = {}
            for r in rows:
                out[str(r["module"])] = {
                    "content": str(r["content"]),
                    "telemetry": json.loads(str(r["telemetry_json"])),
                    "reasoning": str(r["reasoning"]),
                    "verification": json.loads(str(r["verification_json"] or "{}")),
                    "updated_at": str(r["updated_at"]),
                }
            return out

    def append_chat_message(
        self,
        paper_id: str,
        role: str,
        content: str,
        sources: list[dict[str, object]] | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (paper_id, role, content, sources_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    paper_id,
                    role,
                    content,
                    json.dumps(sources or [], ensure_ascii=False),
                    self._now_iso(),
                ),
            )

    def get_chat_messages(self, paper_id: str) -> list[dict[str, object]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content, sources_json, created_at FROM chat_messages WHERE paper_id = ? ORDER BY id ASC",
                (paper_id,),
            ).fetchall()
            return [
                {
                    "role": str(r["role"]),
                    "content": str(r["content"]),
                    "sources": json.loads(str(r["sources_json"] or "[]")),
                    "created_at": str(r["created_at"]),
                }
                for r in rows
            ]

    def save_storyboard(self, paper_id: str, storyboard_dict: dict[str, object]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO storyboards (paper_id, storyboard_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    storyboard_json=excluded.storyboard_json,
                    updated_at=excluded.updated_at
                """,
                (
                    paper_id,
                    json.dumps(storyboard_dict, ensure_ascii=False),
                    self._now_iso(),
                ),
            )

    def get_storyboard(self, paper_id: str) -> dict[str, object] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT storyboard_json FROM storyboards WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()
            if row is None:
                return None
            return json.loads(str(row["storyboard_json"]))

    def create_render_job(self, job_id: str, paper_id: str) -> None:
        now = self._now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO render_jobs (job_id, paper_id, status, created_at, updated_at)
                VALUES (?, ?, 'queued', ?, ?)
                """,
                (job_id, paper_id, now, now),
            )

    def update_render_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        mp4_path: str | None = None,
        srt_path: str | None = None,
        bundle_path: str | None = None,
        error: str | None = None,
        events: list[dict[str, object]] | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            cur = conn.execute("SELECT * FROM render_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if cur is None:
                return
            conn.execute(
                """
                UPDATE render_jobs
                SET status=?, mp4_path=?, srt_path=?, bundle_path=?, error=?, events_json=?, updated_at=?
                WHERE job_id=?
                """,
                (
                    status if status is not None else cur["status"],
                    mp4_path if mp4_path is not None else cur["mp4_path"],
                    srt_path if srt_path is not None else cur["srt_path"],
                    bundle_path if bundle_path is not None else cur["bundle_path"],
                    error if error is not None else cur["error"],
                    json.dumps(events, ensure_ascii=False) if events is not None else cur["events_json"],
                    self._now_iso(),
                    job_id,
                ),
            )

    def fail_interrupted_render_jobs(self) -> None:
        """Render jobs live in the server process, so any left open died with the last one."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE render_jobs SET status='failed', error=?, updated_at=? "
                "WHERE status IN ('queued', 'running')",
                ("The server stopped before this video finished.", self._now_iso()),
            )

    def get_render_job(self, job_id: str) -> dict[str, object] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM render_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            return {
                "job_id": str(row["job_id"]),
                "paper_id": str(row["paper_id"]),
                "status": str(row["status"]),
                "mp4_path": str(row["mp4_path"]),
                "srt_path": str(row["srt_path"]),
                "bundle_path": str(row["bundle_path"]),
                "error": str(row["error"]),
                "events": json.loads(str(row["events_json"] or "[]")),
                "created_at": str(row["created_at"]),
                "updated_at": str(row["updated_at"]),
            }
