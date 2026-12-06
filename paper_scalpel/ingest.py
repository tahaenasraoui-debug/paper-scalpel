"""
paper_scalpel/ingest.py
SSRF-safe arXiv ID/URL ingestion with Atom metadata lookup, PDF download,
and path-traversal-guarded LaTeX e-print tar/gz source extraction.
"""

from __future__ import annotations

import gzip
import io
import os
import re
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

import httpx

from paper_scalpel.models import ParsedPaper
from paper_scalpel.parser import AcademicPaperParser

_ALLOWED_ARXIV_HOSTS = frozenset({"arxiv.org", "export.arxiv.org", "www.arxiv.org"})
_ARXIV_NEW_ID_RE = re.compile(r"(\d{4}\.\d{4,5}(?:v\d+)?)")
_ARXIV_OLD_ID_RE = re.compile(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)")
_MAX_TAR_BYTES = 25 * 1024 * 1024
_MAX_TAR_FILES = 250
_MAX_PDF_BYTES = 50 * 1024 * 1024


def parse_arxiv_id(text: str) -> str | None:
    """
    Extracts and validates a canonical arXiv identifier from raw IDs or arXiv URLs.
    Rejects non-arXiv hosts to prevent SSRF.
    """
    raw = (text or "").strip()
    if not raw:
        return None

    if "://" in raw:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        if host not in _ALLOWED_ARXIV_HOSTS:
            return None
        target = parsed.path
    else:
        target = raw.removeprefix("arXiv:").removeprefix("arxiv:").strip()

    m_new = _ARXIV_NEW_ID_RE.search(target)
    if m_new:
        return m_new.group(1)

    m_old = _ARXIV_OLD_ID_RE.search(target)
    if m_old:
        return m_old.group(1)

    return None


def safe_unpack_latex_archive(archive_bytes: bytes, dest_dir: Path) -> list[Path]:
    """
    Safely extracts `.tex` files from a tar.gz archive, gzip-compressed single `.tex`,
    or raw `.tex` payload. Blocks path traversal (`..`), absolute paths, symlinks/hardlinks,
    excessive file counts, and excessive uncompressed bytes.
    """
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []
    total_bytes = 0

    # Try tar / tar.gz first
    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tf:
            members = tf.getmembers()
            if len(members) > _MAX_TAR_FILES:
                raise ValueError(
                    f"Archive exceeds maximum allowed file count ({_MAX_TAR_FILES})."
                )
            for member in members:
                if member.issym() or member.islnk():
                    raise ValueError(f"Unsafe link entry rejected in archive: {member.name}")
                if not member.isfile():
                    continue
                member_path = Path(member.name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe path traversal entry rejected: {member.name}")
                target_path = (dest_resolved / member_path).resolve()
                if not str(target_path).startswith(str(dest_resolved) + os.sep):
                    raise ValueError(f"Archive path escaped destination root: {member.name}")
                if not member.name.lower().endswith((".tex", ".bbl")):
                    continue

                total_bytes += max(0, member.size)
                if total_bytes > _MAX_TAR_BYTES:
                    raise ValueError("Unpacked archive exceeds 25 MiB safety limit.")

                file_obj = tf.extractfile(member)
                if file_obj is None:
                    continue
                data = file_obj.read(_MAX_TAR_BYTES - (total_bytes - max(0, member.size)) + 1)
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_bytes(data)
                extracted.append(target_path)
            return extracted
    except tarfile.TarError:
        pass

    # Fallback 1: gzip-compressed single .tex file
    if archive_bytes[:2] == b"\x1f\x8b":
        try:
            plain = gzip.decompress(archive_bytes)
            if len(plain) > _MAX_TAR_BYTES:
                raise ValueError("Decompressed LaTeX file exceeds 25 MiB safety limit.")
            if b"\\documentclass" in plain or b"\\begin{document}" in plain or b"\\section" in plain:
                out_file = dest_resolved / "main.tex"
                out_file.write_bytes(plain)
                return [out_file]
        except OSError:
            pass

    # Fallback 2: plain .tex text
    if b"\\documentclass" in archive_bytes[:8192] or b"\\begin{document}" in archive_bytes[:8192]:
        out_file = dest_resolved / "main.tex"
        out_file.write_bytes(archive_bytes[:_MAX_TAR_BYTES])
        return [out_file]

    return []


def resolve_main_tex(tex_files: list[Path], root_dir: Path) -> str:
    """Finds the entrypoint `.tex` file and recursively inlines `\\input{}` / `\\include{}`."""
    if not tex_files:
        return ""

    main_file: Path | None = None
    for f in tex_files:
        if f.suffix.lower() != ".tex":
            continue
        txt = f.read_text(encoding="utf-8", errors="replace")
        if "\\documentclass" in txt or "\\begin{document}" in txt:
            main_file = f
            break
    if main_file is None:
        main_file = tex_files[0]

    root_resolved = root_dir.resolve()
    visited: set[Path] = set()

    def _inline(path: Path, depth: int = 0) -> str:
        resolved = path.resolve()
        if depth > 6 or resolved in visited or not resolved.exists():
            return ""
        if not str(resolved).startswith(str(root_resolved) + os.sep):
            return ""
        visited.add(resolved)
        src = resolved.read_text(encoding="utf-8", errors="replace")

        def _repl_include(match: re.Match[str]) -> str:
            rel = match.group(1).strip()
            if not rel:
                return ""
            candidate = (resolved.parent / rel)
            if not candidate.suffix:
                candidate = candidate.with_suffix(".tex")
            if not candidate.exists():
                candidate = (root_resolved / rel)
                if not candidate.suffix:
                    candidate = candidate.with_suffix(".tex")
            if candidate.exists():
                return _inline(candidate, depth + 1)
            return ""

        return re.sub(r"\\(?:input|include)\{([^}]+)\}", _repl_include, src)

    return _inline(main_file)


def _fetch_arxiv_atom_metadata(
    arxiv_id: str, client: httpx.Client
) -> tuple[str, str]:
    """Queries export.arxiv.org Atom API for canonical title and authors."""
    clean_id = re.sub(r"v\d+$", "", arxiv_id)
    resp = client.get(
        f"https://export.arxiv.org/api/query?id_list={clean_id}",
        timeout=15.0,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entry = root.find("atom:entry", ns)
    if entry is None:
        return "", ""
    title_el = entry.find("atom:title", ns)
    title = re.sub(r"\s+", " ", (title_el.text or "")).strip() if title_el is not None else ""
    authors = [
        (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
        for a in entry.findall("atom:author", ns)
    ]
    authors_str = ", ".join(a for a in authors if a)
    return title, authors_str


def fetch_arxiv_paper(
    arxiv_id_or_url: str,
    strip_references: bool = True,
    client: httpx.Client | None = None,
) -> tuple[ParsedPaper, bytes | None]:
    """
    Fetches an arXiv paper by ID or URL:
    1. Downloads Atom metadata (title, authors).
    2. Downloads PDF bytes (for viewer + visual tables/figures).
    3. Attempts e-print LaTeX source extraction for lossless math/section parsing,
       falling back cleanly to PDF parsing if source is unavailable.
    """
    arxiv_id = parse_arxiv_id(arxiv_id_or_url)
    if not arxiv_id:
        raise ValueError(
            f"Invalid arXiv ID or URL: '{arxiv_id_or_url}'. Expected e.g. '1706.03762' or 'https://arxiv.org/abs/1706.03762'."
        )

    parser = AcademicPaperParser()
    owns_client = client is None
    http = client or httpx.Client(
        follow_redirects=True,
        headers={"User-Agent": "PaperScalpel/2.0 (https://github.com/tahaenasraoui-debug/paper-scalpel)"},
        timeout=httpx.Timeout(45.0, connect=10.0),
    )

    try:
        title_hint = ""
        authors_hint = ""
        try:
            title_hint, authors_hint = _fetch_arxiv_atom_metadata(arxiv_id, http)
        except Exception:
            pass

        pdf_bytes: bytes | None = None
        pdf_parsed: ParsedPaper | None = None
        try:
            pdf_resp = http.get(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
            if pdf_resp.status_code == 200 and len(pdf_resp.content) <= _MAX_PDF_BYTES:
                if pdf_resp.content.startswith(b"%PDF"):
                    pdf_bytes = pdf_resp.content
                    pdf_parsed = parser.parse_pdf(
                        pdf_bytes,
                        strip_references=strip_references,
                        arxiv_id=arxiv_id,
                    )
        except Exception:
            pdf_bytes = None

        # Attempt lossless e-print LaTeX source
        try:
            src_resp = http.get(f"https://arxiv.org/e-print/{arxiv_id}")
            if src_resp.status_code == 200 and len(src_resp.content) > 64:
                import tempfile

                with tempfile.TemporaryDirectory(prefix="scalpel_arxiv_") as tmp:
                    tex_files = safe_unpack_latex_archive(src_resp.content, Path(tmp))
                    main_tex = resolve_main_tex(tex_files, Path(tmp))
                    if main_tex and len(main_tex.strip()) > 300:
                        latex_paper = parser.parse_latex_source(
                            main_tex,
                            title_hint=title_hint or (pdf_parsed.title if pdf_parsed else ""),
                            authors_hint=authors_hint or (pdf_parsed.authors_or_header if pdf_parsed else ""),
                            arxiv_id=arxiv_id,
                            strip_references=strip_references,
                            pdf_tables=pdf_parsed.tables if pdf_parsed else None,
                            pdf_figures=pdf_parsed.figures if pdf_parsed else None,
                            page_count=pdf_parsed.page_count if pdf_parsed else 1,
                            page_texts=pdf_parsed.page_texts if pdf_parsed else None,
                        )
                        if len(latex_paper.cleaned_markdown) > 200:
                            return latex_paper, pdf_bytes
        except Exception:
            pass

        if pdf_parsed is not None:
            if title_hint:
                pdf_parsed.title = title_hint[:220]
            if authors_hint:
                pdf_parsed.authors_or_header = authors_hint[:300]
            return pdf_parsed, pdf_bytes

        raise RuntimeError(f"Unable to fetch PDF or LaTeX source for arXiv:{arxiv_id}.")
    finally:
        if owns_client:
            http.close()
