"""
paper_scalpel/retrieval.py
Chunk-level BM25 retrieval over parsed academic papers (paragraphs, equations, tables).
"""

from __future__ import annotations

import re

from paper_scalpel.models import PaperChunk, ParsedPaper
from paper_scalpel.parser import estimate_tokens

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def _tokenize_for_bm25(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall((text or "").lower()):
        tokens.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]+", tok):
                if len(part) >= 2:
                    tokens.append(part)
    return tokens


def chunk_paper(paper: ParsedPaper, max_chunk_tokens: int = 320) -> list[PaperChunk]:
    """Splits a `ParsedPaper` into granular paragraph, equation, and table chunks."""
    chunks: list[PaperChunk] = []
    counter = 1

    for sec_name, sec_text in paper.sections.items():
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", sec_text) if p.strip()]
        buffer: list[str] = []
        buffer_tokens = 0

        for para in paragraphs:
            p_toks = estimate_tokens(para)
            if buffer and buffer_tokens + p_toks > max_chunk_tokens:
                joined = "\n\n".join(buffer)
                chunks.append(
                    PaperChunk(
                        chunk_id=f"chunk-{counter}",
                        section=sec_name,
                        kind="paragraph",
                        text=joined,
                        page_number=_guess_page(joined, paper.page_texts),
                        tokens=estimate_tokens(joined),
                    )
                )
                counter += 1
                buffer = []
                buffer_tokens = 0
            buffer.append(para)
            buffer_tokens += p_toks

        if buffer:
            joined = "\n\n".join(buffer)
            chunks.append(
                PaperChunk(
                    chunk_id=f"chunk-{counter}",
                    section=sec_name,
                    kind="paragraph",
                    text=joined,
                    page_number=_guess_page(joined, paper.page_texts),
                    tokens=estimate_tokens(joined),
                )
            )
            counter += 1

    for eq in paper.equations:
        eq_text = f"[{eq.eq_id} / Eq. ({eq.label}) in {eq.section}] $${eq.latex}$$"
        chunks.append(
            PaperChunk(
                chunk_id=f"chunk-{counter}",
                section=eq.section or "Methodology",
                kind="equation",
                text=eq_text,
                page_number=eq.page_number,
                tokens=estimate_tokens(eq_text),
            )
        )
        counter += 1

    for tbl in paper.tables:
        tbl_text = f"[{tbl.table_id} | Page {tbl.page_number}] {tbl.caption}\n{tbl.markdown}"
        chunks.append(
            PaperChunk(
                chunk_id=f"chunk-{counter}",
                section="Experiments & Benchmarks",
                kind="table",
                text=tbl_text,
                page_number=tbl.page_number,
                tokens=estimate_tokens(tbl_text),
            )
        )
        counter += 1

    return chunks


def _guess_page(snippet: str, page_texts: list[str]) -> int:
    if not snippet or not page_texts:
        return 0
    tokens = [t for t in re.findall(r"[A-Za-z0-9]{4,}", snippet)][:5]
    if not tokens:
        return 0
    best_page = 0
    best_hits = 0
    for idx, p_txt in enumerate(page_texts, start=1):
        hits = sum(1 for t in tokens if t in p_txt)
        if hits > best_hits:
            best_hits = hits
            best_page = idx
    return best_page if best_hits >= 2 else 0


class BM25Retriever:
    """BM25 + intent-boosted chunk retriever over a parsed academic paper."""

    def __init__(self, paper: ParsedPaper) -> None:
        self.paper = paper
        self.chunks = chunk_paper(paper)
        self._corpus_tokens = [_tokenize_for_bm25(f"{c.section} {c.text}") for c in self.chunks]
        if BM25Okapi is not None and self._corpus_tokens:
            self._bm25 = BM25Okapi(self._corpus_tokens)
        else:
            self._bm25 = None

    def retrieve(self, query: str, top_k: int = 8) -> list[PaperChunk]:
        if not self.chunks:
            return []
        q_tokens = _tokenize_for_bm25(query)
        q_lower = (query or "").lower()

        if self._bm25 is not None and q_tokens:
            base_scores = list(self._bm25.get_scores(q_tokens))
        else:
            q_set = set(q_tokens)
            base_scores = [
                float(sum(1 for t in doc_toks if t in q_set))
                for doc_toks in self._corpus_tokens
            ]

        wants_tables = any(
            k in q_lower for k in ("table", "benchmark", "score", "sota", "ablation", "metric")
        )
        wants_math = any(
            k in q_lower for k in ("equation", "loss", "math", "architecture", "method", "theorem", "eq.")
        )
        wants_limits = any(
            k in q_lower for k in ("limitation", "bottleneck", "fail", "memory", "speed")
        )

        scored: list[tuple[float, int, PaperChunk]] = []
        for idx, (chunk, score) in enumerate(zip(self.chunks, base_scores, strict=True)):
            boosted = float(score)
            if chunk.section == "Abstract":
                boosted += 1.5
            if wants_tables and (chunk.kind == "table" or chunk.section == "Experiments & Benchmarks"):
                boosted += 2.5
            if wants_math and (chunk.kind == "equation" or chunk.section == "Methodology"):
                boosted += 2.5
            if wants_limits and chunk.section in ("Limitations", "Methodology"):
                boosted += 2.0
            scored.append((boosted, -idx, chunk))

        scored.sort(reverse=True)
        return [item[2] for item in scored[:top_k]]
