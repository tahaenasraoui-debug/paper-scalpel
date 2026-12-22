"""
paper_scalpel/analyzer.py
Orchestrates the 4 deep technical teardown modules, hierarchical map-reduce,
BM25 chunk-grounded paper Q&A, and structured benchmark chart extraction.
"""

from __future__ import annotations

import json
import re
from collections.abc import Generator
from datetime import datetime, timezone
from enum import Enum

from paper_scalpel.llm_engine import ExecutionStrategy, HybridLLMEngine
from paper_scalpel.models import PaperChunk, ParsedPaper
from paper_scalpel.parser import estimate_tokens
from paper_scalpel.prompts import (
    BASE_SYSTEM_PROMPT,
    PROMPT_BENCHMARKS_AND_ABLATIONS,
    PROMPT_BOTTLENECKS_AND_CRITIQUE,
    PROMPT_CHAT_SYSTEM,
    PROMPT_EXECUTIVE_SUMMARY,
    PROMPT_MAP_CHUNK,
    PROMPT_TOPICS_AND_MATH,
    build_module_user_prompt,
)
from paper_scalpel.retrieval import BM25Retriever

_QUERY_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
# A cell that holds one number, optionally with bold marks, "%" or "± error".
_NUM_CELL_RE = re.compile(
    r"^[*_\s]*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)\s*%?"
    r"(?:\s*(?:±|\+/-)\s*\d*\.?\d+\s*%?)?[*_\s]*$"
)

_CHAT_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "after", "again", "also", "and", "are", "because", "been",
        "before", "being", "below", "between", "both", "but", "can", "could",
        "did", "does", "doing", "during", "each", "for", "from", "further",
        "had", "has", "have", "having", "here", "how", "into", "just", "many",
        "more", "most", "much", "not", "once", "only", "other", "our", "over",
        "same", "should", "some", "such", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those", "through",
        "under", "until", "very", "was", "were", "what", "when", "where",
        "which", "while", "who", "whom", "why", "will", "with", "would",
        "you", "your",
    }
)


class AnalysisModule(str, Enum):
    EXECUTIVE_SUMMARY = "executive_summary"
    TOPICS_AND_MATH = "topics_and_math"
    BENCHMARKS_AND_ABLATIONS = "benchmarks_and_ablations"
    BOTTLENECKS_AND_CRITIQUE = "bottlenecks_and_critique"


MODULE_TITLES: dict[AnalysisModule, str] = {
    AnalysisModule.EXECUTIVE_SUMMARY: "Summary",
    AnalysisModule.TOPICS_AND_MATH: "Method",
    AnalysisModule.BENCHMARKS_AND_ABLATIONS: "Results",
    AnalysisModule.BOTTLENECKS_AND_CRITIQUE: "Weaknesses",
}


MODULE_PROMPTS: dict[AnalysisModule, str] = {
    AnalysisModule.EXECUTIVE_SUMMARY: PROMPT_EXECUTIVE_SUMMARY,
    AnalysisModule.TOPICS_AND_MATH: PROMPT_TOPICS_AND_MATH,
    AnalysisModule.BENCHMARKS_AND_ABLATIONS: PROMPT_BENCHMARKS_AND_ABLATIONS,
    AnalysisModule.BOTTLENECKS_AND_CRITIQUE: PROMPT_BOTTLENECKS_AND_CRITIQUE,
}


SECTION_ROUTING_MAP: dict[AnalysisModule, list[str]] = {
    AnalysisModule.EXECUTIVE_SUMMARY: ["Abstract", "Introduction", "Conclusion"],
    AnalysisModule.TOPICS_AND_MATH: ["Abstract", "Methodology", "Introduction", "Appendix"],
    AnalysisModule.BENCHMARKS_AND_ABLATIONS: ["Experiments & Benchmarks", "Abstract", "Conclusion"],
    AnalysisModule.BOTTLENECKS_AND_CRITIQUE: [
        "Methodology",
        "Experiments & Benchmarks",
        "Limitations",
        "Conclusion",
    ],
}


class PaperAnalyzer:
    """
    Coordinates context assembly, hierarchical map-reduce, token budget protection,
    streaming execution, BM25-grounded Q&A, and Markdown/JSON report exports.
    """

    _TRIM_MARKER = (
        "\n\n... [ Middle section trimmed to fit configured VRAM / context window ] ...\n\n"
    )
    _PROMPT_FRAMING_TOKENS = 120
    _MESSAGE_WRAPPER_TOKENS = 12

    def __init__(self, engine: HybridLLMEngine, paper: ParsedPaper) -> None:
        self.engine = engine
        self.paper = paper
        self.effective_strategy = self.engine.resolve_execution_strategy(
            paper.total_tokens_cleaned
        )

    @staticmethod
    def extract_query_terms(question: str) -> set[str]:
        """Extracts normalized retrieval terms while preserving hyphenated technical terms."""
        raw_tokens = _QUERY_TOKEN_RE.findall((question or "").lower())
        terms: set[str] = set()
        for tok in raw_tokens:
            if tok in _CHAT_STOPWORDS:
                continue
            if "-" in tok or "_" in tok:
                terms.add(tok)
                for part in re.split(r"[-_]+", tok):
                    if len(part) >= 4 and part not in _CHAT_STOPWORDS:
                        terms.add(part)
            elif len(tok) >= 3:
                terms.add(tok)
        return terms

    def _estimate_module_prompt_overhead(self, module: AnalysisModule) -> int:
        return (
            estimate_tokens(BASE_SYSTEM_PROMPT)
            + estimate_tokens(MODULE_PROMPTS[module])
            + estimate_tokens(self.paper.title)
            + self._PROMPT_FRAMING_TOKENS
        )

    def _compute_input_budget(self, prompt_overhead: int) -> tuple[int, int]:
        num_ctx = max(0, int(self.engine.config.num_ctx))
        requested_output = max(0, int(self.engine.config.max_output_tokens))
        remaining = max(0, num_ctx - max(0, prompt_overhead))

        if remaining == 0:
            return 0, 0

        if remaining >= requested_output + 512:
            effective_output = requested_output
            available_context = remaining - effective_output
        else:
            effective_output = min(requested_output, max(1, remaining // 2))
            available_context = max(0, remaining - effective_output)

        return available_context, effective_output

    def _fit_to_token_budget(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""

        current_tokens = estimate_tokens(text)
        if current_tokens <= max_tokens:
            return text

        marker_tokens = estimate_tokens(self._TRIM_MARKER)

        def _shrink_head(source: str, limit: int) -> str:
            char_limit = max(1, int(len(source) * (limit / max(1, estimate_tokens(source))) * 0.9))
            trimmed = source[:char_limit]
            while trimmed and estimate_tokens(trimmed) > limit:
                next_len = int(len(trimmed) * 0.85)
                if next_len >= len(trimmed):
                    next_len = len(trimmed) - 1
                trimmed = trimmed[: max(0, next_len)]
            return trimmed

        if max_tokens <= marker_tokens + 20:
            return _shrink_head(text, max_tokens)

        usable_tokens = max_tokens - marker_tokens
        ratio = usable_tokens / max(1, current_tokens)
        char_budget = max(1, int(len(text) * ratio * 0.92))

        for _ in range(8):
            head_chars = int(char_budget * 0.75)
            tail_chars = max(0, char_budget - head_chars)
            candidate = (
                text[:head_chars]
                + self._TRIM_MARKER
                + (text[-tail_chars:] if tail_chars > 0 else "")
            )
            if estimate_tokens(candidate) <= max_tokens:
                return candidate
            next_budget = int(char_budget * 0.85)
            if next_budget >= char_budget:
                next_budget = char_budget - 1
            char_budget = next_budget
            if char_budget <= 0:
                break

        return _shrink_head(text, max_tokens)

    def condense_oversized_section(
        self,
        section_name: str,
        section_text: str,
        target_tokens: int,
    ) -> str:
        """
        True hierarchical Map-Reduce condenser for oversized sections when a budget
        is exceeded, preserving equations, metrics, and citations before reduction.
        """
        if estimate_tokens(section_text) <= target_tokens or target_tokens < 256:
            return self._fit_to_token_budget(section_text, target_tokens)

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section_text) if p.strip()]
        slice_budget = max(512, int(target_tokens * 0.85))
        slices: list[str] = []
        buf: list[str] = []
        buf_toks = 0
        for p in paragraphs:
            pt = estimate_tokens(p)
            if buf and buf_toks + pt > slice_budget:
                slices.append("\n\n".join(buf))
                buf = []
                buf_toks = 0
            buf.append(p)
            buf_toks += pt
        if buf:
            slices.append("\n\n".join(buf))

        if len(slices) <= 1:
            return self._fit_to_token_budget(section_text, target_tokens)

        condensed_parts: list[str] = []
        per_slice_max = max(256, target_tokens // len(slices))
        for idx, slc in enumerate(slices[:4], start=1):
            try:
                digest = self.engine.complete_text(
                    system_prompt=PROMPT_MAP_CHUNK,
                    user_prompt=f"Section: {section_name} (Slice {idx}/{len(slices)})\n\n{slc}",
                    max_tokens=per_slice_max,
                ).strip()
                if digest:
                    condensed_parts.append(digest)
            except Exception:
                condensed_parts.append(self._fit_to_token_budget(slc, per_slice_max))

        merged = "\n\n".join(condensed_parts)
        return self._fit_to_token_budget(merged, target_tokens)

    def build_routed_context(
        self,
        module: AnalysisModule,
        hierarchical_map: bool = False,
    ) -> tuple[str, str, int, list[str]]:
        prompt_overhead = self._estimate_module_prompt_overhead(module)
        available_input_tokens, _ = self._compute_input_budget(prompt_overhead)
        tables_share = 0.35 if module == AnalysisModule.BENCHMARKS_AND_ABLATIONS else 0.25

        if self.effective_strategy == ExecutionStrategy.FULL_CONTEXT:
            raw_tables_md = self.paper.get_tables_markdown()
            tables_md = self._fit_to_token_budget(
                raw_tables_md, int(available_input_tokens * tables_share)
            )
            tables_tokens = estimate_tokens(tables_md) if tables_md else 0
            body_budget = max(0, available_input_tokens - tables_tokens)
            fitted_body = self._fit_to_token_budget(
                self.paper.cleaned_markdown, body_budget
            )
            used_sections = list(self.paper.sections.keys())
            total_toks = estimate_tokens(fitted_body) + tables_tokens
            return fitted_body, tables_md, total_toks, used_sections

        target_sections = SECTION_ROUTING_MAP[module]
        assembled_blocks: list[str] = []
        used_sections: list[str] = []

        for sec_name in target_sections:
            sec_content = self.paper.sections.get(sec_name, "").strip()
            if sec_content:
                assembled_blocks.append(f"## [{sec_name}]\n\n{sec_content}")
                used_sections.append(sec_name)

        if not assembled_blocks:
            for sec_name, sec_content in self.paper.sections.items():
                if sec_content.strip():
                    assembled_blocks.append(f"## [{sec_name}]\n\n{sec_content}")
                    used_sections.append(sec_name)

        include_tables = module in (
            AnalysisModule.BENCHMARKS_AND_ABLATIONS,
            AnalysisModule.EXECUTIVE_SUMMARY,
            AnalysisModule.BOTTLENECKS_AND_CRITIQUE,
        )
        raw_tables_md = self.paper.get_tables_markdown() if include_tables else ""
        tables_md = (
            self._fit_to_token_budget(
                raw_tables_md, int(available_input_tokens * tables_share)
            )
            if raw_tables_md
            else ""
        )
        tables_tokens = estimate_tokens(tables_md) if tables_md else 0

        body_budget = max(0, available_input_tokens - tables_tokens)
        combined_sections = "\n\n---\n\n".join(assembled_blocks)
        if hierarchical_map and estimate_tokens(combined_sections) > body_budget > 512:
            fitted_body = self.condense_oversized_section(
                "+".join(used_sections), combined_sections, body_budget
            )
        else:
            fitted_body = self._fit_to_token_budget(combined_sections, body_budget)
        total_toks = estimate_tokens(fitted_body) + tables_tokens

        return fitted_body, tables_md, total_toks, used_sections

    def stream_module_analysis(
        self,
        module: AnalysisModule,
        hierarchical_map: bool = False,
    ) -> tuple[Generator[str, None, None], dict[str, object]]:
        context_md, tables_md, prompt_tokens, routed_sections = self.build_routed_context(
            module, hierarchical_map=hierarchical_map
        )
        prompt_overhead = self._estimate_module_prompt_overhead(module)
        _, effective_output = self._compute_input_budget(prompt_overhead)

        exec_note = (
            f"Execution Mode: {self.effective_strategy.value} | "
            f"Routed Sections: {', '.join(routed_sections) if routed_sections else 'Full Document'} | "
            f"Context Tokens: ~{prompt_tokens:,}"
        )

        user_prompt = build_module_user_prompt(
            paper_title=self.paper.title,
            task_instructions=MODULE_PROMPTS[module],
            context_text=context_md,
            tables_markdown=tables_md,
            execution_note=exec_note,
        )

        telemetry: dict[str, object] = {
            "module": module.value,
            "strategy": self.effective_strategy.value,
            "routed_sections": routed_sections,
            "context_tokens": prompt_tokens,
            "model": self.engine.config.model_name,
        }

        stream_kwargs: dict[str, object] = {
            "system_prompt": BASE_SYSTEM_PROMPT,
            "user_prompt": user_prompt,
        }
        if 0 < effective_output < self.engine.config.max_output_tokens:
            stream_kwargs["max_tokens"] = effective_output

        stream_gen = self.engine.stream_completion(**stream_kwargs)
        return stream_gen, telemetry

    def _select_bounded_chat_history(
        self,
        chat_history: list[dict[str, str]],
        history_budget: int,
    ) -> tuple[list[dict[str, str]], int]:
        if not chat_history or history_budget <= 0:
            return [], 0

        retained_reversed: list[dict[str, str]] = []
        used_tokens = 0
        for msg in reversed(chat_history[-6:]):
            msg_tokens = (
                estimate_tokens(msg.get("content", "")) + self._MESSAGE_WRAPPER_TOKENS
            )
            if used_tokens + msg_tokens <= history_budget:
                retained_reversed.append(msg)
                used_tokens += msg_tokens
            else:
                break

        retained_reversed.reverse()
        return retained_reversed, used_tokens

    def stream_paper_chat(
        self,
        question: str,
        chat_history: list[dict[str, str]],
    ) -> tuple[Generator[str, None, None], list[str]]:
        """Section-routed grounded Q&A (preserved for legacy compatibility)."""
        base_overhead = (
            estimate_tokens(PROMPT_CHAT_SYSTEM)
            + estimate_tokens(question)
            + estimate_tokens(self.paper.title)
            + self._PROMPT_FRAMING_TOKENS
        )
        total_input_budget, effective_output = self._compute_input_budget(base_overhead)

        history_budget = int(total_input_budget * 0.35)
        recent_history, history_tokens = self._select_bounded_chat_history(
            chat_history, history_budget
        )
        available_paper_tokens = max(0, total_input_budget - history_tokens)

        tables_md = self._fit_to_token_budget(
            self.paper.get_tables_markdown(), int(available_paper_tokens * 0.25)
        )
        tables_tokens = estimate_tokens(tables_md) if tables_md else 0
        section_budget = max(0, available_paper_tokens - tables_tokens)

        if self.effective_strategy == ExecutionStrategy.FULL_CONTEXT:
            selected_sections = list(self.paper.sections.keys())
            context_body = self._fit_to_token_budget(
                self.paper.cleaned_markdown, section_budget
            )
        else:
            query_terms = self.extract_query_terms(question)
            question_lower = question.lower()
            scored_sections: list[tuple[int, str, str]] = []
            for sec_name, sec_text in self.paper.sections.items():
                text_lower = sec_text.lower()
                score = sum(
                    text_lower.count(term) * (2 if "-" in term else 1)
                    for term in query_terms
                )
                if sec_name == "Abstract":
                    score += 50
                if (
                    any(k in question_lower for k in ("table", "benchmark", "score", "sota", "ablation", "metric"))
                    and sec_name == "Experiments & Benchmarks"
                ):
                    score += 80
                if (
                    any(k in question_lower for k in ("equation", "loss", "math", "architecture", "method", "theorem"))
                    and sec_name == "Methodology"
                ):
                    score += 80
                if (
                    any(k in question_lower for k in ("limitation", "bottleneck", "fail", "memory", "speed"))
                    and sec_name in ("Limitations", "Methodology")
                ):
                    score += 60
                scored_sections.append((score, sec_name, sec_text))

            scored_sections.sort(key=lambda item: item[0], reverse=True)

            chosen_blocks: list[str] = []
            selected_sections = []
            running_tokens = 0
            header_overhead = 10

            for _, sec_name, sec_text in scored_sections:
                remaining_sec_budget = section_budget - running_tokens
                if remaining_sec_budget <= header_overhead:
                    break
                sec_toks = estimate_tokens(sec_text)
                if sec_toks + header_overhead <= remaining_sec_budget:
                    chosen_blocks.append(f"## [{sec_name}]\n\n{sec_text}")
                    selected_sections.append(sec_name)
                    running_tokens += sec_toks + header_overhead
                elif not chosen_blocks or remaining_sec_budget >= 200:
                    fitted = self._fit_to_token_budget(
                        sec_text, max(0, remaining_sec_budget - header_overhead)
                    )
                    if fitted:
                        chosen_blocks.append(f"## [{sec_name}]\n\n{fitted}")
                        selected_sections.append(sec_name)
                        running_tokens += estimate_tokens(fitted) + header_overhead

            context_body = "\n\n---\n\n".join(chosen_blocks)

        grounded_user_prompt = (
            f"# PAPER TITLE: {self.paper.title}\n\n"
            f"## GROUNDING PAPER SECTIONS ({', '.join(selected_sections)})\n"
            f"{context_body}\n\n"
            f"## EXTRACTED TABLES\n{tables_md}\n\n"
            f"---\n## USER QUESTION\n{question}"
        )

        stream_kwargs: dict[str, object] = {
            "system_prompt": PROMPT_CHAT_SYSTEM,
            "user_prompt": grounded_user_prompt,
            "conversation_history": recent_history,
        }
        if 0 < effective_output < self.engine.config.max_output_tokens:
            stream_kwargs["max_tokens"] = effective_output

        stream = self.engine.stream_completion(**stream_kwargs)
        return stream, selected_sections

    def stream_chunk_grounded_chat(
        self,
        question: str,
        chat_history: list[dict[str, str]],
        top_k: int = 8,
    ) -> tuple[Generator[str, None, None], list[PaperChunk]]:
        """BM25 chunk-level grounded Q&A returning retrieved chunks with section/page citations."""
        base_overhead = (
            estimate_tokens(PROMPT_CHAT_SYSTEM)
            + estimate_tokens(question)
            + estimate_tokens(self.paper.title)
            + self._PROMPT_FRAMING_TOKENS
        )
        total_input_budget, effective_output = self._compute_input_budget(base_overhead)
        history_budget = int(total_input_budget * 0.30)
        recent_history, history_tokens = self._select_bounded_chat_history(
            chat_history, history_budget
        )
        available_paper_tokens = max(0, total_input_budget - history_tokens)

        retriever = BM25Retriever(self.paper)
        candidates = retriever.retrieve(question, top_k=top_k)

        chosen_chunks: list[PaperChunk] = []
        blocks: list[str] = []
        used_tokens = 0
        for ch in candidates:
            if used_tokens + ch.tokens + 16 <= available_paper_tokens or not chosen_chunks:
                fitted = self._fit_to_token_budget(
                    ch.text, max(120, available_paper_tokens - used_tokens - 16)
                )
                if not fitted:
                    break
                page_label = f", Page {ch.page_number}" if ch.page_number > 0 else ""
                blocks.append(f"### [{ch.chunk_id} | {ch.section} ({ch.kind}{page_label})]\n{fitted}")
                chosen_chunks.append(ch)
                used_tokens += estimate_tokens(fitted) + 16
            if used_tokens >= available_paper_tokens * 0.92:
                break

        tables_md = self._fit_to_token_budget(
            self.paper.get_tables_markdown(),
            max(0, available_paper_tokens - used_tokens),
        )
        grounded_prompt = (
            f"# PAPER TITLE: {self.paper.title}\n\n"
            f"## RETRIEVED EVIDENCE CHUNKS\n" + "\n\n---\n\n".join(blocks) + "\n\n"
            f"## EXTRACTED TABLES\n{tables_md}\n\n"
            f"---\n## USER QUESTION\n{question}"
        )

        stream_kwargs: dict[str, object] = {
            "system_prompt": PROMPT_CHAT_SYSTEM,
            "user_prompt": grounded_prompt,
            "conversation_history": recent_history,
        }
        if 0 < effective_output < self.engine.config.max_output_tokens:
            stream_kwargs["max_tokens"] = effective_output

        return self.engine.stream_completion(**stream_kwargs), chosen_chunks

    @staticmethod
    def extract_structured_benchmarks(paper: ParsedPaper) -> list[dict[str, object]]:
        """
        Parses `paper.tables` Markdown into numeric chart series for interactive plots.

        PDF tables without row lines often arrive with several rows merged into one, which
        pairs a model with another model's number. Those rows are left out, and so is any
        table where they are the majority. A column with no name of its own is left out too,
        because nothing says what its numbers measure.
        """
        charts: list[dict[str, object]] = []
        for tbl in paper.tables:
            lines = [ln.strip() for ln in tbl.markdown.splitlines() if ln.strip().startswith("|")]
            if len(lines) < 3:
                continue
            headers = [h.strip() for h in lines[0].strip("|").split("|")]
            data_rows = lines[2:]
            if len(headers) < 2 or not data_rows:
                continue

            unnamed = {h for h in headers if not h or re.fullmatch(r"Col ?\d+", h) or headers.count(h) > 1}
            rows_out: list[dict[str, object]] = []
            numeric_cols: set[str] = set()
            merged_rows = 0
            for r_line in data_rows:
                cells = [c.strip().replace("−", "-") for c in r_line.strip("|").split("|")]
                label = cells[0]
                if not re.search(r"[^\W_]", label):
                    continue
                values = cells[1 : len(headers)]
                if any(len(re.findall(r"\d+(?:[.,]\d+)*", v)) > 1 and not _NUM_CELL_RE.match(v) for v in values):
                    merged_rows += 1
                    continue
                row_obj: dict[str, object] = {"label": label[:40]}
                for idx, value in enumerate(values, start=1):
                    m = _NUM_CELL_RE.match(value)
                    col_name = headers[idx]
                    if m and col_name not in unnamed:
                        row_obj[col_name] = float(m.group(1).replace(",", ""))
                        numeric_cols.add(col_name)
                if len(row_obj) > 1:
                    rows_out.append(row_obj)
            # One row is nothing to compare, and is usually a plot axis read as a table.
            if len(rows_out) < 2 or merged_rows > len(rows_out):
                continue

            if numeric_cols:
                charts.append(
                    {
                        "table_id": tbl.table_id,
                        "page_number": tbl.page_number,
                        "caption": tbl.caption,
                        "label_column": headers[0] or "Model",
                        "metric_columns": [h for h in headers[1:] if h in numeric_cols],
                        "rows": rows_out[:12],
                    }
                )
        return charts

    @staticmethod
    def export_to_markdown(
        paper: ParsedPaper,
        results: dict[str, str],
        model_name: str,
        strategy_name: str,
    ) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines = [
            f"# {paper.title}",
            "",
            f"- **Analyzed Model:** `{model_name}`",
            f"- **Execution Strategy:** `{strategy_name}`",
            f"- **Pages:** {paper.page_count} | **Cleaned Tokens:** {paper.total_tokens_cleaned:,} (Saved {paper.reference_tokens_saved:,} reference tokens)",
            f"- **Detected Sections:** {', '.join(paper.sections.keys())}",
            f"- **Extracted Benchmark Tables:** {len(paper.tables)}",
            f"- **Generated Timestamp:** {timestamp}",
            "",
            "---",
            "",
        ]

        for module in AnalysisModule:
            title = MODULE_TITLES[module]
            body = results.get(module.value, "*Module not yet executed.*")
            lines.append(f"## {title}\n\n{body}\n\n---\n")

        if paper.tables:
            lines.append("## Appendix: Explicitly Extracted Benchmark Tables\n")
            lines.append(paper.get_tables_markdown())

        return "\n".join(lines)

    @staticmethod
    def export_to_json(
        paper: ParsedPaper,
        results: dict[str, str],
        model_name: str,
        strategy_name: str,
    ) -> str:
        payload = {
            "metadata": {
                "title": paper.title,
                "authors_or_header": paper.authors_or_header,
                "source_type": paper.source_type,
                "arxiv_id": paper.arxiv_id,
                "page_count": paper.page_count,
                "total_tokens_raw": paper.total_tokens_raw,
                "total_tokens_cleaned": paper.total_tokens_cleaned,
                "reference_tokens_saved": paper.reference_tokens_saved,
                "detected_sections": list(paper.sections.keys()),
                "extracted_table_count": len(paper.tables),
                "extracted_equation_count": len(paper.equations),
                "extracted_figure_count": len(paper.figures),
                "analyzed_with_model": model_name,
                "execution_strategy": strategy_name,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            "analysis_modules": {
                module.value: results.get(module.value, "")
                for module in AnalysisModule
            },
            "extracted_tables": [
                {
                    "table_id": t.table_id,
                    "page_number": t.page_number,
                    "caption": t.caption,
                    "row_count": t.row_count,
                    "col_count": t.col_count,
                    "markdown": t.markdown,
                }
                for t in paper.tables
            ],
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)
