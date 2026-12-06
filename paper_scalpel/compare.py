"""
paper_scalpel/compare.py
Multi-paper comparative diff engine (2-4 papers side-by-side).
"""

from __future__ import annotations

from collections.abc import Generator

from paper_scalpel.analyzer import PaperAnalyzer
from paper_scalpel.llm_engine import HybridLLMEngine
from paper_scalpel.models import ParsedPaper
from paper_scalpel.parser import estimate_tokens
from paper_scalpel.prompts import BASE_SYSTEM_PROMPT, PROMPT_COMPARE_PAPERS


class PaperComparator:
    """Builds token-budgeted side-by-side comparison prompts across 2-4 papers."""

    def __init__(self, engine: HybridLLMEngine) -> None:
        self.engine = engine

    def stream_comparison(
        self, papers: list[ParsedPaper]
    ) -> Generator[str, None, None]:
        if len(papers) < 2 or len(papers) > 4:
            raise ValueError("PaperComparator requires between 2 and 4 papers.")

        num_ctx = max(4096, int(self.engine.config.num_ctx))
        max_out = min(int(self.engine.config.max_output_tokens), num_ctx // 3)
        overhead = estimate_tokens(BASE_SYSTEM_PROMPT) + estimate_tokens(PROMPT_COMPARE_PAPERS) + 250
        total_budget = max(1024, num_ctx - max_out - overhead)
        per_paper_budget = max(400, total_budget // len(papers))

        dummy_analyzer = PaperAnalyzer(self.engine, papers[0])
        paper_blocks: list[str] = []
        col_names: list[str] = []

        for idx, p in enumerate(papers, start=1):
            short_name = f"Paper {idx}: {p.title[:48]}"
            col_names.append(short_name)

            prioritized = []
            for sec in ("Abstract", "Methodology", "Experiments & Benchmarks", "Limitations", "Conclusion"):
                txt = p.sections.get(sec, "").strip()
                if txt:
                    prioritized.append(f"### [{sec}]\n{txt}")
            body = "\n\n".join(prioritized) if prioritized else p.cleaned_markdown

            tbl_budget = int(per_paper_budget * 0.30)
            tables_md = dummy_analyzer._fit_to_token_budget(p.get_tables_markdown(), tbl_budget)
            body_budget = max(200, per_paper_budget - estimate_tokens(tables_md) - 40)
            fitted_body = dummy_analyzer._fit_to_token_budget(body, body_budget)

            paper_blocks.append(
                f"## {short_name}\n"
                f"**Full Title:** {p.title}\n"
                f"**Authors:** {p.authors_or_header}\n\n"
                f"{fitted_body}\n\n"
                f"### Tables ({short_name})\n{tables_md}"
            )

        task_prompt = PROMPT_COMPARE_PAPERS.format(paper_columns=" | ".join(col_names))
        user_prompt = (
            "# MULTI-PAPER ARCHITECTURAL & BENCHMARK COMPARISON\n\n"
            + "\n\n========================================\n\n".join(paper_blocks)
            + f"\n\n---\n{task_prompt}"
        )

        yield from self.engine.stream_completion(
            system_prompt=BASE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=max_out,
        )
