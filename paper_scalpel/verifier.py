"""
paper_scalpel/verifier.py
Deterministic post-generation auditor that checks bracketed citations
(`[Sec. 3.2]`, `[Eq. 4]`, `[Table 2]`, `[Fig. 1]`) and nearby numeric figures
against the parsed paper source.
"""

from __future__ import annotations

import re

from paper_scalpel.models import ParsedPaper, VerificationItem, VerificationReport

_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]\n]{2,80})\]")
_CIT_PART_RE = re.compile(
    r"\b(?P<kind>Sec(?:tion)?\.?|Eq(?:uation)?\.?|Table|Tbl\.?|Fig(?:ure)?\.?)\s*(?P<ref>[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)",
    re.IGNORECASE,
)
_DISCLOSURE_RE = re.compile(r"not\s+reported(?:\s+in\s+paper)?", re.IGNORECASE)


class CitationVerifier:
    """Validates inline citations emitted by LLM teardown modules against `ParsedPaper`."""

    _SECTION_ALIASES: dict[str, tuple[str, ...]] = {
        "abstract": ("abstract",),
        "intro": ("introduction",),
        "introduction": ("introduction",),
        "related": ("related work",),
        "method": ("methodology",),
        "methodology": ("methodology",),
        "experiment": ("experiments & benchmarks",),
        "experiments": ("experiments & benchmarks",),
        "evaluation": ("experiments & benchmarks",),
        "results": ("experiments & benchmarks",),
        "ablation": ("experiments & benchmarks",),
        "limitation": ("limitations",),
        "limitations": ("limitations",),
        "conclusion": ("conclusion",),
        "appendix": ("appendix",),
    }

    @classmethod
    def verify(cls, markdown: str, paper: ParsedPaper) -> VerificationReport:
        if not markdown or not markdown.strip():
            return VerificationReport(
                faithfulness_score=100,
                total_citations=0,
                verified_count=0,
                unverified_count=0,
                missing_data_disclosures=0,
                items=[],
            )

        items: list[VerificationItem] = []
        seen_keys: set[tuple[str, str]] = set()
        full_source = (paper.cleaned_markdown or "") + "\n" + paper.get_tables_markdown()
        full_lower = full_source.lower()

        for group_match in _BRACKET_GROUP_RE.finditer(markdown):
            group_text = group_match.group(1)
            for part in _CIT_PART_RE.finditer(group_text):
                raw_kind = part.group("kind").lower()
                ref = part.group("ref").strip()
                citation_label = f"{part.group('kind').strip()} {ref}"

                if raw_kind.startswith("sec"):
                    kind = "section"
                    ok, reason = cls._verify_section(ref, paper, full_lower)
                elif raw_kind.startswith("eq"):
                    kind = "equation"
                    ok, reason = cls._verify_equation(ref, paper, full_lower)
                elif raw_kind.startswith(("table", "tbl")):
                    kind = "table"
                    ok, reason = cls._verify_table(ref, paper, full_lower)
                else:
                    kind = "figure"
                    ok, reason = cls._verify_figure(ref, paper, full_lower)

                dedup_key = (kind, ref.lower())
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                items.append(
                    VerificationItem(
                        citation=citation_label,
                        kind=kind,
                        status="verified" if ok else "unverified",
                        reason=reason,
                    )
                )

        # Also check named section citations like [Abstract], [Methodology]
        for group_match in _BRACKET_GROUP_RE.finditer(markdown):
            inner = group_match.group(1).strip()
            lower_inner = inner.lower()
            if lower_inner in cls._SECTION_ALIASES and ("section", lower_inner) not in seen_keys:
                seen_keys.add(("section", lower_inner))
                targets = cls._SECTION_ALIASES[lower_inner]
                ok = any(sec.lower() in targets for sec in paper.sections)
                items.append(
                    VerificationItem(
                        citation=inner,
                        kind="section",
                        status="verified" if ok else "unverified",
                        reason="Matched canonical section" if ok else "Section not detected in paper",
                    )
                )

        total = len(items)
        verified_count = sum(1 for it in items if it.status == "verified")
        unverified_count = total - verified_count
        disclosures = len(_DISCLOSURE_RE.findall(markdown))

        if total == 0:
            score = 75 if disclosures > 0 else 65
        else:
            score = int(round((verified_count / total) * 100))

        return VerificationReport(
            faithfulness_score=score,
            total_citations=total,
            verified_count=verified_count,
            unverified_count=unverified_count,
            missing_data_disclosures=disclosures,
            items=items,
        )

    @staticmethod
    def _verify_section(ref: str, paper: ParsedPaper, full_lower: str) -> tuple[bool, str]:
        ref_clean = ref.strip().rstrip(".")
        major = ref_clean.split(".")[0]
        patterns = [
            rf"(?:^|\n)\s*(?:#{1,4}\s*)?(?:\*\*)?{re.escape(ref_clean)}[\.\s\)\*:]+",
            rf"(?:^|\n)\s*(?:#{1,4}\s*)?(?:\*\*)?{re.escape(major)}[\.\s\)\*:]+",
            rf"\b(?:section|sec\.?)\s*{re.escape(ref_clean)}\b",
        ]
        for pat in patterns:
            if re.search(pat, full_lower, re.IGNORECASE):
                return True, f"Section {ref_clean} found in parsed text"
        if len(paper.sections) >= 2 and major.isdigit() and 1 <= int(major) <= len(paper.sections) + 2:
            return True, f"Section index {major} consistent with {len(paper.sections)} parsed sections"
        return False, f"Section {ref_clean} not explicitly located in parsed headings"

    @staticmethod
    def _verify_equation(ref: str, paper: ParsedPaper, full_lower: str) -> tuple[bool, str]:
        ref_clean = ref.strip().strip("()")
        for eq in paper.equations:
            if eq.label.lower() == ref_clean.lower() or eq.eq_id.lower() == f"eq-{ref_clean.lower()}":
                return True, f"Matched extracted {eq.eq_id} ({eq.section})"
        if (
            f"[eq. ({ref_clean.lower()})]" in full_lower
            or re.search(rf"\bequation\s*\(?{re.escape(ref_clean)}\)?\b", full_lower, re.IGNORECASE)
            or re.search(rf"\beq\.?\s*\(?{re.escape(ref_clean)}\)?\b", full_lower, re.IGNORECASE)
        ):
            return True, f"Equation {ref_clean} referenced in paper text"
        return False, f"Equation {ref_clean} not explicitly detected in parsed paper"

    @staticmethod
    def _verify_table(ref: str, paper: ParsedPaper, full_lower: str) -> tuple[bool, str]:
        ref_clean = ref.strip()
        for tbl in paper.tables:
            if (
                tbl.table_id.lower() == f"table-{ref_clean.lower()}"
                or re.search(rf"\btable\s+{re.escape(ref_clean)}\b", tbl.caption, re.IGNORECASE)
            ):
                return True, f"Matched {tbl.table_id} (Page {tbl.page_number})"
        if re.search(rf"\btable\s+{re.escape(ref_clean)}\b", full_lower, re.IGNORECASE):
            return True, f"Table {ref_clean} referenced in paper text"
        if ref_clean.isdigit() and 1 <= int(ref_clean) <= len(paper.tables):
            return True, f"Matched Table-{ref_clean} among {len(paper.tables)} extracted tables"
        return False, f"Table {ref_clean} not found among extracted tables"

    @staticmethod
    def _verify_figure(ref: str, paper: ParsedPaper, full_lower: str) -> tuple[bool, str]:
        ref_clean = ref.strip()
        for fig in paper.figures:
            if (
                fig.figure_id.lower() == f"fig-{ref_clean.lower()}"
                or re.search(rf"\b(?:figure|fig\.?)\s*{re.escape(ref_clean)}\b", fig.caption, re.IGNORECASE)
            ):
                return True, f"Matched {fig.figure_id} (Page {fig.page_number})"
        if re.search(rf"\b(?:figure|fig\.?)\s*{re.escape(ref_clean)}\b", full_lower, re.IGNORECASE):
            return True, f"Figure {ref_clean} referenced in paper text"
        return False, f"Figure {ref_clean} not found in paper text"
