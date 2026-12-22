"""
paper_scalpel/verifier.py
Checks bracketed citations (`[Sec. 3.2]`, `[Eq. 4]`, `[Table 2]`, `[Fig. 1]`) against the paper:
1. does the cited section, table, figure or equation exist?
2. do the numbers in the same sentence or table row appear in the cited source?
Numbers in a sentence or row with no citation are listed separately as unsourced.

It does not judge whether the cited text supports the claim.
"""

from __future__ import annotations

import re

from paper_scalpel.models import ParsedPaper, VerificationItem, VerificationReport
from paper_scalpel.paper_index import PaperIndex, normalize_ref, section_key

_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]\n]{2,160})\]")
_REF = r"\(?(?:\d{1,3}(?:\.\d{1,3})*[a-z]?|[IVXL]{1,6}|[A-Z](?:\.?\d{1,3})*)\b\)?"
_CIT_PART_RE = re.compile(
    r"(?P<kind>§|\b(?:Sections?|Secs?\.?|Appendix|App\.|Equations?|Eqn?s?\.?|Tables?|Tbl\.?|Tab\.|Figures?|Figs?\.?))"
    rf"\s*(?P<refs>{_REF}(?:\s*(?:,\s*and|,|and|&)\s*{_REF})*)"
)
_NAMED_SECTION_RE = re.compile(r"^(?:Section|Sec\.?)?\s*(?P<name>[A-Za-z][A-Za-z &]+)$", re.IGNORECASE)
_DISCLOSURE_RE = re.compile(r"not\s+reported(?:\s+in\s+paper)?", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"(])")
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]\s+|\d{1,2}[.)]\s+|#{1,6}\s.*$)")
# Skips digits glued to a name (GPT-4, ResNet50), exponents and subscripts.
_CLAIM_NUMBER_RE = re.compile(r"(?<![\w.^_{\\])(?<![A-Za-z]-)(?<![\^_]\{)(?<!\d,)(\d+(?:,\d{3})*(?:\.\d+)?)(?![\d]|\.\d)")
_SOURCE_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|\.\d+")

_SECTION_ALIASES: dict[str, str] = {
    "abstract": "Abstract",
    "intro": "Introduction",
    "introduction": "Introduction",
    "related": "Related Work",
    "related work": "Related Work",
    "method": "Methodology",
    "methods": "Methodology",
    "methodology": "Methodology",
    "experiment": "Experiments & Benchmarks",
    "experiments": "Experiments & Benchmarks",
    "experiments & benchmarks": "Experiments & Benchmarks",
    "evaluation": "Experiments & Benchmarks",
    "results": "Experiments & Benchmarks",
    "ablation": "Experiments & Benchmarks",
    "limitation": "Limitations",
    "limitations": "Limitations",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "appendix": "Appendix",
}


def _to_value(token: str) -> float:
    return float(token.replace(",", ""))


def claim_numbers(text: str) -> list[str]:
    """Numbers worth checking in a claim. Bare single digits are too common to mean anything."""
    without_citations = _BRACKET_GROUP_RE.sub(" ", text)
    out: list[str] = []
    for m in _CLAIM_NUMBER_RE.finditer(without_citations):
        token = m.group(1)
        unit = without_citations[m.end() : m.end() + 2].strip()
        if len(token) == 1 and not unit.startswith(("%", "x", "×", "\\")):
            continue
        out.append(token)
    return out


_YEAR_RE = re.compile(r"(?:19\d\d|20[0-3]\d)")


def unsourced_numbers(claim: str) -> list[str]:
    """Numbers in a claim that has no citation, leaving out years and labels like "Table 12"."""
    if any(_is_citation(g.group(1)) for g in _BRACKET_GROUP_RE.finditer(claim)):
        return []
    tokens = claim_numbers(_CIT_PART_RE.sub(" ", claim))
    return [t for t in dict.fromkeys(tokens) if not _YEAR_RE.fullmatch(t)]


def _is_citation(inner: str) -> bool:
    if _CIT_PART_RE.search(inner):
        return True
    named = _NAMED_SECTION_RE.match(inner.strip())
    return bool(named) and named.group("name").strip().lower() in _SECTION_ALIASES


def _decimals(token: str) -> int:
    return len(token.partition(".")[2])


def _source_values(text: str) -> dict[float, int]:
    """Every number printed in a source, with the most decimals it is printed with."""
    printed: dict[float, int] = {}
    for token in _SOURCE_NUMBER_RE.findall(text):
        value = _to_value(token)
        printed[value] = max(printed.get(value, 0), _decimals(token))
    return printed


def _claims(markdown: str) -> list[str]:
    """Splits a report into sentences and table rows, dropping headings and math blocks."""
    without_math = re.sub(r"\$\$.*?\$\$", " ", markdown, flags=re.DOTALL)
    claims: list[str] = []
    for line in without_math.splitlines():
        if line.lstrip().startswith("|"):
            claims.append(line)
        else:
            claims.extend(_SENTENCE_SPLIT_RE.split(_LIST_MARKER_RE.sub("", line)))
    return [c for c in claims if c.strip()]


class CitationVerifier:
    """Audits the citations in a generated report against a `ParsedPaper`."""

    @classmethod
    def verify(cls, markdown: str, paper: ParsedPaper) -> VerificationReport:
        report = VerificationReport(
            missing_data_disclosures=len(_DISCLOSURE_RE.findall(markdown or ""))
        )
        if not markdown or not markdown.strip():
            return report

        index = PaperIndex.build(paper)
        seen: set[tuple[str, str]] = set()
        # Headings can carry citations too, so references are read from the whole text.
        for group in _BRACKET_GROUP_RE.finditer(markdown):
            for item, _ in cls._check_group(group.group(1), paper, index):
                key = (item.kind, item.citation.split()[-1].lower())
                if key not in seen:
                    seen.add(key)
                    report.items.append(item)

        for claim in _claims(markdown):
            report.items.extend(cls._check_numbers(claim, paper, index))
            report.unsourced.extend(
                VerificationItem(token, "number", "unsourced", "No citation given", "", claim.strip())
                for token in unsourced_numbers(claim)
            )
        return report

    @classmethod
    def _check_group(
        cls, inner: str, paper: ParsedPaper, index: PaperIndex
    ) -> list[tuple[VerificationItem, str | None]]:
        """Returns each reference in a bracket with its source text (None if not checkable)."""
        results: list[tuple[VerificationItem, str | None]] = []
        for part in _CIT_PART_RE.finditer(inner):
            kind_label = part.group("kind")
            for raw_ref in re.findall(_REF, part.group("refs")):
                ref = raw_ref.strip("()")
                kind, status, reason, source = cls._lookup(kind_label, ref, paper, index)
                results.append(
                    (VerificationItem(f"{kind_label} {ref}", kind, status, reason, inner), source)
                )
        if results:
            return results

        named = _NAMED_SECTION_RE.match(inner.strip())
        canonical = _SECTION_ALIASES.get(named.group("name").strip().lower()) if named else None
        if canonical is None:
            return []
        body = paper.sections.get(canonical, "")
        status = "found" if body else "missing"
        reason = f"{canonical} section {'found' if body else 'not found'} in the paper"
        return [(VerificationItem(inner.strip(), "section", status, reason, inner), body or None)]

    @staticmethod
    def _lookup(
        kind_label: str, ref: str, paper: ParsedPaper, index: PaperIndex
    ) -> tuple[str, str, str, str | None]:
        lowered = kind_label.lower()
        if lowered.startswith(("sec", "§", "app")):
            key = section_key(ref)
            if not index.headings:
                return "section", "check", "Could not read this paper's section numbers", None
            if key is None or not index.has_section(key):
                return "section", "missing", f"The paper has no section {ref}", None
            return "section", "found", f"Section {ref} exists", index.section_text(key)

        label = normalize_ref(ref)
        if lowered.startswith("eq"):
            if label in index.equations:
                return "equation", "found", f"Equation {ref} exists", None
            return "equation", "missing", f"The paper has no equation {ref}", None

        is_table = lowered.startswith("t")
        kind = "table" if is_table else "figure"
        pages = (index.tables if is_table else index.figures).get(re.sub(r"(?<=\d)[A-Z]$", "", label))
        if pages is None:
            return kind, "missing", f"The paper has no {kind} {ref}", None
        source = index.pages_text(pages)
        if is_table:
            caption_re = re.compile(rf"\btable\s+{re.escape(ref)}\b", re.IGNORECASE)
            source += "\n".join(t.markdown for t in paper.tables if caption_re.search(t.caption))
        return kind, "found", f"{kind.capitalize()} {ref} exists", source

    @classmethod
    def _check_numbers(
        cls, claim: str, paper: ParsedPaper, index: PaperIndex
    ) -> list[VerificationItem]:
        groups = [g.group(1) for g in _BRACKET_GROUP_RE.finditer(claim)]
        checked = [pair for g in groups for pair in cls._check_group(g, paper, index)]
        sources = [src for _, src in checked if src]
        if not sources:
            return []
        printed = _source_values("\n".join(sources))
        cited = ", ".join(dict.fromkeys(item.citation for item, src in checked if src))
        group = next(item.group for item, src in checked if src)
        items: list[VerificationItem] = []
        for token in dict.fromkeys(claim_numbers(claim)):
            # A score of "1.00" is not backed by a stray "1" or an axis label "1.0" on the page.
            ok = printed.get(_to_value(token), -1) >= _decimals(token)
            reason = f"{token} {'appears' if ok else 'was not found'} in {cited}"
            items.append(
                VerificationItem(token, "number", "found" if ok else "check", reason, group, claim.strip())
            )
        return items
