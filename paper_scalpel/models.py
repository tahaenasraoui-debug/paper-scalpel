"""Core data models for Paper Scalpel 2.0."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ExtractedTable:
    table_id: str
    page_number: int
    caption: str
    markdown: str
    row_count: int
    col_count: int
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class ExtractedFigure:
    figure_id: str
    page_number: int
    caption: str
    width: int
    height: int
    image_b64: str = ""
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class ExtractedEquation:
    eq_id: str
    label: str
    latex: str
    page_number: int = 0
    section: str = ""


@dataclass
class PaperChunk:
    chunk_id: str
    section: str
    kind: str  # "paragraph" | "equation" | "table"
    text: str
    page_number: int = 0
    tokens: int = 0


@dataclass
class VerificationItem:
    citation: str
    kind: str  # "section" | "equation" | "table" | "figure" | "number"
    status: str  # "found" | "missing" | "check"
    reason: str = ""
    group: str = ""  # text of the bracket the item came from
    claim: str = ""  # for numbers: the sentence or table row it was checked in


@dataclass
class VerificationReport:
    missing_data_disclosures: int = 0
    items: list[VerificationItem] = field(default_factory=list)
    # Numbers in sentences or rows without a citation: nothing to look them up in, so not checked.
    unsourced: list[VerificationItem] = field(default_factory=list)

    def _count(self, *, number: bool, status: str | None = None) -> int:
        return sum(
            (it.kind == "number") == number and status in (None, it.status) for it in self.items
        )

    @property
    def references_total(self) -> int:
        return self._count(number=False)

    @property
    def references_missing(self) -> int:
        return self._count(number=False, status="missing")

    @property
    def references_found(self) -> int:
        return self._count(number=False, status="found")

    @property
    def numbers_total(self) -> int:
        return self._count(number=True)

    @property
    def numbers_found(self) -> int:
        return self._count(number=True, status="found")

    @property
    def verdict(self) -> str:
        """One of "nothing_to_check", "missing_references", "needs_review", "all_found"."""
        if not self.items:
            return "nothing_to_check"
        if self.references_missing:
            return "missing_references"
        return "needs_review" if any(it.status == "check" for it in self.items) else "all_found"

    def summary(self) -> str:
        unsourced = f"{len(self.unsourced)} numbers have no citation" if self.unsourced else ""
        if not self.items:
            text = "Nothing to check: no citations found"
            return f"{text}, {unsourced}" if unsourced else text
        text = f"{self.references_found}/{self.references_total} references exist"
        if self.numbers_total:
            text += f", {self.numbers_found}/{self.numbers_total} numbers found in their cited source"
        return f"{text}, {unsourced}" if unsourced else text

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict,
            "references_total": self.references_total,
            "references_found": self.references_found,
            "references_missing": self.references_missing,
            "numbers_total": self.numbers_total,
            "numbers_found": self.numbers_found,
            "missing_data_disclosures": self.missing_data_disclosures,
            "items": [asdict(it) for it in self.items],
            "unsourced": [asdict(it) for it in self.unsourced],
        }


@dataclass
class ParsedPaper:
    title: str
    authors_or_header: str
    page_count: int
    raw_markdown: str
    cleaned_markdown: str
    sections: dict[str, str] = field(default_factory=dict)
    references_text: str = ""
    tables: list[ExtractedTable] = field(default_factory=list)
    total_tokens_raw: int = 0
    total_tokens_cleaned: int = 0
    reference_tokens_saved: int = 0
    source_type: str = "pdf"  # "pdf" | "arxiv_latex" | "arxiv_pdf"
    arxiv_id: str | None = None
    figures: list[ExtractedFigure] = field(default_factory=list)
    equations: list[ExtractedEquation] = field(default_factory=list)
    page_texts: list[str] = field(default_factory=list)

    def get_tables_markdown(self) -> str:
        """Formats all explicitly extracted tables into a single Markdown digest."""
        if not self.tables:
            return "No explicit grid tables detected by PyMuPDF table finder."
        blocks: list[str] = []
        for tbl in self.tables:
            caption_str = f" — {tbl.caption}" if tbl.caption else ""
            blocks.append(
                f"### [{tbl.table_id} | Page {tbl.page_number}{caption_str}]\n"
                f"*(Dimensions: {tbl.row_count} rows x {tbl.col_count} cols)*\n\n"
                f"{tbl.markdown}"
            )
        return "\n\n---\n\n".join(blocks)
