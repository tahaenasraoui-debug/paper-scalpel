"""Core data models for Paper Scalpel 2.0."""

from __future__ import annotations

from dataclasses import dataclass, field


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
    status: str  # "verified" | "unverified"
    reason: str = ""


@dataclass
class VerificationReport:
    faithfulness_score: int
    total_citations: int
    verified_count: int
    unverified_count: int
    missing_data_disclosures: int
    items: list[VerificationItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "faithfulness_score": self.faithfulness_score,
            "total_citations": self.total_citations,
            "verified_count": self.verified_count,
            "unverified_count": self.unverified_count,
            "missing_data_disclosures": self.missing_data_disclosures,
            "items": [
                {
                    "citation": it.citation,
                    "kind": it.kind,
                    "status": it.status,
                    "reason": it.reason,
                }
                for it in self.items
            ],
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
