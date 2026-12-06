from __future__ import annotations

from pathlib import Path

from paper_scalpel.models import ExtractedEquation, ExtractedTable, ParsedPaper
from paper_scalpel.retrieval import BM25Retriever
from paper_scalpel.storage import WorkspaceStore
from paper_scalpel.verifier import CitationVerifier


def _sample_paper() -> ParsedPaper:
    sections = {
        "Abstract": "We propose FlashScalpel, reducing KV-cache overhead by 4x.",
        "Introduction": "1. Introduction\nStandard attention suffers from memory bottlenecks.",
        "Methodology": (
            "2. Methodology\nWe compute sparse top-k attention weights.\n\n"
            "$$A = \\mathrm{softmax}(QK^T / \\sqrt{d_k})$$ `[Eq. (1)]`"
        ),
        "Experiments & Benchmarks": (
            "3. Experiments\nOn MMLU, FlashScalpel reaches 78.5 vs 74.1 baseline in Table 1."
        ),
        "Limitations": "Latency degrades at batch size 1 without kernel fusion.",
    }
    cleaned = "\n\n".join(f"## [{k}]\n{v}" for k, v in sections.items())
    return ParsedPaper(
        title="FlashScalpel: Sparse KV Routing",
        authors_or_header="T. Doe",
        page_count=8,
        raw_markdown=cleaned,
        cleaned_markdown=cleaned,
        sections=sections,
        tables=[
            ExtractedTable(
                table_id="Table-1",
                page_number=5,
                caption="Table 1: MMLU Results",
                markdown="| Model | MMLU |\n| --- | --- |\n| Base | 74.1 |\n| Ours | 78.5 |",
                row_count=3,
                col_count=2,
            )
        ],
        equations=[
            ExtractedEquation(
                eq_id="Eq-1",
                label="1",
                latex=r"A = \mathrm{softmax}(QK^T / \sqrt{d_k})",
                page_number=3,
                section="Methodology",
            )
        ],
    )


def test_citation_verifier_flags_verified_and_unverified() -> None:
    paper = _sample_paper()
    report_md = (
        "FlashScalpel targets memory bottlenecks [Sec. 1] using Eq. 1 [Eq. 1]. "
        "It scores 78.5 on MMLU [Table 1], while training GPU hours are Not reported in paper. "
        "Hallucinated reference [Table 99] and [Eq. 42] should be flagged."
    )
    rep = CitationVerifier.verify(report_md, paper)
    assert rep.total_citations >= 5
    assert rep.verified_count >= 3
    assert rep.unverified_count >= 2
    assert rep.missing_data_disclosures == 1

    statuses = {item.citation: item.status for item in rep.items}
    assert statuses["Sec. 1"] == "verified"
    assert statuses["Eq. 1"] == "verified"
    assert statuses["Table 1"] == "verified"
    assert statuses["Table 99"] == "unverified"
    assert statuses["Eq. 42"] == "unverified"


def test_bm25_retriever_surfaces_equations_and_tables() -> None:
    paper = _sample_paper()
    retriever = BM25Retriever(paper)

    eq_chunks = retriever.retrieve("What is the softmax equation in Methodology?", top_k=3)
    assert any(c.kind == "equation" or c.section == "Methodology" for c in eq_chunks)

    tbl_chunks = retriever.retrieve("What is the MMLU benchmark score in Table 1?", top_k=3)
    assert any(c.kind == "table" for c in tbl_chunks)


def test_workspace_store_roundtrip(tmp_path: Path) -> None:
    store = WorkspaceStore(data_dir=tmp_path)
    paper = _sample_paper()
    pid = store.save_paper(paper, pdf_bytes=b"%PDF-1.4 dummy")
    assert pid

    listed = store.list_papers()
    assert len(listed) == 1
    assert listed[0]["paper_id"] == pid

    loaded = store.get_paper(pid)
    assert loaded is not None
    loaded_paper, meta = loaded
    assert loaded_paper.title == paper.title
    assert len(loaded_paper.equations) == 1
    assert Path(str(meta["pdf_path"])).exists()

    store.save_analysis(
        pid,
        "executive_summary",
        "Summary [Sec. 1].",
        telemetry={"model": "qwen2.5:7b"},
        verification={"faithfulness_score": 100},
    )
    analyses = store.get_analyses(pid)
    assert analyses["executive_summary"]["content"] == "Summary [Sec. 1]."

    store.append_chat_message(pid, "user", "What is Eq. 1?")
    assert len(store.get_chat_messages(pid)) == 1

    assert store.delete_paper(pid) is True
    assert store.get_paper(pid) is None
