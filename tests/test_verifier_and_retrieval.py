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


def _paged_paper() -> ParsedPaper:
    """A small paper as a PDF text layer gives it, with axis ticks and a numbered list as noise."""
    paper = _sample_paper()
    paper.page_texts = [
        "1\nIntroduction\nAttention is slow.\n2\nMethod\n2.1\nSparse Routing\nWe keep 256 tokens.\n"
        "y = Wx\n(1)\n2.2\nTraining\nWe train for 12 hours on 4,096 GPUs.\n",
        "3\nExperiments\n0.2\n0.4\n3.1\nResults\nTable 1: MMLU scores.\nBase 74.1\nOurs 78.5\n"
        "Figure 1: Latency.\n",
        "References\n[1] A paper. 2020.\nA\nAnnotators\n4. Ada Lovelace\n5. Alan Turing\n",
    ]
    return paper


def _statuses(markdown: str, paper: ParsedPaper) -> dict[str, str]:
    return {i.citation: i.status for i in CitationVerifier.verify(markdown, paper).items}


def test_existing_references_are_found_and_invented_ones_are_missing() -> None:
    real = "[Sec. 2.1] [Sec. 3.1] [Appendix A] [Table 1] [Fig. 1] [Eq. (1)]"
    fake = "[Sec. 1.99] [Sec. 2.3] [Sec. 4] [Sec. 5] [Appendix B] [Table 2] [Fig. 9] [Eq. 42]"
    assert set(_statuses(real, _paged_paper()).values()) == {"found"}
    assert set(_statuses(fake, _paged_paper()).values()) == {"missing"}


def test_every_reference_in_a_list_is_checked() -> None:
    got = _statuses("Shown in [Sec. 2.1, 2.9, Tables 1 and 7].", _paged_paper())
    assert got == {"Sec. 2.1": "found", "Sec. 2.9": "missing", "Tables 1": "found", "Tables 7": "missing"}


def test_numbers_are_checked_against_the_cited_source_only() -> None:
    paper = _paged_paper()
    assert _statuses("It scores 78.5 on MMLU [Table 1].", paper)["78.5"] == "found"
    assert _statuses("It scores 99.9 on MMLU [Table 1].", paper)["99.9"] == "check"
    # 256 is in the paper, but in section 2.1 rather than 2.2.
    assert _statuses("It keeps 256 tokens [Sec. 2.2].", paper)["256"] == "check"
    assert _statuses("It keeps 256 tokens [Sec. 2].", paper)["256"] == "found"
    assert _statuses("It uses 4096 GPUs [Sec. 2.2].", paper)["4096"] == "found"


def test_model_names_and_exponents_are_not_treated_as_claims() -> None:
    items = CitationVerifier.verify("GPT-4 and ResNet50 cost $10^{18}$ [Sec. 2.1].", _paged_paper()).items
    assert [i.citation for i in items if i.kind == "number"] == ["10"]


def test_table_rows_are_checked_row_by_row() -> None:
    md = "| MMLU | 78.5 | [Table 1] |\n| GSM8K | 61.3 | [Table 1] |"
    got = _statuses(md, _paged_paper())
    assert (got["78.5"], got["61.3"]) == ("found", "check")


def test_report_without_citations_has_nothing_to_check() -> None:
    for text in ("", "Everything here is invented."):
        report = CitationVerifier.verify(text, _paged_paper())
        assert report.verdict == "nothing_to_check"
        assert report.items == []


def test_unreadable_section_numbers_are_not_called_missing() -> None:
    paper = _paged_paper()
    paper.page_texts = ["Introduction\nA paper without numbered sections.\n"]
    report = CitationVerifier.verify("A claim [Sec. 3].", paper)
    assert report.verdict == "needs_review"


def test_verdict_and_counts_for_a_mixed_report() -> None:
    report = CitationVerifier.verify(
        "It scores 78.5 [Table 1]. Training cost is Not reported in paper. See [Table 99].",
        _sample_paper(),
    )
    assert report.verdict == "missing_references"
    assert (report.references_total, report.references_missing) == (2, 1)
    assert (report.numbers_total, report.numbers_found) == (1, 1)
    assert report.missing_data_disclosures == 1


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
        verification={"verdict": "all_found"},
    )
    analyses = store.get_analyses(pid)
    assert analyses["executive_summary"]["content"] == "Summary [Sec. 1]."

    store.append_chat_message(pid, "user", "What is Eq. 1?")
    assert len(store.get_chat_messages(pid)) == 1

    assert store.delete_paper(pid) is True
    assert store.get_paper(pid) is None


def test_a_wrong_number_is_tied_to_its_own_sentence() -> None:
    paper = _paper_for_claims()
    report = CitationVerifier.verify("Ours gets 81.2 [Table 1]. Theirs gets 99.9 [Table 1].", paper)
    failed = [i for i in report.items if i.status == "check"]
    assert [i.claim for i in failed] == ["Theirs gets 99.9 [Table 1]."]


def _paper_for_claims() -> ParsedPaper:
    page = "Table 1: Scores\nOurs 81.2\nTheirs 78.1\n"
    return ParsedPaper(
        title="T", authors_or_header="", page_count=1, raw_markdown=page, cleaned_markdown=page, page_texts=[page]
    )


def test_numbers_without_a_citation_are_listed_as_unsourced() -> None:
    paper = _sample_paper()
    report = CitationVerifier.verify(
        "- **Delta:** 10.5% better on copying.\n"
        "Table 12 follows Smith (2023) and GPT-4.\n\n"
        "It is 77.7 here [Table 99].",
        paper,
    )
    assert [(i.citation, i.claim) for i in report.unsourced] == [
        ("10.5", "**Delta:** 10.5% better on copying.")
    ]
    assert report.numbers_total == 0
    assert "no citation" in report.summary()


def test_a_score_with_more_decimals_than_the_paper_prints_is_not_backed() -> None:
    paper = _paged_paper()
    report = CitationVerifier.verify("Ours scores 1.00, up from 74.1 with 0.20 noise [Table 1, Sec. 3].", paper)
    assert {i.citation: i.status for i in report.items if i.kind == "number"} == {"1.00": "check", "74.1": "found", "0.20": "check"}
