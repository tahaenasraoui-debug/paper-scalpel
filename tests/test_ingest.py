from __future__ import annotations

import io
import tarfile
from pathlib import Path

import fitz
import pytest

from paper_scalpel.ingest import parse_arxiv_id, resolve_main_tex, safe_unpack_latex_archive
from paper_scalpel.parser import AcademicPaperParser


def test_parse_arxiv_id_and_ssrf_guard() -> None:
    assert parse_arxiv_id("1706.03762") == "1706.03762"
    assert parse_arxiv_id("arXiv:2305.14314v2") == "2305.14314v2"
    assert parse_arxiv_id("https://arxiv.org/abs/1706.03762") == "1706.03762"
    assert parse_arxiv_id("https://arxiv.org/pdf/2205.14135v1.pdf") == "2205.14135v1"
    assert parse_arxiv_id("cs/0112017") == "cs/0112017"
    # SSRF non-arXiv hosts rejected
    assert parse_arxiv_id("http://169.254.169.254/latest/meta-data/1706.03762") is None
    assert parse_arxiv_id("https://evil.example.com/abs/1706.03762") is None


def test_safe_unpack_latex_archive_blocks_traversal_and_symlinks(tmp_path: Path) -> None:
    # Path traversal archive
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("../evil.tex")
        payload = b"\\documentclass{article}"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="traversal"):
        safe_unpack_latex_archive(buf.getvalue(), tmp_path)

    # Symlink archive
    buf_sym = io.BytesIO()
    with tarfile.open(fileobj=buf_sym, mode="w:gz") as tf:
        info = tarfile.TarInfo("link.tex")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="link"):
        safe_unpack_latex_archive(buf_sym.getvalue(), tmp_path)

    # Safe archive with \input resolution
    safe_buf = io.BytesIO()
    with tarfile.open(fileobj=safe_buf, mode="w:gz") as tf:
        main_tex = b"\\documentclass{article}\n\\begin{document}\n\\input{sections/method}\n\\end{document}"
        sub_tex = b"\\section{Methodology}\nWe optimize \\begin{equation}L = x^2\\end{equation}."
        for name, data in (("main.tex", main_tex), ("sections/method.tex", sub_tex)):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    files = safe_unpack_latex_archive(safe_buf.getvalue(), tmp_path)
    assert len(files) == 2
    inlined = resolve_main_tex(files, tmp_path)
    assert "\\section{Methodology}" in inlined
    assert "L = x^2" in inlined


def test_parse_latex_source_lossless_equations_and_tables() -> None:
    tex = r"""
    \documentclass{article}
    \title{ScalpelNet: Fast Linear Attention}
    \author{Ada Lovelace \and Alan Turing}
    \begin{document}
    \begin{abstract}
    We introduce ScalpelNet for sub-quadratic sequence modeling.
    \end{abstract}
    \section{Introduction}
    Transformers scale poorly with sequence length.
    \section{Methodology}
    Our update equation is:
    \begin{equation}
    Y = \phi(Q)(\phi(K)^T V)
    \end{equation}
    \begin{table}
    \caption{Benchmark Comparison on WikiText}
    \begin{tabular}{lcc}
    Model & PPL & Speedup \\
    \toprule
    Baseline & 18.4 & 1.0x \\
    ScalpelNet & 16.9 & 2.4x \\
    \end{tabular}
    \end{table}
    \begin{thebibliography}{9}
    \bibitem{ref1} Prior Paper, 2024.
    \end{thebibliography}
    \end{document}
    """
    parsed = AcademicPaperParser().parse_latex_source(tex, arxiv_id="2501.00001")
    assert parsed.title == "ScalpelNet: Fast Linear Attention"
    assert parsed.source_type == "arxiv_latex"
    assert "Abstract" in parsed.sections
    assert "Methodology" in parsed.sections
    assert len(parsed.equations) == 1
    assert r"\phi(Q)" in parsed.equations[0].latex
    assert len(parsed.tables) == 1
    assert "16.9" in parsed.tables[0].markdown
    assert "Prior Paper" in parsed.references_text
    assert "Prior Paper" not in parsed.cleaned_markdown


def test_pdf_spatial_table_captions_and_figure_extraction() -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Spatial Layout Paper", fontsize=16)
    page.insert_text((72, 100), "Table 1: Accuracy Comparison", fontsize=10)
    # Draw visible bordered Table 1 directly below Table 1 caption
    rect = fitz.Rect(72, 115, 360, 195)
    page.draw_rect(rect, color=(0, 0, 0), width=1)
    for y in (140, 168):
        page.draw_line((72, y), (360, y), color=(0, 0, 0), width=1)
    page.draw_line((210, 115), (210, 195), color=(0, 0, 0), width=1)
    page.insert_text((82, 132), "Model")
    page.insert_text((220, 132), "Score")
    page.insert_text((82, 158), "Baseline")
    page.insert_text((220, 158), "71.2")
    page.insert_text((82, 185), "Scalpel")
    page.insert_text((220, 185), "79.4")

    # Draw Table 2 lower on page with its own caption to test spatial matching
    page.insert_text((72, 240), "Table 2: Latency Breakdown", fontsize=10)
    rect2 = fitz.Rect(72, 255, 360, 335)
    page.draw_rect(rect2, color=(0, 0, 0), width=1)
    for y in (280, 308):
        page.draw_line((72, y), (360, y), color=(0, 0, 0), width=1)
    page.draw_line((210, 255), (210, 335), color=(0, 0, 0), width=1)
    page.insert_text((82, 272), "Method")
    page.insert_text((220, 272), "ms")
    page.insert_text((82, 298), "Dense")
    page.insert_text((220, 298), "45.0")
    page.insert_text((82, 325), "Sparse")
    page.insert_text((220, 325), "12.5")

    # Embed a tiny 120x120 PNG figure with caption
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 120, 120), False)
    pix.clear_with(200)
    page.insert_text((72, 375), "Figure 1: Architecture Overview", fontsize=10)
    page.insert_image(fitz.Rect(72, 390, 192, 510), pixmap=pix)
    pdf_bytes = doc.tobytes()
    doc.close()

    parsed = AcademicPaperParser().parse_pdf(pdf_bytes)
    assert len(parsed.tables) >= 2
    assert parsed.tables[0].page_number == 1
    assert "Table 1" in parsed.tables[0].caption
    assert "Table 2" in parsed.tables[1].caption
    assert len(parsed.figures) == 1
    assert parsed.figures[0].page_number == 1
    assert "Figure 1" in parsed.figures[0].caption


def test_parse_latex_strips_acm_frontmatter_labels_and_citations() -> None:
    acm_tex = r"""
    \documentclass[sigconf]{acmart}
    \begin{document}
    \title{Interface-Aware KV Cache Quantization}
    \author{Jiahao Zheng, Yifan Qin}
    \affiliation{
      \institution{University of Notre Dame, Notre Dame, IN, USA}
      \country{USA}
    }
    \email{{\{jzheng7, yqin3\}@nd.edu}}
    \renewcommand{\shortauthors}{Zheng et al.}
    \maketitle
    \begin{abstract}
    Holding a quantized KV cache in NVM removes transfer bottlenecks by 25\% while keeping retrieval stable~\cite{kivi_2024}.
    \end{abstract}
    \keywords{KV cache, NVM quantization}
    \ccsdesc[500]{Computer systems organization~Architecture}
    \section{Methodology}
    \subsection{Model-Specific Handling}
    \label{sec:m-bias}
    The codebooks of Section~\ref{sec:m-codebook} assume centered inputs. Qwen2.5~\cite{qwen25_2024} adds a projection bias $\boldsymbol{\beta}$.
    \begin{equation}
    \tilde{\mathbf{x}} = \frac{\mathbf{H}\mathbf{x}}{\lVert \mathbf{H}\mathbf{x} \rVert}
    \end{equation}
    \end{document}
    """
    parsed = AcademicPaperParser().parse_latex_source(acm_tex, arxiv_id="2609.05764")
    abs_txt = parsed.sections.get("Abstract", "")
    meth_txt = parsed.sections.get("Methodology", "")

    for bad_token in (r"\title", r"\author", r"\affiliation", r"\institution", r"\email", r"\renewcommand", r"\maketitle", r"\keywords", r"\ccsdesc", "jzheng7"):
        assert bad_token not in abs_txt
        assert bad_token not in meth_txt

    assert "25%" in abs_txt
    assert r"25\%" not in abs_txt
    assert "[sec:" not in meth_txt
    assert "[qwen25_2024]" not in meth_txt
    assert "~" not in abs_txt
    assert "~" not in meth_txt
    assert len(parsed.equations) == 1
    assert r"\mathbf{H}" in parsed.equations[0].latex


def test_latex_headings_are_numbered_like_the_printed_paper() -> None:
    tex = r"""\begin{document}
\begin{abstract}We study routing.\end{abstract}
\section{Introduction} Text.
\section*{Acknowledgments} Thanks.
\section{Method} Text.
\subsection{Routing} Text.
\subsubsection{Details} Text.
\subsection{Training} Text.
\appendix
\section{Proofs} Text.
\subsection{Lemma} Text.
\end{document}"""
    md = AcademicPaperParser().parse_latex_source(tex).raw_markdown
    headings = [ln.lstrip("# ") for ln in md.splitlines() if ln.startswith("##")]
    assert headings == [
        "Abstract",
        "1. Introduction",
        "Acknowledgments",
        "2. Method",
        "2.1. Routing",
        "2.1.1. Details",
        "2.2. Training",
        "A. Proofs",
        "A.1. Lemma",
    ]


def test_latex_headings_take_the_numbers_printed_in_the_pdf() -> None:
    tex = r"""\begin{document}
\section{Introduction} Text.
\section{Cut From The Final Paper} Text.
\section{A Method With A Title That Wraps Across Lines} Text.
\bibliography{refs}
\appendix
\section{Unpublished Notes} Text.
\subsection{Synthetic Tasks} Text.
\section{Experimental Details} Text.
\subsection{Synthetic Tasks} Text.
\end{document}"""
    pages = [
        "1\nIntroduction\nText.\n2\nA Method With A Title That\nWraps Across Lines\nText.\n"
        "References\nA\nExperimental Details\nText.\nA.1\nSynthetic Tasks\nText.\n"
    ]
    md = AcademicPaperParser().parse_latex_source(tex, page_texts=pages).raw_markdown
    headings = [ln.lstrip("# ") for ln in md.splitlines() if ln.startswith("##")]
    assert headings == [
        "1. Introduction",
        "Cut From The Final Paper",
        "2. A Method With A Title That Wraps Across Lines",
        "References",
        "Unpublished Notes",
        "Synthetic Tasks",
        "A. Experimental Details",
        "A.1. Synthetic Tasks",
    ]


def test_latex_layout_options_do_not_reach_the_prose() -> None:
    tex = r"""\begin{document}
\section{Experiments}
\iftoggle{arxiv}{In this part we test the model.}{}
\begin{itemize}[leftmargin=*,topsep=0pt]
\item Language modeling.
\end{itemize}
\end{document}"""
    md = AcademicPaperParser().parse_latex_source(tex).raw_markdown
    assert "In this part we test the model." in md
    assert "arxiv" not in md and "leftmargin" not in md


def test_the_papers_own_shortcuts_are_expanded() -> None:
    tex = r"""\newcommand{\A}{\bm{A}}
\newcommand{\dA}{\overline{\A}}
\def\NAME{Mamba}
\DeclareMathOperator*{\diag}{diag}
\newcommand{\pair}[2]{(#1, #2)}
\begin{document}
\section{Method}
\NAME{} is fast.
\begin{equation}\label{eq:x} y = \A x + z^\dA + \diag(\Alpha) \end{equation}
\end{document}"""
    paper = AcademicPaperParser().parse_latex_source(tex)
    assert "Mamba" in paper.raw_markdown
    latex = paper.equations[0].latex
    assert r"\boldsymbol{A} x + z^{\overline{\boldsymbol{A}}}" in latex
    assert r"\operatorname{diag}(\Alpha)" in latex


def test_nested_shortcuts_cannot_blow_up() -> None:
    names = "abcdefghij"
    defs = "".join(rf"\newcommand{{\{n}}}{{{(chr(92) + m) * 50}}}" for n, m in zip(names, names[1:], strict=False))
    tex = defs + r"\begin{document}\section{X} \a \end{document}"
    assert len(AcademicPaperParser().parse_latex_source(tex).raw_markdown) < 500_000
