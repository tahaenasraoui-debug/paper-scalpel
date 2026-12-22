"""
paper_scalpel/parser.py
Layout-aware academic PDF & arXiv LaTeX parser built on PyMuPDF (fitz) and pymupdf4llm.
Handles two-column reading order, spatial table-caption matching, figure extraction,
equation extraction, canonical section segmentation, and bibliography stripping.
"""

from __future__ import annotations

import base64
import html
import re

import fitz  # PyMuPDF
import pymupdf4llm

from paper_scalpel.models import (
    ExtractedEquation,
    ExtractedFigure,
    ExtractedTable,
    ParsedPaper,
)
from paper_scalpel.paper_index import renumber_headings

try:
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENCODER = None

CANONICAL_SECTIONS: tuple[str, ...] = (
    "Abstract",
    "Introduction",
    "Related Work",
    "Methodology",
    "Experiments & Benchmarks",
    "Limitations",
    "Conclusion",
    "Appendix",
)


def estimate_tokens(text: str) -> int:
    """Estimates LLM token count using cl100k_base or a conservative heuristic."""
    if not text:
        return 0
    if _ENCODER is not None:
        try:
            return len(_ENCODER.encode(text, disallowed_special=()))
        except Exception:
            pass
    # Fallback: ~3.8 characters per token in dense technical/LaTeX text
    return max(1, int(len(text) / 3.8))


def _unescape_cells(markdown: str) -> str:
    """PyMuPDF escapes table text twice: "Pythia-1B" arrives as "Pythia&amp;#45;1B"."""
    return html.unescape(html.unescape(markdown))


_SHORTCUT_RE = re.compile(
    r"\\(?P<kind>newcommand|providecommand|def|DeclareMathOperator)\*?\s*\{?\s*\\(?P<name>[A-Za-z]+)\s*\}?\s*"
    r"\{(?P<body>(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"
)


def _expand_shortcuts(tex: str, body: str) -> str:
    r"""
    Replaces the paper's own argument-free macros with what they stand for. Left alone,
    a matrix written as \A (for \bm{A}) is later dropped as an unknown command.
    """
    shortcuts: dict[str, str] = {}
    for m in _SHORTCUT_RE.finditer(tex):
        value = m.group("body").strip()
        if m.group("kind") == "DeclareMathOperator":
            value = rf"\operatorname{{{value}}}"
        shortcuts[m.group("name")] = value
    body = _SHORTCUT_RE.sub("", body)
    if shortcuts:
        names = "|".join(sorted(map(re.escape, shortcuts), key=len, reverse=True))
        use_re = re.compile(rf"(?P<script>[\^_]\s*)?\\(?P<name>{names})(?![A-Za-z])")

        def expand(m: re.Match[str]) -> str:
            value = shortcuts[m.group("name")]
            return f"{m.group('script')}{{{value}}}" if m.group("script") else value

        limit = 2 * len(body) + 100_000  # definitions can nest, so a hostile file could grow without end
        for _ in range(5):
            growth = sum(len(shortcuts[m.group("name")]) for m in use_re.finditer(body))
            if not growth or len(body) + growth > limit:
                break
            body = use_re.sub(expand, body)
    return re.sub(r"\\bm(?![A-Za-z])", r"\\boldsymbol", body)


class AcademicPaperParser:
    """
    Extracts structured Markdown, canonical sections, benchmark tables, figures,
    and equations from multi-column research PDFs or arXiv LaTeX sources.
    """

    SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
        (
            "Abstract",
            re.compile(r"^\s*abstract\b", re.IGNORECASE),
        ),
        (
            "Introduction",
            re.compile(
                r"^\s*(?:[0-9IVX]+(?:\.[0-9]+)*[\.\s]+)?(?:introduction|background\s+and\s+motivation|overview)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "Related Work",
            re.compile(
                r"^\s*(?:[0-9IVX]+(?:\.[0-9]+)*[\.\s]+)?(?:related\s+works?|prior\s+works?|literature\s+review|preliminaries|background)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "Methodology",
            re.compile(
                r"^\s*(?:[0-9IVX]+(?:\.[0-9]+)*[\.\s]+)?(?:method(?:ology|s)?|proposed\s+(?:method|approach|framework|architecture|system)|approach|model(?:\s+architecture)?|formulation|technical\s+approach|system\s+design|algorithm)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "Experiments & Benchmarks",
            re.compile(
                r"^\s*(?:[0-9IVX]+(?:\.[0-9]+)*[\.\s]+)?(?:experiments?(?:\s+and\s+results)?|empirical\s+(?:evaluation|experiments?|results?|stud(?:y|ies))|evaluation|results?(?:\s+and\s+discussion|\s+and\s+analysis)?|benchmarks?|ablation\s+stud(?:y|ies)|performance\s+analysis)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "Limitations",
            re.compile(
                r"^\s*(?:[0-9IVX]+(?:\.[0-9]+)*[\.\s]+)?(?:limitations?(?:\s+and\s+future\s+work)?|broader\s+impact|discussion(?:\s+and\s+limitations)?|threats\s+to\s+validity|failure\s+modes)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "Conclusion",
            re.compile(
                r"^\s*(?:[0-9IVX]+(?:\.[0-9]+)*[\.\s]+)?(?:conclusions?(?:\s+and\s+future\s+work)?|concluding\s+remarks|summary(?:\s+and\s+conclusion)?)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "References",
            re.compile(
                r"^\s*(?:[0-9IVX]+[\.\s]+)?(?:references|bibliography|works\s+cited)\s*$",
                re.IGNORECASE,
            ),
        ),
        (
            "Appendix",
            re.compile(
                r"^\s*(?:[A-Z0-9]+(?:\.[0-9]+)*[\.\s]+)?(?:appendix|appendices|supplementary\s+material|additional\s+(?:results|experiments|details)|proofs?)\b",
                re.IGNORECASE,
            ),
        ),
    ]

    numbered_section_re = re.compile(
        r"^(?:#{1,4}\s*)?(?:(?:[0-9]{1,2}|[IVX]{1,4})(?:\.[0-9]{1,2})*\.?|[A-Z](?:\.[0-9]{1,2})+\.?|[A-Z]\.)\s+[A-Z][A-Za-z0-9\s\-:,/&]{2,80}$"
    )

    _numbered_heading_re = re.compile(r"^#{1,4}\s*(?P<top>\d{1,2}|[A-Z])(?P<sub>(?:\.\d{1,2})+)?\.?\s+\S")

    TABLE_CAPTION_RE = re.compile(
        r"(Table\s+\d+[\s\.:\-—]+[^\n]{5,220})",
        re.IGNORECASE,
    )
    FIGURE_CAPTION_RE = re.compile(
        r"((?:Figure|Fig\.)\s*\d+[\s\.:\-—]+[^\n]{5,240})",
        re.IGNORECASE,
    )

    ABSTRACT_MAX_WORDS_BEFORE_AUTO_INTRO = 400

    _COMPOUND_PREFIXES: frozenset[str] = frozenset(
        {
            "self", "multi", "cross", "fine", "zero", "one", "two", "three",
            "four", "five", "few", "non", "semi", "quasi", "pseudo", "meta",
            "low", "high", "mid", "long", "short", "full", "half", "large",
            "small", "real", "open", "closed", "well", "fast", "slow", "hard",
            "single", "double", "dual", "joint", "sparse", "dense", "global",
            "local", "static", "dynamic", "online", "offline",
        }
    )

    _COMPOUND_SUFFIXES: frozenset[str] = frozenset(
        {
            "based", "driven", "guided", "aware", "free", "level", "wise",
            "specific", "agnostic", "efficient", "friendly", "centric",
            "oriented", "shot", "scale", "rank", "time", "stage", "norm",
            "tuning", "tuned", "training", "trained", "supervised",
            "attention", "entropy", "linear", "quadratic", "modal", "column",
            "cache", "head", "heads", "step", "steps", "layer", "layers",
            "bound", "invariant", "equivariant", "conditioned", "augmented",
            "aligned", "regularized", "quantized", "distilled", "pruned",
            "sparse", "dense", "parallel", "only", "regressive", "prompt",
            "forward", "resolution", "context",
        }
    )

    _BOUND_SYLLABLE_PREFIXES: frozenset[str] = frozenset(
        {
            "abs", "acc", "adv", "aff", "agg", "all", "ann", "app", "arr",
            "ass", "att", "col", "com", "con", "cor", "dis", "for", "mis",
            "out", "over", "per", "pro", "sur", "tra", "under", "with",
        }
    )

    _WORD_SPLIT_SUFFIXES: frozenset[str] = frozenset(
        {
            "er", "est", "ed", "ing", "ly", "ally", "ness", "ity", "ize",
            "ised", "ized", "ization", "ple", "ples", "ply", "ment", "ments",
            "tion", "tions", "sion", "sions", "ance", "ence", "able", "ible",
            "ous", "ive", "al", "ic", "ical", "ry", "ty", "cy", "ful", "less",
            "ship", "hood", "ward", "wards",
        }
    )

    _CO_COMPOUND_RIGHTS: frozenset[str] = frozenset(
        {
            "training", "trained", "attention", "design", "occurrence",
            "evolution", "adaptation", "teaching",
        }
    )

    _IN_COMPOUND_RIGHTS: frozenset[str] = frozenset(
        {
            "context", "domain", "distribution", "place", "memory", "loop",
            "sample", "batch", "house",
        }
    )

    def parse_pdf(
        self,
        pdf_bytes: bytes,
        strip_references: bool = True,
        extract_figures: bool = True,
        arxiv_id: str | None = None,
    ) -> ParsedPaper:
        """
        Full PDF parsing pipeline:
        1. Open PDF in fitz (PyMuPDF).
        2. Run pymupdf4llm for two-column reading-order Markdown conversion.
        3. Extract benchmark tables with spatial caption matching & page resolution.
        4. Extract embedded figures & equations.
        5. Segment paper into canonical sections and isolate References.
        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            page_count = len(doc)
            title, authors_header = self._extract_title_and_header(doc)
            page_texts = [page.get_text("text") for page in doc]

            raw_md = pymupdf4llm.to_markdown(
                doc,
                write_images=False,
                table_strategy="lines_strict",
            )
            raw_md = self._normalize_equations_and_whitespace(_unescape_cells(raw_md))

            tables = self._extract_all_tables(doc, raw_md, page_texts=page_texts)
            figures = self._extract_figures(doc) if extract_figures else []

            sections, references_text, cleaned_md = self._segment_and_strip_references(
                raw_md, strip_references=strip_references
            )
            equations = self._extract_equations(sections, page_texts=page_texts)

            total_tokens_raw = estimate_tokens(raw_md)
            total_tokens_cleaned = estimate_tokens(cleaned_md)
            ref_tokens_saved = max(0, total_tokens_raw - total_tokens_cleaned)

            return ParsedPaper(
                title=title,
                authors_or_header=authors_header,
                page_count=page_count,
                raw_markdown=raw_md,
                cleaned_markdown=cleaned_md,
                sections=sections,
                references_text=references_text,
                tables=tables,
                total_tokens_raw=total_tokens_raw,
                total_tokens_cleaned=total_tokens_cleaned,
                reference_tokens_saved=ref_tokens_saved,
                source_type="arxiv_pdf" if arxiv_id else "pdf",
                arxiv_id=arxiv_id,
                figures=figures,
                equations=equations,
                page_texts=page_texts,
            )
        finally:
            doc.close()

    _LATEX_STRIP_SPEC: dict[str, int] = {
        "title": 1,
        "author": 1,
        "affiliation": 1,
        "institution": 1,
        "department": 1,
        "streetaddress": 1,
        "city": 1,
        "state": 1,
        "country": 1,
        "postcode": 1,
        "email": 1,
        "orcid": 1,
        "thanks": 1,
        "date": 1,
        "renewcommand": 2,
        "newcommand": 2,
        "providecommand": 2,
        "DeclareMathOperator": 2,
        "ccsdesc": 1,
        "keywords": 1,
        "acmConference": 3,
        "acmBooktitle": 1,
        "acmDOI": 1,
        "acmISBN": 1,
        "acmPrice": 1,
        "setcopyright": 1,
        "copyrightyear": 1,
        "acmYear": 1,
        "received": 1,
        "shortauthors": 1,
        "pagestyle": 1,
        "thispagestyle": 1,
        "vspace": 1,
        "hspace": 1,
        "setlength": 2,
        "includegraphics": 1,
        "label": 1,
        "maketitle": 0,
        "noindent": 0,
        "centering": 0,
        "clearpage": 0,
        "newpage": 0,
    }

    @staticmethod
    def _scan_balanced_braces(text: str, open_idx: int) -> int:
        """Given index of `{`, returns index right after matching `}` (or -1)."""
        n = len(text)
        if open_idx >= n or text[open_idx] != "{":
            return -1
        depth = 0
        i = open_idx
        while i < n:
            ch = text[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        return -1

    @classmethod
    def _extract_first_command_arg(cls, text: str, command: str) -> str:
        """Extracts the first mandatory brace-balanced argument of `\\command`."""
        m = re.search(rf"\\{command}\*?(?:\[[^\]]*\])?\s*\{{", text)
        if not m:
            return ""
        open_idx = m.end() - 1
        end_idx = cls._scan_balanced_braces(text, open_idx)
        if end_idx == -1:
            return ""
        return text[open_idx + 1 : end_idx - 1]

    @classmethod
    def _strip_latex_commands(cls, text: str, spec: dict[str, int] | None = None) -> str:
        """Removes LaTeX commands and their optional `[...]` / mandatory `{...}` arguments."""
        cmd_spec = spec or cls._LATEX_STRIP_SPEC
        if not text:
            return text
        cmd_names = "|".join(sorted(cmd_spec.keys(), key=len, reverse=True))
        pattern = re.compile(rf"\\({cmd_names})\*?(?![a-zA-Z])")
        out_parts: list[str] = []
        n = len(text)
        pos = 0
        while pos < n:
            m = pattern.search(text, pos)
            if not m:
                out_parts.append(text[pos:])
                break
            out_parts.append(text[pos : m.start()])
            cmd = m.group(1)
            arg_count = cmd_spec.get(cmd, 1)
            cursor = m.end()
            # Skip optional [ ... ] arguments (e.g., \renewcommand*{\foo}[1]{bar})
            for _ in range(2):
                while cursor < n and text[cursor] in " \t":
                    cursor += 1
                if cursor < n and text[cursor] == "[":
                    end_b = text.find("]", cursor + 1)
                    if end_b != -1 and end_b - cursor < 160:
                        cursor = end_b + 1
                    else:
                        break
                else:
                    break
            # Consume up to `arg_count` mandatory {...} brace groups
            consumed_args = 0
            while consumed_args < arg_count:
                scan = cursor
                while scan < n and text[scan] in " \t\n\r":
                    scan += 1
                if scan < n and text[scan] == "{":
                    end_brace = cls._scan_balanced_braces(text, scan)
                    if end_brace != -1:
                        cursor = end_brace
                        consumed_args += 1
                        continue
                break
            pos = cursor
        return "".join(out_parts)

    @classmethod
    def _unwrap_macro_once(cls, text: str, macros: tuple[str, ...]) -> str:
        r"""Unwraps `\macro{content}` -> `content` cleanly even with nested braces."""
        cmd_names = "|".join(macros)
        pattern = re.compile(rf"\\({cmd_names})\*?(?:\[[^\]]*\])?\s*\{{")
        out: list[str] = []
        pos = 0
        n = len(text)
        while pos < n:
            m = pattern.search(text, pos)
            if not m:
                out.append(text[pos:])
                break
            out.append(text[pos : m.start()])
            open_idx = m.end() - 1
            end_idx = cls._scan_balanced_braces(text, open_idx)
            if end_idx == -1:
                out.append(text[m.start() : m.end()])
                pos = m.end()
                continue
            inner = text[open_idx + 1 : end_idx - 1]
            # \href{url}{display_text} -> keep display_text
            if m.group(1) == "href":
                scan = end_idx
                while scan < n and text[scan] in " \t\n\r":
                    scan += 1
                if scan < n and text[scan] == "{":
                    end2 = cls._scan_balanced_braces(text, scan)
                    if end2 != -1:
                        out.append(text[scan + 1 : end2 - 1])
                        pos = end2
                        continue
            out.append(inner)
            pos = end_idx
        return "".join(out)

    def parse_latex_source(
        self,
        tex_content: str,
        title_hint: str = "",
        authors_hint: str = "",
        arxiv_id: str | None = None,
        strip_references: bool = True,
        pdf_tables: list[ExtractedTable] | None = None,
        pdf_figures: list[ExtractedFigure] | None = None,
        page_count: int = 1,
        page_texts: list[str] | None = None,
    ) -> ParsedPaper:
        """
        Lossless parser for arXiv LaTeX sources: preserves exact display math,
        equation numbering, section boundaries, and bibliography separation.
        """
        cleaned_tex = re.sub(r"(?<!\\)%[^\n]*", "", tex_content)

        title = title_hint.strip()
        if not title:
            raw_title = self._extract_first_command_arg(cleaned_tex, "title")
            if raw_title:
                title = re.sub(r"\\[a-zA-Z]+\*?|\{|\}", " ", raw_title)
                title = re.sub(r"\s+", " ", title).strip()
        if not title:
            title = "Untitled LaTeX Paper"

        authors = authors_hint.strip()
        if not authors:
            raw_auth = self._extract_first_command_arg(cleaned_tex, "author")
            if raw_auth:
                authors = re.sub(r"\\and\b", ", ", raw_auth)
                authors = re.sub(r"\\[a-zA-Z]+\*?|\{|\}", " ", authors)
                authors = re.sub(r"\s+", " ", authors).strip()[:300]

        body = cleaned_tex
        doc_match = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", cleaned_tex, re.DOTALL)
        if doc_match:
            body = doc_match.group(1)
        body = _expand_shortcuts(cleaned_tex, body)

        # Strip XML metadata & teaser blocks before structural slicing
        body = re.sub(r"\\begin\{CCSXML\}.*?\\end\{CCSXML\}", "\n", body, flags=re.DOTALL)
        body = re.sub(r"\\begin\{teaserfigure\}.*?\\end\{teaserfigure\}", "\n", body, flags=re.DOTALL)

        # Strip LaTeX frontmatter (\title, \author, \affiliation, \email, \maketitle)
        # appearing inside \begin{document} before the abstract or first section.
        abs_m = re.search(r"\\begin\{abstract\}", body)
        sec_m = re.search(r"\\section\*?\s*\{", body)
        if abs_m:
            body = body[abs_m.start() :]
        elif sec_m:
            body = body[sec_m.start() :]

        # Normalize abstract environment
        body = re.sub(
            r"\\begin\{abstract\}(.*?)\\end\{abstract\}",
            lambda m: f"\n\n## Abstract\n\n{m.group(1).strip()}\n\n",
            body,
            flags=re.DOTALL,
        )

        # Number headings the way LaTeX prints them, so the model can cite real section numbers
        counters = [0, 0, 0]
        in_appendix = False

        def _repl_heading(match: re.Match[str]) -> str:
            nonlocal in_appendix
            if match.group("appendix"):
                in_appendix = True
                counters[:] = [0, 0, 0]
                return "\n\n"
            level = match.group("level").count("sub")
            title = re.sub(r"\\[a-zA-Z]+\*?|\{|\}", " ", match.group("title"))
            title = re.sub(r"\s+", " ", title).strip()
            hashes = "##" if level == 0 else "###"
            if match.group("star"):
                return f"\n\n{hashes} {title}\n\n"
            counters[level] += 1
            counters[level + 1 :] = [0] * (2 - level)
            parts = [str(n) for n in counters[: level + 1]]
            if in_appendix:
                parts[0] = chr(ord("A") + min(counters[0], 26) - 1) if counters[0] else "A"
            return f"\n\n{hashes} {'.'.join(parts)}. {title}\n\n"

        body = re.sub(
            r"(?P<appendix>\\appendix\b|\\begin\{appendi(?:x|ces)\})"
            r"|\\(?P<level>(?:sub){0,2})section(?P<star>\*?)\s*(?:\[[^\]]*\])?"
            r"\s*\{(?P<title>(?:[^{}]|\{[^{}]*\})+)\}",
            _repl_heading,
            body,
        )
        body = re.sub(
            r"\\paragraph\*?\{([^{}]+)\}",
            lambda m: f"\n\n**{re.sub(r'[{}]', '', m.group(1)).strip()}.** ",
            body,
        )

        # Preserve display equations cleanly with [Eq. (N)] tags
        eq_counter = 0

        def _repl_eq(match: re.Match[str]) -> str:
            nonlocal eq_counter
            env = match.group(1)
            content = match.group(2).strip()
            tag_str = ""
            if not env.endswith("*"):
                eq_counter += 1
                tag_str = f"  `[Eq. ({eq_counter})]`"
            # Strip \label{...} inside equations for cleaner display
            content = re.sub(r"\\label\{[^}]*\}", "", content).strip()
            return f"\n\n$$\n{content}\n$${tag_str}\n\n"

        body = re.sub(
            r"\\begin\{(equation\*?|align\*?|gather\*?|multline\*?)\}(.*?)\\end\{\1\}",
            _repl_eq,
            body,
            flags=re.DOTALL,
        )
        body = re.sub(
            r"\\\[(.*?)\\\]",
            lambda m: f"\n\n$$\n{m.group(1).strip()}\n$$\n\n",
            body,
            flags=re.DOTALL,
        )

        # Isolate bibliography / references
        bib_split = re.split(
            r"(?:\\begin\{thebibliography\}|\\bibliography\{[^}]*\}|\\printbibliography\b)",
            body,
            maxsplit=1,
        )
        main_body = bib_split[0]
        refs_body = bib_split[1] if len(bib_split) > 1 else ""

        # Extract LaTeX tables BEFORE stripping figure/table environments from prose
        latex_tables = self._extract_latex_tables(main_body)
        merged_tables = list(pdf_tables) if pdf_tables else latex_tables

        # Clean LaTeX formatting macros & cross-refs while protecting $$...$$ display math
        def _clean_latex_prose(src: str) -> str:
            protected_eqs: list[str] = []

            def _protect_eq(m: re.Match[str]) -> str:
                token = f"__SCALPEL_EQ_{len(protected_eqs)}__"
                protected_eqs.append(m.group(0))
                return token

            out = re.sub(r"\$\$.*?\$\$", _protect_eq, src, flags=re.DOTALL)
            out = re.sub(r"\\begin\{(?:figure|table)\*?\}[\s\S]*?\\end\{(?:figure|table)\*?\}", "\n", out)
            out = re.sub(r"\\iftoggle\{[^}]*\}", "", out)
            out = self._strip_latex_commands(out)

            # Replace readable prose cross-references instead of leaking [sec:...] keys
            out = re.sub(
                r"(?:Sections?|Sec\.?)\s*~?\s*\\(?:ref|eqref|autoref|Cref|cref)\{[^}]*\}",
                "this section",
                out,
            )
            out = re.sub(
                r"(?:Figures?|Fig\.?)\s*~?\s*\\(?:ref|autoref|Cref|cref)\{[^}]*\}",
                "the figure",
                out,
            )
            out = re.sub(
                r"(?:Tables?|Tbl\.?)\s*~?\s*\\(?:ref|autoref|Cref|cref)\{[^}]*\}",
                "the table",
                out,
            )
            out = re.sub(
                r"(?:Equations?|Eq\.?)\s*~?\s*\\(?:ref|eqref|autoref|Cref|cref)\{[^}]*\}",
                "the equation",
                out,
            )
            # \\cref prints its own noun ("Section 4"), so dropping it leaves "In we test".
            nouns = {"sec": "this section", "app": "the appendix", "fig": "the figure", "tab": "the table", "eq": "the equation"}
            out = re.sub(
                r"\\(?:Cref|cref|autoref)\*?\{\s*(sec|app|fig|tab|eq)[a-z]*:[^}]*\}",
                lambda m: nouns[m.group(1)],
                out,
            )
            out = re.sub(
                r"~?\\(?:cite|citep|citet|citealp|citealt|ref|eqref|autoref|Cref|cref|label)\*?(?:\[[^\]]*\])?\{[^}]*\}",
                "",
                out,
            )
            out = re.sub(r"\\item\b(?:\[[^\]]*\])?", "\n- ", out)
            out = re.sub(
                r"\\(?:begin|end)\{(?:itemize|enumerate|description|center|quote|flushleft|flushright|minipage)\}(?:\[[^\]]*\])?",
                "\n",
                out,
            )

            unwrap_macros = (
                "textbf",
                "textit",
                "emph",
                "texttt",
                "mathrm",
                "text",
                "textsc",
                "underline",
                "url",
                "href",
            )
            for _ in range(4):
                updated = self._unwrap_macro_once(out, unwrap_macros)
                if updated == out:
                    break
                out = updated

            out = (
                out.replace(r"\%", "%")
                .replace(r"\&", "&")
                .replace(r"\_", "_")
                .replace(r"\$", "$")
                .replace(r"\#", "#")
                .replace("~", " ")
                .replace("``", '"')
                .replace("''", '"')
            )
            out = re.sub(r"[ \t]+([,.;:!?])", r"\1", out)
            out = re.sub(r"[ \t]{2,}", " ", out)
            out = re.sub(r"\n{3,}", "\n\n", out)

            for idx, eq_block in enumerate(protected_eqs):
                out = out.replace(f"__SCALPEL_EQ_{idx}__", eq_block)
            return out.strip()

        raw_md = _clean_latex_prose(main_body)
        if refs_body:
            raw_md = f"{raw_md}\n\n## References\n\n{_clean_latex_prose(refs_body)}"
        if page_texts:
            raw_md = renumber_headings(raw_md, page_texts)

        sections, references_text, cleaned_md = self._segment_and_strip_references(
            raw_md, strip_references=strip_references
        )
        equations = self._extract_equations(sections, page_texts=page_texts or [])

        total_tokens_raw = estimate_tokens(raw_md)
        total_tokens_cleaned = estimate_tokens(cleaned_md)
        ref_tokens_saved = max(0, total_tokens_raw - total_tokens_cleaned)

        return ParsedPaper(
            title=title[:220],
            authors_or_header=authors[:300],
            page_count=max(1, page_count),
            raw_markdown=raw_md,
            cleaned_markdown=cleaned_md,
            sections=sections,
            references_text=references_text,
            tables=merged_tables,
            total_tokens_raw=total_tokens_raw,
            total_tokens_cleaned=total_tokens_cleaned,
            reference_tokens_saved=ref_tokens_saved,
            source_type="arxiv_latex",
            arxiv_id=arxiv_id,
            figures=list(pdf_figures) if pdf_figures else [],
            equations=equations,
            page_texts=list(page_texts) if page_texts else [],
        )

    @staticmethod
    def _extract_latex_tables(tex_body: str) -> list[ExtractedTable]:
        tables: list[ExtractedTable] = []
        pattern = re.compile(
            r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}",
            re.DOTALL,
        )
        for idx, match in enumerate(pattern.finditer(tex_body), start=1):
            block = match.group(1)
            cap_m = re.search(r"\\caption\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}", block)
            caption = cap_m.group(1).strip() if cap_m else f"LaTeX Table {idx}"
            caption = re.sub(r"\s+", " ", caption)
            tab_m = re.search(r"\\begin\{tabular\}(?:\[[^\]]*\])?\{[^}]*\}(.*?)\\end\{tabular\}", block, re.DOTALL)
            if not tab_m:
                continue
            raw_rows = [
                r.strip()
                for r in re.split(r"\\\\", tab_m.group(1))
                if r.strip() and not r.strip().startswith(("\\toprule", "\\midrule", "\\bottomrule", "\\hline"))
            ]
            parsed_rows: list[list[str]] = []
            for r in raw_rows:
                r_clean = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|cmidrule(?:\([^)]*\))?\{[^}]*\})\s*", "", r).strip()
                if not r_clean or "&" not in r_clean:
                    continue
                cells = [re.sub(r"\\[a-zA-Z]+\*?|\{|\}", "", c).strip() for c in r_clean.split("&")]
                parsed_rows.append(cells)
            if len(parsed_rows) < 2:
                continue
            col_count = max(len(r) for r in parsed_rows)
            norm_rows = [r + [""] * (col_count - len(r)) for r in parsed_rows]
            header = "| " + " | ".join(norm_rows[0]) + " |"
            sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
            body_lines = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
            md = "\n".join([header, sep, *body_lines])
            tables.append(
                ExtractedTable(
                    table_id=f"Table-{idx}",
                    page_number=0,
                    caption=caption[:220],
                    markdown=md,
                    row_count=len(norm_rows),
                    col_count=col_count,
                )
            )
        return tables

    def _extract_title_and_header(self, doc: fitz.Document) -> tuple[str, str]:
        """Extracts paper title from PDF metadata or largest font span on page 1."""
        meta_title = (doc.metadata or {}).get("title", "").strip()
        if (
            meta_title
            and len(meta_title) > 8
            and not meta_title.lower().startswith("untitled")
            and not meta_title.lower().endswith(".pdf")
            and "arxiv" not in meta_title.lower()
        ):
            first_page_text = doc[0].get_text("text") if len(doc) > 0 else ""
            header_preview = " ".join(first_page_text.splitlines()[:6]).strip()
            return meta_title, header_preview[:300]

        if len(doc) == 0:
            return "Untitled Research Paper", ""

        first_page = doc[0]
        blocks = first_page.get_text("dict").get("blocks", [])
        max_size = 0.0
        title_candidates: list[str] = []

        for block in blocks:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bbox = line.get("bbox", [0, 0, 0, 0])
                if bbox[0] < 38 and (bbox[3] - bbox[1]) > 100:
                    continue
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    size = float(span.get("size", 0.0))
                    if len(text) < 3 or text.lower().startswith("arxiv:"):
                        continue
                    if size > max_size + 0.5:
                        max_size = size
                        title_candidates = [text]
                    elif abs(size - max_size) <= 0.5:
                        title_candidates.append(text)

        title = " ".join(title_candidates).strip()
        if not title:
            lines = [
                ln.strip()
                for ln in first_page.get_text("text").splitlines()
                if len(ln.strip()) > 5 and "arxiv:" not in ln.lower()
            ]
            title = lines[0] if lines else "Untitled Research Paper"

        raw_top_lines = [
            ln.strip()
            for ln in first_page.get_text("text").splitlines()[:12]
            if ln.strip()
        ]
        header_preview = " | ".join(raw_top_lines[1:5])[:300]
        return title[:220], header_preview

    @classmethod
    def _should_preserve_hyphen(
        cls, left_tok: str, right_tok: str, inline_compounds: set[str]
    ) -> bool:
        """Determines whether a line-break hyphen belongs to a compound word."""
        if "-" in left_tok or "-" in right_tok:
            return True
        if len(left_tok) == 1 or len(right_tok) == 1:
            return True
        if not right_tok[0].islower():
            return True
        if left_tok.isupper() or any(ch.isdigit() for ch in left_tok):
            return True

        left_lower = left_tok.lower()
        right_lower = right_tok.lower()

        if f"{left_lower}-{right_lower}" in inline_compounds:
            return True
        if right_lower in cls._WORD_SPLIT_SUFFIXES:
            return False
        if left_lower in cls._COMPOUND_PREFIXES:
            return True
        if left_lower == "co" and right_lower in cls._CO_COMPOUND_RIGHTS:
            return True
        if left_lower == "in" and right_lower in cls._IN_COMPOUND_RIGHTS:
            return True
        if (
            len(left_lower) >= 3
            and left_lower not in cls._BOUND_SYLLABLE_PREFIXES
            and right_lower in cls._COMPOUND_SUFFIXES
        ):
            return True
        return False

    def _unwrap_hyphenated_line_breaks(self, md_text: str) -> str:
        """Rejoins words hyphenated across column line breaks outside code/tables."""
        inline_compounds = {
            m.lower()
            for m in re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b", md_text)
        }

        lines = md_text.splitlines()
        out_lines: list[str] = []
        in_code_fence = False
        idx = 0
        n = len(lines)

        while idx < n:
            line = lines[idx]
            stripped = line.strip()

            if stripped.startswith(("```", "~~~")):
                in_code_fence = not in_code_fence
                out_lines.append(line)
                idx += 1
                continue

            if in_code_fence or stripped.startswith("|"):
                out_lines.append(line)
                idx += 1
                continue

            while idx + 1 < n:
                next_line = lines[idx + 1]
                next_stripped = next_line.strip()
                if (
                    not next_stripped
                    or next_stripped.startswith(("|", "#", ">", "```", "~~~", "-", "*", "+"))
                    or re.match(r"^\d+[\.)]\s", next_stripped)
                ):
                    break

                end_match = re.search(r"([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)-\s*$", line)
                start_match = re.match(
                    r"^\s*([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)(.*)$", next_line
                )
                if not end_match or not start_match:
                    break

                left_tok = end_match.group(1)
                right_tok = start_match.group(1)
                rest_of_next = start_match.group(2)

                keep_hyphen = self._should_preserve_hyphen(
                    left_tok, right_tok, inline_compounds
                )
                joined = (
                    f"{left_tok}-{right_tok}" if keep_hyphen else f"{left_tok}{right_tok}"
                )
                line = line[: end_match.start(1)] + joined + rest_of_next
                idx += 1

            out_lines.append(line)
            idx += 1

        return "\n".join(out_lines)

    def _normalize_equations_and_whitespace(self, md_text: str) -> str:
        """Cleans hyphenated line breaks and normalizes LaTeX display blocks."""
        cleaned = re.sub(r"\n{3,}", "\n\n", md_text)
        cleaned = self._unwrap_hyphenated_line_breaks(cleaned)
        cleaned = re.sub(
            r"\n\s*\((\d{1,2}[a-z]?)\)\s*\n",
            r"  `[Eq. (\1)]`\n\n",
            cleaned,
        )
        return cleaned.strip()

    @classmethod
    def _match_caption_by_bbox(
        cls,
        tbl_bbox: tuple[float, float, float, float] | None,
        caption_blocks: list[tuple[tuple[float, float, float, float], str]],
        used_indices: set[int],
        fallback: str,
    ) -> str:
        """Matches a table bounding box to the nearest vertical Table caption block."""
        if not caption_blocks:
            return fallback
        if tbl_bbox is None:
            for i, (_, cap) in enumerate(caption_blocks):
                if i not in used_indices:
                    used_indices.add(i)
                    return cap
            return caption_blocks[0][1]

        tbl_cy = (tbl_bbox[1] + tbl_bbox[3]) / 2.0
        best_idx = -1
        best_dist = float("inf")
        for i, (cbbox, _) in enumerate(caption_blocks):
            if i in used_indices:
                continue
            c_cy = (cbbox[1] + cbbox[3]) / 2.0
            dist = min(abs(cbbox[3] - tbl_bbox[1]), abs(tbl_bbox[3] - cbbox[1]), abs(c_cy - tbl_cy))
            if dist < best_dist:
                best_dist = dist
                best_idx = i

        if best_idx >= 0:
            used_indices.add(best_idx)
            return caption_blocks[best_idx][1]
        return caption_blocks[0][1]

    @staticmethod
    def _resolve_page_for_table(md_table: str, page_texts: list[str]) -> int:
        """Finds the 1-indexed page containing tokens from a Pass-2 Markdown table."""
        if not page_texts:
            return 0
        tokens = [
            tok
            for tok in re.findall(r"[A-Za-z0-9\.]{3,}", md_table)
            if tok.lower() not in {"table", "model", "method", "score"}
        ][:8]
        if not tokens:
            return 0
        best_page = 0
        best_hits = 0
        for p_idx, p_txt in enumerate(page_texts, start=1):
            hits = sum(1 for tok in tokens if tok in p_txt)
            if hits > best_hits:
                best_hits = hits
                best_page = p_idx
        return best_page if best_hits >= 2 else 0

    def _extract_all_tables(
        self,
        doc: fitz.Document,
        full_markdown: str,
        page_texts: list[str] | None = None,
    ) -> list[ExtractedTable]:
        """
        Combines PyMuPDF geometric table detection with spatial caption matching,
        borderless booktabs fallback, and Markdown pipe-table extraction.
        """
        extracted: list[ExtractedTable] = []
        seen_signatures: set[str] = set()
        table_counter = 1
        resolved_page_texts = page_texts if page_texts is not None else [p.get_text("text") for p in doc]

        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            caption_blocks: list[tuple[tuple[float, float, float, float], str]] = []
            try:
                for blk in page.get_text("blocks"):
                    if len(blk) >= 5 and isinstance(blk[4], str):
                        m = self.TABLE_CAPTION_RE.search(blk[4].replace("\n", " "))
                        if m:
                            caption_blocks.append(
                                ((float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3])), m.group(1).strip())
                            )
            except Exception:
                pass

            try:
                finder = page.find_tables()
                page_tables = list(finder.tables) if finder else []
            except Exception:
                page_tables = []

            # Borderless booktabs fallback when page has an explicit Table caption
            if not page_tables and caption_blocks:
                try:
                    finder = page.find_tables(vertical_strategy="text", horizontal_strategy="lines")
                    page_tables = list(finder.tables) if finder else []
                except Exception:
                    page_tables = []

            used_captions: set[int] = set()
            for tbl in page_tables:
                try:
                    md_table = _unescape_cells(tbl.to_markdown()).strip()
                except Exception:
                    continue

                if not self._is_valid_benchmark_table(md_table):
                    continue

                sig = re.sub(r"\s+", "", md_table)[:180]
                if sig in seen_signatures:
                    continue
                seen_signatures.add(sig)

                raw_bbox = getattr(tbl, "bbox", None)
                tbl_bbox = (
                    (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
                    if raw_bbox and len(raw_bbox) == 4
                    else None
                )
                caption = self._match_caption_by_bbox(
                    tbl_bbox,
                    caption_blocks,
                    used_captions,
                    fallback=f"Detected Table on Page {page_num}",
                )
                rows = [r for r in md_table.splitlines() if r.strip().startswith("|")]
                col_count = max((r.count("|") - 1 for r in rows), default=0)

                extracted.append(
                    ExtractedTable(
                        table_id=f"Table-{table_counter}",
                        page_number=page_num,
                        caption=caption[:220],
                        markdown=md_table,
                        row_count=max(1, len(rows) - 1),
                        col_count=max(1, col_count),
                        bbox=tbl_bbox,
                    )
                )
                table_counter += 1

        # Pass 2: Markdown pipe-tables produced by pymupdf4llm not caught in Pass 1
        md_table_pattern = re.compile(
            r"(?:(?P<caption>Table\s+\d+[^\n]*)\n\n?)?"
            r"(?P<table>(?:\|[^\n]+\|\n)+(?:\|[\s:\-\|]+\|\n)(?:\|[^\n]+\|\n?)+)",
            re.IGNORECASE,
        )
        for match in md_table_pattern.finditer(full_markdown):
            md_table = match.group("table").strip()
            if not self._is_valid_benchmark_table(md_table):
                continue
            sig = re.sub(r"\s+", "", md_table)[:180]
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)

            caption = (match.group("caption") or "").strip() or f"Extracted Markdown Table {table_counter}"
            rows = [r for r in md_table.splitlines() if r.strip().startswith("|")]
            col_count = max((r.count("|") - 1 for r in rows), default=0)
            resolved_page = self._resolve_page_for_table(md_table, resolved_page_texts)

            extracted.append(
                ExtractedTable(
                    table_id=f"Table-{table_counter}",
                    page_number=resolved_page,
                    caption=caption[:220],
                    markdown=md_table,
                    row_count=max(1, len(rows) - 1),
                    col_count=max(1, col_count),
                )
            )
            table_counter += 1

        return extracted

    def _extract_figures(self, doc: fitz.Document, max_figures: int = 12) -> list[ExtractedFigure]:
        """Extracts sizable embedded raster figures and pairs them with nearby Figure captions."""
        figures: list[ExtractedFigure] = []
        seen_xrefs: set[int] = set()
        fig_counter = 1

        for page_idx, page in enumerate(doc):
            if len(figures) >= max_figures:
                break
            page_num = page_idx + 1
            fig_captions: list[tuple[tuple[float, float, float, float], str]] = []
            try:
                for blk in page.get_text("blocks"):
                    if len(blk) >= 5 and isinstance(blk[4], str):
                        m = self.FIGURE_CAPTION_RE.search(blk[4].replace("\n", " "))
                        if m:
                            fig_captions.append(
                                ((float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3])), m.group(1).strip())
                            )
            except Exception:
                pass

            try:
                images = page.get_images(full=True)
            except Exception:
                images = []

            used_caps: set[int] = set()
            for img_info in images:
                if len(figures) >= max_figures:
                    break
                xref = int(img_info[0])
                if xref in seen_xrefs:
                    continue
                try:
                    base_img = doc.extract_image(xref)
                    width = int(base_img.get("width", 0))
                    height = int(base_img.get("height", 0))
                    if width < 96 or height < 96:
                        continue
                    raw_bytes = base_img.get("image", b"")
                    if not raw_bytes or len(raw_bytes) > 2_500_000:
                        continue
                    seen_xrefs.add(xref)
                    ext = str(base_img.get("ext", "png")).lower()
                    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
                    b64 = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"

                    rects = page.get_image_rects(xref)
                    img_bbox = (
                        (float(rects[0].x0), float(rects[0].y0), float(rects[0].x1), float(rects[0].y1))
                        if rects
                        else None
                    )
                    caption = self._match_caption_by_bbox(
                        img_bbox,
                        fig_captions,
                        used_caps,
                        fallback=f"Figure on Page {page_num}",
                    )
                    figures.append(
                        ExtractedFigure(
                            figure_id=f"Fig-{fig_counter}",
                            page_number=page_num,
                            caption=caption[:240],
                            width=width,
                            height=height,
                            image_b64=b64,
                            bbox=img_bbox,
                        )
                    )
                    fig_counter += 1
                except Exception:
                    continue

        return figures

    @staticmethod
    def _extract_equations(
        sections: dict[str, str],
        page_texts: list[str] | None = None,
    ) -> list[ExtractedEquation]:
        """Extracts display LaTeX equations and `[Eq. (N)]` tagged formulas."""
        equations: list[ExtractedEquation] = []
        seen_latex: set[str] = set()
        counter = 1

        display_re = re.compile(
            r"\$\$(.*?)\$\$(?:\s*`?\[Eq\.\s*\(([^)]+)\)\]`?)?",
            re.DOTALL,
        )
        line_eq_re = re.compile(r"^([^\n]{8,240}=[^\n]{2,180})\s+`\[Eq\.\s*\(([^)]+)\)\]`", re.MULTILINE)

        for sec_name, sec_text in sections.items():
            for match in display_re.finditer(sec_text):
                latex = re.sub(r"\s+", " ", match.group(1)).strip()
                if len(latex) < 3 or latex in seen_latex:
                    continue
                seen_latex.add(latex)
                label = (match.group(2) or str(counter)).strip()
                page_num = AcademicPaperParser._find_snippet_page(latex[:24], page_texts or [])
                equations.append(
                    ExtractedEquation(
                        eq_id=f"Eq-{counter}",
                        label=label,
                        latex=latex,
                        page_number=page_num,
                        section=sec_name,
                    )
                )
                counter += 1

            for match in line_eq_re.finditer(sec_text):
                expr = re.sub(r"\s+", " ", match.group(1)).strip()
                if len(expr) < 5 or expr in seen_latex:
                    continue
                seen_latex.add(expr)
                label = match.group(2).strip()
                page_num = AcademicPaperParser._find_snippet_page(expr[:20], page_texts or [])
                equations.append(
                    ExtractedEquation(
                        eq_id=f"Eq-{counter}",
                        label=label,
                        latex=expr,
                        page_number=page_num,
                        section=sec_name,
                    )
                )
                counter += 1

        return equations

    @staticmethod
    def _find_snippet_page(snippet: str, page_texts: list[str]) -> int:
        if not snippet or not page_texts:
            return 0
        tokens = [t for t in re.findall(r"[A-Za-z0-9]{3,}", snippet)][:4]
        if not tokens:
            return 0
        for p_idx, p_txt in enumerate(page_texts, start=1):
            if all(tok in p_txt for tok in tokens):
                return p_idx
        return 0

    @staticmethod
    def _is_valid_benchmark_table(md_table: str) -> bool:
        """Filters out trivial 1x1 layout boxes or non-data artifacts."""
        lines = [ln.strip() for ln in md_table.splitlines() if ln.strip()]
        if len(lines) < 3:
            return False
        alnum_chars = sum(ch.isalnum() for ch in md_table)
        digit_chars = sum(ch.isdigit() for ch in md_table)
        return alnum_chars >= 25 and digit_chars >= 2

    def _classify_heading(self, line: str) -> str | None:
        """Determines if a Markdown line is a major section heading and maps it."""
        stripped = line.strip()
        if not stripped or len(stripped) > 115 or stripped.startswith("|"):
            return None

        is_markdown_header = stripped.startswith("#")
        is_bold_line = (
            stripped.startswith("**")
            and stripped.endswith("**")
            and stripped.count("**") == 2
        )
        is_numbered_line = bool(self.numbered_section_re.match(stripped))

        clean_title = re.sub(r"^[#*_\s]+|[#*_\s]+$", "", stripped).strip()
        if not clean_title or len(clean_title) < 3:
            return None

        if not (
            is_markdown_header
            or is_bold_line
            or is_numbered_line
            or clean_title.lower() in {"abstract", "references", "bibliography", "appendix"}
        ):
            return None

        for canonical_name, pattern in self.SECTION_PATTERNS:
            if pattern.search(clean_title):
                return canonical_name

        return None

    def _segment_and_strip_references(
        self, raw_md: str, strip_references: bool = True
    ) -> tuple[dict[str, str], str, str]:
        """
        Splits the paper into canonical sections, isolates References,
        and reconstructs a clean Markdown document without bibliography bloat.
        """
        buckets: dict[str, list[str]] = {sec: [] for sec in CANONICAL_SECTIONS}
        references_lines: list[str] = []

        lines = raw_md.splitlines()
        classified_lines = [self._classify_heading(line) for line in lines]
        abstract_heading_idx = next(
            (i for i, sec in enumerate(classified_lines) if sec == "Abstract"),
            None,
        )
        has_explicit_intro = any(sec == "Introduction" for sec in classified_lines)

        current_section = "Abstract"
        seen_body_section = False
        abstract_word_count = 0
        prev_line_blank = False

        chapter: str | None = None  # section of the last numbered top-level heading
        chapter_number = 0

        for idx, (line, detected) in enumerate(zip(lines, classified_lines, strict=True)):
            numbered = self._numbered_heading_re.match(line.strip().replace("*", ""))
            if numbered and current_section != "References" and detected != "References":
                label, is_subsection = numbered.group("top"), bool(numbered.group("sub"))
                if label.isalpha():
                    if chapter is not None:
                        detected = chapter = "Appendix"
                elif is_subsection:
                    # "4.6 Model Ablations" belongs with section 4, whatever its title sounds like.
                    if chapter is not None and int(label) == chapter_number and detected != "Limitations":
                        detected = chapter
                elif int(label) > chapter_number:
                    # A title of the authors' own between the introduction and the experiments
                    # ("3 Selective State Space Models") is the method.
                    if detected is None and chapter in ("Introduction", "Related Work"):
                        detected = "Methodology"
                    chapter, chapter_number = detected or chapter, int(label)

            if detected is not None:
                current_section = detected
                if detected != "Abstract":
                    seen_body_section = True
            elif (
                current_section == "Abstract"
                and not seen_body_section
                and not has_explicit_intro
            ):
                in_abstract_body = (
                    abstract_heading_idx is None or idx > abstract_heading_idx
                )
                stripped = line.strip()
                if in_abstract_body and stripped:
                    if (
                        prev_line_blank
                        and abstract_word_count >= self.ABSTRACT_MAX_WORDS_BEFORE_AUTO_INTRO
                    ):
                        current_section = "Introduction"
                        seen_body_section = True
                    else:
                        abstract_word_count += len(stripped.split())

            prev_line_blank = not line.strip()

            if current_section == "References":
                references_lines.append(line)
            else:
                buckets.setdefault(current_section, []).append(line)

        sections_dict: dict[str, str] = {}
        for sec_name, sec_lines in buckets.items():
            content = "\n".join(sec_lines).strip()
            if content:
                sections_dict[sec_name] = content

        if len(sections_dict) <= 1 and len(raw_md) > 2000:
            sections_dict = self._fallback_positional_segmentation(raw_md)

        references_text = "\n".join(references_lines).strip()

        if strip_references:
            cleaned_parts = [
                f"## [{sec}]\n\n{text}"
                for sec, text in sections_dict.items()
                if text.strip()
            ]
            cleaned_md = "\n\n---\n\n".join(cleaned_parts)
        else:
            cleaned_md = raw_md

        return sections_dict, references_text, cleaned_md

    def _fallback_positional_segmentation(self, raw_md: str) -> dict[str, str]:
        """Positional fallback when a PDF lacks standard section headings."""
        ref_split = re.split(
            r"\n(?:#{1,4}\s*|\*\*)?(?:References|Bibliography)(?:\*\*)?\s*\n",
            raw_md,
            flags=re.IGNORECASE,
        )
        body = ref_split[0]
        n = len(body)
        return {
            "Abstract": body[: int(n * 0.08)].strip(),
            "Introduction": body[int(n * 0.08) : int(n * 0.25)].strip(),
            "Methodology": body[int(n * 0.25) : int(n * 0.60)].strip(),
            "Experiments & Benchmarks": body[int(n * 0.60) : int(n * 0.88)].strip(),
            "Conclusion": body[int(n * 0.88) :].strip(),
        }
