"""
paper_scalpel/paper_index.py
Reads what a paper actually contains (numbered sections, tables, figures, equations)
from its page text, so citations can be checked against the real numbering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from paper_scalpel.models import ParsedPaper

_NUM = r"(?:\d{1,2}|[A-Z])(?:\.\d{1,2}){0,3}"
_HEADING_INLINE_RE = re.compile(rf"^({_NUM})\.?\s+(\S.{{2,110}})$")
_HEADING_NUMBER_RE = re.compile(rf"^({_NUM})\.?$")
_ROMAN_HEADING_RE = re.compile(r"^([IVX]{1,5})\.\s+([A-Z][A-Z \-&:,]{3,80})$")
_REFERENCES_RE = re.compile(r"^(?:\d{1,2}\.?\s+)?(?:references|bibliography)$", re.IGNORECASE)

_REF = r"(?:\d{1,3}|[IVXL]{1,6}\b|[A-Z]\.?\d{1,3})"
_REF_LIST = rf"{_REF}(?:\s*(?:,|and|&|,\s*and)\s*{_REF})*"
_TABLE_MENTION_RE = re.compile(rf"\b(?:tables?|tab\.|tbl\.)\s*({_REF_LIST})", re.IGNORECASE)
_FIGURE_MENTION_RE = re.compile(rf"\b(?:figures?|figs?\.?)\s*({_REF_LIST})", re.IGNORECASE)
_TABLE_CAPTION_RE = re.compile(rf"^\W*(?:table|tab\.)\s+({_REF})\s*(?:[:.|(]|$)", re.IGNORECASE | re.MULTILINE)
_FIGURE_CAPTION_RE = re.compile(rf"^\W*(?:figure|fig\.)\s+({_REF})\s*(?:[:.|(]|$)", re.IGNORECASE | re.MULTILINE)
_EQ_LABEL = r"(?:\d{1,3}(?:\.\d{1,3})?[a-z]?|[A-Z]\.?\d{1,3})"
_EQ_LINE_END_RE = re.compile(r"\((\d{1,3}(?:\.\d{1,3})?[a-z]?|[A-Z]\.\d{1,3})\)\s*$", re.MULTILINE)
_EQ_MENTION_RE = re.compile(rf"\b(?:equations?|eqn?s?\.?)\s*\(?({_EQ_LABEL})\)?(?![\w.]*\d)", re.IGNORECASE)

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50}

SectionKey = tuple[int, ...]


def roman_to_int(text: str) -> int | None:
    """Converts a canonical Roman numeral (I to LXXXIX), or returns None."""
    if not re.fullmatch(r"(?:XL|L?X{0,3})(?:IX|IV|V?I{0,3})", text) or not text:
        return None
    total = 0
    for ch, nxt in zip(text, text[1:] + " ", strict=True):
        value = _ROMAN_VALUES[ch]
        total += -value if _ROMAN_VALUES.get(nxt, 0) > value else value
    return total


def format_section(key: SectionKey) -> str:
    """(102, 1) -> 'B.1'."""
    return ".".join(str(n) if n < 100 else chr(ord("A") + n - 101) for n in key)


def normalize_ref(ref: str) -> str:
    """Canonical form of a table, figure or equation label: 'IV' -> '4', 'a.1' -> 'A1'."""
    clean = ref.strip().strip("().").upper()
    roman = roman_to_int(clean)
    if roman is not None:
        return str(roman)
    return re.sub(r"^([A-Z])\.(\d)", r"\1\2", clean)


def section_key(ref: str) -> SectionKey | None:
    """'3.2' -> (3, 2); 'B.1' -> (102, 1). Appendix letters sort after numbers."""
    clean = ref.strip().strip("().").upper()
    if not re.fullmatch(r"(?:\d{1,3}|[A-Z])(?:\.\d{1,3})*", clean):
        roman = roman_to_int(clean)
        return (roman,) if roman is not None else None
    return tuple(int(p) if p.isdigit() else 101 + ord(p) - ord("A") for p in clean.split("."))


def _is_successor(prev: SectionKey, nxt: SectionKey) -> bool:
    """True when `nxt` can directly follow `prev` in a correctly numbered paper."""
    if nxt == (*prev, 1) or (nxt == (101,) and prev[0] < 100):
        return True
    depth = len(nxt)
    return (
        depth <= len(prev)
        and nxt[:-1] == prev[: depth - 1]
        and nxt[-1] == prev[depth - 1] + 1
        and (prev[0] < 100) == (nxt[0] < 100)
    )


def _skips_one(prev: SectionKey, nxt: SectionKey) -> bool:
    """Tolerates a single heading that the PDF text layer lost."""
    if nxt[-1] < 2:
        return False
    missing = (*nxt[:-1], nxt[-1] - 1)
    return _is_successor(prev, missing)


def _looks_like_title(text: str) -> bool:
    text = text.strip()
    letters = sum(ch.isalpha() for ch in text)
    return (
        3 <= len(text) <= 110
        and (text[0].isupper() or text[0].isdigit())
        and letters >= 3
        and letters >= 0.6 * len(text.replace(" ", ""))
        and not text.endswith((".", ",", ";"))
    )


@dataclass
class _Heading:
    key: SectionKey
    start: int
    title: str


@dataclass
class PaperIndex:
    """Everything a citation can point at, plus the text behind each target."""

    text: str
    page_starts: list[int]
    headings: list[_Heading] = field(default_factory=list)
    tables: dict[str, set[int]] = field(default_factory=dict)
    figures: dict[str, set[int]] = field(default_factory=dict)
    equations: set[str] = field(default_factory=set)

    @classmethod
    def build(cls, paper: ParsedPaper) -> PaperIndex:
        pages = [p for p in paper.page_texts if p.strip()]
        if not pages:
            pages = [f"{paper.cleaned_markdown or paper.raw_markdown}\n{_captions(paper)}"]
        starts: list[int] = []
        offset = 0
        for page in pages:
            starts.append(offset)
            offset += len(page) + 1
        text = "\n".join(pages)
        index = cls(text=text, page_starts=starts, headings=_find_headings(text))
        index.tables = _find_floats(pages, _TABLE_CAPTION_RE, _TABLE_MENTION_RE)
        index.figures = _find_floats(pages, _FIGURE_CAPTION_RE, _FIGURE_MENTION_RE)
        index.equations = _find_equations(text)
        return index

    def has_section(self, key: SectionKey) -> bool:
        return any(h.key == key for h in self.headings)

    def section_text(self, key: SectionKey) -> str:
        """Text from a heading to the next heading that is not one of its subsections."""
        for i, head in enumerate(self.headings):
            if head.key != key:
                continue
            end = len(self.text)
            for later in self.headings[i + 1 :]:
                if later.key[: len(key)] != key:
                    end = later.start
                    break
            return self.text[head.start : end]
        return ""

    def pages_text(self, pages: set[int]) -> str:
        bounds = [*self.page_starts, len(self.text)]
        return "\n".join(self.text[bounds[p] : bounds[p + 1]] for p in sorted(pages))


def renumber_headings(markdown: str, page_texts: list[str]) -> str:
    """
    Gives numbered Markdown headings the numbers printed in the PDF. LaTeX sources can hold
    sections the published paper does not, which shifts every later number.
    """
    printed = _find_headings("\n".join(page_texts))
    if len(printed) < 3:
        return markdown

    def squash(title: str) -> str:
        return re.sub(r"[^a-z0-9]", "", title.lower())

    def same(latex: re.Match[str], head: _Heading) -> bool:
        ours, theirs = squash(latex.group("title")), squash(head.title)
        # A long title wraps in the PDF, so one side may be only the first line.
        return (
            latex.group("num").count(".") == len(head.key) - 1
            and min(len(ours), len(theirs)) >= 4
            and (ours.startswith(theirs) or theirs.startswith(ours))
        )

    heading_re = re.compile(rf"^(?P<hashes>#{{2,3}}) (?P<num>{_NUM})\. (?P<title>.+)$", re.MULTILINE)
    found = list(heading_re.finditer(markdown))
    # Longest common subsequence: the alignment that matches the most headings in order.
    size = [[0] * (len(printed) + 1) for _ in range(len(found) + 1)]
    for i in range(len(found) - 1, -1, -1):
        for j in range(len(printed) - 1, -1, -1):
            size[i][j] = max(size[i + 1][j], size[i][j + 1])
            if same(found[i], printed[j]):
                size[i][j] = max(size[i][j], 1 + size[i + 1][j + 1])
    numbers: dict[int, str] = {}
    i = j = 0
    while i < len(found) and j < len(printed):
        if size[i][j] == size[i + 1][j]:
            i += 1
        elif size[i][j] == size[i][j + 1]:
            j += 1
        else:
            numbers[found[i].start()] = f"{format_section(printed[j].key)}. "
            i, j = i + 1, j + 1

    return heading_re.sub(
        lambda m: f"{m.group('hashes')} {numbers.get(m.start(), '')}{m.group('title')}", markdown
    )


def _captions(paper: ParsedPaper) -> str:
    return "\n".join(
        [f"{t.caption}\n{t.markdown}" for t in paper.tables] + [f.caption for f in paper.figures]
    )


def _find_headings(text: str) -> list[_Heading]:
    """
    Collects lines that look like numbered headings, then keeps the longest run whose
    numbers follow each other. Stray axis ticks and list items do not fit the sequence.
    """
    lines: list[tuple[int, str]] = []
    offset = 0
    for raw in text.split("\n"):
        clean = raw.strip().lstrip("#*").rstrip("*").strip()
        if clean:
            lines.append((offset, clean))
        offset += len(raw) + 1

    # Only lettered appendices follow the bibliography, so numbered lists there are not sections.
    body_end = max((start for start, ln in lines if _REFERENCES_RE.match(ln)), default=len(text))
    candidates: list[_Heading] = []
    roman: list[_Heading] = []
    for i, (start, line) in enumerate(lines):
        m_roman = _ROMAN_HEADING_RE.match(line)
        if m_roman and (value := roman_to_int(m_roman.group(1))) is not None:
            roman.append(_Heading((value,), start, m_roman.group(2)))
        m = _HEADING_INLINE_RE.match(line)
        title = m.group(2) if m else ""
        if not m and (m := _HEADING_NUMBER_RE.match(line)) and i + 1 < len(lines):
            title = lines[i + 1][1]
        if m and _looks_like_title(title):
            key = section_key(m.group(1))
            if key is not None and (key[0] > 100 or start < body_end):
                candidates.append(_Heading(key, start, title))

    numbered = _longest_chain(candidates)
    roman_chain = _longest_chain(roman)
    return roman_chain if len(roman_chain) >= 3 and len(numbered) < 3 else numbered


def _longest_chain(items: list[_Heading]) -> list[_Heading]:
    best: list[float] = []
    back: list[int] = []
    leader: dict[SectionKey, int] = {}  # best-scoring candidate so far for each number
    for i, item in enumerate(items):
        score = 1.0 if item.key == (1,) else (-0.5 if item.key == (2,) else float("-inf"))
        parent = -1
        for j in leader.values():
            if _is_successor(items[j].key, item.key):
                gain = 1.0
            elif _skips_one(items[j].key, item.key):
                gain = -0.5
            else:
                continue
            if best[j] + gain > score:
                score, parent = best[j] + gain, j
        if item.key[0] > 100:
            # "A Method That..." mid-paper reads like appendix A. On a tie, the later one is real.
            score += i * 1e-6
        best.append(score)
        back.append(parent)
        if item.key not in leader or score > best[leader[item.key]]:
            leader[item.key] = i
    if not best or max(best) < 1.0:
        return []
    cur = max(range(len(best)), key=best.__getitem__)
    chain: list[_Heading] = []
    while cur >= 0:
        chain.append(items[cur])
        cur = back[cur]
    return chain[::-1]


def _find_floats(
    pages: list[str], caption_re: re.Pattern[str], mention_re: re.Pattern[str]
) -> dict[str, set[int]]:
    """Maps each table or figure label to its caption page, or to the pages that mention it."""
    captions: dict[str, set[int]] = {}
    mentions: dict[str, set[int]] = {}
    for page_no, page in enumerate(pages):
        for m in caption_re.finditer(page):
            captions.setdefault(normalize_ref(m.group(1)), set()).add(page_no)
        for m in mention_re.finditer(page):
            for ref in re.findall(_REF, m.group(1)):
                mentions.setdefault(normalize_ref(ref), set()).add(page_no)
    return {**mentions, **captions}


def _find_equations(text: str) -> set[str]:
    """Equation labels printed at the end of a line, plus labels the prose refers to."""
    found = {normalize_ref(m.group(1)) for m in _EQ_MENTION_RE.finditer(text)}
    printed = {normalize_ref(m.group(1)) for m in _EQ_LINE_END_RE.finditer(text)}
    plain = sorted({int(re.match(r"\d+", p).group()) for p in printed if re.fullmatch(r"\d+[A-Z]?", p)})  # type: ignore[union-attr]
    reachable = 0
    for value in plain:
        if value > reachable + 2:
            break
        reachable = value
    for label in printed:
        m = re.fullmatch(r"(\d+)[A-Z]?", label)
        if m is None or int(m.group(1)) <= reachable:
            found.add(label)
    return found | {re.sub(r"(?<=\d)[A-Z]$", "", label) for label in found}
