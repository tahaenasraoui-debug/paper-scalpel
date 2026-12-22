"""
Measures the citation checker on real papers.

    python eval/citation_eval.py

Downloads the PDFs listed in labels.json from arXiv (cached outside the repo), then checks:
- real references: how many are wrongly reported as missing
- planted fake references: how many are caught
- true numbers and altered numbers, each with a correct citation
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import fitz
import httpx

from paper_scalpel.models import ParsedPaper
from paper_scalpel.verifier import CitationVerifier

LABELS = Path(__file__).with_name("labels.json")
CACHE = Path.home() / ".cache" / "paper-scalpel-eval"


def fetch(paper_id: str, cache: Path) -> bytes:
    path = cache / f"{paper_id}.pdf"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(f"https://arxiv.org/pdf/{paper_id}", follow_redirects=True, timeout=60)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        time.sleep(3)  # arXiv asks automated clients to pause between requests
    return path.read_bytes()


def fake_sections(real: set[str]) -> list[str]:
    """Near misses: the next subsection, one level too deep, and chapters past the end."""
    fakes: set[str] = set()
    for sec in real:
        children = [int(s[len(sec) + 1 :]) for s in real if re.fullmatch(rf"{re.escape(sec)}\.\d+", s)]
        if sec.count(".") < 2:
            fakes.add(f"{sec}.{max(children, default=0) + 1}")
            fakes.add(f"{sec}.{max(children, default=0) + 7}")
    top = max(int(s) for s in real if s.isdigit())
    fakes |= {str(top + 1), str(top + 2), str(top + 9)}
    return sorted(fakes - real)


def alter(number: str) -> list[str]:
    """Two believable wrong versions of a number: last digit up by one, first digit up by one."""

    def bump(digit: str) -> str:
        return "1" if digit == "9" else str(int(digit) + 1)

    first = re.search(r"[1-9]", number)
    if first is None:
        return []
    i = first.start()
    return [number[:-1] + bump(number[-1]), number[:i] + bump(number[i]) + number[i + 1 :]]


def score_paper(label: dict, pdf: bytes) -> tuple[Counter, list[str]]:
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        pages = [page.get_text("text") for page in doc]
    paper = ParsedPaper("", "", len(pages), "", "", page_texts=pages)
    counts: Counter = Counter()
    misses: list[str] = []

    sections = set(label["sections"].split())
    real = [f"Sec. {s}" for s in sorted(sections)]
    fake = [f"Sec. {s}" for s in fake_sections(sections)]
    for name, last in (("Table", label["tables"]), ("Fig.", label["figures"]), ("Eq.", label["equations"])):
        real += [f"{name} {n}" for n in range(1, last + 1)]
        fake += [f"{name} {last + step}" for step in (1, 2, 3, 10, 25)]

    for refs, tag, wanted in ((real, "real", "found"), (fake, "fake", "missing")):
        report = CitationVerifier.verify(" ".join(f"[{r}]" for r in refs), paper)
        assert len(report.items) == len(refs), "every planted reference must be checked"
        for item in report.items:
            counts[f"{tag}_total"] += 1
            if item.status == wanted:
                counts[f"{tag}_right"] += 1
            else:
                misses.append(f"{tag} [{item.citation}] reported as {item.status}")

    for fact in label["facts"]:
        numbers = [i for i in CitationVerifier.verify(fact, paper).items if i.kind == "number"]
        assert numbers, f"no number checked in: {fact}"
        for item in numbers:
            counts["true_number_total"] += 1
            counts["true_number_right"] += item.status == "found"
            if item.status != "found":
                misses.append(f"true number flagged: {item.reason}")
            for wrong in alter(item.citation):
                changed = fact.replace(item.citation, wrong, 1)
                result = CitationVerifier.verify(changed, paper).items
                counts["altered_number_total"] += 1
                counts["altered_number_right"] += any(
                    i.citation == wrong and i.status == "check" for i in result
                )
    return counts, misses


def pct(right: int, total: int) -> str:
    return f"{100 * right / total:.1f}% ({right}/{total})" if total else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--split", choices=["tuned", "unseen"])
    args = ap.parse_args()

    totals: dict[str, Counter] = {}
    for label in json.loads(LABELS.read_text(encoding="utf-8"))["papers"]:
        if args.split and label["split"] != args.split:
            continue
        counts, misses = score_paper(label, fetch(label["id"], args.cache))
        totals.setdefault(label["split"], Counter()).update(counts)
        print(f"{label['name']}: {len(misses)} wrong")
        for miss in misses:
            print(f"  - {miss}")

    print("\n| Papers | Fakes caught | Real references wrongly flagged | Altered numbers caught | True numbers wrongly flagged |")
    print("| :-- | :-- | :-- | :-- | :-- |")
    for split, c in totals.items():
        print(
            f"| {split} | {pct(c['fake_right'], c['fake_total'])} "
            f"| {pct(c['real_total'] - c['real_right'], c['real_total'])} "
            f"| {pct(c['altered_number_right'], c['altered_number_total'])} "
            f"| {pct(c['true_number_total'] - c['true_number_right'], c['true_number_total'])} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
