"""PDF loader.

Page numbers come straight from the PDF. Sections come from, in order of trust:

1. the PDF's bookmarks (table of contents), when the author made them;
2. clause numbers at the start of a line ("8.5.1.2", "G.7.4", "Annex G", "4 Requirements"),
   which is how standards and specifications are structured;
3. headings detected by font size / weight.

Before that, noise that would corrupt sections or citations is removed:
running headers/footers repeated on many pages, margin line numbers in
working drafts, and headings on table-of-contents pages.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from . import Block, LoadedSource, SectionStack, source_id_for

# "8.5.1.2 Title", "3.3.6", "G.7.4 Title" (needs at least one dot)
_DOTTED = re.compile(r"^((?:[1-9]\d{0,2}|[A-Z])(?:\.(?:0|[1-9]\d{0,2}))+)(?=\s|$)")
# "4 Requirements" (top-level clause; only trusted when styled as a heading)
_TOP = re.compile(r"^(\d{1,2})\s+[A-Z][A-Za-z]")
_ANNEX = re.compile(r"^(Annex|Appendix)\s+([A-Z])\b", re.I)
_PAGE_NO_END = re.compile(r"(\.{2,}|\s)\d{1,4}$")
_ONLY_DIGITS = re.compile(r"^\d{1,5}$")


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    x0: float
    y0: float
    block: int


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s).strip().lower()


def _shape(s: str) -> str:
    """Line shape for header/footer detection: digits collapsed."""
    return re.sub(r"\d+", "#", _norm(s))


def _read_lines(doc) -> list[list[_Line]]:
    pages: list[list[_Line]] = []
    for page in doc:
        lines: list[_Line] = []
        for bi, b in enumerate(page.get_text("dict", sort=True)["blocks"]):
            for line in b.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join(" ".join(s["text"] for s in line["spans"]).split())
                x0, y0 = line["bbox"][0], line["bbox"][1]
                # margin line numbers in ISO/IEC working drafts
                if _ONLY_DIGITS.match(text) and x0 < 45:
                    continue
                bold = all("bold" in s["font"].lower() or (s["flags"] & 16) for s in spans)
                lines.append(_Line(text, max(s["size"] for s in spans), bold, x0, y0, bi))
        pages.append(lines)
    return pages


def _running_headers(pages: list[list[_Line]]) -> set[str]:
    counts: Counter = Counter()
    for lines in pages:
        counts.update({_shape(l.text) for l in lines if len(l.text) <= 90})
    threshold = max(3, int(0.3 * len(pages)))
    return {s for s, n in counts.items() if n >= threshold and s}


def _clause_fits(number: str, annex: str | None) -> bool:
    """Inside Annex C only C.x.y numbers are clauses; elsewhere only numeric ones.
    Anything else (e.g. 'A.19' in a table of Annex C) is a cross-reference."""
    first = number.split(".")[0]
    if first.isalpha():
        return annex is not None and first.upper() == annex
    return annex is None


def _is_contents_page(lines: list[_Line]) -> bool:
    if any(_norm(l.text) in {"contents", "table of contents"} for l in lines):
        return True
    if len(lines) < 8:
        return False
    return sum(1 for l in lines if _PAGE_NO_END.search(l.text)) / len(lines) >= 0.4


def load_pdf(path: Path) -> LoadedSource:
    warnings: list[str] = []
    doc = pymupdf.open(path)
    pages = _read_lines(doc)
    noise = _running_headers(pages)

    sizes: Counter = Counter()
    for lines in pages:
        for l in lines:
            if _shape(l.text) not in noise:
                sizes[round(l.size, 1)] += len(l.text)
    body = sizes.most_common(1)[0][0] if sizes else 10.0

    toc = doc.get_toc(simple=True)  # [[level, title, page], ...]
    toc_titles = {_norm(t): lvl for lvl, t, _ in toc if t.strip()}
    toc_by_page: dict[int, list[tuple[int, str]]] = {}
    for lvl, title, pg in toc:
        toc_by_page.setdefault(pg, []).append((lvl, title))
    leaf_level = (max(toc_titles.values()) + 1) if toc_titles else 9

    sections = SectionStack(max_depth=3)
    blocks: list[Block] = []
    annex: str | None = None  # letter of the annex we are in, if any
    empty_pages = 0

    for pno, lines in enumerate(pages, start=1):
        lines = [l for l in lines if _shape(l.text) not in noise]
        contents_page = _is_contents_page(lines)
        pending_toc = list(toc_by_page.get(pno, []))
        buf: list[str] = []
        cur_block = None

        def flush():
            if buf:
                blocks.append(Block(" ".join(buf), pno, sections.path))
                buf.clear()

        for l in lines:
            if l.block != cur_block:
                flush()
                cur_block = l.block
            text, norm = l.text, _norm(l.text)
            styled = l.bold or l.size >= body * 1.15
            title_like = len(text) <= 100 and not text.endswith((".", ",", ";", ":"))

            heading: tuple[float, str] | None = None
            keep_as_body = False
            if contents_page:
                pass
            elif norm and norm in toc_titles:
                heading = (toc_titles[norm], text)
            elif (m := _ANNEX.match(text)) and title_like and len(text) <= 80:
                heading, annex = (1, text), m.group(2).upper()
            elif (m := _DOTTED.match(text)) and _clause_fits(m.group(1), annex):
                depth = m.group(1).count(".") + 1
                if title_like and (styled or len(text) <= 60):
                    heading = (depth, text)
                else:
                    # clause number starting a requirement sentence: cite the clause,
                    # keep the sentence as content
                    heading, keep_as_body = (depth, m.group(1)), True
            elif _TOP.match(text) and styled and title_like and len(text) <= 80 and annex is None:
                heading = (1, text)
            elif title_like and l.size >= body * 1.4 and len(text) >= 3:
                heading = (1 if not toc_titles else leaf_level, text)
            elif title_like and styled and l.size >= body * 1.15 and len(text) >= 3:
                heading = (leaf_level, text)  # unnumbered sub-heading under the current clause

            if heading:
                flush()
                sections.push(*heading)
                pending_toc = [t for t in pending_toc if _norm(t[1]) != norm]
                if keep_as_body:
                    buf.append(text)
            else:
                buf.append(text)
        flush()
        for lvl, title in pending_toc:  # bookmark whose title text never appeared
            sections.push(lvl, title)
        if not lines:
            empty_pages += 1

    if empty_pages:
        warnings.append(
            f"{empty_pages} page(s) had no extractable text (scanned images or blank). "
            "If they matter, run OCR on the PDF first (e.g. ocrmypdf) so those pages can be cited."
        )
    uri = str(path)
    return LoadedSource(source_id_for(uri), path.name, "pdf", uri, blocks, warnings)
