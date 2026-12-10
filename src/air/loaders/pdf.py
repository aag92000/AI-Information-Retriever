"""PDF loader: page numbers come straight from the PDF; sections come from the
PDF's bookmarks (table of contents) when present, otherwise from headings
detected by font size / weight."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf

from . import Block, LoadedSource, SectionStack, source_id_for

_NUMBERED = re.compile(r"^(\d+(\.\d+)*|[A-Z](\.\d+)*|Annex [A-Z]|Appendix [A-Z])[\s.)]")


def _body_font_size(doc: "pymupdf.Document") -> float:
    sizes: Counter = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for span in line["spans"]:
                    sizes[round(span["size"], 1)] += len(span["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _normalise(s: str) -> str:
    return re.sub(r"\W+", " ", s).strip().lower()


def load_pdf(path: Path) -> LoadedSource:
    warnings: list[str] = []
    doc = pymupdf.open(path)
    body = _body_font_size(doc)

    # Bookmarks give reliable section titles and levels when the author made them.
    toc = doc.get_toc(simple=True)  # [[level, title, page], ...]
    toc_titles = {_normalise(t): lvl for lvl, t, _ in toc if t.strip()}
    toc_by_page: dict[int, list[tuple[int, str]]] = {}
    for lvl, title, pg in toc:
        toc_by_page.setdefault(pg, []).append((lvl, title))

    sections = SectionStack()
    blocks: list[Block] = []
    empty_pages = 0

    for pno, page in enumerate(doc, start=1):
        page_had_text = False
        data = page.get_text("dict", sort=True)
        pending_toc = list(toc_by_page.get(pno, []))
        for b in data["blocks"]:
            lines = b.get("lines", [])
            if not lines:
                continue
            buf: list[str] = []
            for line in lines:
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in line["spans"]).strip()
                size = max(s["size"] for s in spans)
                bold = all("bold" in s["font"].lower() or (s["flags"] & 16) for s in spans)
                norm = _normalise(text)

                is_heading = False
                level: float = 0
                if norm and norm in toc_titles:
                    is_heading, level = True, toc_titles[norm]
                elif len(text) <= 100 and not text.endswith((".", ",", ";")):
                    if size >= body * 1.15:
                        is_heading, level = True, 10 - size / 4  # bigger font => higher level
                    elif bold and _NUMBERED.match(text):
                        is_heading, level = True, 1 + text.split()[0].count(".")

                if is_heading:
                    if buf:
                        blocks.append(Block(" ".join(buf), pno, sections.path))
                        buf = []
                    sections.push(level, text)
                    pending_toc = [t for t in pending_toc if _normalise(t[1]) != norm]
                else:
                    buf.append(text)
                    page_had_text = True
            if buf:
                blocks.append(Block(" ".join(buf), pno, sections.path))
        # A bookmark pointing at this page whose title never appeared as text
        # still tells us which section the rest of the document is in.
        for lvl, title in pending_toc:
            sections.push(lvl, title)
        if not page_had_text:
            empty_pages += 1

    if empty_pages:
        warnings.append(
            f"{empty_pages} page(s) had no extractable text (scanned images?). "
            "Run OCR on the PDF first (e.g. ocrmypdf) so those pages can be cited."
        )
    uri = str(path)
    return LoadedSource(source_id_for(uri), path.name, "pdf", uri, blocks, warnings)
