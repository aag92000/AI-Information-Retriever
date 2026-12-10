"""Structure-aware chunking.

Chunks never cross a page or section boundary, so each chunk has exactly one
citation location. Long blocks are split on sentence boundaries with overlap.
"""
from __future__ import annotations

import re

from .loaders import Block, LoadedSource
from .models import Chunk, Location

_SENT_SPLIT = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\"'])")


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    sentences = _SENT_SPLIT.split(text)
    pieces: list[str] = []
    cur = ""
    for s in sentences:
        while len(s) > size:  # one enormous "sentence" (tables, lists)
            head, s = s[:size], s[size - overlap:]
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(head)
        if len(cur) + len(s) + 1 > size and cur:
            pieces.append(cur)
            tail = cur[-overlap:]
            cut = tail.find(" ")
            cur = (tail[cut + 1:] if cut >= 0 else tail) + " " + s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        pieces.append(cur)
    return pieces


def chunk_source(src: LoadedSource, size: int = 900, overlap: int = 150) -> list[Chunk]:
    # 1) merge consecutive blocks that share the same page and section
    groups: list[Block] = []
    for b in src.blocks:
        t = " ".join(b.text.split())
        if not t:
            continue
        if groups and groups[-1].page == b.page and groups[-1].section == b.section \
                and len(groups[-1].text) + len(t) < size:
            groups[-1].text += "\n" + t
        else:
            groups.append(Block(t, b.page, b.section))

    # 2) split anything too long
    chunks: list[Chunk] = []
    for g in groups:
        for piece in _split_long(g.text, size, overlap):
            n = len(chunks)
            loc = Location(src.source_id, src.name, src.source_type, src.uri, g.page, g.section)
            chunks.append(Chunk(f"{src.source_id}-{n:05d}", piece, loc, n))
    return chunks
