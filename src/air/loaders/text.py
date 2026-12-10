"""Plain text / Markdown loader. Markdown '#' headings become sections;
citations give the section and the line number range in place of a page."""
from __future__ import annotations

from pathlib import Path

from . import Block, LoadedSource, SectionStack, source_id_for


def load_text(path: Path) -> LoadedSource:
    sections = SectionStack()
    blocks: list[Block] = []
    para: list[str] = []
    start = 1

    def flush(end: int) -> None:
        if para:
            sec = sections.path
            lines = f"lines {start}-{end}"
            blocks.append(Block(" ".join(para), None, f"{sec} ({lines})" if sec else lines))
            para.clear()

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines, start=1):
        s = line.strip()
        if s.startswith("#"):
            flush(i - 1)
            level = len(s) - len(s.lstrip("#"))
            sections.push(level, s.lstrip("#").strip())
            start = i + 1
        elif not s:
            flush(i - 1)
            start = i + 1
        else:
            if not para:
                start = i
            para.append(s)
    flush(len(lines))
    uri = str(path)
    return LoadedSource(source_id_for(uri), path.name, "text", uri, blocks, [])
